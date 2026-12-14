// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include "continuous_batching/pipeline_impl.hpp"
#include "openvino/genai/continuous_batching_pipeline.hpp"
#include "update_request_structs.hpp"
#include "utils.hpp"

namespace ov::genai {

namespace detail {

// Sequence synchronization helpers shared by the per-strategy update_request bodies.
ov::Tensor select_rows_by_indices(const ov::Tensor& tensor, const std::vector<size_t>& indices);
const GeneratedSequence* find_candidate_for(const Sequence::Ptr& running_sequence,
                                            const GeneratedSequences& candidates);
std::pair<size_t, size_t> get_prefix_len(const std::vector<Sequence::Ptr>& running_sequences,
                                         const GeneratedSequences& candidates,
                                         bool need_adjust = false);
size_t remove_tokens_from_sequence(Sequence::Ptr& sequence,
                                   size_t min_generated_tokens,
                                   LogitProcessor& logit_processor);
size_t insert_tokens_to_sequence(Sequence::Ptr& sequence,
                                 const std::vector<int64_t>& token_ids,
                                 const std::vector<float>& token_log_probs,
                                 LogitProcessor& logit_processor,
                                 const std::vector<DraftProposalPtr>& draft_proposals);
size_t init_request(SequenceGroup::Ptr request,
                    const GeneratedSequences& candidates,
                    LogitProcessor& logit_processor,
                    bool is_init_all_sequences_in_request = false);

}  // namespace detail

// The draft pipeline of speculative decoding. It runs in non-validation mode behind a DraftPipelineHook.
class ContinuousBatchingPipeline::ContinuousBatchingForSpeculativeDecodingImpl : public ContinuousBatchingPipeline::ContinuousBatchingImpl {
public:
    const std::size_t default_num_assistant_tokens = 5;
 
    ContinuousBatchingForSpeculativeDecodingImpl() = default;

    ContinuousBatchingForSpeculativeDecodingImpl(const std::shared_ptr<ov::Model>& model,
                                                 const Tokenizer& tokenizer,
                                                 const GenerationConfig& generation_config,
                                                 const SchedulerConfig& scheduler_config,
                                                 const std::string& device,
                                                 const ov::AnyMap& plugin_config);

    ContinuousBatchingForSpeculativeDecodingImpl(const std::shared_ptr<ov::Model>& model,
                                                 std::shared_ptr<InputsEmbedder> inputs_embedder,
                                                 const Tokenizer& tokenizer,
                                                 const GenerationConfig& generation_config,
                                                 const SchedulerConfig& scheduler_config,
                                                 const std::string& device,
                                                 const ov::AnyMap& plugin_config);

    virtual void multistep();

    void fail_pipeline(std::exception_ptr error) noexcept {
        _fail_pipeline(std::move(error));
    }

    void finish_request(int64_t request_id = -1);
    // Moves the awaiting request to the running ones, paused until update_request() gives it the main model's tokens.
    void pull_awaiting_request(uint64_t request_id);
    GeneratedRequests get_generated_requests();
    // Synchronizes the draft copy of a request with the main model's tokens.
    UpdateRequestResult update_request(uint64_t request_id, const GeneratedSequences& candidates);
    void sync_generated_embeddings();
    bool is_requests_empty();

    /// @brief Moves the awaiting request back to at most processed_tokens; false when a linear-attention re-restore
    /// ran out of memory.
    bool rewind_awaiting_prefix(uint64_t request_id, size_t processed_tokens) {
        std::lock_guard<std::mutex> lock{m_awaiting_requests_mutex};
        for (const auto& group : m_awaiting_requests) {
            if (group->get_request_id() == request_id) {
                return _rewind_awaiting_request_prefix(group, processed_tokens);
            }
        }
        OPENVINO_THROW("Prefix rewind requires an awaiting request: ", request_id);
    }

    bool is_prefix_caching_enabled() const {
        return m_scheduler->get_config().enable_prefix_caching;
    }

    bool has_mrope_position_ids() const {
        bool has_mrope_position_ids = false;
        if (m_model_runner) {
            has_mrope_position_ids = m_model_runner->has_mrope_position_ids();
        }
        return has_mrope_position_ids;
    }

    // Returns the awaiting request with the given id, or nullptr if there is none.
    SequenceGroup::Ptr find_awaiting_request(uint64_t request_id) {
        std::lock_guard<std::mutex> lock{m_awaiting_requests_mutex};
        const auto found = std::find_if(m_awaiting_requests.begin(), m_awaiting_requests.end(),
                                        [request_id](const SequenceGroup::Ptr& request) {
                                            return request->get_request_id() == request_id;
                                        });
        return found == m_awaiting_requests.end() ? nullptr : *found;
    }

    size_t restore_awaiting_prefix(uint64_t request_id, size_t ceiling) {
        std::lock_guard<std::mutex> lock{m_awaiting_requests_mutex};
        for (const auto& group : m_awaiting_requests) {
            if (group->get_request_id() != request_id) {
                continue;
            }
            for (const auto& sequence : group->get_sequences()) {
                m_scheduler->free_sequence(sequence->get_id());
            }
            group->update_processed_tokens_num(0);
            if (m_scheduler->get_config().enable_prefix_caching) {
                m_scheduler->restore_cached_blocks(group, ceiling);
            }
            group->set_num_prefix_cache_hit_tokens(group->get_num_processed_tokens());
            return group->get_num_processed_tokens();
        }
        OPENVINO_THROW("Prefix restore requires an awaiting request: ", request_id);
    }

    UpdateRequestResult init_request_by_candidate(uint64_t request_id, const GeneratedSequences& candidates);

    RawPerfMetrics raw_perf_metrics;
    // Parts of the draft steps of a DFlash draft, one entry per step of raw_perf_metrics, which holds their backbone
    // forwards. The Markov head ones are recorded only for a draft with a Markov head.
    RawPerfMetrics dflash_markov_head_perf_metrics;
    RawPerfMetrics dflash_sampling_perf_metrics;

    void reset_draft_perf_metrics() {
        for (RawPerfMetrics* metrics :
             {&raw_perf_metrics, &dflash_markov_head_perf_metrics, &dflash_sampling_perf_metrics}) {
            *metrics = RawPerfMetrics{};
            metrics->m_inference_durations = {MicroSeconds(0.0f)};
        }
    }

    /**
     * @brief Enables/disables export of the model's `last_hidden_state`, delegating to the model runner.
     *        Shared by EAGLE3 and MTP hidden-state pairing.
     */
    void set_hidden_state_export_needed(bool is_needed) {
        if (m_model_runner) {
            m_model_runner->enable_hidden_state_export(is_needed);
            m_model_runner->enable_unscheduled_hidden_state_preservation(is_needed);
        }
    }

    /**
     * @brief Enables/disables import of the main model's hidden state into this (draft) model runner,
     *        used for the first draft forward in each speculative-decode step.
     */
    void set_hidden_state_import_needed(bool is_needed) {
        if (m_model_runner) {
            m_model_runner->enable_hidden_state_import(is_needed);
        }
    }

    /**
     * @brief Enables/disables use of the internally stored hidden state for the draft model runner,
     *        used for the 2nd..num_assistant draft forwards in each speculative-decode step.
     */
    void set_hidden_state_internal_needed(bool is_needed) {
        if (m_model_runner) {
            m_model_runner->enable_hidden_state_internal(is_needed);
        }
    }

protected:
    void finish_request(SequenceGroup::Ptr request);
    void _pull_awaiting_requests() override {};
    bool _can_publish_kv_only_completed_blocks() const override {
        return false;
    }

    // Synchronizes one request with the main model's tokens; the base runs the fast-draft update.
    virtual UpdateRequestResult update_draft_request(const SequenceGroup::Ptr& request,
                                                     const GeneratedSequences& candidates);
    // The pause rule of one multistep() iteration; the base runs the fast-draft rule.
    virtual bool should_pause_draft_generation(const SequenceGroup::Ptr& request, size_t generated_tokens_cnt) const;
    // True when the first draft forward of multistep() imports the main model's hidden state.
    virtual bool imports_main_hidden_state() const {
        return false;
    }

    // Steps shared by the per-strategy updates after the sequences are synchronized.
    void update_num_validated_tokens(const SequenceGroup::Ptr& request,
                                     const UpdateRequestResult& result,
                                     int num_tokens_needs_kv_update);
    void restore_hybrid_draft_prefix(const SequenceGroup::Ptr& request,
                                     const std::vector<Sequence::Ptr>& running_sequences,
                                     size_t num_processed_tokens);
};

}  // namespace ov::genai

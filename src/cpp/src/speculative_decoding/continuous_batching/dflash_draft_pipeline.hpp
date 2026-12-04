// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "speculative_decoding/continuous_batching/pipeline_impl.hpp"

namespace ov::genai {

namespace detail {

// Plans the DFlash draft window of a request whose tokens match the target's. The draft request's processed
// length is its committed rows, and the target has hidden states up to target_processed_tokens. With
// block_may_follow_prompt_rows (dynamic split fuse), the window of the last prompt rows also carries the first block.
DFlashDraftWindow make_dflash_draft_window(const SequenceGroup& request,
                                           size_t target_processed_tokens,
                                           size_t candidate_position_offset,
                                           bool block_may_follow_prompt_rows = false);

// The target's hidden-state rows up to its processed length. The target publishes the rows of all the tokens its
// forward ran, so after a rejection the rows of the removed candidates follow them.
size_t count_target_rows_up_to_processed_length(const GeneratedSequence& target);

}  // namespace detail

// The DFlash draft pipeline. It forwards each request's window once per step: update_request and multistep hand it
// to update_dflash_draft_request and dflash_draft_multistep.
class ContinuousBatchingPipeline::ContinuousBatchingForDFlashDecodingImpl
    : public ContinuousBatchingPipeline::ContinuousBatchingForSpeculativeDecodingImpl {
public:
    ContinuousBatchingForDFlashDecodingImpl() = default;

    ContinuousBatchingForDFlashDecodingImpl(const std::shared_ptr<ov::Model>& model,
                                            const Tokenizer& tokenizer,
                                            const GenerationConfig& generation_config,
                                            const SchedulerConfig& scheduler_config,
                                            const std::string& device,
                                            const ov::AnyMap& plugin_config,
                                            int64_t mask_token_id,
                                            size_t candidate_position_offset,
                                            std::shared_ptr<dflash_cb::CandidateSelector> candidate_selector)
        : ContinuousBatchingForSpeculativeDecodingImpl(model,
                                                       tokenizer,
                                                       generation_config,
                                                       scheduler_config,
                                                       device,
                                                       plugin_config,
                                                       false) {
        dflash_mode_enabled = true;
        enable_dflash_draft(mask_token_id, candidate_position_offset, std::move(candidate_selector));
    }

    ContinuousBatchingForDFlashDecodingImpl(const std::shared_ptr<ov::Model>& model,
                                            std::shared_ptr<InputsEmbedder> inputs_embedder,
                                            const Tokenizer& tokenizer,
                                            const GenerationConfig& generation_config,
                                            const SchedulerConfig& scheduler_config,
                                            const std::string& device,
                                            const ov::AnyMap& plugin_config,
                                            int64_t mask_token_id,
                                            size_t candidate_position_offset,
                                            std::shared_ptr<dflash_cb::CandidateSelector> candidate_selector)
        : ContinuousBatchingForSpeculativeDecodingImpl(model,
                                                       std::move(inputs_embedder),
                                                       tokenizer,
                                                       generation_config,
                                                       scheduler_config,
                                                       device,
                                                       plugin_config,
                                                       false) {
        dflash_mode_enabled = true;
        // The draft is a text model: sequential positions instead of the target's M-RoPE positions.
        m_model_runner->enable_mtp_draft_positions(true);
        enable_dflash_draft(mask_token_id, candidate_position_offset, std::move(candidate_selector));
    }

    // Only prompt blocks are published: the draft KV past the prompt holds mask and rewound block rows.
    // DFlashDecodingImpl restores the draft to at most the main's restored prefix when the request leaves the queue.
    void initialize_prefix_cache(const SequenceGroup::Ptr& group) override {
        for (const auto& sequence : group->get_sequences()) {
            sequence->set_prefix_cache_policy(group->get_prompt_len());
        }
    }

protected:
    bool _can_publish_kv_only_completed_blocks() const override {
        return true;
    }

    // A candidate selector gives the rows the sampler drafts from.
    void enable_dflash_draft(int64_t mask_token_id,
                             size_t candidate_position_offset,
                             std::shared_ptr<dflash_cb::CandidateSelector> candidate_selector) {
        m_dflash_mask_token_id = mask_token_id;
        m_dflash_candidate_position_offset = candidate_position_offset;
        m_dflash_candidate_selector = candidate_selector;
        m_dflash_block_may_follow_prompt_rows = m_scheduler->get_config().dynamic_split_fuse;
        m_model_runner->enable_dflash_draft(candidate_position_offset);
        if (candidate_selector) {
            candidate_selector->set_draft_request(m_model_runner->get_infer_request());
        }
        m_sampler->set_block_sampling(candidate_position_offset, std::move(candidate_selector));
    }
};

}  // namespace ov::genai

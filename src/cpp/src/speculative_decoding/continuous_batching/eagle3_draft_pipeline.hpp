// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <functional>

#include "speculative_decoding/continuous_batching/pipeline_impl.hpp"

namespace ov::genai {

class ContinuousBatchingPipeline::ContinuousBatchingForEagle3DecodingImpl
    : public ContinuousBatchingPipeline::ContinuousBatchingForSpeculativeDecodingImpl {
public:
    ContinuousBatchingForEagle3DecodingImpl() = default;

    ContinuousBatchingForEagle3DecodingImpl(const std::shared_ptr<ov::Model>& model,
                                            const Tokenizer& tokenizer,
                                            const GenerationConfig& generation_config,
                                            const SchedulerConfig& scheduler_config,
                                            const std::string& device,
                                            const ov::AnyMap& plugin_config,
                                            bool is_validation_mode_enabled)
        : ContinuousBatchingForSpeculativeDecodingImpl(model,
                                                       tokenizer,
                                                       generation_config,
                                                       scheduler_config,
                                                       device,
                                                       plugin_config,
                                                       is_validation_mode_enabled) {
        eagle_mode_enabled = true;
    };

    ContinuousBatchingForEagle3DecodingImpl(const std::shared_ptr<ov::Model>& model,
                                            std::shared_ptr<InputsEmbedder> inputs_embedder,
                                            const Tokenizer& tokenizer,
                                            const GenerationConfig& generation_config,
                                            const SchedulerConfig& scheduler_config,
                                            const std::string& device,
                                            const ov::AnyMap& plugin_config,
                                            bool is_validation_mode_enabled)
        : ContinuousBatchingForSpeculativeDecodingImpl(model,
                                                       std::move(inputs_embedder),
                                                       tokenizer,
                                                       generation_config,
                                                       scheduler_config,
                                                       device,
                                                       plugin_config,
                                                       is_validation_mode_enabled) {
        eagle_mode_enabled = true;
    };

    void step() override {
        // draft model may be disabled by num_assistant_tokens = 0
        if (!m_is_validation_mode_enabled) {
            m_batch_size = 0;
        }
        ContinuousBatchingForSpeculativeDecodingImpl::step();
    }

    bool is_requests_empty();

    /**
     * @brief Sets the draft-to-token (d2t) mapping for draft decoding.
     *
     * This function assigns the provided d2t constant to the sampler, if it exists,
     * by calling the sampler's set_d2t_for_decoding method. The d2t mapping is used
     * during the draft decoding process to tune the draft vocabs to match target vocabs.
     *
     * @param d2t A shared pointer to an ov::op::v0::Constant representing the draft-to-token mapping.
     */
    void set_d2t_for_draft_decoding(const std::shared_ptr<ov::op::v0::Constant>& d2t) {
        if (m_sampler) {
            m_sampler->set_d2t_for_decoding(d2t);
        }
    }

    void collect_block_update_info(const GeneratedRequests& main_generated_requests,
                                   std::vector<int32_t>& block_update_indices,
                                   std::vector<int32_t>& block_update_begins) const;

    ov::Tensor get_tensor_by_name(const std::string& name) {
        if (m_model_runner) {
            return m_model_runner->get_infer_request().get_tensor(name);
        }
        return {};
    }

    // Restores the deferred draft prefix under a main-aware hash identity, capped at `ceiling` draft
    // tokens. Binding the draft cache identity to the main model's image-aware prefix hash ensures a draft
    // block is reused only when the main model restored the same image-dependent context, preventing reuse
    // of draft blocks cached for a prompt with identical text but a different image.
    size_t restore_draft_prefix_with_identity(uint64_t request_id,
                                              size_t ceiling,
                                              const std::function<size_t(size_t, size_t)>& hash_provider) {
        std::lock_guard<std::mutex> lock{m_awaiting_requests_mutex};
        for (const auto& group : m_awaiting_requests) {
            if (group->get_request_id() != request_id) {
                continue;
            }
            for (const auto& sequence : group->get_sequences()) {
                sequence->set_prefix_cache_policy(group->get_prompt_len(), hash_provider);
            }
            if (m_scheduler->get_config().enable_prefix_caching) {
                m_scheduler->restore_cached_blocks(group, ceiling);
            }
            group->set_num_prefix_cache_hit_tokens(group->get_num_processed_tokens());
            return group->get_num_processed_tokens();
        }
        OPENVINO_THROW("Eagle3 draft prefix restore requires an awaiting request: ", request_id);
    }

protected:
    // Defer the draft (embeddings) prefix restore to align_request_pair_processed_prefix(), which binds the
    // draft cache identity to the main model's image-aware hash before restoring. Restoring here with the
    // draft's own image-blind text embeddings could reuse blocks produced for a different image.
    void initialize_prefix_cache(const SequenceGroup::Ptr& group) override {
        if (!m_is_validation_mode_enabled && m_model_input_type == ModelInputType::EMBEDDINGS) {
            return;
        }
        ContinuousBatchingImpl::initialize_prefix_cache(group);
    }

    // The embeddings draft gets a finite publication limit in restore_draft_prefix_with_identity(), so its
    // prompt blocks are allocated unpublished and must be published here to be reusable; the limit keeps
    // speculative tails unpublished. The main model keeps the speculative default and publishes inline.
    bool _can_publish_kv_only_completed_blocks() const override {
        return !m_is_validation_mode_enabled && m_model_input_type == ModelInputType::EMBEDDINGS;
    }
};

}  // namespace ov::genai

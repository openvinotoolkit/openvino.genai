// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "speculative_decoding/continuous_batching/pipeline_impl.hpp"

namespace ov::genai {

namespace detail {

struct MtpDraftUpdatePlan {
    size_t hidden_state_start = 0;
    size_t hidden_state_count = 0;
    size_t processed_tokens_to_rewind = 0;
    size_t num_tokens_to_validate = 0;
};

// Plans the first draft forward after target validation. The target hidden-state window contains
// one base token followed by all draft candidates; removed_draft_tokens is the rejected suffix.
MtpDraftUpdatePlan make_mtp_draft_update_plan(size_t main_hidden_state_len, size_t removed_draft_tokens);

}  // namespace detail

// EMBEDDINGS pipeline of the MTP draft model.
class ContinuousBatchingPipeline::ContinuousBatchingForMtpDecodingImpl
    : public ContinuousBatchingPipeline::ContinuousBatchingForSpeculativeDecodingImpl {
public:
    ContinuousBatchingForMtpDecodingImpl() = default;

    bool supports_embedding_prefix_verification() const override {
        return true;
    }

    void initialize_prefix_cache(const SequenceGroup::Ptr& group) override {
        for (const auto& sequence : group->get_sequences()) {
            sequence->set_prefix_cache_policy(group->get_prompt_len());
        }
    }

    bool _can_publish_kv_only_completed_blocks() const override {
        return true;
    }

    ContinuousBatchingForMtpDecodingImpl(const std::shared_ptr<ov::Model>& model,
                                         const std::shared_ptr<InputsEmbedder>& inputs_embedder,
                                         const Tokenizer& tokenizer,
                                         const GenerationConfig& generation_config,
                                         const SchedulerConfig& scheduler_config,
                                         const std::string& device,
                                         const ov::AnyMap& plugin_config)
        : ContinuousBatchingForSpeculativeDecodingImpl(model,
                                                       tokenizer,
                                                       generation_config,
                                                       scheduler_config,
                                                       device,
                                                       plugin_config) {
        validate_prefix_cache_support(scheduler_config);
        m_inputs_embedder = inputs_embedder;
        m_model_runner->set_inputs_embedder(inputs_embedder);
        m_model_input_type = ModelInputType::EMBEDDINGS;
    }

    void set_mtp_draft_positions_needed(bool is_needed) {
        if (m_model_runner) {
            m_model_runner->enable_mtp_draft_positions(is_needed);
        }
    }

protected:
    UpdateRequestResult update_draft_request(const SequenceGroup::Ptr& request,
                                             const GeneratedSequences& candidates) override;
    bool should_pause_draft_generation(const SequenceGroup::Ptr& request, size_t generated_tokens_cnt) const override;
    bool imports_main_hidden_state() const override {
        return true;
    }

    void validate_prefix_cache_support(const SchedulerConfig& scheduler_config) const {
        OPENVINO_ASSERT(!scheduler_config.enable_prefix_caching || !m_scheduler->has_linear_attention_cache(),
                "Prefix-enabled MTP draft pipelines with linear-attention state are not supported");
    }
};

}  // namespace ov::genai

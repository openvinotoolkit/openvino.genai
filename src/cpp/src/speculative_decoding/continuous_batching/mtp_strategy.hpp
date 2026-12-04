// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "fast_draft_strategy.hpp"
#include "visual_language/inputs_embedder.hpp"

namespace ov::genai {

// MTP strategy: draft consumes main last_hidden_state plus shifted token embeddings.
class ContinuousBatchingPipeline::MtpDecodingImpl : public ContinuousBatchingPipeline::SpeculativeDecodingImpl {
public:
    template <class Impl>
    friend std::vector<EncodedGenerationResult> generate_common(
        Impl*,
        const std::vector<ov::Tensor>&,
        const std::vector<GenerationConfig>&,
        const StreamerVariant&,
        std::optional<std::vector<ov::Tensor>>,
        std::optional<std::vector<std::pair<ov::Tensor, std::optional<int64_t>>>>,
        std::optional<std::vector<ov::Tensor>>,
        const std::optional<std::vector<std::unordered_map<std::string, ov::Tensor>>>&,
        GenerateStrategy&);

    MtpDecodingImpl(const ov::genai::ModelDesc& main_model_desc,
                    const ov::genai::ModelDesc& draft_model_desc,
                    const std::shared_ptr<InputsEmbedder>& inputs_embedder);

    std::vector<EncodedGenerationResult>
    generate(const std::vector<ov::Tensor>& input_ids,
             const std::vector<GenerationConfig>& sampling_params,
             const StreamerVariant& streamer,
             const std::optional<std::vector<std::pair<ov::Tensor, std::optional<int64_t>>>>& position_ids = std::nullopt,
             const std::optional<std::vector<ov::Tensor>>& prompt_ids = std::nullopt,
             const std::optional<std::vector<std::unordered_map<std::string, ov::Tensor>>>& lm_extra_inputs_list = std::nullopt) override;

    GenerationHandle add_request(uint64_t request_id,
                                 const ov::Tensor& input_ids,
                                 const ov::genai::GenerationConfig& sampling_params,
                                 std::optional<ov::Tensor> prompt_ids = std::nullopt,
                                 std::optional<std::unordered_map<std::string, ov::Tensor>> lm_extra_inputs = std::nullopt) override;

    GenerationHandle add_request(uint64_t request_id,
                                 const std::string& prompt,
                                 const ov::genai::GenerationConfig& sampling_params) override;

    class MainPipeline;

protected:
    MtpDecodingImpl() = default;
    static GenerationConfig make_draft_generation_config(const GenerationConfig& config);
    /// @brief Runs this instance on main with draft behind a DraftPipelineHook that pairs their restored prefixes.
    void use_mtp_hook(std::shared_ptr<MainPipeline> main, std::shared_ptr<ContinuousBatchingForMtpDecodingImpl> draft);
    /// @brief Restores the awaiting main request and its draft copy to the longest prefix both hold.
    void align_request_pair_processed_prefix(uint64_t request_id) override;
    /// @brief The prefix add_request() paired, which the main keeps when it pulls the request.
    size_t paired_prefix(const SequenceGroup::Ptr& main_request);
    MainPipeline& main_pipeline() const;
};

/// @brief The core main pipeline of MTP; it restores its prefix only when the draft copy can pair with it.
class ContinuousBatchingPipeline::MtpDecodingImpl::MainPipeline : public ContinuousBatchingPipeline::ContinuousBatchingImpl {
public:
    MainPipeline(const std::shared_ptr<ov::Model>& model,
                 const std::shared_ptr<InputsEmbedder>& inputs_embedder,
                 const Tokenizer& tokenizer,
                 const SchedulerConfig& scheduler_config,
                 const std::string& device,
                 const ov::AnyMap& properties,
                 const GenerationConfig& generation_config)
        : ContinuousBatchingImpl(model,
                                 inputs_embedder,
                                 tokenizer,
                                 scheduler_config,
                                 device,
                                 properties,
                                 generation_config,
                                 true) {}

    // add_request() restores the prefix of main and draft together, so that both land on one checkpoint.
    void initialize_prefix_cache(const SequenceGroup::Ptr& group) override {
        for (const auto& sequence : group->get_sequences()) {
            sequence->set_prefix_cache_policy(group->get_prompt_len());
        }
    }

    /// @brief Restores the awaiting request to its longest cached prefix of at most ceiling tokens.
    size_t restore_awaiting_prefix(const SequenceGroup::Ptr& request, size_t ceiling);

    bool is_prefix_caching_enabled() const {
        return m_scheduler->get_config().enable_prefix_caching;
    }

    bool has_linear_attention_cache() const {
        return m_scheduler->has_linear_attention_cache();
    }

protected:
    MainPipeline() = default;
};
}  // namespace ov::genai

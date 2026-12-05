// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>

#include "fast_draft_strategy.hpp"
#include "speculative_decoding/dflash_model_transforms.hpp"

namespace ov::genai {

// DFlash speculative decoding on continuous batching: the target validates candidates in a core pipeline and hands the
// hidden states of the requested layers to the draft hook; the draft proposes each request's candidates in one
// forward over the window [target hidden-state context rows ; seed + mask block rows].
class ContinuousBatchingPipeline::DFlashDecodingImpl : public ContinuousBatchingPipeline::SpeculativeDecodingImpl {
public:
    DFlashDecodingImpl(const ov::genai::ModelDesc& main_model_desc,
                       const ov::genai::ModelDesc& draft_model_desc,
                       const ov::genai::utils::dflash::DFlashRTInfo& rt_info);

    GenerationHandle add_request(uint64_t request_id,
                                 const ov::Tensor& input_ids,
                                 const ov::genai::GenerationConfig& sampling_params,
                                 std::optional<ov::Tensor> prompt_ids = std::nullopt,
                                 std::optional<std::unordered_map<std::string, ov::Tensor>> lm_extra_inputs = std::nullopt) override;

    GenerationHandle add_request(uint64_t request_id,
                                 const std::string& prompt,
                                 const ov::genai::GenerationConfig& sampling_params) override;

    std::vector<EncodedGenerationResult>
    generate(const std::vector<ov::Tensor>& input_ids,
             const std::vector<GenerationConfig>& sampling_params,
             const StreamerVariant& streamer,
             const std::optional<std::vector<std::pair<ov::Tensor, std::optional<int64_t>>>>& position_ids = std::nullopt,
             const std::optional<std::vector<ov::Tensor>>& prompt_ids = std::nullopt,
             const std::optional<std::vector<std::unordered_map<std::string, ov::Tensor>>>& lm_extra_inputs_list = std::nullopt) override;

protected:
    /// @brief Runs main with the DFlash draft behind a DraftPipelineHook.
    DFlashDecodingImpl(std::shared_ptr<ContinuousBatchingImpl> main,
                       std::shared_ptr<ContinuousBatchingForDFlashDecodingImpl> draft);
    void validate_request_config(const GenerationConfig& config) const;
    static GenerationConfig make_draft_generation_config(const GenerationConfig& config);

    // Read from the stateful target, since the core main exposes no linear-attention getter.
    bool m_target_has_linear_attention = false;

private:
    struct DFlashPipelines {
        std::shared_ptr<ContinuousBatchingImpl> main;
        std::shared_ptr<ContinuousBatchingForDFlashDecodingImpl> draft;
        bool target_has_linear_attention = false;
    };

    explicit DFlashDecodingImpl(DFlashPipelines pipelines);
    static DFlashPipelines create_pipelines(const ov::genai::ModelDesc& main_model_desc,
                                            const ov::genai::ModelDesc& draft_model_desc,
                                            ov::genai::utils::dflash::DFlashRTInfo rt_info);
};

}  // namespace ov::genai

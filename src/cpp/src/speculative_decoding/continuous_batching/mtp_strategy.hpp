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
        const std::vector<PreparedPrompt>&,
        const std::vector<GenerationConfig>&,
        const StreamerVariant&,
        GenerateStrategy&);

    MtpDecodingImpl(const ov::genai::ModelDesc& main_model_desc,
                    const ov::genai::ModelDesc& draft_model_desc);

    MtpDecodingImpl(const ov::genai::ModelDesc& main_model_desc,
                    const ov::genai::ModelDesc& draft_model_desc,
                    const std::shared_ptr<InputsEmbedder>& inputs_embedder);

    std::vector<EncodedGenerationResult>
    generate_prepared(const std::vector<PreparedPrompt>& prompts,
                      const std::vector<GenerationConfig>& sampling_params,
                      const StreamerVariant& streamer) override;

    GenerationHandle add_prepared_request(uint64_t request_id,
                                          const PreparedPrompt& prompt,
                                          const ov::genai::GenerationConfig& sampling_params) override;

    GenerationHandle add_request(uint64_t request_id,
                                 const ov::Tensor& input_ids,
                                 const ov::genai::GenerationConfig& sampling_params,
                                 std::optional<ov::Tensor> prompt_ids = std::nullopt,
                                 std::optional<std::unordered_map<std::string, ov::Tensor>> lm_extra_inputs = std::nullopt) override;

    GenerationHandle add_request(uint64_t request_id,
                                 const std::string& prompt,
                                 const ov::genai::GenerationConfig& sampling_params) override;

protected:
    MtpDecodingImpl() {
        m_model_input_type = ModelInputType::EMBEDDINGS;
    }
    static GenerationConfig make_draft_generation_config(const GenerationConfig& config);
    void enable_mtp_hidden_state_pairing();
    void align_request_pair_processed_prefix(uint64_t request_id) override;
};
}  // namespace ov::genai

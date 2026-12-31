// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "openvino/genai/continuous_batching_pipeline.hpp"
#include "continuous_batching/pipeline_impl.hpp"
#include "continuous_batching_for_prompt_lookup.hpp"
#include "speculative_decoding/speculative_decoding_metrics.hpp"
#include "utils.hpp"

namespace ov::genai {

class ContinuousBatchingPipeline::PromptLookupImpl : public ContinuousBatchingPipeline::IContinuousBatchingPipeline {
protected:
    std::shared_ptr<ContinuousBatchingForPromptLookupImpl> m_pipeline;
    SpeculativeDecodingMetrics m_sd_metrics;
    PerfMetrics m_perf_metrics;

    void drop_requests();

public:
    PromptLookupImpl(const std::shared_ptr<ov::Model>& model,
                     const Tokenizer& tokenizer,
                     const SchedulerConfig& scheduler_config,
                     const std::string& device,
                     const ov::AnyMap& properties,
                     const ov::genai::GenerationConfig& generation_config,
                     const ContinuousBatchingProperties& cb_properties = {}) {
        m_tokenizer = tokenizer;
        m_perf_metrics.raw_metrics.m_inference_durations = {{ MicroSeconds(0.0f) }};
        m_pipeline = std::make_shared<ContinuousBatchingForPromptLookupImpl>(
            model, tokenizer, scheduler_config, device, properties, generation_config, cb_properties);
        m_generation_config = m_pipeline->get_config();
    };

    PromptLookupImpl(const std::shared_ptr<ov::Model>& model,
                     const std::shared_ptr<InputsEmbedder>& embedder,
                     const Tokenizer& tokenizer,
                     const SchedulerConfig& scheduler_config,
                     const std::string& device,
                     const ov::AnyMap& properties,
                     const ov::genai::GenerationConfig& generation_config,
                     const ContinuousBatchingProperties& cb_properties = {}) {
        m_tokenizer = tokenizer;
        m_inputs_embedder = embedder;
        m_model_input_type = ModelInputType::EMBEDDINGS;
        m_embeddings_registry = std::make_shared<EmbeddingsRegistry>();
        m_perf_metrics.raw_metrics.m_inference_durations = {{MicroSeconds(0.0f)}};
        m_pipeline = std::make_shared<ContinuousBatchingForPromptLookupImpl>(model,
                                                                             m_inputs_embedder,
                                                                             m_tokenizer,
                                                                             scheduler_config,
                                                                             device,
                                                                             properties,
                                                                             generation_config,
                                                                             cb_properties);
        // The child resolves language-model LoRA overrides, including those on a GGUF VLM.
        m_generation_config = m_pipeline->get_config();
    };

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

    std::optional<AdapterConfig> get_pipeline_adapters() const override {
        return m_pipeline->get_pipeline_adapters();
    }

    bool has_non_finished_requests() override;

    void step() override;

    std::vector<EncodedGenerationResult>
    generate_prepared(const std::vector<PreparedPrompt>& prompts,
                      const std::vector<GenerationConfig>& sampling_params,
                      const StreamerVariant& streamer) override;

    SpeculativeDecodingMetrics get_metrics();
};

}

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

    // Held by step() and the PrefixCache calls, so they never change the cache while candidates are processed.
    std::mutex m_step_mutex;

    static void assert_in_flight_prefix_sharing_is_off(const SchedulerConfig& scheduler_config) {
        OPENVINO_ASSERT(!scheduler_config.share_in_flight_prefix,
                        "SchedulerConfig share_in_flight_prefix is not supported with prompt lookup decoding");
    }

public:
    PromptLookupImpl(const std::shared_ptr<ov::Model>& model,
                     const Tokenizer& tokenizer,
                     const SchedulerConfig& scheduler_config,
                     const std::string& device,
                     const ov::AnyMap& properties,
                     const ov::genai::GenerationConfig& generation_config) {
        assert_in_flight_prefix_sharing_is_off(scheduler_config);
        m_tokenizer = tokenizer;
        m_perf_metrics.raw_metrics.m_inference_durations = {{ MicroSeconds(0.0f) }};
        m_pipeline = std::make_shared<ContinuousBatchingForPromptLookupImpl>(model, tokenizer, scheduler_config, device, properties, generation_config);
    };

    PromptLookupImpl(const std::shared_ptr<ov::Model>& model,
                     const std::shared_ptr<InputsEmbedder>& embedder,
                     const Tokenizer& tokenizer,
                     const SchedulerConfig& scheduler_config,
                     const std::string& device,
                     const ov::AnyMap& properties,
                     const ov::genai::GenerationConfig& generation_config) {
        assert_in_flight_prefix_sharing_is_off(scheduler_config);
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
                                                                             generation_config);
    };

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

    PrefixCacheUpdateResult update_cache_retention(const CacheRetentionConfig& retention) override {
        std::lock_guard<std::mutex> lock{m_step_mutex};
        return m_pipeline->update_cache_retention(retention);
    }

    PrefixCacheUpdateResult release_cache_retention(const std::string& scope) override {
        std::lock_guard<std::mutex> lock{m_step_mutex};
        return m_pipeline->release_cache_retention(scope);
    }

    std::vector<EncodedGenerationResult>
    generate(const std::vector<ov::Tensor>& input_ids,
             const std::vector<GenerationConfig>& sampling_params,
             const StreamerVariant& streamer,
             const std::optional<std::vector<std::pair<ov::Tensor, std::optional<int64_t>>>>& position_ids = std::nullopt,
             const std::optional<std::vector<ov::Tensor>>& prompt_ids = std::nullopt,
             const std::optional<std::vector<std::unordered_map<std::string, ov::Tensor>>>& lm_extra_inputs_list = std::nullopt) override;

    SpeculativeDecodingMetrics get_metrics();
};

}

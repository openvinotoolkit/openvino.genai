// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <random>
#include "openvino/genai/continuous_batching_pipeline.hpp"
#include "continuous_batching/pipeline_impl.hpp"
#include "openvino/genai/speculative_decoding/perf_metrics.hpp"
#include "speculative_decoding/continuous_batching/draft_pipeline_hook.hpp"
#include "speculative_decoding/continuous_batching/pipeline_impl.hpp"
#include "speculative_decoding/continuous_batching/shared_kv_assistant_hook.hpp"
#include "speculative_decoding/speculative_decoding_metrics.hpp"
#include "utils.hpp"
#include "model_desc.hpp"

namespace ov::genai {
namespace detail {
inline constexpr uint32_t PROPOSAL_RNG_SEED_SALT = 0x9E3779B9U;

// Seed of the draft copy of a request (make_draft_sampling_params). It differs from the main request's seed so that
// the uniform draws accepting draft tokens are independent of the draws that proposed them.
inline std::mt19937::result_type proposal_rng_seed(size_t generation_seed) {
    return static_cast<std::mt19937::result_type>(generation_seed) ^ PROPOSAL_RNG_SEED_SALT;
}
}  // namespace detail

class ContinuousBatchingPipeline::SpeculativeDecodingImpl : public ContinuousBatchingPipeline::IContinuousBatchingPipeline {
public:
    SpeculativeDecodingImpl(const ov::genai::ModelDesc& main_model_desc, const ov::genai::ModelDesc& draft_model_desc);

    /// @brief Drafts with an assistant that reads the main KV cache in place instead of running a draft pipeline.
    static std::shared_ptr<SpeculativeDecodingImpl> create_with_shared_kv_assistant(
        const ov::genai::ModelDesc& main_model_desc,
        const ov::genai::ModelDesc& assistant_model_desc);

    GenerationHandle add_request(uint64_t request_id,
                                 const ov::Tensor& input_ids,
                                 const ov::genai::GenerationConfig& sampling_params,
                                 std::optional<ov::Tensor> prompt_ids = std::nullopt,
                                 std::optional<std::unordered_map<std::string, ov::Tensor>> lm_extra_inputs = std::nullopt) override;
    GenerationHandle add_request(uint64_t request_id,
                                 const std::string& prompt,
                                 const ov::genai::GenerationConfig& sampling_params) override;

    std::optional<AdapterConfig> get_pipeline_adapters() const override {
        return m_main_pipeline->get_pipeline_adapters();
    }

    bool has_non_finished_requests() override;

    void step() override;

    std::vector<EncodedGenerationResult>
    generate(const std::vector<ov::Tensor>& input_ids,
             const std::vector<GenerationConfig>& sampling_params,
             const StreamerVariant& streamer,
             const std::optional<std::vector<std::pair<ov::Tensor, std::optional<int64_t>>>>& position_ids = std::nullopt,
             const std::optional<std::vector<ov::Tensor>>& prompt_ids = std::nullopt,
             const std::optional<std::vector<std::unordered_map<std::string, ov::Tensor>>>& lm_extra_inputs_list = std::nullopt) override;

    SpeculativeDecodingMetrics get_speculative_decoding_metrics();
    SDPerModelsPerfMetrics& perf_metrics() { return m_perf_metrics; }
    SDPerModelsPerfMetrics const& perf_metrics() const { return m_perf_metrics; }

protected:
    struct Pipelines {
        std::shared_ptr<ContinuousBatchingImpl> main;
        std::shared_ptr<ContinuousBatchingForSpeculativeDecodingImpl> draft;
    };

    /// @brief Runs pipelines.main in validation mode with pipelines.draft behind a DraftPipelineHook.
    SpeculativeDecodingImpl(Pipelines pipelines, DraftPipelineHook::Callbacks callbacks, bool needs_hidden_states);
    /// @brief Runs main in validation mode with assistant_hook proposing its candidates.
    SpeculativeDecodingImpl(std::shared_ptr<ContinuousBatchingImpl> main,
                            std::shared_ptr<SharedKvAssistantHook> assistant_hook);

    // The core main validates the candidates that m_draft_hook or m_assistant_hook proposes.
    std::shared_ptr<ContinuousBatchingImpl> m_main_pipeline;
    // Both null with a shared-KV assistant.
    std::shared_ptr<ContinuousBatchingForSpeculativeDecodingImpl> m_draft_pipeline;
    std::shared_ptr<DraftPipelineHook> m_draft_hook;
    // Null with a draft pipeline.
    std::shared_ptr<SharedKvAssistantHook> m_assistant_hook;
    // The draft side of the metrics, from whichever hook proposes.
    std::shared_ptr<IDraftMetrics> m_draft_metrics;
    // Metrics
    SpeculativeDecodingMetrics m_sd_metrics;
    ov::genai::SDPerModelsPerfMetrics m_perf_metrics;

    // Keeps add_request, step and the metrics getter apart, and so draft add_request and the draft forward inside
    // the main step.
    std::mutex m_step_mutex;

    /// @brief Runs a generate() whose strategy already checked the streamer and completed the configs.
    std::vector<EncodedGenerationResult> generate_requests(
        const std::vector<ov::Tensor>& input_ids,
        const std::vector<GenerationConfig>& sampling_params,
        const std::shared_ptr<ThreadedStreamerWrapper>& streamer_ptr,
        const std::optional<std::vector<std::pair<ov::Tensor, std::optional<int64_t>>>>& position_ids,
        const std::optional<std::vector<ov::Tensor>>& prompt_ids,
        const std::optional<std::vector<std::unordered_map<std::string, ov::Tensor>>>& lm_extra_inputs_list);
    /// @brief Removes a request that add_request() queued from the main and the draft. Callers hold m_step_mutex.
    void discard_request(uint64_t request_id);

    static int64_t compute_rope_delta(const ov::Tensor& position_ids);
    // The draft copy of a request never stops on its own, and it samples from a stream independent of the
    // main request's, whose draws accept or reject the drafted tokens. A sampled draft requests no log-probs.
    static GenerationConfig make_draft_sampling_params(const GenerationConfig& sampling_params);
    static std::pair<ov::genai::SchedulerConfig, ov::genai::SchedulerConfig> init_speculative_models(
        const ov::genai::ModelDesc& main_model_desc,
        const ov::genai::ModelDesc& draft_model_desc);

private:
    static Pipelines create_pipelines(const ov::genai::ModelDesc& main_model_desc,
                                      const ov::genai::ModelDesc& draft_model_desc);
    void reset_generate_metrics();
    /// @brief Copies the draft-side metrics into m_perf_metrics at the end of generate().
    void copy_draft_metrics();
    /// @brief The hook's per-request metrics with this instance's totals. Callers hold m_step_mutex.
    SpeculativeDecodingMetrics merged_sd_metrics() const;
};

}  // namespace ov::genai

// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <filesystem>
#include <limits>
#include <memory>
#include <condition_variable>
#include <mutex>
#include <string>
#include <vector>

#include "automatic_speech_recognition/models/qwen3-asr/pipeline_base.hpp"
#include "openvino/genai/continuous_batching_pipeline.hpp"
#include "openvino/genai/visual_language/pipeline.hpp"

namespace ov::genai {

/**
 * @brief Runs Qwen3-ASR split export (audio encoder, text embeddings and language model) through
 * ContinuousBatchingPipeline with PagedAttention backend. infer() submits its audio chunks as requests and steps
 * them cooperatively with any other concurrent infer() call, so concurrent streaming sessions (and a streaming
 * session alongside a generate() call's decode of one chunk) share one batch. infer_exclusive(), used for a plain
 * generate() call, instead runs its chunks through ContinuousBatchingPipeline::generate() directly, which requires
 * sole use of the pipeline for its duration -- so it cannot run at the same time as any infer() call, streaming or
 * not. Only concurrent infer() calls may share this pipeline.
 */
class Qwen3ASRContinuousBatchingAdapter : public Qwen3ASRPipelineBase {
public:
    Qwen3ASRContinuousBatchingAdapter(const std::filesystem::path& models_path,
                                      const std::string& device,
                                      const ov::AnyMap& properties);

    size_t max_streaming_sessions() const override {
        return std::numeric_limits<size_t>::max();
    }

private:
    ContinuousBatchingPipeline m_impl;
    std::atomic<uint64_t> m_next_request_id{0};
    // Serializes infer()'s add_request() and the embedder history reset that follows it.
    std::mutex m_prompt_preparation_mutex;
    // ContinuousBatchingPipeline::step() must not run concurrently. m_stepping marks a step in progress;
    // m_step_cv is notified after every step so that each waiting infer() call re-checks its own requests.
    std::mutex m_step_mutex;
    std::condition_variable m_step_cv;
    bool m_stepping = false;
    // Both guarded by m_step_mutex. infer() requires m_active_exclusive_calls == 0 before registering itself in
    // m_active_streaming_calls; infer_exclusive() requires both counters to be 0 before registering itself in
    // m_active_exclusive_calls. This keeps a generate() call (infer_exclusive()) and a streaming decode (infer())
    // mutually exclusive on this pipeline, while letting any number of infer() calls run concurrently with
    // each other.
    size_t m_active_streaming_calls = 0;
    size_t m_active_exclusive_calls = 0;

    std::vector<std::string> infer(const std::vector<AudioChunk>& chunks,
                                   const ASRGenerationConfig& config,
                                   ASRPerfMetrics& perf_metrics,
                                   const std::shared_ptr<StreamerBase>& streamer,
                                   const std::string& streaming_prefix = "") override;

    std::vector<std::string> infer_exclusive(const std::vector<AudioChunk>& chunks,
                                             const ASRGenerationConfig& config,
                                             ASRPerfMetrics& perf_metrics,
                                             const std::shared_ptr<StreamerBase>& streamer,
                                             const std::string& streaming_prefix = "") override;
};

/**
 * @brief Runs Qwen3-ASR split export through VLMPipeline with SDPA backend. Audio chunks are transcribed sequentially.
 * A single VLMPipeline instance is not safe for concurrent use -- it resets its shared language-model request and
 * embedder cache at the start of each call -- so infer() rejects an overlapping call (whether another streaming
 * decode or a plain generate() call) with an exception rather than letting them corrupt each other's state.
 */
class Qwen3ASRVLMPipelineAdapter : public Qwen3ASRPipelineBase {
public:
    Qwen3ASRVLMPipelineAdapter(const std::filesystem::path& models_path,
                               const std::string& device,
                               const ov::AnyMap& properties);

private:
    // VLMPipeline is created before Qwen3ASRPipelineBase to share its tokenizer.
    Qwen3ASRVLMPipelineAdapter(const std::filesystem::path& models_path,
                               std::unique_ptr<VLMPipeline> impl,
                               const ov::AnyMap& properties);

    std::unique_ptr<VLMPipeline> m_impl;
    // Guards against two calls (streaming or exclusive -- infer() is the only entry point for both on this
    // backend) running on m_impl at the same time. See the class comment for why that's unsafe.
    std::mutex m_infer_mutex;
    size_t m_active_infer_calls = 0;

    std::vector<std::string> infer(const std::vector<AudioChunk>& chunks,
                                   const ASRGenerationConfig& config,
                                   ASRPerfMetrics& perf_metrics,
                                   const std::shared_ptr<StreamerBase>& streamer,
                                   const std::string& streaming_prefix = "") override;
};

/**
 * @brief Create Qwen3-ASR split export pipeline for the requested attention backend. PagedAttention backend is used
 * by default and falls back to SDPA if it isn't available, unless PagedAttention is explicitly requested.
 */
std::unique_ptr<ASRPipelineImplBase> create_qwen3_asr_split_pipeline(const std::filesystem::path& models_path,
                                                                     const std::string& device,
                                                                     const ov::AnyMap& properties);

}  // namespace ov::genai

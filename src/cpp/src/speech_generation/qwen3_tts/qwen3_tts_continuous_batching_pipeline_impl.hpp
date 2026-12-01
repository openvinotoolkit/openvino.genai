// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>
#include <memory>
#include <string>

#include "openvino/genai/continuous_batching_pipeline.hpp"
#include "speech_generation/text2speech_continuous_batching_pipeline_impl.hpp"

namespace ov {
namespace genai {

// Thin adapter from Text2SpeechContinuousBatchingPipelineImpl's interface onto the friended
// ContinuousBatchingPipeline::Qwen3TTSContinuousBatchingImpl engine.
class Qwen3TTSContinuousBatchingPipelineImpl : public Text2SpeechContinuousBatchingPipelineImpl {
public:
    Qwen3TTSContinuousBatchingPipelineImpl(const std::filesystem::path& models_path,
                                          const SchedulerConfig& scheduler_config,
                                          const std::string& device,
                                          const ov::AnyMap& properties);

    SpeechGenerationHandle add_request(uint64_t request_id,
                                       const std::string& text,
                                       const ov::Tensor& speaker_embedding,
                                       const SpeechGenerationConfig& generation_config) override;
    // Like add_request(), but the handle receives audio incrementally: each SpeechGenerationHandle::read()
    // returns the chunk(s) decoded since the previous read (chunking per generation_config.audio_chunk_*).
    SpeechGenerationHandle add_streaming_request(uint64_t request_id,
                                                 const std::string& text,
                                                 const ov::Tensor& speaker_embedding,
                                                 const SpeechGenerationConfig& generation_config);
    void prepare_shared_voice_inputs(ov::Tensor& speaker_embedding,
                                    SpeechGenerationConfig& generation_config);

    void step() override;
    bool has_non_finished_requests() const override;
    ov::Shape get_speaker_embedding_shape() const override;
    uint32_t get_output_sample_rate() const override;

    // The engine, for the input-streaming session (Qwen3TTSCBStreamingSessionImpl), which drives it with step().
    ContinuousBatchingPipeline::Qwen3TTSContinuousBatchingImpl& engine() {
        return *m_impl;
    }

private:
    std::shared_ptr<ContinuousBatchingPipeline::Qwen3TTSContinuousBatchingImpl> m_impl;
};

}  // namespace genai
}  // namespace ov

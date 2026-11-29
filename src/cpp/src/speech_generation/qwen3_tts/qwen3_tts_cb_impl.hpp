// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "continuous_batching/pipeline_impl.hpp"
#include "openvino/genai/speech_generation/speech_generation_config.hpp"
#include "openvino/genai/tokenizer.hpp"
#include "speech_generation/qwen3_tts/qwen3_tts_codec_engine.hpp"
#include "speech_generation/text2speech_pipeline_impl.hpp"

namespace ov::genai {

// Qwen3-TTS with the talker on continuous batching (PagedAttention): all texts of one generate() call run as one batch,
// and Qwen3TTSStepHook does the codec work of every frame.
class Qwen3TTSContinuousBatchingImpl : public Text2SpeechPipelineImpl {
public:
    /// @param properties Plugin properties, without ATTENTION_BACKEND; a scheduler_config entry configures the talker.
    Qwen3TTSContinuousBatchingImpl(const std::filesystem::path& models_path,
                                   const std::string& device,
                                   const ov::AnyMap& properties,
                                   const Tokenizer& tokenizer);

    Text2SpeechDecodedResults generate(const std::vector<std::string>& texts,
                                       const ov::Tensor& speaker_embedding,
                                       const SpeechGenerationConfig& generation_config) override;

    ov::Shape get_speaker_embedding_shape() const override;

private:
    std::shared_ptr<Qwen3TTSCodecEngine> m_engine;
    std::shared_ptr<ContinuousBatchingPipeline::ContinuousBatchingImpl> m_talker;
};

}  // namespace ov::genai

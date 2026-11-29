// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include "openvino/genai/perf_metrics.hpp"
#include "openvino/genai/speech_generation/speech_generation_config.hpp"
#include "openvino/genai/tokenizer.hpp"
#include "speech_generation/qwen3_tts/qwen3_tts_codec_engine.hpp"
#include "speech_generation/text2speech_pipeline_impl.hpp"

namespace ov {
namespace genai {

// The talker inputs of one text.
struct Qwen3TTSTextPrefill {
    Qwen3TTSCodecEngine::PrefillResult prefill;
    /// @brief Reference codes of an ICL voice clone, else empty.
    ov::Tensor ref_codec_ids;
};

// The talker inputs of one generate() call, shared by every talker backend.
struct Qwen3TTSResolvedInputs {
    std::vector<Qwen3TTSTextPrefill> texts;
    /// @brief Resolved speaker embedding to surface in the result, else empty.
    ov::Tensor speaker_embedding;
    /// @brief Resolved reference codes of an ICL voice clone to surface in the result, else empty.
    ov::Tensor ref_codec_ids;
    std::vector<MicroSeconds> tokenization_durations;
};

/// @brief Checks the voice inputs of the model type and builds the talker prefill of every text.
Qwen3TTSResolvedInputs resolve_qwen3_tts_inputs(Qwen3TTSCodecEngine& engine,
                                                const std::vector<std::string>& texts,
                                                const ov::Tensor& speaker_embedding,
                                                const SpeechGenerationConfig& generation_config);

// SDPA/stateful driver for the Qwen3-TTS talker. Codec work lives in Qwen3TTSCodecEngine so that
// alternate talker backends can reuse it without duplicating model-specific logic.
class Qwen3TTSImpl : public Text2SpeechPipelineImpl {
public:
    Qwen3TTSImpl(const std::filesystem::path& models_path,
                 const std::string& device,
                 const ov::AnyMap& properties,
                 const Tokenizer& tokenizer);

    Text2SpeechDecodedResults generate(const std::vector<std::string>& texts,
                                       const ov::Tensor& speaker_embedding,
                                       const SpeechGenerationConfig& generation_config) override;

    ov::Shape get_speaker_embedding_shape() const override;

private:
    ov::Tensor infer_talker(const ov::Tensor& inputs_embeds,
                            const ov::Tensor& attention_mask,
                            const ov::Tensor& position_ids,
                            bool reset_state);

    Text2SpeechDecodedResults decode_from_prefill(const ov::Tensor& talker_prefill,
                                                  const ov::Tensor& tts_pad,
                                                  const ov::Tensor& trailing_text_hidden,
                                                  const SpeechGenerationConfig& generation_config,
                                                  const std::vector<bool>& suppress_tokens,
                                                  const ov::Tensor& ref_codec_ids = ov::Tensor{});

    Qwen3TTSCodecEngine m_engine;
    ov::InferRequest m_talker;

    mutable int64_t m_talker_prefill_tokens = 0;
};

}  // namespace genai
}  // namespace ov

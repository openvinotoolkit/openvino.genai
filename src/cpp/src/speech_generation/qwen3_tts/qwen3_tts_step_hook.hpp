// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>
#include <optional>
#include <set>
#include <vector>

#include "continuous_batching/step_hook.hpp"
#include "openvino/genai/speech_generation/speech_generation_config.hpp"
#include "speech_generation/qwen3_tts/qwen3_tts_codec_engine.hpp"

namespace ov::genai {

/// @brief The speech of one finished, stopped or cancelled Qwen3-TTS request.
struct Qwen3TTSSpeechResult {
    /// @brief f32 [num_samples].
    ov::Tensor waveform;
    /// @brief FINISHED, STOP or CANCEL.
    GenerationStatus status;
};

/// @brief What the driver resolved for one text; after_remove_request() stores the result.
struct Qwen3TTSPayload final : StepRequestPayload {
    /// @param ref_codec_ids Reference codes of an ICL voice clone, else empty.
    Qwen3TTSPayload(Qwen3TTSCodecEngine::PrefillResult prefill,
                    SpeechGenerationConfig config,
                    ov::Tensor ref_codec_ids);

    const Qwen3TTSCodecEngine::PrefillResult prefill;
    const SpeechGenerationConfig config;
    const ov::Tensor ref_codec_ids;
    /// @brief Set once the request finished, stopped or was cancelled.
    std::optional<Qwen3TTSSpeechResult> result;
    /// @brief FAILED or IGNORED once the pipeline dropped the request without speech.
    std::optional<GenerationStatus> dropped_status;
};

/// @brief Qwen3-TTS on a continuous batching talker: the sampler draws code 0 of a frame, the hook predicts the other
/// code groups and feeds the frame back as the next talker input. Requests without a Qwen3TTSPayload are not taken.
class Qwen3TTSStepHook : public IStepHook {
public:
    explicit Qwen3TTSStepHook(std::shared_ptr<Qwen3TTSFrameCodec> codec);

    std::unique_ptr<StepRequestState> before_add_request(StepRequestInputs& request,
                                                         const std::shared_ptr<StepRequestPayload>& payload) override;
    void after_remove_request(StepRequestState& state, GenerationStatus status) override;
    std::vector<RequestOutcome> after_sampling(const std::vector<SequenceGroup::Ptr>& requests) override;

private:
    struct RequestState;

    static RequestState& as_request_state(StepRequestState& state);

    /// @brief Makes the frame of the code 0 request sampled this step, and the speech once the request ends. A codec
    /// exception fails only this request.
    RequestOutcome after_frame(const SequenceGroup& request);

    /// @brief Predicts the other code groups of the frame and its next talker input, or ends the request.
    RequestOutcome next_frame(RequestState& state, const Sequence& sequence);

    /// @brief The waveform of the kept frames.
    ov::Tensor decode(const RequestState& state);

    // The codec is not thread-safe and has one code predictor request; the hook calls it only from the step thread.
    std::shared_ptr<Qwen3TTSFrameCodec> m_codec;
    std::set<int64_t> m_suppressed_token_ids;
};

}  // namespace ov::genai

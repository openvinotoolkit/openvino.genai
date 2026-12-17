// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "speech_generation/qwen3_tts/qwen3_tts_step_hook.hpp"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <random>
#include <string>
#include <utility>

#include "logger.hpp"
#include "speech_generation/qwen3_tts/qwen3_tts_utils.hpp"

namespace ov::genai {

namespace {

/// @brief The message of the exception being handled.
std::string current_exception_message() {
    try {
        throw;
    } catch (const std::exception& error) {
        return error.what();
    } catch (...) {
        return "unknown exception";
    }
}

/// @brief The talker hidden state [1, 1, hidden_size] of the last scheduled token; a view that lives as long as the
/// hidden state of sequence.
ov::Tensor last_hidden_row(const Sequence& sequence) {
    const ov::Tensor hidden_state = sequence.get_hidden_state();
    OPENVINO_ASSERT(hidden_state && hidden_state.is_continuous() && hidden_state.get_element_type() == ov::element::f32,
                    "Qwen3-TTS needs the f32 hidden states of the talker");
    const size_t hidden_size = hidden_state.get_shape().back();
    return ov::Tensor(ov::element::f32,
                      {1, 1, hidden_size},
                      hidden_state.data<float>() + hidden_state.get_size() - hidden_size);
}

/// @brief Frames a request may keep. Like Qwen3TTSImpl::decode_from_prefill(), it drops the frame sampled at the length
/// cap: Hugging Face generate() predicts a frame's other code groups only on the next forward call.
size_t frame_cap(const SpeechGenerationConfig& config) {
    size_t max_steps = config.get_max_new_tokens();
    if (max_steps == SIZE_MAX) {
        max_steps = 2048;
    }
    return max_steps > 0 ? max_steps - 1 : 0;
}

ov::Tensor to_tensor(const std::vector<float>& waveform) {
    ov::Tensor tensor(ov::element::f32, {waveform.size()});
    std::copy(waveform.begin(), waveform.end(), tensor.data<float>());
    return tensor;
}

}  // namespace

Qwen3TTSPayload::Qwen3TTSPayload(Qwen3TTSCodecEngine::PrefillResult prefill,
                                 SpeechGenerationConfig config,
                                 ov::Tensor ref_codec_ids)
    : prefill(std::move(prefill)),
      config(std::move(config)),
      ref_codec_ids(std::move(ref_codec_ids)) {}

struct Qwen3TTSStepHook::RequestState final : StepRequestState {
    RequestState(std::shared_ptr<Qwen3TTSPayload> payload, size_t prefill_len)
        : payload(std::move(payload)),
          rng(this->payload->config.rng_seed != 0 ? static_cast<uint32_t>(this->payload->config.rng_seed)
                                                  : std::random_device{}()),
          max_frames(frame_cap(this->payload->config)),
          position(prefill_len) {}

    std::shared_ptr<Qwen3TTSPayload> payload;
    /// @brief Draws the code predictor samples of this request only.
    std::mt19937 rng;
    const size_t max_frames;
    size_t frames = 0;
    /// @brief Absolute position of the next talker input.
    size_t position;
    /// @brief All code groups of the kept frames, frame after frame.
    std::vector<int64_t> codes;
    /// @brief Set once after_sampling() ended the request; after_remove_request() hands it to the payload.
    std::optional<Qwen3TTSSpeechResult> result;
};

Qwen3TTSStepHook::Qwen3TTSStepHook(std::shared_ptr<Qwen3TTSFrameCodec> codec) : m_codec(std::move(codec)) {
    OPENVINO_ASSERT(m_codec, "Qwen3-TTS step hook needs a codec");
    const std::vector<bool> suppressed = m_codec->compute_suppress_tokens();
    for (size_t token = 0; token < suppressed.size(); ++token) {
        if (suppressed[token]) {
            m_suppressed_token_ids.insert(static_cast<int64_t>(token));
        }
    }
}

Qwen3TTSStepHook::RequestState& Qwen3TTSStepHook::as_request_state(StepRequestState& state) {
    // Only before_add_request() of the hook installed on a pipeline creates the step states of its requests.
    return static_cast<RequestState&>(state);
}

std::unique_ptr<StepRequestState> Qwen3TTSStepHook::before_add_request(
    StepRequestInputs& request,
    const std::shared_ptr<StepRequestPayload>& payload) {
    if (!payload) {
        return nullptr;
    }
    auto tts_payload = std::dynamic_pointer_cast<Qwen3TTSPayload>(payload);
    OPENVINO_ASSERT(tts_payload, "The Qwen3-TTS step hook got a step payload that is not Qwen3-TTS");
    const ov::Tensor& talker_prefill = tts_payload->prefill.talker_prefill;
    OPENVINO_ASSERT(talker_prefill && talker_prefill.get_element_type() == ov::element::f32 &&
                        talker_prefill.get_shape().size() == 3 && talker_prefill.get_shape()[0] == 1 &&
                        talker_prefill.get_shape()[1] > 0,
                    "Qwen3-TTS talker prefill must be f32 [1, n, hidden_size] with n > 0");
    // The prefill replaces the inputs, so ids of the old prompt would no longer match it.
    OPENVINO_ASSERT(!request.prompt_ids, "A Qwen3-TTS request takes no prompt ids");
    const size_t prefill_len = talker_prefill.get_shape()[1];

    request.inputs = talker_prefill;
    request.position_ids = qwen3_tts::make_position_ids_prefill(prefill_len);
    request.sampling_overrides.suppressed_token_ids = m_suppressed_token_ids;
    return std::make_unique<RequestState>(std::move(tts_payload), prefill_len);
}

void Qwen3TTSStepHook::after_remove_request(StepRequestState& step_state,
                                            const SequenceGroup::Ptr&,
                                            GenerationStatus status) {
    if (status == GenerationStatus::FAILED || status == GenerationStatus::IGNORED) {
        // FAILED may run no model, and the driver throws on IGNORED before reading a result, so a decode is wasted.
        GENAI_DEBUG("Qwen3-TTS request ends without speech, status %d", static_cast<int>(status));
        return;
    }
    auto& state = as_request_state(step_state);
    if (!state.result) {
        // Only a request whose handle was stopped or cancelled from outside is still running: after_sampling() decodes
        // the others.
        state.result = Qwen3TTSSpeechResult{decode(state), status};
    }
    state.result->status = status;
    state.payload->result = std::move(state.result);
}

std::vector<IStepHook::RequestOutcome> Qwen3TTSStepHook::after_sampling(
    const std::vector<SequenceGroup::Ptr>& requests) {
    std::vector<RequestOutcome> outcomes;
    outcomes.reserve(requests.size());
    // One request at a time: the code predictor is reshaped to a static batch of 1 with a host-side KV cache.
    for (const auto& request : requests) {
        outcomes.push_back(after_frame(*request));
    }
    return outcomes;
}

IStepHook::RequestOutcome Qwen3TTSStepHook::after_frame(const SequenceGroup& request) {
    auto* const step_state = request.get_step_state();
    OPENVINO_ASSERT(step_state, "Qwen3-TTS request ", request.get_request_id(), " has no step state");
    auto& state = as_request_state(*step_state);
    const auto& sequence = request.get_sequences().front();
    // The sampler already appended code 0 of this frame.
    OPENVINO_ASSERT(state.frames + 1 == sequence->get_generated_len(),
                    "Qwen3-TTS state is out of step with its sequence: ",
                    state.frames + 1,
                    " frames, ",
                    sequence->get_generated_len(),
                    " tokens");
    try {
        auto outcome = next_frame(state, *sequence);
        if (outcome.ending || sequence->has_finished()) {
            // The speech is final before the handle reports the end, and a decode error fails only this request.
            state.result = Qwen3TTSSpeechResult{decode(state), GenerationStatus::FINISHED};
        }
        return outcome;
    } catch (...) {
        GENAI_WARN("Qwen3-TTS request %lu fails: %s",
                   static_cast<unsigned long>(request.get_request_id()),
                   current_exception_message().c_str());
        RequestOutcome failure;
        failure.error = std::current_exception();
        return failure;
    }
}

IStepHook::RequestOutcome Qwen3TTSStepHook::next_frame(RequestState& state, const Sequence& sequence) {
    RequestOutcome outcome;
    const int64_t token = sequence.get_generated_ids().back();
    if (token == m_codec->codec_eos_token_id()) {
        outcome.ending = Ending{GenerationStatus::FINISHED, GenerationFinishReason::STOP};
        return outcome;
    }
    // The sampler's own end, or a cap of zero frames, keeps no frame for this token.
    if (sequence.has_finished() || state.frames == state.max_frames) {
        if (!sequence.has_finished()) {
            outcome.ending = Ending{GenerationStatus::FINISHED, GenerationFinishReason::LENGTH};
        }
        return outcome;
    }
    const auto& payload = *state.payload;
    const auto groups = m_codec->generate_codec_groups(last_hidden_row(sequence), token, payload.config, state.rng);
    state.codes.insert(state.codes.end(), groups.begin(), groups.end());
    const size_t step = state.frames++;
    if (state.frames == state.max_frames) {
        outcome.ending = Ending{GenerationStatus::FINISHED, GenerationFinishReason::LENGTH};
        return outcome;
    }
    outcome.next_embedding = m_codec->make_next_talker_embedding(groups,
                                                                 step,
                                                                 payload.prefill.tts_pad,
                                                                 payload.prefill.trailing_text_hidden,
                                                                 payload.config.non_streaming_mode);
    outcome.position_ids = qwen3_tts::make_position_ids_decode(state.position++);
    return outcome;
}

ov::Tensor Qwen3TTSStepHook::decode(const RequestState& state) {
    const auto& payload = *state.payload;
    return to_tensor(payload.ref_codec_ids
                         ? m_codec->decode_speech_tokenizer_with_reference(payload.ref_codec_ids, state.codes)
                         : m_codec->decode_speech_tokenizer(state.codes));
}

}  // namespace ov::genai

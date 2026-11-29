// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "visual_language/lfm3_omni/speech_step_hook.hpp"

#include <algorithm>
#include <exception>
#include <set>
#include <string>
#include <utility>

#include "logger.hpp"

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

StreamingStatus text_stream_status(const LFM3SpeechPayload& payload) {
    return payload.text_streamer ? payload.text_streamer->get_status() : StreamingStatus::RUNNING;
}

/// @brief The hidden state [1, hidden_size] of the last scheduled token, the one the next slot follows; a view that
/// lives as long as the hidden state of sequence.
ov::Tensor last_hidden_row(const Sequence& sequence) {
    const ov::Tensor hidden_state = sequence.get_hidden_state();
    OPENVINO_ASSERT(hidden_state && hidden_state.is_continuous() && hidden_state.get_element_type() == ov::element::f32,
                    "LFM3-Omni speech needs the f32 hidden states of the language model");
    const auto& shape = hidden_state.get_shape();
    OPENVINO_ASSERT(!shape.empty() && hidden_state.get_size() > 0,
                    "LFM3-Omni speech needs a non-empty hidden state, got shape ",
                    shape);
    const size_t hidden_size = shape.back();
    return ov::Tensor(ov::element::f32,
                      {1, hidden_size},
                      hidden_state.data<float>() + hidden_state.get_size() - hidden_size);
}

}  // namespace

LFM3SpeechPayload::LFM3SpeechPayload(LFM3SpeechRequest request,
                                     SpeechStreamerGuard& speech_streamer,
                                     std::shared_ptr<ThreadedStreamerWrapper> text_streamer)
    : request(std::move(request)),
      speech_streamer(speech_streamer),
      text_streamer(std::move(text_streamer)) {}

LFM3SpeechPayload::~LFM3SpeechPayload() {
    try {
        end_inline_streamer();
    } catch (...) {
        GENAI_WARN("Text streamer end() failed during speech cleanup");
    }
}

void LFM3SpeechPayload::end_inline_streamer() {
    if (auto streamer = std::exchange(inline_streamer, nullptr)) {
        streamer->end();
    }
}

void LFM3SpeechPayload::finish_generation(EncodedGenerationResult& generation) {
    if (!result) {
        return;
    }
    if (text_streamer) {
        text_streamer->end();
        const auto status = text_streamer->get_status();
        if (status != StreamingStatus::RUNNING && generation.m_status == GenerationStatus::FINISHED) {
            generation.m_status = status == StreamingStatus::CANCEL ? GenerationStatus::CANCEL : GenerationStatus::STOP;
            const auto reason = status == StreamingStatus::TOOL_CALL_STOP ? GenerationFinishReason::TOOL_CALL
                                                                         : GenerationFinishReason::STOP;
            std::fill(generation.m_finish_reasons.begin(), generation.m_finish_reasons.end(), reason);
            // A late cancel can discard undelivered audio. Chunks already sent to a streamer cannot be taken back.
            if (status == StreamingStatus::CANCEL && !is_speech_streamer_active(speech_streamer.streamer())) {
                result->waveform = {};
            }
        }
    }
    speech_streamer.end();
    if (!generation.m_generation_ids.empty()) {
        generation.m_generation_ids.front() = std::move(result->text_tokens);
        generation.m_scores.front() = result->text_log_prob;
    }
}

struct LFM3SpeechStepHook::RequestState final : StepRequestState {
    RequestState(const LFM3SpeechModelConfig& config, std::shared_ptr<LFM3SpeechPayload> payload)
        : payload(std::move(payload)),
          speech(config, this->payload->request, this->payload->speech_streamer.streamer()) {}

    std::shared_ptr<LFM3SpeechPayload> payload;
    LFM3SpeechState speech;
    /// @brief Set once the speech decode ended; after_remove_request() hands it to the payload.
    std::optional<LFM3SpeechResult> result;
};

LFM3SpeechStepHook::LFM3SpeechStepHook(std::unique_ptr<LFM3SpeechModels> models, EmbeddingsModel::Ptr embedding)
    : m_models(std::move(models)),
      m_embedding(std::move(embedding)) {
    OPENVINO_ASSERT(m_embedding, "LFM3-Omni speech needs a language model with embedding inputs");
}

LFM3SpeechStepHook::RequestState& LFM3SpeechStepHook::as_request_state(StepRequestState& state) {
    // Only before_add_request() of the hook installed on a pipeline creates the step states of its requests.
    return static_cast<RequestState&>(state);
}

LFM3SpeechStepHook::RequestState& LFM3SpeechStepHook::as_request_state(const SequenceGroup& request) {
    auto* const state = request.get_step_state();
    OPENVINO_ASSERT(state, "LFM3-Omni speech request ", request.get_request_id(), " has no step state");
    return as_request_state(*state);
}

GenerationConfig LFM3SpeechStepHook::sampling_config(const GenerationConfig& text_config) const {
    const auto& speech_config = m_models->config();

    GenerationConfig pipeline_config = text_config;
    // <|text_end|> starts the speech tail of an interleaved answer and every frame slot forces the audio output
    // token, so only the hook may end the turn on either.
    const std::set<int64_t> hook_token_ids{speech_config.text_end_token_id, speech_config.audio_out_token_id};
    for (const int64_t token_id : hook_token_ids) {
        pipeline_config.stop_token_ids.erase(token_id);
    }
    if (hook_token_ids.count(pipeline_config.eos_token_id)) {
        // validate() needs the EOS among the stop ids. A media placeholder is neither sampled as text nor forced
        // for a frame, so the pipeline never stops on it, and the stop ids stay non-empty for add_request().
        const auto& placeholders = speech_config.placeholder_token_ids;
        const auto placeholder = std::find_if(placeholders.begin(), placeholders.end(), [&](int64_t token_id) {
            return token_id != speech_config.audio_out_token_id;
        });
        OPENVINO_ASSERT(placeholder != placeholders.end(), "LFM3-Omni config.json defines no media placeholder");
        pipeline_config.set_eos_token_id(*placeholder);
    }
    return pipeline_config;
}

std::unique_ptr<StepRequestState> LFM3SpeechStepHook::before_add_request(
    StepRequestInputs& request,
    const std::shared_ptr<StepRequestPayload>& payload) {
    if (!payload) {
        return nullptr;
    }
    auto& inputs_embeds = request.inputs;
    auto& prompt_ids = request.prompt_ids;
    auto& sampling_overrides = request.sampling_overrides;
    auto speech_payload = std::dynamic_pointer_cast<LFM3SpeechPayload>(payload);
    OPENVINO_ASSERT(speech_payload, "The LFM3-Omni speech hook got a step payload that is not LFM3-Omni speech");
    auto state = std::make_unique<RequestState>(m_models->config(), std::move(speech_payload));
    auto& speech = state->speech;

    int64_t last_prompt_token = -1;
    if (prompt_ids && prompt_ids->get_size() > 0) {
        last_prompt_token = prompt_ids->data<const int64_t>()[prompt_ids->get_size() - 1];
    }
    const int64_t marker = speech.take_prompt_marker(last_prompt_token);
    if (marker >= 0) {
        inputs_embeds = append_lfm3_prompt_row(inputs_embeds, embed_lfm3_token(*m_embedding, marker));
        if (prompt_ids) {
            // Prompt ids are [1, num_tokens]; the marker joins them as the last token.
            const size_t num_tokens = prompt_ids->get_size();
            ov::Tensor extended(ov::element::i64, {1, num_tokens + 1});
            std::copy_n(prompt_ids->data<const int64_t>(), num_tokens, extended.data<int64_t>());
            extended.data<int64_t>()[num_tokens] = marker;
            prompt_ids = extended;
        }
    }
    const size_t context_length = prompt_ids ? prompt_ids->get_size() : inputs_embeds.get_shape().at(1);
    OPENVINO_ASSERT(state->payload->request.text_config.max_length > context_length,
                    "LFM3-Omni: max_length must exceed the prompt length including the mode marker (",
                    context_length,
                    ")");
    speech.start(context_length);
    sampling_overrides = lfm3_text_sampling_overrides(m_models->config());
    // The sampler context of a request is cleared in the step its state ends, and it samples no more in between.
    sampling_overrides.forced_token = [&speech] {
        return speech.forced_token();
    };
    return state;
}

void LFM3SpeechStepHook::after_remove_request(StepRequestState& step_state,
                                              const SequenceGroup::Ptr&,
                                              GenerationStatus status) {
    auto& state = as_request_state(step_state);
    if (status == GenerationStatus::FAILED || status == GenerationStatus::IGNORED) {
        // No speech model or streamer may run for a dropped request, and its caller reads no result.
        GENAI_DEBUG("LFM3-Omni speech request ends without a result, status %d", static_cast<int>(status));
        return;
    }
    if (!state.result) {
        // Only a request whose handle was stopped or cancelled from outside is still running: after_sampling() finishes
        // the others.
        if (status == GenerationStatus::STOP || status == GenerationStatus::CANCEL) {
            state.speech.end_with(status);
        }
        state.payload->end_inline_streamer();
        state.result = state.speech.finish(*m_models);
    }
    state.payload->result = std::move(state.result);
}

std::vector<IStepHook::RequestOutcome> LFM3SpeechStepHook::after_sampling(
    const std::vector<SequenceGroup::Ptr>& requests) {
    std::vector<RequestOutcome> outcomes;
    outcomes.reserve(requests.size());
    // One request at a time: each speech model has a single infer request, and a batch > 1 export is unverified.
    for (const auto& request : requests) {
        outcomes.push_back(after_slot(*request));
    }
    return outcomes;
}

IStepHook::RequestOutcome LFM3SpeechStepHook::after_slot(const SequenceGroup& request) {
    auto& state = as_request_state(request);
    auto& speech = state.speech;
    const auto& sequence = request.get_sequences().front();
    // The sampler already appended the token of this slot.
    OPENVINO_ASSERT(speech.generated_slots() + 1 == sequence->get_generated_len(),
                    "LFM3-Omni speech state is out of step with its sequence: ",
                    speech.generated_slots() + 1,
                    " slots, ",
                    sequence->get_generated_len(),
                    " tokens");
    // A depth decoder, codec or streamer exception fails only this request: it must not leave the step.
    try {
        std::optional<std::vector<int64_t>> frame_codes;
        if (speech.next_is_frame()) {
            frame_codes = accept_frame_slot(state, *sequence);
        } else {
            accept_text_slot(state, *sequence);
        }
        RequestOutcome outcome;
        if (!speech.finished() && !sequence->has_finished()) {
            if (frame_codes) {
                outcome.next_embedding = m_models->embed_frame(*frame_codes);
            }
            return outcome;
        }
        // The speech state ends a request on <|text_end|> rules, the frame limit and streamer statuses, the sampler
        // at max_new_tokens and stop tokens. Either way the result is final here, before the handle is notified.
        // Flush before the caller joins the text worker, which may be waiting for the final audio.
        speech.accept_text_stream_status(text_stream_status(*state.payload));
        state.payload->end_inline_streamer();
        state.result = speech.finish(*m_models);
        // A request only the sampler ended keeps the sampler's reason, unless the final flush stopped or cancelled it.
        if (state.result->status != GenerationStatus::FINISHED || speech.finished()) {
            outcome.ending = Ending{state.result->status, state.result->finish_reason};
        }
        return outcome;
    } catch (...) {
        GENAI_WARN("LFM3-Omni speech request %lu fails: %s",
                   static_cast<unsigned long>(request.get_request_id()),
                   current_exception_message().c_str());
        RequestOutcome outcome;
        outcome.error = std::current_exception();
        return outcome;
    }
}

std::optional<std::vector<int64_t>> LFM3SpeechStepHook::accept_frame_slot(RequestState& state,
                                                                          const Sequence& sequence) {
    auto& speech = state.speech;
    const auto audio_out = m_models->config().audio_out_token_id;
    OPENVINO_ASSERT(sequence.get_generated_ids().back() == audio_out,
                    "LFM3-Omni frame slot sampled token ",
                    sequence.get_generated_ids().back(),
                    " instead of the forced <|audio_out|> ",
                    audio_out);
    // The stop of an asynchronous text streamer may arrive in a frame slot, after its last text token. A status that
    // is already there wins over the speech streamer, as a synchronous text streamer would end the turn before it.
    speech.accept_text_stream_status(text_stream_status(*state.payload));
    if (speech.finished()) {
        return std::nullopt;
    }
    auto codes = speech.accept_frame(m_models->sample_frame(last_hidden_row(sequence), speech), *m_models);
    speech.accept_text_stream_status(text_stream_status(*state.payload));
    return codes;
}

void LFM3SpeechStepHook::accept_text_slot(RequestState& state, const Sequence& sequence) {
    auto status = text_stream_status(*state.payload);
    const auto token = sequence.get_generated_ids().back();
    if (state.payload->text_streamer) {
        state.payload->text_streamer->write(token);
    } else if (state.payload->inline_streamer) {
        // A failed write must not trigger a second callback during cleanup.
        auto streamer = std::move(state.payload->inline_streamer);
        status = streamer->write(token);
        state.payload->inline_streamer = std::move(streamer);
    }
    state.speech.accept_text(token, sequence.get_generated_log_probs().back(), status);
}

}  // namespace ov::genai

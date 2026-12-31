// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "omni/omni_streamer_step_hook.hpp"

#include <exception>
#include <utility>

#include "logger.hpp"

namespace ov::genai {

namespace {

TokenIds copy_token_ids(const ov::Tensor& tokens) {
    OPENVINO_ASSERT(tokens.get_element_type() == ov::element::i64,
                    "Omni streamer prompt ids must be i64, got ",
                    tokens.get_element_type());
    const auto* data = tokens.data<const int64_t>();
    return TokenIds(data, data + tokens.get_size());
}

}  // namespace

OmniStreamerPayload::OmniStreamerPayload(std::shared_ptr<OmniStreamerBase> streamer) : streamer(std::move(streamer)) {
    OPENVINO_ASSERT(this->streamer, "OmniStreamerPayload needs an omni streamer");
}

struct OmniStreamerStepHook::RequestState final : StepRequestState {
    RequestState(std::shared_ptr<OmniStreamerBase> streamer, TokenIds prompt_ids)
        : streamer(std::move(streamer)),
          prompt_ids(std::move(prompt_ids)) {}

    /// @param num_generated How many generated tokens may be on the bridge after this write.
    StreamingStatus write(size_t num_generated) {
        static const std::vector<ov::Tensor> no_hidden_states;
        static const TokenIds no_generated_ids;
        const auto& hidden_states = sequence ? sequence->get_all_intermediate_hidden_states() : no_hidden_states;
        const auto& generated_ids = sequence ? sequence->get_generated_ids() : no_generated_ids;
        const size_t total_tokens = prompt_ids.size() + num_generated;
        const size_t new_tokens = total_tokens > written_tokens ? total_tokens - written_tokens : 0;
        const size_t new_hidden_states = hidden_states.size() - written_hidden_states;
        if (new_tokens == 0 && new_hidden_states == 0) {
            return StreamingStatus::RUNNING;
        }

        std::vector<int64_t> step_tokens;
        step_tokens.reserve(new_tokens);
        for (size_t pos = written_tokens; pos < written_tokens + new_tokens; ++pos) {
            step_tokens.push_back(pos < prompt_ids.size() ? prompt_ids[pos] : generated_ids[pos - prompt_ids.size()]);
        }
        std::vector<ov::Tensor> step_hidden_states(hidden_states.begin() + written_hidden_states, hidden_states.end());
        written_tokens += new_tokens;
        written_hidden_states = hidden_states.size();

        return streamer->write({omni_stream::tokens(step_tokens),
                                omni_stream::hidden_states(step_hidden_states),
                                omni_stream::prompt_length(prompt_ids.size())});
    }

    /// @brief Writes the generated tokens still held back, then closes the bridge.
    void end() {
        try {
            write(sequence ? sequence->get_generated_ids().size() : 0);
        } catch (...) {
            // The state dies right after removal, so a failed final write must still release the talker.
            abandon();
            throw;
        }
        // Released first, so an end() that throws is not followed by abandon().
        std::exchange(streamer, nullptr)->end();
    }

    /// @brief Tells the talker that the tokens it got are a prefix, so it stops instead of speaking a half sentence.
    void abandon() {
        auto released = std::exchange(streamer, nullptr);
        try {
            released->abandon();
        } catch (const std::exception& error) {
            // abandon() is the cleanup path of a request that already failed or was cancelled; its own error only
            // means the reader may stay blocked, and must not fail the step.
            GENAI_WARN("Omni streamer abandon() failed: %s", error.what());
        } catch (...) {
            GENAI_WARN("Omni streamer abandon() failed with an unknown exception");
        }
    }

    std::shared_ptr<OmniStreamerBase> streamer;
    TokenIds prompt_ids;
    /// @brief Set at the first sampled step; the request owns it, this keeps it reachable at removal.
    Sequence::Ptr sequence;
    // The streams end at different lengths: the last generated token has no hidden state, so each has its own cursor.
    size_t written_tokens = 0;
    size_t written_hidden_states = 0;
    /// @brief The streamer returned CANCEL, so the bridge is abandoned whatever status the request ends with.
    bool cancelled = false;
};

std::unique_ptr<StepRequestState> OmniStreamerStepHook::before_add_request(
    StepRequestInputs& request,
    const std::shared_ptr<StepRequestPayload>& payload) {
    if (!payload) {
        return nullptr;
    }
    auto omni_payload = std::dynamic_pointer_cast<OmniStreamerPayload>(payload);
    OPENVINO_ASSERT(omni_payload, "The omni streamer step hook got a step payload that is not an OmniStreamerPayload");
    // Token inputs are the prompt ids themselves, the same rule SequenceGroup applies.
    TokenIds prompt_ids;
    if (request.inputs.get_element_type() == ov::element::i64) {
        prompt_ids = copy_token_ids(request.inputs);
    } else if (request.prompt_ids) {
        prompt_ids = copy_token_ids(*request.prompt_ids);
    }
    return std::make_unique<RequestState>(omni_payload->streamer, std::move(prompt_ids));
}

std::vector<IStepHook::RequestOutcome> OmniStreamerStepHook::after_sampling(
    const std::vector<SequenceGroup::Ptr>& requests) {
    std::vector<RequestOutcome> outcomes(requests.size());
    for (size_t i = 0; i < requests.size(); ++i) {
        const auto& request = *requests[i];
        // Only before_add_request() of the hook installed on a pipeline creates the step states of its requests.
        auto& state = static_cast<RequestState&>(*request.get_step_state());
        if (!state.sequence) {
            state.sequence = request.get_sequences().front();
        }
        // This runs before prepare_notification(), so hold back the stop-string window the same way: writes are final
        // and must not carry tokens a stop string later cuts from the result.
        const size_t generated = state.sequence->get_generated_len();
        const size_t window = request.get_stream_window_size();
        const size_t released = request.has_finished() ? generated : (generated > window ? generated - window : 0);
        // A bridge that throws or returns an unknown status fails only its own request.
        try {
            const StreamingStatus status = state.write(released);
            switch (status) {
            case StreamingStatus::RUNNING:
                break;
            case StreamingStatus::STOP:
                outcomes[i].ending = Ending{GenerationStatus::STOP, GenerationFinishReason::STOP};
                break;
            case StreamingStatus::TOOL_CALL_STOP:
                outcomes[i].ending = Ending{GenerationStatus::STOP, GenerationFinishReason::TOOL_CALL};
                break;
            case StreamingStatus::CANCEL:
                state.cancelled = true;
                // A cancel keeps the sequence's own reason: NONE, or LENGTH when the sampler ended it in this step.
                outcomes[i].ending = Ending{GenerationStatus::CANCEL, state.sequence->get_finish_reason()};
                break;
            default:
                OPENVINO_THROW("Unknown StreamingStatus ", static_cast<int>(status), " from an omni streamer");
            }
        } catch (const std::exception& error) {
            GENAI_WARN("Omni streamer of request %lu failed: %s",
                       static_cast<unsigned long>(request.get_request_id()),
                       error.what());
            outcomes[i].error = std::current_exception();
        } catch (...) {
            GENAI_WARN("Omni streamer of request %lu failed with an unknown exception",
                       static_cast<unsigned long>(request.get_request_id()));
            outcomes[i].error = std::current_exception();
        }
    }
    return outcomes;
}

// The talker needs every prompt row, and after_sampling() never sees a prefill-only chunk.
HiddenStateExport OmniStreamerStepHook::hidden_state_export(const SequenceGroup&) const {
    return HiddenStateExport::Accumulate;
}

void OmniStreamerStepHook::after_remove_request(StepRequestState& step_state,
                                                const SequenceGroup::Ptr&,
                                                GenerationStatus status) {
    auto& state = static_cast<RequestState&>(step_state);
    if (!state.cancelled && (status == GenerationStatus::FINISHED || status == GenerationStatus::STOP)) {
        state.end();
        return;
    }
    // abandon() is a user callback, but OmniStreamerBase requires end() or abandon() on every path, FAILED included,
    // or the talker blocks forever; so FAILED is an exception to the no-callback rule of after_remove_request().
    GENAI_DEBUG("Omni streamer request ends with status %d, abandoning the bridge", static_cast<int>(status));
    state.abandon();
}

}  // namespace ov::genai

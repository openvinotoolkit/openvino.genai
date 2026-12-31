// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "visual_language/qwen3_omni/talker_step_hook.hpp"

#include <exception>
#include <numeric>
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

/// @brief The hidden state [1, 1, hidden_size] of the last scheduled token; a view that lives as long as the hidden
/// state of sequence.
ov::Tensor last_hidden_row(const Sequence& sequence, size_t hidden_size) {
    const ov::Tensor hidden_state = sequence.get_hidden_state();
    OPENVINO_ASSERT(hidden_state && hidden_state.is_continuous() && hidden_state.get_element_type() == ov::element::f32,
                    "The Qwen3-Omni talker needs the f32 hidden states of the talker model");
    OPENVINO_ASSERT(hidden_state.get_shape().back() == hidden_size,
                    "Qwen3-Omni talker hidden state has size ",
                    hidden_state.get_shape().back(),
                    ", the talker input has ",
                    hidden_size);
    return ov::Tensor(ov::element::f32,
                      {1, 1, hidden_size},
                      hidden_state.data<float>() + hidden_state.get_size() - hidden_size);
}

}  // namespace

void Qwen3OmniTalkerPayload::set_next_trailing_row(const ov::Tensor& row) {
    const size_t hidden_size = talker_input.get_shape().at(2);
    OPENVINO_ASSERT(row.get_element_type() == ov::element::f32 && row.get_shape() == ov::Shape({1, 1, hidden_size}),
                    "A Qwen3-Omni trailing row must be f32 [1, 1, ",
                    hidden_size,
                    "], got ",
                    row.get_element_type(),
                    " ",
                    row.get_shape());
    OPENVINO_ASSERT(!m_next_trailing_row, "The previous Qwen3-Omni trailing row was not used by a step");
    ov::Tensor copy(ov::element::f32, row.get_shape());
    row.copy_to(copy);
    m_next_trailing_row = std::move(copy);
}

struct Qwen3OmniTalkerStepHook::RequestState final : StepRequestState {
    explicit RequestState(std::shared_ptr<Qwen3OmniTalkerPayload> payload)
        : payload(std::move(payload)),
          rng(static_cast<std::mt19937::result_type>(this->payload->rng_seed)) {}

    std::shared_ptr<Qwen3OmniTalkerPayload> payload;
    std::mt19937 rng;
};

Qwen3OmniTalkerStepHook::Qwen3OmniTalkerStepHook(Qwen3OmniTalkerFrameModel& model) : m_model(model) {}

std::unique_ptr<StepRequestState> Qwen3OmniTalkerStepHook::before_add_request(
    StepRequestInputs& request,
    const std::shared_ptr<StepRequestPayload>& payload) {
    if (!payload) {
        return nullptr;
    }
    auto talker_payload = std::dynamic_pointer_cast<Qwen3OmniTalkerPayload>(payload);
    OPENVINO_ASSERT(talker_payload, "The Qwen3-Omni talker hook got a step payload that is not a talker request");
    const ov::Tensor& talker_input = talker_payload->talker_input;
    OPENVINO_ASSERT(talker_input.get_element_type() == ov::element::f32 && talker_input.get_shape().size() == 3 &&
                        talker_input.get_shape()[0] == 1 && talker_input.get_shape()[1] > 0,
                    "The Qwen3-Omni talker input must be f32 [1, n, hidden_size] with n > 0, got ",
                    talker_input.get_element_type(),
                    " ",
                    talker_input.get_shape());
    OPENVINO_ASSERT(talker_payload->max_frames > 0, "A Qwen3-Omni talker request needs max_frames > 0");
    OPENVINO_ASSERT(talker_payload->codes.empty() && !talker_payload->truncated,
                    "A Qwen3-Omni talker payload serves one request only");
    // Prompt ids would join the repetition penalty history, which the stateful talker keeps to generated codes.
    OPENVINO_ASSERT(!request.prompt_ids, "A Qwen3-Omni talker request takes no prompt ids");

    const size_t prompt_len = talker_input.get_shape()[1];
    ov::Tensor position_ids(ov::element::i64, {1, prompt_len});
    std::iota(position_ids.data<int64_t>(), position_ids.data<int64_t>() + prompt_len, int64_t{0});

    request.inputs = talker_input;
    request.position_ids = position_ids;
    const auto& suppressed = m_model.talker_suppress_tokens();
    request.sampling_overrides.suppressed_token_ids = std::set<int64_t>(suppressed.begin(), suppressed.end());
    return std::make_unique<RequestState>(std::move(talker_payload));
}

void Qwen3OmniTalkerStepHook::after_remove_request(StepRequestState& state,
                                                   const SequenceGroup::Ptr&,
                                                   GenerationStatus status) {
    // Only before_add_request() of the hook installed on a pipeline creates the step states of its requests.
    auto& payload = *static_cast<RequestState&>(state).payload;
    payload.truncated = status != GenerationStatus::FINISHED && status != GenerationStatus::STOP;
    GENAI_DEBUG("Qwen3-Omni talker request removed with %zu frames, status %d",
                payload.codes.size(),
                static_cast<int>(status));
}

std::vector<IStepHook::RequestOutcome> Qwen3OmniTalkerStepHook::after_sampling(
    const std::vector<SequenceGroup::Ptr>& requests) {
    std::vector<RequestOutcome> outcomes;
    outcomes.reserve(requests.size());
    // One request at a time: the code predictor has a single batch 1 infer request.
    for (const auto& request : requests) {
        outcomes.push_back(after_frame(*request));
    }
    return outcomes;
}

IStepHook::RequestOutcome Qwen3OmniTalkerStepHook::after_frame(const SequenceGroup& request) {
    RequestOutcome outcome;
    try {
        auto* const step_state = request.get_step_state();
        OPENVINO_ASSERT(step_state, "Qwen3-Omni talker request ", request.get_request_id(), " has no step state");
        auto& state = static_cast<RequestState&>(*step_state);
        auto& payload = *state.payload;
        const auto& sequence = request.get_sequences().front();
        // The sampler already appended the first code of this frame.
        OPENVINO_ASSERT(payload.codes.size() + 1 == sequence->get_generated_len(),
                        "Qwen3-Omni talker frames are out of step with the sequence: ",
                        payload.codes.size() + 1,
                        " frames, ",
                        sequence->get_generated_len(),
                        " tokens");
        const int64_t first_code = sequence->get_generated_ids().back();
        if (first_code == payload.codec_eos_token_id) {
            GENAI_DEBUG("Qwen3-Omni talker reached codec EOS after %zu frames", payload.codes.size());
            outcome.ending = Ending{GenerationStatus::FINISHED, GenerationFinishReason::STOP};
            return outcome;
        }

        const size_t hidden_size = payload.talker_input.get_shape()[2];
        auto [other_codes, code_embedding_sum] = m_model.predict_codes(last_hidden_row(*sequence, hidden_size),
                                                                       first_code,
                                                                       payload.cp_temperature,
                                                                       payload.cp_top_k,
                                                                       state.rng);
        auto& frame = payload.codes.emplace_back();
        frame.reserve(1 + other_codes.size());
        frame.push_back(first_code);
        frame.insert(frame.end(), other_codes.begin(), other_codes.end());

        // As in the stateful talker, the frame that spends the budget needs no next input and no trailing row.
        if (payload.codes.size() == payload.max_frames) {
            GENAI_DEBUG("Qwen3-Omni talker reached %zu frames without codec EOS", payload.max_frames);
            outcome.ending = Ending{GenerationStatus::FINISHED, GenerationFinishReason::LENGTH};
            return outcome;
        }
        if (sequence->has_finished()) {
            return outcome;
        }

        OPENVINO_ASSERT(payload.m_next_trailing_row,
                        "Qwen3-Omni talker frame ",
                        payload.codes.size() - 1,
                        " has no trailing row; call set_next_trailing_row() before each step()");
        const ov::Tensor trailing_row = std::move(*payload.m_next_trailing_row);
        payload.m_next_trailing_row.reset();

        ov::Tensor next_embedding(ov::element::f32, {1, 1, hidden_size});
        const float* sum_data = code_embedding_sum.data<const float>();
        const float* row_data = trailing_row.data<const float>();
        float* next_data = next_embedding.data<float>();
        for (size_t i = 0; i < hidden_size; ++i) {
            next_data[i] = sum_data[i] + row_data[i];
        }
        ov::Tensor position_ids(ov::element::i64, {1, 1});
        position_ids.data<int64_t>()[0] =
            static_cast<int64_t>(payload.talker_input.get_shape()[1] + payload.codes.size() - 1);
        outcome.next_embedding = std::move(next_embedding);
        outcome.position_ids = std::move(position_ids);
        return outcome;
    } catch (...) {
        GENAI_WARN("Qwen3-Omni talker request %lu fails: %s",
                   static_cast<unsigned long>(request.get_request_id()),
                   current_exception_message().c_str());
        RequestOutcome failure;
        failure.error = std::current_exception();
        return failure;
    }
}

}  // namespace ov::genai

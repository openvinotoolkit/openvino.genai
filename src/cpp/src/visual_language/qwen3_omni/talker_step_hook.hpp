// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <random>
#include <utility>
#include <vector>

#include "continuous_batching/step_hook.hpp"
#include "openvino/runtime/tensor.hpp"

namespace ov::genai {

/// @brief The talker side a Qwen3OmniTalkerStepHook needs: suppressed first codes and the code predictor.
class Qwen3OmniTalkerFrameModel {
public:
    virtual ~Qwen3OmniTalkerFrameModel() = default;

    /// @brief First codes the talker never samples.
    virtual const std::vector<int64_t>& talker_suppress_tokens() const = 0;

    /// @brief Runs the code predictor for one talker step.
    /// @param talker_hidden_state [1, 1, talker_hidden_size] f32.
    /// @param rng Draws one seed per code predictor step.
    /// @return The other codes of the frame and the sum of all its code embeddings [1, 1, talker_hidden_size]; the
    /// sum may be a buffer the next call overwrites.
    virtual std::pair<std::vector<int64_t>, ov::Tensor> predict_codes(const ov::Tensor& talker_hidden_state,
                                                                      int64_t first_code,
                                                                      float cp_temperature,
                                                                      size_t cp_top_k,
                                                                      std::mt19937& rng) = 0;
};

/// @brief One talker request on continuous batching, built by its driver. The driver and the hook use it on the
/// thread that calls step().
struct Qwen3OmniTalkerPayload final : StepRequestPayload {
    /// @brief Prefill embeddings [1, n, talker_hidden_size] f32.
    ov::Tensor talker_input;
    float cp_temperature = 1.0f;
    size_t cp_top_k = 50;
    int64_t codec_eos_token_id = -1;
    /// @brief The request ends with LENGTH once it has this many frames.
    size_t max_frames = 0;
    /// @brief Seeds the code predictor draws of this request.
    size_t rng_seed = 0;

    /// @brief Frames so far, num_code_groups codes each; the driver may read them between steps.
    std::vector<std::vector<int64_t>> codes;
    /// @brief Set once the request is removed: false for FINISHED or STOP, true for CANCEL, FAILED or IGNORED.
    std::optional<bool> truncated;

    /// @brief Hands over trailing text row codes.size() [1, 1, talker_hidden_size], which the next frame adds to its
    /// input. The hook never waits for a row: a frame that needs one fails without it.
    void set_next_trailing_row(const ov::Tensor& row);

    /// @brief Whether a handed-over row still waits for its frame; a prefill or preemption can take several steps.
    bool has_next_trailing_row() const {
        return m_next_trailing_row.has_value();
    }

private:
    friend class Qwen3OmniTalkerStepHook;

    /// @brief A copy of the handed-over row; the frame that uses it takes it.
    std::optional<ov::Tensor> m_next_trailing_row;
};

/// @brief Qwen3-Omni talker frames on continuous batching: the sampler draws the first code, the hook runs the code
/// predictor and feeds back the sum of code embeddings plus the trailing text row. Requests without a
/// Qwen3OmniTalkerPayload are untouched.
class Qwen3OmniTalkerStepHook : public IStepHook {
public:
    /// @param model Must outlive the hook.
    explicit Qwen3OmniTalkerStepHook(Qwen3OmniTalkerFrameModel& model);

    std::unique_ptr<StepRequestState> before_add_request(StepRequestInputs& request,
                                                         const std::shared_ptr<StepRequestPayload>& payload) override;
    void after_remove_request(StepRequestState& state, GenerationStatus status) override;
    std::vector<RequestOutcome> after_sampling(const std::vector<SequenceGroup::Ptr>& requests) override;

private:
    struct RequestState;

    /// @brief Builds the frame of the first code request sampled this step; an exception fails only this request.
    RequestOutcome after_frame(const SequenceGroup& request);

    Qwen3OmniTalkerFrameModel& m_model;
};

}  // namespace ov::genai

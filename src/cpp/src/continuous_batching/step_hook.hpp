// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <exception>
#include <memory>
#include <optional>
#include <vector>

#include "continuous_batching/hidden_state_export.hpp"
#include "openvino/runtime/tensor.hpp"
#include "sampling/sampling_overrides.hpp"
#include "sequence_group.hpp"

namespace ov::genai {

/// @brief Per-request input passed through generate() to IStepHook::before_add_request().
class StepRequestPayload {
public:
    virtual ~StepRequestPayload() = default;

    /// @brief Runs on the generate() caller after decoding and before chat history is committed.
    virtual void finish_generation(EncodedGenerationResult&) {}
};

/// @brief The request add_request() builds; before_add_request() may change it.
struct StepRequestInputs {
    /// @brief Embeddings [1, n, hidden_size] or token ids; the hook may replace it.
    ov::Tensor inputs;
    /// @brief Appended prompt rows must also extend it.
    std::optional<ov::Tensor> prompt_ids;
    /// @brief Output: sampling rules of this request only, a forced token among them.
    SamplingOverrides sampling_overrides;
    /// @brief Output: prefill position ids, i64 [1, n] or M-RoPE [3, 1, n]; required without an inputs embedder.
    std::optional<ov::Tensor> position_ids;
};

/// @brief Model-specific work inside a generation step, for models whose next input is not always the
/// embedding of a sampled token: LFM3-Omni feeds back speech frames.
class IStepHook {
public:
    /// @brief A model's end of a request; the pipeline resolves it against the sampler's end.
    struct Ending {
        /// @brief FINISHED, STOP or CANCEL.
        GenerationStatus status;
        GenerationFinishReason reason;
    };

    /// @brief What a step hook did with a request after sampling; all fields empty to go on with the sampled token.
    struct RequestOutcome {
        /// @brief Next input [1, 1, hidden_size] instead of the sampled token's embedding.
        std::optional<ov::Tensor> next_embedding;
        /// @brief Position ids of that input, copied; computed by the inputs embedder when absent. Without an inputs
        /// embedder a request that goes on must return both this and next_embedding.
        std::optional<ov::Tensor> position_ids;
        /// @brief Ends the request in this step; must come without a next input.
        std::optional<Ending> ending;
        /// @brief Fails only this request; the other fields must be empty.
        std::exception_ptr error;
    };

    virtual ~IStepHook() = default;

    /// @brief Called on the caller's thread, before the request is built.
    /// @param request The request add_request() builds; the hook may change it.
    /// @param payload May be null.
    /// @return The state of a request the hook takes, else null.
    virtual std::unique_ptr<StepRequestState> before_add_request(
        StepRequestInputs& request,
        const std::shared_ptr<StepRequestPayload>& payload) = 0;

    /// @brief Called once per removed request with state, on the step thread or under the queue lock; for FAILED no
    /// model or user callback may run, except a non-throwing release such as OmniStreamerBase::abandon().
    /// A throw fails this request, or the step for FAILED or a FINISHED/IGNORED handle.
    /// @param request The removed request, for its id and finish reason.
    /// @param status FINISHED, IGNORED, STOP, CANCEL or FAILED.
    virtual void after_remove_request(StepRequestState& state,
                                      const SequenceGroup::Ptr& request,
                                      GenerationStatus status) = 0;

    /// @brief After sampling, before handles are notified: one outcome per request, in order. requests have state,
    /// sampled in this step and have exactly one sequence, get_sequences().front(), which may have finished.
    virtual std::vector<RequestOutcome> after_sampling(const std::vector<SequenceGroup::Ptr>& requests) = 0;

    /// @brief Asked per forward and once at add time per request with state; must be cheap and not change it.
    /// get_hidden_state() is valid only in a step where the request exported; answer Accumulate from the first forward.
    virtual HiddenStateExport hidden_state_export(const SequenceGroup& request) const {
        return request.requires_sampling() ? HiddenStateExport::Window : HiddenStateExport::None;
    }
};

struct SamplerOutput;

void apply_model_ending(const SequenceGroup::Ptr& request,
                        const IStepHook::Ending& ending,
                        SamplerOutput& sampler_output);

}  // namespace ov::genai

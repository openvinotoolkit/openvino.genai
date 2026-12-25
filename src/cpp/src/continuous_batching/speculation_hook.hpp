// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <exception>
#include <memory>
#include <vector>

#include "openvino/genai/generation_handle.hpp"
#include "openvino/runtime/tensor.hpp"
#include "sampling/draft_proposal.hpp"
#include "sampling/sampler.hpp"
#include "sequence_group.hpp"

namespace ov::genai {

/// @brief Draft tokens for one running sequence; log_probs and draft_proposals are empty or one per token.
struct SpeculationProposal {
    std::vector<int64_t> tokens;
    std::vector<float> log_probs;
    std::vector<DraftProposalPtr> draft_proposals;
    /// @brief Null for a linear window.
    std::shared_ptr<const TreeMetaData> tree;
};

/// @brief What the main model produced for one sequence of a request in this step.
struct SpeculationSequenceResult {
    /// @brief Sequence::get_grouped_id().
    uint64_t sequence_id = 0;
    /// @brief An owned copy of the rows the main model exported in this step; empty unless the hook needs them.
    ov::Tensor hidden_states;
    size_t hidden_states_first_position = 0;
    /// @brief Only for tree windows.
    std::vector<size_t> validated_indices;
};

/// @brief One request the main model ran in this step; window.num_candidates is 0 when no window ran.
struct SpeculationStepResult {
    SamplerOutput::ValidatedWindow window;
    size_t num_processed_tokens = 0;
    /// @brief Position of the request in this step's forward batch, the index into block_indices_begins when every
    /// request runs one sequence.
    size_t forward_index = 0;
    std::vector<SpeculationSequenceResult> sequences;
    /// @brief Tokens counted by the sampler in this step, zero for prefill or recompute alone.
    size_t num_generated_tokens = 0;
};

/// @brief Draft proposals of a pipeline in validation mode. The pipeline owns the upper bound of each window and
/// the hook picks how many candidates to propose. A pipeline never has a speculation hook and a step hook together.
/// Callbacks may run under the pipeline's awaiting-queue lock, which is not recursive, so a hook must never call back
/// into the pipeline it is installed on.
class ISpeculationHook {
public:
    virtual ~ISpeculationHook() = default;

    /// @brief Asked once at install; true makes the pipeline export Window rows of every assisting request.
    virtual bool needs_hidden_states() const {
        return false;
    }

    /// @brief Asked on every proposal; true pads short proposals with -1 up to num_assistant_tokens.
    virtual bool pads_short_proposals() const {
        return false;
    }

    /// @brief On the step thread, when request leaves the awaiting queue after the prefix-cache restore.
    /// @return The longest restored prefix the hook can match, at most the restored one; the pipeline rewinds to it.
    virtual size_t on_request_added(const SequenceGroup::Ptr& request) {
        return request->get_num_processed_tokens();
    }

    /// @brief Exactly once per added request, on every removal path.
    virtual void on_request_removed(uint64_t request_id, GenerationStatus status) {}

    /// @brief Before the pipeline fails its requests; joins work in flight and fails owned pipelines.
    virtual void on_pipeline_failed(std::exception_ptr error) noexcept {}

    /// @brief After schedule() and before the main forward; async work on the main KV cache is joined here.
    virtual void before_forward() {}

    /// @brief After the linear-attention commit, once per request the main model ran in this step.
    virtual void on_step_result(const SequenceGroup::Ptr& request, const SpeculationStepResult& result) = 0;

    /// @brief Once per step before any propose_candidates(), with the requests that may receive candidates.
    virtual void prepare_proposals(const std::vector<SequenceGroup::Ptr>& requests) {}

    /// @brief Up to max_candidates draft tokens to follow the sequence's generated tokens; fewer or none is allowed.
    virtual SpeculationProposal propose_candidates(const SequenceGroup::Ptr& request,
                                                   const Sequence::Ptr& sequence,
                                                   size_t max_candidates) = 0;
};

}  // namespace ov::genai

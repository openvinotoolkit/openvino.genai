// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <vector>

#include "sampling/sampler.hpp"
#include "sequence_group.hpp"

namespace ov::genai {

/// @brief Draft proposals of a pipeline in validation mode; the pipeline owns the window width and its padding.
class ISpeculationHook {
public:
    virtual ~ISpeculationHook() = default;
    /// @brief After the linear-attention commit, once per request whose candidates the main model validated
    /// in this step.
    virtual void on_validated(const SequenceGroup::Ptr& request, const SamplerOutput::ValidatedWindow& window) = 0;
    /// @brief Up to max_candidates draft tokens to follow the sequence's generated tokens; fewer or none is allowed.
    virtual std::vector<int64_t> propose_candidates(const SequenceGroup::Ptr& request,
                                                    const Sequence::Ptr& sequence,
                                                    size_t max_candidates) = 0;
};

}  // namespace ov::genai

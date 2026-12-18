// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>

namespace ov::genai {

class SequenceGroup;

/// @brief What a forward exports for one scheduled request; a larger value exports more.
enum class HiddenStateExport : uint8_t {
    None = 0,
    /// @brief The request's rows of this forward, through Sequence::update_hidden_state().
    Window = 1,
    /// @brief Window plus one intermediate row per token when the model has an intermediate_hidden_states output.
    Accumulate = 2,
};

/// @brief Asked once per scheduled group in every forward; must be cheap and must not change the group.
using HiddenStateExportPolicy = std::function<HiddenStateExport(const SequenceGroup&)>;

}  // namespace ov::genai

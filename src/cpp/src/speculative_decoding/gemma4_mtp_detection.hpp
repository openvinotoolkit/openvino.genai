// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>

#include "openvino/core/model.hpp"

namespace ov::genai {

/// True when the draft has the Gemma4 MTP assistant ports: it reads the target's shared K/V and hidden row.
bool is_gemma4_mtp_assistant(const std::shared_ptr<ov::Model>& draft_model);

/// True when the target also exports the shared K/V and hidden row the stateful assistant reads.
bool is_gemma4_mtp_model_pair(const std::shared_ptr<ov::Model>& target_model,
                              const std::shared_ptr<ov::Model>& draft_model);

}  // namespace ov::genai

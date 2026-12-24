// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>
#include <optional>
#include <string>

#include "openvino/runtime/compiled_model.hpp"
#include "openvino/runtime/properties.hpp"

namespace ov::genai {

// The model prepends 4 query tokens (language, event/emotion, textnorm) to the encoder sequence.
inline constexpr size_t sensevoice_prefix_query_tokens = 4;

/**
 * Reshapes SenseVoiceSmall to the static shapes required by NPU and compiles it.
 * The model accepts an audio window of up to `window_seconds` (30s by default), so shorter audio has to be zero padded
 * and longer audio split.
 *
 * If `mask_padding` is false, the `speech_lengths` input is replaced with a constant equal to the padded frame count
 * and removed from the model, so the NPU plugin folds the attention mask. The model then attends to the padding.
 */
ov::CompiledModel compile_sensevoice_for_npu(const std::filesystem::path& model_path,
                                             const std::string& device,
                                             std::optional<size_t> window_seconds,
                                             bool mask_padding,
                                             const ov::AnyMap& properties);

}  // namespace ov::genai

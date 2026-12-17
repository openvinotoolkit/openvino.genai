// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "openvino/genai/whisper_generation_config.hpp"
#include "openvino/runtime/core.hpp"
#include "whisper/config.hpp"

namespace ov::genai {
class WhisperDecoder {
public:
    static std::shared_ptr<WhisperDecoder> from_path(const std::filesystem::path& models_path,
                                                     const std::string& device,
                                                     const ov::AnyMap& properties,
                                                     const ov::PartialShape& lhs_shape,
                                                     const bool decompose_cross_attention_spda_ops);

    std::pair<int64_t, float> detect_language(const Tensor& encoder_hidden_state,
                                              const WhisperGenerationConfig& config);

    // When extra_logits_position is set and differs from the last input position,
    // logits contain its row followed by the last position's row.
    virtual void start_async(const Tensor& encoder_hidden_state,
                             const Tensor& input_ids,
                             const Tensor& beam_idx,
                             std::optional<size_t> extra_logits_position = std::nullopt) = 0;

    virtual Tensor wait() = 0;

    virtual bool supports_extra_logits_position() const {
        return false;
    }

    virtual void reset_state() = 0;

    virtual ov::Tensor create_host_tensor(const element::Type element_type, const Shape& shape);

    virtual std::vector<Tensor> get_alignments_heads_qks(
        const std::vector<std::pair<size_t, size_t>>& alignment_heads) {
        OPENVINO_THROW("Not implemented");
    }

    virtual void set_alignment_heads(const std::vector<std::pair<size_t, size_t>>&) {}

    virtual ~WhisperDecoder();
};
}  // namespace ov::genai

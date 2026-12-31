// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#include "decoder.hpp"
#include "openvino/runtime/core.hpp"

namespace ov::genai {

class WhisperStatefulDecoder : public WhisperDecoder {
public:
    WhisperStatefulDecoder(const std::filesystem::path& models_path,
                           const std::string& device,
                           const ov::AnyMap& properties,
                           const ov::PartialShape& lhs_shape,
                           const bool decompose_cross_attention_spda_ops);

    void start_async(const Tensor& encoder_hidden_state,
                     const Tensor& input_ids,
                     const Tensor& beam_idx,
                     std::optional<size_t> extra_logits_position) override;

    Tensor wait() override;

    bool supports_extra_logits_position() const override {
        return m_has_sampled_tokens_indices;
    }

    void reset_state() override;

    ov::Tensor create_host_tensor(const element::Type element_type, const Shape& shape) override;

    std::vector<Tensor> get_alignments_heads_qks(
        const std::vector<std::pair<size_t, size_t>>& alignment_heads) override;

    void set_alignment_heads(const std::vector<std::pair<size_t, size_t>>& alignment_heads) override;

private:
    ov::InferRequest m_request;
    bool m_has_cache_position = true;
    void _set_cache_position_tensor(const size_t seq_len);
    void validate_alignment_heads(const std::vector<std::pair<size_t, size_t>>& alignment_heads) const;

    bool m_has_sampled_tokens_indices = false;
    void set_sampled_tokens_indices(const size_t seq_len, std::optional<size_t> extra_logits_position);

    bool m_decompose_cross_attention_spda_ops = false;
    bool m_gathers_alignment_heads = false;
    std::vector<ov::Dimension> m_cross_attention_head_counts;
};
}  // namespace ov::genai

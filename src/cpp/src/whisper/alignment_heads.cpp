// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "alignment_heads.hpp"

#include <cstring>
#include <map>
#include <string>

namespace ov::genai {

std::vector<ov::Tensor> get_whisper_alignments_heads_qks(
    ov::InferRequest& request,
    const std::vector<std::pair<size_t, size_t>>& alignment_heads) {
    // [layers] * [batch, num_heads, seq_len, frame_len] -> [layers] * [batch, seq_len, frame_len]
    std::vector<ov::Tensor> alignment_qks;
    for (const auto& [layer_idx, head_idx] : alignment_heads) {
        const ov::Tensor alignment_tensor =
            request.get_tensor("cross_attention_qk_scaled_scores_" + std::to_string(layer_idx));

        // [batch, num_heads, seq_len, frame_len]
        const ov::Shape& alignment_shape = alignment_tensor.get_shape();

        // [batch, seq_len, frame_len]
        ov::Tensor head_tensor{ov::element::f32, {alignment_shape[0], alignment_shape[2], alignment_shape[3]}};
        auto* alignment_data = alignment_tensor.data<float>();
        auto* head_data = head_tensor.data<float>();
        const size_t batch_size = alignment_shape[0];
        const size_t num_heads = alignment_shape[1];
        const size_t seq_len = alignment_shape[2];
        const size_t frame_len = alignment_shape[3];
        OPENVINO_ASSERT(head_idx < num_heads,
                        "Alignment head ",
                        head_idx,
                        " is out of range for layer ",
                        layer_idx,
                        " with ",
                        num_heads,
                        " heads");

        for (size_t batch = 0; batch < batch_size; ++batch) {
            const size_t batch_offset = batch * num_heads * seq_len * frame_len;
            const size_t head_offset = head_idx * seq_len * frame_len;
            const size_t head_batch_offset = batch * seq_len * frame_len;

            std::memcpy(head_data + head_batch_offset,
                        alignment_data + batch_offset + head_offset,
                        seq_len * frame_len * sizeof(float));
        }

        alignment_qks.push_back(head_tensor);
    }

    return alignment_qks;
}

std::vector<ov::Tensor> get_gathered_alignment_scores(ov::InferRequest& request,
                                                      const std::vector<std::pair<size_t, size_t>>& alignment_heads) {
    std::map<size_t, size_t> gathered_count;
    std::vector<ov::Tensor> alignment_qks;
    alignment_qks.reserve(alignment_heads.size());
    for (const auto& [layer_idx, head_idx] : alignment_heads) {
        const size_t gathered_idx = gathered_count[layer_idx]++;
        const ov::Tensor alignment_tensor =
            request.get_tensor("cross_attention_qk_scaled_scores_" + std::to_string(layer_idx));

        const ov::Shape& shape = alignment_tensor.get_shape();
        OPENVINO_ASSERT(shape.size() == 4 && gathered_idx < shape[1],
                        "Gathered alignment output of layer ",
                        layer_idx,
                        " has unexpected shape");
        const size_t batch_size = shape[0];
        const size_t gathered_heads = shape[1];
        const size_t head_size = shape[2] * shape[3];

        ov::Tensor head_tensor{ov::element::f32, {batch_size, shape[2], shape[3]}};
        for (size_t batch = 0; batch < batch_size; ++batch) {
            std::memcpy(head_tensor.data<float>() + batch * head_size,
                        alignment_tensor.data<float>() + (batch * gathered_heads + gathered_idx) * head_size,
                        head_size * sizeof(float));
        }
        alignment_qks.push_back(head_tensor);
    }

    return alignment_qks;
}

}  // namespace ov::genai

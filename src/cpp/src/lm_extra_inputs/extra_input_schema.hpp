// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <string>

#include <openvino/core/except.hpp>
#include <openvino/runtime/tensor.hpp>

namespace ov::genai {

inline constexpr const char* DEEPSTACK_VISUAL_EMBEDS = "deepstack_visual_embeds";
inline constexpr const char* VISUAL_POS_MASKS = "visual_pos_masks";
inline constexpr const char* PER_LAYER_INPUTS = "per_layer_inputs";
inline constexpr const char* TOKEN_TYPE_IDS = "token_type_ids";
inline constexpr const char* NGRAM_EMBEDDINGS = "ngram_embeddings";
inline constexpr const char* NGRAM_HISTORY = "ngram_history";

// Checked when a request is added, so a bad input rejects one request instead of failing a forward step of the batch.
inline void validate_lm_extra_input(const std::string& name,
                                    const ov::Tensor& tensor,
                                    size_t prompt_len,
                                    size_t hidden_size) {
    if (name == DEEPSTACK_VISUAL_EMBEDS) {
        // The filler copies hidden_size floats per row, so another last dimension would read out of bounds.
        const auto& shape = tensor.get_shape();
        OPENVINO_ASSERT(tensor.get_element_type() == ov::element::f32 && shape.size() == 3 && shape[2] == hidden_size,
                        "deepstack_visual_embeds must be f32 with shape [num_layers, vision_tokens, ",
                        hidden_size,
                        "], got ",
                        tensor.get_element_type(),
                        " ",
                        shape);
    } else if (name == VISUAL_POS_MASKS) {
        OPENVINO_ASSERT(tensor.get_element_type() == ov::element::boolean,
                        "visual_pos_masks must have element type boolean, got ",
                        tensor.get_element_type());
    } else if (name == PER_LAYER_INPUTS) {
        OPENVINO_ASSERT(tensor.get_element_type() == ov::element::f32, "per_layer_inputs must have element type f32");
        const auto& shape = tensor.get_shape();
        OPENVINO_ASSERT(shape.size() == 4 && shape[0] == 1,
                        "per_layer_inputs must have shape [1, tokens, num_hidden_layers, hidden_size]");
    } else if (name == TOKEN_TYPE_IDS) {
        OPENVINO_ASSERT(tensor.get_element_type() == ov::element::i64,
                        "token_type_ids must have element type i64, got ",
                        tensor.get_element_type());
        OPENVINO_ASSERT(tensor.get_size() >= prompt_len,
                        "Token type IDs size is smaller than prompt_len: ",
                        tensor.get_size(),
                        " < ",
                        prompt_len);
    } else if (name == NGRAM_EMBEDDINGS) {
        OPENVINO_ASSERT(tensor.get_element_type() == ov::element::f32, "ngram_embeddings must have element type f32");
        const auto& shape = tensor.get_shape();
        OPENVINO_ASSERT(shape.size() == 4 && shape[0] == 1 && shape[1] == prompt_len,
                        "ngram_embeddings must have shape [1, tokens, num_ple_layers, ple_embed_dim], got ",
                        shape);
    } else {
        OPENVINO_ASSERT(name == NGRAM_HISTORY, "Unsupported extra input for LLM: ", name);
    }
}

}  // namespace ov::genai

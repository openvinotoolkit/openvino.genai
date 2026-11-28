// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <optional>
#include <utility>
#include <vector>

#include <openvino/runtime/tensor.hpp>

#include "lm_extra_inputs/extra_input_filler.hpp"
#include "sequence_group.hpp"

namespace ov::genai {

inline void fill_ngram_history(
    const ov::Tensor& prompt_ngram_history,
    const TokenIds& generated_ids,
    const size_t generated_offset,
    int64_t* dst
) {
    OPENVINO_ASSERT(prompt_ngram_history.get_element_type() == ov::element::i64,
        "ngram_history must have element type i64, got ", prompt_ngram_history.get_element_type());
    const size_t ngram_history_size = prompt_ngram_history.get_size();
    const int64_t* prompt_ngram_history_data = prompt_ngram_history.data<const int64_t>();
    // Window [generated_offset, generated_offset + ngram_history_size) of prompt_ngram_history followed by generated_ids
    for (size_t i = 0; i < ngram_history_size; ++i) {
        const size_t index = generated_offset + i;
        dst[i] = index < ngram_history_size
            ? prompt_ngram_history_data[index]
            : generated_ids.at(index - ngram_history_size);
    }
}

// Fills ngram_embeddings (e.g. Qwen4Exp): prompt rows come from the group, generated rows from the callback.
class NgramEmbeddingsFiller : public ExtraInputFiller {
public:
    explicit NgramEmbeddingsFiller(std::function<ov::Tensor(const ov::Tensor&, const ov::Tensor&)> callback)
        : m_ngram_embeds_callback(std::move(callback)) {}

    std::vector<ExtraInputTensorDesc> plan(const std::vector<SequenceGroup::CPtr>& scheduled_groups,
                                           size_t total_num_tokens) override {
        m_ngram_embeddings = {};
        m_filled_tokens_offset = 0;
        m_per_token_size = 0;

        // A batch may mix groups with and without ngram_embeddings; all carrying groups must share dimensions.
        std::optional<ov::Shape> dims;
        for (const auto& group : scheduled_groups) {
            const ov::Tensor& prompt_ngram_embeddings = group->get_ngram_embeddings();
            if (!prompt_ngram_embeddings) {
                continue;
            }
            OPENVINO_ASSERT(m_ngram_embeds_callback,
                "ngram_embeddings_callback is not set while ngram_embeddings are provided");
            OPENVINO_ASSERT(prompt_ngram_embeddings.get_element_type() == ov::element::f32,
                "ngram_embeddings must have element type f32, got ", prompt_ngram_embeddings.get_element_type());

            const auto& prompt_ngram_embeddings_shape = prompt_ngram_embeddings.get_shape();
            OPENVINO_ASSERT(prompt_ngram_embeddings_shape.size() == 4 && prompt_ngram_embeddings_shape[0] == 1,
                "ngram_embeddings must have shape [1, tokens, num_layers, embed_dim], got ",
                prompt_ngram_embeddings_shape);
            const ov::Shape group_dims{prompt_ngram_embeddings_shape[2], prompt_ngram_embeddings_shape[3]};
            if (!dims) {
                dims = group_dims;
            }
            OPENVINO_ASSERT(group_dims == *dims,
                "ngram_embeddings [num_layers, embed_dim] differ between scheduled groups: ",
                *dims, " and ", group_dims);
        }
        if (!dims) {
            return {};
        }

        const size_t num_layers = (*dims)[0];
        const size_t embed_dim = (*dims)[1];
        m_per_token_size = num_layers * embed_dim;
        // PA model expects [total_num_tokens, 1, num_layers, embed_dim] input shape
        return {{"ngram_embeddings", {total_num_tokens, 1, num_layers, embed_dim}, ov::element::f32}};
    }

    void bind(std::vector<ov::Tensor> tensors) override {
        OPENVINO_ASSERT(tensors.size() == 1, "NgramEmbeddingsFiller expects 1 tensor, got ", tensors.size());
        m_ngram_embeddings = tensors[0];
    }

    void fill(const SequenceGroup::CPtr& sequence_group, const Sequence::CPtr& sequence) override {
        const size_t num_scheduled_tokens = sequence_group->get_num_scheduled_tokens();
        const size_t num_processed_tokens = sequence_group->get_num_processed_tokens();
        const size_t prompt_len = sequence_group->get_prompt_len();
        // A scheduled window may end the prompt and continue with generated tokens (e.g. recompute after preemption)
        const size_t num_scheduled_prompt_tokens =
            num_processed_tokens < prompt_len ? std::min(num_scheduled_tokens, prompt_len - num_processed_tokens) : 0;
        const size_t num_generated_tokens = num_scheduled_tokens - num_scheduled_prompt_tokens;

        float* dst = m_ngram_embeddings.data<float>() + m_filled_tokens_offset * m_per_token_size;
        m_filled_tokens_offset += num_scheduled_tokens;

        const ov::Tensor& prompt_ngram_embeddings = sequence_group->get_ngram_embeddings();
        if (!prompt_ngram_embeddings) {
            // Request tensors keep rows of earlier steps, so a group without the input must clear its own rows.
            std::fill_n(dst, num_scheduled_tokens * m_per_token_size, 0.0f);
            return;
        }

        if (num_scheduled_prompt_tokens > 0) {
            OPENVINO_ASSERT(prompt_ngram_embeddings.get_size() == prompt_len * m_per_token_size,
                "stored ngram_embeddings have ", prompt_ngram_embeddings.get_size(), " elements, expected ",
                prompt_len * m_per_token_size);
            std::copy_n(prompt_ngram_embeddings.data<const float>() + num_processed_tokens * m_per_token_size,
                        num_scheduled_prompt_tokens * m_per_token_size,
                        dst);
        }

        if (num_generated_tokens > 0) {
            const auto& generated_ids = sequence->get_generated_ids();
            const size_t generated_offset_from_prompt = num_processed_tokens + num_scheduled_prompt_tokens - prompt_len;

            ov::Tensor input_ids(ov::element::i64, {1, num_generated_tokens});
            std::copy_n(generated_ids.begin() + generated_offset_from_prompt, num_generated_tokens, input_ids.data<int64_t>());

            const ov::Tensor& prompt_ngram_history = sequence_group->get_ngram_history();
            OPENVINO_ASSERT(prompt_ngram_history, "ngram_history not stored for sequence group");
            ov::Tensor ngram_history(ov::element::i64, {1, prompt_ngram_history.get_size()});
            fill_ngram_history(
                prompt_ngram_history,
                generated_ids,
                generated_offset_from_prompt,
                ngram_history.data<int64_t>()
            );

            const ov::Tensor new_ngram_embeddings = m_ngram_embeds_callback(input_ids, ngram_history);
            OPENVINO_ASSERT(new_ngram_embeddings.get_element_type() == ov::element::f32,
                "ngram_embeddings_callback must return a tensor with element type f32");
            OPENVINO_ASSERT(new_ngram_embeddings.get_size() == num_generated_tokens * m_per_token_size,
                "ngram_embeddings_callback returned ", new_ngram_embeddings.get_size(), " elements, expected ",
                num_generated_tokens * m_per_token_size);
            std::copy_n(new_ngram_embeddings.data<const float>(),
                        num_generated_tokens * m_per_token_size,
                        dst + num_scheduled_prompt_tokens * m_per_token_size);
        }
    }

    void set_generation_step_inputs(ov::InferRequest& request, const SdpaGenerationStep& step) const override {
        if (!step.lm_extra_inputs.count("ngram_embeddings") || !m_ngram_embeds_callback) {
            return;
        }
        const auto ngram_history_it = step.lm_extra_inputs.find("ngram_history");
        OPENVINO_ASSERT(ngram_history_it != step.lm_extra_inputs.end(),
            "ngram_history extra input is required to compute ngram embeddings of generated tokens");
        const ov::Tensor& prompt_ngram_history = ngram_history_it->second;
        const size_t ngram_history_size = prompt_ngram_history.get_size();

        ov::Tensor ngram_history(ov::element::i64, {step.rows.size(), ngram_history_size});
        int64_t* ngram_history_data = ngram_history.data<int64_t>();
        for (const auto& row : step.rows) {
            const size_t generated_offset_from_prompt =
                row.sequence_group->get_num_processed_tokens() - row.sequence_group->get_prompt_len();
            fill_ngram_history(prompt_ngram_history,
                               row.sequence->get_generated_ids(),
                               generated_offset_from_prompt,
                               ngram_history_data);
            ngram_history_data += ngram_history_size;
        }
        request.set_tensor("ngram_embeddings", m_ngram_embeds_callback(step.new_input_ids, ngram_history));
    }

private:
    std::function<ov::Tensor(const ov::Tensor& input_ids, const ov::Tensor& ngram_history)> m_ngram_embeds_callback;

    ov::Tensor m_ngram_embeddings;
    size_t m_filled_tokens_offset = 0;
    size_t m_per_token_size = 0;  // num_layers * embed_dim
};

}  // namespace ov::genai

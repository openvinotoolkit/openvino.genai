// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

#include <openvino/runtime/tensor.hpp>

#include "lm_extra_inputs/extra_input_filler.hpp"
#include "sequence_group.hpp"

namespace ov::genai {

// Fills per_layer_inputs (e.g. Gemma4): prompt rows come from the group, generated rows from the callback.
class PerLayerInputsFiller : public ExtraInputFiller {
public:
    explicit PerLayerInputsFiller(std::function<ov::Tensor(const ov::Tensor&)> callback)
        : m_embeds_callback(std::move(callback)) {}

    std::vector<ExtraInputTensorDesc> plan(const std::vector<SequenceGroup::CPtr>& scheduled_groups,
                                           size_t total_num_tokens) override {
        m_per_layer_inputs = {};
        m_filled_tokens_offset = 0;
        m_per_token_size = 0;

        // Any carrying group activates the filler, since a batch may mix requests with and without per_layer_inputs.
        ov::Shape carrying_shape;
        for (const auto& sequence_group : scheduled_groups) {
            if (!carries_per_layer_inputs(sequence_group)) {
                continue;
            }
            const ov::Tensor& per_layer_inputs = sequence_group->get_per_layer_inputs();
            OPENVINO_ASSERT(per_layer_inputs.get_element_type() == ov::element::f32,
                            "per_layer_inputs must have element type f32");
            const ov::Shape& shape = per_layer_inputs.get_shape();
            OPENVINO_ASSERT(shape.size() == 4 && shape[0] == 1,
                            "per_layer_inputs must have shape [1, tokens, num_hidden_layers, hidden_size]");
            if (carrying_shape.empty()) {
                carrying_shape = shape;
                continue;
            }
            OPENVINO_ASSERT(
                shape[2] == carrying_shape[2] && shape[3] == carrying_shape[3],
                "per_layer_inputs of scheduled groups must have the same num_hidden_layers and hidden_size, got ",
                carrying_shape,
                " and ",
                shape);
        }
        if (carrying_shape.empty()) {
            return {};
        }

        OPENVINO_ASSERT(m_embeds_callback,
            "per_layer_embeddings_callback is not set while per_layer_inputs is provided");

        const size_t num_hidden_layers = carrying_shape[2];
        const size_t hidden_size = carrying_shape[3];
        m_per_token_size = num_hidden_layers * hidden_size;
        // PA model expects [total_num_tokens, 1, num_hidden_layers, hidden_size] input shape
        return {{"per_layer_inputs", {total_num_tokens, 1, num_hidden_layers, hidden_size}, ov::element::f32}};
    }

    void bind(std::vector<ov::Tensor> tensors) override {
        OPENVINO_ASSERT(tensors.size() == 1, "PerLayerInputsFiller expects 1 tensor, got ", tensors.size());
        m_per_layer_inputs = tensors[0];
    }

    void fill(const SequenceGroup::CPtr& sequence_group, const Sequence::CPtr& sequence) override {
        const size_t num_scheduled_tokens = sequence_group->get_num_scheduled_tokens();
        const size_t num_processed_tokens = sequence_group->get_num_processed_tokens();
        const size_t prompt_len = sequence_group->get_prompt_len();
        // A scheduled window may end the prompt and continue with generated tokens (e.g. recompute after preemption)
        const size_t num_scheduled_prompt_tokens =
            num_processed_tokens < prompt_len ? std::min(num_scheduled_tokens, prompt_len - num_processed_tokens) : 0;
        const size_t num_generated_tokens = num_scheduled_tokens - num_scheduled_prompt_tokens;

        float* dst = m_per_layer_inputs.data<float>() + m_filled_tokens_offset * m_per_token_size;

        // Request buffers keep rows from earlier steps, so a group without per_layer_inputs gets zeros.
        if (!carries_per_layer_inputs(sequence_group)) {
            std::fill_n(dst, num_scheduled_tokens * m_per_token_size, 0.0f);
            m_filled_tokens_offset += num_scheduled_tokens;
            return;
        }

        // Initial per_layer_inputs and per_layer_inputs_callback output have shape [1, total_num_tokens, num_hidden_layers, hidden_size].
        // PA model expects [total_num_tokens, 1, num_hidden_layers, hidden_size] input shape.
        if (num_scheduled_prompt_tokens > 0) {
            const auto& initial_per_layer_inputs = sequence_group->get_per_layer_inputs();
            OPENVINO_ASSERT(initial_per_layer_inputs.get_element_type() == ov::element::f32,
                "per_layer_inputs must have element type f32");
            OPENVINO_ASSERT(initial_per_layer_inputs.get_size() >=
                                (num_processed_tokens + num_scheduled_prompt_tokens) * m_per_token_size,
                "stored per_layer_inputs has ", initial_per_layer_inputs.get_size(), " elements, expected at least ",
                (num_processed_tokens + num_scheduled_prompt_tokens) * m_per_token_size);
            std::copy_n(initial_per_layer_inputs.data<const float>() + num_processed_tokens * m_per_token_size,
                        num_scheduled_prompt_tokens * m_per_token_size,
                        dst);
        }

        if (num_generated_tokens > 0) {
            const auto& generated_ids = sequence->get_generated_ids();
            const size_t generated_offset_from_prompt = num_processed_tokens + num_scheduled_prompt_tokens - prompt_len;
            ov::Tensor input_ids(ov::element::i64, {1, num_generated_tokens});
            std::copy_n(generated_ids.begin() + generated_offset_from_prompt, num_generated_tokens, input_ids.data<int64_t>());

            const ov::Tensor per_layer_embeds = m_embeds_callback(input_ids);
            OPENVINO_ASSERT(per_layer_embeds.get_element_type() == ov::element::f32,
                "per_layer_embeddings_callback must return a tensor with element type f32");
            OPENVINO_ASSERT(per_layer_embeds.get_size() >= num_generated_tokens * m_per_token_size,
                "per_layer_embeddings_callback returned ", per_layer_embeds.get_size(),
                " elements, expected at least ", num_generated_tokens * m_per_token_size);
            std::copy_n(per_layer_embeds.data<const float>(),
                        num_generated_tokens * m_per_token_size,
                        dst + num_scheduled_prompt_tokens * m_per_token_size);
        }

        m_filled_tokens_offset += num_scheduled_tokens;
    }

    // One batched callback call for all rows keeps get_lm_encoded_results() outputs unchanged.
    void set_generation_step_inputs(ov::InferRequest& request, const SdpaGenerationStep& step) const override {
        if (step.lm_extra_inputs.count("per_layer_inputs") && m_embeds_callback) {
            request.set_tensor("per_layer_inputs", m_embeds_callback(step.new_input_ids));
        }
    }

private:
    static bool carries_per_layer_inputs(const SequenceGroup::CPtr& sequence_group) {
        const ov::Tensor& per_layer_inputs = sequence_group->get_per_layer_inputs();
        return per_layer_inputs && per_layer_inputs.get_size() > 0;
    }

    std::function<ov::Tensor(const ov::Tensor& input_ids)> m_embeds_callback;

    ov::Tensor m_per_layer_inputs;
    size_t m_filled_tokens_offset = 0;
    size_t m_per_token_size = 0;  // num_hidden_layers * hidden_size
};

}  // namespace ov::genai

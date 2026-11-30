// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include <openvino/runtime/tensor.hpp>

#include "lm_extra_inputs/extra_input_filler.hpp"
#include "lm_extra_inputs/extra_input_schema.hpp"
#include "sequence_group.hpp"

namespace ov::genai {

// Fills token_type_ids (e.g. Gemma3, Gemma4, Molmo2): prompt rows take the group's types, generated rows get 0.
class TokenTypeIdsFiller : public ExtraInputFiller {
public:
    std::vector<ExtraInputTensorDesc> plan(const std::vector<SequenceGroup::CPtr>& scheduled_groups,
                                           size_t total_num_tokens) override {
        m_group_token_type_ids.clear();
        m_token_type_ids = {};
        m_filled_tokens_offset = 0;
        m_last_group = nullptr;
        m_group_index = 0;

        // Handles share the group's data; looking them up once per group saves a map lookup per beam.
        bool any_typed = false;
        m_group_token_type_ids.reserve(scheduled_groups.size());
        for (const auto& sequence_group : scheduled_groups) {
            m_group_token_type_ids.push_back(sequence_group->get_lm_extra_input(TOKEN_TYPE_IDS));
            any_typed = any_typed || static_cast<bool>(m_group_token_type_ids.back());
        }
        if (!any_typed) {
            return {};
        }
        return {{"token_type_ids", {total_num_tokens, 1}, ov::element::i64}};
    }

    void bind(std::vector<ov::Tensor> tensors) override {
        OPENVINO_ASSERT(tensors.size() == 1, "TokenTypeIdsFiller expects 1 tensor, got ", tensors.size());
        m_token_type_ids = tensors[0];
    }

    void fill(const SequenceGroup::CPtr& sequence_group, const Sequence::CPtr& /*sequence*/) override {
        // The cached types are indexed by batch position, so count group changes across calls.
        if (sequence_group.get() != m_last_group) {
            if (m_last_group) {
                ++m_group_index;
            }
            m_last_group = sequence_group.get();
        }
        OPENVINO_ASSERT(m_group_index < m_group_token_type_ids.size(),
                        "Token type IDs are not planned for group index ",
                        m_group_index);

        const ov::Tensor& token_type_ids = m_group_token_type_ids[m_group_index];
        const int64_t* types = token_type_ids ? token_type_ids.data<const int64_t>() : nullptr;
        const size_t num_scheduled_tokens = sequence_group->get_num_scheduled_tokens();
        const size_t group_position_id = sequence_group->get_num_processed_tokens();
        const size_t prompt_len = sequence_group->get_prompt_len();
        int64_t* dst = m_token_type_ids.data<int64_t>() + m_filled_tokens_offset;
        // Request buffers keep rows from earlier steps, so untyped rows and rows past the prompt get 0.
        for (size_t j = 0; j < num_scheduled_tokens; ++j) {
            const size_t pos = group_position_id + j;
            dst[j] = types && pos < prompt_len ? types[pos] : 0;
        }
        m_filled_tokens_offset += num_scheduled_tokens;
    }

    // Generated tokens are text, so every row of a generation step gets type 0.
    void set_generation_step_inputs(ov::InferRequest& request, const SdpaGenerationStep& step) const override {
        if (!step.lm_extra_inputs.count("token_type_ids")) {
            return;
        }
        ov::Tensor token_type_ids(ov::element::i64, {step.new_input_ids.get_shape()[0], 1});
        std::fill_n(token_type_ids.data<int64_t>(), token_type_ids.get_size(), 0);
        request.set_tensor("token_type_ids", token_type_ids);
    }

private:
    // An empty tensor marks an untyped group.
    std::vector<ov::Tensor> m_group_token_type_ids;
    ov::Tensor m_token_type_ids;
    size_t m_filled_tokens_offset = 0;
    const SequenceGroup* m_last_group = nullptr;
    size_t m_group_index = 0;
};

}  // namespace ov::genai

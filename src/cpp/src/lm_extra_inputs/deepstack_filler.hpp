// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <string>
#include <vector>

#include <openvino/runtime/tensor.hpp>

#include "lm_extra_inputs/extra_input_filler.hpp"
#include "lm_extra_inputs/extra_input_schema.hpp"
#include "sequence_group.hpp"

namespace ov::genai {

// Fills deepstack_visual_embeds and visual_pos_masks (e.g. Qwen3-VL).
class DeepstackFiller : public ExtraInputFiller {
public:
    std::vector<ExtraInputTensorDesc> plan(const std::vector<SequenceGroup::CPtr>& scheduled_groups,
                                           size_t total_num_tokens) override {
        m_deepstack_group_data_list.clear();
        m_deepstack_layers_num = 0;
        m_total_scheduled_vision_tokens = 0;
        m_deepstack_embeds_write_offset = 0;
        m_have_deepstack_visual_inputs = false;
        m_hidden_size = 0;
        m_deepstack_visual_embeds = {};
        m_visual_pos_masks_data = nullptr;
        m_visual_pos_masks_offset = 0;
        m_last_group = nullptr;
        m_group_index = 0;

        m_deepstack_group_data_list.reserve(scheduled_groups.size());
        for (const auto& sequence_group : scheduled_groups) {
            aggregate_deepstack_data(sequence_group);
        }
        if (!m_have_deepstack_visual_inputs) {
            return {};
        }

        m_hidden_size = scheduled_groups[0]->get_hidden_size();
        return {
            {"deepstack_visual_embeds",
             {m_deepstack_layers_num, std::max(m_total_scheduled_vision_tokens, size_t(1)), m_hidden_size},
             ov::element::f32},
            {"visual_pos_masks", {1, total_num_tokens}, ov::element::boolean},
        };
    }

    void bind(std::vector<ov::Tensor> tensors) override {
        OPENVINO_ASSERT(tensors.size() == 2, "DeepstackFiller expects 2 tensors, got ", tensors.size());
        m_deepstack_visual_embeds = tensors[0];
        std::fill_n(m_deepstack_visual_embeds.data<float>(), m_deepstack_visual_embeds.get_size(), 0.0f);
        m_visual_pos_masks_data = tensors[1].data<bool>();
        std::fill_n(m_visual_pos_masks_data, tensors[1].get_size(), false);
    }

    void fill(const SequenceGroup::CPtr& sequence_group, const Sequence::CPtr& /*sequence*/) override {
        // The group data is indexed by batch position, so count group changes across calls.
        if (sequence_group.get() != m_last_group) {
            if (m_last_group) {
                ++m_group_index;
            }
            m_last_group = sequence_group.get();
        }

        OPENVINO_ASSERT(
            m_group_index < m_deepstack_group_data_list.size(),
            "Deepstack group data list does not contain data for group index " + std::to_string(m_group_index));

        const auto& deepstack_group_data = m_deepstack_group_data_list[m_group_index];
        const size_t num_scheduled_tokens = sequence_group->get_num_scheduled_tokens();
        const size_t group_position_id = sequence_group->get_num_processed_tokens();
        const auto& mask = sequence_group->get_lm_extra_input(VISUAL_POS_MASKS);
        // A mask without embeds would mark rows that are never written, so only carrying groups use it.
        const bool* mask_src = deepstack_group_data.carries ? mask.data<const bool>() : nullptr;
        const size_t mask_size = deepstack_group_data.carries ? mask.get_size() : 0;
        bool* mask_dst = m_visual_pos_masks_data + m_visual_pos_masks_offset;
        for (size_t j = 0; j < num_scheduled_tokens; ++j) {
            const size_t pos = group_position_id + j;
            mask_dst[j] = pos < mask_size ? mask_src[pos] : false;
        }
        m_visual_pos_masks_offset += num_scheduled_tokens;

        fill_deepstack_visual_embeds(sequence_group, deepstack_group_data);
    }

    void set_generation_step_inputs(ov::InferRequest& request, const SdpaGenerationStep& step) const override {
        const auto deepstack_it = step.lm_extra_inputs.find("deepstack_visual_embeds");
        if (deepstack_it != step.lm_extra_inputs.end()) {
            const ov::Tensor& tensor = deepstack_it->second;
            ov::Shape new_shape = tensor.get_shape();
            new_shape[1] = 1;
            ov::Tensor new_deepstack_visual_embeds{tensor.get_element_type(), new_shape};
            std::fill_n(new_deepstack_visual_embeds.data<float>(), new_deepstack_visual_embeds.get_size(), 0.0f);
            request.set_tensor("deepstack_visual_embeds", new_deepstack_visual_embeds);
        }
        const auto mask_it = step.lm_extra_inputs.find("visual_pos_masks");
        if (mask_it != step.lm_extra_inputs.end()) {
            ov::Tensor new_visual_pos_masks{mask_it->second.get_element_type(), {step.prompt_batch_size, 1}};
            std::fill_n(new_visual_pos_masks.data<bool>(), new_visual_pos_masks.get_size(), false);
            request.set_tensor("visual_pos_masks", new_visual_pos_masks);
        }
    }

private:
    struct DeepstackGroupData {
        size_t scheduled_vision_tokens_num = 0;
        size_t vision_tokens_offset = 0;
        bool carries = false;
    };

    std::vector<DeepstackGroupData> m_deepstack_group_data_list;
    size_t m_deepstack_layers_num = 0;
    size_t m_total_scheduled_vision_tokens = 0;
    size_t m_deepstack_embeds_write_offset = 0;
    bool m_have_deepstack_visual_inputs = false;
    size_t m_hidden_size = 0;

    ov::Tensor m_deepstack_visual_embeds;
    bool* m_visual_pos_masks_data = nullptr;
    size_t m_visual_pos_masks_offset = 0;

    const SequenceGroup* m_last_group = nullptr;
    size_t m_group_index = 0;

    // Records one entry per group, so fill() can look it up by batch position.
    void aggregate_deepstack_data(const SequenceGroup::CPtr& sequence_group) {
        DeepstackGroupData deepstack_group_data{};
        const ov::Tensor& deepstack = sequence_group->get_lm_extra_input(DEEPSTACK_VISUAL_EMBEDS);
        const ov::Tensor& mask = sequence_group->get_lm_extra_input(VISUAL_POS_MASKS);
        deepstack_group_data.carries = deepstack && mask;
        if (!deepstack_group_data.carries) {
            m_deepstack_group_data_list.push_back(deepstack_group_data);
            return;
        }
        m_have_deepstack_visual_inputs = true;

        const size_t num_sequences = sequence_group->num_running_seqs();
        const auto& deepstack_shape = deepstack.get_shape();
        if (m_deepstack_layers_num == 0) {
            m_deepstack_layers_num = deepstack_shape[0];
        } else {
            OPENVINO_ASSERT(m_deepstack_layers_num == deepstack_shape[0],
                "Inconsistent number of deepstack layers across sequence groups");
        }

        // Count scheduled vision tokens based on visual_pos_masks to sync with deepstack_visual_embeds
        const bool* mask_data = mask.data<const bool>();
        const size_t mask_size = mask.get_size();
        const size_t num_scheduled_tokens = sequence_group->get_num_scheduled_tokens();
        const size_t group_position_id = sequence_group->get_num_processed_tokens();
        const size_t prompt_len = sequence_group->get_prompt_len();

        // fill_deepstack_visual_embeds() copies one row per marked position, so the counts must match.
        // A text turn is the exception: a zero [L, 1, H] placeholder with no marked positions.
        OPENVINO_ASSERT(mask_size >= prompt_len,
                        "visual_pos_masks has ",
                        mask_size,
                        " elements, fewer than the prompt length ",
                        prompt_len);
        const size_t rows = deepstack_shape[1];
        const auto marked_positions = static_cast<size_t>(std::count(mask_data, mask_data + mask_size, true));
        OPENVINO_ASSERT(marked_positions == rows || (marked_positions == 0 && rows == 1),
                        "deepstack_visual_embeds has ",
                        rows,
                        " rows but visual_pos_masks marks ",
                        marked_positions,
                        " vision positions");

        // Count vision tokens before the scheduled window
        for (size_t pos = 0; pos < group_position_id && pos < mask_size; ++pos) {
            if (mask_data[pos]) {
                deepstack_group_data.vision_tokens_offset++;
            }
        }

        // Count vision tokens within the scheduled window
        for (size_t j = 0; j < num_scheduled_tokens; ++j) {
            const size_t pos = group_position_id + j;
            if (pos < prompt_len && pos < mask_size && mask_data[pos]) {
                deepstack_group_data.scheduled_vision_tokens_num++;
            }
        }

        m_total_scheduled_vision_tokens += deepstack_group_data.scheduled_vision_tokens_num * num_sequences;
        m_deepstack_group_data_list.push_back(deepstack_group_data);
    }

    // Copies the vision rows of one sequence; the rows of a group's sequences follow each other.
    void fill_deepstack_visual_embeds(const SequenceGroup::CPtr& sequence_group,
                                      const DeepstackGroupData& deepstack_group_data) {
        if (m_total_scheduled_vision_tokens == 0) {
            OPENVINO_ASSERT(m_deepstack_visual_embeds.get_shape()[1] == 1,
                "Unexpected deepstack_visual_embeds shape when no vision tokens are scheduled");
        } else if (deepstack_group_data.scheduled_vision_tokens_num > 0) {
            const auto& deepstack = sequence_group->get_lm_extra_input(DEEPSTACK_VISUAL_EMBEDS);

            const float* src = deepstack.data<const float>();
            const size_t src_vision_tokens_num = deepstack.get_shape()[1];
            float* dst = m_deepstack_visual_embeds.data<float>();

            // Copy block of vision tokens within scheduled window per each deepstack layer
            const size_t vision_tokens_copy_num = deepstack_group_data.scheduled_vision_tokens_num;
            for (size_t layer = 0; layer < m_deepstack_layers_num; ++layer) {
                const size_t src_offset = layer * src_vision_tokens_num * m_hidden_size
                                        + deepstack_group_data.vision_tokens_offset * m_hidden_size;
                const size_t dst_offset = layer * m_total_scheduled_vision_tokens * m_hidden_size
                                        + m_deepstack_embeds_write_offset * m_hidden_size;
                std::copy_n(src + src_offset, vision_tokens_copy_num * m_hidden_size, dst + dst_offset);
            }
            m_deepstack_embeds_write_offset += vision_tokens_copy_num;
        }
    }
};

}  // namespace ov::genai

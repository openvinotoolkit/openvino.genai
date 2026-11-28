// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <string>
#include <vector>

#include <openvino/runtime/tensor.hpp>

#include "sequence_group.hpp"

namespace ov::genai {

/**
 * @brief Per-forward-call context for aggregating and filling deepstack visual embedding inputs.
 */
struct DeepstackContext {
    struct DeepstackGroupData {
        size_t scheduled_vision_tokens_num = 0;
        size_t vision_tokens_offset = 0;
    };

    std::vector<DeepstackGroupData> deepstack_group_data_list;
    size_t deepstack_layers_num = 0;
    size_t total_scheduled_vision_tokens = 0;
    size_t deepstack_embeds_write_offset = 0;
    bool have_deepstack_visual_inputs = false;

    void aggregate_deepstack_data(const SequenceGroup::CPtr& sequence_group, size_t num_sequence_groups) {
        if (sequence_group->get_deepstack_visual_embeds() && sequence_group->get_visual_pos_masks()) {
            have_deepstack_visual_inputs = true;
            deepstack_group_data_list.reserve(num_sequence_groups);
        }

        if (!have_deepstack_visual_inputs) {
            return;
        }

        const size_t num_sequences = sequence_group->num_running_seqs();
        const auto& deepstack_shape = sequence_group->get_deepstack_visual_embeds().get_shape();
        if (deepstack_layers_num == 0) {
            deepstack_layers_num = deepstack_shape[0];
        } else {
            OPENVINO_ASSERT(deepstack_layers_num == deepstack_shape[0],
                "Inconsistent number of deepstack layers across sequence groups");
        }

        // Count scheduled vision tokens based on visual_pos_masks to sync with deepstack_visual_embeds
        DeepstackGroupData deepstack_group_data{};
        if (const auto& mask = sequence_group->get_visual_pos_masks()) {
            const size_t num_scheduled_tokens = sequence_group->get_num_scheduled_tokens();
            const size_t group_position_id = sequence_group->get_num_processed_tokens();
            const size_t prompt_len = sequence_group->get_prompt_len();

            // Count vision tokens before the scheduled window
            for (size_t pos = 0; pos < group_position_id && pos < mask->size(); ++pos) {
                if ((*mask)[pos]) {
                    deepstack_group_data.vision_tokens_offset++;
                }
            }

            // Count vision tokens within the scheduled window
            for (size_t j = 0; j < num_scheduled_tokens; ++j) {
                const size_t pos = group_position_id + j;
                if (pos < prompt_len && pos < mask->size() && (*mask)[pos]) {
                    deepstack_group_data.scheduled_vision_tokens_num++;
                }
            }

            total_scheduled_vision_tokens += deepstack_group_data.scheduled_vision_tokens_num * num_sequences;
        }
        deepstack_group_data_list.push_back(deepstack_group_data);
    }

    void fill_deepstack_visual_embeds(
        ov::Tensor& deepstack_visual_embeds,
        const SequenceGroup::CPtr& sequence_group,
        size_t group_index,
        size_t hidden_size,
        size_t num_running_sequences
    ) {
        OPENVINO_ASSERT(have_deepstack_visual_inputs, "No deepstack visual inputs to fill");
        OPENVINO_ASSERT(group_index < deepstack_group_data_list.size(),
            "Deepstack group data list does not contain data for group index " + std::to_string(group_index));

        const auto& deepstack_group_data = deepstack_group_data_list[group_index];

        if (total_scheduled_vision_tokens == 0) {
            OPENVINO_ASSERT(deepstack_visual_embeds.get_shape()[1] == 1,
                "Unexpected deepstack_visual_embeds shape when no vision tokens are scheduled");
        } else if (deepstack_group_data.scheduled_vision_tokens_num > 0) {
            const auto& deepstack = sequence_group->get_deepstack_visual_embeds();
            
            const float* src = deepstack.data<const float>();
            const size_t src_vision_tokens_num = deepstack.get_shape()[1];
            float* dst = deepstack_visual_embeds.data<float>();

            // Copy block of vision tokens within scheduled window per each deepstack layer
            const size_t vision_tokens_copy_num = deepstack_group_data.scheduled_vision_tokens_num;
            for (size_t seq_idx = 0; seq_idx < num_running_sequences; ++seq_idx) {
                for (size_t layer = 0; layer < deepstack_layers_num; ++layer) {
                    const size_t src_offset = layer * src_vision_tokens_num * hidden_size
                                            + deepstack_group_data.vision_tokens_offset * hidden_size;
                    const size_t dst_offset = layer * total_scheduled_vision_tokens * hidden_size
                                            + (deepstack_embeds_write_offset + seq_idx * vision_tokens_copy_num) * hidden_size;
                    std::copy_n(src + src_offset, vision_tokens_copy_num * hidden_size, dst + dst_offset);
                }
            }
            deepstack_embeds_write_offset += vision_tokens_copy_num * num_running_sequences;
        }
    }
};

}  // namespace ov::genai

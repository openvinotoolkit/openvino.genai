// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "extra_input_test_utils.hpp"

using namespace ov::genai;
using namespace extra_input_test;

namespace {

std::vector<float> concat(std::vector<float> first, const std::vector<float>& second) {
    first.insert(first.end(), second.begin(), second.end());
    return first;
}

void schedule_prompts(const std::vector<SequenceGroup::Ptr>& groups) {
    for (const auto& group : groups) {
        group->schedule_tokens(group->get_prompt_len());
    }
}

void finish_iterations(const std::vector<SequenceGroup::Ptr>& groups) {
    for (const auto& group : groups) {
        group->finish_iteration();
    }
}

class TestPerLayerInputsFiller : public ExtraInputRunnerTest {
protected:
    static constexpr size_t PER_TOKEN_SIZE = NUM_LAYERS * LAYER_DIM;

    // Prompt rows of a group: request_id * 1000 + flat element index.
    static std::vector<float> prompt_slice(uint64_t request_id, size_t num_tokens) {
        std::vector<float> values(num_tokens * PER_TOKEN_SIZE);
        std::iota(values.begin(), values.end(), static_cast<float>(request_id * 1000));
        return values;
    }

    // Rows the fake per-layer callback returns for one token.
    static std::vector<float> token_rows(int64_t token) {
        std::vector<float> values(PER_TOKEN_SIZE);
        for (size_t e = 0; e < PER_TOKEN_SIZE; ++e) {
            values[e] = static_cast<float>(token * 100 + static_cast<int64_t>(e));
        }
        return values;
    }

    static std::vector<float> zero_rows(size_t num_tokens) {
        return std::vector<float>(num_tokens * PER_TOKEN_SIZE, 0.0f);
    }

    SequenceGroup::Ptr make_carrying_group(uint64_t request_id,
                                           size_t prompt_len,
                                           size_t num_layers = NUM_LAYERS,
                                           const GenerationConfig& config = utils::get_greedy_config()) {
        ov::Tensor rows(ov::element::f32, {1, prompt_len, num_layers, LAYER_DIM});
        std::iota(rows.data<float>(), rows.data<float>() + rows.get_size(), static_cast<float>(request_id * 1000));
        return make_embeddings_group(request_id, prompt_len, {{"per_layer_inputs", rows}}, config);
    }

    SequenceGroup::Ptr make_lacking_group(uint64_t request_id, size_t prompt_len) {
        return make_embeddings_group(request_id, prompt_len, {});
    }

    void forward(const std::vector<SequenceGroup::Ptr>& groups) {
        m_runner.forward(groups, make_scheduler_output(groups));
    }

    ov::Shape per_layer_shape() {
        return m_runner.get_infer_request().get_tensor("per_layer_inputs").get_shape();
    }

    std::vector<float> per_layer_values() {
        return request_values<float>(m_runner, "per_layer_inputs");
    }

    static Sequence::Ptr first_sequence(const SequenceGroup::Ptr& group) {
        return group->get_running_sequences()[0];
    }
};

}  // namespace

// The carrying group has request id 1 and a 2-token prompt, the lacking group has request id 2 and a 3-token prompt.
class TestPerLayerInputsFillerMixedOrder : public TestPerLayerInputsFiller, public testing::WithParamInterface<bool> {
protected:
    bool carrying_first() const {
        return GetParam();
    }

    std::vector<SequenceGroup::Ptr> make_mixed_groups() {
        auto carrying = make_carrying_group(1, 2);
        auto lacking = make_lacking_group(2, 3);
        return carrying_first() ? std::vector<SequenceGroup::Ptr>{carrying, lacking}
                                : std::vector<SequenceGroup::Ptr>{lacking, carrying};
    }

    std::vector<float> in_batch_order(const std::vector<float>& carrying_rows,
                                      const std::vector<float>& lacking_rows) const {
        return carrying_first() ? concat(carrying_rows, lacking_rows) : concat(lacking_rows, carrying_rows);
    }
};

TEST_P(TestPerLayerInputsFillerMixedOrder, prefill_copies_carrying_rows_and_zeros_lacking_rows) {
    const auto groups = make_mixed_groups();
    schedule_prompts(groups);

    ASSERT_NO_THROW(forward(groups));

    EXPECT_EQ(per_layer_shape(), (ov::Shape{5, 1, NUM_LAYERS, LAYER_DIM}));
    EXPECT_EQ(per_layer_values(), in_batch_order(prompt_slice(1, 2), zero_rows(3)));
    EXPECT_TRUE(per_layer_calls().empty());
}

TEST_P(TestPerLayerInputsFillerMixedOrder, generation_calls_callback_only_for_carrying_group) {
    const auto groups = make_mixed_groups();
    // Mark the prompts processed without a prefill forward, so this case checks the generation step alone.
    schedule_prompts(groups);
    finish_iterations(groups);

    const auto& carrying = carrying_first() ? groups[0] : groups[1];
    const auto& lacking = carrying_first() ? groups[1] : groups[0];
    append_generated_token(m_runner, carrying, first_sequence(carrying), 7);
    append_generated_token(m_runner, lacking, first_sequence(lacking), 9);
    for (const auto& group : groups) {
        group->schedule_tokens(1);
    }

    ASSERT_NO_THROW(forward(groups));

    EXPECT_EQ(per_layer_shape(), (ov::Shape{2, 1, NUM_LAYERS, LAYER_DIM}));
    EXPECT_EQ(per_layer_values(), in_batch_order(token_rows(7), zero_rows(1)));
    EXPECT_EQ(per_layer_calls(), (std::vector<std::vector<int64_t>>{{7}}));
}

INSTANTIATE_TEST_SUITE_P(TestPerLayerInputsFiller,
                         TestPerLayerInputsFillerMixedOrder,
                         testing::Bool(),
                         [](const testing::TestParamInfo<bool>& info) {
                             return info.param ? "CarryingFirst" : "LackingFirst";
                         });

TEST_F(TestPerLayerInputsFiller, beam_search_calls_callback_per_sequence_in_sequence_order) {
    const auto group = make_carrying_group(1, 2, NUM_LAYERS, utils::get_beam_search_config());
    const std::vector<SequenceGroup::Ptr> groups{group};
    schedule_prompts(groups);
    forward(groups);
    finish_iterations(groups);

    append_generated_token(m_runner, group, first_sequence(group), 7);
    group->schedule_tokens(1);
    forward(groups);
    finish_iterations(groups);

    // Both beams share token 7 and then diverge.
    const auto forked = group->fork_sequence(first_sequence(group));
    append_generated_token(m_runner, group, first_sequence(group), 11);
    append_generated_token(m_runner, group, forked, 12);
    group->schedule_tokens(1);
    ASSERT_EQ(group->get_running_sequences().size(), 2u);

    forward(groups);

    EXPECT_EQ(per_layer_shape(), (ov::Shape{2, 1, NUM_LAYERS, LAYER_DIM}));
    EXPECT_EQ(per_layer_values(), concat(token_rows(11), token_rows(12)));
    EXPECT_EQ(per_layer_calls(), (std::vector<std::vector<int64_t>>{{7}, {11}, {12}}));
}

TEST_F(TestPerLayerInputsFiller, validation_window_passes_all_scheduled_ids_to_callback) {
    const auto group = make_carrying_group(1, 2);
    const std::vector<SequenceGroup::Ptr> groups{group};
    schedule_prompts(groups);
    forward(groups);
    finish_iterations(groups);

    for (const int64_t token : {7, 8, 9}) {
        append_generated_token(m_runner, group, first_sequence(group), token);
    }
    group->schedule_tokens(3);

    forward(groups);

    EXPECT_EQ(per_layer_shape(), (ov::Shape{3, 1, NUM_LAYERS, LAYER_DIM}));
    EXPECT_EQ(per_layer_values(), concat(concat(token_rows(7), token_rows(8)), token_rows(9)));
    EXPECT_EQ(per_layer_calls(), (std::vector<std::vector<int64_t>>{{7, 8, 9}}));
}

TEST_F(TestPerLayerInputsFiller, window_crossing_prompt_end_copies_prompt_rows_and_calls_callback_for_rest) {
    const auto group = make_carrying_group(1, 2);
    append_generated_token(m_runner, group, first_sequence(group), 7);
    append_generated_token(m_runner, group, first_sequence(group), 8);
    // A recompute after preemption: the last prompt token and both generated tokens run in one window.
    group->update_processed_tokens_num(1);
    group->schedule_tokens(3);

    ASSERT_NO_THROW(forward({group}));

    const auto prompt = prompt_slice(1, 2);
    const auto second_prompt_row = std::vector<float>(prompt.begin() + PER_TOKEN_SIZE, prompt.end());
    EXPECT_EQ(per_layer_shape(), (ov::Shape{3, 1, NUM_LAYERS, LAYER_DIM}));
    EXPECT_EQ(per_layer_values(), concat(concat(second_prompt_row, token_rows(7)), token_rows(8)));
    EXPECT_EQ(per_layer_calls(), (std::vector<std::vector<int64_t>>{{7, 8}}));
}

TEST_F(TestPerLayerInputsFiller, lacking_group_zeros_rows_left_by_previous_step) {
    const std::vector<SequenceGroup::Ptr> first_step{make_carrying_group(1, 3)};
    schedule_prompts(first_step);
    forward(first_step);
    ASSERT_EQ(per_layer_values(), prompt_slice(1, 3));

    // Same row count, so the request buffer is reused and the lacking rows held group 1 data.
    const std::vector<SequenceGroup::Ptr> second_step{make_lacking_group(2, 2), make_carrying_group(3, 1)};
    schedule_prompts(second_step);
    forward(second_step);

    EXPECT_EQ(per_layer_shape(), (ov::Shape{3, 1, NUM_LAYERS, LAYER_DIM}));
    EXPECT_EQ(per_layer_values(), concat(zero_rows(2), prompt_slice(3, 1)));
}

TEST_F(TestPerLayerInputsFiller, carrying_groups_with_different_layer_counts_assert) {
    const std::vector<SequenceGroup::Ptr> groups{make_carrying_group(1, 2), make_carrying_group(2, 2, NUM_LAYERS + 1)};
    schedule_prompts(groups);

    // Match the plan() message: with the groups swapped, the fill() size assert would also throw.
    try {
        forward(groups);
        FAIL() << "forward() accepted per_layer_inputs with different layer counts";
    } catch (const ov::AssertFailure& error) {
        EXPECT_THAT(error.what(), testing::HasSubstr("must have the same num_hidden_layers and hidden_size"));
    }
}

TEST_F(TestPerLayerInputsFiller, callback_returning_extra_elements_assert) {
    // One layer too many per token: copying only the expected prefix would silently misalign the rows.
    m_runner.set_extra_input_fillers(create_extra_input_fillers(
        [](const ov::Tensor& input_ids) {
            return make_token_rows(input_ids, NUM_LAYERS + 1, LAYER_DIM);
        },
        nullptr));
    const auto group = make_carrying_group(1, 2);
    const std::vector<SequenceGroup::Ptr> groups{group};
    schedule_prompts(groups);
    forward(groups);
    finish_iterations(groups);
    append_generated_token(m_runner, group, first_sequence(group), 7);
    group->schedule_tokens(1);

    try {
        forward(groups);
        FAIL() << "forward() accepted a per-layer callback result with extra elements";
    } catch (const ov::AssertFailure& error) {
        EXPECT_THAT(error.what(),
                    testing::HasSubstr("per_layer_embeddings_callback returned " +
                                       std::to_string((NUM_LAYERS + 1) * LAYER_DIM) + " elements, expected " +
                                       std::to_string(PER_TOKEN_SIZE)));
    }
}

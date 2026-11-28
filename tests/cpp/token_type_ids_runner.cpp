// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include "extra_input_test_utils.hpp"

using namespace ov::genai;
using namespace extra_input_test;

namespace {

// Token types of a typed group: request_id * 10 + 1 + position, so no row is zero by chance.
std::vector<int64_t> prompt_types(uint64_t request_id, size_t prompt_len) {
    std::vector<int64_t> types(prompt_len);
    std::iota(types.begin(), types.end(), static_cast<int64_t>(request_id * 10 + 1));
    return types;
}

SequenceGroup::Ptr make_typed_group(uint64_t request_id,
                                    size_t prompt_len,
                                    const GenerationConfig& config = utils::get_greedy_config()) {
    ov::Tensor types(ov::element::i64, {1, prompt_len});
    const std::vector<int64_t> values = prompt_types(request_id, prompt_len);
    std::copy(values.begin(), values.end(), types.data<int64_t>());
    return make_embeddings_group(request_id, prompt_len, {{"token_type_ids", types}}, config);
}

SequenceGroup::Ptr make_untyped_group(uint64_t request_id, size_t prompt_len) {
    return make_embeddings_group(request_id, prompt_len, {});
}

void schedule_prompts(const std::vector<SequenceGroup::Ptr>& groups) {
    for (const auto& group : groups) {
        group->schedule_tokens(group->get_prompt_len());
    }
}

std::vector<int64_t> concat(std::vector<int64_t> first, const std::vector<int64_t>& second) {
    first.insert(first.end(), second.begin(), second.end());
    return first;
}

class TestModelRunnerTokenTypeIds : public ExtraInputRunnerTest {
protected:
    std::vector<int64_t> forward_and_read_types(const std::vector<SequenceGroup::Ptr>& groups) {
        m_runner.forward(groups, make_scheduler_output(groups));
        return request_values<int64_t>(m_runner, "token_type_ids");
    }
};

class TestModelRunnerTokenTypeIdsOrder : public TestModelRunnerTokenTypeIds,
                                         public testing::WithParamInterface<bool> {};

}  // namespace

TEST_P(TestModelRunnerTokenTypeIdsOrder, mixed_prefill_writes_each_group_at_its_offset) {
    const bool typed_first = GetParam();
    const auto typed = make_typed_group(1, 2);
    const auto untyped = make_untyped_group(2, 3);
    const std::vector<SequenceGroup::Ptr> groups =
        typed_first ? std::vector<SequenceGroup::Ptr>{typed, untyped} : std::vector<SequenceGroup::Ptr>{untyped, typed};
    schedule_prompts(groups);

    const std::vector<int64_t> zeros(3, 0);
    const std::vector<int64_t> expected =
        typed_first ? concat(prompt_types(1, 2), zeros) : concat(zeros, prompt_types(1, 2));
    EXPECT_EQ(forward_and_read_types(groups), expected);
}

INSTANTIATE_TEST_SUITE_P(TestModelRunnerTokenTypeIds,
                         TestModelRunnerTokenTypeIdsOrder,
                         testing::Bool(),
                         [](const testing::TestParamInfo<bool>& info) {
                             return info.param ? "typed_first" : "untyped_first";
                         });

TEST_F(TestModelRunnerTokenTypeIds, untyped_rows_do_not_keep_previous_step_values) {
    const std::vector<SequenceGroup::Ptr> first_step{make_typed_group(1, 2), make_typed_group(2, 3)};
    schedule_prompts(first_step);
    ASSERT_EQ(forward_and_read_types(first_step), concat(prompt_types(1, 2), prompt_types(2, 3)));

    // The untyped group takes rows 2..4, which the previous step filled with group 2 types.
    const std::vector<SequenceGroup::Ptr> second_step{make_typed_group(3, 2), make_untyped_group(4, 3)};
    schedule_prompts(second_step);
    EXPECT_EQ(forward_and_read_types(second_step), concat(prompt_types(3, 2), std::vector<int64_t>(3, 0)));
}

TEST_F(TestModelRunnerTokenTypeIds, beam_search_generation_writes_zeros_for_every_sequence) {
    const auto beam_group = make_typed_group(1, 2, utils::get_beam_search_config());
    const std::vector<SequenceGroup::Ptr> prefill{beam_group};
    schedule_prompts(prefill);
    ASSERT_EQ(forward_and_read_types(prefill), prompt_types(1, 2));

    beam_group->finish_iteration();
    const auto parent = beam_group->get_running_sequences()[0];
    append_generated_token(m_runner, beam_group, parent, 7);
    beam_group->fork_sequence(parent);
    beam_group->schedule_tokens(1);
    ASSERT_EQ(beam_group->num_running_seqs(), 2u);

    // A prompt group after the beam group must start right after both beam rows.
    const auto next_prompt = make_typed_group(2, 2);
    next_prompt->schedule_tokens(2);
    const std::vector<SequenceGroup::Ptr> generation{beam_group, next_prompt};
    EXPECT_EQ(forward_and_read_types(generation), concat(std::vector<int64_t>(2, 0), prompt_types(2, 2)));
}

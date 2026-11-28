// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "lm_extra_inputs/ngram_embeddings_filler.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <openvino/core/except.hpp>
#include <openvino/runtime/tensor.hpp>
#include <string>
#include <vector>

#include "extra_input_test_utils.hpp"

using namespace ov::genai;

namespace {

const std::vector<int64_t> PROMPT_NGRAM_HISTORY = {10, 11, 12, 13};
const TokenIds GENERATED_IDS = {20, 21, 22, 23, 24, 25};

struct FillNgramHistoryCase {
    std::string name;
    size_t generated_offset;
    std::vector<int64_t> expected;
};

class TestFillNgramHistory : public testing::TestWithParam<FillNgramHistoryCase> {
protected:
    ov::Tensor m_prompt_ngram_history{ov::element::i64, {PROMPT_NGRAM_HISTORY.size()}};
    std::vector<int64_t> m_dst = std::vector<int64_t>(PROMPT_NGRAM_HISTORY.size(), -1);

    void SetUp() override {
        std::copy(PROMPT_NGRAM_HISTORY.begin(), PROMPT_NGRAM_HISTORY.end(), m_prompt_ngram_history.data<int64_t>());
    }
};

TEST_P(TestFillNgramHistory, WindowMatchesPromptHistoryThenGeneratedIds) {
    const auto& test_case = GetParam();
    fill_ngram_history(m_prompt_ngram_history, GENERATED_IDS, test_case.generated_offset, m_dst.data());
    EXPECT_EQ(m_dst, test_case.expected);
}

// dst[i] = index < N ? prompt_history[index] : generated_ids[index - N], index = generated_offset + i, N = 4
INSTANTIATE_TEST_SUITE_P(TestFillNgramHistoryWindows,
                         TestFillNgramHistory,
                         testing::Values(FillNgramHistoryCase{"InsidePromptHistory", 0, {10, 11, 12, 13}},
                                         FillNgramHistoryCase{"CrossesIntoGeneratedIds", 2, {12, 13, 20, 21}},
                                         FillNgramHistoryCase{"InsideGeneratedIds", 5, {21, 22, 23, 24}}),
                         [](const testing::TestParamInfo<FillNgramHistoryCase>& info) {
                             return info.param.name;
                         });

class TestFillNgramHistoryElementType : public testing::TestWithParam<ov::element::Type> {};

TEST_P(TestFillNgramHistoryElementType, NonI64HistoryAsserts) {
    const ov::Tensor prompt_ngram_history(GetParam(), {PROMPT_NGRAM_HISTORY.size()});
    std::vector<int64_t> dst(PROMPT_NGRAM_HISTORY.size());
    EXPECT_THROW(fill_ngram_history(prompt_ngram_history, GENERATED_IDS, 0, dst.data()), ov::AssertFailure);
}

INSTANTIATE_TEST_SUITE_P(TestFillNgramHistoryNonI64,
                         TestFillNgramHistoryElementType,
                         testing::Values(ov::element::i32, ov::element::f32),
                         [](const testing::TestParamInfo<ov::element::Type>& info) {
                             return info.param.get_type_name();
                         });

using namespace extra_input_test;

std::vector<float> iota_values(float start, size_t count) {
    std::vector<float> values(count);
    std::iota(values.begin(), values.end(), start);
    return values;
}

std::vector<float> concat(const std::vector<std::vector<float>>& parts) {
    std::vector<float> values;
    for (const auto& part : parts) {
        values.insert(values.end(), part.begin(), part.end());
    }
    return values;
}

void finish_and_schedule_one(const std::vector<SequenceGroup::Ptr>& groups) {
    for (const auto& group : groups) {
        group->finish_iteration();
        group->schedule_tokens(1);
    }
}

void schedule_prompts(const std::vector<SequenceGroup::Ptr>& groups) {
    for (const auto& group : groups) {
        group->schedule_tokens(group->get_prompt_len());
    }
}

struct ShapedNgramCall {
    NgramCallbackCall values;
    ov::Shape input_ids_shape;
    ov::Shape ngram_history_shape;
};

class TestNgramEmbeddingsFiller : public ExtraInputRunnerTest {
protected:
    static constexpr size_t PER_TOKEN_SIZE = NUM_LAYERS * LAYER_DIM;
    static constexpr size_t NGRAM_HISTORY_SIZE = 3;

    // Rewires the n-gram callback so the tests also see the [1, k] and [1, N] shapes it gets.
    TestNgramEmbeddingsFiller() {
        m_runner.set_extra_input_fillers(create_extra_input_fillers(
            [](const ov::Tensor& input_ids) {
                return make_token_rows(input_ids, NUM_LAYERS, LAYER_DIM);
            },
            [this](const ov::Tensor& input_ids, const ov::Tensor& ngram_history) {
                m_calls.push_back({{to_i64_vector(input_ids), to_i64_vector(ngram_history)},
                                   input_ids.get_shape(),
                                   ngram_history.get_shape()});
                return make_token_rows(input_ids, NUM_LAYERS, LAYER_DIM);
            }));
    }

    // Prompt rows are request_id * 1000 + flat index, the history is {r * 10, r * 10 + 1, r * 10 + 2}.
    static SequenceGroup::Ptr make_carrying_group(uint64_t request_id,
                                                  size_t prompt_len,
                                                  size_t num_layers = NUM_LAYERS,
                                                  size_t layer_dim = LAYER_DIM) {
        ov::Tensor embeddings(ov::element::f32, {1, prompt_len, num_layers, layer_dim});
        std::iota(embeddings.data<float>(),
                  embeddings.data<float>() + embeddings.get_size(),
                  static_cast<float>(request_id * 1000));
        ov::Tensor history(ov::element::i64, {1, NGRAM_HISTORY_SIZE});
        std::iota(history.data<int64_t>(),
                  history.data<int64_t>() + NGRAM_HISTORY_SIZE,
                  static_cast<int64_t>(request_id * 10));
        return make_embeddings_group(request_id,
                                     prompt_len,
                                     {{"ngram_embeddings", embeddings}, {"ngram_history", history}});
    }

    static SequenceGroup::Ptr make_lacking_group(uint64_t request_id, size_t prompt_len) {
        return make_embeddings_group(request_id, prompt_len, {});
    }

    // Rows [first_token, first_token + num_tokens) of a carrying group's prompt.
    static std::vector<float> prompt_rows(uint64_t request_id, size_t first_token, size_t num_tokens) {
        return iota_values(static_cast<float>(request_id * 1000 + first_token * PER_TOKEN_SIZE),
                           num_tokens * PER_TOKEN_SIZE);
    }

    static std::vector<float> zero_rows(size_t num_tokens) {
        return std::vector<float>(num_tokens * PER_TOKEN_SIZE, 0.0f);
    }

    // Matches make_token_rows() of the fake callback.
    static std::vector<float> token_rows(int64_t token) {
        return iota_values(static_cast<float>(token * 100), PER_TOKEN_SIZE);
    }

    static void expect_call(const ShapedNgramCall& call,
                            const std::vector<int64_t>& input_ids,
                            const std::vector<int64_t>& ngram_history) {
        EXPECT_EQ(call.values.input_ids, input_ids);
        EXPECT_EQ(call.values.ngram_history, ngram_history);
        EXPECT_EQ(call.input_ids_shape, (ov::Shape{1, input_ids.size()}));
        EXPECT_EQ(call.ngram_history_shape, (ov::Shape{1, NGRAM_HISTORY_SIZE}));
    }

    const std::vector<ShapedNgramCall>& ngram_calls() const {
        return m_calls;
    }

    void forward(const std::vector<SequenceGroup::Ptr>& groups) {
        m_runner.forward(groups, make_scheduler_output(groups));
    }

    ov::Shape ngram_shape() {
        return m_runner.get_infer_request().get_tensor("ngram_embeddings").get_shape();
    }

    std::vector<float> ngram_values() {
        return request_values<float>(m_runner, "ngram_embeddings");
    }

private:
    std::vector<ShapedNgramCall> m_calls;
};

class TestNgramEmbeddingsFillerMixedPrefill : public TestNgramEmbeddingsFiller,
                                              public testing::WithParamInterface<bool> {};

TEST_P(TestNgramEmbeddingsFillerMixedPrefill, carrying_rows_get_prompt_slice_and_lacking_rows_get_zeros) {
    const bool carrying_first = GetParam();
    const auto carrying = make_carrying_group(1, 2);
    const auto lacking = make_lacking_group(2, 3);
    const std::vector<SequenceGroup::Ptr> groups = carrying_first ? std::vector<SequenceGroup::Ptr>{carrying, lacking}
                                                                  : std::vector<SequenceGroup::Ptr>{lacking, carrying};
    schedule_prompts(groups);

    ASSERT_NO_THROW(forward(groups));

    EXPECT_EQ(ngram_shape(), (ov::Shape{5, 1, NUM_LAYERS, LAYER_DIM}));
    const auto expected =
        carrying_first ? concat({prompt_rows(1, 0, 2), zero_rows(3)}) : concat({zero_rows(3), prompt_rows(1, 0, 2)});
    EXPECT_EQ(ngram_values(), expected);
    EXPECT_TRUE(ngram_calls().empty());
}

INSTANTIATE_TEST_SUITE_P(TestNgramEmbeddingsFiller,
                         TestNgramEmbeddingsFillerMixedPrefill,
                         testing::Bool(),
                         [](const testing::TestParamInfo<bool>& info) {
                             return std::string(info.param ? "CarryingFirst" : "LackingFirst");
                         });

TEST_F(TestNgramEmbeddingsFiller, mixed_generation_calls_callback_only_for_carrying_sequences) {
    const std::vector<SequenceGroup::Ptr> groups{make_lacking_group(1, 2), make_carrying_group(2, 3)};
    schedule_prompts(groups);
    forward(groups);

    finish_and_schedule_one(groups);
    append_generated_token(m_runner, groups[0], groups[0]->get_running_sequences()[0], 7);
    append_generated_token(m_runner, groups[1], groups[1]->get_running_sequences()[0], 9);
    forward(groups);

    EXPECT_EQ(ngram_shape(), (ov::Shape{2, 1, NUM_LAYERS, LAYER_DIM}));
    EXPECT_EQ(ngram_values(), concat({zero_rows(1), token_rows(9)}));
    ASSERT_EQ(ngram_calls().size(), 1u);
    expect_call(ngram_calls()[0], {9}, {20, 21, 22});

    finish_and_schedule_one(groups);
    append_generated_token(m_runner, groups[0], groups[0]->get_running_sequences()[0], 5);
    append_generated_token(m_runner, groups[1], groups[1]->get_running_sequences()[0], 4);
    forward(groups);

    EXPECT_EQ(ngram_values(), concat({zero_rows(1), token_rows(4)}));
    ASSERT_EQ(ngram_calls().size(), 2u);
    // The history window moves one step and ends with the first generated id.
    expect_call(ngram_calls()[1], {4}, {21, 22, 9});
}

TEST_F(TestNgramEmbeddingsFiller, beam_sequences_get_their_own_history) {
    const auto group = make_carrying_group(1, 3);
    const std::vector<SequenceGroup::Ptr> groups{group};
    schedule_prompts(groups);
    forward(groups);

    const auto first = group->get_running_sequences()[0];
    const auto second = group->fork_sequence(first);
    finish_and_schedule_one(groups);
    append_generated_token(m_runner, group, first, 7);
    append_generated_token(m_runner, group, second, 9);
    forward(groups);
    EXPECT_EQ(ngram_values(), concat({token_rows(7), token_rows(9)}));

    finish_and_schedule_one(groups);
    append_generated_token(m_runner, group, first, 8);
    append_generated_token(m_runner, group, second, 6);
    forward(groups);

    EXPECT_EQ(ngram_shape(), (ov::Shape{2, 1, NUM_LAYERS, LAYER_DIM}));
    EXPECT_EQ(ngram_values(), concat({token_rows(8), token_rows(6)}));
    ASSERT_EQ(ngram_calls().size(), 4u);
    expect_call(ngram_calls()[0], {7}, {10, 11, 12});
    expect_call(ngram_calls()[1], {9}, {10, 11, 12});
    expect_call(ngram_calls()[2], {8}, {11, 12, 7});
    expect_call(ngram_calls()[3], {6}, {11, 12, 9});
}

TEST_F(TestNgramEmbeddingsFiller, window_crossing_prompt_end_copies_prompt_rows_and_calls_callback_for_rest) {
    const auto group = make_carrying_group(1, 2);
    const auto sequence = group->get_running_sequences()[0];
    append_generated_token(m_runner, group, sequence, 7);
    append_generated_token(m_runner, group, sequence, 8);
    // A recompute after preemption: the last prompt token and both generated tokens run in one window.
    group->update_processed_tokens_num(1);
    group->schedule_tokens(3);

    forward({group});

    EXPECT_EQ(ngram_shape(), (ov::Shape{3, 1, NUM_LAYERS, LAYER_DIM}));
    EXPECT_EQ(ngram_values(), concat({prompt_rows(1, 1, 1), token_rows(7), token_rows(8)}));
    ASSERT_EQ(ngram_calls().size(), 1u);
    expect_call(ngram_calls()[0], {7, 8}, {10, 11, 12});
}

TEST_F(TestNgramEmbeddingsFiller, multi_token_window_gets_history_at_window_start) {
    const auto group = make_carrying_group(1, 3);
    const auto sequence = group->get_running_sequences()[0];
    const std::vector<SequenceGroup::Ptr> groups{group};
    schedule_prompts(groups);
    forward(groups);
    finish_and_schedule_one(groups);
    append_generated_token(m_runner, group, sequence, 7);
    forward(groups);

    group->finish_iteration();
    for (const int64_t token : {8, 9, 5}) {
        append_generated_token(m_runner, group, sequence, token);
    }
    group->schedule_tokens(3);
    forward(groups);

    EXPECT_EQ(ngram_shape(), (ov::Shape{3, 1, NUM_LAYERS, LAYER_DIM}));
    EXPECT_EQ(ngram_values(), concat({token_rows(8), token_rows(9), token_rows(5)}));
    ASSERT_EQ(ngram_calls().size(), 2u);
    expect_call(ngram_calls()[1], {8, 9, 5}, {11, 12, 7});
}

TEST_F(TestNgramEmbeddingsFiller, lacking_group_overwrites_stale_rows_with_zeros) {
    const auto carrying = make_carrying_group(1, 3);
    schedule_prompts({carrying});
    forward({carrying});
    ASSERT_EQ(ngram_values(), prompt_rows(1, 0, 3));

    // The lacking group takes rows 0 and 1, which still hold prompt rows of the earlier forward.
    const auto lacking = make_lacking_group(2, 2);
    finish_and_schedule_one({carrying});
    append_generated_token(m_runner, carrying, carrying->get_running_sequences()[0], 7);
    schedule_prompts({lacking});
    forward({lacking, carrying});

    EXPECT_EQ(ngram_shape(), (ov::Shape{3, 1, NUM_LAYERS, LAYER_DIM}));
    EXPECT_EQ(ngram_values(), concat({zero_rows(2), token_rows(7)}));
}

TEST_F(TestNgramEmbeddingsFiller, carrying_groups_with_different_dimensions_assert) {
    const std::vector<SequenceGroup::Ptr> groups{make_carrying_group(1, 2, NUM_LAYERS, LAYER_DIM),
                                                 make_carrying_group(2, 2, LAYER_DIM, NUM_LAYERS)};
    schedule_prompts(groups);

    try {
        forward(groups);
        FAIL() << "forward() accepted carrying groups with different ngram_embeddings dimensions";
    } catch (const ov::AssertFailure& error) {
        EXPECT_NE(std::string(error.what()).find("differ between scheduled groups"), std::string::npos)
            << error.what();
    }
}

}  // namespace

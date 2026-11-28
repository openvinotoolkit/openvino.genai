// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include "extra_input_test_utils.hpp"

using namespace ov::genai;
using namespace extra_input_test;

namespace {

// Prompt rows of a group: request_id * 1000 + flat element index.
ov::Tensor make_prompt_rows(uint64_t request_id, size_t prompt_len, size_t num_layers, size_t dim) {
    ov::Tensor rows(ov::element::f32, {1, prompt_len, num_layers, dim});
    std::iota(rows.data<float>(), rows.data<float>() + rows.get_size(), static_cast<float>(request_id * 1000));
    return rows;
}

std::vector<float> prompt_slice(uint64_t request_id, size_t num_tokens, size_t per_token_size) {
    std::vector<float> values(num_tokens * per_token_size);
    std::iota(values.begin(), values.end(), static_cast<float>(request_id * 1000));
    return values;
}

std::vector<float> token_rows(int64_t token, size_t per_token_size) {
    std::vector<float> values(per_token_size);
    for (size_t e = 0; e < per_token_size; ++e) {
        values[e] = static_cast<float>(token * 100 + static_cast<int64_t>(e));
    }
    return values;
}

std::vector<float> concat(std::vector<float> first, const std::vector<float>& second) {
    first.insert(first.end(), second.begin(), second.end());
    return first;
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

class TestExtraInputRunnerPerTokenInputs : public ExtraInputRunnerTest,
                                           public testing::WithParamInterface<std::string> {
protected:
    static constexpr size_t PER_TOKEN_SIZE = NUM_LAYERS * LAYER_DIM;
    // Prompt n-gram history for request r is {r * 10, r * 10 + 1, r * 10 + 2}.
    static constexpr size_t NGRAM_HISTORY_SIZE = 3;

    SequenceGroup::Ptr make_group(uint64_t request_id, size_t prompt_len) {
        std::unordered_map<std::string, ov::Tensor> extras{
            {GetParam(), make_prompt_rows(request_id, prompt_len, NUM_LAYERS, LAYER_DIM)}};
        if (GetParam() == "ngram_embeddings") {
            ov::Tensor history(ov::element::i64, {1, NGRAM_HISTORY_SIZE});
            std::iota(history.data<int64_t>(),
                      history.data<int64_t>() + NGRAM_HISTORY_SIZE,
                      static_cast<int64_t>(request_id * 10));
            extras.emplace("ngram_history", history);
        }
        return make_embeddings_group(request_id, prompt_len, extras);
    }

    std::vector<std::vector<int64_t>> recorded_input_ids() const {
        if (GetParam() == "per_layer_inputs") {
            return per_layer_calls();
        }
        std::vector<std::vector<int64_t>> ids;
        for (const auto& call : ngram_calls()) {
            ids.push_back(call.input_ids);
        }
        return ids;
    }
};

}  // namespace

TEST_P(TestExtraInputRunnerPerTokenInputs, prefill_copies_prompt_slices_and_generation_calls_callback) {
    const std::vector<SequenceGroup::Ptr> groups{make_group(1, 2), make_group(2, 3)};
    schedule_prompts(groups);

    m_runner.forward(groups, make_scheduler_output(groups));

    EXPECT_EQ(m_runner.get_infer_request().get_tensor(GetParam()).get_shape(),
              (ov::Shape{5, 1, NUM_LAYERS, LAYER_DIM}));
    EXPECT_EQ(request_values<float>(m_runner, GetParam()),
              concat(prompt_slice(1, 2, PER_TOKEN_SIZE), prompt_slice(2, 3, PER_TOKEN_SIZE)));
    EXPECT_TRUE(recorded_input_ids().empty());

    finish_and_schedule_one(groups);
    append_generated_token(m_runner, groups[0], groups[0]->get_running_sequences()[0], 7);
    append_generated_token(m_runner, groups[1], groups[1]->get_running_sequences()[0], 9);

    m_runner.forward(groups, make_scheduler_output(groups));

    EXPECT_EQ(m_runner.get_infer_request().get_tensor(GetParam()).get_shape(),
              (ov::Shape{2, 1, NUM_LAYERS, LAYER_DIM}));
    EXPECT_EQ(request_values<float>(m_runner, GetParam()),
              concat(token_rows(7, PER_TOKEN_SIZE), token_rows(9, PER_TOKEN_SIZE)));
    EXPECT_EQ(recorded_input_ids(), (std::vector<std::vector<int64_t>>{{7}, {9}}));
    if (GetParam() == "ngram_embeddings") {
        // The first generated token sees the whole prompt history.
        ASSERT_EQ(ngram_calls().size(), 2u);
        EXPECT_EQ(ngram_calls()[0].ngram_history, (std::vector<int64_t>{10, 11, 12}));
        EXPECT_EQ(ngram_calls()[1].ngram_history, (std::vector<int64_t>{20, 21, 22}));
    }
}

INSTANTIATE_TEST_SUITE_P(TestExtraInputRunner,
                         TestExtraInputRunnerPerTokenInputs,
                         testing::Values("per_layer_inputs", "ngram_embeddings"));

using TestExtraInputRunner = ExtraInputRunnerTest;

TEST_F(TestExtraInputRunner, deepstack_copies_vision_rows_and_mask) {
    constexpr size_t layers = 2;
    auto make_vision_group = [&](uint64_t request_id, const std::vector<bool>& mask, size_t vision_tokens) {
        ov::Tensor embeds(ov::element::f32, {layers, vision_tokens, EXTRA_INPUTS_HIDDEN_SIZE});
        std::iota(embeds.data<float>(), embeds.data<float>() + embeds.get_size(), static_cast<float>(request_id * 100));
        ov::Tensor mask_tensor(ov::element::boolean, {1, mask.size()});
        std::copy(mask.begin(), mask.end(), mask_tensor.data<bool>());
        return make_embeddings_group(request_id,
                                     mask.size(),
                                     {{"deepstack_visual_embeds", embeds}, {"visual_pos_masks", mask_tensor}});
    };
    const std::vector<SequenceGroup::Ptr> groups{make_vision_group(1, {false, true, true}, 2),
                                                 make_vision_group(2, {true, false}, 1)};
    schedule_prompts(groups);

    m_runner.forward(groups, make_scheduler_output(groups));

    EXPECT_EQ(m_runner.get_infer_request().get_tensor("deepstack_visual_embeds").get_shape(),
              (ov::Shape{layers, 3, EXTRA_INPUTS_HIDDEN_SIZE}));
    // Per layer: the two vision rows of group 1, then the one row of group 2.
    std::vector<float> expected;
    for (size_t layer = 0; layer < layers; ++layer) {
        for (size_t e = 0; e < 2 * EXTRA_INPUTS_HIDDEN_SIZE; ++e) {
            expected.push_back(static_cast<float>(100 + layer * 2 * EXTRA_INPUTS_HIDDEN_SIZE + e));
        }
        for (size_t e = 0; e < EXTRA_INPUTS_HIDDEN_SIZE; ++e) {
            expected.push_back(static_cast<float>(200 + layer * EXTRA_INPUTS_HIDDEN_SIZE + e));
        }
    }
    EXPECT_EQ(request_values<float>(m_runner, "deepstack_visual_embeds"), expected);
    const std::vector<char> mask = [&] {
        const auto values = request_values<bool>(m_runner, "visual_pos_masks");
        return std::vector<char>(values.begin(), values.end());
    }();
    EXPECT_EQ(mask, (std::vector<char>{0, 1, 1, 1, 0}));

    // Generation schedules no vision tokens, so the second call must not reuse the prefill offsets.
    finish_and_schedule_one(groups);
    append_generated_token(m_runner, groups[0], groups[0]->get_running_sequences()[0], 7);
    append_generated_token(m_runner, groups[1], groups[1]->get_running_sequences()[0], 9);

    m_runner.forward(groups, make_scheduler_output(groups));

    EXPECT_EQ(m_runner.get_infer_request().get_tensor("deepstack_visual_embeds").get_shape(),
              (ov::Shape{layers, 1, EXTRA_INPUTS_HIDDEN_SIZE}));
    EXPECT_EQ(request_values<float>(m_runner, "deepstack_visual_embeds"),
              std::vector<float>(layers * EXTRA_INPUTS_HIDDEN_SIZE, 0.0f));
    const auto generation_mask = request_values<bool>(m_runner, "visual_pos_masks");
    EXPECT_EQ(std::vector<char>(generation_mask.begin(), generation_mask.end()), (std::vector<char>{0, 0}));
}

TEST_F(TestExtraInputRunner, groups_without_extras_set_no_extra_inputs) {
    const std::vector<SequenceGroup::Ptr> groups{make_embeddings_group(1, 2, {}), make_embeddings_group(2, 3, {})};
    schedule_prompts(groups);

    EXPECT_NO_THROW(m_runner.forward(groups, make_scheduler_output(groups)));

    for (const char* name : {"per_layer_inputs", "ngram_embeddings", "deepstack_visual_embeds", "visual_pos_masks"}) {
        EXPECT_EQ(m_runner.get_infer_request().get_tensor(name).get_size(), 0) << name;
    }
    EXPECT_TRUE(per_layer_calls().empty());
    EXPECT_TRUE(ngram_calls().empty());
}

TEST_F(TestExtraInputRunner, runner_without_fillers_rejects_embeddings_groups) {
    ModelRunner runner(m_core.compile_model(create_extra_inputs_model(), "CPU").create_infer_request(),
                       /*block_size=*/4,
                       /*num_decoder_layers=*/1);
    const std::vector<SequenceGroup::Ptr> groups{make_embeddings_group(1, 2, {})};
    schedule_prompts(groups);

    EXPECT_THROW(runner.forward(groups, make_scheduler_output(groups)), ov::Exception);
}

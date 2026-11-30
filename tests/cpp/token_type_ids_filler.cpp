// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "lm_extra_inputs/token_type_ids_filler.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <openvino/core/except.hpp>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "extra_input_test_utils.hpp"

using namespace ov::genai;
using namespace extra_input_test;

namespace {

// A request tensor reused from an earlier step holds old values; rows the filler skips would keep this.
constexpr int64_t STALE = -7;

// Types are request_id * 10 + 1 + position, so no row is zero by chance.
ov::Tensor make_types_tensor(uint64_t request_id, size_t num_types) {
    ov::Tensor types(ov::element::i64, {1, num_types});
    std::iota(types.data<int64_t>(), types.data<int64_t>() + num_types, static_cast<int64_t>(request_id * 10 + 1));
    return types;
}

SequenceGroup::Ptr make_typed_group(uint64_t request_id, size_t prompt_len) {
    return make_embeddings_group(request_id,
                                 prompt_len,
                                 {{"token_type_ids", make_types_tensor(request_id, prompt_len)}});
}

SequenceGroup::Ptr make_untyped_group(uint64_t request_id, size_t prompt_len) {
    return make_embeddings_group(request_id, prompt_len, {});
}

void schedule_prompts(const std::vector<SequenceGroup::Ptr>& groups) {
    for (const auto& group : groups) {
        group->schedule_tokens(group->get_prompt_len());
    }
}

class TestTokenTypeIdsFiller : public testing::Test {
protected:
    TestTokenTypeIdsFiller()
        : m_request(m_core.compile_model(create_extra_inputs_model(), "CPU").create_infer_request()) {
        ov::Tensor stale(ov::element::i64, {1, 1});
        stale.data<int64_t>()[0] = STALE;
        m_request.set_tensor("token_type_ids", stale);
    }

    // Runs one PA forward's plan/bind/fill in batch order over a STALE-filled buffer.
    std::vector<ExtraInputTensorDesc> plan_and_fill(const std::vector<SequenceGroup::Ptr>& groups) {
        std::vector<SequenceGroup::CPtr> scheduled;
        size_t total_num_tokens = 0;
        for (const auto& group : groups) {
            scheduled.push_back(group);
            total_num_tokens += group->get_num_scheduled_tokens() * group->num_running_seqs();
        }
        std::vector<ExtraInputTensorDesc> descs = m_filler.plan(scheduled, total_num_tokens);
        if (descs.empty()) {
            return descs;
        }
        m_rows = ov::Tensor(ov::element::i64, descs[0].shape);
        std::fill_n(m_rows.data<int64_t>(), m_rows.get_size(), STALE);
        m_filler.bind({m_rows});
        for (const auto& group : groups) {
            for (const auto& sequence : group->get_running_sequences()) {
                m_filler.fill(group, sequence);
            }
        }
        return descs;
    }

    // One SDPA generation step over two untyped single-sequence groups, so new_input_ids is [2, 1].
    void set_generation_step(const std::unordered_map<std::string, ov::Tensor>& lm_extra_inputs) {
        const std::vector<SequenceGroup::Ptr> groups{make_untyped_group(1, 2), make_untyped_group(2, 3)};
        std::vector<SdpaGenerationRow> rows;
        for (const auto& group : groups) {
            rows.push_back({group, group->get_running_sequences()[0]});
        }
        ov::Tensor new_input_ids(ov::element::i64, {2, 1});
        new_input_ids.data<int64_t>()[0] = 5;
        new_input_ids.data<int64_t>()[1] = 6;
        m_filler.set_generation_step_inputs(m_request, {lm_extra_inputs, new_input_ids, rows, 1});
    }

    ov::Core m_core;
    ov::InferRequest m_request;
    TokenTypeIdsFiller m_filler;
    ov::Tensor m_rows;
};

}  // namespace

TEST_F(TestTokenTypeIdsFiller, plan_returns_nothing_without_typed_groups) {
    const std::vector<SequenceGroup::Ptr> groups{make_untyped_group(1, 2), make_untyped_group(2, 3)};
    schedule_prompts(groups);

    EXPECT_TRUE(plan_and_fill(groups).empty());
}

TEST_F(TestTokenTypeIdsFiller, mixed_batch_writes_types_and_zeros_at_each_offset) {
    const std::vector<SequenceGroup::Ptr> groups{make_typed_group(1, 2),
                                                 make_untyped_group(2, 3),
                                                 make_typed_group(3, 2)};
    schedule_prompts(groups);

    const std::vector<ExtraInputTensorDesc> descs = plan_and_fill(groups);

    ASSERT_EQ(descs.size(), 1u);
    EXPECT_EQ(descs[0].name, "token_type_ids");
    EXPECT_EQ(descs[0].shape, (ov::Shape{7, 1}));
    EXPECT_EQ(descs[0].element_type, ov::element::i64);
    // Untyped rows overwrite STALE with 0, and the third group starts at row 5.
    EXPECT_EQ(to_i64_vector(m_rows), (std::vector<int64_t>{11, 12, 0, 0, 0, 31, 32}));
}

TEST_F(TestTokenTypeIdsFiller, window_crossing_prompt_end_writes_zeros_after_prompt) {
    const auto group = make_typed_group(1, 3);
    const auto sequence = group->get_running_sequences()[0];
    sequence->append_token(7, 0.0f);
    sequence->append_token(8, 0.0f);
    // A recompute after preemption: the last prompt token and both generated tokens run in one window.
    group->update_processed_tokens_num(2);
    group->schedule_tokens(3);

    const std::vector<ExtraInputTensorDesc> descs = plan_and_fill({group});

    ASSERT_EQ(descs.size(), 1u);
    EXPECT_EQ(descs[0].shape, (ov::Shape{3, 1}));
    EXPECT_EQ(to_i64_vector(m_rows), (std::vector<int64_t>{13, 0, 0}));
}

// The group constructor rejects the request, so a bad input never reaches a forward step shared with others.
TEST_F(TestTokenTypeIdsFiller, prompt_types_shorter_than_prompt_assert) {
    try {
        std::ignore = make_embeddings_group(1, 3, {{"token_type_ids", make_types_tensor(1, 2)}});
        FAIL() << "SequenceGroup accepted 2 token types for a 3-token prompt";
    } catch (const ov::AssertFailure& error) {
        EXPECT_THAT(error.what(), testing::HasSubstr("Token type IDs size is smaller than prompt_len"));
    }
}

TEST_F(TestTokenTypeIdsFiller, non_i64_prompt_types_rejected_by_group_constructor) {
    ov::Tensor types(ov::element::i32, {1, 3});
    std::fill_n(types.data<int32_t>(), types.get_size(), 1);

    const auto make_group = [&] {
        std::ignore = make_embeddings_group(1, 3, {{"token_type_ids", types}});
    };
    EXPECT_THAT(make_group,
                testing::ThrowsMessage<ov::Exception>(testing::HasSubstr("token_type_ids must have element type i64")));
}

TEST_F(TestTokenTypeIdsFiller, unknown_extra_input_rejected_by_group_constructor) {
    const auto make_group = [&] {
        std::ignore = make_embeddings_group(1, 2, {{"pixel_values", make_types_tensor(1, 2)}});
    };
    EXPECT_THAT(make_group,
                testing::ThrowsMessage<ov::Exception>(
                    testing::HasSubstr("Unsupported extra input for LLM: pixel_values")));
}

TEST_F(TestTokenTypeIdsFiller, generation_step_sets_zero_type_per_row) {
    ov::Tensor prompt_types(ov::element::i64, {1, 4});
    std::fill_n(prompt_types.data<int64_t>(), prompt_types.get_size(), int64_t{1});

    set_generation_step({{"token_type_ids", prompt_types}});

    const ov::Tensor token_type_ids = m_request.get_tensor("token_type_ids");
    EXPECT_EQ(token_type_ids.get_element_type(), ov::element::i64);
    EXPECT_EQ(token_type_ids.get_shape(), (ov::Shape{2, 1}));
    EXPECT_EQ(to_i64_vector(token_type_ids), (std::vector<int64_t>{0, 0}));
}

TEST_F(TestTokenTypeIdsFiller, generation_step_without_token_type_ids_sets_nothing) {
    set_generation_step({{"per_layer_inputs", ov::Tensor()}});

    const ov::Tensor token_type_ids = m_request.get_tensor("token_type_ids");
    EXPECT_EQ(token_type_ids.get_shape(), (ov::Shape{1, 1}));
    EXPECT_EQ(to_i64_vector(token_type_ids), (std::vector<int64_t>{STALE}));
}

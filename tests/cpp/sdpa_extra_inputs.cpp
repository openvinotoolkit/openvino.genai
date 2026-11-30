// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <numeric>
#include <openvino/core/except.hpp>
#include <string>
#include <unordered_map>
#include <vector>

#include "extra_input_test_utils.hpp"

using namespace ov::genai;
using namespace extra_input_test;

namespace {

constexpr size_t NUM_LAYERS = 2;
constexpr size_t LAYER_DIM = 3;
constexpr float SENTINEL = -7.0f;
const std::vector<int64_t> PROMPT_NGRAM_HISTORY = {10, 11, 12, 13};

template <typename TValue>
std::vector<TValue> tensor_values(const ov::Tensor& tensor) {
    const TValue* data = tensor.data<const TValue>();
    return std::vector<TValue>(data, data + tensor.get_size());
}

ov::Tensor make_filled_tensor(const ov::element::Type& type, const ov::Shape& shape, float value) {
    ov::Tensor tensor(type, shape);
    if (type == ov::element::f32) {
        std::fill_n(tensor.data<float>(), tensor.get_size(), value);
    } else if (type == ov::element::i64) {
        std::fill_n(tensor.data<int64_t>(), tensor.get_size(), static_cast<int64_t>(value));
    } else {
        std::fill_n(tensor.data<bool>(), tensor.get_size(), true);
    }
    return tensor;
}

// The prompt was processed and every running sequence has one generated token, as after the SDPA prompt infer.
SequenceGroup::Ptr make_tokens_group(uint64_t request_id, size_t prompt_len) {
    std::vector<int64_t> prompt(prompt_len);
    std::iota(prompt.begin(), prompt.end(), int64_t{1});
    auto group = std::make_shared<SequenceGroup>(request_id,
                                                 ov::Tensor(ov::element::i64, {prompt_len}, prompt.data()),
                                                 utils::get_greedy_config());
    group->schedule_tokens(prompt_len);
    group->finish_iteration();
    return group;
}

// Ends the previous step, appends one token per running sequence and schedules the next step.
void advance(const SequenceGroup::Ptr& group, const std::vector<int64_t>& tokens) {
    group->finish_iteration();
    const auto running = group->get_running_sequences();
    ASSERT_EQ(running.size(), tokens.size());
    for (size_t i = 0; i < running.size(); ++i) {
        running[i]->append_token(tokens[i], 0.0f);
    }
    group->schedule_tokens(1);
}

class TestSdpaExtraInputs : public testing::Test {
protected:
    TestSdpaExtraInputs() : m_request(m_core.compile_model(create_extra_inputs_model(), "CPU").create_infer_request()) {
        m_request.set_tensor("per_layer_inputs", make_filled_tensor(ov::element::f32, {1, 1, 1, 1}, SENTINEL));
        m_request.set_tensor("ngram_embeddings", make_filled_tensor(ov::element::f32, {1, 1, 1, 1}, SENTINEL));
        m_request.set_tensor("deepstack_visual_embeds", make_filled_tensor(ov::element::f32, {1, 1, 1}, SENTINEL));
        m_request.set_tensor("visual_pos_masks", make_filled_tensor(ov::element::boolean, {1, 1}, SENTINEL));
        m_request.set_tensor("token_type_ids", make_filled_tensor(ov::element::i64, {1, 1}, SENTINEL));

        m_per_layer_callback = [this](const ov::Tensor& input_ids) {
            m_per_layer_shapes.push_back(input_ids.get_shape());
            m_per_layer_calls.push_back(to_i64_vector(input_ids));
            return make_token_rows(input_ids, NUM_LAYERS, LAYER_DIM);
        };
        m_ngram_callback = [this](const ov::Tensor& input_ids, const ov::Tensor& ngram_history) {
            m_ngram_history_shapes.push_back(ngram_history.get_shape());
            m_ngram_calls.push_back({to_i64_vector(input_ids), to_i64_vector(ngram_history)});
            return make_token_rows(input_ids, NUM_LAYERS, LAYER_DIM);
        };

        m_prompt_ngram_history = ov::Tensor(ov::element::i64, {1, PROMPT_NGRAM_HISTORY.size()});
        std::copy(PROMPT_NGRAM_HISTORY.begin(), PROMPT_NGRAM_HISTORY.end(), m_prompt_ngram_history.data<int64_t>());

        // Group A: one sequence whose n-gram window crosses from the prompt history into generated ids.
        m_group_a = make_tokens_group(0, 3);
        // Group B: two beams with different generated tokens.
        m_group_b = make_tokens_group(1, 2);
        m_group_b->add_sequence(Sequence::fork(m_group_b->get_running_sequences()[0], 100));

        m_group_a->get_running_sequences()[0]->append_token(50, 0.0f);
        m_group_a->schedule_tokens(1);
        m_group_b->get_running_sequences()[0]->append_token(30, 0.0f);
        m_group_b->get_running_sequences()[1]->append_token(40, 0.0f);
        m_group_b->schedule_tokens(1);
        advance(m_group_a, {51});
        advance(m_group_b, {31, 41});

        for (const auto& group : {m_group_a, m_group_b}) {
            for (const auto& sequence : group->get_running_sequences()) {
                m_rows.push_back({group, sequence});
            }
        }
        m_new_input_ids = ov::Tensor(ov::element::i64, {m_rows.size(), 1});
        for (size_t i = 0; i < m_rows.size(); ++i) {
            m_new_input_ids.data<int64_t>()[i] = m_rows[i].sequence->get_generated_ids().back();
        }
    }

    void run(const ExtraInputFiller& filler, const std::unordered_map<std::string, ov::Tensor>& lm_extra_inputs) {
        filler.set_generation_step_inputs(m_request, {lm_extra_inputs, m_new_input_ids, m_rows, 1});
    }

    void expect_unchanged(const std::string& name) {
        const ov::Tensor tensor = m_request.get_tensor(name);
        ASSERT_EQ(tensor.get_size(), 1u) << name;
        if (tensor.get_element_type() == ov::element::f32) {
            EXPECT_EQ(tensor.data<const float>()[0], SENTINEL) << name;
        } else if (tensor.get_element_type() == ov::element::i64) {
            EXPECT_EQ(tensor.data<const int64_t>()[0], static_cast<int64_t>(SENTINEL)) << name;
        } else {
            EXPECT_TRUE(tensor.data<const bool>()[0]) << name;
        }
    }

    ov::Core m_core;
    ov::InferRequest m_request;
    std::function<ov::Tensor(const ov::Tensor&)> m_per_layer_callback;
    std::function<ov::Tensor(const ov::Tensor&, const ov::Tensor&)> m_ngram_callback;
    std::vector<ov::Shape> m_per_layer_shapes;
    std::vector<std::vector<int64_t>> m_per_layer_calls;
    std::vector<ov::Shape> m_ngram_history_shapes;
    std::vector<NgramCallbackCall> m_ngram_calls;
    ov::Tensor m_prompt_ngram_history;
    SequenceGroup::Ptr m_group_a;
    SequenceGroup::Ptr m_group_b;
    std::vector<SdpaGenerationRow> m_rows;
    ov::Tensor m_new_input_ids;
};

TEST_F(TestSdpaExtraInputs, DeepstackSetsZeroEmbedsAndPromptBatchMask) {
    const std::unordered_map<std::string, ov::Tensor> extras{
        {"deepstack_visual_embeds", make_filled_tensor(ov::element::f32, {2, 5, EXTRA_INPUTS_HIDDEN_SIZE}, 1.0f)},
        {"visual_pos_masks", make_filled_tensor(ov::element::boolean, {1, 5}, 1.0f)},
    };
    run(DeepstackFiller{}, extras);

    const ov::Tensor deepstack = m_request.get_tensor("deepstack_visual_embeds");
    EXPECT_EQ(deepstack.get_shape(), (ov::Shape{2, 1, EXTRA_INPUTS_HIDDEN_SIZE}));
    EXPECT_EQ(tensor_values<float>(deepstack), std::vector<float>(2 * EXTRA_INPUTS_HIDDEN_SIZE, 0.0f));

    // The mask follows the prompt batch (1), not the 3 rows.
    const ov::Tensor mask = m_request.get_tensor("visual_pos_masks");
    EXPECT_EQ(mask.get_shape(), (ov::Shape{1, 1}));
    EXPECT_FALSE(mask.data<const bool>()[0]);
}

TEST_F(TestSdpaExtraInputs, PerLayerMakesOneBatchedCallbackCall) {
    run(PerLayerInputsFiller{m_per_layer_callback}, {{"per_layer_inputs", ov::Tensor()}});

    ASSERT_EQ(m_per_layer_calls.size(), 1u);
    EXPECT_EQ(m_per_layer_shapes[0], (ov::Shape{3, 1}));
    EXPECT_EQ(m_per_layer_calls[0], (std::vector<int64_t>{51, 31, 41}));

    const ov::Tensor per_layer_inputs = m_request.get_tensor("per_layer_inputs");
    const ov::Tensor expected = make_token_rows(m_new_input_ids, NUM_LAYERS, LAYER_DIM);
    EXPECT_EQ(per_layer_inputs.get_shape(), expected.get_shape());
    EXPECT_EQ(tensor_values<float>(per_layer_inputs), tensor_values<float>(expected));
}

struct PerLayerSkipCase {
    std::string name;
    bool has_input;
    bool has_callback;
};

class TestSdpaExtraInputsPerLayerSkip : public TestSdpaExtraInputs,
                                        public testing::WithParamInterface<PerLayerSkipCase> {};

TEST_P(TestSdpaExtraInputsPerLayerSkip, SetsNothing) {
    const auto& test_case = GetParam();
    std::unordered_map<std::string, ov::Tensor> extras;
    if (test_case.has_input) {
        extras.emplace("per_layer_inputs", ov::Tensor());
    }
    run(PerLayerInputsFiller{test_case.has_callback ? m_per_layer_callback : nullptr}, extras);

    EXPECT_TRUE(m_per_layer_calls.empty());
    expect_unchanged("per_layer_inputs");
}

INSTANTIATE_TEST_SUITE_P(TestSdpaExtraInputs,
                         TestSdpaExtraInputsPerLayerSkip,
                         testing::Values(PerLayerSkipCase{"NoInputInMap", false, true},
                                         PerLayerSkipCase{"NullCallback", true, false}),
                         [](const testing::TestParamInfo<PerLayerSkipCase>& info) {
                             return info.param.name;
                         });

TEST_F(TestSdpaExtraInputs, NgramBuildsOneHistoryRowPerSequence) {
    run(NgramEmbeddingsFiller{m_ngram_callback},
        {{"ngram_embeddings", ov::Tensor()}, {"ngram_history", m_prompt_ngram_history}});

    ASSERT_EQ(m_ngram_calls.size(), 1u);
    EXPECT_EQ(m_ngram_calls[0].input_ids, (std::vector<int64_t>{51, 31, 41}));
    EXPECT_EQ(m_ngram_history_shapes[0], (ov::Shape{3, PROMPT_NGRAM_HISTORY.size()}));
    // Every window starts one past the prompt history and ends with the row's own first generated token.
    const std::vector<int64_t> expected_history = {11, 12, 13, 50, 11, 12, 13, 30, 11, 12, 13, 40};
    EXPECT_EQ(m_ngram_calls[0].ngram_history, expected_history);

    std::vector<int64_t> history_from_helper(expected_history.size());
    for (size_t i = 0; i < m_rows.size(); ++i) {
        const auto& row = m_rows[i];
        fill_ngram_history(m_prompt_ngram_history,
                           row.sequence->get_generated_ids(),
                           row.sequence_group->get_num_processed_tokens() - row.sequence_group->get_prompt_len(),
                           history_from_helper.data() + i * PROMPT_NGRAM_HISTORY.size());
    }
    EXPECT_EQ(m_ngram_calls[0].ngram_history, history_from_helper);

    const ov::Tensor ngram_embeddings = m_request.get_tensor("ngram_embeddings");
    const ov::Tensor expected = make_token_rows(m_new_input_ids, NUM_LAYERS, LAYER_DIM);
    EXPECT_EQ(ngram_embeddings.get_shape(), expected.get_shape());
    EXPECT_EQ(tensor_values<float>(ngram_embeddings), tensor_values<float>(expected));
}

TEST_F(TestSdpaExtraInputs, NgramWithoutHistoryAsserts) {
    const NgramEmbeddingsFiller filler{m_ngram_callback};
    EXPECT_THROW(run(filler, {{"ngram_embeddings", ov::Tensor()}}), ov::Exception);
    EXPECT_TRUE(m_ngram_calls.empty());
}

TEST_F(TestSdpaExtraInputs, TokenTypeIdsOnlySetsZeroTokenTypes) {
    const std::unordered_map<std::string, ov::Tensor> extras{
        {"token_type_ids", make_filled_tensor(ov::element::i64, {1, 4}, 1.0f)}};
    for (const auto& filler : create_extra_input_fillers(m_per_layer_callback, m_ngram_callback)) {
        run(*filler, extras);
    }

    EXPECT_TRUE(m_per_layer_calls.empty());
    EXPECT_TRUE(m_ngram_calls.empty());
    // Generated tokens are text, so each of the 3 rows gets type 0.
    const ov::Tensor token_type_ids = m_request.get_tensor("token_type_ids");
    EXPECT_EQ(token_type_ids.get_element_type(), ov::element::i64);
    EXPECT_EQ(token_type_ids.get_shape(), (ov::Shape{3, 1}));
    EXPECT_EQ(tensor_values<int64_t>(token_type_ids), std::vector<int64_t>(3, 0));
    for (const char* name : {"per_layer_inputs", "ngram_embeddings", "deepstack_visual_embeds", "visual_pos_masks"}) {
        expect_unchanged(name);
    }
}

}  // namespace

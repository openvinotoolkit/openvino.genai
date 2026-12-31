// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <vector>

#include "llm/pipeline_stateful.hpp"
#include "openvino/opsets/opset13.hpp"
#include "openvino/runtime/core.hpp"
#include "utils.hpp"

namespace {

ov::Tensor make_i64_tensor(const ov::Shape& shape, const std::vector<int64_t>& values = {}) {
    ov::Tensor tensor(ov::element::i64, shape);
    int64_t* data = tensor.data<int64_t>();
    if (values.empty()) {
        std::fill_n(data, tensor.get_size(), 1);
    } else {
        EXPECT_EQ(values.size(), tensor.get_size());
        std::copy(values.begin(), values.end(), data);
    }
    return tensor;
}

std::vector<int64_t> to_vec(const ov::Tensor& tensor) {
    const int64_t* data = tensor.data<const int64_t>();
    return std::vector<int64_t>(data, data + tensor.get_size());
}

// Minimal stateful-style LLM model returning constant logits for token 1 (vocab size 4).
std::shared_ptr<ov::Model> make_dummy_llm_model(bool with_position_ids) {
    namespace op = ov::opset13;

    auto input_ids = std::make_shared<op::Parameter>(ov::element::i64, ov::PartialShape{-1, -1});
    input_ids->output(0).get_tensor().set_names({"input_ids"});
    auto attention_mask = std::make_shared<op::Parameter>(ov::element::i64, ov::PartialShape{-1, -1});
    attention_mask->output(0).get_tensor().set_names({"attention_mask"});
    auto beam_idx = std::make_shared<op::Parameter>(ov::element::i32, ov::PartialShape{-1});
    beam_idx->output(0).get_tensor().set_names({"beam_idx"});

    ov::ParameterVector params{input_ids, attention_mask};
    if (with_position_ids) {
        auto position_ids = std::make_shared<op::Parameter>(ov::element::i64, ov::PartialShape{-1, -1});
        position_ids->output(0).get_tensor().set_names({"position_ids"});
        params.push_back(position_ids);
    }
    params.push_back(beam_idx);

    auto shape_of = std::make_shared<op::ShapeOf>(input_ids);
    auto vocab = op::Constant::create(ov::element::i64, ov::Shape{1}, {4});
    auto out_shape = std::make_shared<op::Concat>(ov::OutputVector{shape_of, vocab}, 0);
    auto base_logits = op::Constant::create(ov::element::f32, ov::Shape{1, 1, 4}, {0.0f, 10.0f, 0.0f, 0.0f});
    auto logits = std::make_shared<op::Broadcast>(base_logits, out_shape);
    auto result = std::make_shared<op::Result>(logits);
    result->output(0).get_tensor().set_names({"logits"});

    return std::make_shared<ov::Model>(ov::ResultVector{result}, params);
}

std::unique_ptr<ov::genai::StatefulLLMPipeline> make_stateful_pipeline(bool with_position_ids) {
    ov::genai::GenerationConfig gen_cfg;
    gen_cfg.set_eos_token_id(2);
    gen_cfg.max_new_tokens = 2;
    gen_cfg.do_sample = false;

    auto compiled = ov::Core{}.compile_model(make_dummy_llm_model(with_position_ids), "CPU");
    return std::make_unique<ov::genai::StatefulLLMPipeline>(compiled.create_infer_request(),
                                                            ov::genai::Tokenizer{},
                                                            gen_cfg);
}

}  // namespace

TEST(InitializePositionIdsTest, ComputesExpectedPositionsForMatchingShapes) {
    ov::Tensor pos(ov::element::i64, {2, 4});
    ov::Tensor mask = make_i64_tensor({2, 4}, {0, 1, 1, 1, 1, 0, 1, 1});

    EXPECT_NO_THROW(ov::genai::utils::initialize_position_ids(pos, mask, 0));
    EXPECT_EQ(to_vec(pos), (std::vector<int64_t>{0, 0, 1, 2, 0, 1, 1, 2}));

    EXPECT_NO_THROW(ov::genai::utils::initialize_position_ids(pos, mask, 5));
    EXPECT_EQ(to_vec(pos), (std::vector<int64_t>{5, 5, 6, 7, 5, 6, 6, 7}));
}

TEST(InitializePositionIdsTest, RejectsLongerAttentionMask) {
    ov::Tensor pos(ov::element::i64, {1, 4});
    ov::Tensor mask = make_i64_tensor({1, 68});
    EXPECT_THROW(ov::genai::utils::initialize_position_ids(pos, mask), ov::Exception);
}

TEST(InitializePositionIdsTest, RejectsShorterAttentionMask) {
    ov::Tensor pos(ov::element::i64, {1, 4});
    ov::Tensor mask = make_i64_tensor({1, 2});
    EXPECT_THROW(ov::genai::utils::initialize_position_ids(pos, mask), ov::Exception);
}

TEST(InitializePositionIdsTest, RejectsBatchSizeMismatch) {
    ov::Tensor pos_b1(ov::element::i64, {1, 4});
    ov::Tensor mask_b2 = make_i64_tensor({2, 4});
    EXPECT_THROW(ov::genai::utils::initialize_position_ids(pos_b1, mask_b2), ov::Exception);

    ov::Tensor pos_b2(ov::element::i64, {2, 4});
    ov::Tensor mask_b1 = make_i64_tensor({1, 4});
    EXPECT_THROW(ov::genai::utils::initialize_position_ids(pos_b2, mask_b1), ov::Exception);
}

TEST(TokenizedInputsValidationTest, AcceptsMatchingRank2Int64Tensors) {
    ov::genai::TokenizedInputs inputs{make_i64_tensor({2, 5}), make_i64_tensor({2, 5})};
    EXPECT_NO_THROW(ov::genai::utils::validate_tokenized_inputs(inputs));
}

TEST(TokenizedInputsValidationTest, RejectsShapeMismatches) {
    // Longer attention_mask (issue #5421 direction)
    EXPECT_THROW(
        ov::genai::utils::validate_tokenized_inputs({make_i64_tensor({1, 4}), make_i64_tensor({1, 68})}),
        ov::Exception);
    // Shorter attention_mask (ContinuousBatchingAdapter overread direction)
    EXPECT_THROW(
        ov::genai::utils::validate_tokenized_inputs({make_i64_tensor({1, 8}), make_i64_tensor({1, 2})}),
        ov::Exception);
    // Batch dimension mismatch
    EXPECT_THROW(
        ov::genai::utils::validate_tokenized_inputs({make_i64_tensor({1, 4}), make_i64_tensor({2, 4})}),
        ov::Exception);
}

TEST(TokenizedInputsValidationTest, RejectsWrongRankAndElementType) {
    ov::Tensor rank1_i64(ov::element::i64, {4});
    ov::Tensor rank2_i32(ov::element::i32, {1, 4});

    EXPECT_THROW(ov::genai::utils::validate_tokenized_inputs({rank1_i64, make_i64_tensor({1, 4})}), ov::Exception);
    EXPECT_THROW(ov::genai::utils::validate_tokenized_inputs({make_i64_tensor({1, 4}), rank1_i64}), ov::Exception);
    EXPECT_THROW(ov::genai::utils::validate_tokenized_inputs({rank2_i32, make_i64_tensor({1, 4})}), ov::Exception);
    EXPECT_THROW(ov::genai::utils::validate_tokenized_inputs({make_i64_tensor({1, 4}), rank2_i32}), ov::Exception);
}

TEST(StatefulLLMPipelineTokenizedInputsTest, MatchingInputsGenerateTokensOnFourInputModel) {
    auto pipe = make_stateful_pipeline(true);
    ov::genai::TokenizedInputs inputs{make_i64_tensor({1, 4}, {1, 2, 3, 1}), make_i64_tensor({1, 4})};
    const auto results = pipe->generate(inputs, std::nullopt, std::monostate{});
    ASSERT_EQ(results.tokens.size(), 1u);
    EXPECT_EQ(results.tokens[0].size(), 2u);
}

TEST(StatefulLLMPipelineTokenizedInputsTest, RejectsInvalidTokenizedInputsOnFourInputModel) {
    auto pipe = make_stateful_pipeline(true);
    // Exact issue #5421 shape: attention_mask has 64 extra columns.
    EXPECT_THROW(
        pipe->generate(ov::genai::TokenizedInputs{make_i64_tensor({1, 4}), make_i64_tensor({1, 68})},
                       std::nullopt,
                       std::monostate{}),
        ov::Exception);
    // Shorter attention_mask.
    EXPECT_THROW(
        pipe->generate(ov::genai::TokenizedInputs{make_i64_tensor({1, 4}), make_i64_tensor({1, 2})},
                       std::nullopt,
                       std::monostate{}),
        ov::Exception);
    // Batch mismatch.
    EXPECT_THROW(
        pipe->generate(ov::genai::TokenizedInputs{make_i64_tensor({1, 4}), make_i64_tensor({2, 4})},
                       std::nullopt,
                       std::monostate{}),
        ov::Exception);
    // Wrong rank.
    EXPECT_THROW(
        pipe->generate(ov::genai::TokenizedInputs{make_i64_tensor({1, 4}), ov::Tensor(ov::element::i64, {4})},
                       std::nullopt,
                       std::monostate{}),
        ov::Exception);
    // Wrong element type.
    EXPECT_THROW(
        pipe->generate(ov::genai::TokenizedInputs{make_i64_tensor({1, 4}), ov::Tensor(ov::element::i32, {1, 4})},
                       std::nullopt,
                       std::monostate{}),
        ov::Exception);
}

TEST(StatefulLLMPipelineTokenizedInputsTest, RejectsMismatchedShapesOnThreeInputModel) {
    auto pipe = make_stateful_pipeline(false);
    EXPECT_THROW(
        pipe->generate(ov::genai::TokenizedInputs{make_i64_tensor({1, 4}), make_i64_tensor({1, 68})},
                       std::nullopt,
                       std::monostate{}),
        ov::Exception);
    EXPECT_THROW(
        pipe->generate(ov::genai::TokenizedInputs{make_i64_tensor({1, 4}), make_i64_tensor({1, 2})},
                       std::nullopt,
                       std::monostate{}),
        ov::Exception);
}

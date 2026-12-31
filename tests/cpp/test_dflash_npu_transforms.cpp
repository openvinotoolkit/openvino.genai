// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <vector>

#include "openvino/openvino.hpp"
#include "openvino/opsets/opset13.hpp"
#include "speculative_decoding/dflash_model_transforms.hpp"
#include "speculative_decoding/eagle3_model_transforms.hpp"

namespace {

namespace op = ov::opset13;

constexpr size_t WIDTH = 4;

// A draft that writes inputs_embeds over the rows of hidden_states whose token_type_ids are 1, selected with NonZero.
std::shared_ptr<ov::Model> build_draft_with_dynamic_block_rows() {
    auto hidden = std::make_shared<op::Parameter>(ov::element::f32, ov::PartialShape{1, -1, WIDTH});
    hidden->output(0).set_names({"hidden_states"});
    auto embeds = std::make_shared<op::Parameter>(ov::element::f32, ov::PartialShape{1, -1, WIDTH});
    embeds->output(0).set_names({"inputs_embeds"});
    auto token_type_ids = std::make_shared<op::Parameter>(ov::element::i64, ov::PartialShape{1, -1});
    token_type_ids->output(0).set_names({"token_type_ids"});

    const auto flat_shape =
        op::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{-1, static_cast<int64_t>(WIDTH)});
    const auto rows_shape = op::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{-1});
    const auto is_block =
        std::make_shared<op::Equal>(token_type_ids,
                                    op::Constant::create(ov::element::i64, ov::Shape{}, std::vector<int64_t>{1}));
    const auto nonzero = std::make_shared<op::NonZero>(std::make_shared<op::Reshape>(is_block, rows_shape, false));
    const auto indices = std::make_shared<op::Transpose>(
        nonzero,
        op::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{1, 0}));
    const auto flat_hidden = std::make_shared<op::Reshape>(hidden, flat_shape, false);
    const auto flat_embeds = std::make_shared<op::Reshape>(embeds, flat_shape, false);
    const auto updates =
        std::make_shared<op::Gather>(flat_embeds,
                                     std::make_shared<op::Reshape>(nonzero, rows_shape, false),
                                     op::Constant::create(ov::element::i64, ov::Shape{}, std::vector<int64_t>{0}));
    const auto scatter = std::make_shared<op::ScatterNDUpdate>(flat_hidden, indices, updates);
    const auto output_shape =
        op::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{1, -1, static_cast<int64_t>(WIDTH)});
    auto result = std::make_shared<op::Result>(std::make_shared<op::Reshape>(scatter, output_shape, false));
    result->output(0).set_names({"last_hidden_state"});
    return std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{hidden, embeds, token_type_ids});
}

std::vector<float> run(const std::shared_ptr<ov::Model>& model, const std::vector<int64_t>& types) {
    auto request =
        ov::Core().compile_model(model, "CPU", ov::hint::inference_precision(ov::element::f32)).create_infer_request();
    const ov::Shape shape{1, types.size(), WIDTH};
    ov::Tensor hidden(ov::element::f32, shape);
    ov::Tensor embeds(ov::element::f32, shape);
    for (size_t i = 0; i < hidden.get_size(); ++i) {
        hidden.data<float>()[i] = static_cast<float>(i);
        embeds.data<float>()[i] = -static_cast<float>(i) - 1.0f;
    }
    ov::Tensor token_type_ids(ov::element::i64, {1, types.size()});
    std::copy(types.begin(), types.end(), token_type_ids.data<int64_t>());
    request.set_tensor("hidden_states", hidden);
    request.set_tensor("inputs_embeds", embeds);
    request.set_tensor("token_type_ids", token_type_ids);
    request.infer();
    const auto output = request.get_tensor("last_hidden_state");
    return {output.data<float>(), output.data<float>() + output.get_size()};
}

std::shared_ptr<ov::Model> build_two_attention_model(bool shared_mask) {
    const ov::PartialShape shape{1, 1, 4, 8};
    auto data = std::make_shared<op::Parameter>(ov::element::f32, shape);
    const auto parameter_mask = [&]() {
        return std::make_shared<op::Parameter>(ov::element::f32, ov::PartialShape{1, 1, 4, 4});
    };
    auto first_mask = parameter_mask();
    auto second_mask = shared_mask ? first_mask : parameter_mask();
    auto first = std::make_shared<op::ScaledDotProductAttention>(data, data, data, first_mask, false);
    auto second = std::make_shared<op::ScaledDotProductAttention>(first, data, data, second_mask, false);
    ov::ParameterVector parameters{data, first_mask};
    if (!shared_mask) {
        parameters.push_back(second_mask);
    }
    return std::make_shared<ov::Model>(ov::OutputVector{second}, parameters);
}

std::vector<std::string> tree_mask_adds(const std::shared_ptr<ov::Model>& model) {
    std::vector<std::string> names;
    for (const auto& node : model->get_ordered_ops()) {
        if (node->get_friendly_name().rfind("eagle_tree_mask_add", 0) == 0) {
            names.push_back(node->get_friendly_name());
        }
    }
    return names;
}

}  // namespace

TEST(DFlashNpuTransforms, StaticBlockRowsMatchNonZeroSelection) {
    const auto original = build_draft_with_dynamic_block_rows();
    const auto rewritten = build_draft_with_dynamic_block_rows();
    ov::genai::utils::dflash::make_draft_block_static(rewritten, 2);
    for (const auto& node : rewritten->get_ordered_ops()) {
        EXPECT_NE(node->get_type_info(), op::NonZero::get_type_info_static());
    }
    EXPECT_NO_THROW(rewritten->output("logits"));
    // A block at the end of the window, and a prefill window without a block.
    for (const auto& types : {std::vector<int64_t>{0, 0, 0, 1, 1}, std::vector<int64_t>{0, 0, 0, 0, 0}}) {
        EXPECT_EQ(run(rewritten, types), run(original, types));
    }
}

TEST(DFlashNpuTransforms, BlockRowsNeedNonZeroOnTokenTypeIds) {
    auto data = std::make_shared<op::Parameter>(ov::element::f32, ov::PartialShape{1, -1, WIDTH});
    data->output(0).set_names({"hidden_states"});
    auto token_type_ids = std::make_shared<op::Parameter>(ov::element::i64, ov::PartialShape{1, -1});
    token_type_ids->output(0).set_names({"token_type_ids"});
    auto result = std::make_shared<op::Result>(data);
    result->output(0).set_names({"last_hidden_state"});
    auto model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{data, token_type_ids});
    EXPECT_THROW(ov::genai::utils::dflash::make_draft_block_static(model, 2), ov::Exception);
}

TEST(Eagle3ModelTransforms, TreeMaskIsAddedToEveryAttentionMaskSource) {
    auto shared = build_two_attention_model(true);
    ov::genai::utils::eagle3::apply_eagle3_attention_mask_transform(shared);
    EXPECT_EQ(tree_mask_adds(shared), (std::vector<std::string>{"eagle_tree_mask_add"}));

    auto separate = build_two_attention_model(false);
    ov::genai::utils::eagle3::apply_eagle3_attention_mask_transform(separate);
    EXPECT_EQ(tree_mask_adds(separate).size(), 2u);
    EXPECT_NO_THROW(separate->input("eagle_tree_mask"));
}

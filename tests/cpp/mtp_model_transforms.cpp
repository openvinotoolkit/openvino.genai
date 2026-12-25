// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <string>
#include <utility>
#include <vector>

#include "openvino/op/add.hpp"
#include "openvino/op/assign.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/read_value.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/tanh.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/util/variable.hpp"
#include "openvino/pass/sdpa_to_paged_attention.hpp"
#include "openvino/runtime/core.hpp"

#include "speculative_decoding/continuous_batching/mtp_strategy.hpp"
#include "speculative_decoding/mtp_model_transforms.hpp"

namespace {

using ov::genai::utils::mtp::apply_mtp_rt_info;
using ov::genai::utils::mtp::expose_last_hidden_state;
using ov::genai::utils::mtp::extract_mtp_info_from_config;
using ov::genai::utils::mtp::extract_tied_lm_head_weight;
using ov::genai::utils::mtp::expose_last_hidden_state;
using ov::genai::utils::mtp::graft_lm_head_on_mtp;

constexpr size_t HIDDEN = 8;
constexpr size_t VOCAB = 16;
// Qwen3.8 (Qwen4Exp) hyper-connection stream count.
constexpr size_t HC_COUNT = 4;
constexpr const char* HC_STREAMS_PRODUCER = "hc_streams";

// Main model stand-in with logits and last_hidden_state outputs.
std::shared_ptr<ov::Model> make_main_model(const std::vector<float>& weights_data,
                                           bool matching_result_friendly_names = true) {
    auto embeds = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, HIDDEN});
    embeds->output(0).set_names({"inputs_embeds"});

    auto bias = std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{HIDDEN}, 0.5f);
    auto hidden = std::make_shared<ov::op::v1::Add>(embeds, bias);

    auto weights = std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{VOCAB, HIDDEN}, weights_data.data());
    auto logits_matmul = std::make_shared<ov::op::v0::MatMul>(hidden, weights, false, true);

    auto logits_result = std::make_shared<ov::op::v0::Result>(logits_matmul);
    logits_result->output(0).set_names({"logits"});
    logits_result->set_friendly_name(matching_result_friendly_names ? "logits" : "main_logits_result");

    auto hidden_result = std::make_shared<ov::op::v0::Result>(hidden);
    hidden_result->output(0).set_names({"last_hidden_state"});
    hidden_result->set_friendly_name(matching_result_friendly_names ? "last_hidden_state" : "main_hidden_result");

    return std::make_shared<ov::Model>(ov::ResultVector{logits_result, hidden_result},
                                       ov::ParameterVector{embeds});
}

// MTP stand-in: hidden_states -> last_hidden_state only.
std::shared_ptr<ov::Model> make_mtp_model(bool matching_result_friendly_name = true) {
    auto hidden_states = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, HIDDEN});
    hidden_states->output(0).set_names({"hidden_states"});

    auto bias = std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{HIDDEN}, 1.0f);
    auto out = std::make_shared<ov::op::v1::Add>(hidden_states, bias);

    auto result = std::make_shared<ov::op::v0::Result>(out);
    result->output(0).set_names({"last_hidden_state"});
    result->set_friendly_name(matching_result_friendly_name ? "last_hidden_state" : "mtp_hidden_result");

    return std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{hidden_states});
}

// Qwen3.8 (Qwen4Exp) main model stand-in: lm_head consumes a reduction of the wider hyper-connection streams,
// the logits output is the only result.
std::shared_ptr<ov::Model> make_hyper_connection_main_model() {
    auto embeds = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, HC_COUNT * HIDDEN});
    embeds->output(0).set_names({"inputs_embeds"});

    auto bias = std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{HC_COUNT * HIDDEN}, 0.5f);
    auto streams = std::make_shared<ov::op::v1::Add>(embeds, bias);
    streams->set_friendly_name(HC_STREAMS_PRODUCER);

    auto reduce_weights =
        std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{HC_COUNT * HIDDEN, HIDDEN}, 0.25f);
    auto hidden = std::make_shared<ov::op::v0::MatMul>(streams, reduce_weights);

    auto weights = std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{VOCAB, HIDDEN}, 0.1f);
    auto logits_matmul = std::make_shared<ov::op::v0::MatMul>(hidden, weights, false, true);

    auto logits_result = std::make_shared<ov::op::v0::Result>(logits_matmul);
    logits_result->output(0).set_names({"logits"});

    return std::make_shared<ov::Model>(ov::ResultVector{logits_result}, ov::ParameterVector{embeds});
}

// Qwen3.8 (Qwen4Exp) MTP stand-in: hyper-connection hidden_states -> next_hidden_states and last_hidden_state.
std::shared_ptr<ov::Model> make_hyper_connection_mtp_model() {
    auto hidden_states =
        std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, HC_COUNT * HIDDEN});
    hidden_states->output(0).set_names({"hidden_states"});

    auto bias = std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{HC_COUNT * HIDDEN}, 1.0f);
    auto next_streams = std::make_shared<ov::op::v1::Add>(hidden_states, bias);

    auto reduce_weights =
        std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{HC_COUNT * HIDDEN, HIDDEN}, 0.25f);
    auto hidden = std::make_shared<ov::op::v0::MatMul>(next_streams, reduce_weights);

    auto next_result = std::make_shared<ov::op::v0::Result>(next_streams);
    next_result->output(0).set_names({"next_hidden_states"});
    auto hidden_result = std::make_shared<ov::op::v0::Result>(hidden);
    hidden_result->output(0).set_names({"last_hidden_state"});

    return std::make_shared<ov::Model>(ov::ResultVector{next_result, hidden_result},
                                       ov::ParameterVector{hidden_states});
}

void set_mtp_hidden_states_annotation(const std::shared_ptr<ov::Model>& model,
                                      const std::string& producer,
                                      size_t hidden_size) {
    model->set_rt_info("{\"producer\": \"" + producer + "\", \"output_index\": 0, \"hidden_size\": " +
                           std::to_string(hidden_size) + "}",
                       "mtp_hidden_states");
}

std::shared_ptr<ov::op::v0::Result> find_result(const std::shared_ptr<ov::Model>& model, const std::string& name) {
    for (const auto& result : model->get_results()) {
        if (result->output(0).get_names().count(name) != 0) {
            return result;
        }
    }
    return nullptr;
}

template <typename T>
size_t count_ops(const std::shared_ptr<ov::Model>& model) {
    size_t count = 0;
    for (const auto& op : model->get_ordered_ops()) {
        if (ov::as_type_ptr<T>(op)) {
            count++;
        }
    }
    return count;
}

}  // namespace

TEST(MtpModelTransforms, ExtractMtpInfoFromConfig) {
    {
        ov::AnyMap config{{"mtp_mode", true}, {"device", std::string("CPU")}};
        auto info = extract_mtp_info_from_config(config);
        EXPECT_TRUE(info.mtp_mode);
        EXPECT_EQ(config.find("mtp_mode"), config.end());  // consumed key erased
        EXPECT_NE(config.find("device"), config.end());    // other keys preserved
    }
    {
        ov::AnyMap config;
        auto info = extract_mtp_info_from_config(config);
        EXPECT_FALSE(info.mtp_mode);
    }
}

TEST(MtpModelTransforms, ApplyMtpRtInfo) {
    auto model = make_mtp_model();
    model->set_rt_info(true, "mtp_mode");
    ov::AnyMap properties;
    apply_mtp_rt_info(model, properties);
    ASSERT_NE(properties.find("mtp_mode"), properties.end());
    EXPECT_TRUE(properties.at("mtp_mode").as<bool>());
}

TEST(MtpModelTransforms, ExtractTiedLmHeadWeight) {
    std::vector<float> weights_data(VOCAB * HIDDEN);
    for (size_t i = 0; i < weights_data.size(); ++i) {
        weights_data[i] = static_cast<float>(i % 5) * 0.1f;
    }
    auto main_model = make_main_model(weights_data);

    bool transpose_weight = false;
    auto weight = extract_tied_lm_head_weight(main_model, transpose_weight);
    ASSERT_TRUE(weight.get_node());
    EXPECT_TRUE(transpose_weight);
    EXPECT_EQ(weight.get_partial_shape(), (ov::PartialShape{VOCAB, HIDDEN}));
}

TEST(MtpModelTransforms, ExposeLastHiddenUsesLLMHeadWithoutAnnotation) {
    auto main_model = make_hyper_connection_main_model();
    expose_last_hidden_state(main_model);
    EXPECT_EQ(main_model->get_results().size(), 2u);

    const auto hidden_result = find_result(main_model, "last_hidden_state");
    ASSERT_TRUE(hidden_result);
    EXPECT_TRUE(ov::as_type_ptr<ov::op::v0::MatMul>(hidden_result->get_input_node_shared_ptr(0)));
    EXPECT_EQ(hidden_result->get_input_partial_shape(0), (ov::PartialShape{1, -1, HIDDEN}));
}


TEST(MtpModelTransforms, Qwen38ExposeLastHiddenStateUsesAnnotatedProducer) {
    auto main_model = make_hyper_connection_main_model();
    set_mtp_hidden_states_annotation(main_model, HC_STREAMS_PRODUCER, HC_COUNT * HIDDEN);
    expose_last_hidden_state(main_model);

    const auto hidden_result = find_result(main_model, "last_hidden_state");
    ASSERT_TRUE(hidden_result);
    EXPECT_EQ(hidden_result->get_input_node_shared_ptr(0)->get_friendly_name(), HC_STREAMS_PRODUCER);
    EXPECT_EQ(hidden_result->get_input_partial_shape(0), (ov::PartialShape{1, -1, HC_COUNT * HIDDEN}));
    EXPECT_TRUE(hidden_result->get_rt_info().at("manually_added_output").as<bool>());

    ov::Core core;
    auto request = core.compile_model(main_model, "CPU").create_infer_request();
    const size_t seq_len = 2;
    std::vector<float> embeds(seq_len * HC_COUNT * HIDDEN);
    for (size_t i = 0; i < embeds.size(); ++i) {
        embeds[i] = static_cast<float>(i) * 0.01f;
    }
    request.set_tensor("inputs_embeds",
                       ov::Tensor(ov::element::f32, ov::Shape{1, seq_len, HC_COUNT * HIDDEN}, embeds.data()));
    request.infer();

    const auto hidden = request.get_tensor("last_hidden_state");
    ASSERT_EQ(hidden.get_shape(), (ov::Shape{1, seq_len, HC_COUNT * HIDDEN}));
    const float* hidden_data = hidden.data<float>();
    for (size_t i = 0; i < embeds.size(); ++i) {
        EXPECT_NEAR(hidden_data[i], embeds[i] + 0.5f, 1e-5f) << "Mismatch at element " << i;
    }
}

TEST(MtpModelTransforms, Qwen38ExposeLastHiddenStateRejectsHiddenSizeMismatch) {
    auto main_model = make_hyper_connection_main_model();
    set_mtp_hidden_states_annotation(main_model, HC_STREAMS_PRODUCER, HIDDEN);
    EXPECT_THROW(expose_last_hidden_state(main_model), ov::Exception);
}

TEST(MtpModelTransforms, Qwen38GraftLmHeadOnHyperConnectionMtp) {
    auto main_model = make_hyper_connection_main_model();
    auto mtp_model = make_hyper_connection_mtp_model();
    graft_lm_head_on_mtp(mtp_model, main_model);

    ASSERT_EQ(mtp_model->get_results().size(), 3u);
    const auto logits_result = find_result(mtp_model, "logits");
    ASSERT_TRUE(logits_result);
    EXPECT_EQ(logits_result->get_input_partial_shape(0), (ov::PartialShape{1, -1, VOCAB}));
    const auto next_hidden_result = find_result(mtp_model, "next_hidden_states");
    ASSERT_TRUE(next_hidden_result);
    EXPECT_EQ(next_hidden_result->get_input_partial_shape(0), (ov::PartialShape{1, -1, HC_COUNT * HIDDEN}));
}

TEST(MtpModelTransforms, ExposeHiddenStateThroughGemma4LogitsSoftcap) {
    auto model = make_main_model(std::vector<float>(VOCAB * HIDDEN, 0.1f));
    const auto matmul = model->get_results().front()->input_value(0);
    const auto tanh = std::make_shared<ov::op::v0::Tanh>(matmul);
    const auto scale = std::make_shared<ov::op::v1::Multiply>(
        tanh, ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, std::vector<float>{2.f}));
    model->get_results().front()->input(0).replace_source_output(scale);
    model->remove_result(model->get_results().back());
    expose_last_hidden_state(model);
    ASSERT_EQ(model->get_results().size(), 2u);
    EXPECT_EQ(model->get_results().back()->input_value(0), matmul.get_node()->input_value(0));
}

TEST(MtpModelTransforms, FindsOutputsByResultTensorName) {
    std::vector<float> weights_data(VOCAB * HIDDEN, 0.1f);
    auto main_model = make_main_model(weights_data, false);
    auto mtp_model = make_mtp_model(false);

    bool transpose_weight = false;
    EXPECT_TRUE(extract_tied_lm_head_weight(main_model, transpose_weight).get_node());
    EXPECT_NO_THROW(graft_lm_head_on_mtp(mtp_model, main_model));
}

TEST(MtpModelTransforms, GraftLmHeadAddsLogitsResult) {
    std::vector<float> weights_data(VOCAB * HIDDEN, 0.1f);
    auto main_model = make_main_model(weights_data);
    auto mtp_model = make_mtp_model();

    ASSERT_EQ(mtp_model->get_results().size(), 1u);
    graft_lm_head_on_mtp(mtp_model, main_model);

    ASSERT_EQ(mtp_model->get_results().size(), 2u);
    bool has_logits = false, has_hidden = false;
    for (const auto& result : mtp_model->get_results()) {
        const auto& names = result->input_value(0).get_names();
        has_logits |= names.count("logits") > 0;
        has_hidden |= names.count("last_hidden_state") > 0;
    }
    EXPECT_TRUE(has_logits);
    EXPECT_TRUE(has_hidden);

    EXPECT_GE(count_ops<ov::op::v0::Constant>(mtp_model), 2u);
}

TEST(MtpModelTransforms, GraftedLogitsMatchTiedWeightMatmul) {
    std::vector<float> weights_data(VOCAB * HIDDEN);
    for (size_t i = 0; i < weights_data.size(); ++i) {
        weights_data[i] = static_cast<float>((i * 7) % 11) * 0.05f - 0.2f;
    }

    auto main_model = make_main_model(weights_data);
    auto mtp_model = make_mtp_model();
    graft_lm_head_on_mtp(mtp_model, main_model);

    ov::Core core;
    auto mtp_req = core.compile_model(mtp_model, "CPU").create_infer_request();

    const size_t seq_len = 3;
    std::vector<float> hidden_in(seq_len * HIDDEN);
    for (size_t i = 0; i < hidden_in.size(); ++i) {
        hidden_in[i] = static_cast<float>(i) * 0.03f - 0.1f;
    }
    mtp_req.set_tensor("hidden_states", ov::Tensor(ov::element::f32, ov::Shape{1, seq_len, HIDDEN}, hidden_in.data()));
    mtp_req.infer();

    auto logits = mtp_req.get_tensor("logits");
    auto mtp_hidden = mtp_req.get_tensor("last_hidden_state");
    ASSERT_EQ(logits.get_shape(), (ov::Shape{1, seq_len, VOCAB}));

    const float* hidden_data = mtp_hidden.data<float>();
    const float* logits_data = logits.data<float>();
    for (size_t t = 0; t < seq_len; ++t) {
        for (size_t v = 0; v < VOCAB; ++v) {
            float expected = 0.0f;
            for (size_t h = 0; h < HIDDEN; ++h) {
                expected += hidden_data[t * HIDDEN + h] * weights_data[v * HIDDEN + h];
            }
            EXPECT_NEAR(logits_data[t * VOCAB + v], expected, 1e-4f)
                << "Mismatch at token " << t << ", vocab " << v;
        }
    }

}

namespace {

struct KvCacheLayout {
    size_t num_kv_heads;
    size_t head_size;
};

// Builds a stateful decoder with one SDPA layer per layout and converts it to PagedAttention, so layer i gets
// key_cache.i and value_cache.i.
std::shared_ptr<ov::Model> make_paged_attention_model(const std::vector<KvCacheLayout>& layers) {
    constexpr size_t hidden_size = 4;
    constexpr size_t seq_len = 2;
    auto input_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{1, seq_len});
    input_ids->output(0).set_names({"input_ids"});
    auto beam_idx = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{-1});
    beam_idx->output(0).set_names({"beam_idx"});
    auto embedding_weights = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{16, hidden_size}, {0.1f});
    auto zero = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0});
    auto transpose_order = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 2, 1, 3});
    ov::Output<ov::Node> hidden = std::make_shared<ov::op::v8::Gather>(embedding_weights, input_ids, zero);

    ov::SinkVector sinks;
    for (size_t layer = 0; layer < layers.size(); ++layer) {
        const auto [num_kv_heads, head_size] = layers[layer];
        const size_t width = num_kv_heads * head_size;
        // [batch, seq_len, hidden_size] -> [batch, seq_len, num_kv_heads, head_size]
        auto split_heads = [&]() {
            auto weights = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{hidden_size, width}, {0.1f});
            auto pattern = ov::op::v0::Constant::create(
                ov::element::i64, ov::Shape{4},
                {int64_t{0}, int64_t{0}, static_cast<int64_t>(num_kv_heads), static_cast<int64_t>(head_size)});
            return std::make_shared<ov::op::v1::Reshape>(std::make_shared<ov::op::v0::MatMul>(hidden, weights),
                                                         pattern, true);
        };
        auto cache = [&](const std::string& name) {
            auto variable = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{
                ov::PartialShape::dynamic(4), ov::element::f32, name + "." + std::to_string(layer)});
            auto initial = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 1, num_kv_heads, head_size},
                                                        {0.0f});
            auto read = std::make_shared<ov::op::v6::ReadValue>(initial, variable);
            auto past = std::make_shared<ov::op::v8::Gather>(read, beam_idx, zero);
            auto concat = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{past, split_heads()}, 1);
            sinks.push_back(std::make_shared<ov::op::v6::Assign>(concat, variable));
            return std::make_shared<ov::op::v1::Transpose>(concat, transpose_order);
        };
        auto query = std::make_shared<ov::op::v1::Transpose>(split_heads(), transpose_order);
        auto mask = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 1, seq_len, seq_len + 1}, {0.0f});
        auto attention = std::make_shared<ov::op::v13::ScaledDotProductAttention>(query, cache("key"),
                                                                                cache("value"), mask, false);
        auto merged = std::make_shared<ov::op::v1::Reshape>(
            std::make_shared<ov::op::v1::Transpose>(attention, transpose_order),
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, {0, 0, -1}), true);
        auto output_weights = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{width, hidden_size}, {0.1f});
        hidden = std::make_shared<ov::op::v1::Add>(hidden, std::make_shared<ov::op::v0::MatMul>(merged, output_weights));
    }

    auto result = std::make_shared<ov::op::v0::Result>(hidden);
    result->output(0).set_names({"logits"});
    auto model = std::make_shared<ov::Model>(ov::ResultVector{result}, sinks, ov::ParameterVector{input_ids, beam_idx});
    ov::pass::SDPAToPagedAttention(/*use_per_layer_block_indices_inputs=*/false,
                                   /*use_score_outputs=*/false,
                                   /*allow_score_aggregation=*/true,
                                   /*allow_cache_rotation=*/false)
        .run_on_model(model);
    return model;
}

// Gemma4 full attention layers use global_head_dim, so their KV cache is wider than the sliding window layers' one.
constexpr KvCacheLayout sliding_layer{1, 8};
constexpr KvCacheLayout full_layer{1, 16};

}  // namespace

TEST(Gemma4MtpPaCacheLayers, FindsLastLayerOfEachWidth) {
    const auto model =
        make_paged_attention_model({sliding_layer, sliding_layer, full_layer, sliding_layer, full_layer, sliding_layer});

    EXPECT_EQ(ov::genai::detail::find_gemma4_pa_cache_layers(model, {16, 8}), (std::array<size_t, 2>{4, 5}));
    EXPECT_EQ(ov::genai::detail::find_gemma4_pa_cache_layers(model, {8, 16}), (std::array<size_t, 2>{5, 4}));
}

TEST(Gemma4MtpPaCacheLayers, RejectsWidthsTheModelDoesNotHave) {
    const auto model = make_paged_attention_model({sliding_layer, full_layer});

    EXPECT_THROW(ov::genai::detail::find_gemma4_pa_cache_layers(model, {32, 8}), ov::Exception);
    EXPECT_THROW(ov::genai::detail::find_gemma4_pa_cache_layers(model, {8, 8}), ov::Exception);
}

TEST(Gemma4MtpPaCacheLayers, RejectsLayersOfAThirdWidth) {
    const auto model = make_paged_attention_model({sliding_layer, full_layer, KvCacheLayout{1, 4}});

    EXPECT_THROW(ov::genai::detail::find_gemma4_pa_cache_layers(model, {16, 8}), ov::Exception);
}

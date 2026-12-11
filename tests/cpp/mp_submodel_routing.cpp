// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "gguf_utils/gguf_tokenizer.hpp"
#include "openvino/core/model.hpp"
#include "openvino/genai/visual_language/pipeline.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/assign.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/read_value.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/util/variable.hpp"
#include "openvino/pass/serialize.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/properties.hpp"
#include "utils.hpp"

using namespace ov::genai::utils;

// ============================================================================
// Suite 1: CPU-only unit tests for MP sub-model device routing & MP_* stripping
// ============================================================================

TEST(TestMPSubmodelRouting, ExtractsRank0AndStripsAllMPProperties) {
    const ov::AnyMap input_props = {
        {"MP_PARALLELISM", std::string("TENSOR")},
        {"MP_COMMUNICATION_BACKEND", std::string("L0_P2P")},
        {"MP_COMMUNICATION_TIMEOUT_MS", int64_t(5000)},
        {"MP_COMMUNICATION_BUFFER_SIZE", size_t(1048576)},
        {"MP_FUTURE_OPTION", std::string("custom")},
        {"INFERENCE_PRECISION_HINT", std::string("f16")},
        {"CACHE_DIR", std::string("/tmp/ov_cache")},
        {"NUM_STREAMS", std::string("2")},
    };
    const size_t orig_size = input_props.size();

    EXPECT_EQ(extract_mp_primary_device("MP:GPU.0,GPU.1,GPU.2,GPU.3"), "GPU.0");

    const auto [embedder_device, embedder_props] =
        resolve_embedder_device_and_properties("MP:GPU.0,GPU.1,GPU.2,GPU.3", input_props);

    EXPECT_EQ(embedder_device, "GPU.0");
    EXPECT_EQ(input_props.size(), orig_size);

    EXPECT_EQ(embedder_props.count("MP_PARALLELISM"), 0u);
    EXPECT_EQ(embedder_props.count("MP_COMMUNICATION_BACKEND"), 0u);
    EXPECT_EQ(embedder_props.count("MP_COMMUNICATION_TIMEOUT_MS"), 0u);
    EXPECT_EQ(embedder_props.count("MP_COMMUNICATION_BUFFER_SIZE"), 0u);
    EXPECT_EQ(embedder_props.count("MP_FUTURE_OPTION"), 0u);

    ASSERT_EQ(embedder_props.size(), 3u);
    EXPECT_EQ(embedder_props.at("INFERENCE_PRECISION_HINT").as<std::string>(), "f16");
    EXPECT_EQ(embedder_props.at("CACHE_DIR").as<std::string>(), "/tmp/ov_cache");
    EXPECT_EQ(embedder_props.at("NUM_STREAMS").as<std::string>(), "2");
}

TEST(TestMPSubmodelRouting, TrimsWhitespaceAroundFirstDeviceEntry) {
    const ov::AnyMap props = {
        {"MP_PARALLELISM", std::string("TENSOR")},
        {"CACHE_DIR", std::string("/tmp")},
    };

    {
        const auto [dev, cleaned] = resolve_embedder_device_and_properties("MP: GPU.1 , GPU.2 ", props);
        EXPECT_EQ(dev, "GPU.1");
        EXPECT_EQ(cleaned.count("MP_PARALLELISM"), 0u);
        EXPECT_EQ(cleaned.at("CACHE_DIR").as<std::string>(), "/tmp");
    }
    {
        const auto [dev, cleaned] = resolve_embedder_device_and_properties("MP:\tGPU.2\t,\nGPU.3 ", props);
        EXPECT_EQ(dev, "GPU.2");
        EXPECT_EQ(cleaned.count("MP_PARALLELISM"), 0u);
    }
    {
        const auto [dev, cleaned] = resolve_embedder_device_and_properties("MP: GPU.0 ", props);
        EXPECT_EQ(dev, "GPU.0");
        EXPECT_EQ(cleaned.count("MP_PARALLELISM"), 0u);
    }
}

TEST(TestMPSubmodelRouting, LeavesNonMPDevicesAndPropertiesUnchanged) {
    const ov::AnyMap props = {
        {"INFERENCE_PRECISION_HINT", std::string("f16")},
        {"CACHE_DIR", std::string("/tmp")},
        {"MP_PARALLELISM", std::string("TENSOR")},
    };

    const std::vector<std::string> non_mp_devices = {
        "GPU",
        "GPU.0",
        "CPU",
        "NPU",
        "AUTO",
        "AUTO:GPU.0,CPU",
        "HETERO:GPU.0,CPU",
        "MULTI:GPU.0,GPU.1",
        "",
    };

    for (const auto& dev : non_mp_devices) {
        EXPECT_EQ(extract_mp_primary_device(dev), dev) << "device=" << dev;
        const auto [resolved_dev, resolved_props] = resolve_embedder_device_and_properties(dev, props);
        EXPECT_EQ(resolved_dev, dev) << "device=" << dev;
        EXPECT_EQ(resolved_props.size(), props.size()) << "device=" << dev;
        EXPECT_EQ(resolved_props.count("MP_PARALLELISM"), 1u) << "device=" << dev;
        EXPECT_EQ(resolved_props.at("INFERENCE_PRECISION_HINT").as<std::string>(), "f16");
        EXPECT_EQ(resolved_props.at("CACHE_DIR").as<std::string>(), "/tmp");
    }
}

TEST(TestMPSubmodelRouting, HandlesMalformedMPDeviceStringsGracefully) {
    const ov::AnyMap props = {
        {"MP_PARALLELISM", std::string("TENSOR")},
        {"CACHE_DIR", std::string("/tmp")},
    };

    const std::vector<std::string> malformed_devices = {
        "MP",
        "MP:",
        "MP:   ",
        "MP:,GPU.1",
        "MP: ,GPU.1",
        "MP:\t,\tGPU.1",
    };

    for (const auto& dev : malformed_devices) {
        std::string extracted;
        std::pair<std::string, ov::AnyMap> resolved;
        EXPECT_NO_THROW(extracted = extract_mp_primary_device(dev)) << "device=" << dev;
        EXPECT_NO_THROW(resolved = resolve_embedder_device_and_properties(dev, props)) << "device=" << dev;
        EXPECT_EQ(extracted, dev) << "device=" << dev;
        EXPECT_EQ(resolved.first, dev) << "device=" << dev;
        EXPECT_EQ(resolved.second.size(), props.size()) << "device=" << dev;
        EXPECT_EQ(resolved.second.count("MP_PARALLELISM"), 1u) << "device=" << dev;
    }
}

TEST(TestMPSubmodelRouting, PreservesDevicePropertiesForRank0AndStripsMPEntries) {
    const ov::AnyMap props = {
        {"MP_PARALLELISM", std::string("TENSOR")},
        {"CACHE_DIR", std::string("/tmp/global")},
        {ov::device::properties.name(), ov::AnyMap{
            {"MP", ov::AnyMap{{"MP_COMMUNICATION_BACKEND", std::string("L0_P2P")}}},
            {"MP:GPU.0,GPU.1", ov::AnyMap{{"MP_COMMUNICATION_TIMEOUT_MS", int64_t(1000)}}},
            {"GPU.0", ov::AnyMap{
                {"INFERENCE_PRECISION_HINT", std::string("f16")},
                {"MP_PARALLELISM", std::string("TENSOR")},
            }},
            {"GPU", ov::AnyMap{{"NUM_STREAMS", std::string("4")}}},
        }},
    };

    const auto [embedder_device, embedder_props] =
        resolve_embedder_device_and_properties("MP:GPU.0,GPU.1", props);

    EXPECT_EQ(embedder_device, "GPU.0");
    EXPECT_EQ(embedder_props.count("MP_PARALLELISM"), 0u);
    ASSERT_EQ(embedder_props.count(ov::device::properties.name()), 1u);

    const auto& dp = embedder_props.at(ov::device::properties.name()).as<ov::AnyMap>();
    EXPECT_EQ(dp.count("MP"), 0u);
    EXPECT_EQ(dp.count("MP:GPU.0,GPU.1"), 0u);
    ASSERT_EQ(dp.count("GPU.0"), 1u);
    ASSERT_EQ(dp.count("GPU"), 1u);

    const auto& gpu0_dp = dp.at("GPU.0").as<ov::AnyMap>();
    EXPECT_EQ(gpu0_dp.count("MP_PARALLELISM"), 0u);
    ASSERT_EQ(gpu0_dp.count("INFERENCE_PRECISION_HINT"), 1u);
    EXPECT_EQ(gpu0_dp.at("INFERENCE_PRECISION_HINT").as<std::string>(), "f16");

    // Verify composition with get_model_properties for sub-model compilation on GPU.0:
    // device-family ("GPU") overrides apply and exact device ("GPU.0") overrides family.
    const auto vision_props = get_model_properties(embedder_props, "vision_embeddings", embedder_device);
    EXPECT_EQ(vision_props.count(ov::device::properties.name()), 0u);
    EXPECT_EQ(vision_props.count("MP_PARALLELISM"), 0u);
    EXPECT_EQ(vision_props.at("CACHE_DIR").as<std::string>(), "/tmp/global");
    EXPECT_EQ(vision_props.at("INFERENCE_PRECISION_HINT").as<std::string>(), "f16");
    ASSERT_EQ(vision_props.count("NUM_STREAMS"), 1u);
    EXPECT_EQ(vision_props.at("NUM_STREAMS").as<std::string>(), "4");
}

TEST(TestMPSubmodelRouting, OmitsDevicePropertiesWhenOnlyMPEntriesPresent) {
    const ov::AnyMap props = {
        {"MP_PARALLELISM", std::string("TENSOR")},
        {"CACHE_DIR", std::string("/tmp")},
        {ov::device::properties.name(), ov::AnyMap{
            {"MP", ov::AnyMap{{"MP_COMMUNICATION_BACKEND", std::string("L0_P2P")}}},
            {"MP:GPU.0,GPU.1", ov::AnyMap{{"MP_COMMUNICATION_BUFFER_SIZE", size_t(2048)}}},
        }},
    };

    const auto [embedder_device, embedder_props] =
        resolve_embedder_device_and_properties("MP:GPU.0,GPU.1", props);

    EXPECT_EQ(embedder_device, "GPU.0");
    EXPECT_EQ(embedder_props.count(ov::device::properties.name()), 0u);
    ASSERT_EQ(embedder_props.size(), 1u);
    EXPECT_EQ(embedder_props.at("CACHE_DIR").as<std::string>(), "/tmp");
}

TEST(TestMPSubmodelRouting, PreservesModelPropertiesRoleOverridesAndStripsNestedMPKeys) {
    const ov::AnyMap props = {
        {"MP_PARALLELISM", std::string("TENSOR")},
        {"CACHE_DIR", std::string("/tmp/global")},
        {PER_MODEL_PROPERTIES, ov::AnyMap{
            {"language_model", ov::AnyMap{{"MP_COMMUNICATION_BUFFER_SIZE", size_t(4096)}}},
            {"vision_embeddings", ov::AnyMap{
                {"INFERENCE_PRECISION_HINT", std::string("f32")},
                {"MP_PARALLELISM", std::string("TENSOR")},
            }},
            {"text_embeddings", ov::AnyMap{{"NUM_STREAMS", std::string("1")}}},
        }},
    };

    const auto [embedder_device, embedder_props] =
        resolve_embedder_device_and_properties("MP:GPU.0,GPU.1,GPU.2,GPU.3", props);

    EXPECT_EQ(embedder_device, "GPU.0");
    EXPECT_EQ(embedder_props.count("MP_PARALLELISM"), 0u);
    ASSERT_EQ(embedder_props.count(PER_MODEL_PROPERTIES), 1u);

    const auto& model_props = embedder_props.at(PER_MODEL_PROPERTIES).as<ov::AnyMap>();
    EXPECT_EQ(model_props.count("language_model"), 0u);
    ASSERT_EQ(model_props.count("vision_embeddings"), 1u);
    ASSERT_EQ(model_props.count("text_embeddings"), 1u);

    const auto vision_resolved = get_model_properties(embedder_props, "vision_embeddings", embedder_device);
    EXPECT_EQ(vision_resolved.count("MP_PARALLELISM"), 0u);
    EXPECT_EQ(vision_resolved.at("CACHE_DIR").as<std::string>(), "/tmp/global");
    EXPECT_EQ(vision_resolved.at("INFERENCE_PRECISION_HINT").as<std::string>(), "f32");

    auto text_resolved = get_model_properties(embedder_props, "text_embeddings", embedder_device);
    EXPECT_EQ(text_resolved.count("MP_PARALLELISM"), 0u);
    EXPECT_EQ(text_resolved.at("CACHE_DIR").as<std::string>(), "/tmp/global");
    EXPECT_EQ(text_resolved.at("NUM_STREAMS").as<std::string>(), "1");
}

TEST(TestMPSubmodelRouting, StripsNestedDevicePropertiesInsideModelPropertiesAndAppliesFamilyPrecedence) {
    const ov::AnyMap props = {
        {"MP_PARALLELISM", std::string("TENSOR")},
        {"CACHE_DIR", std::string("/tmp/global")},
        {ov::device::properties.name(), ov::AnyMap{
            {"GPU", ov::AnyMap{
                {"NUM_STREAMS", std::string("4")},
                {"INFERENCE_PRECISION_HINT", std::string("f32")},
            }},
            {"GPU.0", ov::AnyMap{
                {"INFERENCE_PRECISION_HINT", std::string("f16")},
            }},
        }},
        {PER_MODEL_PROPERTIES, ov::AnyMap{
            {"vision_embeddings", ov::AnyMap{
                {"MP_COMMUNICATION_BACKEND", std::string("L0_P2P")},
                {ov::device::properties.name(), ov::AnyMap{
                    {"MP", ov::AnyMap{{"MP_PARALLELISM", std::string("TENSOR")}}},
                    {"GPU.0", ov::AnyMap{
                        {"MP_PARALLELISM", std::string("TENSOR")},
                        {"PERFORMANCE_HINT", std::string("LATENCY")},
                    }},
                }},
            }},
        }},
    };

    const auto [embedder_device, embedder_props] =
        resolve_embedder_device_and_properties("MP:GPU.0,GPU.1", props);
    EXPECT_EQ(embedder_device, "GPU.0");

    // Nested DEVICE_PROPERTIES inside MODEL_PROPERTIES["vision_embeddings"] must have MP entries stripped.
    const auto& model_props = embedder_props.at(PER_MODEL_PROPERTIES).as<ov::AnyMap>();
    const auto& vision_role = model_props.at("vision_embeddings").as<ov::AnyMap>();
    EXPECT_EQ(vision_role.count("MP_COMMUNICATION_BACKEND"), 0u);
    ASSERT_EQ(vision_role.count(ov::device::properties.name()), 1u);
    const auto& nested_dp = vision_role.at(ov::device::properties.name()).as<ov::AnyMap>();
    EXPECT_EQ(nested_dp.count("MP"), 0u);
    ASSERT_EQ(nested_dp.count("GPU.0"), 1u);
    const auto& nested_gpu0 = nested_dp.at("GPU.0").as<ov::AnyMap>();
    EXPECT_EQ(nested_gpu0.count("MP_PARALLELISM"), 0u);
    EXPECT_EQ(nested_gpu0.at("PERFORMANCE_HINT").as<std::string>(), "LATENCY");

    // Verify precedence: global < GPU family < GPU.0 exact.
    const auto text_resolved = get_model_properties(embedder_props, "text_embeddings", embedder_device);
    EXPECT_EQ(text_resolved.at("CACHE_DIR").as<std::string>(), "/tmp/global");
    EXPECT_EQ(text_resolved.at("NUM_STREAMS").as<std::string>(), "4");
    EXPECT_EQ(text_resolved.at("INFERENCE_PRECISION_HINT").as<std::string>(), "f16");
}

TEST(TestMPSubmodelRouting, IsMpDeviceMatchesExtractPrimaryDevice) {
    EXPECT_TRUE(is_mp_device("MP:GPU.0,GPU.1"));
    EXPECT_TRUE(is_mp_device("MP:NPU.0,NPU.1"));
    EXPECT_TRUE(is_mp_device("MP: GPU.0 "));
    EXPECT_FALSE(is_mp_device("MP"));
    EXPECT_FALSE(is_mp_device("MP:"));
    EXPECT_FALSE(is_mp_device("MP:   "));
    EXPECT_FALSE(is_mp_device("MP: ,GPU.1"));
    EXPECT_FALSE(is_mp_device("GPU.0"));
    EXPECT_FALSE(is_mp_device("NPU"));
    EXPECT_FALSE(is_mp_device("AUTO:GPU.0,CPU"));
}

// ============================================================================
// Suite 2: Live multi-GPU MP:GPU.0,GPU.1 VLM end-to-end test (real L0_P2P!)
// ============================================================================

namespace {

std::shared_ptr<ov::op::v0::Constant> make_deterministic_weight(const ov::Shape& shape, float scale) {
    std::vector<float> vals(ov::shape_size(shape));
    for (size_t i = 0; i < vals.size(); ++i) {
        vals[i] = scale * static_cast<float>(static_cast<int>(i % 7) - 3) * 0.05f;
    }
    return ov::op::v0::Constant::create(ov::element::f32, shape, vals);
}

void save_ir_model(const std::shared_ptr<ov::Model>& model, const std::filesystem::path& xml_path) {
    auto bin_path = xml_path;
    bin_path.replace_extension(".bin");
    ov::pass::Serialize(xml_path, bin_path).run_on_model(model);
}

void write_text_file(const std::filesystem::path& path, const std::string& content) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    OPENVINO_ASSERT(ofs.is_open(), "Failed to open ", path.string(), " for writing");
    ofs << content;
}

std::shared_ptr<ov::Model> build_text_embeddings_model(size_t vocab_size, size_t hidden) {
    auto input_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{-1, -1});
    input_ids->set_friendly_name("input_ids");
    input_ids->output(0).set_names({"input_ids"});

    auto table = make_deterministic_weight({vocab_size, hidden}, 1.0f);
    auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0});
    auto gather = std::make_shared<ov::op::v8::Gather>(table, input_ids, axis);
    auto res = std::make_shared<ov::op::v0::Result>(gather);
    res->output(0).set_names({"inputs_embeds"});
    return std::make_shared<ov::Model>(ov::ResultVector{res}, ov::ParameterVector{input_ids}, "text_embeddings");
}

std::shared_ptr<ov::Model> build_vision_embeddings_model(size_t patch_dim, size_t vision_hidden) {
    auto hidden_states = std::make_shared<ov::op::v0::Parameter>(
        ov::element::f32, ov::PartialShape{-1, static_cast<int64_t>(patch_dim)});
    hidden_states->set_friendly_name("hidden_states");
    hidden_states->output(0).set_names({"hidden_states"});

    auto w = make_deterministic_weight({vision_hidden, patch_dim}, 0.25f);
    auto proj = std::make_shared<ov::op::v0::MatMul>(hidden_states, w, false, true);
    auto res = std::make_shared<ov::op::v0::Result>(proj);
    res->output(0).set_names({"last_hidden_state"});
    return std::make_shared<ov::Model>(ov::ResultVector{res}, ov::ParameterVector{hidden_states}, "vision_embeddings");
}

std::shared_ptr<ov::Model> build_vision_pos_model(size_t num_pos_embeddings, size_t vision_hidden) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{4, -1});
    input->set_friendly_name("input");
    input->output(0).set_names({"input"});

    auto table = make_deterministic_weight({num_pos_embeddings, vision_hidden}, 0.1f);
    auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0});
    auto gather = std::make_shared<ov::op::v8::Gather>(table, input, axis);
    auto res = std::make_shared<ov::op::v0::Result>(gather);
    res->output(0).set_names({"pos_embeds"});
    return std::make_shared<ov::Model>(ov::ResultVector{res}, ov::ParameterVector{input}, "vision_embeddings_pos");
}

std::shared_ptr<ov::Model> build_vision_merger_model(size_t vision_hidden,
                                                     size_t text_hidden,
                                                     size_t merge_size,
                                                     size_t rotary_dim) {
    auto hidden_states = std::make_shared<ov::op::v0::Parameter>(
        ov::element::f32, ov::PartialShape{-1, static_cast<int64_t>(vision_hidden)});
    hidden_states->set_friendly_name("hidden_states");
    hidden_states->output(0).set_names({"hidden_states"});

    auto attention_mask = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, -1});
    attention_mask->set_friendly_name("attention_mask");
    attention_mask->output(0).set_names({"attention_mask"});

    auto rotary_pos_emb = std::make_shared<ov::op::v0::Parameter>(
        ov::element::f32, ov::PartialShape{-1, static_cast<int64_t>(rotary_dim)});
    rotary_pos_emb->set_friendly_name("rotary_pos_emb");
    rotary_pos_emb->output(0).set_names({"rotary_pos_emb"});

    // Include a real ScaledDotProductAttention block (4 heads x 16) so GPU SDPAToVLSDPA runs cleanly.
    auto q_proj = std::make_shared<ov::op::v0::MatMul>(
        hidden_states, make_deterministic_weight({vision_hidden, vision_hidden}, 0.2f), false, true);
    auto k_proj = std::make_shared<ov::op::v0::MatMul>(
        hidden_states, make_deterministic_weight({vision_hidden, vision_hidden}, 0.2f), false, true);
    auto v_proj = std::make_shared<ov::op::v0::MatMul>(
        hidden_states, make_deterministic_weight({vision_hidden, vision_hidden}, 0.2f), false, true);
    auto to_vit_heads = [&](const ov::Output<ov::Node>& x) {
        auto r = std::make_shared<ov::op::v1::Reshape>(
            x,
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, std::vector<int64_t>{1, -1, 4, static_cast<int64_t>(vision_hidden / 4)}),
            false);
        return std::make_shared<ov::op::v1::Transpose>(
            r, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, std::vector<int64_t>{0, 2, 1, 3}));
    };
    auto mask_4d = std::make_shared<ov::op::v0::Unsqueeze>(
        attention_mask, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{1}));
    auto vit_sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(
        to_vit_heads(q_proj), to_vit_heads(k_proj), to_vit_heads(v_proj), mask_4d, false);
    auto vit_trans = std::make_shared<ov::op::v1::Transpose>(
        vit_sdpa, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, std::vector<int64_t>{0, 2, 1, 3}));
    auto vit_flat = std::make_shared<ov::op::v1::Reshape>(
        vit_trans,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{-1, static_cast<int64_t>(vision_hidden)}),
        false);
    auto attended = std::make_shared<ov::op::v1::Add>(hidden_states, vit_flat);

    const size_t merged_in_dim = merge_size * merge_size * vision_hidden;
    auto merged_shape = ov::op::v0::Constant::create(
        ov::element::i64, ov::Shape{2}, std::vector<int64_t>{-1, static_cast<int64_t>(merged_in_dim)});
    auto reshaped = std::make_shared<ov::op::v1::Reshape>(attended, merged_shape, false);
    auto w = make_deterministic_weight({text_hidden, merged_in_dim}, 0.25f);
    auto proj = std::make_shared<ov::op::v0::MatMul>(reshaped, w, false, true);

    // Keep rotary_pos_emb live with a zero-scaled contribution.
    auto zero = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 1}, {0.0f});
    auto rot_sum = std::make_shared<ov::op::v1::ReduceSum>(
        rotary_pos_emb, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{0, 1}), false);
    auto aux = std::make_shared<ov::op::v1::Multiply>(rot_sum, zero);
    auto out = std::make_shared<ov::op::v1::Add>(proj, aux);

    auto res = std::make_shared<ov::op::v0::Result>(out);
    res->output(0).set_names({"last_hidden_state"});
    return std::make_shared<ov::Model>(
        ov::ResultVector{res},
        ov::ParameterVector{hidden_states, attention_mask, rotary_pos_emb},
        "vision_embeddings_merger");
}

// Minimal stateful decoder compatible with SDPAToPagedAttention AND MP TP (world_size=2).
std::shared_ptr<ov::Model> build_stateful_vlm_language_model(size_t vocab_size,
                                                             size_t hidden,
                                                             size_t num_heads,
                                                             size_t num_kv_heads,
                                                             size_t head_dim,
                                                             size_t intermediate) {
    auto inputs_embeds = std::make_shared<ov::op::v0::Parameter>(
        ov::element::f32, ov::PartialShape{-1, -1, static_cast<int64_t>(hidden)});
    inputs_embeds->set_friendly_name("inputs_embeds");
    inputs_embeds->output(0).set_names({"inputs_embeds"});

    auto attention_mask = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{-1, -1});
    attention_mask->set_friendly_name("attention_mask");
    attention_mask->output(0).set_names({"attention_mask"});

    auto position_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{4, -1, -1});
    position_ids->set_friendly_name("position_ids");
    position_ids->output(0).set_names({"position_ids"});

    auto beam_idx = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{-1});
    beam_idx->set_friendly_name("beam_idx");
    beam_idx->output(0).set_names({"beam_idx"});

    auto make_lin = [&](const ov::Output<ov::Node>& in,
                        size_t in_dim,
                        size_t out_dim,
                        float scale,
                        const std::string& name) {
        auto w = make_deterministic_weight({out_dim, in_dim}, scale);
        auto mm = std::make_shared<ov::op::v0::MatMul>(in, w, false, true);
        mm->set_friendly_name(name);
        return mm;
    };

    const size_t q_features = num_heads * head_dim;
    const size_t kv_features = num_kv_heads * head_dim;

    // Layer 0: GQA Attention (4 Q heads, 2 KV heads -> cleanly TP-sharded across 2 ranks)
    auto q = make_lin(inputs_embeds, hidden, q_features, 1.0f, "model.layers.0.self_attn.q_proj");
    auto k = make_lin(inputs_embeds, hidden, kv_features, 0.9f, "model.layers.0.self_attn.k_proj");
    auto v = make_lin(inputs_embeds, hidden, kv_features, 1.1f, "model.layers.0.self_attn.v_proj");

    auto to_heads = [](const ov::Output<ov::Node>& x, size_t heads, size_t hdim) {
        auto reshaped = std::make_shared<ov::op::v1::Reshape>(
            x,
            ov::op::v0::Constant::create(
                ov::element::i64, ov::Shape{4}, std::vector<int64_t>{0, 0, static_cast<int64_t>(heads), static_cast<int64_t>(hdim)}),
            true);
        return std::make_shared<ov::op::v1::Transpose>(
            reshaped, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 2, 1, 3}));
    };

    auto q_heads = to_heads(q, num_heads, head_dim);
    auto k_heads = to_heads(k, num_kv_heads, head_dim);
    auto v_heads = to_heads(v, num_kv_heads, head_dim);

    // Dynamic batch dim derived from inputs_embeds for ReadValue init broadcast
    auto emb_shape = std::make_shared<ov::op::v3::ShapeOf>(inputs_embeds, ov::element::i64);
    auto batch_dim = std::make_shared<ov::op::v8::Gather>(
        emb_shape,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {0}),
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0}));
    auto kv_init_shape = std::make_shared<ov::op::v0::Concat>(
        ov::OutputVector{
            batch_dim,
            ov::op::v0::Constant::create(
                ov::element::i64, ov::Shape{3}, std::vector<int64_t>{static_cast<int64_t>(num_kv_heads), 0, static_cast<int64_t>(head_dim)}),
        },
        0);

    ov::SinkVector sinks;
    auto make_kv_cache = [&](const ov::Output<ov::Node>& cur_kv, const std::string& var_id) {
        auto var = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{
            ov::PartialShape{-1, static_cast<int64_t>(num_kv_heads), -1, static_cast<int64_t>(head_dim)},
            ov::element::f32,
            var_id});
        auto zero = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {0.0f});
        auto init = std::make_shared<ov::op::v3::Broadcast>(zero, kv_init_shape);
        auto read = std::make_shared<ov::op::v6::ReadValue>(init, var);
        auto gathered = std::make_shared<ov::op::v8::Gather>(
            read, beam_idx, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0}));
        auto cat = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{gathered, cur_kv}, 2);
        sinks.push_back(std::make_shared<ov::op::v6::Assign>(cat, var));
        return cat;
    };

    auto k_cached = make_kv_cache(k_heads, "past_key_values.0.key");
    auto v_cached = make_kv_cache(v_heads, "past_key_values.0.value");

    auto attn_mask_4d = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 1, 1, 1}, {0.0f});
    auto sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(
        q_heads, k_cached, v_cached, attn_mask_4d, true);

    auto attn_trans = std::make_shared<ov::op::v1::Transpose>(
        sdpa, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 2, 1, 3}));
    auto attn_flat = std::make_shared<ov::op::v1::Reshape>(
        attn_trans,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{0, 0, static_cast<int64_t>(q_features)}),
        true);
    auto o_proj = make_lin(attn_flat, q_features, hidden, 0.8f, "model.layers.0.self_attn.o_proj");
    auto after_attn = std::make_shared<ov::op::v1::Add>(inputs_embeds, o_proj);

    // Gated SwiGLU MLP (cleanly TP-sharded across 2 ranks with TPAllReduce)
    auto gate = make_lin(after_attn, hidden, intermediate, 0.7f, "model.layers.0.mlp.gate_proj");
    auto up = make_lin(after_attn, hidden, intermediate, 0.6f, "model.layers.0.mlp.up_proj");
    auto act = std::make_shared<ov::op::v1::Multiply>(std::make_shared<ov::op::v4::Swish>(gate), up);
    auto down = make_lin(act, intermediate, hidden, 0.5f, "model.layers.0.mlp.down_proj");
    auto cur = std::make_shared<ov::op::v1::Add>(after_attn, down);

    auto lm_head = make_lin(cur, hidden, vocab_size, 1.0f, "lm_head");
    auto logits = std::make_shared<ov::op::v0::Result>(lm_head);
    logits->output(0).set_names({"logits"});

    return std::make_shared<ov::Model>(
        ov::ResultVector{logits},
        sinks,
        ov::ParameterVector{inputs_embeds, attention_mask, position_ids, beam_idx},
        "synth_qwen35_vlm_lm");
}

void build_synthetic_tokenizer_files(const std::filesystem::path& bundle_dir) {
    // Load libopenvino_tokenizers.so from standard search paths
    std::shared_ptr<void> tok_so;
    std::vector<std::filesystem::path> candidates;
    if (const char* env_path = std::getenv("OPENVINO_TOKENIZERS_PATH_GENAI"); env_path && env_path[0] != '\0') {
        candidates.emplace_back(env_path);
    }
    candidates.emplace_back("libopenvino_tokenizers.so");
    std::string last_error;
    for (const auto& candidate : candidates) {
        try {
            tok_so = ov::genai::load_shared_object(candidate);
            if (tok_so) {
                break;
            }
        } catch (const std::exception& ex) {
            last_error = ex.what();
        }
    }
    OPENVINO_ASSERT(tok_so != nullptr,
                    "Could not load libopenvino_tokenizers.so",
                    last_error.empty() ? "" : (": " + last_error));

    std::vector<std::string> vocab = {
        "<|endoftext|>",     // 0 (eos)
        "<|im_start|>",      // 1 (bos)
        "<|im_end|>",        // 2
        "<|vision_start|>",  // 3
        "<|vision_end|>",    // 4
        "<|image_pad|>",     // 5
        "<|video_pad|>",     // 6
        "a", "b", "c", "d", "e", "f", "g", "h",
        "i", "j", "k", "l", "m", "n", "o", "p",
        "q", "r", "s", "t", "u", "v", "w", "x",
        " ",
    };
    std::vector<int32_t> types(vocab.size(), 1);
    for (size_t i = 0; i <= 6; ++i) {
        types[i] = 3;  // control / special token
    }

    ov::Tensor type_tensor(ov::element::i32, {types.size()});
    std::memcpy(type_tensor.data(), types.data(), type_tensor.get_byte_size());
    ov::Tensor eos_tensor(ov::element::u32, {});
    eos_tensor.data<uint32_t>()[0] = 0;
    ov::Tensor bos_tensor(ov::element::u32, {});
    bos_tensor.data<uint32_t>()[0] = 1;

    const ov::AnyMap tok_meta = {
        {"model", std::string("gpt2")},
        {"pre", std::string("qwen2")},
        {"tokens", vocab},
        {"token_type", type_tensor},
        {"merges", std::vector<std::string>{}},
        {"eos_token_id", eos_tensor},
        {"bos_token_id", bos_tensor},
    };

    auto [ov_tok, ov_detok, _] = ov::genai::create_tokenizer_from_parameters(tok_so, tok_meta);
    save_ir_model(ov_tok, bundle_dir / "openvino_tokenizer.xml");
    save_ir_model(ov_detok, bundle_dir / "openvino_detokenizer.xml");
}

std::filesystem::path create_synthetic_qwen35_vlm_bundle(const std::filesystem::path& bundle_dir) {
    std::error_code ec;
    std::filesystem::remove_all(bundle_dir, ec);
    std::filesystem::create_directories(bundle_dir);

    constexpr size_t vocab_size = 32;
    constexpr size_t hidden = 64;
    constexpr size_t vision_hidden = 64;
    constexpr size_t num_heads = 4;
    constexpr size_t num_kv_heads = 4;
    constexpr size_t head_dim = 16;
    constexpr size_t intermediate = 128;
    constexpr size_t patch_size = 16;
    constexpr size_t temporal_patch_size = 2;
    constexpr size_t merge_size = 2;
    constexpr size_t patch_dim = 3 * temporal_patch_size * patch_size * patch_size;  // 1536
    constexpr size_t num_pos_embeddings = 16;                                         // 4x4 grid
    constexpr size_t rotary_dim = 16;

    save_ir_model(build_text_embeddings_model(vocab_size, hidden),
                  bundle_dir / "openvino_text_embeddings_model.xml");
    save_ir_model(build_vision_embeddings_model(patch_dim, vision_hidden),
                  bundle_dir / "openvino_vision_embeddings_model.xml");
    save_ir_model(build_vision_pos_model(num_pos_embeddings, vision_hidden),
                  bundle_dir / "openvino_vision_embeddings_pos_model.xml");
    save_ir_model(build_vision_merger_model(vision_hidden, hidden, merge_size, rotary_dim),
                  bundle_dir / "openvino_vision_embeddings_merger_model.xml");
    save_ir_model(build_stateful_vlm_language_model(vocab_size, hidden, num_heads, num_kv_heads, head_dim, intermediate),
                  bundle_dir / "openvino_language_model.xml");
    build_synthetic_tokenizer_files(bundle_dir);

    write_text_file(bundle_dir / "config.json", R"({
  "model_type": "qwen3_5_moe",
  "vocab_size": 32,
  "hidden_size": 64,
  "vision_config": {
    "num_position_embeddings": 16,
    "patch_size": 16,
    "temporal_patch_size": 2,
    "spatial_merge_size": 2,
    "out_hidden_size": 64
  }
})");

    write_text_file(bundle_dir / "preprocessor_config.json", R"({
  "patch_size": 16,
  "temporal_patch_size": 2,
  "merge_size": 2,
  "min_pixels": 1024,
  "max_pixels": 4096,
  "image_mean": [0.5, 0.5, 0.5],
  "image_std": [0.5, 0.5, 0.5]
})");

    write_text_file(bundle_dir / "generation_config.json", R"({
  "bos_token_id": 1,
  "eos_token_id": 0,
  "do_sample": false,
  "max_new_tokens": 4
})");

    write_text_file(bundle_dir / "tokenizer_config.json", R"({
  "eos_token": "<|endoftext|>",
  "bos_token": "<|im_start|>",
  "chat_template": "{% for message in messages %}{{ message['content'] }}{% endfor %}"
})");

    return bundle_dir;
}

std::vector<std::string> discover_gpu_devices() {
    ov::Core core;
    std::vector<std::string> gpus;
    for (const auto& dev : core.get_available_devices()) {
        if (dev.rfind("GPU", 0) == 0) {
            gpus.push_back(dev);
        }
    }
    return gpus;
}

}  // namespace

TEST(TestMPSubmodelRoutingGPU, VLMPipelineQwen35MultiGPULiveTextAndImage) {
    const auto gpus = discover_gpu_devices();
    if (gpus.size() < 2) {
        GTEST_SKIP() << "Requires at least 2 GPUs for live MP:GPU.0,GPU.1 execution (found " << gpus.size() << ")";
    }

    const std::string mp_device = "MP:" + gpus[0] + "," + gpus[1];
    const std::filesystem::path bundle_dir = create_synthetic_qwen35_vlm_bundle("/tmp/t09_synth_vlm");

    ov::genai::SchedulerConfig sched_cfg;
    sched_cfg.max_num_batched_tokens = 128;
    sched_cfg.max_num_seqs = 4;
    sched_cfg.num_kv_blocks = 16;
    sched_cfg.dynamic_split_fuse = false;
    sched_cfg.enable_prefix_caching = false;

    const ov::AnyMap pipeline_props = {
        {"MP_PARALLELISM", std::string("TENSOR")},
        {"MP_COMMUNICATION_BACKEND", std::string("L0_P2P")},
        ov::genai::scheduler_config(sched_cfg),
        {ov::device::properties.name(), ov::AnyMap{
            {gpus[0], ov::AnyMap{{"INFERENCE_PRECISION_HINT", std::string("f16")}}},
        }},
        {PER_MODEL_PROPERTIES, ov::AnyMap{
            {"vision_embeddings", ov::AnyMap{{"INFERENCE_PRECISION_HINT", std::string("f32")}}},
        }},
    };

    // Constructing VLMPipeline with scheduler_config enforces ContinuousBatchingAdapter (no silent SDPA fallback).
    // InputsEmbedder (text_embeddings + vision_embeddings + pos + merger) must route to gpus[0] with MP_* stripped,
    // while openvino_language_model compiles on MP:<gpu0>,<gpu1> with real L0_P2P collectives.
    ov::genai::VLMPipeline pipe(bundle_dir, mp_device, pipeline_props);

    ov::genai::GenerationConfig gen_cfg;
    gen_cfg.max_new_tokens = 4;
    gen_cfg.do_sample = false;
    gen_cfg.ignore_eos = true;
    gen_cfg.apply_chat_template = false;

    // 1. Text-only prompt end-to-end
    auto text_res = pipe.generate("abcd", ov::genai::generation_config(gen_cfg));
    ASSERT_FALSE(text_res.texts.empty());
    EXPECT_EQ(text_res.perf_metrics.get_num_generated_tokens(), 4u);

    // 2. Image + text prompt end-to-end (32x32 RGB uint8 -> 2x2 patches -> 1 merged vision token)
    ov::Tensor image(ov::element::u8, {1, 32, 32, 3});
    uint8_t* img_data = image.data<uint8_t>();
    for (size_t i = 0; i < image.get_size(); ++i) {
        img_data[i] = static_cast<uint8_t>((i * 37) % 256);
    }

    auto vlm_res = pipe.generate("ab", ov::genai::image(image), ov::genai::generation_config(gen_cfg));
    ASSERT_FALSE(vlm_res.texts.empty());
    EXPECT_EQ(vlm_res.perf_metrics.get_num_generated_tokens(), 4u);

    std::error_code ec;
    std::filesystem::remove_all(bundle_dir, ec);
}

TEST(TestMPSubmodelRoutingGPU, VLMPipelineQwen35StatefulMultiGPULiveTextAndImage) {
    const auto gpus = discover_gpu_devices();
    if (gpus.size() < 2) {
        GTEST_SKIP() << "Requires at least 2 GPUs for live MP:GPU.0,GPU.1 execution (found " << gpus.size() << ")";
    }

    const std::string mp_device = "MP:" + gpus[0] + "," + gpus[1];
    const std::filesystem::path bundle_dir = create_synthetic_qwen35_vlm_bundle("/tmp/t09_synth_vlm_stateful");

    const ov::AnyMap pipeline_props = {
        {"ATTENTION_BACKEND", std::string("SDPA")},
        {"MP_PARALLELISM", std::string("TENSOR")},
        {"MP_COMMUNICATION_BACKEND", std::string("L0_P2P")},
        {ov::device::properties.name(), ov::AnyMap{
            {gpus[0], ov::AnyMap{{"INFERENCE_PRECISION_HINT", std::string("f16")}}},
        }},
        {PER_MODEL_PROPERTIES, ov::AnyMap{
            {"vision_embeddings", ov::AnyMap{{"INFERENCE_PRECISION_HINT", std::string("f32")}}},
        }},
    };

    ov::genai::VLMPipeline pipe(bundle_dir, mp_device, pipeline_props);

    ov::genai::GenerationConfig gen_cfg;
    gen_cfg.max_new_tokens = 4;
    gen_cfg.do_sample = false;
    gen_cfg.ignore_eos = true;
    gen_cfg.apply_chat_template = false;

    auto text_res = pipe.generate("abcd", ov::genai::generation_config(gen_cfg));
    ASSERT_FALSE(text_res.texts.empty());
    EXPECT_EQ(text_res.perf_metrics.get_num_generated_tokens(), 4u);

    ov::Tensor image(ov::element::u8, {1, 32, 32, 3});
    uint8_t* img_data = image.data<uint8_t>();
    for (size_t i = 0; i < image.get_size(); ++i) {
        img_data[i] = static_cast<uint8_t>((i * 53) % 256);
    }

    auto vlm_res = pipe.generate("ab", ov::genai::image(image), ov::genai::generation_config(gen_cfg));
    ASSERT_FALSE(vlm_res.texts.empty());
    EXPECT_EQ(vlm_res.perf_metrics.get_num_generated_tokens(), 4u);

    std::error_code ec;
    std::filesystem::remove_all(bundle_dir, ec);
}

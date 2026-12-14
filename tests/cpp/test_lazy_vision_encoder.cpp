// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <vector>

#include "openvino/core/model.hpp"
#include "openvino/genai/gguf.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/pass/serialize.hpp"
#include "openvino/runtime/core.hpp"
#include "visual_language/llava/classes.hpp"
#include "visual_language/qwen2vl/classes.hpp"
#include "visual_language/qwen3_vl/classes.hpp"

namespace {

struct ScopedTempDir {
    std::filesystem::path path;

    explicit ScopedTempDir(const std::string& tag) {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = std::filesystem::temp_directory_path() / ("ov_genai_lazy_vision_" + tag + "_" + std::to_string(stamp));
        std::filesystem::create_directories(path);
    }

    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

std::pair<std::string, ov::Tensor> serialize_model(const std::shared_ptr<ov::Model>& model) {
    std::ostringstream xml;
    std::ostringstream bin;
    ov::pass::Serialize(xml, bin).run_on_model(model);
    const std::string weights_data = bin.str();
    ov::Tensor weights(ov::element::u8, ov::Shape{weights_data.size()});
    if (!weights_data.empty()) {
        std::memcpy(weights.data(), weights_data.data(), weights_data.size());
    }
    return {xml.str(), weights};
}

void write_file(const std::filesystem::path& p, const std::string& content) {
    std::ofstream out(p);
    ASSERT_TRUE(out.is_open()) << "Failed to write " << p;
    out << content;
}

std::shared_ptr<ov::Model> make_llava_vision_model() {
    auto pixel_values = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 3, 2, 2});
    pixel_values->set_friendly_name("pixel_values");
    pixel_values->output(0).set_names({"pixel_values"});
    auto out = std::make_shared<ov::op::v0::Convert>(pixel_values, ov::element::f32);
    out->output(0).set_names({"last_hidden_state"});
    return std::make_shared<ov::Model>(ov::OutputVector{out}, ov::ParameterVector{pixel_values});
}

std::shared_ptr<ov::Model> make_qwen_vision_embeddings_model() {
    // Patch embeddings model taking hidden_states [N, 12] -> [N, 8]
    auto hidden_states = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 12});
    hidden_states->set_friendly_name("hidden_states");
    hidden_states->output(0).set_names({"hidden_states"});
    auto scale = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 12}, std::vector<float>(12, 1.0f));
    auto out = std::make_shared<ov::op::v1::Multiply>(hidden_states, scale);
    out->output(0).set_names({"last_hidden_state"});
    return std::make_shared<ov::Model>(ov::OutputVector{out}, ov::ParameterVector{hidden_states});
}

std::shared_ptr<ov::Model> make_qwen_vision_merger_model() {
    auto hidden_states = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 12});
    hidden_states->set_friendly_name("hidden_states");
    hidden_states->output(0).set_names({"hidden_states"});

    auto attention_mask = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, -1});
    attention_mask->set_friendly_name("attention_mask");
    attention_mask->output(0).set_names({"attention_mask"});

    auto rotary_pos_emb = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 8});
    rotary_pos_emb->set_friendly_name("rotary_pos_emb");
    rotary_pos_emb->output(0).set_names({"rotary_pos_emb"});

    auto qkv = std::make_shared<ov::op::v1::Reshape>(
        hidden_states, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {1, 1, -1, 12}), false);
    auto mask4d = std::make_shared<ov::op::v0::Unsqueeze>(
        attention_mask, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {1}));
    auto sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(qkv, qkv, qkv, mask4d, false);
    auto out = std::make_shared<ov::op::v1::Reshape>(
        sdpa, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {-1, 12}), false);
    out->output(0).set_names({"last_hidden_state"});
    return std::make_shared<ov::Model>(
        ov::OutputVector{out},
        ov::ParameterVector{hidden_states, attention_mask, rotary_pos_emb});
}

std::shared_ptr<ov::Model> make_qwen3_vision_pos_model() {
    // Original vision_embeddings_pos signature: input [4, N] i64 -> [4, N, 12] f32
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{4, -1});
    input->set_friendly_name("input");
    input->output(0).set_names({"input"});
    auto as_f32 = std::make_shared<ov::op::v0::Convert>(input, ov::element::f32);
    auto unsqueezed = std::make_shared<ov::op::v0::Unsqueeze>(
        as_f32, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {2}));
    auto zeros = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 1, 12}, std::vector<float>(12, 0.0f));
    auto out = std::make_shared<ov::op::v1::Add>(unsqueezed, zeros);
    out->output(0).set_names({"pos_embeds"});
    return std::make_shared<ov::Model>(ov::OutputVector{out}, ov::ParameterVector{input});
}

std::shared_ptr<ov::Model> make_text_embeddings_model() {
    auto input_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1});
    input_ids->set_friendly_name("input_ids");
    input_ids->output(0).set_names({"input_ids"});
    auto text_embeds = std::make_shared<ov::op::v0::Unsqueeze>(
        std::make_shared<ov::op::v0::Convert>(input_ids, ov::element::f32),
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {2}));
    return std::make_shared<ov::Model>(ov::OutputVector{text_embeds}, ov::ParameterVector{input_ids});
}

ov::genai::Tokenizer make_dummy_tokenizer() {
    std::vector<std::string> vocab{"<unk>",
                                   "<bos>",
                                   "<eos>",
                                   "<pad>",
                                   "<|vision_start|>",
                                   "<|vision_end|>",
                                   "<|image_pad|>",
                                   "<|video_pad|>"};
    std::vector<int32_t> types{2, 3, 3, 3, 3, 3, 3, 3};
    for (int i = 0; i < 256; ++i) {
        char byte[7];
        std::snprintf(byte, sizeof(byte), "<0x%02X>", i);
        vocab.emplace_back(byte);
        types.push_back(6);
    }
    ov::Tensor type_tensor(ov::element::i32, {types.size()});
    std::memcpy(type_tensor.data(), types.data(), type_tensor.get_byte_size());
    ov::Tensor scores(ov::element::f32, {types.size()});
    std::fill_n(scores.data<float>(), scores.get_size(), -1.f);
    const auto id = [](uint32_t value) {
        ov::Tensor tensor(ov::element::u32, {});
        tensor.data<uint32_t>()[0] = value;
        return tensor;
    };
    ov::Tensor no_prefix(ov::element::boolean, {}), no_bos(ov::element::boolean, {});
    no_prefix.data<bool>()[0] = false;
    no_bos.data<bool>()[0] = false;
    return ov::genai::GGUFTokenizer(ov::genai::GGUFTokenizerParameters({
        {"model", std::string("llama")},
        {"tokens", vocab},
        {"token_type", type_tensor},
        {"scores", scores},
        {"unknown_token_id", id(0)},
        {"bos_token_id", id(1)},
        {"eos_token_id", id(2)},
        {"padding_token_id", id(3)},
        {"add_space_prefix", no_prefix},
        {"add_bos_token", no_bos},
    }));
}

class TestInputsEmbedderQwen3VL : public ov::genai::InputsEmbedderQwen3VL {
public:
    using ov::genai::InputsEmbedderQwen3VL::InputsEmbedderQwen3VL;

    bool vision_encoder_compiled() const {
        return m_vision_encoder && m_vision_encoder->is_vision_encoder_compiled();
    }

    ov::Tensor call_rotary_pos_emb(const std::vector<std::array<size_t, 3>>& grids) const {
        return get_rotary_pos_emb(grids);
    }

    ov::Tensor call_interpolated_pos_embeds(const std::vector<std::array<size_t, 3>>& grids) {
        return get_interpolated_pos_embeds(grids);
    }
};

}  // namespace

TEST(LazyVisionEncoder, DirectorySourceDefersBaseVisionEncoderUntilEncode) {
    ScopedTempDir tmp("base_dir");
    ov::save_model(make_llava_vision_model(), (tmp.path / "openvino_vision_embeddings_model.xml").string());
    write_file(tmp.path / "preprocessor_config.json",
               R"({"size": {"shortest_edge": 2}, "crop_size": {"height": 2, "width": 2}, "image_mean": [0.0, 0.0, 0.0], "image_std": [1.0, 1.0, 1.0]})");

    ov::genai::VLMDirectoryModelSource source(tmp.path);
    auto encoder = ov::genai::VisionEncoder::create(source, ov::genai::VLMModelType::LLAVA, "CPU", {});
    EXPECT_FALSE(encoder->is_vision_encoder_compiled());
    EXPECT_EQ(encoder->get_processor_config().crop_size_height, 2u);
    EXPECT_FALSE(encoder->is_vision_encoder_compiled());

    ov::Tensor image(ov::element::u8, {1, 2, 2, 3});
    std::memset(image.data<uint8_t>(), 128, image.get_byte_size());
    auto encoded = encoder->encode(image);
    EXPECT_TRUE(encoder->is_vision_encoder_compiled());
    EXPECT_GT(encoded.resized_source.get_size(), 0u);
}

TEST(LazyVisionEncoder, ModelsMapSourceCompilesBaseVisionEncoderEagerly) {
    ScopedTempDir tmp("base_map");
    write_file(tmp.path / "preprocessor_config.json",
               R"({"size": {"shortest_edge": 2}, "crop_size": {"height": 2, "width": 2}})");

    ov::genai::VisionEncoder::Ptr encoder;
    {
        ov::genai::ModelsMap models;
        models.emplace("vision_embeddings", serialize_model(make_llava_vision_model()));
        ov::genai::VLMModelsMapSource source(models, tmp.path);
        encoder = ov::genai::VisionEncoder::create(source, ov::genai::VLMModelType::LLAVA, "CPU", {});
        EXPECT_TRUE(encoder->is_vision_encoder_compiled());
    }
    // ModelsMap is now destroyed; encoding must still succeed without dangling references.
    ov::Tensor image(ov::element::u8, {1, 2, 2, 3});
    std::memset(image.data<uint8_t>(), 64, image.get_byte_size());
    auto encoded = encoder->encode(image);
    EXPECT_GT(encoded.resized_source.get_size(), 0u);
}

TEST(LazyVisionEncoder, DirectorySourceMissingVisionModelFailsFast) {
    ScopedTempDir tmp("missing");
    write_file(tmp.path / "preprocessor_config.json", R"({})");

    ov::genai::VLMDirectoryModelSource source(tmp.path);
    EXPECT_THROW(
        ov::genai::VisionEncoder::create(source, ov::genai::VLMModelType::LLAVA, "CPU", {}),
        ov::Exception);
}

TEST(LazyVisionEncoder, Qwen3VLDirectorySourceDefersAllThreeVisionSubmodels) {
    ScopedTempDir tmp("qwen3_dir");
    ov::save_model(make_qwen_vision_embeddings_model(), (tmp.path / "openvino_vision_embeddings_model.xml").string());
    ov::save_model(make_qwen_vision_merger_model(), (tmp.path / "openvino_vision_embeddings_merger_model.xml").string());
    ov::save_model(make_qwen3_vision_pos_model(), (tmp.path / "openvino_vision_embeddings_pos_model.xml").string());
    ov::save_model(make_text_embeddings_model(), (tmp.path / "openvino_text_embeddings_model.xml").string());
    write_file(tmp.path / "preprocessor_config.json",
               R"({"patch_size": 2, "temporal_patch_size": 2, "merge_size": 2, "min_pixels": 4, "max_pixels": 64, "image_mean": [0.0, 0.0, 0.0], "image_std": [1.0, 1.0, 1.0]})");

    ov::genai::VLMConfig config;
    config.model_type = ov::genai::VLMModelType::QWEN3_VL;
    config.vision_config_num_position_embeddings = 16;

    ov::genai::VLMDirectoryModelSource source(tmp.path);
    TestInputsEmbedderQwen3VL embedder(config, source, make_dummy_tokenizer(), "CPU", {});

    // None of the three vision submodels should be compiled on construction.
    EXPECT_FALSE(embedder.vision_encoder_compiled());
    EXPECT_FALSE(embedder.is_vision_merger_compiled());
    EXPECT_FALSE(embedder.is_vision_pos_compiled());

    // Calling vision pos embeds compiles only vision_embeddings_pos.
    auto pos = embedder.call_interpolated_pos_embeds({{1, 2, 2}});
    EXPECT_TRUE(embedder.is_vision_pos_compiled());
    EXPECT_FALSE(embedder.is_vision_merger_compiled());
    EXPECT_FALSE(embedder.vision_encoder_compiled());
    EXPECT_EQ(pos.get_shape(), (ov::Shape{4, 12}));

    // Calling rotary pos emb (which queries merger input shape) compiles vision_embeddings_merger.
    auto rope = embedder.call_rotary_pos_emb({{1, 2, 2}});
    EXPECT_TRUE(embedder.is_vision_merger_compiled());
    EXPECT_FALSE(embedder.vision_encoder_compiled());
    EXPECT_EQ(rope.get_shape(), (ov::Shape{4, 8}));
}

TEST(LazyVisionEncoder, Qwen3VLModelsMapSourceCompilesAllThreeSubmodelsEagerly) {
    ScopedTempDir tmp("qwen3_map");
    write_file(tmp.path / "preprocessor_config.json",
               R"({"patch_size": 2, "temporal_patch_size": 2, "merge_size": 2, "min_pixels": 4, "max_pixels": 64, "image_mean": [0.0, 0.0, 0.0], "image_std": [1.0, 1.0, 1.0]})");

    ov::genai::VLMConfig config;
    config.model_type = ov::genai::VLMModelType::QWEN3_VL;
    config.vision_config_num_position_embeddings = 16;

    ov::genai::ModelsMap models;
    models.emplace("vision_embeddings", serialize_model(make_qwen_vision_embeddings_model()));
    models.emplace("vision_embeddings_merger", serialize_model(make_qwen_vision_merger_model()));
    models.emplace("vision_embeddings_pos", serialize_model(make_qwen3_vision_pos_model()));
    models.emplace("text_embeddings", serialize_model(make_text_embeddings_model()));

    ov::genai::VLMModelsMapSource source(models, tmp.path);
    TestInputsEmbedderQwen3VL embedder(config, source, make_dummy_tokenizer(), "CPU", {});
    EXPECT_TRUE(embedder.vision_encoder_compiled());
    EXPECT_TRUE(embedder.is_vision_merger_compiled());
    EXPECT_TRUE(embedder.is_vision_pos_compiled());
}

TEST(LazyVisionEncoder, Qwen3VLDirectorySourceDefersAllThreeVisionSubmodelsOnGPU) {
    ov::Core core;
    const auto devices = core.get_available_devices();
    if (std::find(devices.begin(), devices.end(), "GPU") == devices.end()) {
        GTEST_SKIP() << "GPU device not available";
    }

    ScopedTempDir tmp("qwen3_gpu");
    ov::save_model(make_qwen_vision_embeddings_model(), (tmp.path / "openvino_vision_embeddings_model.xml").string());
    ov::save_model(make_qwen_vision_merger_model(), (tmp.path / "openvino_vision_embeddings_merger_model.xml").string());
    ov::save_model(make_qwen3_vision_pos_model(), (tmp.path / "openvino_vision_embeddings_pos_model.xml").string());
    ov::save_model(make_text_embeddings_model(), (tmp.path / "openvino_text_embeddings_model.xml").string());
    write_file(tmp.path / "preprocessor_config.json",
               R"({"patch_size": 2, "temporal_patch_size": 2, "merge_size": 2, "min_pixels": 4, "max_pixels": 64, "image_mean": [0.0, 0.0, 0.0], "image_std": [1.0, 1.0, 1.0]})");

    ov::genai::VLMConfig config;
    config.model_type = ov::genai::VLMModelType::QWEN3_VL;
    config.vision_config_num_position_embeddings = 16;

    ov::genai::VLMDirectoryModelSource source(tmp.path);
    TestInputsEmbedderQwen3VL embedder(config, source, make_dummy_tokenizer(), "GPU", {});

    EXPECT_FALSE(embedder.vision_encoder_compiled());
    EXPECT_FALSE(embedder.is_vision_merger_compiled());
    EXPECT_FALSE(embedder.is_vision_pos_compiled());

    auto pos = embedder.call_interpolated_pos_embeds({{1, 2, 2}});
    EXPECT_TRUE(embedder.is_vision_pos_compiled());
    EXPECT_FALSE(embedder.is_vision_merger_compiled());
    EXPECT_FALSE(embedder.vision_encoder_compiled());
    EXPECT_EQ(pos.get_shape(), (ov::Shape{4, 12}));

    auto rope = embedder.call_rotary_pos_emb({{1, 2, 2}});
    EXPECT_TRUE(embedder.is_vision_merger_compiled());
    EXPECT_FALSE(embedder.vision_encoder_compiled());
    EXPECT_EQ(rope.get_shape(), (ov::Shape{4, 8}));
}

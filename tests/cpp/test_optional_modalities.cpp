// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "openvino/genai/llm_pipeline.hpp"
#include "pipeline_test_utils.hpp"
#include "visual_language/inputs_embedder.hpp"
#include "visual_language/vision_encoder.hpp"

namespace {

using namespace ov::genai;
using namespace ov::genai::test_utils;
using ModalityFlag = InputsEmbedder::ModalityFlag;
using ModalityFlags = InputsEmbedder::ModalityFlags;

struct OmniModalityCase {
    const char* name;
    ModalityFlags flags;
    bool provide_valid_vision;
    const char* expected_image_error;
    const char* expected_audio_error;
};

class OmniOptionalModalitiesTest : public ::testing::TestWithParam<OmniModalityCase> {};

}  // namespace

TEST(OptionalModalitiesTest, VisionEncoderWithoutModelLoadsConfigAndRejectsEncoding) {
    ScopedTempDir dir;
    write_vlm_configs(dir, "llava");

    VLMDirectoryModelSource source(dir.path());
    auto encoder = VisionEncoder::create_without_model(source);
    ASSERT_NE(encoder, nullptr);
    EXPECT_EQ(encoder->get_processor_config().merge_size, 2u);

    const ov::Tensor dummy_image(ov::element::u8, {1, 14, 14, 3});
    expect_throw_contains([&]() { (void)encoder->encode(dummy_image); },
                          "The pipeline was created for text input only, so the vision encoder is not loaded");
    expect_throw_contains([&]() { (void)encoder->encode_frames({dummy_image}); },
                          "The pipeline was created for text input only, so the vision encoder is not loaded");
}

TEST(OptionalModalitiesTest, ModalityFlagsEnumMaskAlgebra) {
    EXPECT_EQ(ModalityFlags(ModalityFlag::VISION) | ModalityFlag::AUDIO, ModalityFlags(ModalityFlag::ALL));
    EXPECT_EQ((ModalityFlags{ModalityFlag::VISION, ModalityFlag::AUDIO}), ModalityFlags(ModalityFlag::ALL));
    EXPECT_TRUE(ModalityFlags(ModalityFlag::ALL).is_set(ModalityFlag::VISION));
    EXPECT_TRUE(ModalityFlags(ModalityFlag::ALL).is_set(ModalityFlag::AUDIO));
    EXPECT_TRUE(ModalityFlags(ModalityFlag::VISION).is_set(ModalityFlag::VISION));
    EXPECT_FALSE(ModalityFlags(ModalityFlag::VISION).is_set(ModalityFlag::AUDIO));
    EXPECT_FALSE(ModalityFlags(ModalityFlag::AUDIO).is_set(ModalityFlag::VISION));
    EXPECT_TRUE(ModalityFlags(ModalityFlag::AUDIO).is_set(ModalityFlag::AUDIO));
    EXPECT_FALSE(ModalityFlags{}.is_set(ModalityFlag::VISION));
    EXPECT_FALSE(ModalityFlags{}.is_set(ModalityFlag::AUDIO));
}

TEST(OptionalModalitiesTest, NonQwenStaticCastFamilySkipsVisionModelInTextOnlyMode) {
    // internvl_chat static_casts m_vision_encoder in its constructor when vision is loaded;
    // in empty ModalityFlags{} mode m_vision_encoder is nullptr and vision_embeddings is never read.
    ScopedTempDir dir;
    write_vlm_configs(dir, "internvl_chat");

    ModelsMap models_map = {{"text_embeddings", serialize_model(make_text_embeddings_model())}};
    InputsEmbedder embedder(models_map, make_test_tokenizer(), dir.path(), "CPU", ov::AnyMap{}, ModalityFlags{});

    VLMPerfMetrics metrics;
    EXPECT_EQ(embedder.get_inputs_embeds(make_prompt_ids({1, 8, 9}), metrics).get_shape(),
              (ov::Shape{1, 3, kHiddenSize}));
    EXPECT_TRUE(embedder.encode_images({}).empty());

    const ov::Tensor dummy_image(ov::element::u8, {1, 14, 14, 3});
    expect_throw_contains([&]() { (void)embedder.encode_images({dummy_image}); },
                          "The pipeline was created for text input only, so the vision encoder is not loaded");
}

TEST_P(OmniOptionalModalitiesTest, SkipsUnrequestedModalitiesAndValidatesMediaInputs) {
    const auto& tc = GetParam();
    ScopedTempDir dir;
    write_vlm_configs(dir, "gemma4");

    const std::pair<std::string, ov::Tensor> corrupt_pair{"<not-valid-ir/>", ov::Tensor(ov::element::u8, {0})};
    ModelsMap models_map = {
        {"text_embeddings", serialize_model(make_text_embeddings_model())},
        {"vision_embeddings",
         tc.provide_valid_vision ? serialize_model(make_vision_embeddings_model(/*pool_to_two_tokens=*/true))
                                 : corrupt_pair},
    };
    if (!tc.flags.is_set(ModalityFlag::AUDIO)) {
        models_map.emplace("audio_embeddings", corrupt_pair);
    }

    InputsEmbedder embedder(models_map, make_test_tokenizer(), dir.path(), "CPU", ov::AnyMap{}, tc.flags);
    VLMPerfMetrics metrics;
    EXPECT_EQ(embedder.get_inputs_embeds(make_prompt_ids({1, 8}), metrics).get_shape(),
              (ov::Shape{1, 2, kHiddenSize}));

    if (tc.expected_image_error != nullptr) {
        const ov::Tensor dummy_image(ov::element::u8, {1, 14, 14, 3});
        expect_throw_contains([&]() { (void)embedder.encode_images({dummy_image}); }, tc.expected_image_error);
    }
    if (tc.expected_audio_error != nullptr) {
        const ov::Tensor dummy_audio(ov::element::f32, {160});
        expect_throw_contains([&]() { (void)embedder.encode_audios({dummy_audio}); }, tc.expected_audio_error);
    }
}

INSTANTIATE_TEST_SUITE_P(
    AllModalityCombinations,
    OmniOptionalModalitiesTest,
    ::testing::Values(
        OmniModalityCase{"TextOnly",
                         ModalityFlags{},
                         false,
                         "The pipeline was created for text input only, so the vision encoder is not loaded",
                         nullptr},
        OmniModalityCase{"VisionOnly",
                         ModalityFlag::VISION,
                         true,
                         nullptr,
                         "openvino_audio_embeddings_model.xml is not available"},
        OmniModalityCase{"AudioOnly",
                         ModalityFlag::AUDIO,
                         false,
                         "The pipeline was created without vision modality support, so the vision encoder is not loaded",
                         nullptr}),
    [](const ::testing::TestParamInfo<OmniModalityCase>& info) { return info.param.name; });

TEST(OptionalModalitiesTest, LLMPipelineRunsOnDecomposedVLMDirectoryWithoutVisionModelOnDisk) {
    ScopedTempDir dir;
    write_vlm_configs(dir, "llava");

    save_model_to_dir(make_stateful_sdpa_language_model(true), dir.path(), "openvino_language_model");
    save_model_to_dir(make_text_embeddings_model(), dir.path(), "openvino_text_embeddings_model");
    // Deliberately omit openvino_vision_embeddings_model.xml from disk.

    LLMPipeline pipe(
        dir.path(), make_test_tokenizer(), "CPU", ov::AnyMap{ov::genai::scheduler_config(make_tiny_scheduler_config())});

    GenerationConfig cfg;
    cfg.max_new_tokens = 3;
    cfg.do_sample = false;
    cfg.apply_chat_template = false;

    const auto result = pipe.generate(std::vector<std::string>{"a b"}, cfg);
    ASSERT_EQ(result.texts.size(), 1u);
    EXPECT_FALSE(result.texts[0].empty());
}

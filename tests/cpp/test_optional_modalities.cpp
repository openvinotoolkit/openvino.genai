// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "continuous_batching/input_frontend.hpp"
#include "model_resolver.hpp"
#include "openvino/genai/continuous_batching_pipeline.hpp"
#include "openvino/genai/llm_pipeline.hpp"
#include "openvino/genai/visual_language/pipeline.hpp"
#include "openvino/runtime/properties.hpp"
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

TEST(OptionalModalitiesTest, TokenLanguageModelIgnoresUnrelatedTextEmbeddings) {
    ScopedTempDir dir;
    const auto language = make_stateful_sdpa_language_model(false);
    const auto embeddings = make_text_embeddings_model();
    save_model_to_dir(language, dir.path(), "openvino_model");
    save_model_to_dir(embeddings, dir.path(), "openvino_text_embeddings_model");

    const auto tokenizer = make_test_tokenizer();
    const ov::AnyMap sdpa{{"ATTENTION_BACKEND", std::string("SDPA")}};
    EXPECT_NO_THROW(LLMPipeline(dir.path(), tokenizer, "CPU", sdpa));

    const auto preloaded = ModelResolver::resolve_model_with_directory(language, dir.path(), "CPU", {}, tokenizer);
    EXPECT_EQ(preloaded.model_input_type, ModelInputType::TOKENS);

    const ModelsMap models{{"language", serialize_model(language)}, {"text_embeddings", serialize_model(embeddings)}};
    const auto mapped = ModelResolver::resolve_models_map(models, tokenizer, dir.path(), "CPU", {});
    EXPECT_EQ(mapped.model_input_type, ModelInputType::TOKENS);
}

TEST(OptionalModalitiesTest, AliasedLanguageInputUsesItsElementType) {
    const auto tokenizer = make_test_tokenizer();
    for (const bool embeddings : {false, true}) {
        const auto language = make_stateful_sdpa_language_model(embeddings);
        language->input(embeddings ? "inputs_embeds" : "input_ids").set_names({"input_ids", "inputs_embeds"});
        const auto resolved = ModelResolver::resolve_model_with_directory(language, {}, "CPU", {}, tokenizer);
        EXPECT_EQ(resolved.model_input_type, embeddings ? ModelInputType::EMBEDDINGS : ModelInputType::TOKENS);
    }
}

TEST(OptionalModalitiesTest, EmbeddingsInputRequiresTextEmbeddingsOnlyWhenBuildingEmbedder) {
    ScopedTempDir dir;
    const auto language = make_stateful_sdpa_language_model(true);
    save_model_to_dir(language, dir.path(), "openvino_language_model");
    const auto tokenizer = make_test_tokenizer();
    const auto from_dir = ModelResolver::resolve_directory(dir.path(), "CPU", {}, tokenizer);
    EXPECT_EQ(from_dir.model_input_type, ModelInputType::EMBEDDINGS);

    const auto [xml, weights] = serialize_model(language);
    const auto from_string = ModelResolver::resolve_model_str(xml, weights, tokenizer, "CPU", {});
    EXPECT_EQ(from_string.model_input_type, ModelInputType::EMBEDDINGS);
    for (const auto* resolved : {&from_dir, &from_string}) {
        expect_throw_contains([&]() { ModelResolver::build_cb_model_desc(*resolved, make_tiny_scheduler_config()); },
                              "openvino_text_embeddings_model.xml");
    }
}

TEST(OptionalModalitiesTest, VlmDirectoryForwardsRuntimePropertiesUnlessTokenizerPropertiesAreExplicit) {
    ScopedTempDir dir;
    write_vlm_configs(dir);
    save_model_to_dir(make_stateful_sdpa_language_model(true), dir.path(), "openvino_language_model");
    // Only the detokenizer is compiled: its warmup just needs an i64 token-ID input.
    save_model_to_dir(make_text_embeddings_model(), dir.path(), "openvino_detokenizer");
    const ov::AnyMap properties{{"ATTENTION_BACKEND", std::string("SDPA")}, ov::inference_num_threads(-1)};

    EXPECT_NO_THROW(ModelResolver::resolve_directory(dir.path(), "CPU", properties, std::nullopt, ov::AnyMap{}));
    // Invalid thread count must reach the CPU tokenizer before the missing embedding models are read.
    expect_throw_contains([&]() { VLMPipeline pipe(dir.path(), "CPU", properties); }, ov::inference_num_threads.name());
}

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

TEST(OptionalModalitiesTest, Qwen3AsrSkipsAudioEncoderWhenAudioModalityNotRequested) {
    ScopedTempDir dir;
    dir.write_file("config.json",
                   std::string("{\n"
                               "  \"model_type\": \"qwen3_asr\",\n"
                               "  \"thinker_config\": {\"text_config\": {\"hidden_size\": ") +
                       std::to_string(kHiddenSize) +
                       "}}\n"
                       "}\n");
    // Deliberately omit preprocessor_config.json and pass a corrupt audio_encoder entry when AUDIO is disabled.
    const std::pair<std::string, ov::Tensor> corrupt_pair{"<not-valid-ir/>", ov::Tensor(ov::element::u8, {0})};
    const ModelsMap map_with_corrupt_audio = {
        {"text_embeddings", serialize_model(make_text_embeddings_model())},
        {"audio_encoder", corrupt_pair},
    };
    const ModelsMap map_without_audio = {{"text_embeddings", serialize_model(make_text_embeddings_model())}};
    const auto tokenizer = make_test_tokenizer();
    const ov::Tensor dummy_audio(ov::element::f32, {160});

    for (const auto& [flags, expected_err] : {
             std::pair{ModalityFlags{}, "The pipeline was created for text input only, so the audio encoder is not loaded"},
             std::pair{ModalityFlags{ModalityFlag::VISION},
                       "The pipeline was created without audio modality support, so the audio encoder is not loaded"},
         }) {
        InputsEmbedder emb_corrupt(map_with_corrupt_audio, tokenizer, dir.path(), "CPU", ov::AnyMap{}, flags);
        InputsEmbedder emb_missing(map_without_audio, tokenizer, dir.path(), "CPU", ov::AnyMap{}, flags);
        VLMPerfMetrics metrics;
        EXPECT_EQ(emb_corrupt.get_inputs_embeds(make_prompt_ids({1, 8, 9}), metrics).get_shape(),
                  (ov::Shape{1, 3, kHiddenSize}));
        EXPECT_EQ(emb_missing.get_inputs_embeds(make_prompt_ids({1, 8, 9}), metrics).get_shape(),
                  (ov::Shape{1, 3, kHiddenSize}));
        EXPECT_TRUE(emb_missing.encode_audios({}).empty());
        expect_throw_contains([&]() { (void)emb_missing.encode_audios({dummy_audio}); }, expected_err);
    }

    // Repeated text-only prepare_prompt() calls must still invoke encode_audios({}) to reset Qwen3-ASR's cache state.
    auto text_only_embedder = std::make_shared<InputsEmbedder>(
        map_without_audio, tokenizer, dir.path(), "CPU", ov::AnyMap{}, ModalityFlags{});
    EmbeddingsInputFrontend frontend(tokenizer, text_only_embedder);
    GenerationConfig text_cfg;
    text_cfg.apply_chat_template = false;
    VLMPerfMetrics perf_metrics;
    const auto first = frontend.prepare_prompt("a b", {}, {}, {}, {}, text_cfg, perf_metrics);
    const size_t first_cache_size = text_only_embedder->get_cache_state().get_state().size();
    ASSERT_GT(first_cache_size, 0u);
    const auto second = frontend.prepare_prompt("a b", {}, {}, {}, {}, text_cfg, perf_metrics);
    EXPECT_EQ(text_only_embedder->get_cache_state().get_state().size(), first_cache_size);
    EXPECT_EQ(first.inputs.get_shape(), second.inputs.get_shape());
    EXPECT_TRUE(perf_metrics.vlm_raw_metrics.audio_encoding_durations.empty());

    // Requesting AUDIO still fails eagerly at construction when audio_encoder is missing or invalid.
    EXPECT_THROW(InputsEmbedder(map_without_audio, tokenizer, dir.path(), "CPU", ov::AnyMap{}, ModalityFlag::AUDIO),
                 ov::Exception);
}

TEST(OptionalModalitiesTest, LlmAndCbPipelinesPackStridedBatchAndTokenIdTensors) {
    const auto tokenizer = make_test_tokenizer();
    const auto sched = make_tiny_scheduler_config();

    GenerationConfig cfg;
    cfg.max_new_tokens = 3;
    cfg.do_sample = false;
    cfg.ignore_eos = true;

    // Contiguous reference batch: row 0 = {8, 9, 8}, row 1 = {9, 8, 9}
    ov::Tensor ref_batch(ov::element::i64, {2, 3});
    const int64_t ref_vals[6] = {8, 9, 8, 9, 8, 9};
    std::copy_n(ref_vals, 6, ref_batch.data<int64_t>());

    // Non-contiguous strided 2D i32 and i64 batches with both row padding and element stride 2:
    std::vector<int32_t> raw_batch_i32 = {
        8, 77, 9, 77, 8, 77, 55, 55,  // row 0 (stride 8 elements)
        9, 77, 8, 77, 9, 77, 55, 55,  // row 1
    };
    std::vector<int64_t> raw_batch_i64(raw_batch_i32.begin(), raw_batch_i32.end());
    const ov::Tensor strided_batch_i32(ov::element::i32,
                                       ov::Shape{2, 3},
                                       raw_batch_i32.data(),
                                       ov::Strides{8 * sizeof(int32_t), 2 * sizeof(int32_t)});
    const ov::Tensor strided_batch_i64(ov::element::i64,
                                       ov::Shape{2, 3},
                                       raw_batch_i64.data(),
                                       ov::Strides{8 * sizeof(int64_t), 2 * sizeof(int64_t)});
    ASSERT_FALSE(strided_batch_i32.is_continuous());
    ASSERT_FALSE(strided_batch_i64.is_continuous());

    // Non-contiguous strided 1D i32 and [1, 3] i64 single-sequence tensors for {8, 9, 8}:
    const ov::Tensor strided_1d_i32(
        ov::element::i32, ov::Shape{3}, raw_batch_i32.data(), ov::Strides{2 * sizeof(int32_t)});
    const ov::Tensor strided_2d_b1_i64(ov::element::i64,
                                       ov::Shape{1, 3},
                                       raw_batch_i64.data(),
                                       ov::Strides{8 * sizeof(int64_t), 2 * sizeof(int64_t)});
    ASSERT_FALSE(strided_1d_i32.is_continuous());
    ASSERT_FALSE(strided_2d_b1_i64.is_continuous());

    // Non-contiguous TokenizedInputs with mask selecting active positions {8, 9, 8} and {9, 8}:
    std::vector<int64_t> raw_masks = {
        1, 0, 1, 0, 1, 0, 9, 9,
        1, 0, 1, 0, 0, 0, 9, 9,
    };
    const ov::Tensor strided_mask(ov::element::i64,
                                  ov::Shape{2, 3},
                                  raw_masks.data(),
                                  ov::Strides{8 * sizeof(int64_t), 2 * sizeof(int64_t)});
    ASSERT_FALSE(strided_mask.is_continuous());
    ov::Tensor contig_mask(ov::element::i64, {2, 3});
    const int64_t contig_mask_vals[6] = {1, 1, 1, 1, 1, 0};
    std::copy_n(contig_mask_vals, 6, contig_mask.data<int64_t>());

    // 1. Token-ID LLMPipeline + ContinuousBatchingPipeline
    auto [token_xml, token_weights] = serialize_model(make_stateful_sdpa_language_model(false));
    LLMPipeline token_llm(
        token_xml, token_weights, tokenizer, "CPU", ov::AnyMap{ov::genai::scheduler_config(sched)}, cfg);
    const auto expected_tokens = token_llm.generate(ref_batch, cfg).tokens;
    EXPECT_EQ(token_llm.generate(strided_batch_i32, cfg).tokens, expected_tokens);
    EXPECT_EQ(token_llm.generate(strided_batch_i64, cfg).tokens, expected_tokens);
    EXPECT_EQ(token_llm.generate(strided_1d_i32, cfg).tokens, (std::vector<std::vector<int64_t>>{expected_tokens[0]}));
    EXPECT_EQ(token_llm.generate(strided_2d_b1_i64, cfg).tokens,
              (std::vector<std::vector<int64_t>>{expected_tokens[0]}));
    EXPECT_EQ(token_llm.generate(TokenizedInputs{strided_batch_i64, strided_mask}, cfg).tokens,
              token_llm.generate(TokenizedInputs{ref_batch, contig_mask}, cfg).tokens);

    ContinuousBatchingPipeline token_cb(token_xml, token_weights, tokenizer, sched, "CPU", {}, cfg);
    EXPECT_EQ(token_cb.generate({strided_2d_b1_i64}, {cfg})[0].m_generation_ids[0], expected_tokens[0]);

    // 2. Embeddings (VLM) LLMPipeline
    ScopedTempDir vlm_dir;
    write_vlm_configs(vlm_dir, "llava");
    save_model_to_dir(make_stateful_sdpa_language_model(true), vlm_dir.path(), "openvino_language_model");
    save_model_to_dir(make_text_embeddings_model(), vlm_dir.path(), "openvino_text_embeddings_model");
    LLMPipeline vlm_llm(vlm_dir.path(), tokenizer, "CPU", ov::AnyMap{ov::genai::scheduler_config(sched)});
    const auto expected_vlm_tokens = vlm_llm.generate(ref_batch, cfg).tokens;
    EXPECT_EQ(vlm_llm.generate(strided_batch_i32, cfg).tokens, expected_vlm_tokens);
    EXPECT_EQ(vlm_llm.generate(strided_batch_i64, cfg).tokens, expected_vlm_tokens);
    EXPECT_EQ(vlm_llm.generate(strided_1d_i32, cfg).tokens,
              (std::vector<std::vector<int64_t>>{expected_vlm_tokens[0]}));
}

TEST(OptionalModalitiesTest, BidirectionalImageAttentionRejectsIncompatibleSchedulersBeforeEmbeddingCompilation) {
    ScopedTempDir dir;
    write_vlm_configs(dir);
    const auto language = make_stateful_sdpa_language_model(true);
    auto token_types = std::make_shared<ov::opset13::Parameter>(ov::element::i64, ov::PartialShape{-1, -1});
    token_types->output(0).set_names({"token_type_ids"});
    language->add_parameters({token_types});
    // No embedding models: scheduler validation must happen before the second construction phase.
    const ModelsMap models = {{"language", serialize_model(language)}};
    const auto tokenizer = make_test_tokenizer();
    auto scheduler = make_tiny_scheduler_config();
    const auto construct = [&]() {
        VLMPipeline pipe(models, tokenizer, dir.path(), "CPU", ov::AnyMap{ov::genai::scheduler_config(scheduler)});
    };

    scheduler.enable_prefix_caching = true;
    scheduler.dynamic_split_fuse = false;
    expect_throw_contains(construct, "Prefix caching is not supported for VLMs with bidirectional image attention");
    scheduler.enable_prefix_caching = false;
    scheduler.dynamic_split_fuse = true;
    expect_throw_contains(construct, "Chunked prefill is not supported for VLMs with bidirectional image attention");
}

TEST(OptionalModalitiesTest, EmbeddingsPipelinesSupportEchoOnChatHistory) {
    const auto tokenizer = make_test_tokenizer();
    const auto sched = make_tiny_scheduler_config();

    ScopedTempDir vlm_dir;
    write_vlm_configs(vlm_dir, "llava");
    const auto lm = make_stateful_sdpa_language_model(true);
    const auto text_emb = make_text_embeddings_model();
    const auto vision_emb = make_vision_embeddings_model(/*pool_to_two_tokens=*/false);
    save_model_to_dir(lm, vlm_dir.path(), "openvino_language_model");
    save_model_to_dir(text_emb, vlm_dir.path(), "openvino_text_embeddings_model");

    GenerationConfig cfg_no_echo;
    cfg_no_echo.max_new_tokens = 3;
    cfg_no_echo.do_sample = false;
    cfg_no_echo.ignore_eos = true;
    cfg_no_echo.echo = false;

    GenerationConfig cfg_echo = cfg_no_echo;
    cfg_echo.echo = true;

    const ChatHistory history{{{"role", "user"}, {"content", "ab"}}};

    // 1. Embeddings-backed LLMPipeline::generate(ChatHistory, echo=true)
    LLMPipeline llm_pipe(vlm_dir.path(), tokenizer, "CPU", ov::AnyMap{ov::genai::scheduler_config(sched)});
    const auto llm_no_echo = llm_pipe.generate(history, cfg_no_echo);
    const auto llm_echo = llm_pipe.generate(history, cfg_echo);
    ASSERT_EQ(llm_no_echo.texts.size(), 1u);
    ASSERT_EQ(llm_echo.texts.size(), 1u);
    EXPECT_EQ(llm_echo.texts[0], "ab" + llm_no_echo.texts[0]);

    // 2. Mixed [echo=false, echo=true] ChatHistory batch on ContinuousBatchingPipeline
    const ModelsMap models_map = {
        {"language", serialize_model(lm)},
        {"text_embeddings", serialize_model(text_emb)},
        {"vision_embeddings", serialize_model(vision_emb)},
    };
    ContinuousBatchingPipeline cb_pipe(models_map, tokenizer, sched, "CPU", vlm_dir.path());
    const auto cb_res = cb_pipe.generate(std::vector<ChatHistory>{history, history},
                                         std::vector<GenerationConfig>{cfg_no_echo, cfg_echo});
    ASSERT_EQ(cb_res.size(), 2u);
    ASSERT_EQ(cb_res[0].m_generation_ids.size(), 1u);
    ASSERT_EQ(cb_res[1].m_generation_ids.size(), 1u);
    EXPECT_EQ(cb_res[0].m_generation_ids[0], llm_no_echo.texts[0]);
    EXPECT_EQ(cb_res[1].m_generation_ids[0], "ab" + llm_no_echo.texts[0]);

    // 3. VLMPipeline::generate(ChatHistory, echo=true)
    VLMPipeline vlm_pipe(models_map, tokenizer, vlm_dir.path(), "CPU", ov::AnyMap{ov::genai::scheduler_config(sched)});
    const auto vlm_echo = vlm_pipe.generate(history, ov::genai::generation_config(cfg_echo));
    ASSERT_EQ(vlm_echo.texts.size(), 1u);
    EXPECT_EQ(vlm_echo.texts[0], "ab" + llm_no_echo.texts[0]);
}

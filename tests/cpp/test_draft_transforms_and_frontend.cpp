// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

#include "continuous_batching/input_frontend.hpp"
#include "continuous_batching/strategy_factory.hpp"
#include "openvino/pass/sdpa_to_paged_attention.hpp"
#include "pipeline_test_utils.hpp"
#include "sequence_group.hpp"
#include "speculative_decoding/continuous_batching/pipeline_impl.hpp"
#include "speculative_decoding/draft_model_transforms.hpp"
#include "speculative_decoding/speculative_decoding_config.hpp"
#include "utils.hpp"

namespace {

using namespace ov::genai;
using namespace ov::genai::test_utils;

std::unordered_set<const ov::Node*> collect_constants(const std::shared_ptr<ov::Model>& model) {
    std::unordered_set<const ov::Node*> constants;
    for (const auto& node : model->get_ordered_ops()) {
        if (ov::is_type<ov::opset13::Constant>(node)) {
            constants.insert(node.get());
        }
    }
    return constants;
}

std::shared_ptr<ov::Model> make_token_target_model(size_t num_layers = 3) {
    namespace op = ov::opset13;
    auto input_ids = std::make_shared<op::Parameter>(ov::element::i64, ov::PartialShape{-1, -1});
    input_ids->set_friendly_name("input_ids");
    input_ids->output(0).set_names({"input_ids"});

    auto emb_w = op::Constant::create(ov::element::f32, {kVocabSize, kHiddenSize}, make_embedding_table());
    emb_w->set_friendly_name("model.embed_tokens.weight");

    ov::Output<ov::Node> cur =
        std::make_shared<op::Gather>(emb_w, input_ids, op::Constant::create(ov::element::i64, {}, {0}));
    auto eye = op::Constant::create(
        ov::element::f32, {kHiddenSize, kHiddenSize}, std::vector<float>(kHiddenSize * kHiddenSize, 0.125f));
    auto scale = op::Constant::create(ov::element::f32, {}, {1.0f});

    for (size_t layer = 0; layer < num_layers; ++layer) {
        auto resid = std::make_shared<op::Add>(
            cur, std::make_shared<op::MatMul>(std::make_shared<op::Multiply>(cur, scale), eye, false, false));
        resid->set_friendly_name("model.layers." + std::to_string(layer) + "/post_resid");
        cur = resid->output(0);
    }

    auto head_w = op::Constant::create(
        ov::element::f32, {kVocabSize, kHiddenSize}, std::vector<float>(kVocabSize * kHiddenSize, 0.25f));
    head_w->set_friendly_name("lm_head.weight");
    auto logits_mm = std::make_shared<op::MatMul>(cur, head_w, false, true);
    logits_mm->set_friendly_name("lm_head");
    auto logits = std::make_shared<op::Result>(logits_mm);
    logits->output(0).set_names({"logits"});
    logits->set_friendly_name("logits");

    return std::make_shared<ov::Model>(ov::ResultVector{logits}, ov::ParameterVector{input_ids});
}

std::shared_ptr<ov::Model> make_inputs_embeds_draft_model() {
    namespace op = ov::opset13;
    auto inputs_embeds =
        std::make_shared<op::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, static_cast<int64_t>(kHiddenSize)});
    inputs_embeds->set_friendly_name("inputs_embeds");
    inputs_embeds->output(0).set_names({"inputs_embeds"});

    auto hidden_states =
        std::make_shared<op::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, static_cast<int64_t>(kHiddenSize)});
    hidden_states->set_friendly_name("hidden_states");
    hidden_states->output(0).set_names({"hidden_states"});

    auto last_hidden = std::make_shared<op::Result>(std::make_shared<op::Add>(inputs_embeds, hidden_states));
    last_hidden->output(0).set_names({"last_hidden_state"});
    last_hidden->set_friendly_name("last_hidden_state");

    return std::make_shared<ov::Model>(ov::ResultVector{last_hidden},
                                       ov::ParameterVector{inputs_embeds, hidden_states});
}

struct SpeculativeConfigCase {
    const char* name;
    SpeculativeDecodingConfig config;
    TargetHiddenExportMode expected_export;
    DraftHiddenImportMode expected_import;
    DraftStepSchedule expected_schedule;
    DraftPositionMode expected_position;
};

class SpeculativeDecodingConfigTest : public ::testing::TestWithParam<SpeculativeConfigCase> {};

}  // namespace

TEST(DraftModelTransformsTest, ExposeTargetHiddenLayersLastAndMultiLayerModes) {
    using namespace ov::genai::utils::draft;

    auto target_last = make_token_target_model(3);
    TargetHiddenLayerSpec last_spec{.mode = TargetHiddenLayerMode::LAST_OR_ANNOTATED};
    expose_target_hidden_layers(target_last, last_spec);
    EXPECT_EQ(target_last->get_results().size(), 2u);
    EXPECT_EQ(target_last->output("last_hidden_state").get_partial_shape(),
              (ov::PartialShape{-1, -1, static_cast<int64_t>(kHiddenSize)}));
    expose_target_hidden_layers(target_last, last_spec);
    EXPECT_EQ(target_last->get_results().size(), 2u);

    auto target_multi = make_token_target_model(3);
    TargetHiddenLayerSpec multi_spec{
        .mode = TargetHiddenLayerMode::DECODER_LAYERS,
        .layer_ids = {0, 1, 2},
        .concat_friendly_name = "test_hidden_concat",
    };
    expose_target_hidden_layers(target_multi, multi_spec);
    EXPECT_EQ(target_multi->output("last_hidden_state").get_partial_shape(),
              (ov::PartialShape{-1, -1, static_cast<int64_t>(3 * kHiddenSize)}));
}

TEST(DraftModelTransformsTest, AttachDraftTokenEmbeddingsAndLmHeadCloneByValue) {
    using namespace ov::genai::utils::draft;

    auto target = make_token_target_model(2);
    auto draft = make_inputs_embeds_draft_model();

    EXPECT_EQ(attach_draft_token_embeddings(draft, DraftEmbeddingSource::from_target_model(target), 1.5f),
              ModelInputType::TOKENS);
    EXPECT_TRUE(utils::has_input(draft, "input_ids"));
    EXPECT_FALSE(utils::has_input(draft, "inputs_embeds"));

    attach_draft_lm_head(draft, target, /*keep_hidden_state=*/true);
    EXPECT_EQ(draft->get_results().size(), 2u);
    EXPECT_EQ(draft->output("logits").get_partial_shape(),
              (ov::PartialShape{-1, -1, static_cast<int64_t>(kVocabSize)}));

    const auto target_consts = collect_constants(target);
    for (const auto* draft_const : collect_constants(draft)) {
        EXPECT_EQ(target_consts.count(draft_const), 0u);
    }

    auto draft_logits_only = make_inputs_embeds_draft_model();
    attach_draft_lm_head(draft_logits_only, target, /*keep_hidden_state=*/false);
    EXPECT_EQ(draft_logits_only->get_results().size(), 1u);

    // Post-PagedAttention draft models have rank-2 inputs_embeds ({total_tokens, hidden_size});
    // attach_draft_token_embeddings must emit rank-1 input_ids ({total_tokens}) so Gather preserves rank 2.
    namespace op = ov::opset13;
    auto post_pa_embeds =
        std::make_shared<op::Parameter>(ov::element::f32, ov::PartialShape{-1, static_cast<int64_t>(kHiddenSize)});
    post_pa_embeds->set_friendly_name("inputs_embeds");
    post_pa_embeds->output(0).set_names({"inputs_embeds"});
    auto post_pa_hidden =
        std::make_shared<op::Parameter>(ov::element::f32, ov::PartialShape{-1, static_cast<int64_t>(kHiddenSize)});
    post_pa_hidden->set_friendly_name("hidden_states");
    post_pa_hidden->output(0).set_names({"hidden_states"});
    auto post_pa_out = std::make_shared<op::Result>(std::make_shared<op::Add>(post_pa_embeds, post_pa_hidden));
    post_pa_out->output(0).set_names({"last_hidden_state"});
    auto post_pa_draft = std::make_shared<ov::Model>(ov::ResultVector{post_pa_out},
                                                     ov::ParameterVector{post_pa_embeds, post_pa_hidden});

    EXPECT_EQ(attach_draft_token_embeddings(post_pa_draft, DraftEmbeddingSource::from_target_model(target)),
              ModelInputType::TOKENS);
    EXPECT_EQ(post_pa_draft->input("input_ids").get_partial_shape(), (ov::PartialShape{-1}));
    EXPECT_EQ(post_pa_draft->output("last_hidden_state").get_partial_shape(),
              (ov::PartialShape{-1, static_cast<int64_t>(kHiddenSize)}));
}

TEST(DraftModelTransformsTest, BuildTreeKvCompactorProducesValidReorderModel) {
    auto pa_target = make_stateful_sdpa_language_model(false);
    ov::pass::SDPAToPagedAttention(false, false).run_on_model(pa_target);

    auto compactor = utils::draft::build_tree_kv_compactor(pa_target);
    ASSERT_NE(compactor, nullptr);
    for (const auto* input_name : {"key_cache.0", "value_cache.0", "block_indices", "block_update_indices"}) {
        EXPECT_TRUE(utils::has_input(compactor, input_name)) << input_name;
    }
    EXPECT_EQ(compactor->get_results().size(), 1u);
}

TEST_P(SpeculativeDecodingConfigTest, OrthogonalPresetsMatchExpectedModes) {
    const auto& tc = GetParam();
    EXPECT_EQ(tc.config.target_hidden_export, tc.expected_export);
    EXPECT_EQ(tc.config.draft_hidden_import, tc.expected_import);
    EXPECT_EQ(tc.config.draft_step_schedule, tc.expected_schedule);
    EXPECT_EQ(tc.config.draft_position_mode, tc.expected_position);
}

INSTANTIATE_TEST_SUITE_P(
    AllPresets,
    SpeculativeDecodingConfigTest,
    ::testing::Values(
        SpeculativeConfigCase{"Standalone",
                              SpeculativeDecodingConfig::standalone(),
                              TargetHiddenExportMode::NONE,
                              DraftHiddenImportMode::NONE,
                              DraftStepSchedule::AUTOREGRESSIVE_LOOP,
                              DraftPositionMode::TARGET_POSITIONS},
        SpeculativeConfigCase{"Eagle3Main",
                              SpeculativeDecodingConfig::eagle3(true),
                              TargetHiddenExportMode::SCHEDULED_WINDOW_WITH_PROGRESS,
                              DraftHiddenImportMode::NONE,
                              DraftStepSchedule::AUTOREGRESSIVE_LOOP,
                              DraftPositionMode::TARGET_POSITIONS},
        SpeculativeConfigCase{"Eagle3Draft",
                              SpeculativeDecodingConfig::eagle3(false),
                              TargetHiddenExportMode::NONE,
                              DraftHiddenImportMode::STEP_PAIRED_RETAINED_PREFIX,
                              DraftStepSchedule::AUTOREGRESSIVE_LOOP,
                              DraftPositionMode::TARGET_POSITIONS},
        SpeculativeConfigCase{"MtpMain",
                              SpeculativeDecodingConfig::mtp(true),
                              TargetHiddenExportMode::VALIDATION_WINDOW,
                              DraftHiddenImportMode::NONE,
                              DraftStepSchedule::AUTOREGRESSIVE_LOOP,
                              DraftPositionMode::TARGET_POSITIONS},
        SpeculativeConfigCase{"MtpDraft",
                              SpeculativeDecodingConfig::mtp(false),
                              TargetHiddenExportMode::NONE,
                              DraftHiddenImportMode::STEP_PAIRED_LAST_ACCEPTED,
                              DraftStepSchedule::AUTOREGRESSIVE_LOOP,
                              DraftPositionMode::SEQUENTIAL_TEXT_POSITIONS},
        SpeculativeConfigCase{"DFlashTokenDraft",
                              SpeculativeDecodingConfig::dflash(false, /*embeddings_input=*/false),
                              TargetHiddenExportMode::NONE,
                              DraftHiddenImportMode::BLOCK_WINDOW,
                              DraftStepSchedule::SINGLE_PASS_BLOCK_WINDOW,
                              DraftPositionMode::TARGET_POSITIONS},
        SpeculativeConfigCase{"DFlashVlmDraft",
                              SpeculativeDecodingConfig::dflash(false, /*embeddings_input=*/true),
                              TargetHiddenExportMode::NONE,
                              DraftHiddenImportMode::BLOCK_WINDOW,
                              DraftStepSchedule::SINGLE_PASS_BLOCK_WINDOW,
                              DraftPositionMode::SEQUENTIAL_TEXT_POSITIONS}),
    [](const ::testing::TestParamInfo<SpeculativeConfigCase>& info) { return info.param.name; });

TEST(InputFrontendTest, ImagePlaceholdersStayAlignedButAreNotVocabularyTokens) {
    ov::Tensor embeddings(ov::element::f32, {1, 5, kHiddenSize});
    std::fill_n(embeddings.data<float>(), embeddings.get_size(), 0.f);
    const auto ids = make_prompt_ids({8, -1, -1, -2, 9});
    GenerationConfig cfg;
    cfg.max_new_tokens = 5;
    cfg.ignore_eos = true;
    cfg.repetition_penalty = 1.1f;
    cfg.max_ngram_size = 3;
    cfg.num_assistant_tokens = 2;
    const SequenceGroup group(0, embeddings, cfg, std::nullopt, std::nullopt, std::nullopt, ids);
    EXPECT_EQ(group.get_prompt_len(), 5u);
    EXPECT_EQ(group.get_prompt_ids(), (TokenIds{8, -1, -1, -2, 9}));
    EXPECT_EQ(group.get_text_prompt_ids(), (TokenIds{8, 9}));

    // Exercise lookup and the repetition penalty without needing a Phi vision export.
    ScopedTempDir dir;
    write_vlm_configs(dir);
    const ModelsMap models = {{"language", serialize_model(make_stateful_sdpa_language_model(true))},
                              {"text_embeddings", serialize_model(make_text_embeddings_model())}};
    auto resolved =
        ModelResolver::resolve_models_map(models, make_test_tokenizer(), dir.path(), "CPU", {{"prompt_lookup", true}});
    auto pipeline = ContinuousBatchingStrategyFactory::create_from_resolved(
        resolved, make_tiny_scheduler_config(), InputsEmbedder::ModalityFlags{});
    PreparedPrompt prompt;
    prompt.inputs = embeddings;
    prompt.prompt_ids = ids;
    const auto results = pipeline->generate_prepared({prompt}, {cfg}, std::monostate{});
    ASSERT_EQ(results.size(), 1u);
    EXPECT_EQ(results.front().m_status, GenerationStatus::FINISHED);

    GenerationConfig echo_cfg;
    echo_cfg.max_new_tokens = 3;
    echo_cfg.ignore_eos = true;
    echo_cfg.echo = true;
    const SequenceGroup echo_group(1, embeddings, echo_cfg, std::nullopt, std::nullopt, std::nullopt, ids);
    EXPECT_EQ(echo_group.get_prompt_ids(), (TokenIds{8, -1, -1, -2, 9}));
    EXPECT_EQ(echo_group.get_text_prompt_ids(), (TokenIds{8, 9}));
    auto echo_resolved = ModelResolver::resolve_models_map(models, make_test_tokenizer(), dir.path(), "CPU", {});
    auto echo_pipeline = ContinuousBatchingStrategyFactory::create_from_resolved(
        echo_resolved, make_tiny_scheduler_config(), InputsEmbedder::ModalityFlags{});
    const auto echo_results = echo_pipeline->generate_prepared({prompt}, {echo_cfg}, std::monostate{});
    ASSERT_EQ(echo_results.size(), 1u);
    EXPECT_EQ(echo_results.front().m_status, GenerationStatus::FINISHED);
    ASSERT_GE(echo_results.front().m_generation_ids.front().size(), 5u);
    EXPECT_EQ((TokenIds(echo_results.front().m_generation_ids.front().begin(),
                        echo_results.front().m_generation_ids.front().begin() + 5)),
              (TokenIds{8, -1, -1, -2, 9}));
}

TEST(InputFrontendTest, EmbeddingSequencesDefaultToZeroRopeDeltaAndPreserveExplicitOffsets) {
    ov::Tensor embeddings(ov::element::f32, {1, 2, kHiddenSize});
    std::fill_n(embeddings.data<float>(), embeddings.get_size(), 0.f);
    const SequenceGroup plain(0, embeddings, GenerationConfig{});
    const SequenceGroup shifted(1, embeddings, GenerationConfig{}, std::nullopt, std::nullopt, -4);
    EXPECT_EQ(plain.get_sequences().front()->get_rope_delta(), 0);
    EXPECT_EQ(shifted.get_sequences().front()->get_rope_delta(), -4);
}

TEST(InputFrontendTest, TokenAndEmbeddingsFrontendsProduceSelfContainedPreparedPrompts) {
    auto tokenizer = make_test_tokenizer();
    TokenInputFrontend token_frontend(tokenizer);
    EXPECT_EQ(token_frontend.get_input_type(), ModelInputType::TOKENS);

    const ov::Tensor ids = make_prompt_ids({1, 8, 9, 10});
    GenerationConfig cfg;
    cfg.max_new_tokens = 4;
    VLMPerfMetrics metrics;

    PreparedPrompt token_prepared = token_frontend.prepare_token_ids(ids, cfg, metrics);
    EXPECT_EQ(token_prepared.inputs.get_shape(), (ov::Shape{1, 4}));
    ASSERT_TRUE(token_prepared.prompt_ids.has_value());
    EXPECT_EQ(token_prepared.prompt_ids->get_shape(), (ov::Shape{1, 4}));
    EXPECT_FALSE(token_prepared.position_ids.has_value());
    EXPECT_FALSE(token_frontend.get_draft_embedding_source(make_token_target_model(1)).uses_external_embedder());

    ScopedTempDir temp_dir;
    write_vlm_configs(temp_dir, "llava");
    const ModelsMap models_map = {
        {"text_embeddings", serialize_model(make_text_embeddings_model())},
        {"vision_embeddings", serialize_model(make_vision_embeddings_model(/*pool_to_two_tokens=*/true))},
    };
    auto embedder = std::make_shared<InputsEmbedder>(models_map, tokenizer, temp_dir.path(), "CPU", ov::AnyMap{});
    EmbeddingsInputFrontend emb_frontend(tokenizer, embedder);
    EXPECT_EQ(emb_frontend.get_input_type(), ModelInputType::EMBEDDINGS);
    EXPECT_TRUE(emb_frontend.get_draft_embedding_source(nullptr).uses_external_embedder());

    PreparedPrompt emb_prepared = emb_frontend.prepare_token_ids(
        ids,
        cfg,
        metrics,
        PromptPrepareConfig{.capture_prompt_ids = true, .need_text_only_embeds = true, .deep_copy_extra_inputs = true});
    EXPECT_EQ(emb_prepared.inputs.get_shape(), (ov::Shape{1, 4, kHiddenSize}));
    ASSERT_TRUE(emb_prepared.prompt_ids.has_value());
    EXPECT_EQ(emb_prepared.prompt_ids->get_shape(), (ov::Shape{1, 4}));
    ASSERT_TRUE(emb_prepared.position_ids.has_value());
    EXPECT_TRUE(static_cast<bool>(emb_prepared.text_only_embeds));
    EXPECT_EQ(emb_prepared.text_only_embeds.get_shape(), (ov::Shape{1, 4, kHiddenSize}));

    PreparedPrompt emb_prepared_plain = emb_frontend.prepare_prompt(
        "a b",
        {},
        {},
        {},
        {},
        cfg,
        metrics,
        PromptPrepareConfig{.capture_prompt_ids = true, .need_text_only_embeds = false});
    EXPECT_FALSE(static_cast<bool>(emb_prepared_plain.text_only_embeds));
    ASSERT_TRUE(emb_prepared_plain.position_ids.has_value());

    // Strided (non-contiguous) 1D and 2D i64/i32 token tensors must be packed before reading token IDs.
    std::vector<int64_t> interleaved_i64 = {1, 99, 8, 99, 9, 99, 10, 99};
    std::vector<int32_t> interleaved_i32 = {1, 77, 8, 77, 9, 77, 10, 77};
    const ov::Tensor strided_2d_i64(ov::element::i64,
                                    ov::Shape{1, 4},
                                    interleaved_i64.data(),
                                    ov::Strides{8 * sizeof(int64_t), 2 * sizeof(int64_t)});
    const ov::Tensor strided_1d_i32(
        ov::element::i32, ov::Shape{4}, interleaved_i32.data(), ov::Strides{2 * sizeof(int32_t)});
    ASSERT_FALSE(strided_2d_i64.is_continuous());
    ASSERT_FALSE(strided_1d_i32.is_continuous());

    for (const ov::Tensor& strided_ids : {strided_2d_i64, strided_1d_i32}) {
        const ov::Tensor normalized = InputsEmbedder::normalize_token_ids(strided_ids);
        EXPECT_TRUE(normalized.is_continuous());
        EXPECT_EQ(normalized.get_shape(), (ov::Shape{1, 4}));
        const std::vector<int64_t> got_ids(normalized.data<const int64_t>(), normalized.data<const int64_t>() + 4);
        EXPECT_EQ(got_ids, (std::vector<int64_t>{1, 8, 9, 10}));

        PreparedPrompt strided_prepared = emb_frontend.prepare_token_ids(
            strided_ids, cfg, metrics, PromptPrepareConfig{.capture_prompt_ids = true});
        ASSERT_TRUE(strided_prepared.prompt_ids.has_value());
        EXPECT_TRUE(strided_prepared.prompt_ids->is_continuous());
        const std::vector<int64_t> captured_ids(strided_prepared.prompt_ids->data<const int64_t>(),
                                                strided_prepared.prompt_ids->data<const int64_t>() + 4);
        EXPECT_EQ(captured_ids, (std::vector<int64_t>{1, 8, 9, 10}));

        ASSERT_EQ(strided_prepared.inputs.get_size(), emb_prepared.inputs.get_size());
        const float* expected_embeds = emb_prepared.inputs.data<const float>();
        const float* actual_embeds = strided_prepared.inputs.data<const float>();
        for (size_t i = 0; i < emb_prepared.inputs.get_size(); ++i) {
            EXPECT_FLOAT_EQ(actual_embeds[i], expected_embeds[i]);
        }
    }
}

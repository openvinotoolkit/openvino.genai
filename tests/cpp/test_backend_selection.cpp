// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <optional>
#include <string>
#include <vector>

#include "backend_selection.hpp"
#include "openvino/genai/llm_pipeline.hpp"
#include "pipeline_test_utils.hpp"

namespace {

using namespace ov::genai;
using namespace ov::genai::test_utils;

std::shared_ptr<ov::Model> make_dummy_model() {
    auto p = std::make_shared<ov::opset13::Parameter>(ov::element::i64, ov::PartialShape{-1, -1});
    p->set_friendly_name("input_ids");
    p->output(0).set_names({"input_ids"});
    auto r = std::make_shared<ov::opset13::Result>(p);
    return std::make_shared<ov::Model>(ov::ResultVector{r}, ov::ParameterVector{p}, "dummy_lm");
}

ModelDesc make_draft_desc(const std::string& device = "CPU", ov::AnyMap props = {}) {
    ModelDesc d;
    d.model = make_dummy_model();
    d.device = device;
    d.properties = std::move(props);
    return d;
}

enum class DraftKind {
    NONE,
    CPU_PLAIN,
    NPU_PLAIN,
    NPU_DFLASH,
    NPU_EAGLE3,
    CPU_MTP_EAGLE3,
    NPU_MTP_EAGLE3,
};

constexpr AttentionBackendFlag kPaSupported = AttentionBackendFlag::PA_PLATFORM_SUPPORTED;
constexpr AttentionBackendFlag kGemma4Mtp = AttentionBackendFlag::GEMMA4_MTP_PAIR;
constexpr AttentionBackendFlag kRequiresSdpa = AttentionBackendFlag::MODEL_REQUIRES_SDPA;

struct BackendCase {
    std::string name;
    GenAIPipelineType pipeline_type = GenAIPipelineType::LLM;
    ModelInputType model_input_type = ModelInputType::TOKENS;
    std::string device = "CPU";
    std::optional<std::string> attention_backend = std::nullopt;
    bool with_scheduler_config = false;
    DraftKind draft_kind = DraftKind::NONE;
    ov::AnyMap extra_props = {};
    AttentionBackendFlags flags = kPaSupported;
    AttentionBackendType expected_type = AttentionBackendType::STATEFUL;
    std::string expected_error = {};
};

class BackendSelectionTableTest : public ::testing::TestWithParam<BackendCase> {};

TEST_P(BackendSelectionTableTest, SelectsExpectedBackendOrThrows) {
    const BackendCase& tc = GetParam();

    auto run = [&]() -> AttentionBackendSelection {
        ov::AnyMap props = tc.extra_props;
        if (tc.attention_backend.has_value()) {
            props["ATTENTION_BACKEND"] = *tc.attention_backend;
        }
        if (tc.with_scheduler_config) {
            props.insert(ov::genai::scheduler_config(make_tiny_scheduler_config()));
        }
        switch (tc.draft_kind) {
        case DraftKind::NONE:
            break;
        case DraftKind::CPU_PLAIN:
            props[utils::DRAFT_MODEL_ARG_NAME] = ov::Any::make<ModelDesc>(make_draft_desc("CPU"));
            break;
        case DraftKind::NPU_PLAIN:
            props[utils::DRAFT_MODEL_ARG_NAME] = ov::Any::make<ModelDesc>(make_draft_desc("NPU"));
            break;
        case DraftKind::NPU_DFLASH:
            props[utils::DRAFT_MODEL_ARG_NAME] =
                ov::Any::make<ModelDesc>(make_draft_desc("NPU", {{"dflash_mode", true}}));
            break;
        case DraftKind::NPU_EAGLE3:
            props[utils::DRAFT_MODEL_ARG_NAME] =
                ov::Any::make<ModelDesc>(make_draft_desc("NPU", {{"eagle3_mode", true}}));
            break;
        case DraftKind::CPU_MTP_EAGLE3:
        case DraftKind::NPU_MTP_EAGLE3:
            props[utils::DRAFT_MODEL_ARG_NAME] = ov::Any::make<ModelDesc>(
                make_draft_desc(tc.draft_kind == DraftKind::CPU_MTP_EAGLE3 ? "CPU" : "NPU",
                                {{"mtp_mode", true}, {"eagle3_mode", true}}));
            break;
        }
        GenAIProperties genai_properties = ModelResolver::extract_genai_properties(props, tc.device);
        return select_attention_backend(genai_properties,
                                        tc.device,
                                        props,
                                        AttentionBackendSelectionInput{
                                            .pipeline_type = tc.pipeline_type,
                                            .model_input_type = tc.model_input_type,
                                            .flags = tc.flags,
                                        });
    };

    if (!tc.expected_error.empty()) {
        expect_throw_contains([&]() { (void)run(); }, tc.expected_error);
        return;
    }

    const auto selection = run();
    EXPECT_EQ(selection.type, tc.expected_type);
    if (tc.with_scheduler_config) {
        EXPECT_EQ(selection.scheduler_config.max_num_batched_tokens, 64u);
    }
}

std::vector<BackendCase> make_backend_cases() {
    using P = GenAIPipelineType;
    using M = ModelInputType;
    using B = AttentionBackendType;
    const ov::AnyMap npuw_pa_yes{{"NPUW_PA", std::string("YES")}};
    const ov::AnyMap npuw_pa_in_model_props{
        {"MODEL_PROPERTIES", ov::AnyMap{{"language_model", ov::AnyMap{{"NPUW_PA", std::string("YES")}}}}}};
    const ov::AnyMap npuw_pa_but_npuw_off{{"NPUW_PA", std::string("YES")}, {"NPU_USE_NPUW", std::string("NO")}};

    return {
        // --- LLMPipeline on TOKENS ---
        {.name = "LlmTokenDefaultCpuUsesPaWithFallback", .expected_type = B::PAGED_ATTENTION_WITH_FALLBACK},
        {.name = "LlmTokenExplicitPaUsesExplicitPa", .attention_backend = "PA", .expected_type = B::PAGED_ATTENTION_EXPLICIT},
        {.name = "LlmTokenSchedulerConfigUsesExplicitPa", .with_scheduler_config = true, .expected_type = B::PAGED_ATTENTION_EXPLICIT},
        {.name = "LlmTokenPromptLookupUsesExplicitPa", .extra_props = {{"prompt_lookup", true}}, .expected_type = B::PAGED_ATTENTION_EXPLICIT},
        {.name = "LlmTokenSdpaUsesStateful", .attention_backend = "SDPA", .expected_type = B::STATEFUL},
        {.name = "LlmTokenDefaultWithoutPaSupportFallsBackToStateful", .flags = {}, .expected_type = B::STATEFUL},
        {.name = "LlmTokenExplicitPaWithoutPaSupportThrows", .attention_backend = "PA", .flags = {},
         .expected_error = "Continuous batching backend requires PagedAttention"},
        {.name = "LlmTokenDraftWithSdpaAllowsGemma4MtpPair", .attention_backend = "SDPA",
         .draft_kind = DraftKind::CPU_PLAIN, .flags = {kPaSupported, kGemma4Mtp}, .expected_type = B::STATEFUL},
        {.name = "LlmTokenGemma4MtpSdpaRejectsPromptLookup", .attention_backend = "SDPA",
         .draft_kind = DraftKind::CPU_PLAIN, .extra_props = {{"prompt_lookup", true}}, .flags = {kPaSupported, kGemma4Mtp},
         .expected_error = "Speculative decoding and prompt lookup decoding are mutually exclusive"},
        {.name = "LlmTokenGemma4MtpSdpaRejectsMultipleDraftMethods", .attention_backend = "SDPA",
         .draft_kind = DraftKind::CPU_MTP_EAGLE3, .flags = {kPaSupported, kGemma4Mtp},
         .expected_error = "more than one speculative decoding method: mtp_mode eagle3_mode"},
        {.name = "LlmTokenDraftWithSdpaRejectsNonGemma4Pair", .attention_backend = "SDPA",
         .draft_kind = DraftKind::CPU_PLAIN, .expected_error = "only supported for Gemma4 MTP model pairs"},
        {.name = "LlmTokenNpuDefaultUsesStateful", .device = "NPU", .expected_type = B::STATEFUL},
        {.name = "LlmTokenNpuWithNpuwPaTopLevelUsesNpuwPa", .device = "NPU", .extra_props = npuw_pa_yes, .expected_type = B::NPUW_PA},
        {.name = "LlmTokenNpuWithNpuwPaModelPropertiesUsesNpuwPa", .device = "NPU", .extra_props = npuw_pa_in_model_props, .expected_type = B::NPUW_PA},
        {.name = "LlmTokenNpuWithNpuwPaAndNpuwOffThrows", .device = "NPU", .extra_props = npuw_pa_but_npuw_off,
         .expected_error = "NPUW_PA=YES runs on NPUW, but NPU_USE_NPUW is NO"},
        {.name = "LlmTokenNpuWithNpuwPaAndSdpaThrows", .device = "NPU", .attention_backend = "SDPA", .extra_props = npuw_pa_yes,
         .expected_error = "NPUW_PA=YES needs ATTENTION_BACKEND=PA"},
        {.name = "LlmTokenNpuWithNpuwPaAndDraftThrows", .device = "NPU", .draft_kind = DraftKind::CPU_PLAIN, .extra_props = npuw_pa_yes,
         .expected_error = "NPUW_PA=YES does not support speculative decoding"},
        {.name = "LlmTokenNpuWithoutNpuwPaRejectsExplicitPa", .device = "NPU", .attention_backend = "PA",
         .expected_error = "ATTENTION_BACKEND=PA on NPU needs NPUW_PA=YES"},
        {.name = "LlmTokenNpuWithoutNpuwPaRejectsSchedulerConfig", .device = "NPU", .with_scheduler_config = true,
         .expected_error = "scheduler config on NPU needs NPUW_PA=YES"},
        {.name = "LlmTokenCpuMainWithNpuDraftAndExplicitPaKeepsStateful", .attention_backend = "PA",
         .draft_kind = DraftKind::NPU_PLAIN, .expected_type = B::STATEFUL},
        {.name = "LlmTokenCpuMainWithNpuDraftRejectsPromptLookup", .draft_kind = DraftKind::NPU_PLAIN,
         .extra_props = {{"prompt_lookup", true}},
         .expected_error = "Speculative decoding and prompt lookup decoding are mutually exclusive"},
        {.name = "LlmTokenCpuMainWithNpuDraftRejectsMultipleDraftMethods", .draft_kind = DraftKind::NPU_MTP_EAGLE3,
         .expected_error = "more than one speculative decoding method: mtp_mode eagle3_mode"},
        {.name = "LlmTokenCpuMainWithNpuDFlashDraftThrows", .draft_kind = DraftKind::NPU_DFLASH,
         .expected_error = "DFlash speculative decoding requires the Continuous Batching/Paged Attention backend"},
        {.name = "LlmTokenCpuMainWithNpuEagle3DraftSelectsStateful", .draft_kind = DraftKind::NPU_EAGLE3, .expected_type = B::STATEFUL},

        // --- LLMPipeline on EMBEDDINGS (VLM export) ---
        {.name = "LlmEmbeddingsDefaultCpuUsesExplicitPaWithNoStatefulFallback", .model_input_type = M::EMBEDDINGS,
         .expected_type = B::PAGED_ATTENTION_EXPLICIT},
        {.name = "LlmEmbeddingsSdpaIsRejectedExplicitly", .model_input_type = M::EMBEDDINGS, .attention_backend = "SDPA",
         .expected_error = "requires the PagedAttention ('PA') continuous-batching backend"},
        {.name = "LlmEmbeddingsNpuWithoutNpuwPaIsRejectedExplicitly", .model_input_type = M::EMBEDDINGS, .device = "NPU",
         .expected_error = "requires the PagedAttention ('PA') continuous-batching backend"},
        {.name = "LlmEmbeddingsNpuWithNpuwPaUsesNpuwPa", .model_input_type = M::EMBEDDINGS, .device = "NPU",
         .extra_props = npuw_pa_yes, .expected_type = B::NPUW_PA},
        {.name = "LlmEmbeddingsWithoutPaPlatformSupportThrows", .model_input_type = M::EMBEDDINGS, .flags = {},
         .expected_error = "requires PagedAttention operation support"},

        // --- VLMPipeline on EMBEDDINGS ---
        {.name = "VlmDefaultCpuUsesPaWithFallback", .pipeline_type = P::VLM, .model_input_type = M::EMBEDDINGS,
         .expected_type = B::PAGED_ATTENTION_WITH_FALLBACK},
        {.name = "VlmModelRequiresSdpaUsesStatefulByDefault", .pipeline_type = P::VLM, .model_input_type = M::EMBEDDINGS,
         .flags = {kPaSupported, kRequiresSdpa}, .expected_type = B::STATEFUL},
        {.name = "VlmModelRequiresSdpaAllowsExplicitPaOverride", .pipeline_type = P::VLM, .model_input_type = M::EMBEDDINGS,
         .attention_backend = "PA", .flags = {kPaSupported, kRequiresSdpa}, .expected_type = B::PAGED_ATTENTION_EXPLICIT},
        {.name = "VlmSdpaUsesStateful", .pipeline_type = P::VLM, .model_input_type = M::EMBEDDINGS,
         .attention_backend = "SDPA", .expected_type = B::STATEFUL},
        {.name = "VlmNpuUsesStateful", .pipeline_type = P::VLM, .model_input_type = M::EMBEDDINGS,
         .device = "NPU", .expected_type = B::STATEFUL},
        {.name = "VlmNpuRejectsSchedulerConfig", .pipeline_type = P::VLM, .model_input_type = M::EMBEDDINGS,
         .device = "NPU", .with_scheduler_config = true,
         .expected_error = "scheduler_config should be removed for VLMPipeline initialization"},
        {.name = "VlmCpuMainWithNpuDraftUnifiedIsNpuRequestedThrows", .pipeline_type = P::VLM, .model_input_type = M::EMBEDDINGS,
         .draft_kind = DraftKind::NPU_PLAIN, .expected_error = "Speculative decoding on NPU is not supported in VLMPipeline"},
        {.name = "VlmDraftWithSdpaThrowsInsteadOfIgnoringDraft", .pipeline_type = P::VLM, .model_input_type = M::EMBEDDINGS,
         .attention_backend = "SDPA", .draft_kind = DraftKind::CPU_PLAIN,
         .expected_error = "only supported for Gemma4 MTP model pairs"},

        // --- Qwen3-ASR split export ---
        {.name = "Qwen3AsrDefaultCpuUsesPaWithFallback", .pipeline_type = P::QWEN3_ASR, .model_input_type = M::EMBEDDINGS,
         .expected_type = B::PAGED_ATTENTION_WITH_FALLBACK},
        {.name = "Qwen3AsrExplicitPaCpuUsesExplicitPa", .pipeline_type = P::QWEN3_ASR, .model_input_type = M::EMBEDDINGS,
         .attention_backend = "PA", .expected_type = B::PAGED_ATTENTION_EXPLICIT},
        {.name = "Qwen3AsrSdpaCpuUsesStateful", .pipeline_type = P::QWEN3_ASR, .model_input_type = M::EMBEDDINGS,
         .attention_backend = "SDPA", .expected_type = B::STATEFUL},
        {.name = "Qwen3AsrNpuUsesStateful", .pipeline_type = P::QWEN3_ASR, .model_input_type = M::EMBEDDINGS,
         .device = "NPU", .expected_type = B::STATEFUL},
        {.name = "Qwen3AsrNpuRejectsExplicitPa", .pipeline_type = P::QWEN3_ASR, .model_input_type = M::EMBEDDINGS,
         .device = "NPU", .attention_backend = "PA",
         .expected_error = "Qwen3-ASR NPU split export supports only the SDPA attention backend"},
    };
}

INSTANTIATE_TEST_SUITE_P(AllBackendCases,
                         BackendSelectionTableTest,
                         ::testing::ValuesIn(make_backend_cases()),
                         [](const ::testing::TestParamInfo<BackendCase>& info) { return info.param.name; });

TEST(BackendSelectionEndToEndTest, LlmPipelineOnVlmExportRejectsSdpaAtConstruction) {
    ScopedTempDir dir("genai_vlm_sdpa_reject_");

    auto embeds = std::make_shared<ov::opset13::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, 8});
    embeds->set_friendly_name("inputs_embeds");
    embeds->output(0).set_names({"inputs_embeds"});
    auto lm_res = std::make_shared<ov::opset13::Result>(embeds);
    lm_res->output(0).set_names({"logits"});
    auto non_pa_vlm_lm = std::make_shared<ov::Model>(ov::ResultVector{lm_res}, ov::ParameterVector{embeds}, "vlm_lm");

    save_model_to_dir(non_pa_vlm_lm, dir.path(), "openvino_language_model");
    save_model_to_dir(make_text_embeddings_model(), dir.path(), "openvino_text_embeddings_model");
    const auto tok = make_test_tokenizer();

    expect_throw_contains(
        [&]() { LLMPipeline(dir.path(), tok, "CPU", {{"ATTENTION_BACKEND", std::string("SDPA")}}); },
        "requires the PagedAttention ('PA') continuous-batching backend");

    // Default PA on a non-PA-convertible VLM LM propagates the real PA error instead of falling back to StatefulLLMPipeline.
    try {
        LLMPipeline(dir.path(), tok, "CPU");
        FAIL() << "Expected PagedAttention conversion error on dummy non-SDPA VLM LM";
    } catch (const std::exception& ex) {
        EXPECT_EQ(std::string_view(ex.what()).find("input_ids"), std::string_view::npos) << ex.what();
    }
}

}  // namespace

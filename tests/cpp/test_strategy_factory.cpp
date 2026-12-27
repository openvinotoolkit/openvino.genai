// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "continuous_batching/strategy_factory.hpp"
#include "openvino/genai/continuous_batching_pipeline.hpp"
#include "openvino/genai/llm_pipeline.hpp"
#include "openvino/genai/speculative_decoding/perf_metrics.hpp"
#include "pipeline_test_utils.hpp"

namespace {

using namespace ov::genai::test_utils;

enum class UnboundConstructorKind {
    IN_MEMORY_MODEL_STR_TOKENS,
    MODELS_MAP_TOKENS,
    MODELS_MAP_EMBEDDINGS,
};

struct UnboundConstructorCase {
    const char* name;
    UnboundConstructorKind kind;
    bool is_embeddings() const {
        return kind == UnboundConstructorKind::MODELS_MAP_EMBEDDINGS;
    }
};

ov::genai::GenerationConfig make_greedy_config(size_t max_new_tokens = 5) {
    ov::genai::GenerationConfig cfg;
    cfg.max_new_tokens = max_new_tokens;
    cfg.do_sample = false;
    cfg.ignore_eos = true;
    return cfg;
}

ov::genai::ContinuousBatchingPipeline make_unbound_cb_pipeline(UnboundConstructorKind kind,
                                                               const ov::genai::Tokenizer& tokenizer,
                                                               const ov::genai::SchedulerConfig& scheduler_cfg,
                                                               const ScopedTempDir& vlm_config_dir,
                                                               const ov::AnyMap& properties,
                                                               const ov::genai::GenerationConfig& gen_cfg) {
    if (kind == UnboundConstructorKind::IN_MEMORY_MODEL_STR_TOKENS) {
        auto [xml_str, weights] = serialize_model(make_stateful_sdpa_language_model(false));
        return ov::genai::ContinuousBatchingPipeline(
            xml_str, weights, tokenizer, scheduler_cfg, "CPU", properties, gen_cfg);
    }
    if (kind == UnboundConstructorKind::MODELS_MAP_TOKENS) {
        const ov::genai::ModelsMap token_map = {{"language", serialize_model(make_stateful_sdpa_language_model(false))}};
        return ov::genai::ContinuousBatchingPipeline(
            token_map, tokenizer, scheduler_cfg, "CPU", std::nullopt, properties, gen_cfg);
    }
    const ov::genai::ModelsMap vlm_map = {
        {"language", serialize_model(make_stateful_sdpa_language_model(true))},
        {"text_embeddings", serialize_model(make_text_embeddings_model())},
        {"vision_embeddings", serialize_model(make_vision_embeddings_model())},
    };
    return ov::genai::ContinuousBatchingPipeline(
        vlm_map, tokenizer, scheduler_cfg, "CPU", vlm_config_dir.path(), properties, gen_cfg);
}

class UnboundCbConstructorTest : public ::testing::TestWithParam<UnboundConstructorCase> {};

}  // namespace

TEST(StrategyFactoryTest, ExtractsCbPropertiesAndInheritsOnlySamplerThreads) {
    ov::AnyMap properties = {
        {"sampler_num_threads", size_t{3}},
        ov::genai::les_predictor(ov::genai::LESPredictor{}),
        {"prompt_lookup", true},
        {"NUM_STREAMS", 1},
    };

    const ov::genai::StrategyConfig cfg = ov::genai::ContinuousBatchingStrategyFactory::extract_config(properties, {});
    EXPECT_EQ(cfg.strategy, ov::genai::DecodingStrategyType::PROMPT_LOOKUP);
    ASSERT_TRUE(cfg.cb_properties.sampler_num_threads.has_value());
    EXPECT_EQ(*cfg.cb_properties.sampler_num_threads, 3u);
    EXPECT_TRUE(cfg.cb_properties.les_predictor.has_value());

    for (const auto* stripped_key : {"sampler_num_threads", "les_predictor", "prompt_lookup"}) {
        EXPECT_EQ(properties.count(stripped_key), 0u) << stripped_key;
    }
    EXPECT_EQ(properties.count("NUM_STREAMS"), 1u);

    const ov::genai::ContinuousBatchingProperties empty_draft_cb;
    const auto inherited = empty_draft_cb.with_inherited_from(cfg.cb_properties, true);
    EXPECT_EQ(inherited.sampler_num_threads, std::optional<size_t>{3u});
    EXPECT_FALSE(inherited.les_predictor.has_value());

    const auto explicit_draft = empty_draft_cb.with_inherited_from(cfg.cb_properties, false);
    EXPECT_FALSE(explicit_draft.sampler_num_threads.has_value());
    EXPECT_FALSE(explicit_draft.les_predictor.has_value());
}

TEST(StrategyFactoryTest, DevicePredictorOverridesGlobalAndPreservesOtherPluginProperties) {
    const ov::AnyMap cpu{{"les_predictor", ov::genai::LESPredictor{}}, {"NUM_STREAMS", 1}};
    const ov::AnyMap gpu{{"les_predictor", std::string("other-device.safetensors")}};
    ov::AnyMap properties{
        {"les_predictor", std::string("overridden.safetensors")},
        {"DEVICE_PROPERTIES", ov::AnyMap{{"CPU", cpu}, {"GPU", gpu}}},
    };
    const auto config = ov::genai::ModelResolver::extract_genai_properties(properties, "CPU");
    EXPECT_TRUE(config.les_predictor.has_value());
    EXPECT_EQ(properties.count("les_predictor"), 0u);
    const auto devices = properties.at("DEVICE_PROPERTIES").as<ov::AnyMap>();
    const auto remaining_cpu = devices.at("CPU").as<ov::AnyMap>();
    EXPECT_EQ(remaining_cpu.count("les_predictor"), 0u);
    EXPECT_EQ(remaining_cpu.at("NUM_STREAMS").as<int>(), 1);
    EXPECT_EQ(devices.at("GPU").as<ov::AnyMap>().count("les_predictor"), 1u);
}

TEST(StrategyFactoryTest, LanguageOverridesWinBeforeValidatingTargetAndDraftProperties) {
    const ov::AnyMap shadowed{{"les_predictor", std::string("overridden.safetensors")},
                              {"sampler_num_threads", size_t{0}}};
    const ov::AnyMap language{{"les_predictor", ov::genai::LESPredictor{}}, {"sampler_num_threads", size_t{3}}};
    const ov::AnyMap overlays{
        {"DEVICE_PROPERTIES", ov::AnyMap{{"CPU", shadowed}}},
        ov::device::properties("CPU", shadowed),
        {"MODEL_PROPERTIES", ov::AnyMap{{"language_model", language}}},
    };
    auto [xml, weights] = serialize_model(make_stateful_sdpa_language_model(false));
    for (const auto* draft_device : {"CPU", ""}) {
        SCOPED_TRACE(draft_device);
        ov::AnyMap properties = overlays;
        properties.insert(ov::genai::draft_model(xml, weights, make_test_tokenizer(), draft_device, overlays));
        const auto config = ov::genai::ModelResolver::extract_genai_properties(properties, "CPU");
        EXPECT_TRUE(config.les_predictor.has_value());
        EXPECT_EQ(config.sampler_num_threads, 3u);
        EXPECT_TRUE(properties.empty());
        ASSERT_TRUE(config.draft.has_value());
        EXPECT_TRUE(config.draft->cb_properties.les_predictor.has_value());
        EXPECT_EQ(config.draft->cb_properties.sampler_num_threads, 3u);
        EXPECT_TRUE(config.draft->properties.empty());
    }
}

TEST(StrategyFactoryTest, RejectsConflictingStrategyFlagsAndEnforcesNpuTable) {
    const auto draft_ir = make_stateful_sdpa_language_model(false);
    const auto tokenizer = make_test_tokenizer();

    ov::genai::ModelDesc plain_draft(draft_ir, tokenizer, "CPU", {});
    ov::AnyMap conflicting = {{"prompt_lookup", true}, {"draft_model", plain_draft}};
    expect_throw_contains(
        [&]() { ov::genai::ContinuousBatchingStrategyFactory::extract_config(conflicting, {}); },
        "Speculative decoding and prompt lookup decoding are mutually exclusive");

    ov::genai::ModelDesc multi_flag_draft(draft_ir, tokenizer, "CPU", {{"mtp_mode", true}, {"dflash_mode", true}});
    ov::AnyMap multi_props = {{"draft_model", multi_flag_draft}};
    expect_throw_contains(
        [&]() { ov::genai::ContinuousBatchingStrategyFactory::extract_config(multi_props, {}); },
        "more than one speculative decoding method");

    struct NpuDraftCase {
        ov::AnyMap draft_props;
        bool is_npu;
        const char* expected_error;
    };
    const NpuDraftCase npu_cases[] = {
        {{{"dflash_mode", true}}, true, "DFlash speculative decoding requires the Continuous Batching/Paged Attention backend"},
        {{{"dflash_mode", true}}, false, nullptr},
        {{{"mtp_mode", true}}, true, nullptr},
        {{{"eagle3_mode", true}}, true, nullptr},
    };
    for (const auto& tc : npu_cases) {
        ov::genai::ModelDesc draft(draft_ir, tokenizer, tc.is_npu ? "NPU" : "CPU", tc.draft_props);
        ov::AnyMap props = {{"draft_model", draft}};
        if (tc.expected_error != nullptr) {
            expect_throw_contains(
                [&]() { ov::genai::ContinuousBatchingStrategyFactory::reject_unsupported_npu_draft(tc.is_npu, props); },
                tc.expected_error);
        } else {
            EXPECT_NO_THROW(
                ov::genai::ContinuousBatchingStrategyFactory::reject_unsupported_npu_draft(tc.is_npu, props));
        }
    }
}

TEST(StrategyFactoryTest, FlagValidationLeavesMethodOptionsForResolution) {
    using Factory = ov::genai::ContinuousBatchingStrategyFactory;
    ov::genai::GenAIProperties props;
    props.pipeline_strategy_properties = {{"prompt_lookup", false}};
    props.draft.emplace();
    props.draft->model = make_stateful_sdpa_language_model(false);
    props.draft->properties = {{"mtp_mode", true},
                               {"eagle3_mode", false},
                               {"hidden_layers_list", std::vector<int32_t>{1, 2}},
                               {"NUM_STREAMS", 1}};

    EXPECT_EQ(Factory::validate_strategy_flags(props), ov::genai::DecodingStrategyType::MTP);
    EXPECT_EQ(props.draft->properties.size(), 4u);
    const auto config = Factory::resolve_strategy(props, {});
    EXPECT_EQ(config.strategy, ov::genai::DecodingStrategyType::MTP);
    ASSERT_EQ(config.draft.properties.size(), 1u);
    EXPECT_EQ(config.draft.properties.count("NUM_STREAMS"), 1u);

    // An enabled EAGLE3 draft needs layer metadata only when its options are extracted.
    props.draft->properties = {{"mtp_mode", false}, {"eagle3_mode", true}};
    EXPECT_EQ(Factory::validate_strategy_flags(props), ov::genai::DecodingStrategyType::EAGLE3);
    expect_throw_contains([&]() { Factory::resolve_strategy(props, {}); }, "hidden_layers_list");
}

TEST_P(UnboundCbConstructorTest, PlainAndPromptLookupBatchParity) {
    const auto& tc = GetParam();
    const auto tokenizer = make_test_tokenizer();
    const auto scheduler_cfg = make_tiny_scheduler_config();
    const auto gen_cfg = make_greedy_config(5);
    auto pl_gen_cfg = gen_cfg;
    pl_gen_cfg.num_assistant_tokens = 3;
    pl_gen_cfg.max_ngram_size = 2;

    ScopedTempDir config_dir;
    write_vlm_configs(config_dir);

    auto plain_pipe = make_unbound_cb_pipeline(
        tc.kind, tokenizer, scheduler_cfg, config_dir, {{"sampler_num_threads", size_t{2}}}, gen_cfg);
    auto pl_pipe = make_unbound_cb_pipeline(tc.kind,
                                            tokenizer,
                                            scheduler_cfg,
                                            config_dir,
                                            {{"prompt_lookup", true}, {"sampler_num_threads", size_t{2}}},
                                            gen_cfg);
    EXPECT_EQ(pl_pipe.get_config().max_new_tokens, gen_cfg.max_new_tokens);
    EXPECT_EQ(pl_pipe.get_config().ignore_eos, gen_cfg.ignore_eos);
    EXPECT_EQ(pl_pipe.get_config().eos_token_id, tokenizer.get_eos_token_id());

    const std::vector<ov::Tensor> prompts = {make_prompt_ids({8, 9, 8, 9}), make_prompt_ids({8, 9, 8, 9, 8, 9, 8})};
    const auto plain_res = plain_pipe.generate(prompts, {gen_cfg, gen_cfg});
    const auto pl_res = pl_pipe.generate(prompts, {pl_gen_cfg, pl_gen_cfg});
    ASSERT_EQ(plain_res.size(), 2u);
    ASSERT_EQ(pl_res.size(), 2u);
    for (size_t i = 0; i < prompts.size(); ++i) {
        EXPECT_EQ(plain_res[i].m_generation_ids[0].size(), 5u);
        EXPECT_EQ(pl_res[i].m_generation_ids[0], plain_res[i].m_generation_ids[0]);
    }

    if (tc.is_embeddings()) {
        // Verify token-ID embeddings match a reference token-ID LM, and string prompts match Plain vs Prompt Lookup.
        auto ref_token_pipe = make_unbound_cb_pipeline(
            UnboundConstructorKind::MODELS_MAP_TOKENS, tokenizer, scheduler_cfg, config_dir, {}, gen_cfg);
        const auto ref_tok_res = ref_token_pipe.generate(prompts, {gen_cfg, gen_cfg});
        EXPECT_EQ(plain_res[0].m_generation_ids[0], ref_tok_res[0].m_generation_ids[0]);
        EXPECT_EQ(plain_res[1].m_generation_ids[0], ref_tok_res[1].m_generation_ids[0]);

        const std::vector<std::string> text_prompts = {"abab", "abababa"};
        const std::vector<ov::genai::GenerationConfig> plain_cfgs = {gen_cfg, gen_cfg};
        const std::vector<ov::genai::GenerationConfig> pl_cfgs = {pl_gen_cfg, pl_gen_cfg};
        const auto str_plain = plain_pipe.generate(text_prompts, plain_cfgs);
        const auto str_pl = pl_pipe.generate(text_prompts, pl_cfgs);
        ASSERT_EQ(str_plain.size(), 2u);
        ASSERT_EQ(str_pl.size(), 2u);
        EXPECT_EQ(str_pl[0].m_generation_ids, str_plain[0].m_generation_ids);
        EXPECT_EQ(str_pl[1].m_generation_ids, str_plain[1].m_generation_ids);
    }
}

TEST_P(UnboundCbConstructorTest, EnforcesStrategyRequirementsAndRunsTokenMtp) {
    const auto& tc = GetParam();
    const auto tokenizer = make_test_tokenizer();
    const auto scheduler_cfg = make_tiny_scheduler_config();
    const auto gen_cfg = make_greedy_config(5);

    ScopedTempDir config_dir;
    write_vlm_configs(config_dir);

    if (tc.is_embeddings()) {
        auto [draft_xml, draft_weights] = serialize_model(make_stateful_sdpa_language_model(false));
        expect_throw_contains(
            [&]() {
                (void)make_unbound_cb_pipeline(
                    tc.kind,
                    tokenizer,
                    scheduler_cfg,
                    config_dir,
                    {ov::genai::draft_model(draft_xml, draft_weights, tokenizer, "CPU", ov::AnyMap{})},
                    gen_cfg);
            },
            "Speculative decoding is not supported for models with embeddings");
        return;
    }

    auto plain_pipe = make_unbound_cb_pipeline(tc.kind, tokenizer, scheduler_cfg, config_dir, {}, gen_cfg);
    const std::vector<ov::Tensor> prompts = {make_prompt_ids({8, 9, 8, 9}), make_prompt_ids({8, 9, 8, 9, 8, 9, 8})};
    const auto plain_res = plain_pipe.generate(prompts, {gen_cfg, gen_cfg});

    // Token-ID MTP clones target Gather + lm_head onto the MTP draft and runs both generate() and add_request/step().
    auto [mtp_xml, mtp_weights] = serialize_model(make_stateful_sdpa_mtp_draft_model());
    const ov::AnyMap mtp_props = {{"mtp_mode", true}, ov::genai::scheduler_config(scheduler_cfg)};
    auto mtp_gen_cfg = gen_cfg;
    mtp_gen_cfg.num_assistant_tokens = 2;

    auto mtp_pipe = make_unbound_cb_pipeline(
        tc.kind,
        tokenizer,
        scheduler_cfg,
        config_dir,
        {ov::genai::draft_model(mtp_xml, mtp_weights, tokenizer, "CPU", mtp_props)},
        gen_cfg);
    const auto resolved_mtp_cfg = mtp_pipe.get_config();
    EXPECT_EQ(resolved_mtp_cfg.max_new_tokens, gen_cfg.max_new_tokens);
    EXPECT_EQ(resolved_mtp_cfg.ignore_eos, gen_cfg.ignore_eos);
    EXPECT_EQ(resolved_mtp_cfg.eos_token_id, tokenizer.get_eos_token_id());
    ASSERT_TRUE(resolved_mtp_cfg.num_assistant_tokens.has_value());
    EXPECT_GT(*resolved_mtp_cfg.num_assistant_tokens, 0u);
    const auto mtp_res = mtp_pipe.generate(prompts, {mtp_gen_cfg, mtp_gen_cfg});
    ASSERT_EQ(mtp_res.size(), 2u);
    EXPECT_EQ(mtp_res[0].m_generation_ids[0], plain_res[0].m_generation_ids[0]);
    EXPECT_EQ(mtp_res[1].m_generation_ids[0], plain_res[1].m_generation_ids[0]);

    auto sd_metrics = std::dynamic_pointer_cast<ov::genai::SDPerModelsPerfMetrics>(mtp_res[0].extended_perf_metrics);
    ASSERT_NE(sd_metrics, nullptr);
    EXPECT_GT(sd_metrics->get_num_draft_tokens(), 0);

    auto handle = mtp_pipe.add_request(0, std::string("abab"), mtp_gen_cfg);
    while (mtp_pipe.has_non_finished_requests()) {
        mtp_pipe.step();
    }
    EXPECT_EQ(handle->get_status(), ov::genai::GenerationStatus::FINISHED);

    if (tc.kind == UnboundConstructorKind::IN_MEMORY_MODEL_STR_TOKENS) {
        // LLMPipeline's ContinuousBatchingAdapter reads the outer wrapper's get_config(); verify token-frontend MTP
        // preserves resolved generation_config defaults and can generate() without an explicit per-call config.
        auto [main_xml, main_weights] = serialize_model(make_stateful_sdpa_language_model(false));
        ov::genai::GenerationConfig llm_default_cfg;
        llm_default_cfg.max_new_tokens = 4;
        llm_default_cfg.do_sample = true;
        llm_default_cfg.temperature = 0.7f;
        llm_default_cfg.top_k = 4;
        llm_default_cfg.ignore_eos = true;
        llm_default_cfg.apply_chat_template = false;
        ov::genai::LLMPipeline llm_mtp(
            main_xml,
            main_weights,
            tokenizer,
            "CPU",
            {ov::genai::scheduler_config(scheduler_cfg),
             ov::genai::draft_model(mtp_xml, mtp_weights, tokenizer, "CPU", mtp_props)},
            llm_default_cfg);
        const auto llm_cfg = llm_mtp.get_generation_config();
        EXPECT_EQ(llm_cfg.max_new_tokens, 4u);
        EXPECT_TRUE(llm_cfg.do_sample);
        EXPECT_FLOAT_EQ(llm_cfg.temperature, 0.7f);
        EXPECT_EQ(llm_cfg.eos_token_id, tokenizer.get_eos_token_id());
        ASSERT_TRUE(llm_cfg.num_assistant_tokens.has_value());
        EXPECT_GT(*llm_cfg.num_assistant_tokens, 0u);
        const auto llm_out = llm_mtp.generate(std::string("abab"));
        ASSERT_EQ(llm_out.texts.size(), 1u);
    }

    // EAGLE3 without a directory or explicit hidden_layers_list explains what property to set.
    auto [eagle_xml, eagle_weights] = serialize_model(make_stateful_sdpa_language_model(false));
    expect_throw_contains(
        [&]() {
            (void)make_unbound_cb_pipeline(
                tc.kind,
                tokenizer,
                scheduler_cfg,
                config_dir,
                {ov::genai::draft_model(eagle_xml, eagle_weights, tokenizer, "CPU", {{"eagle3_mode", true}})},
                gen_cfg);
        },
        "hidden_layers_list");
}

INSTANTIATE_TEST_SUITE_P(
    AllUnboundConstructors,
    UnboundCbConstructorTest,
    ::testing::Values(
        UnboundConstructorCase{"InMemoryModelStrTokens", UnboundConstructorKind::IN_MEMORY_MODEL_STR_TOKENS},
        UnboundConstructorCase{"ModelsMapTokens", UnboundConstructorKind::MODELS_MAP_TOKENS},
        UnboundConstructorCase{"ModelsMapEmbeddings", UnboundConstructorKind::MODELS_MAP_EMBEDDINGS}),
    [](const ::testing::TestParamInfo<UnboundConstructorCase>& info) { return info.param.name; });

TEST(StrategyFactoryTest, ModelResolverTwoPhaseResolutionOwnsModelsMapAndValidatesBeforeEmbedderBuild) {
    const auto tokenizer = make_test_tokenizer();
    const auto scheduler_cfg = make_tiny_scheduler_config();
    const auto gen_cfg = make_greedy_config(3);

    ScopedTempDir config_dir;
    write_vlm_configs(config_dir);

    ov::genai::ResolvedModel resolved;
    {
        ov::genai::ModelsMap temp_map = {
            {"language", serialize_model(make_stateful_sdpa_language_model(true))},
            {"text_embeddings", serialize_model(make_text_embeddings_model())},
            {"vision_embeddings", serialize_model(make_vision_embeddings_model())},
        };
        const ov::AnyMap user_props = {
            {"ATTENTION_BACKEND", std::string("PA")},
            ov::genai::scheduler_config(scheduler_cfg),
            {"sampler_num_threads", size_t{2}},
            ov::genai::les_predictor(ov::genai::LESPredictor{}),
            {"prompt_lookup", false},
            {"NUM_STREAMS", 1},
        };
        resolved =
            ov::genai::ModelResolver::resolve_models_map(temp_map, tokenizer, config_dir.path(), "CPU", user_props, gen_cfg);
    }

    EXPECT_EQ(resolved.model_input_type, ov::genai::ModelInputType::EMBEDDINGS);
    EXPECT_TRUE(resolved.genai_properties.attention_backend_set_by_user);
    EXPECT_EQ(resolved.genai_properties.attention_backend, "PA");
    EXPECT_TRUE(resolved.genai_properties.explicitly_requires_paged_attention);
    EXPECT_TRUE(resolved.genai_properties.scheduler_config.has_value());
    EXPECT_EQ(resolved.genai_properties.sampler_num_threads, std::optional<size_t>{2u});
    EXPECT_TRUE(resolved.genai_properties.les_predictor.has_value());
    EXPECT_FALSE(resolved.genai_properties.prompt_lookup);

    for (const auto* stripped_key :
         {"ATTENTION_BACKEND", "scheduler_config", "sampler_num_threads", "les_predictor", "prompt_lookup"}) {
        EXPECT_EQ(resolved.plugin_properties.count(stripped_key), 0u) << stripped_key;
    }
    EXPECT_EQ(resolved.plugin_properties.count("NUM_STREAMS"), 1u);
    EXPECT_EQ(resolved.submodel_properties.count("sampler_num_threads"), 0u);

    auto built_pipe = ov::genai::ContinuousBatchingStrategyFactory::build_pipeline(
        resolved, *resolved.genai_properties.scheduler_config);
    ASSERT_NE(built_pipe, nullptr);
    const auto out = built_pipe->generate({make_prompt_ids({8, 9, 8})}, {gen_cfg});
    ASSERT_EQ(out.size(), 1u);
    EXPECT_EQ(out[0].m_generation_ids[0].size(), 3u);

    // Strategy validation runs in Phase 1 before Phase 2 compiles InputsEmbedder (vision_embeddings omitted).
    auto [draft_xml, draft_weights] = serialize_model(make_stateful_sdpa_language_model(false));
    ov::genai::ModelsMap incomplete_vlm_map = {{"language", serialize_model(make_stateful_sdpa_language_model(true))}};
    auto bad_resolved = ov::genai::ModelResolver::resolve_models_map(
        incomplete_vlm_map,
        tokenizer,
        config_dir.path(),
        "CPU",
        {ov::genai::draft_model(draft_xml, draft_weights, tokenizer, "CPU", ov::AnyMap{})},
        gen_cfg);
    expect_throw_contains(
        [&]() { ov::genai::ContinuousBatchingStrategyFactory::create_from_resolved(bad_resolved, scheduler_cfg); },
        "Speculative decoding is not supported for models with embeddings");
}

TEST(StrategyFactoryTest, ContinuousBatchingRejectsSdpaBackendAndStripsNestedSamplerThreads) {
    const auto tokenizer = make_test_tokenizer();
    const auto scheduler_cfg = make_tiny_scheduler_config();
    const auto gen_cfg = make_greedy_config(3);

    auto [xml_str, weights] = serialize_model(make_stateful_sdpa_language_model(false));
    expect_throw_contains(
        [&]() {
            (void)ov::genai::ContinuousBatchingPipeline(
                xml_str,
                weights,
                tokenizer,
                scheduler_cfg,
                "CPU",
                {{"ATTENTION_BACKEND", std::string("SDPA")}},
                gen_cfg);
        },
        "ContinuousBatchingPipeline supports only the 'PA' attention backend");

    const ov::genai::ModelsMap token_map = {{"language", {xml_str, weights}}};
    auto sdpa_resolved = ov::genai::ModelResolver::resolve_models_map(
        token_map, tokenizer, {}, "CPU", {{"ATTENTION_BACKEND", std::string("SDPA")}}, gen_cfg);
    expect_throw_contains(
        [&]() { ov::genai::ContinuousBatchingStrategyFactory::create_from_resolved(sdpa_resolved, scheduler_cfg); },
        "ContinuousBatchingPipeline supports only the 'PA' attention backend");

    ov::AnyMap dp_map_props = {
        {"sampler_num_threads", size_t{1}},
        {ov::device::properties.name(),
         ov::AnyMap{{"CPU", ov::AnyMap{{"sampler_num_threads", size_t{3}}, {"NUM_STREAMS", 1}}}}},
    };
    const auto extracted_dp_map = ov::genai::ModelResolver::extract_genai_properties(dp_map_props, "CPU");
    EXPECT_EQ(extracted_dp_map.sampler_num_threads, std::optional<size_t>{3u});
    const auto cpu_dp = dp_map_props.at(ov::device::properties.name()).as<ov::AnyMap>().at("CPU").as<ov::AnyMap>();
    EXPECT_EQ(cpu_dp.count("sampler_num_threads"), 0u);
    EXPECT_EQ(cpu_dp.count("NUM_STREAMS"), 1u);

    ov::AnyMap all_layers_props = {
        {"sampler_num_threads", size_t{1}},
        ov::device::properties("CPU", ov::AnyMap{{"sampler_num_threads", size_t{2}}, {"NUM_STREAMS", 1}}),
        {"MODEL_PROPERTIES", ov::AnyMap{{"language_model", ov::AnyMap{{"sampler_num_threads", size_t{4}}}}}},
    };
    const auto extracted_all = ov::genai::ModelResolver::extract_genai_properties(all_layers_props, "CPU");
    EXPECT_EQ(extracted_all.sampler_num_threads, std::optional<size_t>{4u});
    EXPECT_EQ(all_layers_props.at("DEVICE_PROPERTIES_CPU").as<ov::AnyMap>().count("sampler_num_threads"), 0u);
    EXPECT_EQ(all_layers_props.count("MODEL_PROPERTIES"), 0u);

    ScopedTempDir config_dir;
    write_vlm_configs(config_dir);
    const ov::genai::ModelsMap vlm_map = {
        {"language", serialize_model(make_stateful_sdpa_language_model(true))},
        {"text_embeddings", serialize_model(make_text_embeddings_model())},
        {"vision_embeddings", serialize_model(make_vision_embeddings_model())},
    };
    const ov::AnyMap nested_sampler_props = {
        {ov::device::properties.name(), ov::AnyMap{{"CPU", ov::AnyMap{{"sampler_num_threads", size_t{1}}}}}},
        ov::device::properties("CPU", ov::AnyMap{{"sampler_num_threads", size_t{2}}}),
        {"MODEL_PROPERTIES", ov::AnyMap{{"language_model", ov::AnyMap{{"sampler_num_threads", size_t{3}}}}}},
    };
    ov::genai::ContinuousBatchingPipeline vlm_cb(
        vlm_map, tokenizer, scheduler_cfg, "CPU", config_dir.path(), nested_sampler_props, gen_cfg);
    const auto out = vlm_cb.generate({make_prompt_ids({8, 9, 8})}, {gen_cfg});
    ASSERT_EQ(out.size(), 1u);
    EXPECT_EQ(out[0].m_generation_ids[0].size(), 3u);

    // Stateful speculative wrappers do not consume les_predictor and must reject it on target or draft.
    auto [draft_xml, draft_weights] = serialize_model(make_stateful_sdpa_language_model(false));
    expect_throw_contains(
        [&]() {
            (void)ov::genai::LLMPipeline(
                xml_str,
                weights,
                tokenizer,
                "CPU",
                {ov::genai::les_predictor(ov::genai::LESPredictor{}),
                 ov::genai::draft_model(draft_xml, draft_weights, tokenizer, "NPU", ov::AnyMap{})},
                gen_cfg);
        },
        "les_predictor is not supported with stateful speculative decoding pipelines");
    expect_throw_contains(
        [&]() {
            (void)ov::genai::LLMPipeline(
                xml_str,
                weights,
                tokenizer,
                "CPU",
                {ov::genai::draft_model(
                    draft_xml,
                    draft_weights,
                    tokenizer,
                    "NPU",
                    ov::AnyMap{ov::genai::les_predictor(ov::genai::LESPredictor{})})},
                gen_cfg);
        },
        "les_predictor is not supported with stateful speculative decoding pipelines");

    // Stripping sampler_num_threads or les_predictor into cb_properties must not flip a draft into inheriting
    // target compile properties when its remaining plugin-property map becomes empty.
    {
        ov::AnyMap empty_draft_props = {
            ov::genai::draft_model(draft_xml, draft_weights, tokenizer, "CPU", ov::AnyMap{}),
        };
        const auto empty_extracted = ov::genai::ModelResolver::extract_genai_properties(empty_draft_props, "CPU");
        ASSERT_TRUE(empty_extracted.draft.has_value());
        EXPECT_TRUE(empty_extracted.draft->properties.empty());
        EXPECT_TRUE(empty_extracted.draft->inherits_main_properties());

        ov::AnyMap explicit_dev_sampler_props = {
            ov::genai::draft_model(
                draft_xml, draft_weights, tokenizer, "CPU", ov::AnyMap{{"sampler_num_threads", size_t{2}}}),
        };
        const auto explicit_extracted =
            ov::genai::ModelResolver::extract_genai_properties(explicit_dev_sampler_props, "CPU");
        ASSERT_TRUE(explicit_extracted.draft.has_value());
        EXPECT_TRUE(explicit_extracted.draft->properties.empty());
        EXPECT_EQ(explicit_extracted.draft->cb_properties.sampler_num_threads, std::optional<size_t>{2u});
        EXPECT_FALSE(explicit_extracted.draft->inherits_main_properties());

        ov::AnyMap inherited_dev_sampler_props = {
            ov::genai::draft_model(
                draft_xml, draft_weights, tokenizer, "", ov::AnyMap{{"sampler_num_threads", size_t{2}}}),
        };
        const auto inherited_extracted =
            ov::genai::ModelResolver::extract_genai_properties(inherited_dev_sampler_props, "CPU");
        ASSERT_TRUE(inherited_extracted.draft.has_value());
        EXPECT_TRUE(inherited_extracted.draft->properties.empty());
        EXPECT_EQ(inherited_extracted.draft->cb_properties.sampler_num_threads, std::optional<size_t>{2u});
        EXPECT_FALSE(inherited_extracted.draft->inherits_main_properties());

        ov::AnyMap les_only_props = {
            ov::genai::draft_model(draft_xml,
                                   draft_weights,
                                   tokenizer,
                                   "CPU",
                                   ov::AnyMap{ov::genai::les_predictor(ov::genai::LESPredictor{})}),
        };
        const auto les_extracted = ov::genai::ModelResolver::extract_genai_properties(les_only_props, "CPU");
        ASSERT_TRUE(les_extracted.draft.has_value());
        EXPECT_TRUE(les_extracted.draft->properties.empty());
        EXPECT_TRUE(les_extracted.draft->cb_properties.les_predictor.has_value());
        EXPECT_FALSE(les_extracted.draft->inherits_main_properties());

        ov::AnyMap mtp_flag_only_props = {
            ov::genai::draft_model(draft_xml, draft_weights, tokenizer, "CPU", ov::AnyMap{{"mtp_mode", true}}),
        };
        auto mtp_extracted = ov::genai::ModelResolver::extract_genai_properties(mtp_flag_only_props, "CPU");
        const auto mtp_strategy_cfg =
            ov::genai::ContinuousBatchingStrategyFactory::resolve_strategy(mtp_extracted, {});
        EXPECT_TRUE(mtp_strategy_cfg.draft.properties.empty());
        EXPECT_TRUE(mtp_strategy_cfg.draft.inherits_main_properties());
    }
}

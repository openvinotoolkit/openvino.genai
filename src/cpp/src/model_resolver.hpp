// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>

#include "model_desc.hpp"
#include "utils.hpp"
#include "visual_language/inputs_embedder.hpp"
#include "visual_language/vlm_model_source.hpp"

namespace ov::genai {

/**
 * @brief GenAI-level properties extracted once from user properties at the pipeline boundary so plugin/sub-model
 * property maps never carry GenAI-internal keys.
 */
struct GenAIProperties {
    std::optional<ModelDesc> draft;
    bool prompt_lookup = false;
    ov::AnyMap pipeline_strategy_properties;
    std::optional<SchedulerConfig> scheduler_config;
    std::string attention_backend = PA_BACKEND;
    bool attention_backend_set_by_user = false;
    bool explicitly_requires_paged_attention = false;
    bool is_npu_requested = false;
    std::optional<size_t> sampler_num_threads;
    std::optional<LESPredictor> les_predictor;

    ContinuousBatchingProperties cb_properties() const {
        return {sampler_num_threads, les_predictor};
    }
};

/**
 * @brief Result of Phase 1 model resolution. Holds the read language model IR, tokenizer, generation config,
 * export-determined ModelInputType, uncompiled VLMModelSource, cleaned property maps, and typed GenAIProperties.
 */
struct ResolvedModel {
    std::shared_ptr<ov::Model> language_model;
    Tokenizer tokenizer;
    GenerationConfig generation_config;
    std::string device;
    std::filesystem::path config_dir;
    bool set_cache_model_path = false;
    ModelInputType model_input_type = ModelInputType::TOKENS;
    std::shared_ptr<const VLMModelSource> vlm_model_source;
    ov::AnyMap plugin_properties;
    ov::AnyMap submodel_properties;
    GenAIProperties genai_properties;
    std::function<std::shared_ptr<ov::Model>()> reread_language_model;
};

/**
 * @brief Two-phase model & property resolver shared by LLMPipeline, VLMPipeline, and ContinuousBatchingPipeline.
 *
 * Phase 1 (resolve_*) reads the language model IR and configs once, records ModelInputType and VLMModelSource without
 * compiling sub-models, and splits GenAIProperties out of the property map.
 * Phase 2 (build_cb_model_desc) compiles InputsEmbedder only after backend and strategy validation succeed.
 */
class ModelResolver {
public:
    ModelResolver() = delete;

    static GenAIProperties extract_genai_properties(ov::AnyMap& properties, const std::string& device = {});

    static ResolvedModel resolve_directory(
        const std::filesystem::path& models_path,
        const std::string& device,
        const ov::AnyMap& user_properties,
        const std::optional<Tokenizer>& tokenizer_override = std::nullopt,
        const std::optional<ov::AnyMap>& tokenizer_properties = std::nullopt,
        bool validate_vlm_roles = true,
        bool require_language_submodel = false);

    static ResolvedModel resolve_model_with_directory(
        const std::shared_ptr<ov::Model>& language_model,
        const std::filesystem::path& models_path,
        const std::string& device,
        const ov::AnyMap& user_properties,
        const std::optional<Tokenizer>& tokenizer_override = std::nullopt,
        const std::optional<ov::AnyMap>& tokenizer_properties = std::nullopt,
        const std::optional<GenerationConfig>& generation_config_override = std::nullopt,
        bool validate_vlm_roles = true);

    static ResolvedModel resolve_model_str(
        const std::string& model_str,
        const ov::Tensor& weights_tensor,
        const Tokenizer& tokenizer,
        const std::string& device,
        const ov::AnyMap& user_properties,
        const GenerationConfig& generation_config = {});

    static ResolvedModel resolve_models_map(
        const ModelsMap& models_map,
        const Tokenizer& tokenizer,
        const std::optional<std::filesystem::path>& embedder_config_dir_path,
        const std::string& device,
        const ov::AnyMap& user_properties,
        const GenerationConfig& generation_config = {},
        const std::shared_ptr<ov::Model>& preloaded_language_model = nullptr);

    static ModelDesc build_cb_model_desc(
        const ResolvedModel& resolved,
        const SchedulerConfig& scheduler_config,
        InputsEmbedder::ModalityFlags requested_modalities = InputsEmbedder::ModalityFlag::ALL);
};

}  // namespace ov::genai

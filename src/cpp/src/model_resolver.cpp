// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "model_resolver.hpp"

#include "continuous_batching/strategy_factory.hpp"
#ifdef ENABLE_GGUF
#    include "gguf_utils/gguf_multimodal.hpp"
#endif
#include "gguf_utils/gguf_tokenizer.hpp"
#include "gguf_utils/gguf_utils.hpp"
#include "les_predictor/les_predictor.hpp"
#include "lora/helper.hpp"
#include "openvino/genai/gguf.hpp"
#include "openvino/runtime/properties.hpp"

namespace ov::genai {

namespace {

void resolve_model_inputs(ResolvedModel& resolved) {
    OPENVINO_ASSERT(resolved.language_model, "Language model must not be null");
    // Replacing the embedding Gather can leave both names on the same parameter.
    // Count physical ports, and use the element type to disambiguate aliases.
    std::optional<ModelInputType> input_type;
    for (const auto& port : resolved.language_model->inputs()) {
        const auto& names = port.get_names();
        const bool ids = names.count("input_ids") != 0;
        const bool embeds = names.count("inputs_embeds") != 0;
        if (!ids && !embeds) {
            continue;
        }
        OPENVINO_ASSERT(!input_type, "Language model has separate 'input_ids' and 'inputs_embeds' inputs");
        input_type = embeds && (!ids || port.get_element_type().is_real()) ? ModelInputType::EMBEDDINGS
                                                                          : ModelInputType::TOKENS;
    }
    OPENVINO_ASSERT(input_type, "Language model must have an 'input_ids' or 'inputs_embeds' input");
    resolved.model_input_type = *input_type;

    // In-memory exports can point back to their submodels when no explicit source was supplied.
    if (resolved.model_input_type == ModelInputType::TOKENS || resolved.vlm_model_source) {
        return;
    }
    const auto& rt_info = resolved.language_model->get_rt_info();
    const auto weights_it = rt_info.find("__weights_path");
    if (weights_it == rt_info.end()) {
        return;
    }
    const std::filesystem::path directory =
        std::filesystem::path(weights_it->second.as<std::string>()).parent_path();
    resolved.vlm_model_source = std::make_shared<VLMDirectoryModelSource>(directory);
    if (resolved.config_dir.empty()) {
        resolved.config_dir = directory;
    }
}

}  // namespace

GenAIProperties ModelResolver::extract_genai_properties(ov::AnyMap& properties, const std::string& device) {
    GenAIProperties genai_props;
    genai_props.is_npu_requested = !device.empty() && utils::is_npu_requested(device, properties);
    genai_props.explicitly_requires_paged_attention =
        utils::explicitly_requires_paged_attention(properties, genai_props.is_npu_requested);

    if (auto backend_it = properties.find("ATTENTION_BACKEND"); backend_it != properties.end()) {
        genai_props.attention_backend = backend_it->second.as<std::string>();
        genai_props.attention_backend_set_by_user = true;
        OPENVINO_ASSERT(genai_props.attention_backend == PA_BACKEND || genai_props.attention_backend == SDPA_BACKEND,
                        "Attention backend must be either '",
                        PA_BACKEND,
                        "' or '",
                        SDPA_BACKEND,
                        "', got '",
                        genai_props.attention_backend,
                        "'");
        properties.erase(backend_it);
    }
    if (genai_props.explicitly_requires_paged_attention) {
        OPENVINO_ASSERT(genai_props.attention_backend == PA_BACKEND,
                        "User properties are conflicting: some of them requires PagedAttention backend, while "
                        "'ATTENTION_BACKEND' is set to 'SDPA'");
    }

    if (auto sched_it = properties.find(ov::genai::scheduler_config.name()); sched_it != properties.end()) {
        SchedulerConfig sched = sched_it->second.as<SchedulerConfig>();
        sched.validate();
        genai_props.scheduler_config = std::move(sched);
        properties.erase(sched_it);
    }

    utils::strip_sampler_num_threads(properties, device, genai_props.sampler_num_threads);
    les::extract_from_properties(properties, genai_props.les_predictor, device);

    for (const StrategyRequirements& req : STRATEGY_REQUIREMENTS) {
        if (req.property_source != StrategyPropertySourceType::PIPELINE_PROPERTY || req.flag_name == nullptr) {
            continue;
        }
        if (auto flag_it = properties.find(req.flag_name); flag_it != properties.end()) {
            const bool enabled = flag_it->second.as<bool>();
            genai_props.pipeline_strategy_properties.emplace(req.flag_name, enabled);
            if (req.strategy == DecodingStrategyType::PROMPT_LOOKUP && enabled) {
                genai_props.prompt_lookup = true;
            }
            properties.erase(flag_it);
        }
    }

    if (properties.find(utils::DRAFT_MODEL_ARG_NAME) != properties.end()) {
        ModelDesc draft = extract_draft_model_from_config(properties);
        const std::string draft_device = draft.device.empty() ? device : draft.device;
        utils::strip_sampler_num_threads(draft.properties, draft_device, draft.cb_properties.sampler_num_threads);
        les::extract_from_properties(draft.properties, draft.cb_properties.les_predictor, draft_device);
        if (draft.model) {
            genai_props.draft = std::move(draft);
        }
    }

    ContinuousBatchingStrategyFactory::reject_unsupported_npu_draft(genai_props.is_npu_requested, genai_props);
    return genai_props;
}

ResolvedModel ModelResolver::resolve_directory(
    const std::filesystem::path& models_path,
    const std::string& device,
    const ov::AnyMap& user_properties,
    const std::optional<Tokenizer>& tokenizer_override,
    const std::optional<ov::AnyMap>& tokenizer_properties,
    bool validate_vlm_roles,
    bool require_language_submodel) {
    ResolvedModel resolved;
    resolved.device = device;
    resolved.config_dir = models_path;
    resolved.set_cache_model_path = true;

    ov::AnyMap working_props = user_properties;
    resolved.genai_properties = extract_genai_properties(working_props, device);
    if (require_language_submodel && is_gguf_model(models_path)) {
#ifdef ENABLE_GGUF
        OPENVINO_ASSERT(device.find("NPU") == std::string::npos,
                        "GGUF VLMPipeline is currently supported on CPU and GPU devices only");
        OPENVINO_ASSERT(!resolved.genai_properties.draft, "draft_model is not supported for GGUF VLMPipeline");
        auto models = read_gguf_multimodal(models_path, working_props);
        resolved.generation_config = models.generation_config();
        resolved.tokenizer = std::move(models.tokenizer);
        // The source owns the projector models and their temporary configs. Fallback needs a fresh language graph.
        resolved.vlm_model_source = std::move(models.source);
        resolved.config_dir = resolved.vlm_model_source->get_config_dir();
        resolved.set_cache_model_path = false;
        resolved.reread_language_model = [source = resolved.vlm_model_source]() {
            return source->read_model("language");
        };
        resolved.language_model = resolved.reread_language_model();
        resolve_model_inputs(resolved);
        resolved.submodel_properties = working_props;
        resolved.plugin_properties = std::move(working_props);
        return resolved;
#else
        OPENVINO_THROW("GGUF support is disabled; rebuild GenAI with ENABLE_GGUF=ON");
#endif
    }
    if (validate_vlm_roles) {
        utils::validate_vlm_model_properties(working_props);
    }

    const auto gguf_properties = gguf_utils::extract_gguf_properties(working_props);
    const bool gguf_frontend_registers_extensions_separately =
        is_gguf_model(models_path) && !gguf_properties.use_legacy_reader();
    const auto frontend_extensions =
        utils::extract_extensions_to_core(working_props, gguf_frontend_registers_extensions_separately);

    auto dir_source = std::make_shared<VLMDirectoryModelSource>(models_path);
    if (require_language_submodel) {
        resolved.language_model =
            dir_source->read_model("language", utils::get_model_properties(working_props, "language_model"));
        resolved.reread_language_model = [dir_source, working_props]() {
            return dir_source->read_model("language", utils::get_model_properties(working_props, "language_model"));
        };
    } else {
        const ov::AnyMap read_props = utils::get_model_properties(working_props, "language_model");
        resolved.language_model = utils::read_model(models_path, read_props, frontend_extensions);
        resolved.reread_language_model = [models_path, working_props, frontend_extensions]() {
            return utils::read_model(
                models_path, utils::get_model_properties(working_props, "language_model"), frontend_extensions);
        };
    }

    if (tokenizer_override.has_value()) {
        resolved.tokenizer = *tokenizer_override;
        utils::apply_chat_template_patcher_from_config_dir(resolved.tokenizer, resolved.config_dir);
    } else {
        const bool tokenizer_from_model = is_gguf_model(models_path) && !gguf_properties.enable_save_ov_model &&
                                          !gguf_properties.use_legacy_reader();
        const ov::AnyMap& tok_props = tokenizer_properties.has_value() ? *tokenizer_properties : working_props;
        resolved.tokenizer =
            tokenizer_from_model
                ? Tokenizer(GGUFTokenizer(GGUFTokenizerParameters(take_gguf_tokenizer_metadata(resolved.language_model)),
                                          tok_props))
                : Tokenizer(models_path, tok_props);
    }
    erase_gguf_tokenizer_metadata(resolved.language_model);

    resolved.generation_config = utils::from_config_json_if_exists(models_path);
    resolved.submodel_properties = working_props;
    resolved.plugin_properties = gguf_utils::extract_gguf_properties(working_props).rest;

    resolved.vlm_model_source = std::move(dir_source);
    resolve_model_inputs(resolved);
    return resolved;
}

ResolvedModel ModelResolver::resolve_model_with_directory(
    const std::shared_ptr<ov::Model>& language_model,
    const std::filesystem::path& models_path,
    const std::string& device,
    const ov::AnyMap& user_properties,
    const std::optional<Tokenizer>& tokenizer_override,
    const std::optional<ov::AnyMap>& tokenizer_properties,
    const std::optional<GenerationConfig>& generation_config_override,
    bool validate_vlm_roles) {
    ResolvedModel resolved;
    resolved.language_model = language_model;
    resolved.device = device;
    resolved.config_dir = models_path;
    resolved.set_cache_model_path = !models_path.empty();

    ov::AnyMap working_props = user_properties;
    resolved.genai_properties = extract_genai_properties(working_props, device);
    if (validate_vlm_roles) {
        utils::validate_vlm_model_properties(working_props);
    }

    if (tokenizer_override.has_value()) {
        resolved.tokenizer = *tokenizer_override;
        utils::apply_chat_template_patcher_from_config_dir(resolved.tokenizer, resolved.config_dir);
    } else {
        const ov::AnyMap empty_props;
        const ov::AnyMap& tok_props = tokenizer_properties.has_value() ? *tokenizer_properties : empty_props;
        resolved.tokenizer = Tokenizer(models_path, tok_props);
    }

    resolved.generation_config = generation_config_override.has_value()
                                     ? *generation_config_override
                                     : (models_path.empty() ? GenerationConfig{}
                                                            : utils::from_config_json_if_exists(models_path));
    resolved.submodel_properties = working_props;
    resolved.plugin_properties = gguf_utils::extract_gguf_properties(working_props).rest;

    if (!models_path.empty()) {
        resolved.vlm_model_source = std::make_shared<VLMDirectoryModelSource>(models_path);
    }
    resolve_model_inputs(resolved);
    return resolved;
}

ResolvedModel ModelResolver::resolve_model_str(
    const std::string& model_str,
    const ov::Tensor& weights_tensor,
    const Tokenizer& tokenizer,
    const std::string& device,
    const ov::AnyMap& user_properties,
    const GenerationConfig& generation_config) {
    ResolvedModel resolved;
    resolved.tokenizer = tokenizer;
    resolved.generation_config = generation_config;
    resolved.device = device;

    ov::AnyMap working_props = user_properties;
    resolved.genai_properties = extract_genai_properties(working_props, device);
    utils::validate_vlm_model_properties(working_props);
    utils::extract_extensions_to_core(working_props);

    resolved.language_model = utils::singleton_core().read_model(model_str, weights_tensor);
    resolved.reread_language_model = [model_str, weights_tensor]() {
        return utils::singleton_core().read_model(model_str, weights_tensor);
    };
    resolved.submodel_properties = working_props;
    resolved.plugin_properties = gguf_utils::extract_gguf_properties(working_props).rest;

    resolve_model_inputs(resolved);
    utils::apply_chat_template_patcher_from_config_dir(resolved.tokenizer, resolved.config_dir);
    return resolved;
}

ResolvedModel ModelResolver::resolve_models_map(
    const ModelsMap& models_map,
    const Tokenizer& tokenizer,
    const std::optional<std::filesystem::path>& embedder_config_dir_path,
    const std::string& device,
    const ov::AnyMap& user_properties,
    const GenerationConfig& generation_config,
    const std::shared_ptr<ov::Model>& preloaded_language_model) {
    ResolvedModel resolved;
    resolved.tokenizer = tokenizer;
    resolved.generation_config = generation_config;
    resolved.device = device;
    if (embedder_config_dir_path.has_value()) {
        resolved.config_dir = *embedder_config_dir_path;
    }

    ov::AnyMap working_props = user_properties;
    resolved.genai_properties = extract_genai_properties(working_props, device);
    utils::validate_vlm_model_properties(working_props);

    if (preloaded_language_model) {
        resolved.language_model = preloaded_language_model;
    } else {
        utils::extract_extensions_to_core(working_props);
        const auto model_pair = utils::get_model_weights_pair(models_map, "language");
        resolved.language_model = utils::singleton_core().read_model(model_pair.first, model_pair.second);
        resolved.reread_language_model = [model_pair]() {
            return utils::singleton_core().read_model(model_pair.first, model_pair.second);
        };
    }

    resolved.submodel_properties = working_props;
    resolved.plugin_properties = gguf_utils::extract_gguf_properties(working_props).rest;

    if (embedder_config_dir_path.has_value()) {
        resolved.vlm_model_source = std::make_shared<VLMModelsMapSource>(models_map, *embedder_config_dir_path);
    }
    resolve_model_inputs(resolved);
    utils::apply_chat_template_patcher_from_config_dir(resolved.tokenizer, resolved.config_dir);
    return resolved;
}

ModelDesc ModelResolver::build_cb_model_desc(
    const ResolvedModel& resolved,
    const SchedulerConfig& scheduler_config,
    InputsEmbedder::ModalityFlags requested_modalities) {
    std::shared_ptr<InputsEmbedder> embedder;
    if (resolved.model_input_type == ModelInputType::EMBEDDINGS) {
        OPENVINO_ASSERT(resolved.vlm_model_source && resolved.vlm_model_source->has_model("text_embeddings"),
                        "Language model with 'inputs_embeds' requires openvino_text_embeddings_model.xml "
                        "or a 'text_embeddings' entry in ModelsMap with an embedder config directory");
        embedder = std::make_shared<InputsEmbedder>(
            *resolved.vlm_model_source,
            resolved.tokenizer,
            resolved.device,
            forward_adapters_to_submodels(resolved.submodel_properties, resolved.generation_config.adapters),
            requested_modalities);
    }

    ov::AnyMap lm_properties = resolved.plugin_properties;
    if (resolved.set_cache_model_path && !resolved.config_dir.empty()) {
        lm_properties[ov::cache_model_path.name()] = resolved.config_dir;
    }

    return ModelDesc(resolved.language_model,
                     resolved.tokenizer,
                     std::move(embedder),
                     resolved.device,
                     lm_properties,
                     scheduler_config,
                     resolved.generation_config,
                     resolved.genai_properties.cb_properties());
}

}  // namespace ov::genai

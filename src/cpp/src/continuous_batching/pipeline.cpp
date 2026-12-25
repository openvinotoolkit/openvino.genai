// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <mutex>
#include <memory>
#include <openvino/runtime/properties.hpp>

#include "openvino/genai/continuous_batching_pipeline.hpp"
#include "openvino/genai/generation_handle.hpp"
#include "openvino/genai/tokenizer.hpp"
#include "continuous_batching/pipeline_impl.hpp"
#include "continuous_batching/generate_properties.hpp"
#include "prompt_lookup/prompt_lookup_impl.hpp"
#include "continuous_batching/timer.hpp"
#include "speculative_decoding/continuous_batching/dflash_strategy.hpp"
#include "speculative_decoding/continuous_batching/eagle3_strategy.hpp"
#include "speculative_decoding/continuous_batching/fast_draft_strategy.hpp"
#include "speculative_decoding/continuous_batching/mtp_strategy.hpp"
#include "speculative_decoding/eagle3_model_transforms.hpp"
#include "speculative_decoding/dflash_model_transforms.hpp"
#include "speculative_decoding/mtp_model_transforms.hpp"
#include "utils.hpp"
#include "gguf_utils/gguf_utils.hpp"
#include "gguf_utils/gguf_tokenizer.hpp"
#include "openvino/genai/gguf.hpp"
#include "model_desc.hpp"
#include "visual_language/inputs_embedder.hpp"
#include "visual_language/multimodal_inputs.hpp"
#include "json_utils.hpp"
#include "lora/helper.hpp"


using namespace ov::genai;

namespace {

bool
extract_prompt_lookup_from_config(ov::AnyMap& config) {
    bool res = false;
    if (config.find(ov::genai::prompt_lookup.name()) != config.end()) {
        res = config.at(ov::genai::prompt_lookup.name()).as<bool>();
        config.erase(ov::genai::prompt_lookup.name());
    }
    return res;
}

float get_load_time(std::chrono::steady_clock::time_point start_time) {
    auto stop_time = std::chrono::steady_clock::now();
    return std::chrono::duration_cast<std::chrono::milliseconds>(stop_time - start_time).count();
}

void assert_supported_add_request_lora_mode(const std::optional<AdapterConfig>& adapters) {
    if (adapters && static_cast<bool>(*adapters)) {
        const auto mode = adapters->get_mode();
        OPENVINO_ASSERT(mode != AdapterConfig::MODE_DYNAMIC && mode != AdapterConfig::MODE_AUTO && mode != AdapterConfig::MODE_STATIC_RANK,
            "MODE_DYNAMIC, MODE_AUTO, and MODE_STATIC_RANK LoRA adapters are not supported in the add_request() + step() flow. "
            "Use MODE_STATIC or MODE_FUSE instead.");
    }
}

// The restriction applies to the public add_request() + step() flow only; generate() applies the adapters itself.
void assert_supported_add_request_lora_modes(const std::optional<AdapterConfig>& pipeline_adapters,
                                             const GenerationConfig& sampling_params) {
    assert_supported_add_request_lora_mode(pipeline_adapters);
    assert_supported_add_request_lora_mode(sampling_params.adapters);
}

struct GGUFMtpParts {
    ModelDesc main;
    ModelDesc draft;
    std::shared_ptr<InputsEmbedder> embedder;
};

// One frontend conversion gives the target, its token embeddings and the MTP draft with shared weights.
GGUFMtpParts load_gguf_mtp_parts(const std::filesystem::path& models_path,
                                 const SchedulerConfig& scheduler_config,
                                 const std::string& device,
                                 const ov::AnyMap& input_properties,
                                 const std::optional<Tokenizer>& tokenizer,
                                 const ov::AnyMap& tokenizer_properties) {
    auto [properties, attention_backend] = utils::extract_attention_backend(input_properties, false);
    OPENVINO_ASSERT(attention_backend == PA_BACKEND,
                    "GGUF MTP requires the paged attention backend (ATTENTION_BACKEND=\"PA\").");
    OPENVINO_ASSERT(!utils::is_npu_requested(device, properties), "GGUF MTP is not supported on NPU.");
    strip_gguf_mtp_request(models_path, properties);
    utils::validate_vlm_model_properties(properties);
    const auto frontend_extensions = utils::extract_extensions_to_core(properties, true);
    const auto gguf_properties = gguf_utils::extract_gguf_properties(properties);
    OPENVINO_ASSERT(!gguf_properties.legacy_reader.value_or(false), "GGUF MTP requires GGUF_READER=\"FRONTEND\".");
    OPENVINO_ASSERT(!gguf_properties.enable_save_ov_model, "Saving a GGUF MTP model is not supported.");
    auto models = gguf_utils::read_gguf_mtp_models(models_path, gguf_properties, frontend_extensions);
    const Tokenizer mtp_tokenizer =
        tokenizer ? *tokenizer
                  : Tokenizer(GGUFTokenizer(GGUFTokenizerParameters(take_gguf_tokenizer_metadata(models.target)),
                                            tokenizer_properties));
    erase_gguf_tokenizer_metadata(models.target);
    auto plugin_config = gguf_properties.rest;
    plugin_config[ov::cache_model_path.name()] = models_path;
    const auto generation_config = utils::from_config_json_or_model(models_path, *models.target);
    auto embedder_config = plugin_config;
    embedder_config.erase("sampler_num_threads");
    auto embedder = std::make_shared<InputsEmbedder>(models.text_embeddings,
                                                     mtp_tokenizer,
                                                     device,
                                                     embedder_config,
                                                     models.ngram_embeddings);
    return {ModelDesc(models.target, mtp_tokenizer, device, plugin_config, scheduler_config, generation_config),
            ModelDesc(models.draft, mtp_tokenizer, device, plugin_config, {}, generation_config),
            std::move(embedder)};
}

} // namespace

ContinuousBatchingPipeline::ContinuousBatchingPipeline( const std::filesystem::path& models_path,
                                                        const SchedulerConfig& scheduler_config,
                                                        const std::string& device,
                                                        const ov::AnyMap& input_properties,
                                                        const ov::AnyMap& tokenizer_properties,
                                                        const ov::AnyMap& vision_encoder_properties) {
    auto start_time = std::chrono::steady_clock::now();
    if (is_gguf_mtp_request(models_path, input_properties)) {
        auto parts = load_gguf_mtp_parts(models_path,
                                         scheduler_config,
                                         device,
                                         input_properties,
                                         std::nullopt,
                                         tokenizer_properties);
        utils::print_scheduler_config_info(scheduler_config);
        m_impl = std::make_shared<MtpDecodingImpl>(parts.main, parts.draft, parts.embedder);
        m_impl->m_load_time_ms = get_load_time(start_time);
        return;
    }
    const auto properties = resolve_draft_model_request(models_path, device, input_properties);
    auto properties_without_draft_model = properties;
    auto draft_model_descr = ov::genai::extract_draft_model_from_config(properties_without_draft_model);
    auto is_prompt_lookup_enabled = extract_prompt_lookup_from_config(properties_without_draft_model);
    auto dflash_rt_info = utils::dflash::extract_dflash_info_from_config(draft_model_descr.properties);
    auto eagle_rt_info = utils::eagle3::extract_eagle3_info_from_config(draft_model_descr.properties, models_path);
    auto mtp_rt_info = utils::mtp::extract_mtp_info_from_config(draft_model_descr.properties);

    utils::validate_vlm_model_properties(properties_without_draft_model);

    const bool gguf_frontend_registers_extensions_separately =
        is_gguf_model(models_path) &&
        !gguf_utils::extract_gguf_properties(properties_without_draft_model).use_legacy_reader();
    const auto frontend_extensions =
        utils::extract_extensions_to_core(properties_without_draft_model, gguf_frontend_registers_extensions_separately);
    auto model = utils::read_model(models_path,
        utils::get_model_properties(properties_without_draft_model, "language_model"), frontend_extensions);
    const auto gguf_properties = gguf_utils::extract_gguf_properties(properties_without_draft_model);
    auto properties_without_draft_model_without_gguf = gguf_properties.rest;
    properties_without_draft_model_without_gguf[ov::cache_model_path.name()] = models_path;
    // Reuse the frontend's tokenizer metadata instead of reopening the .gguf, as LLMPipeline does.
    const bool tokenizer_from_model = is_gguf_model(models_path) && !gguf_properties.use_legacy_reader();
    Tokenizer tokenizer =
        tokenizer_from_model
            ? GGUFTokenizer(GGUFTokenizerParameters(take_gguf_tokenizer_metadata(model)), tokenizer_properties)
            : Tokenizer(models_path, tokenizer_properties);
    erase_gguf_tokenizer_metadata(model);
    auto generation_config = utils::from_config_json_or_model(models_path, *model);

    std::shared_ptr<InputsEmbedder> embedder;
    if (std::filesystem::exists(models_path / "openvino_text_embeddings_model.xml")) {
        embedder = std::make_shared<InputsEmbedder>(models_path, tokenizer, device,
                                                    forward_adapters_to_submodels(gguf_properties.rest));
    }

    utils::print_scheduler_config_info(scheduler_config);

    if (is_prompt_lookup_enabled) {
        OPENVINO_ASSERT(draft_model_descr.model == nullptr, "Speculative decoding and prompt lookup decoding are mutually exclusive");
        if (embedder) {
            m_impl = std::make_shared<PromptLookupImpl>(model, embedder, tokenizer, scheduler_config, device, properties_without_draft_model_without_gguf, generation_config);
        } else {
            m_impl = std::make_shared<PromptLookupImpl>(model, tokenizer, scheduler_config, device, properties_without_draft_model_without_gguf, generation_config);
        }
    } else if (draft_model_descr.model != nullptr && mtp_rt_info.mtp_mode) {
        OPENVINO_ASSERT(embedder != nullptr, "MTP speculative decoding requires a decomposed model with a text embeddings model");
        auto main_model_descr = ov::genai::ModelDesc(model, tokenizer, device, properties_without_draft_model_without_gguf, scheduler_config, generation_config);
        m_impl = std::make_shared<MtpDecodingImpl>(main_model_descr, draft_model_descr, embedder);
    } else if (draft_model_descr.model != nullptr && (dflash_rt_info.dflash_mode || eagle_rt_info.eagle3_mode)) {
        ov::genai::ModelDesc main_model_descr;
        if (embedder) {
            main_model_descr = ov::genai::ModelDesc(model, tokenizer, std::move(embedder), device, properties_without_draft_model_without_gguf, scheduler_config, generation_config);
        } else {
            main_model_descr = ov::genai::ModelDesc(model, tokenizer, device, properties_without_draft_model_without_gguf, scheduler_config, generation_config);
        }
        if (dflash_rt_info.dflash_mode) {
            m_impl = std::make_shared<DFlashDecodingImpl>(main_model_descr, draft_model_descr, dflash_rt_info);
        } else {
            m_impl = std::make_shared<Eagle3DecodingImpl>(main_model_descr, draft_model_descr, eagle_rt_info.hidden_layers_list);
        }
    } else if (draft_model_descr.model != nullptr) {
        OPENVINO_ASSERT(embedder == nullptr, "Speculative decoding is not supported for models with embeddings");
        auto main_model_descr = ov::genai::ModelDesc(model, tokenizer, device, properties_without_draft_model_without_gguf, scheduler_config, generation_config);
        m_impl = std::make_shared<SpeculativeDecodingImpl>(main_model_descr, draft_model_descr);
    } else if (embedder) {
        m_impl = std::make_shared<ContinuousBatchingImpl>(model, embedder, tokenizer, scheduler_config, device, properties_without_draft_model_without_gguf, generation_config);
    }
    else {
        m_impl = std::make_shared<ContinuousBatchingImpl>(model, tokenizer, scheduler_config, device, properties_without_draft_model_without_gguf, generation_config);
    }

    m_impl->m_load_time_ms = get_load_time(start_time);
}

ContinuousBatchingPipeline::ContinuousBatchingPipeline(const std::shared_ptr<ov::Model>& language_model,
                                                       const std::filesystem::path& models_path,
                                                       const SchedulerConfig& scheduler_config,
                                                       const std::string& device,
                                                       const ov::AnyMap& properties,
                                                       const ov::AnyMap& tokenizer_properties,
                                                       const ov::AnyMap& vision_encoder_properties) {
    auto start_time = std::chrono::steady_clock::now();
    auto properties_without_draft_model = properties;
    auto draft_model_descr = ov::genai::extract_draft_model_from_config(properties_without_draft_model);
    auto is_prompt_lookup_enabled = extract_prompt_lookup_from_config(properties_without_draft_model);
    auto dflash_rt_info = utils::dflash::extract_dflash_info_from_config(draft_model_descr.properties);
    auto eagle_rt_info = utils::eagle3::extract_eagle3_info_from_config(draft_model_descr.properties, models_path);
    auto mtp_rt_info = utils::mtp::extract_mtp_info_from_config(draft_model_descr.properties);

    utils::validate_vlm_model_properties(properties_without_draft_model);

    auto model = language_model;
    auto properties_without_draft_model_without_gguf = gguf_utils::extract_gguf_properties(properties_without_draft_model).rest;
    properties_without_draft_model_without_gguf[ov::cache_model_path.name()] = models_path;
    auto tokenizer = ov::genai::Tokenizer(models_path, tokenizer_properties);
    auto generation_config = utils::from_config_json_if_exists(models_path);

    std::shared_ptr<InputsEmbedder> embedder;
    if (std::filesystem::exists(models_path / "openvino_text_embeddings_model.xml")) {
        embedder = std::make_shared<InputsEmbedder>(models_path, tokenizer, device,
                                                    forward_adapters_to_submodels(properties_without_draft_model));
    }

    utils::print_scheduler_config_info(scheduler_config);

    if (is_prompt_lookup_enabled) {
        OPENVINO_ASSERT(draft_model_descr.model == nullptr, "Speculative decoding and prompt lookup decoding are mutually exclusive");
        if (embedder) {
            m_impl = std::make_shared<PromptLookupImpl>(model, embedder, tokenizer, scheduler_config, device, properties_without_draft_model_without_gguf, generation_config);
        } else {
            m_impl = std::make_shared<PromptLookupImpl>(model, tokenizer, scheduler_config, device, properties_without_draft_model_without_gguf, generation_config);
        }
    } else if (draft_model_descr.model != nullptr && mtp_rt_info.mtp_mode) {
        OPENVINO_ASSERT(embedder != nullptr, "MTP speculative decoding requires a decomposed model with a text embeddings model");
        auto main_model_descr = ov::genai::ModelDesc(model, tokenizer, device, properties_without_draft_model_without_gguf, scheduler_config, generation_config);
        m_impl = std::make_shared<MtpDecodingImpl>(main_model_descr, draft_model_descr, embedder);
    } else if (draft_model_descr.model != nullptr && (dflash_rt_info.dflash_mode || eagle_rt_info.eagle3_mode)) {
        ov::genai::ModelDesc main_model_descr;
        if (embedder) {
            main_model_descr = ov::genai::ModelDesc(model, tokenizer, std::move(embedder), device, properties_without_draft_model_without_gguf, scheduler_config, generation_config);
        } else {
            main_model_descr = ov::genai::ModelDesc(model, tokenizer, device, properties_without_draft_model_without_gguf, scheduler_config, generation_config);
        }
        if (dflash_rt_info.dflash_mode) {
            m_impl = std::make_shared<DFlashDecodingImpl>(main_model_descr, draft_model_descr, dflash_rt_info);
        } else {
            m_impl = std::make_shared<Eagle3DecodingImpl>(main_model_descr, draft_model_descr, eagle_rt_info.hidden_layers_list);
        }
    } else if (draft_model_descr.model != nullptr) {
        OPENVINO_ASSERT(embedder == nullptr, "Speculative decoding is not supported for models with embeddings");
        auto main_model_descr = ov::genai::ModelDesc(model, tokenizer, device, properties_without_draft_model_without_gguf, scheduler_config, generation_config);
        m_impl = std::make_shared<SpeculativeDecodingImpl>(main_model_descr, draft_model_descr);
    } else if (embedder) {
        m_impl = std::make_shared<ContinuousBatchingImpl>(model, embedder, tokenizer, scheduler_config, device, properties_without_draft_model_without_gguf, generation_config);
    } else {
        m_impl = std::make_shared<ContinuousBatchingImpl>(model, tokenizer, scheduler_config, device, properties_without_draft_model_without_gguf, generation_config);
    }

    m_impl->m_load_time_ms = get_load_time(start_time);
}

ContinuousBatchingPipeline::ContinuousBatchingPipeline(
    const std::filesystem::path& models_path,
    const Tokenizer& tokenizer,
    const SchedulerConfig& scheduler_config,
    const std::string& device,
    const ov::AnyMap& input_properties) {
    auto start_time = std::chrono::steady_clock::now();
    if (is_gguf_mtp_request(models_path, input_properties)) {
        auto parts = load_gguf_mtp_parts(models_path, scheduler_config, device, input_properties, tokenizer, {});
        utils::print_scheduler_config_info(scheduler_config);
        m_impl = std::make_shared<MtpDecodingImpl>(parts.main, parts.draft, parts.embedder);
        m_impl->m_load_time_ms = get_load_time(start_time);
        return;
    }
    const auto properties = resolve_draft_model_request(models_path, device, input_properties);
    auto properties_without_draft_model = properties;
    auto draft_model_descr = ov::genai::extract_draft_model_from_config(properties_without_draft_model);
    auto is_prompt_lookup_enabled = extract_prompt_lookup_from_config(properties_without_draft_model);
    auto dflash_rt_info = utils::dflash::extract_dflash_info_from_config(draft_model_descr.properties);
    auto eagle_rt_info = utils::eagle3::extract_eagle3_info_from_config(draft_model_descr.properties, models_path);
    auto mtp_rt_info = utils::mtp::extract_mtp_info_from_config(draft_model_descr.properties);

    utils::validate_vlm_model_properties(properties_without_draft_model);

    const bool gguf_frontend_registers_extensions_separately =
        is_gguf_model(models_path) &&
        !gguf_utils::extract_gguf_properties(properties_without_draft_model).use_legacy_reader();
    const auto frontend_extensions =
        utils::extract_extensions_to_core(properties_without_draft_model, gguf_frontend_registers_extensions_separately);
    auto model = utils::read_model(models_path,
        utils::get_model_properties(properties_without_draft_model, "language_model"), frontend_extensions);
    auto properties_without_draft_model_without_gguf = gguf_utils::extract_gguf_properties(properties_without_draft_model).rest;
    properties_without_draft_model_without_gguf[ov::cache_model_path.name()] = models_path;

    auto generation_config = utils::from_config_json_or_model(models_path, *model);
    std::shared_ptr<InputsEmbedder> embedder;
    if (std::filesystem::exists(models_path / "openvino_text_embeddings_model.xml")) {
        embedder = std::make_shared<InputsEmbedder>(models_path, tokenizer, device,
                                                    forward_adapters_to_submodels(properties_without_draft_model_without_gguf));
    }

    utils::print_scheduler_config_info(scheduler_config);

    if (is_prompt_lookup_enabled) {
        OPENVINO_ASSERT(draft_model_descr.model == nullptr, "Speculative decoding and prompt lookup decoding are mutually exclusive");
        OPENVINO_ASSERT(embedder == nullptr, "Prompt lookup decoding is not supported for models with embeddings");
        m_impl = std::make_shared<PromptLookupImpl>(model, tokenizer, scheduler_config, device, properties_without_draft_model_without_gguf, generation_config);
    } else if (draft_model_descr.model != nullptr && mtp_rt_info.mtp_mode) {
        OPENVINO_ASSERT(embedder != nullptr, "MTP speculative decoding requires a decomposed model with a text embeddings model");
        auto main_model_descr = ov::genai::ModelDesc(model, tokenizer, device, properties_without_draft_model_without_gguf, scheduler_config, generation_config);
        m_impl = std::make_shared<MtpDecodingImpl>(main_model_descr, draft_model_descr, embedder);
    } else if (draft_model_descr.model != nullptr && (dflash_rt_info.dflash_mode || eagle_rt_info.eagle3_mode)) {
        ov::genai::ModelDesc main_model_descr;
        if (embedder) {
            main_model_descr = ov::genai::ModelDesc(model, tokenizer, std::move(embedder), device, properties_without_draft_model_without_gguf, scheduler_config, generation_config);
        } else {
            main_model_descr = ov::genai::ModelDesc(model, tokenizer, device, properties_without_draft_model_without_gguf, scheduler_config, generation_config);
        }
        if (dflash_rt_info.dflash_mode) {
            m_impl = std::make_shared<DFlashDecodingImpl>(main_model_descr, draft_model_descr, dflash_rt_info);
        } else {
            m_impl = std::make_shared<Eagle3DecodingImpl>(main_model_descr, draft_model_descr, eagle_rt_info.hidden_layers_list);
        }
    } else if (draft_model_descr.model != nullptr) {
        OPENVINO_ASSERT(embedder == nullptr, "Speculative decoding is not supported for models with embeddings");
        auto main_model_descr = ov::genai::ModelDesc(model, tokenizer, device, properties_without_draft_model_without_gguf, scheduler_config, generation_config);
        m_impl = std::make_shared<SpeculativeDecodingImpl>(main_model_descr, draft_model_descr);
    } else if (embedder) {
        m_impl = std::make_shared<ContinuousBatchingImpl>(model, embedder, tokenizer, scheduler_config, device, properties_without_draft_model_without_gguf, generation_config);
    } else {
        m_impl = std::make_shared<ContinuousBatchingImpl>(model, tokenizer, scheduler_config, device, properties_without_draft_model_without_gguf, generation_config);
    }

    m_impl->m_load_time_ms = get_load_time(start_time);
}

ContinuousBatchingPipeline::ContinuousBatchingPipeline(
    const std::shared_ptr<ov::Model>& language_model,
    const ov::genai::Tokenizer& tokenizer,
    const SchedulerConfig& scheduler_config,
    const std::string& device,
    const ov::AnyMap& properties,
    const ov::genai::GenerationConfig& generation_config,
    const std::filesystem::path& model_config_dir_path) {
    auto start_time = std::chrono::steady_clock::now();

    auto properties_without_draft_model = properties;
    auto draft_model_descr = ov::genai::extract_draft_model_from_config(properties_without_draft_model);
    auto is_prompt_lookup_enabled = extract_prompt_lookup_from_config(properties_without_draft_model);
    auto dflash_rt_info = utils::dflash::extract_dflash_info_from_config(draft_model_descr.properties);
    auto eagle_rt_info = utils::eagle3::extract_eagle3_info_from_config(draft_model_descr.properties, model_config_dir_path);
    auto mtp_rt_info = utils::mtp::extract_mtp_info_from_config(draft_model_descr.properties);
    auto properties_without_draft_model_without_gguf = gguf_utils::extract_gguf_properties(properties_without_draft_model).rest;
    if (!model_config_dir_path.empty()) {
        properties_without_draft_model_without_gguf[ov::cache_model_path.name()] = model_config_dir_path;
    }

    std::shared_ptr<InputsEmbedder> embedder;
    if (!model_config_dir_path.empty() && std::filesystem::exists(model_config_dir_path / "openvino_text_embeddings_model.xml")) {
        embedder = std::make_shared<InputsEmbedder>(model_config_dir_path, tokenizer, device,
                                                    forward_adapters_to_submodels(properties_without_draft_model, generation_config.adapters));
    }

    utils::print_scheduler_config_info(scheduler_config);

    if (is_prompt_lookup_enabled) {
        OPENVINO_ASSERT(draft_model_descr.model == nullptr, "Speculative decoding and prompt lookup decoding are mutually exclusive");
        m_impl = std::make_shared<PromptLookupImpl>(language_model, tokenizer, scheduler_config, device, properties_without_draft_model_without_gguf, generation_config);
    } else if (draft_model_descr.model != nullptr && mtp_rt_info.mtp_mode) {
        OPENVINO_ASSERT(embedder != nullptr, "MTP speculative decoding requires a decomposed model with a text embeddings model");
        auto main_model_descr = ov::genai::ModelDesc(language_model, tokenizer, device, properties_without_draft_model_without_gguf, scheduler_config, generation_config);
        m_impl = std::make_shared<MtpDecodingImpl>(main_model_descr, draft_model_descr, embedder);
    } else if (draft_model_descr.model != nullptr && (dflash_rt_info.dflash_mode || eagle_rt_info.eagle3_mode)) {
        auto main_model_descr = ov::genai::ModelDesc(language_model, tokenizer, device, properties_without_draft_model_without_gguf, scheduler_config, generation_config);
        if (dflash_rt_info.dflash_mode) {
            m_impl = std::make_shared<DFlashDecodingImpl>(main_model_descr, draft_model_descr, dflash_rt_info);
        } else {
            m_impl = std::make_shared<Eagle3DecodingImpl>(main_model_descr, draft_model_descr, eagle_rt_info.hidden_layers_list);
        }
    } else if (draft_model_descr.model != nullptr) {
        auto main_model_descr = ov::genai::ModelDesc(language_model, tokenizer, device, properties_without_draft_model_without_gguf, scheduler_config, generation_config);
        m_impl = std::make_shared<SpeculativeDecodingImpl>(main_model_descr, draft_model_descr);
    } else {
        m_impl = std::make_shared<ContinuousBatchingImpl>(language_model, tokenizer, scheduler_config, device, properties_without_draft_model_without_gguf, generation_config);
    }

    m_impl->m_load_time_ms = get_load_time(start_time);
}

ContinuousBatchingPipeline::ContinuousBatchingPipeline(
    const std::string& model_str,
    const ov::Tensor& weights_tensor,
    const Tokenizer& tokenizer,
    const SchedulerConfig& scheduler_config,
    const std::string& device,
    const ov::AnyMap& properties,
    const ov::genai::GenerationConfig& generation_config) {
    auto start_time = std::chrono::steady_clock::now();

    auto properties_without_draft_model = properties;
    auto draft_model_descr = ov::genai::extract_draft_model_from_config(properties_without_draft_model);
    auto is_prompt_lookup_enabled = extract_prompt_lookup_from_config(properties_without_draft_model);
    auto dflash_rt_info = utils::dflash::extract_dflash_info_from_config(draft_model_descr.properties);
    auto eagle_rt_info = utils::eagle3::extract_eagle3_info_from_config(draft_model_descr.properties, std::filesystem::path(model_str));
    auto mtp_rt_info = utils::mtp::extract_mtp_info_from_config(draft_model_descr.properties);

    utils::validate_vlm_model_properties(properties_without_draft_model);

    utils::extract_extensions_to_core(properties_without_draft_model);
    auto model = utils::singleton_core().read_model(model_str, weights_tensor);

    auto rt_info = model->get_rt_info();
    std::shared_ptr<InputsEmbedder> embedder = nullptr;
    std::filesystem::path directory;
    if (rt_info.find("__weights_path") != rt_info.end()) {
        std::string weights_path = rt_info.at("__weights_path").as<std::string>();
        directory = std::filesystem::path(weights_path).parent_path();
        if (std::filesystem::exists(directory / "openvino_text_embeddings_model.xml")) {
            embedder = std::make_shared<InputsEmbedder>(directory, tokenizer, device,
                                                        forward_adapters_to_submodels(properties_without_draft_model, generation_config.adapters));
        }
    }

    utils::print_scheduler_config_info(scheduler_config);

    if (is_prompt_lookup_enabled) {
        OPENVINO_ASSERT(draft_model_descr.model == nullptr, "Speculative decoding and prompt lookup decoding are mutually exclusive");
        OPENVINO_ASSERT(embedder == nullptr, "Prompt lookup decoding is not supported for models with embeddings");
        m_impl = std::make_shared<PromptLookupImpl>(model, tokenizer, scheduler_config, device, properties_without_draft_model, generation_config);
    } else if (draft_model_descr.model != nullptr && mtp_rt_info.mtp_mode) {
        OPENVINO_ASSERT(embedder != nullptr, "MTP speculative decoding requires a decomposed model with a text embeddings model");
        auto main_model_descr = ov::genai::ModelDesc(model, tokenizer, device, properties_without_draft_model, scheduler_config, generation_config);
        m_impl = std::make_shared<MtpDecodingImpl>(main_model_descr, draft_model_descr, embedder);
    } else if (draft_model_descr.model != nullptr && (dflash_rt_info.dflash_mode || eagle_rt_info.eagle3_mode)) {
        ov::genai::ModelDesc main_model_descr;
        if (embedder) {
            main_model_descr = ov::genai::ModelDesc(model, tokenizer, std::move(embedder), device, properties_without_draft_model, scheduler_config, generation_config);
        } else {
            main_model_descr = ov::genai::ModelDesc(model, tokenizer, device, properties_without_draft_model, scheduler_config, generation_config);
        }
        if (dflash_rt_info.dflash_mode) {
            m_impl = std::make_shared<DFlashDecodingImpl>(main_model_descr, draft_model_descr, dflash_rt_info);
        } else {
            m_impl = std::make_shared<Eagle3DecodingImpl>(main_model_descr, draft_model_descr, eagle_rt_info.hidden_layers_list);
        }
    } else if (draft_model_descr.model != nullptr) {
        OPENVINO_ASSERT(embedder == nullptr, "Speculative decoding is not supported for models with embeddings");
        auto main_model_descr = ov::genai::ModelDesc(model, tokenizer, device, properties_without_draft_model, scheduler_config, generation_config);
        m_impl = std::make_shared<SpeculativeDecodingImpl>(main_model_descr, draft_model_descr);
    } else if (embedder) {
        m_impl = std::make_shared<ContinuousBatchingImpl>(model, embedder, tokenizer, scheduler_config, device, properties_without_draft_model, generation_config);
    } else {
        m_impl = std::make_shared<ContinuousBatchingImpl>(model, tokenizer, scheduler_config, device, properties_without_draft_model, generation_config);
    }

    m_impl->m_load_time_ms = get_load_time(start_time);
}

ContinuousBatchingPipeline::ContinuousBatchingPipeline(
        const ModelsMap& models_map,
        const ov::genai::Tokenizer& tokenizer,
        const SchedulerConfig& scheduler_config,
        const std::string& device,
        std::optional<std::filesystem::path> embedder_config_dir_path,
        const ov::AnyMap& properties,
        const ov::genai::GenerationConfig& generation_config) {
    auto start_time = std::chrono::steady_clock::now();

    auto properties_without_draft_model = properties;
    auto draft_model_descr = ov::genai::extract_draft_model_from_config(properties_without_draft_model);
    auto is_prompt_lookup_enabled = extract_prompt_lookup_from_config(properties_without_draft_model);
    auto dflash_rt_info = utils::dflash::extract_dflash_info_from_config(draft_model_descr.properties);
    auto mtp_rt_info = utils::mtp::extract_mtp_info_from_config(draft_model_descr.properties);
    auto model_pair = utils::get_model_weights_pair(models_map, "language");

    utils::validate_vlm_model_properties(properties_without_draft_model);

    utils::extract_extensions_to_core(properties_without_draft_model);
    auto model = utils::singleton_core().read_model(model_pair.first, model_pair.second);

    auto rt_info = model->get_rt_info();
    std::filesystem::path directory;
    std::shared_ptr<InputsEmbedder> embedder = nullptr;
    if (embedder_config_dir_path.has_value()) {
        auto path = *embedder_config_dir_path;
        embedder =
            std::make_shared<InputsEmbedder>(models_map, tokenizer, path, device,
                                            forward_adapters_to_submodels(properties_without_draft_model, generation_config.adapters));
    }
    else if (rt_info.find("__weights_path") != rt_info.end()) {
        std::string weights_path = rt_info.at("__weights_path").as<std::string>();
        directory = std::filesystem::path(weights_path).parent_path();
        if (std::filesystem::exists(directory / "openvino_text_embeddings_model.xml")) {
            embedder = std::make_shared<InputsEmbedder>(directory, tokenizer, device,
                                                        forward_adapters_to_submodels(properties_without_draft_model, generation_config.adapters));
        }
    }

    utils::print_scheduler_config_info(scheduler_config);

    if (is_prompt_lookup_enabled) {
        OPENVINO_ASSERT(draft_model_descr.model == nullptr, "Speculative decoding and prompt lookup decoding are mutually exclusive");
        OPENVINO_ASSERT(embedder == nullptr, "Prompt lookup decoding is not supported for models with embeddings");
        m_impl = std::make_shared<PromptLookupImpl>(model, tokenizer, scheduler_config, device, properties_without_draft_model, generation_config);
    } else if (draft_model_descr.model != nullptr && dflash_rt_info.dflash_mode) {
        ov::genai::ModelDesc main_model_descr;
        if (embedder) {
            main_model_descr = ov::genai::ModelDesc(model, tokenizer, std::move(embedder), device, properties_without_draft_model, scheduler_config, generation_config);
        } else {
            main_model_descr = ov::genai::ModelDesc(model, tokenizer, device, properties_without_draft_model, scheduler_config, generation_config);
        }
        m_impl = std::make_shared<DFlashDecodingImpl>(main_model_descr, draft_model_descr, dflash_rt_info);
    } else if (draft_model_descr.model != nullptr && mtp_rt_info.mtp_mode) {
        OPENVINO_ASSERT(embedder != nullptr, "MTP speculative decoding requires a decomposed model with a text embeddings model");
        auto main_model_descr = ov::genai::ModelDesc(model, tokenizer, device, properties_without_draft_model, scheduler_config, generation_config);
        m_impl = std::make_shared<MtpDecodingImpl>(main_model_descr, draft_model_descr, embedder);
    } else if (draft_model_descr.model != nullptr) {
        OPENVINO_ASSERT(embedder == nullptr, "Speculative decoding is not supported for models with embeddings");
        auto main_model_descr = ov::genai::ModelDesc(model, tokenizer, device, properties_without_draft_model, scheduler_config, generation_config);
        m_impl = std::make_shared<SpeculativeDecodingImpl>(main_model_descr, draft_model_descr);
    } else if (embedder) {
        m_impl = std::make_shared<ContinuousBatchingImpl>(model, embedder, tokenizer, scheduler_config, device, properties_without_draft_model, generation_config);
    } else {
        m_impl = std::make_shared<ContinuousBatchingImpl>(model, tokenizer, scheduler_config, device, properties_without_draft_model, generation_config);
    }

    m_impl->m_load_time_ms = get_load_time(start_time);
}

ContinuousBatchingPipeline::ContinuousBatchingPipeline(
        const std::shared_ptr<ov::Model>& language_model,
        const ModelsMap& models_map,
        const ov::genai::Tokenizer& tokenizer,
        const SchedulerConfig& scheduler_config,
        const std::string& device,
        std::optional<std::filesystem::path> embedder_config_dir_path,
        const ov::AnyMap& properties,
        const ov::genai::GenerationConfig& generation_config) {
    auto start_time = std::chrono::steady_clock::now();

    auto properties_without_draft_model = properties;
    auto draft_model_descr = ov::genai::extract_draft_model_from_config(properties_without_draft_model);
    auto is_prompt_lookup_enabled = extract_prompt_lookup_from_config(properties_without_draft_model);
    auto dflash_rt_info = utils::dflash::extract_dflash_info_from_config(draft_model_descr.properties);
    auto mtp_rt_info = utils::mtp::extract_mtp_info_from_config(draft_model_descr.properties);

    utils::validate_vlm_model_properties(properties_without_draft_model);

    auto model = language_model;

    auto rt_info = model->get_rt_info();
    std::filesystem::path directory;
    std::shared_ptr<InputsEmbedder> embedder = nullptr;
    if (embedder_config_dir_path.has_value()) {
        auto path = *embedder_config_dir_path;
        embedder = std::make_shared<InputsEmbedder>(models_map, tokenizer, path, device,
                                                    forward_adapters_to_submodels(properties_without_draft_model, generation_config.adapters));
    }
    else if (rt_info.find("__weights_path") != rt_info.end()) {
        std::string weights_path = rt_info.at("__weights_path").as<std::string>();
        directory = std::filesystem::path(weights_path).parent_path();
        if (std::filesystem::exists(directory / "openvino_text_embeddings_model.xml")) {
            embedder = std::make_shared<InputsEmbedder>(directory, tokenizer, device,
                                                        forward_adapters_to_submodels(properties_without_draft_model, generation_config.adapters));
        }
    }

    utils::print_scheduler_config_info(scheduler_config);

    if (is_prompt_lookup_enabled) {
        OPENVINO_ASSERT(draft_model_descr.model == nullptr, "Speculative decoding and prompt lookup decoding are mutually exclusive");
        OPENVINO_ASSERT(embedder == nullptr, "Prompt lookup decoding is not supported for models with embeddings");
        m_impl = std::make_shared<PromptLookupImpl>(model, tokenizer, scheduler_config, device, properties_without_draft_model, generation_config);
    } else if (draft_model_descr.model != nullptr && dflash_rt_info.dflash_mode) {
        ov::genai::ModelDesc main_model_descr;
        if (embedder) {
            main_model_descr = ov::genai::ModelDesc(model, tokenizer, std::move(embedder), device, properties_without_draft_model, scheduler_config, generation_config);
        } else {
            main_model_descr = ov::genai::ModelDesc(model, tokenizer, device, properties_without_draft_model, scheduler_config, generation_config);
        }
        m_impl = std::make_shared<DFlashDecodingImpl>(main_model_descr, draft_model_descr, dflash_rt_info);
    } else if (draft_model_descr.model != nullptr && mtp_rt_info.mtp_mode) {
        OPENVINO_ASSERT(embedder != nullptr, "MTP speculative decoding requires a decomposed model with a text embeddings model");
        auto main_model_descr = ov::genai::ModelDesc(model, tokenizer, device, properties_without_draft_model, scheduler_config, generation_config);
        m_impl = std::make_shared<MtpDecodingImpl>(main_model_descr, draft_model_descr, embedder);
    } else if (draft_model_descr.model != nullptr) {
        OPENVINO_ASSERT(embedder == nullptr, "Speculative decoding is not supported for models with embeddings");
        auto main_model_descr = ov::genai::ModelDesc(model, tokenizer, device, properties_without_draft_model, scheduler_config, generation_config);
        m_impl = std::make_shared<SpeculativeDecodingImpl>(main_model_descr, draft_model_descr);
    } else if (embedder) {
        m_impl = std::make_shared<ContinuousBatchingImpl>(model, embedder, tokenizer, scheduler_config, device, properties_without_draft_model, generation_config);
    } else {
        m_impl = std::make_shared<ContinuousBatchingImpl>(model, tokenizer, scheduler_config, device, properties_without_draft_model, generation_config);
    }

    m_impl->m_load_time_ms = get_load_time(start_time);
}

ov::genai::Tokenizer ContinuousBatchingPipeline::get_tokenizer() const{
    return m_impl->get_tokenizer();
}

ov::genai::GenerationConfig ContinuousBatchingPipeline::get_config() const{
    return m_impl->get_config();
}

void ContinuousBatchingPipeline::set_config(const ov::genai::GenerationConfig& config) {
    m_impl->set_config(config);
}

PipelineMetrics ContinuousBatchingPipeline::get_metrics() const{
    return m_impl->get_metrics();
}

GenerationHandle ContinuousBatchingPipeline::add_request(uint64_t request_id, const std::string& prompt, const ov::genai::GenerationConfig& sampling_params) {
    assert_supported_add_request_lora_modes(m_impl->get_pipeline_adapters(), sampling_params);
    return m_impl->add_request(request_id, prompt, sampling_params);
}

GenerationHandle ContinuousBatchingPipeline::add_request(uint64_t request_id, const ov::Tensor& input_ids, const ov::genai::GenerationConfig& sampling_params) {
    assert_supported_add_request_lora_modes(m_impl->get_pipeline_adapters(), sampling_params);
    return m_impl->add_request(request_id, input_ids, sampling_params);
}

GenerationHandle ContinuousBatchingPipeline::add_request(uint64_t request_id, const std::string& prompt, const std::vector<ov::Tensor>& images, const ov::genai::GenerationConfig& sampling_params) {
    assert_supported_add_request_lora_modes(m_impl->get_pipeline_adapters(), sampling_params);
    return m_impl->add_request(request_id, prompt, images, sampling_params);
}

GenerationHandle ContinuousBatchingPipeline::add_request(uint64_t request_id, const std::string& prompt, const std::vector<ov::Tensor>& images, const std::vector<ov::Tensor>& videos, const ov::genai::GenerationConfig& sampling_params) {
    assert_supported_add_request_lora_modes(m_impl->get_pipeline_adapters(), sampling_params);
    return m_impl->add_request(request_id, prompt, images, videos, sampling_params);
}

GenerationHandle ContinuousBatchingPipeline::add_request(uint64_t request_id,
                                                         const std::string& prompt,
                                                         const std::vector<ov::Tensor>& images,
                                                         const std::vector<ov::Tensor>& videos,
                                                         const std::vector<ov::Tensor>& audios,
                                                         const ov::genai::GenerationConfig& sampling_params) {
    assert_supported_add_request_lora_modes(m_impl->get_pipeline_adapters(), sampling_params);
    return m_impl->add_request(request_id, prompt, images, videos, {}, audios, sampling_params);
}

GenerationHandle ContinuousBatchingPipeline::add_request(
    uint64_t request_id,
    const std::string& prompt,
    const ov::AnyMap& properties_map
) {
    ov::genai::OptionalGenerationConfig generation_config = utils::get_config_from_map(properties_map);
    OPENVINO_ASSERT(generation_config.has_value(),
        "\"generation_config\" property is required in add_request with properties map");

    assert_supported_add_request_lora_modes(m_impl->get_pipeline_adapters(), generation_config.value());

    const auto multimodal_inputs = extract_multimodal_inputs(properties_map);

    if (!multimodal_inputs.has_value()) {
        return m_impl->add_request(request_id, prompt, generation_config.value());
    }

    return m_impl->add_request(
        request_id,
        prompt,
        multimodal_inputs.images.value_or(std::vector<ov::Tensor>{}),
        multimodal_inputs.videos.value_or(std::vector<ov::Tensor>{}),
        multimodal_inputs.videos_metadata.value_or(std::vector<VideoMetadata>{}),
        multimodal_inputs.audios.value_or(std::vector<ov::Tensor>{}),
        generation_config.value()
    );
}

void ContinuousBatchingPipeline::step() {
    m_impl->step();
}

bool ContinuousBatchingPipeline::has_non_finished_requests() {
    return m_impl->has_non_finished_requests();
}

std::vector<EncodedGenerationResult> ContinuousBatchingPipeline::generate(const std::vector<ov::Tensor>& input_ids, const std::vector<ov::genai::GenerationConfig>& sampling_params, const StreamerVariant& streamer) {
    auto encoded_results = m_impl->generate(input_ids, sampling_params, streamer);

    for (auto& encoded_result : encoded_results) {
        encoded_result.perf_metrics.load_time = m_impl->m_load_time_ms;
    }

    return encoded_results;
}

std::vector<GenerationResult> ContinuousBatchingPipeline::generate(const std::vector<std::string>& prompts, const std::vector<ov::genai::GenerationConfig>& sampling_params, const StreamerVariant& streamer) {
    auto decoded_results = m_impl->generate(prompts, sampling_params, streamer);

    for (auto& decoded_result : decoded_results) {
        decoded_result.perf_metrics.load_time = m_impl->m_load_time_ms;
    }

    return decoded_results;
}

std::vector<GenerationResult> ContinuousBatchingPipeline::generate(
    const std::vector<ChatHistory>& histories,
    const std::vector<ov::genai::GenerationConfig>& sampling_params,
    const StreamerVariant& streamer
) {
    auto decoded_results = m_impl->generate(histories, sampling_params, streamer);

    for (auto& decoded_result : decoded_results) {
        decoded_result.perf_metrics.load_time = m_impl->m_load_time_ms;
    }

    return decoded_results;
}

std::vector<VLMDecodedResults> ContinuousBatchingPipeline::generate(
             const std::vector<std::string>& prompts,
             const std::vector<std::vector<ov::Tensor>>& images,
             const std::vector<GenerationConfig>& sampling_params,
             const StreamerVariant& streamer) {
    return m_impl->generate(prompts, images, sampling_params, streamer);
}

std::vector<VLMDecodedResults> ContinuousBatchingPipeline::generate(
    const std::vector<std::string>& prompts,
    const std::vector<std::vector<ov::Tensor>>& images,
    const std::vector<std::vector<ov::Tensor>>& videos,
    const std::vector<GenerationConfig>& sampling_params,
    const StreamerVariant& streamer) {
    return m_impl->generate(prompts, images, videos, sampling_params, streamer);
}

std::vector<VLMDecodedResults> ContinuousBatchingPipeline::generate(
    const std::vector<std::string>& prompts,
    const ov::AnyMap& properties_map
) {
    const size_t batch_size = prompts.size();
    const auto properties = extract_cb_generate_properties(properties_map);

    OPENVINO_ASSERT(properties.generation_config_batches.has_value(),
        "\"generation_config_batches\" property is required in generate with properties map");

    OPENVINO_ASSERT(properties.has_media_properties(),
                    "Media properties are required for VLM generate with properties map. "
                    "Use the text-only generate overload for LLM requests.");

    return m_impl->generate(
        prompts,
        CBGenerateProperties::resolve_property(properties.images_batches, batch_size),
        CBGenerateProperties::resolve_property(properties.videos_batches, batch_size),
        CBGenerateProperties::resolve_property(properties.videos_metadata_batches, batch_size),
        CBGenerateProperties::resolve_property(properties.audios_batches, batch_size),
        properties.generation_config_batches.value(),
        properties.streamer
    );
}

std::vector<VLMDecodedResults> ContinuousBatchingPipeline::generate(
    const std::vector<ChatHistory>& histories,
    const std::vector<std::vector<ov::Tensor>>& images,
    const std::vector<GenerationConfig>& sampling_params,
    const StreamerVariant& streamer
) {
    return m_impl->generate(histories, images, sampling_params, streamer);
}

std::vector<VLMDecodedResults> ContinuousBatchingPipeline::generate(
    const std::vector<ChatHistory>& histories,
    const std::vector<std::vector<ov::Tensor>>& images,
    const std::vector<std::vector<ov::Tensor>>& videos,
    const std::vector<GenerationConfig>& sampling_params,
    const StreamerVariant& streamer
) {
    return m_impl->generate(histories, images, videos, sampling_params, streamer);
}

std::vector<VLMDecodedResults> ContinuousBatchingPipeline::generate(
    const std::vector<ChatHistory>& histories,
    const ov::AnyMap& properties_map
) {
    const size_t batch_size = histories.size();
    const auto properties = extract_cb_generate_properties(properties_map);

    OPENVINO_ASSERT(properties.generation_config_batches.has_value(),
        "\"generation_config_batches\" property is required in generate with properties map");

    OPENVINO_ASSERT(properties.has_media_properties(),
                    "Media properties are required for VLM generate with properties map. "
                    "Use the text-only generate overload for LLM requests.");

    return m_impl->generate(
        histories,
        CBGenerateProperties::resolve_property(properties.images_batches, batch_size),
        CBGenerateProperties::resolve_property(properties.videos_batches, batch_size),
        CBGenerateProperties::resolve_property(properties.videos_metadata_batches, batch_size),
        CBGenerateProperties::resolve_property(properties.audios_batches, batch_size),
        properties.generation_config_batches.value(),
        properties.streamer
    );
}

// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <fstream>

#include <nlohmann/json.hpp>

#include "openvino/core/visibility.hpp"
#include "openvino/genai/llm_pipeline.hpp"
#include "openvino/genai/perf_metrics.hpp"
#include "openvino/genai/text_streamer.hpp"

#include "llm/pipeline_stateful.hpp"
#include "llm/pipeline_continuous_batching_adapter.hpp"
#include "speculative_decoding/dflash_model_transforms.hpp"
#include "speculative_decoding/eagle3_model_transforms.hpp"
#include "speculative_decoding/mtp_model_transforms.hpp"
#include "speculative_decoding/stateful/eagle3_strategy.hpp"
#include "speculative_decoding/stateful/fast_draft_strategy.hpp"
#include "speculative_decoding/stateful/gemma4_mtp_strategy.hpp"
#include "utils.hpp"
#include "logger.hpp"
#include "gguf_utils/gguf_utils.hpp"
#include "gguf_utils/gguf_tokenizer.hpp"
#include "model_desc.hpp"

namespace {

std::shared_ptr<ov::Model> peek_draft_model(const ov::AnyMap& properties) {
    auto it = properties.find(ov::genai::utils::DRAFT_MODEL_ARG_NAME);
    if (it == properties.end()) {
        return nullptr;
    }
    return it->second.as<ov::genai::ModelDesc>().model;
}

// A GGUF target with MTP layers runs its embedded draft under continuous batching.
std::unique_ptr<ov::genai::LLMPipelineImplBase> create_gguf_mtp_pipeline(
    const std::filesystem::path& models_path,
    const std::optional<ov::genai::Tokenizer>& tokenizer,
    const std::string& device,
    const ov::AnyMap& user_properties) {
    OPENVINO_ASSERT(!ov::genai::utils::is_npu_requested(device, user_properties), "GGUF MTP is not supported on NPU.");
    auto [properties, attention_backend] = ov::genai::utils::extract_attention_backend(user_properties, false);
    OPENVINO_ASSERT(attention_backend == ov::genai::PA_BACKEND,
                    "GGUF MTP requires the paged attention backend (ATTENTION_BACKEND=\"PA\").");
    auto [device_properties, scheduler_config] =
        ov::genai::utils::extract_scheduler_config(properties, ov::genai::utils::get_latency_oriented_scheduler_config());
    device_properties["sampler_num_threads"] = 1;
    std::unique_ptr<ov::genai::ContinuousBatchingPipeline> pipeline;
    if (tokenizer) {
        pipeline = std::make_unique<ov::genai::ContinuousBatchingPipeline>(models_path,
                                                                           *tokenizer,
                                                                           scheduler_config,
                                                                           device,
                                                                           device_properties);
    } else {
        pipeline = std::make_unique<ov::genai::ContinuousBatchingPipeline>(models_path,
                                                                           scheduler_config,
                                                                           device,
                                                                           device_properties);
    }
    return std::make_unique<ov::genai::ContinuousBatchingAdapter>(std::move(pipeline));
}

// With the main model on NPU, NPUW_PA=YES selects the NPU PA front-end, which runs under continuous batching.
// It is read from the language model's compile properties, the ones continuous batching compiles with.
// Without it the NPU runs the stateful pipeline, so explicit PA requests are rejected instead of ignored.
bool use_npuw_pa(const std::string& device,
                 const ov::AnyMap& user_properties,
                 const ov::AnyMap& properties,
                 const std::string& attention_backend) {
    if (device != "NPU") {
        return false;
    }
    const auto model_properties = ov::genai::utils::get_model_properties(properties, "language_model", device);
    if (!ov::genai::utils::is_property_enabled(model_properties, "NPUW_PA")) {
        const bool pa_backend_requested =
            user_properties.count("ATTENTION_BACKEND") > 0 && attention_backend == ov::genai::PA_BACKEND;
        OPENVINO_ASSERT(!pa_backend_requested,
                        "ATTENTION_BACKEND=PA on NPU needs NPUW_PA=YES. Set NPUW_PA=YES, or remove ATTENTION_BACKEND "
                        "to use the stateful NPU pipeline.");
        OPENVINO_ASSERT(user_properties.count(ov::genai::scheduler_config.name()) == 0,
                        "A scheduler config on NPU needs NPUW_PA=YES. Set NPUW_PA=YES, or remove the scheduler "
                        "config to use the stateful NPU pipeline.");
        return false;
    }
    OPENVINO_ASSERT(properties.count(ov::genai::utils::DRAFT_MODEL_ARG_NAME) == 0,
                    "NPUW_PA=YES does not support speculative decoding. Remove the draft model or NPUW_PA.");
    OPENVINO_ASSERT(model_properties.count("NPU_USE_NPUW") == 0 || ov::genai::utils::is_npuw_enabled(model_properties),
                    "NPUW_PA=YES runs on NPUW, but NPU_USE_NPUW is NO. Remove NPU_USE_NPUW or NPUW_PA.");
    OPENVINO_ASSERT(attention_backend == ov::genai::PA_BACKEND,
                    "NPUW_PA=YES needs ATTENTION_BACKEND=PA, but ATTENTION_BACKEND is '",
                    attention_backend,
                    "'. Remove ATTENTION_BACKEND or set it to PA.");
    return true;
}

bool should_use_stateful_pipeline(bool is_npu_requested,
                                  bool has_draft_model,
                                  const std::string& attention_backend,
                                  const std::shared_ptr<ov::Model>& main_model,
                                  const ov::AnyMap& properties,
                                  const ov::AnyMap& user_properties) {
    if (is_npu_requested) {
        return true;
    }
    // Only the stateful pipeline feeds the split GGUF n-gram lookup.
    if (ov::genai::gguf_utils::has_gguf_ngram_embeddings_model(main_model)) {
        // The MTP draft reads no n-gram rows, but this model's recurrent states need the continuous
        // batching pipeline for speculative decoding, which does not feed a split GGUF lookup yet.
        OPENVINO_ASSERT(!has_draft_model,
                        "Speculative decoding is not supported yet for GGUF models with n-gram embeddings");
        OPENVINO_ASSERT(!ov::genai::utils::explicitly_requires_paged_attention(user_properties),
                        "GGUF models with n-gram embeddings support only the SDPA attention backend. "
                        "Remove ATTENTION_BACKEND=PA and the scheduler config.");
        if (attention_backend == ov::genai::PA_BACKEND)
            GENAI_INFO("GGUF model with a split n-gram lookup runs with the SDPA attention backend");
        return true;
    }
    if (has_draft_model && attention_backend == ov::genai::SDPA_BACKEND) {
        OPENVINO_ASSERT(ov::genai::is_gemma4_mtp_model_pair(main_model, peek_draft_model(properties)),
                        "Speculative decoding with the SDPA attention backend on non-NPU devices is only "
                        "supported for Gemma4 MTP model pairs. For other model pairs use the Paged Attention "
                        "backend (ATTENTION_BACKEND=\"PA\") or run on NPU.");
        return true;
    }
    return false;
}

// This is a decorator function that wraps a generation callable to apply parsers and reset them before generation if needed.
ov::genai::DecodedResults run_generate_with_parsers(const ov::genai::OptionalGenerationConfig& generation_config,
                 const ov::genai::StreamerVariant& streamer,
                std::function<ov::genai::DecodedResults(void)> generate_callable) {
                    
    std::shared_ptr<ov::genai::TextParserStreamer> parser_streamer;
    // If streamer is of StreamerBase type, and it is TextParserStreamer, get parsed message
    // Streaming is available only for batch size 1 therefore only parsed[0]
    if (auto streamer_obj = std::get_if<std::shared_ptr<ov::genai::StreamerBase>>(&streamer)) {
        parser_streamer = std::dynamic_pointer_cast<ov::genai::TextParserStreamer>(*streamer_obj);
    }

    // determine from generation config when 'need_to_reset_parser' will be available
    // TODO: Determine 'need_to_reset_parser' from generation_config when available.
    bool need_to_reset_parser = true;
    if (parser_streamer && need_to_reset_parser) {
        parser_streamer->reset();
    }

    auto res = generate_callable();
    
    if (parser_streamer) {
        res.parsed.resize(1);
        res.parsed[0] = parser_streamer->get_parsed_message();
    }

    // If no parsers are defined, return
    if (!generation_config.has_value() || generation_config->parsers.empty()) {
        return res;
    }
    
    std::vector<std::shared_ptr<ov::genai::Parser>> parsers = generation_config->parsers;
    res.parsed.resize(res.texts.size());
    
    // Apply Base parsers sequentially even if IncrementalParser has run.
    for (size_t i = 0; i < res.texts.size(); ++i) {
        auto& msg = res.parsed[i];
        if (!msg.contains("content")) {
            // Initialize msg with content
            msg["content"] = res.texts[i];
        }
        
        for (auto& parser: parsers) {
            parser->parse(msg);
        }
        res.parsed[i] = msg;
    }
    return res;
}

}

namespace ov {

namespace genai {

std::pair<std::string, Any> streamer(StreamerVariant func) {
    if (std::holds_alternative<std::monostate>(func)) {
        return {utils::STREAMER_ARG_NAME, Any()};
    } else if (auto streamer_obj = std::get_if<std::shared_ptr<StreamerBase>>(&func)) {
        return {utils::STREAMER_ARG_NAME, Any::make<std::shared_ptr<StreamerBase>>(*streamer_obj)};
    } else {
        auto status_streamer_obj = std::get<std::function<StreamingStatus(std::string)>>(func);
        return {utils::STREAMER_ARG_NAME, Any::make<std::function<StreamingStatus(std::string)>>(status_streamer_obj)};
    }
}

std::pair<std::string, Any> generation_config(const GenerationConfig& config) {
    return {utils::CONFIG_ARG_NAME, Any::make<GenerationConfig>(config)};
}

std::pair<std::string, Any> draft_model(
    const std::filesystem::path& models_path,
    const std::string& device,
    const ov::AnyMap& properties) {
    OPENVINO_ASSERT(!is_gguf_model(models_path),
                    "A GGUF MTP draft runs only with its own GGUF target. Pass the GGUF file as the model and set "
                    "speculative_type=\"mtp\".");

    auto [plugin_config, scheduler_config] = utils::extract_scheduler_config(properties);

    const bool is_mtp = std::filesystem::exists(models_path / "openvino_mtp_model.xml");
    const std::filesystem::path openvino_model_name = is_mtp ? "openvino_mtp_model.xml" : "openvino_model.xml";
    auto model = utils::singleton_core().read_model(models_path / openvino_model_name, {}, plugin_config);
    utils::dflash::apply_dflash_rt_info(model, plugin_config);
    utils::dflash::read_markov_head(models_path, plugin_config);
    if (is_mtp) {
        plugin_config["mtp_mode"] = true;
    }
    utils::eagle3::apply_eagle3_rt_info(model, plugin_config);
    auto generation_config = utils::from_config_json_if_exists(models_path);
    auto tokenizer = ov::genai::Tokenizer(models_path);
    return { utils::DRAFT_MODEL_ARG_NAME, Any::make<ModelDesc>(model, tokenizer, device, plugin_config, scheduler_config, generation_config) };
}

std::pair<std::string, Any> draft_model(
    std::string& model_str,
    ov::Tensor& weights_tensor,
    const ov::genai::Tokenizer& tokenizer,
    const std::string& device,
    const ov::AnyMap& properties,
    const ov::genai::GenerationConfig& generation_config) {
    auto [plugin_config, scheduler_config] = utils::extract_scheduler_config(properties);

    auto model = utils::singleton_core().read_model(model_str, weights_tensor);
    utils::dflash::apply_dflash_rt_info(model, plugin_config);
    utils::mtp::apply_mtp_rt_info(model, plugin_config);
    utils::eagle3::apply_eagle3_rt_info(model, plugin_config);
    return { utils::DRAFT_MODEL_ARG_NAME, Any::make<ModelDesc>(model, tokenizer, device, plugin_config, scheduler_config, generation_config) };
}

class StatefulPipeline {
public:
static std::unique_ptr<LLMPipelineImplBase> create(
    const std::filesystem::path& models_path,
    const ov::genai::Tokenizer& tokenizer,
    const std::string& device,
    const ov::AnyMap& properties) {
    auto model = ov::genai::utils::read_model(models_path, properties, ov::genai::ExtensionList{});
    const auto generation_config = utils::from_config_json_or_model(models_path, *model);
    return create(model, tokenizer, device, properties, generation_config, models_path);
}

static std::unique_ptr<LLMPipelineImplBase> create(
    const std::filesystem::path& models_path,
    const std::string& device,
    const ov::AnyMap& plugin_config) {
    return create(models_path, Tokenizer(models_path, plugin_config), device, plugin_config);
}

static std::unique_ptr<LLMPipelineImplBase> create(const std::shared_ptr<ov::Model>& model,
                                                   const ov::genai::Tokenizer& tokenizer,
                                                   const std::string& device,
                                                   const ov::AnyMap& properties,
                                                   const ov::genai::GenerationConfig& generation_config,
                                                   const std::filesystem::path& models_path = {}) {
    OPENVINO_ASSERT(model, "Model must not be null");
    auto properties_without_draft_model = properties;
    auto draft_model_descr = ov::genai::extract_draft_model_from_config(properties_without_draft_model);

    // GGUF-specific properties configure conversion, which already happened by the time we get a
    // model, so drop them: the plugin rejects unknown properties, and this descriptor outlives
    // the function so strip once, here (StatefulLLMPipeline strips them itself elsewhere).
    properties_without_draft_model = gguf_utils::extract_gguf_properties(properties_without_draft_model).rest;

    auto main_model_descr =
        ov::genai::ModelDesc(model, tokenizer, device, properties_without_draft_model, {}, generation_config);
    OPENVINO_ASSERT(main_model_descr.model, "Model descriptor must contain a valid model");

    if (draft_model_descr.model) {
        if (is_gemma4_mtp_model_pair(main_model_descr.model, draft_model_descr.model)) {
            return std::make_unique<StatefulGemma4MTPLLMPipeline>(main_model_descr, draft_model_descr);
        }

        // FIXME: Add support for StatefulSpeculativeLLMPipeline for non-NPU devices for both models.
        OPENVINO_ASSERT(device == "NPU" || draft_model_descr.device == "NPU",
                        "Stateful FastDraft and Stateful Eagle3 Speculative Decoding require NPU to be "
                        "the execution device for at least one model.");

        // Check if Eagle3 mode is enabled in draft model properties
        bool is_eagle3_mode = draft_model_descr.properties.find("eagle3_mode") != draft_model_descr.properties.end() &&
                              draft_model_descr.properties.at("eagle3_mode").as<bool>();

        if (is_eagle3_mode) {
            // Eagle3 Speculative Decoding mode
            auto eagle_rt_info = utils::eagle3::extract_eagle3_info_from_config(draft_model_descr.properties, models_path);
            if (!eagle_rt_info.hidden_layers_list.empty()) {
                draft_model_descr.properties["hidden_layers_list"] = eagle_rt_info.hidden_layers_list;
            }
            return std::make_unique<StatefulEagle3LLMPipeline>(main_model_descr, draft_model_descr);
        } else {
            // Standard Speculative Decoding mode (FastDraft)
            return std::make_unique<StatefulSpeculativeLLMPipeline>(main_model_descr, draft_model_descr);
        }
    }

    return std::make_unique<StatefulLLMPipeline>(main_model_descr.model,
                                                 main_model_descr.tokenizer,
                                                 main_model_descr.device,
                                                 main_model_descr.properties,
                                                 main_model_descr.generation_config);
}
};

// Public LLMPipeline

ov::genai::LLMPipeline::LLMPipeline(
    const ov::InferRequest& request,
    const ov::genai::Tokenizer& tokenizer,
    OptionalGenerationConfig generation_config) {
    auto start_time = std::chrono::steady_clock::now();
    m_pimpl = std::make_unique<StatefulLLMPipeline>(request, tokenizer, generation_config);
    m_pimpl->save_load_time(start_time);
    utils::log_attention_backend(m_pimpl->get_attention_backend());
}

ov::genai::LLMPipeline::LLMPipeline(
    const std::filesystem::path& models_path,
    const ov::genai::Tokenizer& tokenizer,
    const std::string& device,
    const ov::AnyMap& input_properties) :
    m_device(device) {
    auto start_time = std::chrono::steady_clock::now();
    if (is_gguf_mtp_request(models_path, input_properties)) {
        m_pimpl = create_gguf_mtp_pipeline(models_path, tokenizer, device, input_properties);
        utils::log_attention_backend(m_pimpl->get_attention_backend());
        m_pimpl->save_load_time(start_time);
        return;
    }
    const auto user_properties = resolve_draft_model_request(models_path, device, input_properties);

    bool is_npu_requested = ov::genai::utils::is_npu_requested(device, user_properties);
    auto [properties, attention_backend] = utils::extract_attention_backend(user_properties, is_npu_requested);
    bool has_draft_model = properties.find(utils::DRAFT_MODEL_ARG_NAME) != properties.end();
    utils::dflash::reject_dflash_draft_on_npu(is_npu_requested, properties);
    const bool gguf_frontend_registers_extensions_separately =
        is_gguf_model(models_path) && !gguf_utils::extract_gguf_properties(properties).use_legacy_reader();
    const auto frontend_extensions =
        utils::extract_extensions_to_core(properties, gguf_frontend_registers_extensions_separately);

    std::shared_ptr<ov::Model> model = utils::read_model(models_path, properties, frontend_extensions);

    const auto generation_config = utils::from_config_json_or_model(models_path, *model);
    if (use_npuw_pa(device, user_properties, properties, attention_backend)) {
        // NPUW_PA=YES is an explicit continuous batching request, so errors propagate with no fallback
        auto [device_properties, scheduler_config] =
            utils::extract_scheduler_config(properties, utils::get_latency_oriented_scheduler_config());
        // NPUW_PA is an NPUW option, so NPUW is on by default, as for the stateful NPU pipeline
        utils::set_config_default(device_properties, "NPU_USE_NPUW", std::string{"YES"});
        m_pimpl = std::make_unique<ContinuousBatchingAdapter>(model,
                                                              tokenizer,
                                                              scheduler_config,
                                                              device,
                                                              device_properties,
                                                              generation_config,
                                                              models_path);
    } else if (should_use_stateful_pipeline(is_npu_requested, has_draft_model, attention_backend, model, properties,
                                            user_properties)) {
        m_pimpl = StatefulPipeline::create(model, tokenizer, device, properties, generation_config, models_path);
    } else if (utils::explicitly_requires_paged_attention(user_properties)) {
        // If CB is invoked explicitly, create CB adapter as is and re-throw in case if internal issues
        auto [device_properties, scheduler_config] = utils::extract_scheduler_config(properties, utils::get_latency_oriented_scheduler_config());
        m_pimpl = std::make_unique<ContinuousBatchingAdapter>(model, tokenizer, scheduler_config, device, device_properties, generation_config, models_path);
    } else if (attention_backend == PA_BACKEND) {
        try {
            // we need use CB only for x86 and arm64, as for other architectures like risc-v we can create Paged Attention based model
            // but cannot perform its inference later
#if defined(OPENVINO_ARCH_X86_64) || defined(OPENVINO_ARCH_ARM64)
            m_pimpl = std::make_unique<ContinuousBatchingAdapter>(model, tokenizer, utils::get_latency_oriented_scheduler_config(), device, properties, generation_config, models_path);
#endif
        } catch (const ov::Exception& exception) {
            utils::log_paged_attention_fallback(exception);
            model = utils::read_model(models_path, properties, frontend_extensions);
        }
    }

    if (m_pimpl == nullptr) {
        // FIXME: Switch to StatefulPipeline::create after resolving issues
        //        with GPU and CPU for StatefulSpeculativeLLMPipeline
        m_pimpl = std::make_unique<StatefulLLMPipeline>(model, tokenizer, device, properties, generation_config);
    }

    utils::log_attention_backend(m_pimpl->get_attention_backend());
    m_pimpl->save_load_time(start_time);
}

ov::genai::LLMPipeline::LLMPipeline(
    const std::filesystem::path& models_path,
    const std::string& device,
    const ov::AnyMap& input_properties) :
    m_device(device) {
    auto start_time = std::chrono::steady_clock::now();
    if (is_gguf_mtp_request(models_path, input_properties)) {
        m_pimpl = create_gguf_mtp_pipeline(models_path, std::nullopt, device, input_properties);
        utils::log_attention_backend(m_pimpl->get_attention_backend());
        m_pimpl->save_load_time(start_time);
        return;
    }
    const auto user_properties = resolve_draft_model_request(models_path, device, input_properties);

    bool is_npu_requested = ov::genai::utils::is_npu_requested(device, user_properties);
    auto [properties, attention_backend] = utils::extract_attention_backend(user_properties, is_npu_requested);
    const auto gguf_properties = gguf_utils::extract_gguf_properties(properties);
    const bool gguf_frontend_registers_extensions_separately =
        is_gguf_model(models_path) && !gguf_properties.use_legacy_reader();
    const auto frontend_extensions =
        utils::extract_extensions_to_core(properties, gguf_frontend_registers_extensions_separately);
    bool has_draft_model = properties.find(utils::DRAFT_MODEL_ARG_NAME) != properties.end();
    utils::dflash::reject_dflash_draft_on_npu(is_npu_requested, properties);

    // The reader choice determines whether tokenizer metadata is available on the model.
    // Read model and create tokenizer once to avoid double I/O during pipeline construction.
    std::shared_ptr<ov::Model> model = utils::read_model(models_path, properties, frontend_extensions);
    // For GGUF the frontend attaches tokenizer metadata to the model's rt_info, so build the
    // tokenizer from what was already read instead of re-opening the .gguf. Exceptions: the
    // legacy reader's model has no such rt_info, and enable_save_ov_model needs the source
    // directory to write the tokenizer/detokenizer IRs to, which the metadata alone can't give.
    const bool tokenizer_from_model = is_gguf_model(models_path) && !gguf_properties.enable_save_ov_model &&
                                      !gguf_properties.use_legacy_reader();
    const Tokenizer tokenizer =
        tokenizer_from_model ? GGUFTokenizer(GGUFTokenizerParameters(take_gguf_tokenizer_metadata(model)), properties)
                             : Tokenizer(models_path, properties);
    // On the from-file path the frontend's metadata is still on the model and no longer read.
    erase_gguf_tokenizer_metadata(model);

    const auto generation_config = utils::from_config_json_or_model(models_path, *model);
    if (use_npuw_pa(device, user_properties, properties, attention_backend)) {
        // NPUW_PA=YES is an explicit continuous batching request, so errors propagate with no fallback
        auto [device_properties, scheduler_config] =
            utils::extract_scheduler_config(properties, utils::get_latency_oriented_scheduler_config());
        // NPUW_PA is an NPUW option, so NPUW is on by default, as for the stateful NPU pipeline
        utils::set_config_default(device_properties, "NPU_USE_NPUW", std::string{"YES"});
        m_pimpl = std::make_unique<ContinuousBatchingAdapter>(model,
                                                              tokenizer,
                                                              scheduler_config,
                                                              device,
                                                              device_properties,
                                                              generation_config,
                                                              models_path);
    } else if (should_use_stateful_pipeline(is_npu_requested, has_draft_model, attention_backend, model, properties,
                                            user_properties)) {
        m_pimpl = StatefulPipeline::create(model, tokenizer, device, properties, generation_config, models_path);
    } else if (utils::explicitly_requires_paged_attention(user_properties)) {
        // If CB is invoked explicitly, create CB adapter as is and re-throw in case if internal issues
        auto [device_properties, scheduler_config] = utils::extract_scheduler_config(properties, utils::get_latency_oriented_scheduler_config());
        m_pimpl = std::make_unique<ContinuousBatchingAdapter>(model, tokenizer, scheduler_config, device, device_properties, generation_config, models_path);
    } else if (attention_backend == PA_BACKEND) {
        // try to call CB adapter one more time, but with safe guard to silent exception
        try {
            // we need use CB only for x86 and arm64, as for other architectures like risc-v we can create Paged Attention based model
            // but cannot perform its inference later
#if defined(OPENVINO_ARCH_X86_64) || defined(OPENVINO_ARCH_ARM64)
            m_pimpl = std::make_unique<ContinuousBatchingAdapter>(model, tokenizer, utils::get_latency_oriented_scheduler_config(), device, properties, generation_config, models_path);
#endif
        } catch (const ov::Exception& exception) {
            utils::log_paged_attention_fallback(exception);
            model = utils::read_model(models_path, properties, frontend_extensions);
        }
    }

    if (m_pimpl == nullptr) {
        // FIXME: Switch to StatefulPipeline::create after resolving issues
        //        with GPU and CPU for StatefulSpeculativeLLMPipeline
        m_pimpl = std::make_unique<StatefulLLMPipeline>(model, tokenizer, device, properties, generation_config);
    }

    utils::log_attention_backend(m_pimpl->get_attention_backend());
    m_pimpl->save_load_time(start_time);
}

ov::genai::LLMPipeline::LLMPipeline(
    const std::string& model_str,
    const ov::Tensor& weights_tensor,
    const ov::genai::Tokenizer& tokenizer,
    const std::string& device,
    const ov::AnyMap& user_properties,
    const ov::genai::GenerationConfig& generation_config) :
    m_device(device) {
    auto start_time = std::chrono::steady_clock::now();

    bool is_npu_requested = ov::genai::utils::is_npu_requested(device, user_properties);
    auto [properties, attention_backend] = utils::extract_attention_backend(user_properties, is_npu_requested);
    bool has_draft_model = properties.find(utils::DRAFT_MODEL_ARG_NAME) != properties.end();
    utils::dflash::reject_dflash_draft_on_npu(is_npu_requested, properties);
    utils::extract_extensions_to_core(properties);

    std::shared_ptr<ov::Model> model = utils::singleton_core().read_model(model_str, weights_tensor);

    if (use_npuw_pa(device, user_properties, properties, attention_backend)) {
        // NPUW_PA=YES is an explicit continuous batching request, so errors propagate with no fallback
        auto [device_properties, scheduler_config] =
            utils::extract_scheduler_config(properties, utils::get_latency_oriented_scheduler_config());
        // NPUW_PA is an NPUW option, so NPUW is on by default, as for the stateful NPU pipeline
        utils::set_config_default(device_properties, "NPU_USE_NPUW", std::string{"YES"});
        m_pimpl = std::make_unique<ContinuousBatchingAdapter>(model,
                                                              tokenizer,
                                                              scheduler_config,
                                                              device,
                                                              device_properties,
                                                              generation_config);
    } else if (should_use_stateful_pipeline(is_npu_requested, has_draft_model, attention_backend, model, properties,
                                            user_properties)) {
        m_pimpl = StatefulPipeline::create(
            model,
            tokenizer,
            device,
            properties,
            generation_config);
    } else if (utils::explicitly_requires_paged_attention(user_properties)) {
        // If CB is invoked explicitly, create CB adapter as is and re-throw in case if internal issues
        auto [device_properties, scheduler_config] = utils::extract_scheduler_config(properties, utils::get_latency_oriented_scheduler_config());
        m_pimpl = std::make_unique<ContinuousBatchingAdapter>(model, tokenizer, scheduler_config, device, device_properties, generation_config);
    } else if (attention_backend == PA_BACKEND) {
        // try to call CB adapter one more time, but with safe guard to silent exception
        try {
            // we need use CB only for x86 and arm64, as for other architectures like risc-v we can create Paged Attention based model
            // but cannot perform its inference later
#if defined(OPENVINO_ARCH_X86_64) || defined(OPENVINO_ARCH_ARM64)
            m_pimpl = std::make_unique<ContinuousBatchingAdapter>(model, tokenizer, utils::get_latency_oriented_scheduler_config(), device, properties, generation_config);
#endif
        } catch (const ov::Exception& exception) {
            utils::log_paged_attention_fallback(exception);
            model = utils::singleton_core().read_model(model_str, weights_tensor);
        }
    }

    if (m_pimpl == nullptr) {
        // FIXME: Switch to StatefulPipeline::create after resolving issues
        //        with GPU and CPU for StatefulSpeculativeLLMPipeline
        m_pimpl = std::make_unique<StatefulLLMPipeline>(
            model,
            tokenizer,
            device,
            properties,
            generation_config);
    }

    utils::log_attention_backend(m_pimpl->get_attention_backend());
    m_pimpl->save_load_time(start_time);
}

DecodedResults LLMPipeline::generate(
        StringInputs inputs,
        OptionalGenerationConfig generation_config,
        StreamerVariant streamer) {

    return run_generate_with_parsers(generation_config, streamer, [&]() -> DecodedResults {
        return m_pimpl->generate(inputs, generation_config, streamer);
    });
}

DecodedResults LLMPipeline::generate(StringInputs text, const ov::AnyMap& config_map) {
    auto config_arg = utils::get_config_from_map(config_map);
    GenerationConfig config = config_arg.value_or(get_generation_config());
    config.update_generation_config(config_map);
    auto streamer = utils::get_streamer_from_map(config_map);
    
    return run_generate_with_parsers(config_arg, streamer, [&]() -> DecodedResults {
        return m_pimpl->generate(text, config, streamer);
    });
}

DecodedResults LLMPipeline::generate(
        const ChatHistory& history,
        OptionalGenerationConfig generation_config,
        StreamerVariant streamer) {
    return run_generate_with_parsers(generation_config, streamer, [&]() -> DecodedResults {
        return m_pimpl->generate(history, generation_config, streamer);
    });
}

DecodedResults LLMPipeline::generate(const ChatHistory& history, const ov::AnyMap& config_map) {
    auto config_arg = utils::get_config_from_map(config_map);
    GenerationConfig config = config_arg.value_or(get_generation_config());
    config.update_generation_config(config_map);
    auto streamer = utils::get_streamer_from_map(config_map);

    return run_generate_with_parsers(config, streamer, [&]() -> DecodedResults {
        return m_pimpl->generate(history, config, streamer);
    });
}

EncodedResults LLMPipeline::generate(
    const EncodedInputs& inputs,
    OptionalGenerationConfig generation_config,
    StreamerVariant streamer) {
    return m_pimpl->generate(inputs, generation_config, streamer);
}

EncodedResults LLMPipeline::generate(const EncodedInputs& inputs, const ov::AnyMap& config_map) {
    auto config_arg = utils::get_config_from_map(config_map);
    GenerationConfig config = config_arg.value_or(get_generation_config());
    config.update_generation_config(config_map);

    return m_pimpl->generate(inputs, config, utils::get_streamer_from_map(config_map));
}

ov::genai::GenerationConfig ov::genai::LLMPipeline::get_generation_config() const {
    return m_pimpl->get_generation_config();
}

ov::genai::Tokenizer ov::genai::LLMPipeline::get_tokenizer() {
    return m_pimpl->get_tokenizer();
}

void ov::genai::LLMPipeline::set_generation_config(const GenerationConfig& config) {
    m_pimpl->set_generation_config(config);
}

ov::genai::LLMPipeline::~LLMPipeline() {
    m_pimpl.reset();
    utils::release_core_plugin(m_device);
}

} // namespace genai
} // namespace ov

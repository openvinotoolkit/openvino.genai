// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <fstream>

#include <nlohmann/json.hpp>

#include "openvino/core/visibility.hpp"
#include "openvino/genai/llm_pipeline.hpp"
#include "openvino/genai/perf_metrics.hpp"
#include "openvino/genai/text_streamer.hpp"

#include "backend_selection.hpp"
#include "continuous_batching/strategy_factory.hpp"
#include "les_predictor/les_predictor.hpp"
#include "llm/pipeline_stateful.hpp"
#include "llm/pipeline_continuous_batching_adapter.hpp"
#include "model_resolver.hpp"
#include "speculative_decoding/eagle3_model_transforms.hpp"
#include "speculative_decoding/stateful/eagle3_strategy.hpp"
#include "speculative_decoding/stateful/fast_draft_strategy.hpp"
#include "speculative_decoding/stateful/gemma4_mtp_strategy.hpp"
#include "utils.hpp"
#include "gguf_utils/gguf_utils.hpp"
#include "gguf_utils/gguf_tokenizer.hpp"
#include "model_desc.hpp"

namespace {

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

namespace {
ContinuousBatchingProperties extract_draft_cb_properties(ov::AnyMap& properties, const std::string& device) {
    ContinuousBatchingProperties result;
    // For an inherited device, ModelResolver must see all layers together to apply language-model overrides last.
    if (!device.empty()) {
        utils::strip_sampler_num_threads(properties, device, result.sampler_num_threads);
        les::extract_from_properties(properties, result.les_predictor, device);
    }
    return result;
}
}  // namespace

std::pair<std::string, Any> draft_model(
    const std::filesystem::path& models_path,
    const std::string& device,
    const ov::AnyMap& properties) {
    auto [plugin_config, scheduler_config] = utils::extract_scheduler_config(properties);
    auto cb_properties = extract_draft_cb_properties(plugin_config, device);

    const bool is_mtp = std::filesystem::exists(models_path / "openvino_mtp_model.xml");
    const std::filesystem::path openvino_model_name = is_mtp ? "openvino_mtp_model.xml" : "openvino_model.xml";
    auto model = utils::singleton_core().read_model(models_path / openvino_model_name, {}, plugin_config);
    if (is_mtp) {
        plugin_config["mtp_mode"] = true;
    }
    ContinuousBatchingStrategyFactory::apply_draft_rt_info(model, plugin_config, models_path);
    auto generation_config = utils::from_config_json_if_exists(models_path);
    auto tokenizer = ov::genai::Tokenizer(models_path);
    return {utils::DRAFT_MODEL_ARG_NAME,
            Any::make<ModelDesc>(
                model, tokenizer, nullptr, device, plugin_config, scheduler_config, generation_config, cb_properties)};
}

std::pair<std::string, Any> draft_model(
    std::string& model_str,
    ov::Tensor& weights_tensor,
    const ov::genai::Tokenizer& tokenizer,
    const std::string& device,
    const ov::AnyMap& properties,
    const ov::genai::GenerationConfig& generation_config) {
    auto [plugin_config, scheduler_config] = utils::extract_scheduler_config(properties);
    auto cb_properties = extract_draft_cb_properties(plugin_config, device);

    auto model = utils::singleton_core().read_model(model_str, weights_tensor);
    ContinuousBatchingStrategyFactory::apply_draft_rt_info(model, plugin_config);
    return {utils::DRAFT_MODEL_ARG_NAME,
            Any::make<ModelDesc>(
                model, tokenizer, nullptr, device, plugin_config, scheduler_config, generation_config, cb_properties)};
}

class StatefulPipeline {
public:
static std::unique_ptr<LLMPipelineImplBase> create(const ResolvedModel& resolved) {
    OPENVINO_ASSERT(resolved.language_model, "Model must not be null");
    auto main_model_descr = ov::genai::ModelDesc(resolved.language_model,
                                                 resolved.tokenizer,
                                                 nullptr,
                                                 resolved.device,
                                                 resolved.plugin_properties,
                                                 {},
                                                 resolved.generation_config,
                                                 resolved.genai_properties.cb_properties());

    if (resolved.genai_properties.draft.has_value() && resolved.genai_properties.draft->model) {
        ModelDesc draft_model_descr = *resolved.genai_properties.draft;
        OPENVINO_ASSERT(!main_model_descr.cb_properties.les_predictor.has_value() &&
                            !draft_model_descr.cb_properties.les_predictor.has_value(),
                        "les_predictor is not supported with stateful speculative decoding pipelines.");
        if (is_gemma4_mtp_model_pair(main_model_descr.model, draft_model_descr.model)) {
            return std::make_unique<StatefulGemma4MTPLLMPipeline>(main_model_descr, draft_model_descr);
        }

        // FIXME: Add support for StatefulSpeculativeLLMPipeline for non-NPU devices for both models.
        OPENVINO_ASSERT(resolved.device == "NPU" || draft_model_descr.device == "NPU",
                        "Stateful FastDraft and Stateful Eagle3 Speculative Decoding require NPU to be "
                        "the execution device for at least one model.");

        bool is_eagle3_mode = draft_model_descr.properties.find("eagle3_mode") != draft_model_descr.properties.end() &&
                              draft_model_descr.properties.at("eagle3_mode").as<bool>();
        if (is_eagle3_mode) {
            auto eagle_rt_info =
                utils::eagle3::extract_eagle3_info_from_config(draft_model_descr.properties, resolved.config_dir);
            if (!eagle_rt_info.hidden_layers_list.empty()) {
                draft_model_descr.properties["hidden_layers_list"] = eagle_rt_info.hidden_layers_list;
            }
            return std::make_unique<StatefulEagle3LLMPipeline>(main_model_descr, draft_model_descr);
        }
        return std::make_unique<StatefulSpeculativeLLMPipeline>(main_model_descr, draft_model_descr);
    }

    return std::make_unique<StatefulLLMPipeline>(main_model_descr.model,
                                                 main_model_descr.tokenizer,
                                                 main_model_descr.device,
                                                 main_model_descr.properties,
                                                 main_model_descr.generation_config,
                                                 resolved.genai_properties.les_predictor);
}
};

namespace {

std::unique_ptr<LLMPipelineImplBase> build_llm_pipeline(ResolvedModel& resolved) {
    const bool is_gemma4_mtp = resolved.genai_properties.draft.has_value() &&
                               is_gemma4_mtp_model_pair(resolved.language_model, resolved.genai_properties.draft->model);
    AttentionBackendSelectionInput backend_input{
        .pipeline_type = GenAIPipelineType::LLM,
        .model_input_type = resolved.model_input_type,
    };
    if (is_gemma4_mtp) {
        backend_input.flags.set(AttentionBackendFlag::GEMMA4_MTP_PAIR);
    }
    const AttentionBackendSelection selection = select_attention_backend(
        resolved.genai_properties,
        resolved.device,
        resolved.plugin_properties,
        backend_input);

    switch (selection.type) {
    case AttentionBackendType::NPUW_PA:
        // NPUW_PA=YES is an explicit continuous batching request, so errors propagate with no fallback.
        // NPUW_PA is an NPUW option, so NPUW is on by default, as for the stateful NPU pipeline.
        utils::set_config_default(resolved.plugin_properties, "NPU_USE_NPUW", std::string{"YES"});
        return std::make_unique<ContinuousBatchingAdapter>(resolved, selection.scheduler_config);
    case AttentionBackendType::STATEFUL:
        return StatefulPipeline::create(resolved);
    case AttentionBackendType::PAGED_ATTENTION_EXPLICIT:
        return std::make_unique<ContinuousBatchingAdapter>(resolved, selection.scheduler_config);
    case AttentionBackendType::PAGED_ATTENTION_WITH_FALLBACK:
        try {
            return std::make_unique<ContinuousBatchingAdapter>(resolved, selection.scheduler_config);
        } catch (const ov::Exception& exception) {
            utils::log_paged_attention_fallback(exception);
            if (resolved.reread_language_model) {
                resolved.language_model = resolved.reread_language_model();
            }
        }
        // FIXME: Switch to StatefulPipeline::create after resolving issues
        //        with GPU and CPU for StatefulSpeculativeLLMPipeline
        return std::make_unique<StatefulLLMPipeline>(resolved.language_model,
                                                     resolved.tokenizer,
                                                     resolved.device,
                                                     resolved.plugin_properties,
                                                     resolved.generation_config,
                                                     resolved.genai_properties.les_predictor);
    }
    OPENVINO_THROW("Unreachable AttentionBackendType in build_llm_pipeline");
}

}  // namespace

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
    const ov::AnyMap& user_properties) :
    m_device(device) {
    auto start_time = std::chrono::steady_clock::now();
    auto resolved = ModelResolver::resolve_directory(models_path, device, user_properties, tokenizer);
    m_pimpl = build_llm_pipeline(resolved);
    utils::log_attention_backend(m_pimpl->get_attention_backend());
    m_pimpl->save_load_time(start_time);
}

ov::genai::LLMPipeline::LLMPipeline(
    const std::filesystem::path& models_path,
    const std::string& device,
    const ov::AnyMap& user_properties) :
    m_device(device) {
    auto start_time = std::chrono::steady_clock::now();
    auto resolved = ModelResolver::resolve_directory(models_path, device, user_properties);
    m_pimpl = build_llm_pipeline(resolved);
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
    auto resolved =
        ModelResolver::resolve_model_str(model_str, weights_tensor, tokenizer, device, user_properties, generation_config);
    m_pimpl = build_llm_pipeline(resolved);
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

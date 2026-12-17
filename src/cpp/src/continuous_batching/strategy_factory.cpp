// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "continuous_batching/strategy_factory.hpp"

#include <string>
#include <vector>

#include "continuous_batching/pipeline_impl.hpp"
#include "les_predictor/les_predictor.hpp"
#include "prompt_lookup/prompt_lookup_impl.hpp"
#include "speculative_decoding/continuous_batching/dflash_strategy.hpp"
#include "speculative_decoding/continuous_batching/eagle3_strategy.hpp"
#include "speculative_decoding/continuous_batching/fast_draft_strategy.hpp"
#include "speculative_decoding/continuous_batching/mtp_strategy.hpp"
#include "speculative_decoding/dflash_model_transforms.hpp"
#include "speculative_decoding/eagle3_model_transforms.hpp"
#include "speculative_decoding/mtp_model_transforms.hpp"
#include "visual_language/inputs_embedder.hpp"

namespace ov {
namespace genai {

namespace {

constexpr const StrategyRequirements& find_requirements(DecodingStrategyType strategy) {
    for (const StrategyRequirements& req : STRATEGY_REQUIREMENTS) {
        if (req.strategy == strategy) {
            return req;
        }
    }
    return STRATEGY_REQUIREMENTS[0];
}

}  // namespace

struct ContinuousBatchingStrategyFactory::StrategyDescriptor {
    const StrategyRequirements& requirements;
    void (*apply_rt_info)(std::shared_ptr<ov::Model>& model,
                          ov::AnyMap& plugin_config,
                          const std::filesystem::path& draft_model_dir);
    ov::Any (*extract_options)(ov::AnyMap& source_properties, const std::filesystem::path& main_model_dir);
    std::shared_ptr<IContinuousBatchingPipeline> (*build)(const ModelDesc& main, const StrategyConfig& config);
};

const ContinuousBatchingStrategyFactory::StrategyDescriptor&
ContinuousBatchingStrategyFactory::descriptor_of(DecodingStrategyType strategy) {
    // Adding a new strategy requires one entry in this table plus its row in STRATEGY_REQUIREMENTS.
    static const StrategyDescriptor descriptors[] = {
        {find_requirements(DecodingStrategyType::PLAIN),
         nullptr,
         nullptr,
         [](const ModelDesc& main, const StrategyConfig&) -> std::shared_ptr<IContinuousBatchingPipeline> {
             if (main.inputs_embedder) {
                 return std::make_shared<ContinuousBatchingImpl>(main.model,
                                                                 main.inputs_embedder,
                                                                 main.tokenizer,
                                                                 main.scheduler_config,
                                                                 main.device,
                                                                 main.properties,
                                                                 main.generation_config,
                                                                 false,
                                                                 main.cb_properties);
             }
             return std::make_shared<ContinuousBatchingImpl>(main.model,
                                                             main.tokenizer,
                                                             main.scheduler_config,
                                                             main.device,
                                                             main.properties,
                                                             main.generation_config,
                                                             false,
                                                             main.cb_properties);
         }},
        {find_requirements(DecodingStrategyType::PROMPT_LOOKUP),
         nullptr,
         nullptr,
         [](const ModelDesc& main, const StrategyConfig&) -> std::shared_ptr<IContinuousBatchingPipeline> {
             if (main.inputs_embedder) {
                 return std::make_shared<PromptLookupImpl>(main.model,
                                                           main.inputs_embedder,
                                                           main.tokenizer,
                                                           main.scheduler_config,
                                                           main.device,
                                                           main.properties,
                                                           main.generation_config,
                                                           main.cb_properties);
             }
             return std::make_shared<PromptLookupImpl>(main.model,
                                                       main.tokenizer,
                                                       main.scheduler_config,
                                                       main.device,
                                                       main.properties,
                                                       main.generation_config,
                                                       main.cb_properties);
         }},
        {find_requirements(DecodingStrategyType::STANDALONE_DRAFT),
         nullptr,
         nullptr,
         [](const ModelDesc& main, const StrategyConfig& cfg) -> std::shared_ptr<IContinuousBatchingPipeline> {
             return std::make_shared<SpeculativeDecodingImpl>(main, cfg.draft);
         }},
        {find_requirements(DecodingStrategyType::MTP),
         [](std::shared_ptr<ov::Model>& model, ov::AnyMap& plugin_config, const std::filesystem::path&) {
             utils::mtp::apply_mtp_rt_info(model, plugin_config);
         },
         [](ov::AnyMap& draft_props, const std::filesystem::path&) -> ov::Any {
             return utils::mtp::extract_mtp_info_from_config(draft_props);
         },
         [](const ModelDesc& main, const StrategyConfig& cfg) -> std::shared_ptr<IContinuousBatchingPipeline> {
             return std::make_shared<MtpDecodingImpl>(main, cfg.draft);
         }},
        {find_requirements(DecodingStrategyType::DFLASH),
         [](std::shared_ptr<ov::Model>& model,
            ov::AnyMap& plugin_config,
            const std::filesystem::path& draft_model_dir) {
             utils::dflash::apply_dflash_rt_info(model, plugin_config);
             if (!draft_model_dir.empty()) {
                 utils::dflash::read_markov_head(draft_model_dir, plugin_config);
             }
         },
         [](ov::AnyMap& draft_props, const std::filesystem::path&) -> ov::Any {
             return utils::dflash::extract_dflash_info_from_config(draft_props);
         },
         [](const ModelDesc& main, const StrategyConfig& cfg) -> std::shared_ptr<IContinuousBatchingPipeline> {
             return std::make_shared<DFlashDecodingImpl>(main,
                                                         cfg.draft,
                                                         cfg.method_options.as<utils::dflash::DFlashRTInfo>());
         }},
        {find_requirements(DecodingStrategyType::EAGLE3),
         [](std::shared_ptr<ov::Model>& model, ov::AnyMap& plugin_config, const std::filesystem::path&) {
             utils::eagle3::apply_eagle3_rt_info(model, plugin_config);
         },
         [](ov::AnyMap& draft_props, const std::filesystem::path& main_model_dir) -> ov::Any {
             const auto mode_it = draft_props.find("eagle3_mode");
             if (mode_it != draft_props.end() && mode_it->second.as<bool>() && main_model_dir.empty()) {
                 OPENVINO_ASSERT(
                     draft_props.count("hidden_layers_list") != 0,
                     "An EAGLE3 draft model without hidden_layers_list needs the directory of the main model to "
                     "deduce the layers from. Set hidden_layers_list in the properties of the draft model");
             }
             return utils::eagle3::extract_eagle3_info_from_config(draft_props, main_model_dir);
         },
         [](const ModelDesc& main, const StrategyConfig& cfg) -> std::shared_ptr<IContinuousBatchingPipeline> {
             const auto& eagle_info = cfg.method_options.as<utils::eagle3::Eagle3RTInfo>();
             return std::make_shared<Eagle3DecodingImpl>(main, cfg.draft, eagle_info.hidden_layers_list);
         }},
    };

    for (const StrategyDescriptor& desc : descriptors) {
        if (desc.requirements.strategy == strategy) {
            return desc;
        }
    }
    OPENVINO_THROW("The decoding strategy has no StrategyDescriptor in ContinuousBatchingStrategyFactory");
}

void ContinuousBatchingStrategyFactory::apply_draft_rt_info(std::shared_ptr<ov::Model>& model,
                                                            ov::AnyMap& plugin_config,
                                                            const std::filesystem::path& draft_model_dir) {
    for (const StrategyRequirements& req : STRATEGY_REQUIREMENTS) {
        const StrategyDescriptor& desc = descriptor_of(req.strategy);
        if (desc.apply_rt_info != nullptr) {
            desc.apply_rt_info(model, plugin_config, draft_model_dir);
        }
    }
}

void ContinuousBatchingStrategyFactory::reject_unsupported_npu_draft(bool is_npu_requested,
                                                                     const ov::AnyMap& properties) {
    if (!is_npu_requested) {
        return;
    }
    const auto draft_properties = get_draft_model_from_config(properties).properties;
    for (const StrategyRequirements& req : STRATEGY_REQUIREMENTS) {
        if (req.property_source == StrategyPropertySourceType::NONE || req.flag_name == nullptr || req.npu_error == nullptr) {
            continue;
        }
        const ov::AnyMap& source =
            req.property_source == StrategyPropertySourceType::PIPELINE_PROPERTY ? properties : draft_properties;
        const auto mode_it = source.find(req.flag_name);
        OPENVINO_ASSERT(mode_it == source.end() || !mode_it->second.as<bool>(), req.npu_error);
    }
}

void ContinuousBatchingStrategyFactory::reject_unsupported_npu_draft(bool is_npu_requested,
                                                                     const GenAIProperties& genai_properties) {
    if (!is_npu_requested) {
        return;
    }
    const ov::AnyMap empty_props;
    const ov::AnyMap& draft_properties =
        genai_properties.draft.has_value() ? genai_properties.draft->properties : empty_props;
    for (const StrategyRequirements& req : STRATEGY_REQUIREMENTS) {
        if (req.property_source == StrategyPropertySourceType::NONE || req.flag_name == nullptr ||
            req.npu_error == nullptr) {
            continue;
        }
        const ov::AnyMap& source = req.property_source == StrategyPropertySourceType::PIPELINE_PROPERTY
                                       ? genai_properties.pipeline_strategy_properties
                                       : draft_properties;
        const auto mode_it = source.find(req.flag_name);
        OPENVINO_ASSERT(mode_it == source.end() || !mode_it->second.as<bool>(), req.npu_error);
    }
}

DecodingStrategyType ContinuousBatchingStrategyFactory::validate_strategy_flags(const GenAIProperties& genai_properties) {
    auto active_strategy = [](StrategyPropertySourceType source_type, const ov::AnyMap& source_props) {
        std::vector<const StrategyRequirements*> matched;
        for (const StrategyRequirements& req : STRATEGY_REQUIREMENTS) {
            if (req.property_source != source_type || req.flag_name == nullptr) {
                continue;
            }
            const auto it = source_props.find(req.flag_name);
            if (it != source_props.end() && it->second.as<bool>()) {
                matched.push_back(&req);
            }
        }
        if (matched.size() > 1) {
            std::string flags;
            for (const auto* req : matched) {
                flags += " ";
                flags += req->flag_name;
            }
            if (source_type == StrategyPropertySourceType::PIPELINE_PROPERTY) {
                OPENVINO_THROW("More than one pipeline decoding strategy is enabled:", flags);
            }
            OPENVINO_THROW("The draft model is marked as the draft of more than one speculative decoding method:", flags);
        }
        return matched.empty() ? nullptr : matched.front();
    };

    const bool has_draft = genai_properties.draft.has_value() && genai_properties.draft->model != nullptr;
    const auto* pipeline = active_strategy(StrategyPropertySourceType::PIPELINE_PROPERTY,
                                           genai_properties.pipeline_strategy_properties);
    if (pipeline) {
        OPENVINO_ASSERT(!has_draft,
                        "Speculative decoding and ",
                        pipeline->name,
                        " decoding are mutually exclusive");
        return pipeline->strategy;
    }
    if (!has_draft) {
        return DecodingStrategyType::PLAIN;
    }
    const auto* draft = active_strategy(StrategyPropertySourceType::DRAFT_PROPERTY, genai_properties.draft->properties);
    return draft ? draft->strategy : DecodingStrategyType::STANDALONE_DRAFT;
}

StrategyConfig ContinuousBatchingStrategyFactory::resolve_strategy(GenAIProperties& genai_properties,
                                                                   const std::filesystem::path& main_model_dir) {
    StrategyConfig config;
    config.strategy = validate_strategy_flags(genai_properties);
    config.cb_properties = genai_properties.cb_properties();
    if (genai_properties.draft.has_value()) {
        config.draft = *genai_properties.draft;
    }

    ov::AnyMap pipeline_props = genai_properties.pipeline_strategy_properties;
    auto& source = config.draft.model ? config.draft.properties : pipeline_props;
    const auto source_type = config.draft.model ? StrategyPropertySourceType::DRAFT_PROPERTY
                                                : StrategyPropertySourceType::PIPELINE_PROPERTY;
    // Strip disabled flags and their options before extracting the selected method's options.
    for (const StrategyRequirements& req : STRATEGY_REQUIREMENTS) {
        if (req.property_source != source_type || req.flag_name == nullptr || source.count(req.flag_name) == 0) {
            continue;
        }
        const auto& desc = descriptor_of(req.strategy);
        if (desc.extract_options == nullptr) {
            source.erase(req.flag_name);
        } else if (req.strategy != config.strategy) {
            desc.extract_options(source, main_model_dir);
        }
    }
    const auto& selected = descriptor_of(config.strategy);
    if (selected.extract_options != nullptr) {
        config.method_options = selected.extract_options(source, main_model_dir);
    }
    return config;
}

StrategyConfig ContinuousBatchingStrategyFactory::extract_config(ov::AnyMap& properties,
                                                                 const std::filesystem::path& main_model_dir) {
    GenAIProperties genai_properties = ModelResolver::extract_genai_properties(properties);
    OPENVINO_ASSERT(genai_properties.attention_backend == PA_BACKEND,
                    "ContinuousBatchingPipeline supports only the '",
                    PA_BACKEND,
                    "' attention backend, got '",
                    genai_properties.attention_backend,
                    "'.");
    return resolve_strategy(genai_properties, main_model_dir);
}

void ContinuousBatchingStrategyFactory::validate_model_input_type(DecodingStrategyType strategy,
                                                                  ModelInputType model_input_type) {
    const StrategyDescriptor& desc = descriptor_of(strategy);
    const char* error = model_input_type == ModelInputType::EMBEDDINGS ? desc.requirements.embeddings_error
                                                                       : desc.requirements.token_ids_error;
    OPENVINO_ASSERT(error == nullptr, error);
}

std::shared_ptr<ContinuousBatchingPipeline::IContinuousBatchingPipeline>
ContinuousBatchingStrategyFactory::create(const ModelDesc& main, const StrategyConfig& config) {
    validate_model_input_type(config.strategy,
                              main.inputs_embedder != nullptr ? ModelInputType::EMBEDDINGS : ModelInputType::TOKENS);
    const StrategyDescriptor& desc = descriptor_of(config.strategy);
    ModelDesc main_with_properties = main;
    main_with_properties.cb_properties = config.cb_properties;
    return desc.build(main_with_properties, config);
}

std::shared_ptr<ContinuousBatchingPipeline::IContinuousBatchingPipeline>
ContinuousBatchingStrategyFactory::create_from_resolved(ResolvedModel& resolved,
                                                        const SchedulerConfig& scheduler_config,
                                                        InputsEmbedder::ModalityFlags requested_modalities) {
    OPENVINO_ASSERT(resolved.genai_properties.attention_backend == PA_BACKEND,
                    "ContinuousBatchingPipeline supports only the '",
                    PA_BACKEND,
                    "' attention backend, got '",
                    resolved.genai_properties.attention_backend,
                    "'.");
    const StrategyConfig strategy_config = resolve_strategy(resolved.genai_properties, resolved.config_dir);
    // Validate strategy/input-type compatibility BEFORE Phase 2 compiles InputsEmbedder sub-models.
    validate_model_input_type(strategy_config.strategy, resolved.model_input_type);
    ModelDesc main_desc = ModelResolver::build_cb_model_desc(resolved, scheduler_config, requested_modalities);
    utils::print_scheduler_config_info(scheduler_config);
    return create(main_desc, strategy_config);
}

std::unique_ptr<ContinuousBatchingPipeline>
ContinuousBatchingStrategyFactory::build_pipeline(ResolvedModel& resolved,
                                                  const SchedulerConfig& scheduler_config,
                                                  InputsEmbedder::ModalityFlags requested_modalities) {
    return std::make_unique<ContinuousBatchingPipeline>(
        build_pipeline_value(resolved, scheduler_config, requested_modalities));
}

ContinuousBatchingPipeline
ContinuousBatchingStrategyFactory::build_pipeline_value(ResolvedModel& resolved,
                                                        const SchedulerConfig& scheduler_config,
                                                        InputsEmbedder::ModalityFlags requested_modalities) {
    struct ConstructedPipeline : ContinuousBatchingPipeline {
        explicit ConstructedPipeline(std::shared_ptr<IContinuousBatchingPipeline> impl) {
            m_impl = std::move(impl);
        }
    };
    const auto start_time = std::chrono::steady_clock::now();
    auto impl = create_from_resolved(resolved, scheduler_config, requested_modalities);
    impl->m_load_time_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start_time).count();
    return ConstructedPipeline(std::move(impl));
}

}  // namespace genai
}  // namespace ov

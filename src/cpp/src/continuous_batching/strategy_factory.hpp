// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>
#include <memory>

#include "openvino/core/any.hpp"
#include "openvino/genai/continuous_batching_pipeline.hpp"

#include "model_desc.hpp"
#include "model_resolver.hpp"

namespace ov {
namespace genai {

enum class DecodingStrategyType { PLAIN, PROMPT_LOOKUP, STANDALONE_DRAFT, MTP, DFLASH, EAGLE3 };

enum class StrategyPropertySourceType {
    NONE,               ///< Implicit default (PLAIN without draft_model; STANDALONE_DRAFT with draft_model)
    PIPELINE_PROPERTY,  ///< Boolean property in pipeline properties (e.g. "prompt_lookup")
    DRAFT_PROPERTY,     ///< Boolean property in draft.properties (e.g. "mtp_mode", "dflash_mode", "eagle3_mode")
};

/**
 * @brief Declarative metadata and capability table for a ContinuousBatchingPipeline decoding strategy.
 *
 * A main model either takes token IDs or takes embeddings with an InputsEmbedder. Adding a new strategy adds an enum
 * value, one row in STRATEGY_REQUIREMENTS, and one StrategyDescriptor entry in strategy_factory.cpp — without editing
 * draft_model(), NPU constructor guards, or StrategyConfig fields.
 */
struct StrategyRequirements {
    DecodingStrategyType strategy;
    /// Stable snake_case identifier shared with tests/python_tests/speculative_decoding_cb/test_strategy_matrix.py.
    const char* key;
    const char* name;
    /// Where the boolean property that activates this strategy lives, if any.
    StrategyPropertySourceType property_source;
    /// Name of the boolean property in pipeline or draft properties, or nullptr when property_source is NONE.
    const char* flag_name;
    /// The error for a main model that takes token IDs, or nullptr when the strategy runs on it.
    const char* token_ids_error;
    /// The error for a main model that takes embeddings, or nullptr when the strategy runs on it.
    const char* embeddings_error;
    /// The error when NPU (stateful backend) is requested with this strategy, or nullptr when NPU has support.
    const char* npu_error;
};

constexpr StrategyRequirements STRATEGY_REQUIREMENTS[] = {
    {DecodingStrategyType::PLAIN, "plain", "plain", StrategyPropertySourceType::NONE, nullptr, nullptr, nullptr, nullptr},
    {DecodingStrategyType::PROMPT_LOOKUP,
     "prompt_lookup",
     "prompt lookup",
     StrategyPropertySourceType::PIPELINE_PROPERTY,
     "prompt_lookup",
     nullptr,
     nullptr,
     nullptr},
    {DecodingStrategyType::STANDALONE_DRAFT,
     "standalone_draft",
     "standalone draft",
     StrategyPropertySourceType::NONE,
     nullptr,
     nullptr,
     "Speculative decoding is not supported for models with embeddings",
     nullptr},
    {DecodingStrategyType::MTP,
     "mtp",
     "MTP",
     StrategyPropertySourceType::DRAFT_PROPERTY,
     "mtp_mode",
     nullptr,
     nullptr,
     nullptr},
    {DecodingStrategyType::DFLASH,
     "dflash",
     "DFlash",
     StrategyPropertySourceType::DRAFT_PROPERTY,
     "dflash_mode",
     nullptr,
     nullptr,
     "DFlash speculative decoding requires the Continuous Batching/Paged Attention backend on CPU or GPU; "
     "NPU is not supported."},
    {DecodingStrategyType::EAGLE3,
     "eagle3",
     "EAGLE3",
     StrategyPropertySourceType::DRAFT_PROPERTY,
     "eagle3_mode",
     nullptr,
     nullptr,
     nullptr},
};

/**
 * @brief Resolved strategy configuration and method-specific options extracted from pipeline properties.
 */
struct StrategyConfig {
    DecodingStrategyType strategy = DecodingStrategyType::PLAIN;
    ModelDesc draft;                             ///< draft.model is nullptr when there is no draft
    ov::Any method_options;                      ///< strategy-specific parsed RT info (e.g. DFlashRTInfo, Eagle3RTInfo, MtpRTInfo)
    ContinuousBatchingProperties cb_properties;  ///< continuous-batching engine properties stripped before sub-model compilation
};

/**
 * @brief The single place that registers draft metadata hooks, NPU capability guards, property extraction, and
 * implementation construction for ContinuousBatchingPipeline decoding strategies.
 *
 * It derives from ContinuousBatchingPipeline only to name its protected implementation classes and is never
 * instantiated.
 */
class ContinuousBatchingStrategyFactory : private ContinuousBatchingPipeline {
public:
    ContinuousBatchingStrategyFactory() = delete;

    static void apply_draft_rt_info(std::shared_ptr<ov::Model>& model,
                                    ov::AnyMap& plugin_config,
                                    const std::filesystem::path& draft_model_dir = {});

    static void reject_unsupported_npu_draft(bool is_npu_requested, const ov::AnyMap& properties);
    static void reject_unsupported_npu_draft(bool is_npu_requested, const GenAIProperties& genai_properties);

    /// Check mutual exclusion before backend dispatch without consuming properties or extracting method options.
    static DecodingStrategyType validate_strategy_flags(const GenAIProperties& genai_properties);

    static StrategyConfig resolve_strategy(GenAIProperties& genai_properties,
                                           const std::filesystem::path& main_model_dir);

    static StrategyConfig extract_config(ov::AnyMap& properties, const std::filesystem::path& main_model_dir);

    static void validate_model_input_type(DecodingStrategyType strategy, ModelInputType model_input_type);

    static std::shared_ptr<IContinuousBatchingPipeline> create(const ModelDesc& main, const StrategyConfig& config);

    static std::shared_ptr<IContinuousBatchingPipeline> create_from_resolved(
        ResolvedModel& resolved,
        const SchedulerConfig& scheduler_config,
        InputsEmbedder::ModalityFlags requested_modalities = InputsEmbedder::ModalityFlag::ALL);

    static std::unique_ptr<ContinuousBatchingPipeline> build_pipeline(
        ResolvedModel& resolved,
        const SchedulerConfig& scheduler_config,
        InputsEmbedder::ModalityFlags requested_modalities = InputsEmbedder::ModalityFlag::ALL);

    static ContinuousBatchingPipeline build_pipeline_value(
        ResolvedModel& resolved,
        const SchedulerConfig& scheduler_config,
        InputsEmbedder::ModalityFlags requested_modalities = InputsEmbedder::ModalityFlag::ALL);

private:
    struct StrategyDescriptor;
    static const StrategyDescriptor& descriptor_of(DecodingStrategyType strategy);
};

}  // namespace genai
}  // namespace ov

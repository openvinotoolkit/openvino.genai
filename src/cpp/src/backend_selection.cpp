// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "backend_selection.hpp"

#include "continuous_batching/strategy_factory.hpp"

namespace ov::genai {

namespace {

bool is_npu_requested_for_selection(const GenAIProperties& genai_properties, const std::string& device) {
    if (genai_properties.is_npu_requested || device == "NPU") {
        return true;
    }
    return genai_properties.draft.has_value() && genai_properties.draft->model != nullptr &&
           genai_properties.draft->device == "NPU";
}

void require_stateful_supported(bool supports_stateful) {
    OPENVINO_ASSERT(supports_stateful,
                    "LLMPipeline on a VLM / embeddings export (inputs_embeds) requires the PagedAttention ('PA') "
                    "continuous-batching backend; stateful ('SDPA' or NPU without NPUW_PA=YES) execution is not "
                    "supported. Set ATTENTION_BACKEND=\"PA\" or use VLMPipeline.");
}

}  // namespace

AttentionBackendSelection select_attention_backend(const GenAIProperties& genai_properties,
                                                   const std::string& device,
                                                   const ov::AnyMap& plugin_properties,
                                                   const AttentionBackendSelectionInput& input) {
    const SchedulerConfig scheduler_cfg =
        genai_properties.scheduler_config.value_or(utils::get_latency_oriented_scheduler_config());
    const bool npu_requested = is_npu_requested_for_selection(genai_properties, device);
    const bool supports_stateful =
        !(input.pipeline_type == GenAIPipelineType::LLM && input.model_input_type == ModelInputType::EMBEDDINGS);

    if (npu_requested) {
        ContinuousBatchingStrategyFactory::reject_unsupported_npu_draft(true, genai_properties);
    }
    ContinuousBatchingStrategyFactory::validate_strategy_flags(genai_properties);

    if (input.pipeline_type == GenAIPipelineType::LLM && device == "NPU") {
        const auto model_properties = utils::get_model_properties(plugin_properties, "language_model", device);
        if (utils::is_property_enabled(model_properties, "NPUW_PA")) {
            OPENVINO_ASSERT(!genai_properties.draft.has_value(),
                            "NPUW_PA=YES does not support speculative decoding. Remove the draft model or NPUW_PA.");
            OPENVINO_ASSERT(model_properties.count("NPU_USE_NPUW") == 0 || utils::is_npuw_enabled(model_properties),
                            "NPUW_PA=YES runs on NPUW, but NPU_USE_NPUW is NO. Remove NPU_USE_NPUW or NPUW_PA.");
            OPENVINO_ASSERT(genai_properties.attention_backend == PA_BACKEND,
                            "NPUW_PA=YES needs ATTENTION_BACKEND=PA, but ATTENTION_BACKEND is '",
                            genai_properties.attention_backend,
                            "'. Remove ATTENTION_BACKEND or set it to PA.");
            OPENVINO_ASSERT(input.flags.is_set(AttentionBackendFlag::PA_PLATFORM_SUPPORTED),
                            "Continuous batching backend requires PagedAttention operation support, which is available "
                            "on x86_64 or ARM64 platforms only");
            return {AttentionBackendType::NPUW_PA, scheduler_cfg};
        }

        const bool pa_backend_requested =
            genai_properties.attention_backend_set_by_user && genai_properties.attention_backend == PA_BACKEND;
        OPENVINO_ASSERT(!pa_backend_requested,
                        "ATTENTION_BACKEND=PA on NPU needs NPUW_PA=YES. Set NPUW_PA=YES, or remove ATTENTION_BACKEND "
                        "to use the stateful NPU pipeline.");
        OPENVINO_ASSERT(!genai_properties.scheduler_config.has_value(),
                        "A scheduler config on NPU needs NPUW_PA=YES. Set NPUW_PA=YES, or remove the scheduler "
                        "config to use the stateful NPU pipeline.");
        OPENVINO_ASSERT(!genai_properties.prompt_lookup,
                        "Prompt lookup on NPU needs NPUW_PA=YES. Set NPUW_PA=YES, or remove prompt_lookup "
                        "to use the stateful NPU pipeline.");
    }

    if (npu_requested) {
        if (input.pipeline_type == GenAIPipelineType::VLM) {
            OPENVINO_ASSERT(!genai_properties.scheduler_config.has_value(),
                            "scheduler_config should be removed for VLMPipeline initialization");
            OPENVINO_ASSERT(!genai_properties.draft.has_value(),
                            "Speculative decoding on NPU is not supported in VLMPipeline.");
            OPENVINO_ASSERT(!genai_properties.prompt_lookup,
                            "Prompt lookup on NPU is not supported in VLMPipeline.");
        } else if (input.pipeline_type == GenAIPipelineType::QWEN3_ASR) {
            OPENVINO_ASSERT(!genai_properties.explicitly_requires_paged_attention && !genai_properties.draft.has_value(),
                            "Qwen3-ASR NPU split export supports only the SDPA attention backend.");
        }
        require_stateful_supported(supports_stateful);
        return {AttentionBackendType::STATEFUL, scheduler_cfg};
    }

    if (genai_properties.draft.has_value() && genai_properties.attention_backend == SDPA_BACKEND) {
        OPENVINO_ASSERT(input.pipeline_type == GenAIPipelineType::LLM &&
                            input.flags.is_set(AttentionBackendFlag::GEMMA4_MTP_PAIR),
                        "Speculative decoding with the SDPA attention backend on non-NPU devices is only "
                        "supported for Gemma4 MTP model pairs. For other model pairs use the Paged Attention "
                        "backend (ATTENTION_BACKEND=\"PA\") or run on NPU.");
        require_stateful_supported(supports_stateful);
        return {AttentionBackendType::STATEFUL, scheduler_cfg};
    }

    const bool pa_supported = input.flags.is_set(AttentionBackendFlag::PA_PLATFORM_SUPPORTED);
    if (genai_properties.explicitly_requires_paged_attention) {
        OPENVINO_ASSERT(pa_supported,
                        "Continuous batching backend requires PagedAttention operation support, which is available on "
                        "x86_64 or ARM64 platforms only");
        return {AttentionBackendType::PAGED_ATTENTION_EXPLICIT, scheduler_cfg};
    }

    if (genai_properties.attention_backend == PA_BACKEND &&
        !input.flags.is_set(AttentionBackendFlag::MODEL_REQUIRES_SDPA)) {
        if (!supports_stateful) {
            OPENVINO_ASSERT(pa_supported,
                            "LLMPipeline on a VLM / embeddings export (inputs_embeds) requires PagedAttention "
                            "operation support, which is available on x86_64 or ARM64 platforms only");
            return {AttentionBackendType::PAGED_ATTENTION_EXPLICIT, scheduler_cfg};
        }
        if (pa_supported) {
            return {AttentionBackendType::PAGED_ATTENTION_WITH_FALLBACK, scheduler_cfg};
        }
        return {AttentionBackendType::STATEFUL, scheduler_cfg};
    }

    require_stateful_supported(supports_stateful);
    return {AttentionBackendType::STATEFUL, scheduler_cfg};
}

}  // namespace ov::genai

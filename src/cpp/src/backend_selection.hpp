// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <string>

#include "model_resolver.hpp"
#include "openvino/core/enum_mask.hpp"

namespace ov::genai {

enum class AttentionBackendType {
    NPUW_PA,                       // Continuous batching on NPU via NPUW_PA=YES
    STATEFUL,                      // Stateful / SDPA backend
    PAGED_ATTENTION_EXPLICIT,      // PagedAttention / continuous batching requested explicitly (no fallback)
    PAGED_ATTENTION_WITH_FALLBACK, // Default PagedAttention with fallback to STATEFUL on ov::Exception
};

enum class GenAIPipelineType {
    LLM,        // LLMPipeline: supports NPUW_PA and Gemma4 stateful MTP; STATEFUL supports TOKENS only
    VLM,        // VLMPipeline: NPU runs stateful VLMPipelineImpl; honours MODEL_REQUIRES_SDPA (e.g. LFM3_OMNI)
    QWEN3_ASR,  // Qwen3-ASR split export: NPU runs SDPA VLMPipeline adapter only
};

enum class AttentionBackendFlag : uint32_t {
    GEMMA4_MTP_PAIR = 1u << 0,        // Target+draft pair supports stateful SDPA Gemma4 MTP
    MODEL_REQUIRES_SDPA = 1u << 1,    // Model defaults to SDPA unless PA is explicitly requested (e.g. LFM3_OMNI)
    PA_PLATFORM_SUPPORTED = 1u << 2,  // Host architecture supports PagedAttention (x86_64 / ARM64)
    ALL = GEMMA4_MTP_PAIR | MODEL_REQUIRES_SDPA | PA_PLATFORM_SUPPORTED,
};
using AttentionBackendFlags = ov::EnumMask<AttentionBackendFlag>;

inline AttentionBackendFlags default_attention_backend_flags() {
    AttentionBackendFlags flags;
#if defined(OPENVINO_ARCH_X86_64) || defined(OPENVINO_ARCH_ARM64)
    flags.set(AttentionBackendFlag::PA_PLATFORM_SUPPORTED);
#endif
    return flags;
}

struct AttentionBackendSelectionInput {
    GenAIPipelineType pipeline_type = GenAIPipelineType::LLM;
    ModelInputType model_input_type = ModelInputType::TOKENS;
    AttentionBackendFlags flags = default_attention_backend_flags();
};

struct AttentionBackendSelection {
    AttentionBackendType type = AttentionBackendType::STATEFUL;
    SchedulerConfig scheduler_config;
};

/**
 * @brief Shared backend-selection decision function for LLMPipeline, VLMPipeline, and Qwen3-ASR split pipelines.
 *
 * Centralizes NPU detection (`is_npu_requested`), `NPUW_PA` validation, `STRATEGY_REQUIREMENTS` NPU draft rejection,
 * stateful Gemma4 MTP routing, `MODEL_REQUIRES_SDPA` handling, and rejection of invalid stateful fallbacks on
 * `LLMPipeline` with `ModelInputType::EMBEDDINGS` (`inputs_embeds`) exports.
 */
AttentionBackendSelection select_attention_backend(
    const GenAIProperties& genai_properties,
    const std::string& device,
    const ov::AnyMap& plugin_properties,
    const AttentionBackendSelectionInput& input = AttentionBackendSelectionInput{});

}  // namespace ov::genai

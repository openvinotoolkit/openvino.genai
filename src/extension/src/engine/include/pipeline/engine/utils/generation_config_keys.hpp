// Copyright (C) 2026 Intel Corporation

#pragma once

#include <array>
#include <string_view>

namespace ov {
namespace pipeline {
namespace utils {

// Keep this list synchronized with the keys read by
// ov::genai::GenerationConfig::update_generation_config() in the pinned OpenVINO GenAI submodule.
inline constexpr std::array<std::string_view, 40> kSupportedGenerationConfigKeys = {
    "eos_token_id",
    "max_new_tokens",
    "max_length",
    "ignore_eos",
    "min_new_tokens",
    "stop_strings",
    "include_stop_str_in_output",
    "stop_token_ids",
    "echo",
    "logprobs",
    "num_return_sequences",
    "adapters",
    "apply_chat_template",
    "return_omni_outputs",
    "stream_prefill_hidden_states",
    "allow_prefix_cache_with_omni_outputs",
    "frequency_penalty",
    "presence_penalty",
    "repetition_penalty",
    "num_beam_groups",
    "num_beams",
    "diversity_penalty",
    "length_penalty",
    "stop_criteria",
    "no_repeat_ngram_size",
    "do_sample",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "rng_seed",
    "assistant_confidence_threshold",
    "num_assistant_tokens",
    "max_ngram_size",
    "structured_output_config",
    "parsers",
    "pruning_ratio",
    "relevance_weight",
    "branching_factor",
    "tree_depth",
};

constexpr bool is_supported_generation_config_key(std::string_view key) {
    for (const std::string_view supported_key : kSupportedGenerationConfigKeys) {
        if (key == supported_key) {
            return true;
        }
    }
    return false;
}

}  // namespace utils
}  // namespace pipeline
}  // namespace ov

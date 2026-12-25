// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once


#include <limits>

#include "llm/pipeline_base.hpp"
#include "lm_encoding.hpp"
#include "sampling/sampler.hpp"
#include "utils.hpp"

namespace ov::genai {

class StatefulLLMPipeline final : public LLMPipelineImplBase {
    ov::InferRequest m_model_runner;
    Sampler m_sampler;

    // History of the last generate(ChatHistory) call whose tokens are kept in the KV cache
    ChatHistory m_history;
    // if True, full history will be used as prompt on each chat generation
    bool m_use_full_chat_history = false;
    size_t m_max_prompt_len = std::numeric_limits<size_t>::max();
    bool m_is_npu = false;
    // include reflection of tokens contained in the kv cache and amount of tokens, which are needed to trim from kv cache on the next step of chat
    utils::CacheState m_cache_state;

    // True when the NPU plugin applies continuous prefill to this compiled model. Chat turns
    // then negotiate a keep through the NPUW stored tokens state and send only the delta
    // instead of the full history.
    bool m_npu_continuous_prefill = false;

    void reset_state();
    void drop_cached_history();

    // Picks continuous prefill or full chat history on NPU, once the compiled model exists.
    void init_npu_chat_mode(const ov::CompiledModel& compiled_model);
    // Proposes the post-alignment common prefix to the plugin, reads the grant back
    // and resizes the cache state to it, so slicing happens at the granted value.
    // When nothing is kept it resets the request, so the turn is a full prefill.
    void negotiate_npu_history_reuse(size_t full_history_len);

    EncodedResults generate_tokens(
        const EncodedInputs& inputs,
        OptionalGenerationConfig generation_config,
        StreamerVariant streamer,
        const bool continue_history
    );
public:

    StatefulLLMPipeline(
        const ov::InferRequest& request,
        const ov::genai::Tokenizer& tokenizer,
        OptionalGenerationConfig generation_config = std::nullopt
    );

    StatefulLLMPipeline(
        const std::filesystem::path& models_path,
        const ov::genai::Tokenizer& tokenizer,
        const std::string& device,
        const ov::AnyMap& plugin_config
    );

    StatefulLLMPipeline(
        const std::shared_ptr<ov::Model>& model,
        const ov::genai::Tokenizer& tokenizer,
        const std::string& device,
        const ov::AnyMap& config,
        const ov::genai::GenerationConfig& generation_config
    );

    StatefulLLMPipeline(
        const std::filesystem::path& models_path,
        const std::string& device,
        const ov::AnyMap& plugin_config
    );

    DecodedResults generate(
        StringInputs inputs,
        OptionalGenerationConfig generation_config,
        StreamerVariant streamer
    ) override;

    DecodedResults generate(
        const ChatHistory& history,
        OptionalGenerationConfig generation_config,
        StreamerVariant streamer
    ) override;

    EncodedResults generate(
        const EncodedInputs& inputs,
        OptionalGenerationConfig generation_config,
        StreamerVariant streamer
    ) override;

    GenerationConfig resolve_generation_config(OptionalGenerationConfig generation_config) const;

    DecodedResults get_decoded_results(
        TokenizedInputs encoded_input,
        OptionalGenerationConfig generation_config,
        StreamerVariant streamer,
        std::chrono::steady_clock::time_point start_time,
        std::chrono::steady_clock::time_point tokenization_start_time,
        std::optional<float> chat_template_duration_us,
        const bool continue_history
    );

    ~StatefulLLMPipeline();
};

} // namespace ov::genai

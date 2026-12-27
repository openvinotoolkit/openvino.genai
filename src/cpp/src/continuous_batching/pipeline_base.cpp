// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "continuous_batching/pipeline_base.hpp"
#include "generation_stream.hpp"

#include <algorithm>
#include <limits>
#include <utility>

#include "visual_language/chat_history_state.hpp"
#include "visual_language/vlm_chat_context.hpp"
#include "visual_language/vlm_utils.hpp"

namespace {

using ov::genai::InternalGenerationResult;

std::vector<ov::genai::GenerationResult> to_generation_results(
    std::vector<InternalGenerationResult>&& internal) {
    std::vector<ov::genai::GenerationResult> results;
    results.reserve(internal.size());
    for (auto& item : internal) {
        ov::genai::GenerationResult result;
        result.m_request_id = item.request_id;
        result.m_generation_ids = std::move(item.texts);
        result.m_scores = std::move(item.scores);
        result.m_finish_reasons = std::move(item.finish_reasons);
        result.m_status = item.status;
        result.perf_metrics = static_cast<ov::genai::PerfMetrics&&>(std::move(item.perf_metrics));
        result.extended_perf_metrics = std::move(item.extended_perf_metrics);
        results.push_back(std::move(result));
    }
    return results;
}

std::vector<ov::genai::VLMDecodedResults> to_vlm_decoded_results(
    std::vector<InternalGenerationResult>&& internal) {
    std::vector<ov::genai::VLMDecodedResults> results;
    results.reserve(internal.size());
    for (auto& item : internal) {
        ov::genai::utils::assert_request_was_scheduled(item.status, item.request_id);
        ov::genai::VLMDecodedResults result;
        result.texts = std::move(item.texts);
        result.scores = std::move(item.scores);
        result.finish_reasons = std::move(item.finish_reasons);
        result.perf_metrics = std::move(item.perf_metrics);
        result.extended_perf_metrics = std::move(item.extended_perf_metrics);
        result.intermediate_hidden_states = std::move(item.intermediate_hidden_states);
        result.full_token_ids = std::move(item.full_token_ids);
        results.push_back(std::move(result));
    }
    return results;
}

// _fill_prompt_log_probs() reads the prompt token ids for echo, the sampler for the repetition penalty and n-gram ban.
bool reads_prompt_ids(const ov::genai::GenerationConfig& config) {
    const bool bans_ngrams =
        config.no_repeat_ngram_size > 0 && config.no_repeat_ngram_size != std::numeric_limits<size_t>::max();
    return config.echo || config.repetition_penalty != 1.0f || bans_ngrams;
}

}  // namespace

namespace ov::genai {

std::vector<InternalGenerationResult>
ContinuousBatchingPipeline::IContinuousBatchingPipeline::decode_results(
    std::vector<EncodedGenerationResult>&& encoded_results,
    std::vector<VLMPerfMetrics>&& frontend_metrics,
    const std::vector<GenerationConfig>& sampling_params,
    std::chrono::steady_clock::time_point generate_start_time) {
    OPENVINO_ASSERT(encoded_results.size() == frontend_metrics.size(),
                    "Number of encoded results must match frontend metrics.");
    OPENVINO_ASSERT(encoded_results.size() == sampling_params.size(),
                    "Number of encoded results must match sampling params.");

    std::vector<InternalGenerationResult> results;
    results.reserve(encoded_results.size());
    for (size_t i = 0; i < encoded_results.size(); ++i) {
        auto& encoded = encoded_results[i];
        InternalGenerationResult item;
        item.request_id = encoded.m_request_id;
        item.status = encoded.m_status;
        item.scores = std::move(encoded.m_scores);
        item.finish_reasons = std::move(encoded.m_finish_reasons);
        item.perf_metrics = VLMPerfMetrics(std::move(encoded.perf_metrics));
        item.extended_perf_metrics = std::move(encoded.extended_perf_metrics);

        item.perf_metrics.vlm_raw_metrics = std::move(frontend_metrics[i].vlm_raw_metrics);
        item.perf_metrics.raw_metrics.tokenization_durations =
            std::move(frontend_metrics[i].raw_metrics.tokenization_durations);
        item.perf_metrics.raw_metrics.chat_template_durations =
            std::move(frontend_metrics[i].raw_metrics.chat_template_durations);
        item.perf_metrics.raw_metrics.detokenization_durations =
            std::move(frontend_metrics[i].raw_metrics.detokenization_durations);

        item.texts.reserve(encoded.m_generation_ids.size());
        for (size_t idx = 0; idx < encoded.m_generation_ids.size(); ++idx) {
            const auto decode_start = std::chrono::steady_clock::now();
            item.texts.push_back(m_tokenizer.decode(encoded.m_generation_ids.at(idx)));
            PerfMetrics::emplace_duration(item.perf_metrics.raw_metrics.detokenization_durations, decode_start);
        }

        // Propagate hidden states for speech generation (Qwen3-Omni). The outer vectors are always
        // sized to num_return_sequences and full_token_ids is filled unconditionally, so gate on the
        // request flag rather than emptiness to keep text-only results free of speech-only payload.
        if (sampling_params[i].return_omni_outputs) {
            item.intermediate_hidden_states = std::move(encoded.m_intermediate_hidden_states);
            item.full_token_ids = std::move(encoded.m_full_token_ids);
        }

        // The same perf metrics for each sequence, only frontend/detokenization durations differ.
        item.perf_metrics.raw_metrics.generate_durations.clear();
        PerfMetrics::emplace_duration(item.perf_metrics.raw_metrics.generate_durations, generate_start_time);
        item.perf_metrics.m_evaluated = false;
        item.perf_metrics.evaluate_statistics(generate_start_time);

        results.push_back(std::move(item));
    }
    return results;
}

const std::shared_ptr<IInputFrontend>&
ContinuousBatchingPipeline::IContinuousBatchingPipeline::ensure_frontend() const {
    const ModelInputType desired_type = m_inputs_embedder ? ModelInputType::EMBEDDINGS : ModelInputType::TOKENS;
    if (!m_frontend || m_frontend->get_input_type() != desired_type) {
        m_frontend = IInputFrontend::create(m_tokenizer, m_inputs_embedder);
    }
    return m_frontend;
}

std::shared_ptr<TokenInputFrontend>
ContinuousBatchingPipeline::IContinuousBatchingPipeline::ensure_token_frontend() const {
    auto frontend = std::dynamic_pointer_cast<TokenInputFrontend>(ensure_frontend());
    OPENVINO_ASSERT(frontend, "Expected TokenInputFrontend on token-ID pipeline.");
    return frontend;
}

std::shared_ptr<EmbeddingsInputFrontend>
ContinuousBatchingPipeline::IContinuousBatchingPipeline::ensure_embeddings_frontend() const {
    auto frontend = std::dynamic_pointer_cast<EmbeddingsInputFrontend>(ensure_frontend());
    OPENVINO_ASSERT(frontend, "Expected EmbeddingsInputFrontend on embeddings pipeline.");
    return frontend;
}

bool ContinuousBatchingPipeline::IContinuousBatchingPipeline::needs_text_only_prompt_embeddings(
    const GenerationConfig&) const {
    return false;
}

std::vector<PreparedPrompt> ContinuousBatchingPipeline::IContinuousBatchingPipeline::pack_prepared_prompts(
    const std::vector<ov::Tensor>& input_ids,
    const std::optional<std::vector<std::pair<ov::Tensor, std::optional<int64_t>>>>& position_ids,
    const std::optional<std::vector<ov::Tensor>>& prompt_ids,
    const std::optional<std::vector<std::unordered_map<std::string, ov::Tensor>>>& lm_extra_inputs_list) {
    if (position_ids.has_value()) {
        OPENVINO_ASSERT(position_ids->size() == input_ids.size(), "position_ids size must match input_ids size.");
    }
    if (lm_extra_inputs_list.has_value()) {
        OPENVINO_ASSERT(lm_extra_inputs_list->size() == input_ids.size(),
                        "lm_extra_inputs_list size must match input_ids size.");
    }

    std::vector<PreparedPrompt> prompts;
    prompts.reserve(input_ids.size());
    for (size_t i = 0; i < input_ids.size(); ++i) {
        PreparedPrompt item;
        item.inputs = input_ids[i];
        if (prompt_ids.has_value() && i < prompt_ids->size()) {
            item.prompt_ids = (*prompt_ids)[i];
        }
        if (position_ids.has_value()) {
            item.position_ids = (*position_ids)[i];
        }
        if (lm_extra_inputs_list.has_value()) {
            item.lm_extra_inputs = (*lm_extra_inputs_list)[i];
        }
        prompts.push_back(std::move(item));
    }
    return prompts;
}

GenerationHandle ContinuousBatchingPipeline::IContinuousBatchingPipeline::add_prepared_request(
    uint64_t request_id,
    const PreparedPrompt& prompt,
    const GenerationConfig& sampling_params) {
    std::optional<PreparedPrompt::ExtraInputs> extra_inputs;
    if (!prompt.lm_extra_inputs.empty()) {
        extra_inputs = prompt.lm_extra_inputs;
    }
    return add_request(request_id, prompt.inputs, sampling_params, prompt.prompt_ids, std::move(extra_inputs));
}

GenerationConfig ContinuousBatchingPipeline::IContinuousBatchingPipeline::get_config() const {
    return m_generation_config;
}

void ContinuousBatchingPipeline::IContinuousBatchingPipeline::set_config(const GenerationConfig& config) {
    m_generation_config = config;
}

std::optional<AdapterConfig> ContinuousBatchingPipeline::IContinuousBatchingPipeline::get_pipeline_adapters() const {
    return m_generation_config.adapters;
}

PipelineMetrics ContinuousBatchingPipeline::IContinuousBatchingPipeline::get_metrics() const {
    return m_pipeline_metrics;
}

Tokenizer ContinuousBatchingPipeline::IContinuousBatchingPipeline::get_tokenizer() {
    return m_tokenizer;
}

std::vector<GenerationResult> ContinuousBatchingPipeline::IContinuousBatchingPipeline::generate(
    const std::vector<std::string>& prompts,
    std::vector<ov::genai::GenerationConfig> sampling_params,
    const StreamerVariant& streamer) {
    std::for_each(sampling_params.begin(), sampling_params.end(), utils::assert_no_token_logprobs_for_text);
    if (m_model_input_type == ModelInputType::EMBEDDINGS) {
        // TODO: remove this code and within model runner add check: if sequence group type is tokens,
        // but embedding model is available => compute embeddings first, then pass to LLM
        const std::vector<std::vector<ov::Tensor>> no_media(prompts.size());
        const std::vector<std::vector<VideoMetadata>> no_videos_metadata(prompts.size());
        return to_generation_results(generate_on_embeddings_path(prompts,
                                                                 no_media,
                                                                 no_media,
                                                                 no_videos_metadata,
                                                                 no_media,
                                                                 sampling_params,
                                                                 streamer,
                                                                 nullptr));
    }
    std::vector<PreparedPrompt> prepared_prompts;
    auto start_time = std::chrono::steady_clock::now();

    std::vector<VLMPerfMetrics> frontend_metrics(prompts.size());
    auto token_frontend = ensure_token_frontend();
    static ManualTimer timer("tokenize");
    prepared_prompts.reserve(prompts.size());
    timer.start();
    for (size_t i = 0; i < prompts.size(); i++) {
        prepared_prompts.push_back(
            token_frontend->prepare_prompt(prompts[i], {}, {}, {}, {}, sampling_params.at(i), frontend_metrics[i]));
    }
    timer.end();

    return to_generation_results(decode_results(
        generate_prepared(prepared_prompts, sampling_params, streamer),
        std::move(frontend_metrics),
        sampling_params,
        start_time));
}

std::vector<GenerationResult> ContinuousBatchingPipeline::IContinuousBatchingPipeline::generate(
    const std::vector<ChatHistory>& histories,
    const std::vector<ov::genai::GenerationConfig>& sampling_params,
    const StreamerVariant& streamer) {
    OPENVINO_ASSERT(histories.size() == sampling_params.size(), "Number of histories must match sampling params");
    std::for_each(sampling_params.begin(), sampling_params.end(), utils::assert_no_token_logprobs_for_text);
    OPENVINO_ASSERT(!m_tokenizer.get_chat_template().empty(),
                    "Chat template must not be empty when using ChatHistory in generate method.");

    if (m_model_input_type == ModelInputType::EMBEDDINGS) {
        // TODO: remove this code and within model runner add check: if sequence group type is tokens,
        // but embedding model is available => compute embeddings first, then pass to LLM
        const std::vector<std::vector<ov::Tensor>> no_media(histories.size());
        const std::vector<std::vector<VideoMetadata>> no_videos_metadata(histories.size());
        return to_generation_results(generate_on_embeddings_path(histories,
                                                                 no_media,
                                                                 no_media,
                                                                 no_videos_metadata,
                                                                 no_media,
                                                                 sampling_params,
                                                                 streamer,
                                                                 nullptr));
    }

    auto start_time = std::chrono::steady_clock::now();

    std::vector<PreparedPrompt> prepared_prompts;
    prepared_prompts.reserve(histories.size());

    std::vector<VLMPerfMetrics> frontend_metrics(histories.size());
    auto token_frontend = ensure_token_frontend();

    static ManualTimer timer("tokenize");
    timer.start();

    for (size_t i = 0; i < histories.size(); i++) {
        prepared_prompts.push_back(
            token_frontend->prepare_chat_history(histories[i], sampling_params[i], frontend_metrics[i]));
    }

    timer.end();

    return to_generation_results(decode_results(
        generate_prepared(prepared_prompts, sampling_params, streamer),
        std::move(frontend_metrics),
        sampling_params,
        start_time));
}

std::vector<VLMDecodedResults> ContinuousBatchingPipeline::IContinuousBatchingPipeline::generate(
    const std::vector<std::string>& prompts,
    const std::vector<std::vector<ov::Tensor>>& images_vector,
    const std::vector<GenerationConfig>& sampling_params,
    const StreamerVariant& streamer) {
    const std::vector<std::vector<ov::Tensor>> empty_videos_vector(prompts.size());
    return generate(prompts, images_vector, empty_videos_vector, sampling_params, streamer);
}

std::vector<VLMDecodedResults>
ContinuousBatchingPipeline::IContinuousBatchingPipeline::generate(
    const std::vector<std::string>& prompts,
    const std::vector<std::vector<ov::Tensor>>& images_vector,
    const std::vector<std::vector<ov::Tensor>>& videos_vector,
    const std::vector<GenerationConfig>& sampling_params,
    const StreamerVariant& streamer
) {
    const std::vector<std::vector<VideoMetadata>> empty_videos_metadata_vector(prompts.size());
    return generate(prompts, images_vector, videos_vector, empty_videos_metadata_vector, sampling_params, streamer);
}

std::vector<VLMDecodedResults>
ContinuousBatchingPipeline::IContinuousBatchingPipeline::generate(
    const std::vector<std::string>& prompts,
    const std::vector<std::vector<ov::Tensor>>& images_vector,
    const std::vector<std::vector<ov::Tensor>>& videos_vector,
    const std::vector<std::vector<VideoMetadata>>& videos_metadata_vector,
    const std::vector<std::vector<ov::Tensor>>& audios_vector,
    const std::vector<GenerationConfig>& sampling_params,
    const StreamerVariant& streamer,
    std::shared_ptr<OmniStreamerBase> omni_streamer
) {
    return to_vlm_decoded_results(generate_on_embeddings_path(prompts,
                                                              images_vector,
                                                              videos_vector,
                                                              videos_metadata_vector,
                                                              audios_vector,
                                                              sampling_params,
                                                              streamer,
                                                              std::move(omni_streamer)));
}

std::vector<InternalGenerationResult>
ContinuousBatchingPipeline::IContinuousBatchingPipeline::generate_on_embeddings_path(
    const std::vector<std::string>& prompts,
    const std::vector<std::vector<ov::Tensor>>& images_vector,
    const std::vector<std::vector<ov::Tensor>>& videos_vector,
    const std::vector<std::vector<VideoMetadata>>& videos_metadata_vector,
    const std::vector<std::vector<ov::Tensor>>& audios_vector,
    const std::vector<GenerationConfig>& sampling_params,
    const StreamerVariant& streamer,
    std::shared_ptr<OmniStreamerBase> omni_streamer) {
    PendingOmniStreamerGuard bridge_guard{omni_streamer};
    auto generate_start_time = std::chrono::steady_clock::now();
    OPENVINO_ASSERT(m_model_input_type == ModelInputType::EMBEDDINGS);

    OPENVINO_ASSERT(prompts.size() == sampling_params.size(),
        "Number of prompts should be equal to the number of generation configs.");
    std::for_each(sampling_params.begin(), sampling_params.end(), utils::assert_no_token_logprobs_for_text);
    OPENVINO_ASSERT(prompts.size() == images_vector.size() && prompts.size() == videos_vector.size(),
        "Number of prompts should be equal to the number of images and videos vectors.");
    OPENVINO_ASSERT(prompts.size() == videos_metadata_vector.size(),
        "Number of prompts should be equal to the number of videos metadata vector.");
    OPENVINO_ASSERT(prompts.size() == audios_vector.size(),
        "Number of prompts should be equal to the number of audios vector.");

    std::vector<PreparedPrompt> prepared_prompts;
    prepared_prompts.reserve(prompts.size());

    std::vector<VLMPerfMetrics> vlm_perf_metrics(prompts.size());
    bool recalculate_merged_embeddings = images_vector.size() > 0 || videos_vector.size() > 0;

    const auto& generation_config = sampling_params[0];
    // Set visual token pruning configuration
    m_inputs_embedder->set_vision_token_pruning_config(generation_config.pruning_ratio,
                                                       generation_config.relevance_weight);
    m_inputs_embedder->set_adapters(generation_config.adapters);
    auto embeddings_frontend = ensure_embeddings_frontend();
    // Every request carries its full prompt, so the embedder keeps no tokens from earlier calls.
    m_inputs_embedder->get_cache_state().reset_state();

    for (size_t i = 0; i < prompts.size(); i++) {
        PromptPrepareConfig opts;
        opts.need_text_only_embeds = needs_text_only_prompt_embeddings(sampling_params[i]);
        opts.deep_copy_extra_inputs = true;
        opts.recalculate_merged_embeddings = recalculate_merged_embeddings;

        prepared_prompts.push_back(embeddings_frontend->prepare_prompt(
            prompts[i],
            images_vector[i],
            videos_vector[i],
            videos_metadata_vector[i],
            audios_vector[i],
            sampling_params[i],
            vlm_perf_metrics[i],
            opts));
    }
    std::vector<EncodedGenerationResult> encoded_results;
    if (omni_streamer) {
        encoded_results = generate_prepared_with_omni_streamer(prepared_prompts,
                                                               sampling_params,
                                                               streamer,
                                                               std::exchange(omni_streamer, nullptr));
    } else {
        encoded_results = generate_prepared(prepared_prompts, sampling_params, streamer);
    }
    return decode_results(std::move(encoded_results), std::move(vlm_perf_metrics), sampling_params, generate_start_time);
}

std::vector<VLMDecodedResults>
ContinuousBatchingPipeline::IContinuousBatchingPipeline::generate(
    const std::vector<ChatHistory>& histories,
    const std::vector<std::vector<ov::Tensor>>& images_vector,
    const std::vector<GenerationConfig>& sampling_params,
    const StreamerVariant& streamer
) {
    const std::vector<std::vector<ov::Tensor>> empty_videos_vector(histories.size());
    return generate(histories, images_vector, empty_videos_vector, sampling_params, streamer);
}

std::vector<VLMDecodedResults>
ContinuousBatchingPipeline::IContinuousBatchingPipeline::generate(
    const std::vector<ChatHistory>& histories,
    const std::vector<std::vector<ov::Tensor>>& images_vector,
    const std::vector<std::vector<ov::Tensor>>& videos_vector,
    const std::vector<GenerationConfig>& sampling_params,
    const StreamerVariant& streamer
) {
    const std::vector<std::vector<VideoMetadata>> empty_videos_metadata_vector(histories.size());
    return generate(histories, images_vector, videos_vector, empty_videos_metadata_vector, sampling_params, streamer);
}

std::vector<VLMDecodedResults>
ContinuousBatchingPipeline::IContinuousBatchingPipeline::generate(
    const std::vector<std::string>& prompts,
    const std::vector<std::vector<ov::Tensor>>& images_vector,
    const std::vector<std::vector<ov::Tensor>>& videos_vector,
    const std::vector<std::vector<VideoMetadata>>& videos_metadata_vector,
    const std::vector<GenerationConfig>& sampling_params,
    const StreamerVariant& streamer
) {
    const std::vector<std::vector<ov::Tensor>> no_audios(prompts.size());
    return generate(prompts,
                    images_vector,
                    videos_vector,
                    videos_metadata_vector,
                    no_audios,
                    sampling_params,
                    streamer);
}

std::vector<VLMDecodedResults>
ContinuousBatchingPipeline::IContinuousBatchingPipeline::generate(
    const std::vector<ChatHistory>& histories,
    const std::vector<std::vector<ov::Tensor>>& images_vector,
    const std::vector<std::vector<ov::Tensor>>& videos_vector,
    const std::vector<std::vector<VideoMetadata>>& videos_metadata_vector,
    const std::vector<GenerationConfig>& sampling_params,
    const StreamerVariant& streamer
) {
    const std::vector<std::vector<ov::Tensor>> no_audios(histories.size());
    return generate(histories,
                    images_vector,
                    videos_vector,
                    videos_metadata_vector,
                    no_audios,
                    sampling_params,
                    streamer);
}

std::vector<EncodedGenerationResult> ContinuousBatchingPipeline::IContinuousBatchingPipeline::generate_from_token_ids(
    const std::vector<ov::Tensor>& input_ids,
    const std::vector<GenerationConfig>& sampling_params,
    const StreamerVariant& streamer) {
    const auto generate_start_time = std::chrono::steady_clock::now();
    OPENVINO_ASSERT(m_model_input_type == ModelInputType::EMBEDDINGS);
    OPENVINO_ASSERT(input_ids.size() == sampling_params.size(),
                    "Number of prompts should be equal to the number of generation configs.");

    std::vector<PreparedPrompt> prepared_prompts;
    prepared_prompts.reserve(input_ids.size());
    {
        std::lock_guard<std::mutex> lock(m_embeddings_mutex);
        auto embeddings_frontend = ensure_embeddings_frontend();
        if (!sampling_params.empty()) {
            m_inputs_embedder->set_adapters(sampling_params[0].adapters);
        }
        for (size_t i = 0; i < input_ids.size(); ++i) {
            VLMPerfMetrics unused_vlm_metrics;
            PromptPrepareConfig opts;
            opts.capture_prompt_ids = true;
            opts.need_text_only_embeds = needs_text_only_prompt_embeddings(sampling_params[i]);
            opts.deep_copy_extra_inputs = true;
            prepared_prompts.push_back(
                embeddings_frontend->prepare_token_ids(input_ids[i], sampling_params[i], unused_vlm_metrics, opts));
        }
    }

    std::vector<EncodedGenerationResult> encoded_results =
        generate_prepared(prepared_prompts, sampling_params, streamer);
    for (size_t i = 0; i < encoded_results.size(); ++i) {
        encoded_results[i].perf_metrics.raw_metrics.generate_durations.clear();
        PerfMetrics::emplace_duration(encoded_results[i].perf_metrics.raw_metrics.generate_durations,
                                      generate_start_time);
        encoded_results[i].perf_metrics.m_evaluated = false;
        encoded_results[i].perf_metrics.evaluate_statistics(generate_start_time);
    }
    return encoded_results;
}

GenerationHandle ContinuousBatchingPipeline::IContinuousBatchingPipeline::add_request_from_token_ids(
    uint64_t request_id,
    const ov::Tensor& input_ids,
    GenerationConfig sampling_params) {
    OPENVINO_ASSERT(m_model_input_type == ModelInputType::EMBEDDINGS, "Model doesn't support embeddings.");
    ov::genai::VLMPerfMetrics metrics;
    GenerationHandle handle;
    {
        std::lock_guard<std::mutex> lock(m_embeddings_mutex);
        auto embeddings_frontend = ensure_embeddings_frontend();
        PromptPrepareConfig opts;
        opts.capture_prompt_ids = true;
        opts.need_text_only_embeds = needs_text_only_prompt_embeddings(sampling_params);
        opts.deep_copy_extra_inputs = false;
        PreparedPrompt prepared =
            embeddings_frontend->prepare_token_ids(input_ids, sampling_params, metrics, opts);
        handle = add_prepared_request(request_id, prepared, sampling_params);
        handle->m_generation_stream->set_vlm_perf_metrics(std::move(metrics));
    }
    return handle;
}

namespace {

constexpr char OMNI_STREAMER_UNSUPPORTED_BACKEND[] =
    "Streaming the thinker's output to a talker is supported only by the plain continuous batching "
    "backend; disable speculative decoding, prompt lookup, Eagle3, DFlash and MTP";

}  // namespace

std::vector<EncodedGenerationResult>
ContinuousBatchingPipeline::IContinuousBatchingPipeline::generate_prepared_with_omni_streamer(
    const std::vector<PreparedPrompt>& prompts,
    const std::vector<GenerationConfig>& sampling_params,
    const StreamerVariant& streamer,
    std::shared_ptr<OmniStreamerBase> omni_streamer) {
    PendingOmniStreamerGuard bridge_guard{omni_streamer};
    OPENVINO_ASSERT(!omni_streamer, OMNI_STREAMER_UNSUPPORTED_BACKEND);
    return generate_prepared(prompts, sampling_params, streamer);
}

std::vector<EncodedGenerationResult>
ContinuousBatchingPipeline::IContinuousBatchingPipeline::generate(
    const std::vector<ov::Tensor>& input_ids,
    const std::vector<GenerationConfig>& sampling_params,
    const StreamerVariant& streamer,
    const std::optional<std::vector<std::pair<ov::Tensor, std::optional<int64_t>>>>& position_ids,
    const std::optional<std::vector<ov::Tensor>>& prompt_ids,
    const std::optional<std::vector<std::unordered_map<std::string, ov::Tensor>>>& lm_extra_inputs_list) {
    return generate_prepared(
        pack_prepared_prompts(input_ids, position_ids, prompt_ids, lm_extra_inputs_list),
        sampling_params,
        streamer);
}

std::vector<EncodedGenerationResult>
ContinuousBatchingPipeline::IContinuousBatchingPipeline::generate_with_omni_streamer(
    const std::vector<ov::Tensor>& input_ids,
    const std::vector<GenerationConfig>& sampling_params,
    const StreamerVariant& streamer,
    std::shared_ptr<OmniStreamerBase> omni_streamer,
    const std::optional<std::vector<std::pair<ov::Tensor, std::optional<int64_t>>>>& position_ids,
    const std::optional<std::vector<ov::Tensor>>& prompt_ids,
    const std::optional<std::vector<std::unordered_map<std::string, ov::Tensor>>>& lm_extra_inputs_list
) {
    return generate_prepared_with_omni_streamer(
        pack_prepared_prompts(input_ids, position_ids, prompt_ids, lm_extra_inputs_list),
        sampling_params,
        streamer,
        std::move(omni_streamer));
}

std::vector<VLMDecodedResults>
ContinuousBatchingPipeline::IContinuousBatchingPipeline::generate(
    const std::vector<ChatHistory>& histories,
    const std::vector<std::vector<ov::Tensor>>& images_vector,
    const std::vector<std::vector<ov::Tensor>>& videos_vector,
    const std::vector<std::vector<VideoMetadata>>& videos_metadata_vector,
    const std::vector<std::vector<ov::Tensor>>& audios_vector,
    const std::vector<GenerationConfig>& sampling_params,
    const StreamerVariant& streamer,
    std::shared_ptr<OmniStreamerBase> omni_streamer
) {
    return to_vlm_decoded_results(generate_on_embeddings_path(histories,
                                                              images_vector,
                                                              videos_vector,
                                                              videos_metadata_vector,
                                                              audios_vector,
                                                              sampling_params,
                                                              streamer,
                                                              std::move(omni_streamer)));
}

std::vector<InternalGenerationResult>
ContinuousBatchingPipeline::IContinuousBatchingPipeline::generate_on_embeddings_path(
    const std::vector<ChatHistory>& histories,
    const std::vector<std::vector<ov::Tensor>>& images_vector,
    const std::vector<std::vector<ov::Tensor>>& videos_vector,
    const std::vector<std::vector<VideoMetadata>>& videos_metadata_vector,
    const std::vector<std::vector<ov::Tensor>>& audios_vector,
    const std::vector<GenerationConfig>& sampling_params,
    const StreamerVariant& streamer,
    std::shared_ptr<OmniStreamerBase> omni_streamer
) {
    PendingOmniStreamerGuard bridge_guard{omni_streamer};
    auto generate_start_time = std::chrono::steady_clock::now();
    OPENVINO_ASSERT(m_model_input_type == ModelInputType::EMBEDDINGS);
    OPENVINO_ASSERT(histories.size() == sampling_params.size(),
        "Number of chat histories should be equal to the number of generation configs.");
    std::for_each(sampling_params.begin(), sampling_params.end(), utils::assert_no_token_logprobs_for_text);
    OPENVINO_ASSERT(histories.size() == images_vector.size() && histories.size() == videos_vector.size(),
        "Number of chat histories should be equal to the number of images and videos vectors."
    );
    OPENVINO_ASSERT(histories.size() == videos_metadata_vector.size(),
        "Number of chat histories should be equal to the number of videos metadata vector.");
    OPENVINO_ASSERT(histories.size() == audios_vector.size(),
        "Number of chat histories should be equal to the number of audios vector.");

    std::vector<PreparedPrompt> prepared_prompts;
    prepared_prompts.reserve(histories.size());

    std::vector<VLMPerfMetrics> vlm_perf_metrics(histories.size());
    bool recalculate_merged_embeddings = images_vector.size() > 0 || videos_vector.size() > 0;

    std::vector<VLMChatContext> chat_contexts;
    chat_contexts.reserve(histories.size());
    auto embeddings_frontend = ensure_embeddings_frontend();
    // Every request carries its full history, so the embedder keeps no tokens from earlier calls.
    m_inputs_embedder->get_cache_state().reset_state();

    for (size_t i = 0; i < histories.size(); i++) {
        OPENVINO_ASSERT(sampling_params[i].apply_chat_template,
                        "Chat template must be applied when using ChatHistory in generate method.");
        OPENVINO_ASSERT(!histories[i].empty(),
                        "Chat history must not be empty when using ChatHistory in generate method.");

        const auto& generation_config = sampling_params[i];
        // Set visual token pruning configuration
        m_inputs_embedder->set_vision_token_pruning_config(generation_config.pruning_ratio,
                                                           generation_config.relevance_weight);
        m_inputs_embedder->set_adapters(generation_config.adapters);

        auto start_get_inputs_embeds = std::chrono::steady_clock::now();

        VLMChatContext chat_context(histories[i], m_embeddings_registry, *m_inputs_embedder);
        chat_contexts.push_back(std::move(chat_context));

        // Audio goes through the chat context so it is registered, content-hashed and reused
        // across turns exactly like images and video, rather than re-encoded every turn.
        auto processed_chat_data = chat_contexts[i].process(images_vector[i],
                                                           videos_vector[i],
                                                           videos_metadata_vector[i],
                                                           audios_vector[i]);

        vlm_perf_metrics[i].vlm_raw_metrics.vision_encoding_durations.emplace_back(
            processed_chat_data.vision_encoding_duration
        );
        auto& audio_durations = vlm_perf_metrics[i].vlm_raw_metrics.audio_encoding_durations;
        audio_durations.insert(audio_durations.end(),
                               processed_chat_data.audio_encoding_durations.begin(),
                               processed_chat_data.audio_encoding_durations.end());

        const auto template_start = std::chrono::steady_clock::now();
        std::string templated_history = m_tokenizer.apply_chat_template(
            processed_chat_data.normalized_history,
            true
        );
        PerfMetrics::emplace_duration(vlm_perf_metrics[i].raw_metrics.chat_template_durations, template_start);

        // Keep prompt IDs even for target-only turns: penalties and speculative prefix caches
        // consume them independently of echo and the number of draft tokens.
        PromptPrepareConfig opts;
        opts.need_text_only_embeds = needs_text_only_prompt_embeddings(generation_config);
        opts.strict_prompt_id_length = generation_config.echo;
        opts.deep_copy_extra_inputs = true;
        opts.recalculate_merged_embeddings = recalculate_merged_embeddings;

        prepared_prompts.push_back(embeddings_frontend->prepare_templated_chat(
            templated_history,
            processed_chat_data.encoded_images,
            processed_chat_data.encoded_videos,
            processed_chat_data.encoded_audios,
            processed_chat_data.image_sequence,
            processed_chat_data.video_sequence,
            processed_chat_data.audio_sequence,
            processed_chat_data.vision_counts,
            vlm_perf_metrics[i],
            opts));

        PerfMetrics::emplace_duration(vlm_perf_metrics[i].vlm_raw_metrics.prepare_embeddings_durations, start_get_inputs_embeds);
    }

    std::vector<EncodedGenerationResult> encoded_results;
    if (omni_streamer) {
        encoded_results = generate_prepared_with_omni_streamer(prepared_prompts,
                                                               sampling_params,
                                                               streamer,
                                                               std::exchange(omni_streamer, nullptr));
    } else {
        encoded_results = generate_prepared(prepared_prompts, sampling_params, streamer);
    }
    auto internal = decode_results(std::move(encoded_results),
                                   std::move(vlm_perf_metrics),
                                   sampling_params,
                                   generate_start_time);

    for (size_t i = 0; i < internal.size(); ++i) {
        const bool dropped_or_cancelled = internal[i].status == ov::genai::GenerationStatus::CANCEL ||
                                          internal[i].status == ov::genai::GenerationStatus::IGNORED;
        const std::string assistant_reply = internal[i].texts.empty() ? std::string{} : internal[i].texts[0];
        m_inputs_embedder->update_chat_history(
            assistant_reply,
            dropped_or_cancelled ? ov::genai::GenerationStatus::CANCEL : internal[i].status);

        if (dropped_or_cancelled) {
            chat_contexts[i].rollback();
        }
    }

    return internal;
}

GenerationHandle ContinuousBatchingPipeline::IContinuousBatchingPipeline::add_request(
    uint64_t request_id,
    const std::string& prompt,
    const std::vector<ov::Tensor>& images,
    GenerationConfig sampling_params
) {
    return add_request(request_id, prompt, images, {}, {}, sampling_params);
}

GenerationHandle ContinuousBatchingPipeline::IContinuousBatchingPipeline::add_request(
    uint64_t request_id,
    const std::string& prompt,
    const std::vector<ov::Tensor>& images,
    const std::vector<ov::Tensor>& videos,
    GenerationConfig sampling_params
) {
    return add_request(request_id, prompt, images, videos, {}, sampling_params);
}

GenerationHandle
ContinuousBatchingPipeline::IContinuousBatchingPipeline::add_request(
    uint64_t request_id,
    const std::string& prompt,
    const std::vector<ov::Tensor>& images,
    const std::vector<ov::Tensor>& videos,
    const std::vector<VideoMetadata>& videos_metadata,
    GenerationConfig sampling_params
) {
    return add_request(request_id, prompt, images, videos, videos_metadata, {}, sampling_params);
}

GenerationHandle ContinuousBatchingPipeline::IContinuousBatchingPipeline::add_request(
    uint64_t request_id,
    const std::string& prompt,
    const std::vector<ov::Tensor>& images,
    const std::vector<ov::Tensor>& videos,
    const std::vector<VideoMetadata>& videos_metadata,
    const std::vector<ov::Tensor>& audios,
    GenerationConfig sampling_params
) {
    OPENVINO_ASSERT(m_model_input_type == ModelInputType::EMBEDDINGS, "Model doesn't support embeddings.");
    ov::genai::VLMPerfMetrics metrics;
    GenerationHandle handle;
    {
        std::lock_guard<std::mutex> lock(m_embeddings_mutex);
        auto embeddings_frontend = ensure_embeddings_frontend();
        PromptPrepareConfig opts;
        opts.strict_prompt_id_length =
            sampling_params.is_prompt_lookup() || sampling_params.is_assisting_generation() || reads_prompt_ids(sampling_params);
        opts.need_text_only_embeds = needs_text_only_prompt_embeddings(sampling_params);
        opts.deep_copy_extra_inputs = false;
        opts.recalculate_merged_embeddings = true;

        PreparedPrompt prepared = embeddings_frontend->prepare_prompt(
            prompt, images, videos, videos_metadata, audios, sampling_params, metrics, opts);
        handle = add_prepared_request(request_id, prepared, sampling_params);
        handle->m_generation_stream->set_vlm_perf_metrics(std::move(metrics));
    }
    return handle;
}

void ContinuousBatchingPipeline::IContinuousBatchingPipeline::stream_tokens(
    const std::shared_ptr<ThreadedStreamerWrapper>& streamer_ptr,
    const GenerationHandle& handle) {
    if (!streamer_ptr->has_callback() || !handle->can_read()) {
        return;
    }

    const auto streaming_status = streamer_ptr->get_status();

    if (streaming_status == StreamingStatus::CANCEL) {
        handle->cancel();
        return;
    }

    if (streaming_status == StreamingStatus::STOP) {
        handle->stop();
        return;
    }
    if (streaming_status == StreamingStatus::TOOL_CALL_STOP) {
        handle->stop(GenerationFinishReason::TOOL_CALL);
        return;
    }

    std::unordered_map<uint64_t, GenerationOutput> generation_outputs = handle->read();
    OPENVINO_ASSERT(generation_outputs.size() <= 1);
    if (generation_outputs.empty()) {
        return;
    }

    const auto tokens = generation_outputs.begin()->second.generated_ids;
    streamer_ptr->write(tokens);
}

ContinuousBatchingPipeline::IContinuousBatchingPipeline::~IContinuousBatchingPipeline() {
    m_tokenizer = {};
    utils::release_core_plugin(m_device);
}

}  // namespace ov::genai

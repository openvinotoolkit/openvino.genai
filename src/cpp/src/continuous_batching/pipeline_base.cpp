// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "continuous_batching/pipeline_base.hpp"
#include "generation_stream.hpp"

#include <algorithm>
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

void ContinuousBatchingPipeline::IContinuousBatchingPipeline::start_chat(const std::string& system_message) {
    if (!system_message.empty()) {
        m_history.push_back({{"role", "system"}, {"content", system_message}});
    }
    m_is_chat_conversation = true;
};

void ContinuousBatchingPipeline::IContinuousBatchingPipeline::finish_chat() {
    m_is_chat_conversation = false;
    m_history.clear();
    m_history_images.clear();
    m_history_videos.clear();
    m_history_image_ids.clear();
    m_history_video_ids.clear();
    m_history_audios.clear();
    m_history_audio_ids.clear();
    m_history_vision_count.clear();
    if (m_inputs_embedder) {
        m_inputs_embedder->finish_chat();
    }
    m_image_id = 0;
    m_video_id = 0;
    m_audio_id = 0;
};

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
    if (m_is_chat_conversation) {
        OPENVINO_ASSERT(1 == prompts.size(), "Can't chat with multiple prompts");
        m_history.push_back({{"role", "user"}, {"content", prompts.at(0)}});
        constexpr bool add_generation_prompt = true;
        const auto template_start = std::chrono::steady_clock::now();
        std::string history = m_tokenizer.apply_chat_template(m_history, add_generation_prompt);
        const auto encode_start = std::chrono::steady_clock::now();
        timer.start();
        // ov::genai::add_special_tokens(false) is aligned with stateful pipeline
        PreparedPrompt prepared;
        prepared.inputs = m_tokenizer.encode(history, ov::genai::add_special_tokens(false)).input_ids;
        prepared.prompt_ids = prepared.inputs;
        prepared_prompts.push_back(std::move(prepared));
        frontend_metrics[0].raw_metrics.tokenization_durations.emplace_back(
            PerfMetrics::get_microsec(std::chrono::steady_clock::now() - encode_start));
        frontend_metrics[0].raw_metrics.chat_template_durations.emplace_back(
            PerfMetrics::get_microsec(encode_start - template_start));
        timer.end();
    } else {
        prepared_prompts.reserve(prompts.size());
        timer.start();
        for (size_t i = 0; i < prompts.size(); i++) {
            prepared_prompts.push_back(
                token_frontend->prepare_prompt(prompts.at(i), {}, {}, {}, {}, sampling_params.at(i), frontend_metrics[i]));
        }
        timer.end();
    }

    auto internal = decode_results(
        generate_prepared(prepared_prompts, sampling_params, streamer),
        std::move(frontend_metrics),
        sampling_params,
        start_time);

    if (m_is_chat_conversation && !internal.empty()) {
        if (internal[0].status == ov::genai::GenerationStatus::CANCEL ||
            internal[0].status == ov::genai::GenerationStatus::IGNORED) {
            // If streaming was cancelled or the request was dropped, roll back the current user turn.
            m_history.pop_back();
        } else if (!internal[0].texts.empty()) {
            m_history.push_back({{"role", "assistant"}, {"content", internal[0].texts[0]}});
        }
    }

    return to_generation_results(std::move(internal));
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
    std::vector<EncodedImage> encoded_images = {};
    std::vector<EncodedVideo> encoded_videos = {};
    std::vector<EncodedAudio> encoded_audios = {};
    // Sizes before this turn appended to the audio history, so a cancelled turn can be rolled back
    // exactly. The id count can differ from the media count when a prompt duplicates or omits tags.
    size_t history_audios_before = 0;
    size_t history_audio_ids_before = 0;
    bool recalculate_merged_embeddings = images_vector.size() > 0 || videos_vector.size() > 0;

    const auto& generation_config = sampling_params[0];
    // Set visual token pruning configuration
    m_inputs_embedder->set_vision_token_pruning_config(generation_config.pruning_ratio,
                                                       generation_config.relevance_weight);
    m_inputs_embedder->set_adapters(generation_config.adapters);
    auto embeddings_frontend = ensure_embeddings_frontend();

    if (m_is_chat_conversation) {
        OPENVINO_ASSERT(1 == prompts.size(), "Can't chat with multiple prompts");
        const auto& prompt = prompts[0];
        auto start_get_inputs_embeds = std::chrono::steady_clock::now();

        const auto vision_encoding_start = std::chrono::steady_clock::now();
        encoded_images = m_inputs_embedder->encode_images(images_vector[0]);
        m_history_images.insert(m_history_images.end(), encoded_images.begin(), encoded_images.end());
        
        encoded_videos = m_inputs_embedder->encode_videos(videos_vector[0], videos_metadata_vector[0]);
        m_history_videos.insert(m_history_videos.end(), encoded_videos.begin(), encoded_videos.end());

        PerfMetrics::emplace_duration(vlm_perf_metrics[0].vlm_raw_metrics.vision_encoding_durations, vision_encoding_start);

        vlm_utils::update_image_slice_counts(vlm_perf_metrics[0], encoded_images);

        // encoded_audios is a local, so an empty batch yields an empty list rather than leaving a
        // previous turn's audio live — that aliasing was the stale-audio bug.
        if (!audios_vector[0].empty()) {
            const auto audio_encoding_start = std::chrono::steady_clock::now();
            encoded_audios = m_inputs_embedder->encode_audios(audios_vector[0]);
            PerfMetrics::emplace_duration(vlm_perf_metrics[0].vlm_raw_metrics.audio_encoding_durations, audio_encoding_start);
        }

        auto [unified_prompt, image_sequence, video_sequence, audio_sequence] =
            m_inputs_embedder->normalize_prompt(prompt, m_image_id, m_video_id, m_audio_id, encoded_images, encoded_videos, encoded_audios);

        m_history.push_back({{"role", "user"}, {"content", unified_prompt}});
        m_history_image_ids.insert(m_history_image_ids.end(), image_sequence.begin(), image_sequence.end());
        m_history_video_ids.insert(m_history_video_ids.end(), video_sequence.begin(), video_sequence.end());
        history_audios_before = m_history_audios.size();
        history_audio_ids_before = m_history_audio_ids.size();
        m_history_audios.insert(m_history_audios.end(), encoded_audios.begin(), encoded_audios.end());
        m_history_audio_ids.insert(m_history_audio_ids.end(), audio_sequence.begin(), audio_sequence.end());
        m_history_vision_count.emplace_back(std::make_pair(video_sequence.size(), image_sequence.size()));

        const auto template_start = std::chrono::steady_clock::now();
        std::string templated_history = m_tokenizer.apply_chat_template(m_history, true);
        PerfMetrics::emplace_duration(vlm_perf_metrics[0].raw_metrics.chat_template_durations, template_start);

        PromptPrepareConfig opts;
        opts.capture_prompt_ids = true;
        opts.need_text_only_embeds = needs_text_only_prompt_embeddings(sampling_params[0]);
        opts.deep_copy_extra_inputs = false;
        opts.recalculate_merged_embeddings = recalculate_merged_embeddings;

        prepared_prompts.push_back(embeddings_frontend->prepare_templated_chat(
            templated_history,
            m_history_images,
            m_history_videos,
            m_history_audios,
            m_history_image_ids,
            m_history_video_ids,
            m_history_audio_ids,
            m_history_vision_count,
            vlm_perf_metrics[0],
            opts));

        PerfMetrics::emplace_duration(vlm_perf_metrics[0].vlm_raw_metrics.prepare_embeddings_durations, start_get_inputs_embeds);
    } else {
        for (size_t i = 0; i < prompts.size(); i++) {
            PromptPrepareConfig opts;
            opts.capture_prompt_ids = true;
            opts.need_text_only_embeds = needs_text_only_prompt_embeddings(sampling_params[i]);
            opts.deep_copy_extra_inputs = true;
            opts.recalculate_merged_embeddings = recalculate_merged_embeddings;
            opts.base_image_id = m_image_id;
            opts.base_video_id = m_video_id;
            opts.base_audio_id = m_audio_id;

            prepared_prompts.push_back(embeddings_frontend->prepare_prompt(
                prompts[i],
                images_vector.size() > 0 ? images_vector[i] : std::vector<ov::Tensor>{},
                videos_vector.size() > 0 ? videos_vector[i] : std::vector<ov::Tensor>{},
                videos_metadata_vector.size() > 0 ? videos_metadata_vector[i] : std::vector<ov::genai::VideoMetadata>{},
                audios_vector[i],
                sampling_params[i],
                vlm_perf_metrics[i],
                opts));
        }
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

    if (m_is_chat_conversation && !internal.empty()) {
        const bool dropped_or_cancelled = internal[0].status == ov::genai::GenerationStatus::CANCEL ||
                                          internal[0].status == ov::genai::GenerationStatus::IGNORED;
        const std::string assistant_reply = internal[0].texts.empty() ? std::string{} : internal[0].texts[0];
        m_inputs_embedder->update_chat_history(
            assistant_reply,
            dropped_or_cancelled ? ov::genai::GenerationStatus::CANCEL : internal[0].status);
        if (!dropped_or_cancelled) {
            m_image_id += encoded_images.size();
            m_video_id += encoded_videos.size();
            m_audio_id += encoded_audios.size();
            m_history.push_back({{"role", "assistant"}, {"content", assistant_reply}});
        } else {
            m_history.pop_back();
            for (size_t idx = 0; idx < encoded_images.size(); idx++) {
                m_history_image_ids.pop_back();
                m_history_images.pop_back();
            }
            for (size_t idx = 0; idx < encoded_videos.size(); idx++) {
                m_history_video_ids.pop_back();
                m_history_videos.pop_back();
            }
            m_history_audios.resize(history_audios_before);
            m_history_audio_ids.resize(history_audio_ids_before);
            m_history_vision_count.pop_back();
        }
    }
    return internal;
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

        // Capture the exact prompt-token slice from InputsEmbedder without forcing ChatHistory
        // through the string path (which would misplace multimodal tokens).
        PromptPrepareConfig opts;
        opts.need_text_only_embeds = needs_text_only_prompt_embeddings(generation_config);
        opts.capture_prompt_ids = omni_streamer != nullptr ||
                                  generation_config.return_omni_outputs ||
                                  generation_config.is_prompt_lookup() ||
                                  generation_config.is_assisting_generation() ||
                                  generation_config.echo ||
                                  opts.need_text_only_embeds;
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
        opts.capture_prompt_ids =
            sampling_params.is_prompt_lookup() || sampling_params.is_assisting_generation() || sampling_params.echo;
        opts.strict_prompt_id_length = opts.capture_prompt_ids;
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

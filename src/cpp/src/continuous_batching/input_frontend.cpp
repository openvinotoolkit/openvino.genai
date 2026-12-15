// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "continuous_batching/input_frontend.hpp"

#include <algorithm>
#include <chrono>

#include "visual_language/chat_history_state.hpp"
#include "visual_language/vlm_utils.hpp"

namespace ov::genai {

namespace {

PreparedPrompt::ExtraInputs deep_copy_extra_inputs_map(const PreparedPrompt::ExtraInputs& src) {
    PreparedPrompt::ExtraInputs dst;
    dst.reserve(src.size());
    for (const auto& [name, tensor] : src) {
        ov::Tensor tensor_copy(tensor.get_element_type(), tensor.get_shape());
        tensor.copy_to(tensor_copy);
        dst.emplace(name, std::move(tensor_copy));
    }
    return dst;
}

struct ScopedCachedTextEmbedsToggle {
    InputsEmbedder& embedder;
    explicit ScopedCachedTextEmbedsToggle(InputsEmbedder& emb, bool enabled) : embedder(emb) {
        embedder.set_cached_text_embeds_enabled(enabled);
    }
    ~ScopedCachedTextEmbedsToggle() {
        embedder.set_cached_text_embeds_enabled(false);
    }
};

}  // namespace

std::shared_ptr<IInputFrontend> IInputFrontend::create(const Tokenizer& tokenizer,
                                                       const std::shared_ptr<InputsEmbedder>& inputs_embedder) {
    if (inputs_embedder) {
        return std::make_shared<EmbeddingsInputFrontend>(tokenizer, inputs_embedder);
    }
    return std::make_shared<TokenInputFrontend>(tokenizer);
}

TokenInputFrontend::TokenInputFrontend(Tokenizer tokenizer) : m_tokenizer(std::move(tokenizer)) {}

PreparedPrompt TokenInputFrontend::prepare_token_ids(const ov::Tensor& input_ids,
                                                     const GenerationConfig&,
                                                     VLMPerfMetrics&,
                                                     const PromptPrepareConfig& options) {
    PreparedPrompt prepared;
    prepared.inputs = input_ids;
    if (options.capture_prompt_ids) {
        prepared.prompt_ids = input_ids;
    }
    return prepared;
}

PreparedPrompt TokenInputFrontend::prepare_prompt(const std::string& prompt,
                                                  const std::vector<ov::Tensor>& images,
                                                  const std::vector<ov::Tensor>& videos,
                                                  const std::vector<VideoMetadata>&,
                                                  const std::vector<ov::Tensor>& audios,
                                                  const GenerationConfig& sampling_params,
                                                  VLMPerfMetrics& metrics,
                                                  const PromptPrepareConfig& options) {
    OPENVINO_ASSERT(images.empty() && videos.empty() && audios.empty(),
                    "Multimodal inputs require an embeddings-based model with an InputsEmbedder.");

    ov::Tensor encoded_inputs;
    if (sampling_params.apply_chat_template && !m_tokenizer.get_chat_template().empty()) {
        ChatHistory history({{{"role", "user"}, {"content", prompt}}});
        constexpr bool add_generation_prompt = true;
        const auto template_start = std::chrono::steady_clock::now();
        auto templated_prompt = m_tokenizer.apply_chat_template(history, add_generation_prompt);
        const auto encode_start = std::chrono::steady_clock::now();
        encoded_inputs = m_tokenizer.encode(templated_prompt, ov::genai::add_special_tokens(false)).input_ids;
        metrics.raw_metrics.tokenization_durations.emplace_back(
            PerfMetrics::get_microsec(std::chrono::steady_clock::now() - encode_start));
        metrics.raw_metrics.chat_template_durations.emplace_back(
            PerfMetrics::get_microsec(encode_start - template_start));
    } else {
        std::string input_str(prompt);
        const auto encode_start = std::chrono::steady_clock::now();
        encoded_inputs = m_tokenizer.encode(input_str, ov::genai::add_special_tokens(true)).input_ids;
        metrics.raw_metrics.tokenization_durations.emplace_back(
            PerfMetrics::get_microsec(std::chrono::steady_clock::now() - encode_start));
    }

    PreparedPrompt prepared;
    prepared.inputs = encoded_inputs;
    if (options.capture_prompt_ids) {
        prepared.prompt_ids = encoded_inputs;
    }
    return prepared;
}

PreparedPrompt TokenInputFrontend::prepare_chat_history(const ChatHistory& history,
                                                        const GenerationConfig& sampling_params,
                                                        VLMPerfMetrics& metrics) {
    OPENVINO_ASSERT(sampling_params.apply_chat_template,
                    "Chat template must be applied when using ChatHistory in generate method.");
    OPENVINO_ASSERT(!history.empty(),
                    "Chat history must not be empty when using ChatHistory in generate method.");

    constexpr bool add_generation_prompt = true;
    const auto template_start = std::chrono::steady_clock::now();
    std::string templated_history = m_tokenizer.apply_chat_template(history, add_generation_prompt);

    const auto encode_start = std::chrono::steady_clock::now();
    ov::Tensor encoded_inputs = m_tokenizer.encode(templated_history, add_special_tokens(false)).input_ids;
    const auto encode_end = std::chrono::steady_clock::now();

    metrics.raw_metrics.tokenization_durations.emplace_back(PerfMetrics::get_microsec(encode_end - encode_start));
    metrics.raw_metrics.chat_template_durations.emplace_back(PerfMetrics::get_microsec(encode_start - template_start));

    PreparedPrompt prepared;
    prepared.inputs = encoded_inputs;
    prepared.prompt_ids = encoded_inputs;
    return prepared;
}

ov::Tensor TokenInputFrontend::embed(const ov::Tensor&) {
    OPENVINO_THROW("TokenInputFrontend does not own an external InputsEmbedder; embeddings are fused in the target model.");
}

utils::draft::DraftEmbeddingSource TokenInputFrontend::get_draft_embedding_source(
    const std::shared_ptr<ov::Model>& target_model) const {
    return utils::draft::DraftEmbeddingSource::from_target_model(target_model);
}

EmbeddingsInputFrontend::EmbeddingsInputFrontend(Tokenizer tokenizer, std::shared_ptr<InputsEmbedder> inputs_embedder)
    : m_tokenizer(std::move(tokenizer)),
      m_inputs_embedder(std::move(inputs_embedder)) {
    OPENVINO_ASSERT(m_inputs_embedder, "EmbeddingsInputFrontend requires a non-null InputsEmbedder.");
}

PreparedPrompt EmbeddingsInputFrontend::finalize_from_embedder(ov::Tensor inputs,
                                                               size_t cache_size_before,
                                                               const PromptPrepareConfig& options) {
    PreparedPrompt prepared;
    const size_t seq_len = inputs.get_shape()[1];
    prepared.inputs = std::move(inputs);

    if (options.capture_prompt_ids) {
        const auto& cache_ids = m_inputs_embedder->get_cache_state().get_state();
        OPENVINO_ASSERT(cache_ids.size() >= cache_size_before,
                        "VLM prompt preparation cannot shrink token history");
        const size_t prompt_length = cache_ids.size() - cache_size_before;
        if (options.strict_prompt_id_length) {
            OPENVINO_ASSERT(prompt_length == seq_len,
                            "VLM prompt preparation requires one token ID per embedding");
        }
        ov::Tensor prompt_ids_tensor(ov::element::i64, ov::Shape{1, prompt_length});
        std::copy(cache_ids.begin() + cache_size_before, cache_ids.end(), prompt_ids_tensor.data<int64_t>());
        prepared.prompt_ids = std::move(prompt_ids_tensor);
    }

    if (options.need_text_only_embeds) {
        const ov::Tensor cached_text_embeds = m_inputs_embedder->get_cached_text_embeds();
        if (cached_text_embeds) {
            ov::Tensor copy(cached_text_embeds.get_element_type(), cached_text_embeds.get_shape());
            cached_text_embeds.copy_to(copy);
            prepared.text_only_embeds = std::move(copy);
        }
    }

    prepared.position_ids = m_inputs_embedder->get_position_ids(seq_len, 0);
    prepared.lm_extra_inputs = options.deep_copy_extra_inputs
                                   ? deep_copy_extra_inputs_map(m_inputs_embedder->get_lm_extra_inputs())
                                   : m_inputs_embedder->get_lm_extra_inputs();
    return prepared;
}

PreparedPrompt EmbeddingsInputFrontend::prepare_token_ids(const ov::Tensor& input_ids,
                                                          const GenerationConfig&,
                                                          VLMPerfMetrics& metrics,
                                                          const PromptPrepareConfig& options) {
    const auto start_get_inputs_embeds = std::chrono::steady_clock::now();
    const ov::Tensor normalized_prompt = InputsEmbedder::normalize_token_ids(input_ids);

    ScopedCachedTextEmbedsToggle cache_guard(*m_inputs_embedder, options.need_text_only_embeds);
    ov::Tensor inputs = m_inputs_embedder->get_inputs_embeds(normalized_prompt, metrics);
    PerfMetrics::emplace_duration(metrics.vlm_raw_metrics.prepare_embeddings_durations, start_get_inputs_embeds);

    PromptPrepareConfig finalize_opts = options;
    finalize_opts.capture_prompt_ids = false;
    PreparedPrompt prepared = finalize_from_embedder(std::move(inputs), 0, finalize_opts);
    if (options.capture_prompt_ids) {
        prepared.prompt_ids = normalized_prompt;
    }
    return prepared;
}

PreparedPrompt EmbeddingsInputFrontend::prepare_prompt(const std::string& prompt,
                                                       const std::vector<ov::Tensor>& images,
                                                       const std::vector<ov::Tensor>& videos,
                                                       const std::vector<VideoMetadata>& videos_metadata,
                                                       const std::vector<ov::Tensor>& audios,
                                                       const GenerationConfig& sampling_params,
                                                       VLMPerfMetrics& metrics,
                                                       const PromptPrepareConfig& options) {
    const auto start_get_inputs_embeds = std::chrono::steady_clock::now();

    const auto vision_encoding_start = std::chrono::steady_clock::now();
    const auto encoded_images = m_inputs_embedder->encode_images(images);
    const auto encoded_videos = m_inputs_embedder->encode_videos(videos, videos_metadata);
    PerfMetrics::emplace_duration(metrics.vlm_raw_metrics.vision_encoding_durations, vision_encoding_start);

    vlm_utils::update_image_slice_counts(metrics, encoded_images);

    std::vector<EncodedAudio> encoded_audios;
    if (!audios.empty()) {
        const auto audio_encoding_start = std::chrono::steady_clock::now();
        encoded_audios = m_inputs_embedder->encode_audios(audios);
        PerfMetrics::emplace_duration(metrics.vlm_raw_metrics.audio_encoding_durations, audio_encoding_start);
    }

    auto [unified_prompt, image_sequence, video_sequence, audio_sequence] =
        m_inputs_embedder->normalize_prompt(prompt,
                                            options.base_image_id,
                                            options.base_video_id,
                                            options.base_audio_id,
                                            encoded_images,
                                            encoded_videos,
                                            encoded_audios);

    m_inputs_embedder->set_prompt_formatting(
        sampling_params.apply_chat_template ? PromptFormatting::NeedsTemplate : PromptFormatting::Raw);

    const size_t cache_size_before =
        options.capture_prompt_ids ? m_inputs_embedder->get_cache_state().get_state().size() : 0;

    ScopedCachedTextEmbedsToggle cache_guard(*m_inputs_embedder, options.need_text_only_embeds);
    ov::Tensor inputs = m_inputs_embedder->get_inputs_embeds(unified_prompt,
                                                             encoded_images,
                                                             encoded_videos,
                                                             encoded_audios,
                                                             metrics,
                                                             options.recalculate_merged_embeddings,
                                                             image_sequence,
                                                             video_sequence,
                                                             audio_sequence,
                                                             {});

    PreparedPrompt prepared = finalize_from_embedder(std::move(inputs), cache_size_before, options);
    PerfMetrics::emplace_duration(metrics.vlm_raw_metrics.prepare_embeddings_durations, start_get_inputs_embeds);
    return prepared;
}

PreparedPrompt EmbeddingsInputFrontend::prepare_templated_chat(
    const std::string& templated_history,
    const std::vector<EncodedImage>& encoded_images,
    const std::vector<EncodedVideo>& encoded_videos,
    const std::vector<EncodedAudio>& encoded_audios,
    const std::vector<size_t>& image_sequence,
    const std::vector<size_t>& video_sequence,
    const std::vector<size_t>& audio_sequence,
    const std::vector<std::pair<size_t, size_t>>& vision_counts,
    VLMPerfMetrics& metrics,
    const PromptPrepareConfig& options) {
    m_inputs_embedder->set_prompt_formatting(PromptFormatting::AlreadyTemplated);
    const size_t cache_size_before =
        options.capture_prompt_ids ? m_inputs_embedder->get_cache_state().get_state().size() : 0;

    ScopedCachedTextEmbedsToggle cache_guard(*m_inputs_embedder, options.need_text_only_embeds);
    ov::Tensor inputs = m_inputs_embedder->get_inputs_embeds(templated_history,
                                                             encoded_images,
                                                             encoded_videos,
                                                             encoded_audios,
                                                             metrics,
                                                             options.recalculate_merged_embeddings,
                                                             image_sequence,
                                                             video_sequence,
                                                             audio_sequence,
                                                             vision_counts);
    return finalize_from_embedder(std::move(inputs), cache_size_before, options);
}

ov::Tensor EmbeddingsInputFrontend::embed(const ov::Tensor& token_ids) {
    VLMPerfMetrics unused_metrics;
    const ov::Tensor normalized = InputsEmbedder::normalize_token_ids(token_ids);
    return m_inputs_embedder->get_inputs_embeds(normalized, unused_metrics);
}

utils::draft::DraftEmbeddingSource EmbeddingsInputFrontend::get_draft_embedding_source(
    const std::shared_ptr<ov::Model>&) const {
    return utils::draft::DraftEmbeddingSource::from_inputs_embedder(m_inputs_embedder);
}

}  // namespace ov::genai

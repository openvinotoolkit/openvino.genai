// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "visual_language/vlm_chat_context.hpp"
#include "continuous_batching/timer.hpp"

namespace ov::genai {

VLMChatContext::VLMChatContext(
    const ChatHistory& history,
    const std::shared_ptr<EmbeddingsRegistry>& embeddings_registry,
    InputsEmbedder& embedder
) : m_history(history),
    m_embeddings_registry(embeddings_registry),
    m_inputs_embedder(embedder),
    m_history_state(ChatHistoryInternalState::get_or_create(history, embeddings_registry))
{
    OPENVINO_ASSERT(!m_history.empty(), "Chat history cannot be empty");

    m_initial_messages_metadata_count = m_history_state->get_messages_metadata().size();
    m_initial_base_image_index = m_history_state->get_base_image_index();
    m_initial_base_video_index = m_history_state->get_base_video_index();
    m_initial_base_audio_index = m_history_state->get_base_audio_index();
}

VLMChatContext::ProcessedChatData VLMChatContext::process(
    const std::vector<ov::Tensor>& new_images,
    const std::vector<ov::Tensor>& new_videos,
    const std::vector<VideoMetadata>& new_videos_metadata,
    const std::vector<ov::Tensor>& new_audios
) {
    ProcessedChatData result;
    
    const size_t last_user_message_index = m_history_state->get_last_user_message_index();
    size_t matching_history_length = m_history_state->find_matching_history_length(m_history);
    const bool has_new_media = !new_images.empty() || !new_videos.empty() || !new_audios.empty();
    if (has_new_media && last_user_message_index < matching_history_length) {
        // New media belong to the last user message. A previous call has already processed that message,
        // so process it again, even if its text is the same.
        save_replaced_messages(last_user_message_index, matching_history_length);
        matching_history_length = last_user_message_index;
    }
    const bool history_modified = matching_history_length < m_initial_messages_metadata_count;

    if (history_modified) {
        m_history_state->truncate_to(matching_history_length);
        m_initial_messages_metadata_count = matching_history_length;
        m_initial_base_image_index = m_history_state->get_base_image_index();
        m_initial_base_video_index = m_history_state->get_base_video_index();
        m_initial_base_audio_index = m_history_state->get_base_audio_index();
    }
    
    ManualTimer vision_encoding_timer("Vision Encoding");
    try {
        std::vector<size_t> new_image_indices = m_history_state->register_images(new_images);
        std::vector<size_t> new_video_indices = m_history_state->register_videos(new_videos);
        std::vector<size_t> new_audio_indices = m_history_state->register_audios(new_audios);

        vision_encoding_timer.start();
        encode_visions_if_needed(new_image_indices, new_video_indices, new_videos_metadata);
        vision_encoding_timer.end();

        // Timed separately: folding audio into vision_encoding_duration would both mis-attribute it
        // and count it twice, since encode_audios_if_needed() already reports its own durations.
        result.audio_encoding_durations = encode_audios_if_needed(new_audio_indices);

        fill_messages_metadata(matching_history_length, new_image_indices, new_video_indices, new_audio_indices);
    } catch (...) {
        // New media can be invalid, for example have a wrong shape. Then the history keeps the previous ones.
        rollback();
        throw;
    }

    result.normalized_history = m_history_state->build_normalized_history(m_history);
    
    auto resolved_visions = m_history_state->resolve_visions_with_sequence();

    result.encoded_images = std::move(resolved_visions.encoded_images);
    result.encoded_videos = std::move(resolved_visions.encoded_videos);
    result.encoded_audios = std::move(resolved_visions.encoded_audios);
    result.image_sequence = std::move(resolved_visions.image_sequence);
    result.video_sequence = std::move(resolved_visions.video_sequence);
    result.audio_sequence = std::move(resolved_visions.audio_sequence);

    // If a previous call has already processed the last user message, its media are not new:
    // they are in the KV cache.
    if (last_user_message_index >= matching_history_length) {
        const auto& last_user_message_metadata =
            m_history_state->get_messages_metadata().at(last_user_message_index);

        auto resolved_new_visions = m_history_state->resolve_visions_with_sequence(
            last_user_message_metadata.image_sequence,
            last_user_message_metadata.video_sequence,
            last_user_message_metadata.audio_sequence
        );

        result.new_encoded_images = std::move(resolved_new_visions.encoded_images);
        result.new_encoded_videos = std::move(resolved_new_visions.encoded_videos);
        result.new_encoded_audios = std::move(resolved_new_visions.encoded_audios);
        result.new_image_sequence = std::move(resolved_new_visions.image_sequence);
        result.new_video_sequence = std::move(resolved_new_visions.video_sequence);
        result.new_audio_sequence = std::move(resolved_new_visions.audio_sequence);
    }
    
    result.vision_counts = m_history_state->build_vision_counts();
    
    // Without new messages there are no new tokens to continue the KV cache with.
    const bool has_new_messages = matching_history_length < m_history.size();
    result.needs_kv_cache_reset = m_initial_messages_metadata_count == 0 || history_modified || !has_new_messages;

    result.vision_encoding_duration = vision_encoding_timer.get_duration_microsec();
    
    return result;
}

void VLMChatContext::rollback() {
     m_history_state->truncate_to(m_initial_messages_metadata_count);
     restore_replaced_messages();
     m_initial_messages_metadata_count = m_history_state->get_messages_metadata().size();
     m_initial_base_image_index = m_history_state->get_base_image_index();
     m_initial_base_video_index = m_history_state->get_base_video_index();
     m_initial_base_audio_index = m_history_state->get_base_audio_index();
}

void VLMChatContext::save_replaced_messages(size_t start_index, size_t end_index) {
    for (size_t i = start_index; i < end_index; ++i) {
        const MessageMetadata& metadata = m_history_state->get_messages_metadata().at(i);
        for (size_t idx : metadata.provided_image_indices) {
            const EmbeddingID id = m_history_state->get_image_embedding_id(idx);
            m_replaced_messages.images.emplace_back(m_embeddings_registry->get_original(id),
                                                    m_embeddings_registry->get_encoded_image(id));
        }
        for (size_t idx : metadata.provided_video_indices) {
            const EmbeddingID id = m_history_state->get_video_embedding_id(idx);
            m_replaced_messages.videos.emplace_back(m_embeddings_registry->get_original(id),
                                                    m_embeddings_registry->get_encoded_video(id));
        }
        for (size_t idx : metadata.provided_audio_indices) {
            const EmbeddingID id = m_history_state->get_audio_embedding_id(idx);
            m_replaced_messages.audios.emplace_back(m_embeddings_registry->get_original(id),
                                                    m_embeddings_registry->get_encoded_audio(id));
        }
        m_replaced_messages.messages_metadata.push_back(metadata);
    }
}

void VLMChatContext::restore_replaced_messages() {
    for (auto& [original, encoded] : m_replaced_messages.images) {
        const size_t idx = m_history_state->register_images({original}).front();
        m_embeddings_registry->set_encoded_image(m_history_state->get_image_embedding_id(idx), std::move(encoded));
    }
    for (auto& [original, encoded] : m_replaced_messages.videos) {
        const size_t idx = m_history_state->register_videos({original}).front();
        m_embeddings_registry->set_encoded_video(m_history_state->get_video_embedding_id(idx), std::move(encoded));
    }
    for (auto& [original, encoded] : m_replaced_messages.audios) {
        const size_t idx = m_history_state->register_audios({original}).front();
        m_embeddings_registry->set_encoded_audio(m_history_state->get_audio_embedding_id(idx), std::move(encoded));
    }
    for (MessageMetadata& metadata : m_replaced_messages.messages_metadata) {
        m_history_state->add_message_metadata(std::move(metadata));
    }
    m_replaced_messages = {};
}

void VLMChatContext::encode_visions_if_needed(
    const std::vector<size_t>& image_indices,
    const std::vector<size_t>& video_indices,
    const std::vector<VideoMetadata>& videos_metadata
) {
    for (size_t idx : image_indices) {
        EmbeddingID id = m_history_state->get_image_embedding_id(idx);
        if (!m_embeddings_registry->has_encoded_image(id)) {
            const ov::Tensor& original = m_embeddings_registry->get_original(id);
            const auto encoded = m_inputs_embedder.encode_images({original});
            m_embeddings_registry->set_encoded_image(id, std::move(encoded[0]));
        }
    }

    for (size_t idx : video_indices) {
        EmbeddingID id = m_history_state->get_video_embedding_id(idx);
        if (!m_embeddings_registry->has_encoded_video(id)) {
            const ov::Tensor& original = m_embeddings_registry->get_original(id);

            std::vector<VideoMetadata> resolved_videos_metadata = {};
            if (!videos_metadata.empty()) {
                const size_t video_metadata_idx = idx - m_initial_base_video_index;
                OPENVINO_ASSERT(video_metadata_idx < videos_metadata.size(),
                    "Resolved video metadata index out of range. "
                    "Please provide metadata for all videos or none of them.");
                resolved_videos_metadata.push_back(videos_metadata[video_metadata_idx]);
            }

            const auto encoded = m_inputs_embedder.encode_videos({original}, resolved_videos_metadata);
            m_embeddings_registry->set_encoded_video(id, std::move(encoded[0]));
        }
    }
}

// Content-hash cache hit means an identical tensor re-sent on a later turn is not re-encoded,
// which is the whole point of routing audio through the registry.
std::vector<MicroSeconds> VLMChatContext::encode_audios_if_needed(const std::vector<size_t>& audio_indices) {
    std::vector<MicroSeconds> audio_encoding_durations;
    for (size_t idx : audio_indices) {
        EmbeddingID id = m_history_state->get_audio_embedding_id(idx);
        if (!m_embeddings_registry->has_encoded_audio(id)) {
            const ov::Tensor& original = m_embeddings_registry->get_original(id);
            const auto audio_encoding_start = std::chrono::steady_clock::now();
            auto encoded = m_inputs_embedder.encode_audios({original});
            PerfMetrics::emplace_duration(audio_encoding_durations, audio_encoding_start);
            m_embeddings_registry->set_encoded_audio(id, std::move(encoded[0]));
        }
    }

    return audio_encoding_durations;
}

void VLMChatContext::fill_messages_metadata(
    size_t start_index,
    const std::vector<size_t>& new_image_indices,
    const std::vector<size_t>& new_video_indices,
    const std::vector<size_t>& new_audio_indices
) {
    size_t base_image_index = m_initial_base_image_index;
    size_t base_video_index = m_initial_base_video_index;
    size_t base_audio_index = m_initial_base_audio_index;

    for (size_t i = start_index; i < m_history.size(); ++i) {
        const auto& message = m_history[i];
        
        MessageMetadata metadata;
        metadata.original_message = message.copy();
        
        std::string role = message["role"].get_string();
        
        if (role != "user") {
            // Non user messages do not require vision metadata and normalization
            metadata.normalized_content = message["content"].get_string();
            m_history_state->add_message_metadata(std::move(metadata));
            continue;
        }
        
        if (i == m_history_state->get_last_user_message_index()) {
            metadata.provided_image_indices = new_image_indices;
            metadata.provided_video_indices = new_video_indices;
            metadata.provided_audio_indices = new_audio_indices;
        }
        
        std::vector<EncodedImage> encoded_images = m_history_state->get_encoded_images(metadata.provided_image_indices);
        std::vector<EncodedVideo> encoded_videos = m_history_state->get_encoded_videos(metadata.provided_video_indices);
        std::vector<EncodedAudio> encoded_audios = m_history_state->get_encoded_audios(metadata.provided_audio_indices);

        std::string prompt_to_normalize;
        if (m_history_state->get_chat_history_format() == ChatHistoryFormat::STRING_CONTENT) {
            prompt_to_normalize = message["content"].get_string();
        }
        if (m_history_state->get_chat_history_format() == ChatHistoryFormat::MULTIPART_CONTENT) {
            prompt_to_normalize =
                multipart_message_to_string(message, base_image_index, base_video_index, base_audio_index);
        }

        // Per-message audio: each message normalizes with only its own audio, so a block can no
        // longer be prepended to every user message the way the embedder-member version did.
        auto normalized = m_inputs_embedder.normalize_prompt(prompt_to_normalize,
                                                             base_image_index,
                                                             base_video_index,
                                                             base_audio_index,
                                                             encoded_images,
                                                             encoded_videos,
                                                             encoded_audios);
        metadata.normalized_content = normalized.unified_prompt;
        
        metadata.image_sequence = normalized.images_sequence;
        metadata.video_sequence = normalized.videos_sequence;
        metadata.audio_sequence = normalized.audios_sequence;

        // image_sequence can be empty after prompt normalization (phi3_vision and phi4mm).
        // It is processed later in corresponding inputs_embedder `get_inputs_embeds()`.
        // So provided indices (input order) are used here for compatibility.
        if (metadata.image_sequence.empty() && !metadata.provided_image_indices.empty()) {
            metadata.image_sequence = metadata.provided_image_indices;
        }
        if (metadata.video_sequence.empty() && !metadata.provided_video_indices.empty()) {
            metadata.video_sequence = metadata.provided_video_indices;
        }
        
        base_image_index += metadata.provided_image_indices.size();
        base_video_index += metadata.provided_video_indices.size();
        base_audio_index += metadata.provided_audio_indices.size();
        
        m_history_state->add_message_metadata(std::move(metadata));
    }
}

/**
 * @brief Converts message with multipart content to string prompt with universal vision placeholders.
 */
std::string VLMChatContext::multipart_message_to_string(
    const JsonContainer& message,
    size_t base_image_index,
    size_t base_video_index,
    size_t base_audio_index
) const {
    std::string result = "";
    size_t image_index = base_image_index;
    size_t video_index = base_video_index;
    size_t audio_index = base_audio_index;
    for (size_t i = 0; i < message["content"].size(); ++i) {
        const auto& item = message["content"][i];
        if (item.is_object() && item.contains("type")) {
            std::string type = item["type"].get_string();
            if (type == "text") {
                result += item["text"].get_string();
            } else if (type == "image") {
                result += "<ov_genai_image_" + std::to_string(image_index) + ">";
                image_index++;
            } else if (type == "video") {
                result += "<ov_genai_video_" + std::to_string(video_index) + ">";
                video_index++;
            } else if (type == "audio") {
                result += "<ov_genai_audio_" + std::to_string(audio_index) + ">";
                audio_index++;
            } else {
                OPENVINO_THROW("Unsupported content type in multipart message: ", type);
            }            
        }
    }
    return result;
}

/**
 * @brief Applies vision token pruning to the last user message if applicable.
 * Updates normalized_content in MessageMetadata directly with the pruned result.
 */
void VLMChatContext::apply_pruning_to_last_message() {
    const size_t last_user_idx = m_history_state->get_last_user_message_index();
    auto& messages_metadata = m_history_state->get_messages_metadata();

    if (last_user_idx >= messages_metadata.size()) {
        return;
    }

    auto& last_metadata = messages_metadata[last_user_idx];

    // Update normalized_content directly with the pruned prompt
    last_metadata.normalized_content = m_inputs_embedder.get_last_pruned_prompt(last_metadata.normalized_content);
}

} // namespace ov::genai

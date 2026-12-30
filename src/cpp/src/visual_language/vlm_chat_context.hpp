// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "visual_language/inputs_embedder.hpp"
#include "visual_language/chat_history_state.hpp"

namespace ov::genai {

/**
 * @brief Processes chat history with vision inputs for a single generation call and
 * prepares `ProcessedChatData` for further model inputs processing.
 * 
 * Handles:
 * - Vision registration/encoding via EmbeddingsRegistry
 * - Chat history synchronization and incremental updates
 * - Chat history content normalization
 * - Vision sequence resolution
 */
class VLMChatContext  {
public:
    struct ProcessedChatData {
        ChatHistory normalized_history;
        
        std::vector<EncodedImage> encoded_images;
        std::vector<EncodedVideo> encoded_videos;
        std::vector<EncodedAudio> encoded_audios;
        std::vector<size_t> image_sequence;
        std::vector<size_t> video_sequence;
        std::vector<size_t> audio_sequence;
        
        std::vector<EncodedImage> new_encoded_images;
        std::vector<EncodedVideo> new_encoded_videos;
        std::vector<EncodedAudio> new_encoded_audios;
        std::vector<size_t> new_image_sequence;
        std::vector<size_t> new_video_sequence;
        std::vector<size_t> new_audio_sequence;
        
        std::vector<std::pair<size_t, size_t>> vision_counts;

        bool needs_kv_cache_reset = false;

        float vision_encoding_duration = 0.0f;

        // One entry per audio actually encoded, so a registry cache hit is distinguishable from a
        // miss. An aggregate scalar could not express "nothing was re-encoded this turn".
        std::vector<MicroSeconds> audio_encoding_durations;
    };

    VLMChatContext(
        const ChatHistory& history,
        const std::shared_ptr<EmbeddingsRegistry>& embeddings_registry,
        InputsEmbedder& embedder
    );

    ProcessedChatData process(
        const std::vector<ov::Tensor>& new_images,
        const std::vector<ov::Tensor>& new_videos = {},
        const std::vector<VideoMetadata>& new_videos_metadata = {},
        const std::vector<ov::Tensor>& new_audios = {}
    );

    void rollback();

    void apply_pruning_to_last_message();

private:
    const ChatHistory& m_history;
    const std::shared_ptr<EmbeddingsRegistry>& m_embeddings_registry;
    InputsEmbedder& m_inputs_embedder;
    const std::shared_ptr<ChatHistoryInternalState> m_history_state;
    
    size_t m_initial_messages_metadata_count = 0;
    size_t m_initial_base_image_index = 0;
    size_t m_initial_base_video_index = 0;
    size_t m_initial_base_audio_index = 0;

    // Already processed messages that process() replaces because of new media. rollback() puts them back.
    // Their media are not left in EmbeddingsRegistry: it finds media by content only, so the same video
    // with new VideoMetadata would get the old encoding.
    struct ReplacedMessages {
        std::vector<MessageMetadata> messages_metadata;
        std::vector<std::pair<ov::Tensor, EncodedImage>> images;
        std::vector<std::pair<ov::Tensor, EncodedVideo>> videos;
        std::vector<std::pair<ov::Tensor, EncodedAudio>> audios;
    };
    ReplacedMessages m_replaced_messages;

    void save_replaced_messages(size_t start_index, size_t end_index);

    void restore_replaced_messages();

    void encode_visions_if_needed(
        const std::vector<size_t>& image_indices,
        const std::vector<size_t>& video_indices,
        const std::vector<VideoMetadata>& videos_metadata = {}
    );

    /// @return Per-encode audio durations, one entry per cache miss.
    std::vector<MicroSeconds> encode_audios_if_needed(const std::vector<size_t>& audio_indices);
                
    void fill_messages_metadata(
        size_t start_index,
        const std::vector<size_t>& new_image_indices,
        const std::vector<size_t>& new_video_indices,
        const std::vector<size_t>& new_audio_indices
    );

    std::string multipart_message_to_string(
        const JsonContainer& message,
        size_t base_image_index,
        size_t base_video_index,
        size_t base_audio_index
    ) const;
};

} // namespace ov::genai

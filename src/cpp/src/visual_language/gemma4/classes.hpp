// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <unordered_map>

#include "visual_language/gemma4/audio_encoder.hpp"
#include "visual_language/inputs_embedder.hpp"
#include "visual_language/vision_encoder.hpp"
#include "visual_language/vlm_config.hpp"

namespace ov::genai {

class VisionEncoderGemma4 : public VisionEncoder {
public:
    using VisionEncoder::VisionEncoder;

    EncodedImage encode(const ov::Tensor& image, const ov::AnyMap& config_map) override;

    EncodedVideo encode_frames(const std::vector<ov::Tensor>& frames) override;

private:
    EncodedImage encode_with_config(const ov::Tensor& image, const ProcessorConfig& config);
};

class InputsEmbedderGemma4 : public InputsEmbedder::IInputsEmbedder {
public:
    InputsEmbedderGemma4(const VLMConfig& vlm_config,
                         const std::filesystem::path& model_dir,
                         const Tokenizer& tokenizer,
                         const std::string& device,
                         const ov::AnyMap device_config);

    InputsEmbedderGemma4(const VLMConfig& vlm_config,
                         const ModelsMap& models_map,
                         const Tokenizer& tokenizer,
                         const std::filesystem::path& config_dir_path,
                         const std::string& device,
                         const ov::AnyMap device_config);

    ov::Tensor get_inputs_embeds(const std::string& prompt,
                                 const std::vector<ov::genai::EncodedImage>& images,
                                 ov::genai::VLMPerfMetrics& metrics,
                                 bool recalculate_merged_embeddings = true,
                                 const std::vector<size_t>& image_sequence = {}) override;

    ov::Tensor get_inputs_embeds(
        const std::string& prompt,
        const std::vector<ov::genai::EncodedImage>& images,
        const std::vector<ov::genai::EncodedVideo>& videos,
        ov::genai::VLMPerfMetrics& metrics,
        bool recalculate_merged_embeddings = true,
        const std::vector<size_t>& image_sequence = {},
        const std::vector<size_t>& videos_sequence = {},
        const std::vector<std::pair<std::size_t, std::size_t>>& history_vision_count = {}) override;

    ov::Tensor get_inputs_embeds(const std::string& prompt,
                                 const std::vector<ov::genai::EncodedImage>& images,
                                 const std::vector<ov::genai::EncodedVideo>& videos,
                                 const std::vector<ov::genai::EncodedAudio>& audios,
                                 ov::genai::VLMPerfMetrics& metrics,
                                 bool recalculate_merged_embeddings,
                                 const std::vector<size_t>& image_sequence,
                                 const std::vector<size_t>& videos_sequence,
                                 const std::vector<size_t>& audios_sequence,
                                 const std::vector<std::pair<std::size_t, std::size_t>>& history_vision_count) override;

    std::vector<ov::genai::EncodedImage> encode_images(const std::vector<ov::Tensor>& images) override;

    std::vector<ov::genai::EncodedVideo> encode_videos(const std::vector<ov::Tensor>& videos,
                                                       const std::vector<VideoMetadata>& videos_metadata = {}) override;

    std::vector<ov::genai::EncodedAudio> encode_audios(const std::vector<ov::Tensor>& audios) override;

    NormalizedPrompt normalize_prompt(const std::string& prompt,
                                      size_t base_id,
                                      const std::vector<EncodedImage>& images) const override;

    NormalizedPrompt normalize_prompt(const std::string& prompt,
                                      size_t base_image_id,
                                      size_t base_video_id,
                                      const std::vector<EncodedImage>& images,
                                      const std::vector<EncodedVideo>& videos) const override;

    NormalizedPrompt normalize_prompt(const std::string& prompt,
                                      size_t base_image_id,
                                      size_t base_video_id,
                                      size_t base_audio_id,
                                      const std::vector<EncodedImage>& images,
                                      const std::vector<EncodedVideo>& videos,
                                      const std::vector<EncodedAudio>& audios) const override;

    const std::unordered_map<std::string, ov::Tensor>& get_lm_extra_inputs() const override;

    std::function<ov::Tensor(const ov::Tensor& new_input_ids)> get_per_layer_embeddings_callback() override {
        if (!has_per_layer_embeddings()) {
            return nullptr;
        }

        return [this](const ov::Tensor& input_ids) {
            release_prompt_per_layer_extra_input();
            return get_per_layer_embeddings(input_ids);
        };
    }

    std::function<void(const ov::Tensor& new_input_ids, ov::Tensor& dst_output)>
    get_per_layer_embeddings_into_callback() override {
        if (!has_per_layer_embeddings()) {
            return nullptr;
        }

        return [this](const ov::Tensor& input_ids, ov::Tensor& dst_output) {
            release_prompt_per_layer_extra_input();
            infer_per_layer_embeddings_into(input_ids, dst_output);
        };
    }

    ov::RemoteContext get_per_layer_embeddings_remote_context() const override {
        return m_ple_remote_context;
    }

private:
    std::unique_ptr<AudioEncoderGemma4> m_audio_encoder;

    // Per-layer text embeddings model (Gemma4-specific)
    std::unique_ptr<CircularBufferQueue<ov::InferRequest>> m_per_layer_embeddings_requests = nullptr;
    ov::RemoteContext m_ple_remote_context;
    size_t m_ple_num_layers = 0;
    size_t m_ple_hidden_size = 0;

    // Extra inputs to pass to the language model
    std::unordered_map<std::string, ov::Tensor> m_lm_extra_inputs;

    void init_per_layer_embeddings_model(ov::CompiledModel& compiled, const std::string& device);
    void infer_per_layer_embeddings_into(const ov::Tensor& input_ids, ov::Tensor& dst_output);
    void release_prompt_per_layer_extra_input();

    void expand_video_tags_in_prompt(std::string& unified_prompt,
                                     const std::vector<EncodedVideo>& encoded_videos,
                                     const std::vector<size_t>& videos_sequence,
                                     size_t video_base_id) const;

    void expand_audio_tags_in_prompt(std::string& unified_prompt,
                                     const std::vector<EncodedAudio>& encoded_audios,
                                     const std::vector<size_t>& audios_sequence,
                                     size_t audio_base_id) const;

    ov::Tensor get_per_layer_embeddings(const ov::Tensor& input_ids);

    bool has_per_layer_embeddings() const {
        return m_vlm_config.hidden_size_per_layer_input > 0;
    }

    bool has_token_type_ids() const;
    
    ov::Tensor get_token_type_ids(const ov::Tensor& input_ids);

    int64_t m_image_token_id = -1;
    int64_t m_video_token_id = -1;
    std::once_flag m_vision_token_ids_once_flag;

    void encode_vision_token_ids();

    void patch_chat_template();
};

}  // namespace ov::genai

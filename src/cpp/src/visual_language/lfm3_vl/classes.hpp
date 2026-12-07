// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "visual_language/inputs_embedder.hpp"

namespace ov::genai {

class VisionEncoderLFM3VL : public VisionEncoder {
public:
    VisionEncoderLFM3VL(const std::filesystem::path& model_dir, const std::string& device, const ov::AnyMap properties);

    VisionEncoderLFM3VL(const ModelsMap& models_map,
                        const std::filesystem::path& config_dir_path,
                        const std::string& device,
                        const ov::AnyMap device_config);

    EncodedImage encode(const ov::Tensor& image, const ov::AnyMap& config_map) override;
    EncodedVideo encode_frames(const std::vector<ov::Tensor>& frames) override;

private:
    /// Normalize / patchify run inside the vision model on u8 frames (default).
    /// VISION_PREPROCESS=CPP keeps the CPU loop that fills the f32 pixel_values input.
    bool m_use_ov_vision_preprocess = true;

    void compile_vision_encoder(const std::shared_ptr<ov::Model>& model,
                                const std::string& device,
                                const ov::AnyMap& properties);

    EncodedVideo encode_frames_with_config(const std::vector<ov::Tensor>& frames,
                                          const ProcessorConfig& config,
                                          bool is_video);
};

class InputsEmbedderLFM3VL : public InputsEmbedder::IInputsEmbedder {
public:
    InputsEmbedderLFM3VL(const VLMConfig& vlm_config,
                         const VLMModelSource& source,
                         const Tokenizer& tokenizer,
                         const std::string& device,
                         const ov::AnyMap device_config);

    std::vector<EncodedImage> encode_images(const std::vector<ov::Tensor>& images) override;
    std::vector<EncodedVideo> encode_videos(const std::vector<ov::Tensor>& videos,
                                          const std::vector<VideoMetadata>& videos_metadata = {}) override;

    NormalizedPrompt normalize_prompt(const std::string& prompt,
                                      size_t base_id,
                                      const std::vector<EncodedImage>& images) const override;

    NormalizedPrompt normalize_prompt(const std::string& prompt,
                                      size_t base_image_id,
                                      size_t base_video_id,
                                      const std::vector<EncodedImage>& images,
                                      const std::vector<EncodedVideo>& videos) const override;

    ov::Tensor get_inputs_embeds(const std::string& prompt,
                                const std::vector<EncodedImage>& images,
                                VLMPerfMetrics& metrics,
                                bool recalculate_merged_embeddings = true,
                                const std::vector<size_t>& image_sequence = {}) override;

    ov::Tensor get_inputs_embeds(const std::string& prompt,
                                const std::vector<EncodedImage>& images,
                                const std::vector<EncodedVideo>& videos,
                                VLMPerfMetrics& metrics,
                                bool recalculate_merged_embeddings = true,
                                const std::vector<size_t>& image_sequence = {},
                                const std::vector<size_t>& videos_sequence = {},
                                const std::vector<std::pair<size_t, size_t>>& history_vision_count = {}) override;

protected:
    /// @brief Prompt ids of the last get_inputs_embeds() call.
    ov::Tensor m_last_input_ids;
};

}  // namespace ov::genai

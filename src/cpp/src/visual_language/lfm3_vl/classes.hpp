// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <utility>

#include "visual_language/inputs_embedder.hpp"

namespace ov::genai {

/// @brief The image processor's smart resize: rounds both sides to factor, keeps the aspect ratio and keeps the pixels
/// of all temporally padded frames within [min_pixels, max_pixels].
ImageSize lfm3_vl_smart_resize(size_t height,
                               size_t width,
                               size_t factor,
                               size_t num_frames,
                               size_t temporal_factor,
                               double min_pixels,
                               double max_pixels);

/// @brief Returns the index of the first grid (grids are sorted by area) that holds target, and target. If no grid
/// holds it, height x width is resized again with a lower max_pixels for the grid that keeps the most patches.
std::pair<size_t, ImageSize> lfm3_vl_fit_static_grid(size_t height,
                                                     size_t width,
                                                     size_t factor,
                                                     size_t patch_size,
                                                     const ImageSize& target,
                                                     const std::vector<ImageSize>& grids);

class VisionEncoderLFM3VL : public VisionEncoder {
public:
    VisionEncoderLFM3VL(const VLMModelSource& source, const std::string& device, const ov::AnyMap properties);

    EncodedImage encode(const ov::Tensor& image, const ov::AnyMap& config_map) override;
    EncodedVideo encode_frames(const std::vector<ov::Tensor>& frames) override;

private:
    /// @brief The vision model compiled for a fixed patch grid; smaller images are padded into it.
    struct StaticGrid {
        ImageSize grid;
        /// @brief Null for an on-demand grid.
        std::unique_ptr<CircularBufferQueue<ov::InferRequest>> requests;
        /// @brief Set only for an on-demand grid: compiled per image, a CACHE_DIR hit.
        std::shared_ptr<ov::Model> model;
    };
    /// @brief Sorted by area. Empty when the vision model is compiled with dynamic shapes.
    std::vector<StaticGrid> m_static_grids;
    std::string m_device;
    ov::AnyMap m_static_grid_properties;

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

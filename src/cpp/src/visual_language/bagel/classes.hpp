// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>

#include "visual_language/inputs_embedder.hpp"
#include "visual_language/vision_encoder.hpp"
#include "visual_language/vlm_config.hpp"

namespace ov::genai {

/// @brief BAGEL ViT encoder: native-resolution resize, patchify and a 2D position table (BagelImageProcessor).
class VisionEncoderBagel : public VisionEncoder {
public:
    VisionEncoderBagel(const std::filesystem::path& model_dir, const std::string& device, const ov::AnyMap properties);

    VisionEncoderBagel(const ModelsMap& models_map,
                       const std::filesystem::path& config_dir_path,
                       const std::string& device,
                       const ov::AnyMap properties);

    EncodedImage encode(const ov::Tensor& image, const ov::AnyMap& config_map) override;
};

/// @brief BAGEL inputs embedder: an image block shares one position and gets a 1-based token_type_ids index.
class InputsEmbedderBagel : public InputsEmbedder::IInputsEmbedder {
public:
    InputsEmbedderBagel(const VLMConfig& vlm_config,
                        const std::filesystem::path& model_dir,
                        const Tokenizer& tokenizer,
                        const std::string& device,
                        const ov::AnyMap device_config);

    InputsEmbedderBagel(const VLMConfig& vlm_config,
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

    const std::unordered_map<std::string, ov::Tensor>& get_lm_extra_inputs() const override;

    std::vector<ov::genai::EncodedImage> encode_images(const std::vector<ov::Tensor>& images) override;

    NormalizedPrompt normalize_prompt(const std::string& prompt,
                                      size_t base_id,
                                      const std::vector<EncodedImage>& images) const override;

    std::pair<ov::Tensor, std::optional<int64_t>> get_position_ids(size_t inputs_embeds_size,
                                                                   size_t history_size) override;

    std::pair<ov::Tensor, std::optional<int64_t>> get_generation_phase_position_ids(size_t inputs_embeds_size,
                                                                                    size_t history_size,
                                                                                    int64_t rope_delta) override;

protected:
    ov::Tensor apply_chat_template_tokenize(const std::string& prompt, ov::genai::VLMPerfMetrics& metrics) override;

private:
    void init_special_token_text(const std::filesystem::path& config_dir);

    std::unordered_map<std::string, ov::Tensor> m_lm_extra_inputs;

    std::string m_start_of_image_text;
    std::string m_image_pad_text;
    std::string m_end_of_image_text;
    std::string m_im_start_text;
    std::string m_im_end_text;
};

}  // namespace ov::genai

// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "openvino/genai/video_generation/text2video_pipeline.hpp"
#include "json_utils.hpp"
#include "video_generation/ltx2_pipeline.hpp"
#include "video_generation/ltx_pipeline.hpp"
#include "video_generation/wan_pipeline.hpp"

using namespace ov::genai;

Text2VideoPipeline::Text2VideoPipeline(std::shared_ptr<VideoPipeline> impl) : m_impl(std::move(impl)) {}

Text2VideoPipeline::Text2VideoPipeline(const std::filesystem::path& model_path) {
    const std::string class_name = utils::get_class_name(model_path);
    if (class_name == "LTXPipeline") {
        m_impl = std::make_shared<LTXPipeline>(VideoPipelineType::TEXT_2_VIDEO, model_path);
    } else if (class_name == "LTX2Pipeline") {
        m_impl = std::make_shared<LTX2Pipeline>(model_path);
    } else if (class_name == "WanPipeline") {
        m_impl = std::make_shared<WanPipeline>(model_path);
    } else {
        OPENVINO_THROW("Unsupported text to video generation pipeline '", class_name, "'");
    }
}

Text2VideoPipeline::Text2VideoPipeline(const std::filesystem::path& models_dir,
                                       const std::string& device,
                                       const AnyMap& properties) {
    const std::string class_name = utils::get_class_name(models_dir);
    if (class_name == "LTXPipeline") {
        m_impl = std::make_shared<LTXPipeline>(VideoPipelineType::TEXT_2_VIDEO, models_dir, device, properties);
    } else if (class_name == "LTX2Pipeline") {
        m_impl = std::make_shared<LTX2Pipeline>(models_dir, device, properties);
    } else if (class_name == "WanPipeline") {
        m_impl = std::make_shared<WanPipeline>(models_dir, device, properties);
    } else {
        OPENVINO_THROW("Unsupported text to video generation pipeline '", class_name, "'");
    }
}

Text2VideoPipeline Text2VideoPipeline::clone() {
    return Text2VideoPipeline(m_impl->clone());
}

VideoGenerationResult Text2VideoPipeline::generate(const std::string& positive_prompt, const ov::AnyMap& properties) {
    return m_impl->generate(positive_prompt, properties);
}

const VideoGenerationConfig& Text2VideoPipeline::get_generation_config() const {
    return m_impl->get_generation_config();
}

void Text2VideoPipeline::set_generation_config(const VideoGenerationConfig& generation_config) {
    m_impl->set_generation_config(generation_config);
}

void Text2VideoPipeline::reshape(int64_t num_videos_per_prompt,
                                 int64_t num_frames,
                                 int64_t height,
                                 int64_t width,
                                 float guidance_scale) {
    auto start_time = std::chrono::steady_clock::now();
    m_impl->reshape(num_videos_per_prompt, num_frames, height, width, guidance_scale);
    m_impl->save_load_time(start_time);

    // update config with the specified parameters, so that the user doesn't need to explicitly pass these as properties
    // to generate()
    auto config = m_impl->get_generation_config();
    config.num_videos_per_prompt = num_videos_per_prompt;
    config.num_frames = num_frames;
    config.height = height;
    config.width = width;
    config.guidance_scale = guidance_scale;

    set_generation_config(config);
}

void Text2VideoPipeline::compile(const std::string& device, const ov::AnyMap& properties) {
    auto start_time = std::chrono::steady_clock::now();
    m_impl->compile(device, properties);
    m_impl->save_load_time(start_time);
}

void Text2VideoPipeline::compile(const std::string& text_encode_device,
                                 const std::string& denoise_device,
                                 const std::string& vae_device,
                                 const ov::AnyMap& properties) {
    auto start_time = std::chrono::steady_clock::now();
    m_impl->compile(text_encode_device, denoise_device, vae_device, properties);
    m_impl->save_load_time(start_time);
}

VideoGenerationResult Text2VideoPipeline::decode(const ov::Tensor& latent) {
    return decode(latent, std::nullopt);
}

VideoGenerationResult Text2VideoPipeline::decode(const ov::Tensor& latent,
                                                 const std::optional<VideoGenerationConfig>& generation_config) {
    return m_impl->decode(latent, generation_config);
}

Text2VideoPipeline::~Text2VideoPipeline() = default;

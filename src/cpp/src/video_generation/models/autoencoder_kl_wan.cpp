// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "openvino/genai/video_generation/autoencoder_kl_wan.hpp"

#include <fstream>

#include "json_utils.hpp"
#include "utils.hpp"
#include "video_generation/models/vae_video_post_processing.hpp"

using namespace ov::genai;

AutoencoderKLWan::Config::Config(const std::filesystem::path& config_path) {
    std::ifstream file(config_path);
    OPENVINO_ASSERT(file.is_open(), "Failed to open ", config_path);

    nlohmann::json data = nlohmann::json::parse(file);
    using utils::read_json_param;

    read_json_param(data, "z_dim", z_dim);
    read_json_param(data, "scale_factor_spatial", scale_factor_spatial);
    read_json_param(data, "scale_factor_temporal", scale_factor_temporal);
    read_json_param(data, "latents_mean", latents_mean);
    read_json_param(data, "latents_std", latents_std);

    if (latents_mean.empty()) {
        latents_mean.assign(z_dim, 0.0f);
    }
    if (latents_std.empty()) {
        latents_std.assign(z_dim, 1.0f);
    }
    OPENVINO_ASSERT(latents_mean.size() == z_dim && latents_std.size() == z_dim,
                    "Wan VAE 'latents_mean' and 'latents_std' must have 'z_dim' (", z_dim, ") elements");
}

AutoencoderKLWan::AutoencoderKLWan(const std::filesystem::path& vae_decoder_path)
    : m_config(vae_decoder_path / "config.json") {
    m_decoder_model = utils::singleton_core().read_model(vae_decoder_path / "openvino_model.xml");
    video_generation_utils::merge_vae_video_post_processing(m_decoder_model, 1.0f);
}

AutoencoderKLWan::AutoencoderKLWan(const std::filesystem::path& vae_decoder_path,
                                   const std::string& device,
                                   const ov::AnyMap& properties)
    : AutoencoderKLWan(vae_decoder_path) {
    compile(device, properties);
}

AutoencoderKLWan::AutoencoderKLWan(const AutoencoderKLWan&) = default;

AutoencoderKLWan AutoencoderKLWan::clone() {
    OPENVINO_ASSERT((m_decoder_model != nullptr) ^ static_cast<bool>(m_decoder_request),
                    "AutoencoderKLWan must have exactly one of m_decoder_model or m_decoder_request initialized");

    AutoencoderKLWan cloned = *this;
    if (m_decoder_model) {
        cloned.m_decoder_model = m_decoder_model->clone();
    } else {
        cloned.m_decoder_request = m_decoder_request.get_compiled_model().create_infer_request();
    }
    return cloned;
}

const AutoencoderKLWan::Config& AutoencoderKLWan::get_config() const {
    return m_config;
}

AutoencoderKLWan& AutoencoderKLWan::compile(const std::string& device, const ov::AnyMap& properties) {
    OPENVINO_ASSERT(m_decoder_model, "Model has been already compiled. Cannot re-compile already compiled model");
    ov::CompiledModel compiled_model = utils::singleton_core().compile_model(m_decoder_model, device, properties);
    ov::genai::utils::print_compiled_model_properties(compiled_model, "Auto encoder KL Wan decoder model");
    m_decoder_request = compiled_model.create_infer_request();
    m_decoder_model.reset();

    return *this;
}

AutoencoderKLWan& AutoencoderKLWan::reshape(int64_t batch_size, int64_t num_frames, int64_t height, int64_t width) {
    OPENVINO_ASSERT(m_decoder_model, "Model has been already compiled. Cannot reshape already compiled model");

    const int64_t latent_num_frames = (num_frames - 1) / m_config.scale_factor_temporal + 1;
    const int64_t latent_height = height / m_config.scale_factor_spatial;
    const int64_t latent_width = width / m_config.scale_factor_spatial;

    const ov::PartialShape input_shape = m_decoder_model->input(0).get_partial_shape();
    m_decoder_model->reshape(
        std::map<size_t, ov::PartialShape>{{0, {batch_size, input_shape[1], latent_num_frames, latent_height, latent_width}}});

    return *this;
}

ov::Tensor AutoencoderKLWan::decode(const ov::Tensor& latent) {
    OPENVINO_ASSERT(m_decoder_request, "VAE decoder model must be compiled first. Cannot infer non-compiled model");

    // Write into an owned tensor - the request's internal buffer would be overwritten on the next decode() call
    const auto& output = m_decoder_request.get_compiled_model().output(0);
    ov::Shape video_shape;
    if (output.get_partial_shape().is_static()) {
        video_shape = output.get_shape();
    } else {
        const ov::Shape latent_shape = latent.get_shape();  // [B, C, F, H, W]
        const size_t temporal = static_cast<size_t>(m_config.scale_factor_temporal);
        const size_t spatial = static_cast<size_t>(m_config.scale_factor_spatial);
        video_shape = {latent_shape[0], (latent_shape[2] - 1) * temporal + 1, latent_shape[3] * spatial,
                       latent_shape[4] * spatial, 3};
    }
    ov::Tensor video(output.get_element_type(), video_shape);
    m_decoder_request.set_input_tensor(latent);
    m_decoder_request.set_output_tensor(video);
    m_decoder_request.infer();
    return video;
}

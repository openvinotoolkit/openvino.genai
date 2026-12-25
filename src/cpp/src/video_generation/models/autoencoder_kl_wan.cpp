// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "video_generation/models/autoencoder_kl_wan.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>

#include "json_utils.hpp"
#include "utils.hpp"
#include "video_generation/models/vae_video_post_processing.hpp"

using namespace ov::genai;

namespace {

constexpr const char* WITH_CACHE_MODEL = "openvino_model_with_cache.xml";

std::string cache_name(const char* prefix, size_t index) {
    return std::string(prefix) + std::to_string(index);
}

/// Copies frames [begin, end) of a [B, C, F, ...] tensor into a new [B, C, end - begin, ...] tensor.
ov::Tensor copy_frames(const ov::Tensor& src, size_t frame_dim, size_t begin, size_t end) {
    const ov::Shape src_shape = src.get_shape();
    ov::Shape dst_shape = src_shape;
    dst_shape[frame_dim] = end - begin;
    ov::Tensor dst(src.get_element_type(), dst_shape);

    size_t outer = 1, inner = src.get_element_type().size();
    for (size_t i = 0; i < frame_dim; ++i)
        outer *= src_shape[i];
    for (size_t i = frame_dim + 1; i < src_shape.size(); ++i)
        inner *= src_shape[i];
    const auto* src_data = static_cast<const uint8_t*>(src.data());
    auto* dst_data = static_cast<uint8_t*>(dst.data());
    const size_t count = (end - begin) * inner;
    for (size_t o = 0; o < outer; ++o)
        std::memcpy(dst_data + o * count, src_data + (o * src_shape[frame_dim] + begin) * inner, count);
    return dst;
}

/// Copies a [B, F, ...] tensor into frames [begin, begin + F) of a [B, F_total, ...] tensor.
void paste_frames(const ov::Tensor& src, ov::Tensor& dst, size_t begin) {
    const ov::Shape src_shape = src.get_shape(), dst_shape = dst.get_shape();
    // The video is allocated from the config's scale factors: a decoder that disagrees with them must not be copied
    // past the end of it.
    const bool frames_match = src_shape.size() == 5 && dst_shape.size() == 5 && src_shape[0] == dst_shape[0] &&
                              std::equal(src_shape.begin() + 2, src_shape.end(), dst_shape.begin() + 2) &&
                              src.get_element_type() == dst.get_element_type();
    OPENVINO_ASSERT(frames_match,
                    "VAE decoder output ",
                    src_shape,
                    " (",
                    src.get_element_type(),
                    ") does not match the video ",
                    dst_shape,
                    " (",
                    dst.get_element_type(),
                    "): the decoder disagrees with the VAE config");
    OPENVINO_ASSERT(begin + src_shape[1] <= dst_shape[1], "Decoded frames exceed the video length");
    size_t frame_bytes = src.get_element_type().size();
    for (size_t i = 2; i < src_shape.size(); ++i)
        frame_bytes *= src_shape[i];
    const auto* src_data = static_cast<const uint8_t*>(src.data());
    auto* dst_data = static_cast<uint8_t*>(dst.data());
    for (size_t b = 0; b < src_shape[0]; ++b)
        std::memcpy(dst_data + (b * dst_shape[1] + begin) * frame_bytes,
                    src_data + b * src_shape[1] * frame_bytes,
                    src_shape[1] * frame_bytes);
}

}  // namespace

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

    OPENVINO_ASSERT(scale_factor_spatial > 0 && scale_factor_temporal > 0,
                    "Wan VAE 'scale_factor_spatial' and 'scale_factor_temporal' must be positive, got ",
                    scale_factor_spatial,
                    " and ",
                    scale_factor_temporal);
    if (latents_mean.empty()) {
        latents_mean.assign(z_dim, 0.0f);
    }
    if (latents_std.empty()) {
        latents_std.assign(z_dim, 1.0f);
    }
    OPENVINO_ASSERT(latents_mean.size() == z_dim && latents_std.size() == z_dim,
                    "Wan VAE 'latents_mean' and 'latents_std' must have 'z_dim' (", z_dim, ") elements");
    for (size_t c = 0; c < latents_std.size(); ++c) {
        OPENVINO_ASSERT(std::isfinite(latents_std[c]) && latents_std[c] > 0.0f,
                        "Wan VAE 'latents_std' must be positive finite numbers, got ",
                        latents_std[c],
                        " for channel ",
                        c);
    }
}

AutoencoderKLWan::AutoencoderKLWan(const std::filesystem::path& vae_decoder_path)
    : m_config(vae_decoder_path / "config.json") {
    m_decoder_model = utils::singleton_core().read_model(vae_decoder_path / "openvino_model.xml");
    video_generation_utils::merge_vae_video_post_processing(m_decoder_model, 1.0f);
    if (std::filesystem::exists(vae_decoder_path / WITH_CACHE_MODEL)) {
        m_decoder_with_cache_model = utils::singleton_core().read_model(vae_decoder_path / WITH_CACHE_MODEL);
        OPENVINO_ASSERT(m_decoder_with_cache_model->inputs().size() == m_decoder_model->outputs().size() &&
                            m_decoder_with_cache_model->outputs().size() == m_decoder_model->outputs().size(),
                        "The Wan VAE decoder models have different numbers of caches");
        video_generation_utils::merge_vae_video_post_processing(m_decoder_with_cache_model, 1.0f);
    }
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
        if (m_decoder_with_cache_model)
            cloned.m_decoder_with_cache_model = m_decoder_with_cache_model->clone();
    } else {
        cloned.m_decoder_request = m_decoder_request.get_compiled_model().create_infer_request();
        if (m_decoder_with_cache_request)
            cloned.m_decoder_with_cache_request =
                m_decoder_with_cache_request.get_compiled_model().create_infer_request();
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
    if (m_decoder_with_cache_model) {
        ov::CompiledModel with_cache =
            utils::singleton_core().compile_model(m_decoder_with_cache_model, device, properties);
        ov::genai::utils::print_compiled_model_properties(with_cache, "Auto encoder KL Wan decoder model with cache");
        m_decoder_with_cache_request = with_cache.create_infer_request();
        m_decoder_with_cache_model.reset();
    }

    return *this;
}

AutoencoderKLWan& AutoencoderKLWan::reshape(int64_t batch_size, int64_t num_frames, int64_t height, int64_t width) {
    OPENVINO_ASSERT(m_decoder_model, "Model has been already compiled. Cannot reshape already compiled model");

    const int64_t latent_num_frames = (num_frames - 1) / m_config.scale_factor_temporal + 1;
    const int64_t latent_height = height / m_config.scale_factor_spatial;
    const int64_t latent_width = width / m_config.scale_factor_spatial;

    const ov::PartialShape input_shape = m_decoder_model->input(0).get_partial_shape();
    if (!m_decoder_with_cache_model) {
        m_decoder_model->reshape(std::map<size_t, ov::PartialShape>{
            {0, {batch_size, input_shape[1], latent_num_frames, latent_height, latent_width}}});
        return *this;
    }
    // Only the model with the cache, which decodes all latent frames but the first, gets static shapes. The first model
    // stays dynamic: with a single frame its temporal upsampling branch is empty, which static shape inference rejects
    // (and a dynamic frame dimension gets a lower bound of 2). The caches hold 2 frames whatever the number of frames:
    // their shapes are read from a copy of the first model reshaped to 2 latent frames.
    const std::shared_ptr<ov::Model> shapes_model = m_decoder_model->clone();
    shapes_model->reshape(std::map<size_t, ov::PartialShape>{{0, {batch_size, input_shape[1], 2, latent_height, latent_width}}});
    std::map<std::string, ov::PartialShape> with_cache_shapes{
        {m_decoder_with_cache_model->input(0).get_any_name(), {batch_size, input_shape[1], 1, latent_height, latent_width}}};
    for (size_t i = 1; i < shapes_model->outputs().size(); ++i)
        with_cache_shapes[cache_name("past_cache.", i - 1)] = shapes_model->output(i).get_partial_shape();
    m_decoder_with_cache_model->reshape(with_cache_shapes);

    return *this;
}

ov::Tensor AutoencoderKLWan::decode(const ov::Tensor& latent) {
    OPENVINO_ASSERT(m_decoder_request, "VAE decoder model must be compiled first. Cannot infer non-compiled model");
    if (m_decoder_with_cache_request)
        return decode_with_cache(latent);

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
    m_decoder_request.set_output_tensor(0, video);
    m_decoder_request.infer();
    return video;
}

ov::Tensor AutoencoderKLWan::decode_with_cache(const ov::Tensor& latent) {
    const ov::Shape latent_shape = latent.get_shape();  // [B, C, F, H, W]
    const size_t num_latent_frames = latent_shape[2];
    const size_t temporal = static_cast<size_t>(m_config.scale_factor_temporal);
    const size_t spatial = static_cast<size_t>(m_config.scale_factor_spatial);
    const size_t num_caches = m_decoder_request.get_compiled_model().outputs().size() - 1;
    ov::Tensor video(m_decoder_request.get_compiled_model().output(0).get_element_type(),
                     {latent_shape[0], (num_latent_frames - 1) * temporal + 1, latent_shape[3] * spatial,
                      latent_shape[4] * spatial, 3});

    // The first latent frame gives one frame and the cache after it
    m_decoder_request.set_input_tensor(copy_frames(latent, 2, 0, 1));
    m_decoder_request.infer();
    paste_frames(m_decoder_request.get_output_tensor(0), video, 0);

    // The caches are copied after every step: an output buffer of the request cannot be its next input
    std::vector<ov::Tensor> caches(num_caches);
    for (size_t i = 0; i < num_caches; ++i) {
        const ov::Tensor present = m_decoder_request.get_output_tensor(i + 1);
        caches[i] = ov::Tensor(present.get_element_type(), present.get_shape());
        present.copy_to(caches[i]);
        m_decoder_with_cache_request.set_tensor(cache_name("past_cache.", i), caches[i]);
    }
    for (size_t frame = 1; frame < num_latent_frames; ++frame) {
        m_decoder_with_cache_request.set_input_tensor(0, copy_frames(latent, 2, frame, frame + 1));
        m_decoder_with_cache_request.infer();
        paste_frames(m_decoder_with_cache_request.get_output_tensor(0), video, 1 + (frame - 1) * temporal);
        if (frame + 1 < num_latent_frames) {
            for (size_t i = 0; i < num_caches; ++i)
                m_decoder_with_cache_request.get_tensor(cache_name("present_cache.", i)).copy_to(caches[i]);
        }
    }
    return video;
}

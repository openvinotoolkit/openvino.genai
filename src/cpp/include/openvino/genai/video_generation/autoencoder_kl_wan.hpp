// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include "openvino/core/any.hpp"
#include "openvino/runtime/infer_request.hpp"
#include "openvino/runtime/properties.hpp"
#include "openvino/runtime/tensor.hpp"
#include "openvino/genai/visibility.hpp"

namespace ov::genai {

/// @brief Decoder of the Wan video VAE (diffusers `AutoencoderKLWan`) exported by optimum-intel or genai-cli.
/// The video post-processing is merged into the model: 'decode' returns u8 frames [B, F, H, W, 3].
/// 'openvino_model.xml' decodes the whole video at once. When the directory also has 'openvino_model_with_cache.xml'
/// (genai-cli), the first latent frame is decoded by 'openvino_model.xml' and every following one by
/// 'openvino_model_with_cache.xml' with the feature cache of the causal convolutions, as diffusers decodes: the memory
/// does not grow with the number of frames.
class OPENVINO_GENAI_EXPORTS AutoencoderKLWan {
public:
    struct OPENVINO_GENAI_EXPORTS Config {
        size_t z_dim = 16;
        int64_t scale_factor_spatial = 8;
        int64_t scale_factor_temporal = 4;
        std::vector<float> latents_mean;
        std::vector<float> latents_std;

        explicit Config(const std::filesystem::path& config_path);
    };

    explicit AutoencoderKLWan(const std::filesystem::path& vae_decoder_path);

    AutoencoderKLWan(const std::filesystem::path& vae_decoder_path,
                     const std::string& device,
                     const ov::AnyMap& properties = {});

    template <typename... Properties,
              typename std::enable_if<ov::util::StringAny<Properties...>::value, bool>::type = true>
    AutoencoderKLWan(const std::filesystem::path& vae_decoder_path, const std::string& device, Properties&&... properties)
        : AutoencoderKLWan(vae_decoder_path, device, ov::AnyMap{std::forward<Properties>(properties)...}) {}

    AutoencoderKLWan(const AutoencoderKLWan&);

    AutoencoderKLWan clone();

    const Config& get_config() const;

    AutoencoderKLWan& compile(const std::string& device, const ov::AnyMap& properties = {});

    template <typename... Properties>
    ov::util::EnableIfAllStringAny<AutoencoderKLWan&, Properties...> compile(const std::string& device,
                                                                           Properties&&... properties) {
        return compile(device, ov::AnyMap{std::forward<Properties>(properties)...});
    }

    /// @brief Reshapes the decoder to static shapes. Sizes are in pixel space.
    AutoencoderKLWan& reshape(int64_t batch_size, int64_t num_frames, int64_t height, int64_t width);

    /// @brief Decodes denormalized latents [B, z_dim, F, H, W] into u8 frames [B, (F - 1) * temporal + 1, H * spatial,
    /// W * spatial, 3].
    ov::Tensor decode(const ov::Tensor& latent);

private:
    ov::Tensor decode_with_cache(const ov::Tensor& latent);

    Config m_config;
    ov::InferRequest m_decoder_request;
    std::shared_ptr<ov::Model> m_decoder_model;
    // Optional: one latent frame and 'past_cache.<i>' -> scale_factor_temporal frames and 'present_cache.<i>'
    ov::InferRequest m_decoder_with_cache_request;
    std::shared_ptr<ov::Model> m_decoder_with_cache_model;
};

}  // namespace ov::genai

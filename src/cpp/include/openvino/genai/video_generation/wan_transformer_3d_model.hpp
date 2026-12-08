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

/// @brief Wrapper of the Wan transformer (diffusers `WanTransformer3DModel`) exported by optimum-intel.
/// The model takes the latents unpacked, as [B, C, F, H, W], and computes the patch embedding and RoPE internally.
class OPENVINO_GENAI_EXPORTS WanTransformer3DModel {
public:
    struct OPENVINO_GENAI_EXPORTS Config {
        size_t in_channels = 16;
        size_t out_channels = 16;
        /// (temporal, height, width) patch size
        std::vector<size_t> patch_size = {1, 2, 2};
        size_t text_dim = 4096;

        explicit Config(const std::filesystem::path& config_path);
    };

    explicit WanTransformer3DModel(const std::filesystem::path& root_dir);

    WanTransformer3DModel(const std::filesystem::path& root_dir,
                          const std::string& device,
                          const ov::AnyMap& properties = {});

    template <typename... Properties,
              typename std::enable_if<ov::util::StringAny<Properties...>::value, bool>::type = true>
    WanTransformer3DModel(const std::filesystem::path& root_dir, const std::string& device, Properties&&... properties)
        : WanTransformer3DModel(root_dir, device, ov::AnyMap{std::forward<Properties>(properties)...}) {}

    WanTransformer3DModel(const WanTransformer3DModel&);

    WanTransformer3DModel clone();

    const Config& get_config() const;

    /// @brief Reshapes the model to static shapes. Sizes are in latent space.
    WanTransformer3DModel& reshape(int64_t batch_size,
                                   int64_t latent_num_frames,
                                   int64_t latent_height,
                                   int64_t latent_width,
                                   int64_t max_sequence_length);

    WanTransformer3DModel& compile(const std::string& device, const ov::AnyMap& properties = {});

    template <typename... Properties>
    ov::util::EnableIfAllStringAny<WanTransformer3DModel&, Properties...> compile(const std::string& device,
                                                                                Properties&&... properties) {
        return compile(device, ov::AnyMap{std::forward<Properties>(properties)...});
    }

    /// @brief Rank of the 'timestep' input: 2 for a per-token [B, S] timestep (Wan2.2 TI2V, `expand_timesteps`),
    /// 1 for a per-sample [B] timestep.
    size_t get_timestep_rank() const;

    /// @brief Runs the transformer.
    /// @param hidden_states Latents [B, C, F, H, W]
    /// @param timestep [B] or [B, S] timestep, see 'get_timestep_rank()'
    /// @param encoder_hidden_states Text embeddings [B, L, text_dim]
    /// @return The predicted flow [B, C, F, H, W], owned by the caller
    ov::Tensor infer(const ov::Tensor& hidden_states, const ov::Tensor& timestep, const ov::Tensor& encoder_hidden_states);

    /// @brief Runs the transformer with the same timestep for every sample and latent token.
    ov::Tensor infer(const ov::Tensor& hidden_states, float timestep, const ov::Tensor& encoder_hidden_states);

private:
    Config m_config;
    ov::InferRequest m_request;
    std::shared_ptr<ov::Model> m_model;
    size_t m_timestep_rank = 1;
};

}  // namespace ov::genai

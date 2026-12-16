// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "openvino/core/any.hpp"
#include "openvino/genai/lora_adapter.hpp"
#include "openvino/genai/visibility.hpp"
#include "openvino/runtime/infer_request.hpp"
#include "openvino/runtime/properties.hpp"
#include "openvino/runtime/tensor.hpp"

namespace ov::genai {

class OPENVINO_GENAI_EXPORTS LTXVideoTransformer3DModel {
public:
    struct OPENVINO_GENAI_EXPORTS Config {
        // add params if necessary
        size_t in_channels = 128;
        size_t patch_size = 1;
        size_t patch_size_t = 1;

        explicit Config(const std::filesystem::path& config_path);
    };

    explicit LTXVideoTransformer3DModel(const std::filesystem::path& root_dir);

    LTXVideoTransformer3DModel(const std::filesystem::path& root_dir,
                          const std::string& device,
                          const ov::AnyMap& properties = {});

    LTXVideoTransformer3DModel(const LTXVideoTransformer3DModel&);

    LTXVideoTransformer3DModel clone();

    const Config& get_config() const;

    LTXVideoTransformer3DModel& compile(const std::string& device, const ov::AnyMap& properties = {});

    template <typename... Properties>
    ov::util::EnableIfAllStringAny<LTXVideoTransformer3DModel&, Properties...> compile(const std::string& device,
                                                                                  Properties&&... properties) {
        return compile(device, ov::AnyMap{std::forward<Properties>(properties)...});
    }

    void set_hidden_states(const std::string& tensor_name, const ov::Tensor& encoder_hidden_states);

    void set_adapters(const std::optional<AdapterConfig>& adapters);

    void unload();

    void reload();

    ov::Tensor infer(const ov::Tensor& latent, const ov::Tensor& timestep);

    /// @brief Builds the 'timestep' input matching the compiled model and runs inference.
    /// Legacy exports take a rank-1 [B] timestep, current ones a rank-2 [B, S] per-token timestep.
    ov::Tensor infer(const ov::Tensor& latent, float timestep);

    LTXVideoTransformer3DModel& reshape(int64_t batch_size, int64_t num_frames, int64_t height, int64_t width, int64_t tokenizer_model_max_length);

    size_t get_expected_batch_size() const;
    size_t get_request_input_batch();

    /// @brief Rank of the compiled model's 'timestep' input: 1 for legacy [B] exports,
    /// 2 for [B, S] per-token conditioning.
    size_t get_timestep_rank();

private:
    class Inference;
    std::shared_ptr<Inference> m_impl;

    Config m_config;
    AdapterController m_adapter_controller;
    std::string m_lora_prefix;
    ov::InferRequest m_request;
    std::shared_ptr<ov::Model> m_model;
    size_t m_expected_batch_size = 0;
    int64_t m_spatial_compression_ratio, m_temporal_compression_ratio; // calculated based on vae config, needed for reshape
    std::filesystem::path m_model_xml;
    std::string m_device;
    ov::AnyMap m_compile_properties;
    bool m_sequential_loading = false;
    bool m_is_reshaped = false;
    std::map<std::string, ov::Tensor> m_pending_hidden_states;
    std::optional<AdapterConfig> m_pending_adapters;

    class InferenceDynamic;
    class InferenceStaticBS1;
};

}  // namespace ov::genai

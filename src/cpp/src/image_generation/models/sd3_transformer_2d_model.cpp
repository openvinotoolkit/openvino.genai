// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "openvino/genai/image_generation/sd3_transformer_2d_model.hpp"
#include "image_generation/models/sd3transformer_2d_inference_dynamic.hpp"
#include "image_generation/models/sd3transformer_2d_inference_static_bs1.hpp"

#include <fstream>

#include "json_utils.hpp"
#include "utils.hpp"
#include "lora/helper.hpp"

namespace ov {
namespace genai {

size_t get_vae_scale_factor(const std::filesystem::path& vae_config_path);

SD3Transformer2DModel::Config::Config(const std::filesystem::path& config_path) {
    std::ifstream file(config_path);
    OPENVINO_ASSERT(file.is_open(), "Failed to open ", config_path);

    nlohmann::json data = nlohmann::json::parse(file);
    using utils::read_json_param;

    read_json_param(data, "sample_size", sample_size);
    read_json_param(data, "patch_size", patch_size);
    read_json_param(data, "in_channels", in_channels);
    read_json_param(data, "joint_attention_dim", joint_attention_dim);
}

SD3Transformer2DModel::SD3Transformer2DModel(const std::filesystem::path& root_dir)
    : m_config(root_dir / "config.json"),
      m_model_xml(root_dir / "openvino_model.xml") {
    m_model = utils::singleton_core().read_model(m_model_xml);
    m_vae_scale_factor = get_vae_scale_factor(root_dir.parent_path() / "vae_decoder" / "config.json");
}

SD3Transformer2DModel::SD3Transformer2DModel(const std::filesystem::path& root_dir,
                                             const std::string& device,
                                             const ov::AnyMap& properties)
    : m_config(root_dir / "config.json"),
      m_model_xml(root_dir / "openvino_model.xml") {
    m_vae_scale_factor = get_vae_scale_factor(root_dir.parent_path() / "vae_decoder" / "config.json");
    auto [cleaned_properties, sequential] = utils::extract_sequential_model_loading(properties);
    if (sequential) {
        m_device = device;
        m_compile_properties = utils::prepare_sequential_compile_properties(device, cleaned_properties);
        m_sequential_loading = true;
        return;
    }
    m_model = utils::singleton_core().read_model(m_model_xml);
    compile(device, cleaned_properties);
}

SD3Transformer2DModel::SD3Transformer2DModel(const std::string& model,
                                             const Tensor& weights,
                                             const Config& config,
                                             const size_t vae_scale_factor) :
    m_config(config), m_vae_scale_factor(vae_scale_factor) {
    m_model = utils::singleton_core().read_model(model, weights);
}

SD3Transformer2DModel::SD3Transformer2DModel(const std::string& model,
                                             const Tensor& weights,
                                             const Config& config,
                                             const size_t vae_scale_factor,
                                             const std::string& device,
                                             const ov::AnyMap& properties) :
    SD3Transformer2DModel(model, weights, config, vae_scale_factor) {
    compile(device, properties);
}

SD3Transformer2DModel::SD3Transformer2DModel(const SD3Transformer2DModel&) = default;

SD3Transformer2DModel SD3Transformer2DModel::clone() {
    OPENVINO_ASSERT(m_sequential_loading || ((m_model != nullptr) ^ (m_impl != nullptr)),
                    "SD3Transformer2DModel must have exactly one of m_model or m_impl initialized");

    SD3Transformer2DModel cloned = *this;
    
    if (m_model) {
        cloned.m_model = m_model->clone();
    } else if (m_impl) {
        cloned.m_impl = m_impl->clone();
    }

    return cloned;
}

const SD3Transformer2DModel::Config& SD3Transformer2DModel::get_config() const {
    return m_config;
}

SD3Transformer2DModel& SD3Transformer2DModel::reshape(int batch_size,
                                                      int height,
                                                      int width,
                                                      int tokenizer_model_max_length) {
    OPENVINO_ASSERT(m_model, "Model has been already compiled. Cannot reshape already compiled model");

    // hidden_states=latent_model_input,
    // timestep=timestep,
    // encoder_hidden_states=prompt_embeds,
    // pooled_projections=pooled_prompt_embeds,

    height /= m_vae_scale_factor;
    width /= m_vae_scale_factor;

    SD3Transformer2DModel::Inference::reshape(m_model, batch_size, height, width, tokenizer_model_max_length);
    m_is_reshaped = true;

    return *this;
}

SD3Transformer2DModel& SD3Transformer2DModel::compile(const std::string& device, const ov::AnyMap& properties) {
    auto [cleaned_properties, sequential] = utils::extract_sequential_model_loading(properties);
    if (sequential) {
        OPENVINO_ASSERT(!m_impl, "Model has been already compiled. Cannot re-compile already compiled model");
        m_device = device;
        m_compile_properties = utils::prepare_sequential_compile_properties(device, cleaned_properties);
        m_sequential_loading = true;
        if (!m_is_reshaped && !m_model_xml.empty()) {
            m_model.reset();
        }
        return *this;
    }

    OPENVINO_ASSERT(m_model, "Model has been already compiled. Cannot re-compile already compiled model");
    std::optional<AdapterConfig> adapters;
    auto filtered_properties = extract_adapters_from_properties(cleaned_properties, &adapters);
    if (adapters) {
        adapters->set_tensor_name_prefix(adapters->get_tensor_name_prefix().value_or("transformer"));
        m_adapter_controller = AdapterController(m_model, *adapters, device);
    }

    if (device.find("NPU") != std::string::npos) {
        m_impl = std::make_shared<SD3Transformer2DModel::InferenceStaticBS1>();
    }
    else {
        m_impl = std::make_shared<SD3Transformer2DModel::InferenceDynamic>();
    }

    m_impl->compile(m_model, device, *filtered_properties);

    // release the original model
    m_model.reset();

    return *this;
}

void SD3Transformer2DModel::unload() {
    if (!m_sequential_loading) {
        return;
    }
    m_impl.reset();
    m_pending_hidden_states.clear();
}

void SD3Transformer2DModel::reload() {
    if (!m_sequential_loading || m_impl) {
        return;
    }
    OPENVINO_ASSERT(!m_device.empty(), "Cannot reload SD3Transformer2DModel before compile");
    std::optional<AdapterConfig> adapters;
    auto filtered_properties = extract_adapters_from_properties(m_compile_properties, &adapters);

    if (m_device.find("NPU") != std::string::npos) {
        m_impl = std::make_shared<SD3Transformer2DModel::InferenceStaticBS1>();
    } else {
        m_impl = std::make_shared<SD3Transformer2DModel::InferenceDynamic>();
    }

    if (adapters) {
        auto model = m_model ? m_model->clone() : utils::singleton_core().read_model(m_model_xml);
        adapters->set_tensor_name_prefix(adapters->get_tensor_name_prefix().value_or("transformer"));
        m_adapter_controller = AdapterController(model, *adapters, m_device);
        m_impl->compile(model, m_device, *filtered_properties);
    } else if (!m_is_reshaped && !m_model_xml.empty()) {
        m_impl->compile(m_model_xml, m_device, *filtered_properties);
    } else {
        OPENVINO_ASSERT(m_model, "Cannot reload SD3Transformer2DModel without IR path or model");
        m_impl->compile(m_model->clone(), m_device, *filtered_properties);
    }

    for (const auto& [name, tensor] : m_pending_hidden_states) {
        m_impl->set_hidden_states(name, tensor);
    }
    m_pending_hidden_states.clear();
    if (m_pending_adapters) {
        m_impl->set_adapters(m_adapter_controller, *m_pending_adapters);
    }
}

void SD3Transformer2DModel::set_adapters(const std::optional<AdapterConfig>& adapters) {
    if (m_sequential_loading) {
        m_pending_adapters = adapters;
        if (!m_impl) {
            return;
        }
    }
    OPENVINO_ASSERT(m_impl, "Transformer model must be compiled first");
    if(adapters) {
        m_impl->set_adapters(m_adapter_controller, *adapters);
    }
}

void SD3Transformer2DModel::set_hidden_states(const std::string& tensor_name, ov::Tensor encoder_hidden_states) {
    if (m_sequential_loading && !m_impl) {
        m_pending_hidden_states[tensor_name] = utils::detach_tensor(encoder_hidden_states);
        return;
    }
    OPENVINO_ASSERT(m_impl, "Transformer model must be compiled first");
    m_impl->set_hidden_states(tensor_name, encoder_hidden_states);
}

ov::Tensor SD3Transformer2DModel::infer(const ov::Tensor latent_model_input, const ov::Tensor timestep) {
    if (!m_impl && m_sequential_loading) {
        reload();
    }
    OPENVINO_ASSERT(m_impl, "Transformer model must be compiled first. Cannot infer non-compiled model");
    return m_impl->infer(latent_model_input, timestep);
}

}  // namespace genai
}  // namespace ov

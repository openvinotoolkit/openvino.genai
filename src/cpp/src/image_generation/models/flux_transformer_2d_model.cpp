// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "openvino/genai/image_generation/flux_transformer_2d_model.hpp"

#include <fstream>

#include "json_utils.hpp"
#include "utils.hpp"
#include "lora/helper.hpp"

namespace ov {
namespace genai {

size_t get_vae_scale_factor(const std::filesystem::path& vae_config_path);

FluxTransformer2DModel::Config::Config(const std::filesystem::path& config_path) {
    std::ifstream file(config_path);
    OPENVINO_ASSERT(file.is_open(), "Failed to open ", config_path);

    nlohmann::json data = nlohmann::json::parse(file);
    using utils::read_json_param;

    read_json_param(data, "in_channels", in_channels);
    read_json_param(data, "guidance_embeds", guidance_embeds);
}

FluxTransformer2DModel::FluxTransformer2DModel(const std::filesystem::path& root_dir)
    : m_config(root_dir / "config.json"),
      m_model_xml(root_dir / "openvino_model.xml") {
    m_model = utils::singleton_core().read_model(m_model_xml);
    m_vae_scale_factor = ov::genai::get_vae_scale_factor(root_dir.parent_path() / "vae_decoder" / "config.json");
}

FluxTransformer2DModel::FluxTransformer2DModel(const std::filesystem::path& root_dir,
                                               const std::string& device,
                                               const ov::AnyMap& properties)
    : m_config(root_dir / "config.json"),
      m_model_xml(root_dir / "openvino_model.xml") {
    m_vae_scale_factor = ov::genai::get_vae_scale_factor(root_dir.parent_path() / "vae_decoder" / "config.json");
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

FluxTransformer2DModel::FluxTransformer2DModel(const std::string& model,
                                               const Tensor& weights,
                                               const Config& config,
                                               const size_t vae_scale_factor) :
    m_config(config), m_vae_scale_factor(vae_scale_factor) {
    m_model = utils::singleton_core().read_model(model, weights);
}

FluxTransformer2DModel::FluxTransformer2DModel(const std::string& model,
                                               const Tensor& weights,
                                               const Config& config,
                                               const size_t vae_scale_factor,
                                               const std::string& device,
                                               const ov::AnyMap& properties) :
    FluxTransformer2DModel(model, weights, config, vae_scale_factor) {
    compile(device, properties);
}

FluxTransformer2DModel::FluxTransformer2DModel(const FluxTransformer2DModel&) = default;

FluxTransformer2DModel FluxTransformer2DModel::clone() {
    OPENVINO_ASSERT(m_sequential_loading || ((m_model != nullptr) ^ static_cast<bool>(m_request)),
                    "FluxTransformer2DModel must have exactly one of m_model or m_request initialized");

    FluxTransformer2DModel cloned = *this;

    if (m_model) {
        cloned.m_model = m_model->clone();
    } else if (m_request) {
        cloned.m_request = m_request.get_compiled_model().create_infer_request();
    }

    return cloned;
}

const FluxTransformer2DModel::Config& FluxTransformer2DModel::get_config() const {
    return m_config;
}

FluxTransformer2DModel& FluxTransformer2DModel::reshape(int batch_size,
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

    std::map<std::string, ov::PartialShape> name_to_shape;

    for (auto&& input : m_model->inputs()) {
        std::string input_name = input.get_any_name();
        name_to_shape[input_name] = input.get_partial_shape();
        if (input_name == "timestep") {
            name_to_shape[input_name][0] = 1;
        } else if (input_name == "hidden_states") {
            // `pack_latents` reshapes to:
            // batch_size, h_half * w_half, num_channels_latents * 4
            name_to_shape[input_name] = {batch_size, height * width / 4, name_to_shape[input_name][2]};
        } else if (input_name == "encoder_hidden_states") {
            name_to_shape[input_name] = {batch_size, tokenizer_model_max_length, name_to_shape[input_name][2]};
        } else if (input_name == "pooled_projections") {
            name_to_shape[input_name] = {batch_size, name_to_shape[input_name][1]};
        } else if (input_name == "img_ids") {
            name_to_shape[input_name] = {height * width / 4, name_to_shape[input_name][1]};
        } else if (input_name == "txt_ids") {
            name_to_shape[input_name] = {tokenizer_model_max_length, name_to_shape[input_name][1]};
        } else if (input_name == "guidance") {
            name_to_shape[input_name] = {batch_size};
        }
    }

    m_model->reshape(name_to_shape);
    m_is_reshaped = true;

    return *this;
}

FluxTransformer2DModel& FluxTransformer2DModel::compile(const std::string& device, const ov::AnyMap& properties) {
    auto [cleaned_properties, sequential] = utils::extract_sequential_model_loading(properties);
    if (sequential) {
        OPENVINO_ASSERT(!m_request, "Model has been already compiled. Cannot re-compile already compiled model");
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
    ov::CompiledModel compiled_model = utils::singleton_core().compile_model(m_model, device, *filtered_properties);
    ov::genai::utils::print_compiled_model_properties(compiled_model, "Flux Transformer 2D model");
    m_request = compiled_model.create_infer_request();
    // release the original model
    m_model.reset();

    return *this;
}

void FluxTransformer2DModel::unload() {
    if (!m_sequential_loading) {
        return;
    }
    m_request = {};
    m_pending_hidden_states.clear();
}

void FluxTransformer2DModel::reload() {
    if (!m_sequential_loading || m_request) {
        return;
    }
    OPENVINO_ASSERT(!m_device.empty(), "Cannot reload FluxTransformer2DModel before compile");
    std::optional<AdapterConfig> adapters;
    auto filtered_properties = extract_adapters_from_properties(m_compile_properties, &adapters);
    ov::CompiledModel compiled_model;
    if (adapters) {
        auto model = m_model ? m_model->clone() : utils::singleton_core().read_model(m_model_xml);
        adapters->set_tensor_name_prefix(adapters->get_tensor_name_prefix().value_or("transformer"));
        m_adapter_controller = AdapterController(model, *adapters, m_device);
        compiled_model = utils::singleton_core().compile_model(model, m_device, *filtered_properties);
    } else if (!m_is_reshaped && !m_model_xml.empty()) {
        compiled_model = utils::singleton_core().compile_model(m_model_xml, m_device, *filtered_properties);
    } else {
        OPENVINO_ASSERT(m_model, "Cannot reload FluxTransformer2DModel without IR path or model");
        compiled_model = utils::singleton_core().compile_model(m_model, m_device, *filtered_properties);
    }
    ov::genai::utils::print_compiled_model_properties(compiled_model, "Flux Transformer 2D model");
    m_request = compiled_model.create_infer_request();
    for (const auto& [name, tensor] : m_pending_hidden_states) {
        m_request.set_tensor(name, tensor);
    }
    m_pending_hidden_states.clear();
    if (m_pending_adapters) {
        m_adapter_controller.apply(m_request, *m_pending_adapters);
    }
}

void FluxTransformer2DModel::set_hidden_states(const std::string& tensor_name, ov::Tensor encoder_hidden_states) {
    if (m_sequential_loading && !m_request) {
        m_pending_hidden_states[tensor_name] = utils::detach_tensor(encoder_hidden_states);
        return;
    }
    OPENVINO_ASSERT(m_request, "Transformer model must be compiled first");
    m_request.set_tensor(tensor_name, encoder_hidden_states);
}

void FluxTransformer2DModel::set_adapters(const std::optional<AdapterConfig>& adapters) {
    if (m_sequential_loading) {
        m_pending_adapters = adapters;
        if (!m_request) {
            return;
        }
    }
    OPENVINO_ASSERT(m_request, "Transformer model must be compiled first");
    if(adapters) {
        m_adapter_controller.apply(m_request, *adapters);
    }
}

ov::Tensor FluxTransformer2DModel::infer(const ov::Tensor latent_model_input, const ov::Tensor timestep) {
    if (!m_request && m_sequential_loading) {
        reload();
    }
    OPENVINO_ASSERT(m_request, "Transformer model must be compiled first. Cannot infer non-compiled model");

    m_request.set_tensor("hidden_states", latent_model_input);
    m_request.set_tensor("timestep", timestep);
    m_request.infer();

    return m_request.get_output_tensor();
}

}  // namespace genai
}  // namespace ov

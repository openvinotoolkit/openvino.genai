// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "openvino/genai/image_generation/qwen_image21_transformer_2d_model.hpp"

#include <fstream>

#include "json_utils.hpp"
#include "lora/helper.hpp"
#include "utils.hpp"

namespace ov {
namespace genai {

namespace {

// State variables of the prefix KV cache, one per block and per key/value.
constexpr const char* PREFIX_CACHE_STATE_PREFIX = "past_key_values.";

bool is_prefix_cache_state(const std::string& name) {
    return name.rfind(PREFIX_CACHE_STATE_PREFIX, 0) == 0;
}

}  // namespace

QwenImage21Transformer2DModel::Config::Config(const std::filesystem::path& config_path) {
    std::ifstream file(config_path);
    OPENVINO_ASSERT(file.is_open(), "Failed to open ", config_path);

    nlohmann::json data = nlohmann::json::parse(file);
    using utils::read_json_param;

    read_json_param(data, "in_channels", in_channels);
    read_json_param(data, "out_channels", out_channels);
    read_json_param(data, "context_in_dim", context_in_dim);
    read_json_param(data, "attention_head_dim", attention_head_dim);
    read_json_param(data, "num_layers", num_layers);
    if (data.contains("axes_dims_rope")) {
        axes_dims_rope = data["axes_dims_rope"].get<std::vector<size_t>>();
    }
}

QwenImage21Transformer2DModel::QwenImage21Transformer2DModel(const std::filesystem::path& root_dir)
    : m_config(root_dir / "config.json"),
      m_model_xml(root_dir / "openvino_model.xml") {
    m_model = utils::singleton_core().read_model(m_model_xml);
    for (const auto& variable : m_model->get_variables()) {
        m_has_prefix_cache |= is_prefix_cache_state(variable->get_info().variable_id);
    }
}

QwenImage21Transformer2DModel::QwenImage21Transformer2DModel(const std::filesystem::path& root_dir,
                                                             const std::string& device,
                                                             const ov::AnyMap& properties)
    : m_config(root_dir / "config.json"),
      m_model_xml(root_dir / "openvino_model.xml") {
    auto [cleaned_properties, sequential] = utils::extract_sequential_model_loading(properties);
    if (sequential) {
        m_device = device;
        m_compile_properties = utils::prepare_sequential_compile_properties(device, cleaned_properties);
        m_sequential_loading = true;
        return;
    }
    m_model = utils::singleton_core().read_model(m_model_xml);
    for (const auto& variable : m_model->get_variables()) {
        m_has_prefix_cache |= is_prefix_cache_state(variable->get_info().variable_id);
    }
    compile(device, cleaned_properties);
}

QwenImage21Transformer2DModel::QwenImage21Transformer2DModel(const QwenImage21Transformer2DModel&) = default;

QwenImage21Transformer2DModel QwenImage21Transformer2DModel::clone() {
    OPENVINO_ASSERT(m_sequential_loading || ((m_model != nullptr) ^ static_cast<bool>(m_request)),
                    "QwenImage21Transformer2DModel must have exactly one of m_model or m_request initialized");

    QwenImage21Transformer2DModel cloned = *this;

    if (m_model) {
        cloned.m_model = m_model->clone();
    } else if (m_request) {
        cloned.m_request = m_request.get_compiled_model().create_infer_request();
    }

    return cloned;
}

const QwenImage21Transformer2DModel::Config& QwenImage21Transformer2DModel::get_config() const {
    return m_config;
}

QwenImage21Transformer2DModel& QwenImage21Transformer2DModel::compile(const std::string& device,
                                                                      const ov::AnyMap& properties) {
    auto [cleaned_properties, sequential] = utils::extract_sequential_model_loading(properties);
    if (sequential) {
        OPENVINO_ASSERT(!m_request, "Model has been already compiled. Cannot re-compile already compiled model");
        m_device = device;
        m_compile_properties = utils::prepare_sequential_compile_properties(device, cleaned_properties);
        m_sequential_loading = true;
        if (!m_model_xml.empty()) {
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
    ov::genai::utils::print_compiled_model_properties(compiled_model, "QwenImage 2.1 Transformer 2D model");
    m_request = compiled_model.create_infer_request();
    // release the original model
    m_model.reset();

    return *this;
}

void QwenImage21Transformer2DModel::unload() {
    if (!m_sequential_loading) {
        return;
    }
    m_request = {};
    m_pending_hidden_states.clear();
}

void QwenImage21Transformer2DModel::reload() {
    if (!m_sequential_loading || m_request) {
        return;
    }
    OPENVINO_ASSERT(!m_device.empty(), "Cannot reload QwenImage21Transformer2DModel before compile");
    std::optional<AdapterConfig> adapters;
    auto filtered_properties = extract_adapters_from_properties(m_compile_properties, &adapters);
    ov::CompiledModel compiled_model;
    if (adapters) {
        auto model = m_model ? m_model->clone() : utils::singleton_core().read_model(m_model_xml);
        adapters->set_tensor_name_prefix(adapters->get_tensor_name_prefix().value_or("transformer"));
        m_adapter_controller = AdapterController(model, *adapters, m_device);
        compiled_model = utils::singleton_core().compile_model(model, m_device, *filtered_properties);
    } else if (!m_model_xml.empty()) {
        compiled_model = utils::singleton_core().compile_model(m_model_xml, m_device, *filtered_properties);
    } else {
        OPENVINO_ASSERT(m_model, "Cannot reload QwenImage21Transformer2DModel without IR path or model");
        compiled_model = utils::singleton_core().compile_model(m_model, m_device, *filtered_properties);
    }
    ov::genai::utils::print_compiled_model_properties(compiled_model, "QwenImage 2.1 Transformer 2D model");
    m_request = compiled_model.create_infer_request();
    m_has_prefix_cache = false;
    for (const ov::VariableState& state : m_request.query_state()) {
        m_has_prefix_cache |= is_prefix_cache_state(state.get_name());
    }
    for (const auto& [name, tensor] : m_pending_hidden_states) {
        m_request.set_tensor(name, tensor);
    }
    m_pending_hidden_states.clear();
    if (m_pending_adapters) {
        m_adapter_controller.apply(m_request, *m_pending_adapters);
    }
}

void QwenImage21Transformer2DModel::set_hidden_states(const std::string& tensor_name, ov::Tensor tensor) {
    if (m_sequential_loading && !m_request) {
        m_pending_hidden_states[tensor_name] = utils::detach_tensor(tensor);
        return;
    }
    OPENVINO_ASSERT(m_request, "Transformer model must be compiled first");
    m_request.set_tensor(tensor_name, tensor);
}

void QwenImage21Transformer2DModel::set_adapters(const std::optional<AdapterConfig>& adapters) {
    if (m_sequential_loading) {
        m_pending_adapters = adapters;
        if (!m_request) {
            return;
        }
    }
    OPENVINO_ASSERT(m_request, "Transformer model must be compiled first");
    if (adapters) {
        m_adapter_controller.apply(m_request, *adapters);
    }
}

ov::Tensor QwenImage21Transformer2DModel::infer(const ov::Tensor latent, const ov::Tensor timestep) {
    if (!m_request && m_sequential_loading) {
        reload();
    }
    OPENVINO_ASSERT(m_request, "Transformer model must be compiled first. Cannot infer non-compiled model");

    m_request.set_tensor("hidden_states", latent);
    m_request.set_tensor("timestep", timestep);
    m_request.infer();

    return m_request.get_output_tensor();
}

bool QwenImage21Transformer2DModel::has_prefix_cache() const {
    return m_has_prefix_cache;
}

void QwenImage21Transformer2DModel::reset_prefix_cache() {
    if (!m_request && m_sequential_loading) {
        reload();
    }
    OPENVINO_ASSERT(m_request, "Transformer model must be compiled first");
    for (ov::VariableState& state : m_request.query_state()) {
        if (is_prefix_cache_state(state.get_name())) {
            state.reset();
        }
    }
}

}  // namespace genai
}  // namespace ov

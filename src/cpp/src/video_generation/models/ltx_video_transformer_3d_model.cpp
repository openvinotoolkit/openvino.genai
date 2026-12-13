// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "openvino/genai/video_generation/ltx_video_transformer_3d_model.hpp"

#include <algorithm>
#include <fstream>
#include <numeric>

#include "json_utils.hpp"
#include "utils.hpp"
#include "lora/helper.hpp"
#include "lora/names_mapping.hpp"

using namespace ov::genai;

namespace {

std::pair<int64_t, int64_t> get_compression_ratio(const std::filesystem::path& config_path) {
    std::ifstream file(config_path);
    OPENVINO_ASSERT(file.is_open(), "Failed to open ", config_path);
    nlohmann::json data = nlohmann::json::parse(file);

    std::vector<bool> spatio_temporal_scaling;
    int64_t patch_size, patch_size_t;

    utils::read_json_param(data, "spatio_temporal_scaling", spatio_temporal_scaling);
    utils::read_json_param(data, "patch_size", patch_size);
    utils::read_json_param(data, "patch_size_t", patch_size_t);

    const auto compression_factor = std::pow(2, std::accumulate(spatio_temporal_scaling.begin(), spatio_temporal_scaling.end(), 0));
    const int64_t spatial_compression_ratio = patch_size * compression_factor;
    const int64_t temporal_compression_ratio = patch_size_t * compression_factor;

    return {spatial_compression_ratio, temporal_compression_ratio};
}

} // namespace

LTXVideoTransformer3DModel::Config::Config(const std::filesystem::path& config_path) {
    std::ifstream file(config_path);
    OPENVINO_ASSERT(file.is_open(), "Failed to open ", config_path);

    nlohmann::json data = nlohmann::json::parse(file);
    using utils::read_json_param;

    read_json_param(data, "in_channels", in_channels);
    read_json_param(data, "patch_size", patch_size);
    read_json_param(data, "patch_size_t", patch_size_t);
}

LTXVideoTransformer3DModel::LTXVideoTransformer3DModel(const std::filesystem::path& root_dir)
    : m_config(root_dir / "config.json"),
      m_model_xml(root_dir / "openvino_model.xml") {
    m_model = utils::singleton_core().read_model(m_model_xml);
    std::tie(m_spatial_compression_ratio, m_temporal_compression_ratio) = get_compression_ratio(root_dir.parent_path() / "vae_decoder" / "config.json");
}

LTXVideoTransformer3DModel::LTXVideoTransformer3DModel(const std::filesystem::path& root_dir,
                                                       const std::string& device,
                                                       const ov::AnyMap& properties)
    : m_config(root_dir / "config.json"),
      m_model_xml(root_dir / "openvino_model.xml") {
    std::tie(m_spatial_compression_ratio, m_temporal_compression_ratio) =
        get_compression_ratio(root_dir.parent_path() / "vae_decoder" / "config.json");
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

LTXVideoTransformer3DModel::LTXVideoTransformer3DModel(const LTXVideoTransformer3DModel&) = default;

LTXVideoTransformer3DModel LTXVideoTransformer3DModel::clone() {
    OPENVINO_ASSERT(m_sequential_loading || ((m_model != nullptr) ^ static_cast<bool>(m_request)),
                    "LTXVideoTransformer3DModel must have exactly one of m_model or m_request initialized");

    LTXVideoTransformer3DModel cloned = *this;

    if (m_model) {
        cloned.m_model = m_model->clone();
    } else if (m_request) {
        cloned.m_request = m_request.get_compiled_model().create_infer_request();
    }

    return cloned;
}

const LTXVideoTransformer3DModel::Config& LTXVideoTransformer3DModel::get_config() const {
    return m_config;
}

LTXVideoTransformer3DModel& LTXVideoTransformer3DModel::compile(const std::string& device, const ov::AnyMap& properties) {
    auto [cleaned_properties, sequential] = utils::extract_sequential_model_loading(properties);
    if (sequential) {
        OPENVINO_ASSERT(!m_request, "Model has been already compiled. Cannot re-compile already compiled model");
        m_device = device;
        m_compile_properties = utils::prepare_sequential_compile_properties(device, cleaned_properties);
        m_sequential_loading = true;
        if (m_model) {
            const auto& input_shape = m_model->input(0).get_partial_shape();
            m_expected_batch_size = input_shape.is_static() ? input_shape[0].get_length() : 0;
        }
        if (!m_is_reshaped && !m_model_xml.empty()) {
            m_model.reset();
        }
        return *this;
    }

    OPENVINO_ASSERT(m_model, "Model has been already compiled. Cannot re-compile already compiled model");
    std::optional<AdapterConfig> adapters;
    auto filtered_properties = extract_adapters_from_properties(cleaned_properties, &adapters);
    if (adapters) {
        m_lora_prefix = adapters->get_tensor_name_prefix().value_or(detect_lora_prefix(*adapters));
        adapters->set_tensor_name_prefix(m_lora_prefix);
        m_adapter_controller = AdapterController(m_model, *adapters, device);
    }
    ov::CompiledModel compiled_model = utils::singleton_core().compile_model(m_model, device, *filtered_properties);
    ov::genai::utils::print_compiled_model_properties(compiled_model, "LTX Video Transformer 3D model");
    m_request = compiled_model.create_infer_request();
    const auto& input_shape = compiled_model.input(0).get_partial_shape();
    m_expected_batch_size = input_shape.is_static() ? input_shape[0].get_length() : 0;

    // release the original model
    m_model.reset();

    return *this;
}

void LTXVideoTransformer3DModel::unload() {
    if (!m_sequential_loading) {
        return;
    }
    m_request = {};
    m_pending_hidden_states.clear();
}

void LTXVideoTransformer3DModel::reload() {
    if (!m_sequential_loading || m_request) {
        return;
    }
    OPENVINO_ASSERT(!m_device.empty(), "Cannot reload LTXVideoTransformer3DModel before compile");
    std::optional<AdapterConfig> adapters;
    auto filtered_properties = extract_adapters_from_properties(m_compile_properties, &adapters);
    ov::CompiledModel compiled_model;
    if (adapters) {
        auto model = m_model ? m_model->clone() : utils::singleton_core().read_model(m_model_xml);
        m_lora_prefix = adapters->get_tensor_name_prefix().value_or(detect_lora_prefix(*adapters));
        adapters->set_tensor_name_prefix(m_lora_prefix);
        m_adapter_controller = AdapterController(model, *adapters, m_device);
        compiled_model = utils::singleton_core().compile_model(model, m_device, *filtered_properties);
    } else if (!m_is_reshaped && !m_model_xml.empty()) {
        compiled_model = utils::singleton_core().compile_model(m_model_xml, m_device, *filtered_properties);
    } else {
        OPENVINO_ASSERT(m_model, "Cannot reload LTXVideoTransformer3DModel without IR path or model");
        compiled_model = utils::singleton_core().compile_model(m_model, m_device, *filtered_properties);
    }
    ov::genai::utils::print_compiled_model_properties(compiled_model, "LTX Video Transformer 3D model");
    m_request = compiled_model.create_infer_request();
    const auto& input_shape = compiled_model.input(0).get_partial_shape();
    m_expected_batch_size = input_shape.is_static() ? input_shape[0].get_length() : 0;
    for (const auto& [name, tensor] : m_pending_hidden_states) {
        m_request.set_tensor(name, tensor);
    }
    m_pending_hidden_states.clear();
    if (m_pending_adapters) {
        set_adapters(m_pending_adapters);
    }
}

void LTXVideoTransformer3DModel::set_hidden_states(const std::string& tensor_name, const ov::Tensor& encoder_hidden_states) {
    if (m_sequential_loading && !m_request) {
        m_pending_hidden_states[tensor_name] = utils::detach_tensor(encoder_hidden_states);
        return;
    }
    OPENVINO_ASSERT(m_request, "Transformer model must be compiled first");
    m_request.set_tensor(tensor_name, encoder_hidden_states);
}

void LTXVideoTransformer3DModel::set_adapters(const std::optional<AdapterConfig>& adapters) {
    if (m_sequential_loading) {
        m_pending_adapters = adapters;
        if (!m_request) {
            return;
        }
    }
    OPENVINO_ASSERT(m_request, "Transformer model must be compiled first");
    if (adapters) {
        if (*adapters && !adapters->get_tensor_name_prefix().has_value()) {
            AdapterConfig adapters_with_prefix = *adapters;
            adapters_with_prefix.set_tensor_name_prefix(m_lora_prefix);
            m_adapter_controller.apply(m_request, adapters_with_prefix);
        } else {
            m_adapter_controller.apply(m_request, *adapters);
        }
    }
}

ov::Tensor LTXVideoTransformer3DModel::infer(const ov::Tensor& latent_model_input, const ov::Tensor& timestep) {
    if (!m_request && m_sequential_loading) {
        reload();
    }
    OPENVINO_ASSERT(m_request, "Transformer model must be compiled first. Cannot infer non-compiled model");

    m_request.set_tensor("hidden_states", latent_model_input);
    m_request.set_tensor("timestep", timestep);
    m_request.infer();

    return m_request.get_output_tensor();
}

size_t LTXVideoTransformer3DModel::get_expected_batch_size() const {
    return m_expected_batch_size;
}

size_t LTXVideoTransformer3DModel::get_request_input_batch() {
    if (!m_request) {
        return 0;
    }
    const ov::Shape shape = m_request.get_input_tensor(0).get_shape();
    if (shape.empty()) {
        return 0;
    }
    return shape[0];
}

size_t LTXVideoTransformer3DModel::get_timestep_rank() {
    if (!m_request && m_sequential_loading) {
        reload();
    }
    OPENVINO_ASSERT(m_request, "Transformer model must be compiled first. Cannot query non-compiled model");
    return m_request.get_compiled_model().input("timestep").get_partial_shape().rank().get_length();
}

ov::Tensor LTXVideoTransformer3DModel::infer(const ov::Tensor& latent_model_input, float timestep) {
    if (!m_request && m_sequential_loading) {
        reload();
    }
    OPENVINO_ASSERT(m_request, "Transformer model must be compiled first. Cannot infer non-compiled model");

    // Legacy exports condition the whole video with a single rank-1 [B] timestep. Current ones take a
    // rank-2 [B, S] timestep, one entry per packed token, sized from the latents so the two always agree.
    const auto& timestep_shape = m_request.get_compiled_model().input("timestep").get_partial_shape();
    const auto timestep_rank = timestep_shape.rank().get_length();
    OPENVINO_ASSERT(timestep_rank == 1 || timestep_rank == 2,
                    "LTX-Video transformer expects a rank-1 or rank-2 'timestep' input, got rank ", timestep_rank);

    ov::Shape shape{1};
    if (timestep_rank == 2) {
        const ov::Shape& latent_shape = latent_model_input.get_shape();
        OPENVINO_ASSERT(latent_shape.size() == 3,
                        "Packed latents must be rank-3 [B, S, C], got rank ", latent_shape.size());
        // All tokens share one timestep; pass [B, 1] when allowed, since [B, S] increases memory with the token count.
        const bool broadcastable = timestep_shape[1].compatible(1);
        shape = {latent_shape[0], broadcastable ? size_t{1} : latent_shape[1]};
    }

    ov::Tensor timestep_tensor(ov::element::f32, shape);
    std::fill_n(timestep_tensor.data<float>(), timestep_tensor.get_size(), timestep);

    return infer(latent_model_input, timestep_tensor);
}

LTXVideoTransformer3DModel& LTXVideoTransformer3DModel::reshape(int64_t batch_size,
                                                            int64_t num_frames,
                                                            int64_t height,
                                                            int64_t width,
                                                            int64_t tokenizer_model_max_length) {
    OPENVINO_ASSERT(m_model, "Model has been already compiled. Cannot reshape already compiled model");

    // hidden_states=latent_model_input,
    // timestep=timestep,
    // encoder_hidden_states=prompt_embeds,
    // pooled_projections=pooled_prompt_embeds,

    size_t patch_size = get_config().patch_size;
    size_t patch_size_t = get_config().patch_size_t;

    num_frames = ((num_frames - 1) / m_temporal_compression_ratio + 1) / patch_size_t;
    height /=  (m_spatial_compression_ratio * patch_size);
    width /=  (m_spatial_compression_ratio * patch_size);

    std::map<std::string, ov::PartialShape> name_to_shape;

    // Packed token count shared by hidden_states and a rank-2 timestep.
    const int64_t video_sequence_length = num_frames * height * width;

    for (auto&& input : m_model->inputs()) {
        std::string input_name = input.get_any_name();
        name_to_shape[input_name] = input.get_partial_shape();
        if (input_name == "timestep") {
            const auto timestep_rank = name_to_shape[input_name].rank().get_length();
            OPENVINO_ASSERT(timestep_rank == 1 || timestep_rank == 2,
                            "LTX-Video transformer expects a rank-1 or rank-2 'timestep' input, got rank ",
                            timestep_rank);
            if (timestep_rank == 2) {
                name_to_shape[input_name] = {batch_size, video_sequence_length};
            } else {
                name_to_shape[input_name][0] = 1;
            }
        } else if (input_name == "encoder_hidden_states") {
            name_to_shape[input_name] = {batch_size, tokenizer_model_max_length, name_to_shape[input_name][2]};
        } else if (input_name == "hidden_states") {
            name_to_shape[input_name] = {batch_size, video_sequence_length, name_to_shape[input_name][2]};
        } else if (input_name == "encoder_attention_mask") {
            name_to_shape[input_name] = {batch_size, tokenizer_model_max_length};
        }
    }

    m_model->reshape(name_to_shape);
    m_is_reshaped = true;

    return *this;
}

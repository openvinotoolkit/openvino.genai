// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "openvino/genai/video_generation/wan_transformer_3d_model.hpp"

#include <cstring>
#include <fstream>

#include "json_utils.hpp"
#include "utils.hpp"

using namespace ov::genai;

WanTransformer3DModel::Config::Config(const std::filesystem::path& config_path) {
    std::ifstream file(config_path);
    OPENVINO_ASSERT(file.is_open(), "Failed to open ", config_path);

    nlohmann::json data = nlohmann::json::parse(file);
    using utils::read_json_param;

    read_json_param(data, "in_channels", in_channels);
    read_json_param(data, "out_channels", out_channels);
    if (data.contains("patch_size") && data["patch_size"].is_array()) {
        // Checked in the JSON: reading a negative number into size_t would silently wrap it to a huge value.
        for (const auto& value : data["patch_size"]) {
            OPENVINO_ASSERT(value.is_number_integer() && value.get<int64_t>() > 0,
                            "Wan transformer 'patch_size' must hold positive integers, got ",
                            value.dump());
        }
    }
    read_json_param(data, "patch_size", patch_size);
    read_json_param(data, "text_dim", text_dim);
    OPENVINO_ASSERT(patch_size.size() == 3, "Wan transformer 'patch_size' must have 3 elements, got ", patch_size.size());
}

WanTransformer3DModel::WanTransformer3DModel(const std::filesystem::path& root_dir)
    : m_config(root_dir / "config.json") {
    m_model = utils::singleton_core().read_model(root_dir / "openvino_model.xml");
    const auto rank = m_model->input("timestep").get_partial_shape().rank().get_length();
    OPENVINO_ASSERT(rank == 1 || rank == 2, "Wan transformer expects a rank-1 or rank-2 'timestep' input, got rank ", rank);
    m_timestep_rank = static_cast<size_t>(rank);
}

WanTransformer3DModel::WanTransformer3DModel(const std::filesystem::path& root_dir,
                                             const std::string& device,
                                             const ov::AnyMap& properties)
    : WanTransformer3DModel(root_dir) {
    compile(device, properties);
}

WanTransformer3DModel::WanTransformer3DModel(const WanTransformer3DModel&) = default;

WanTransformer3DModel WanTransformer3DModel::clone() {
    OPENVINO_ASSERT((m_model != nullptr) ^ static_cast<bool>(m_request),
                    "WanTransformer3DModel must have exactly one of m_model or m_request initialized");

    WanTransformer3DModel cloned = *this;
    if (m_model) {
        cloned.m_model = m_model->clone();
    } else {
        cloned.m_request = m_request.get_compiled_model().create_infer_request();
    }
    return cloned;
}

const WanTransformer3DModel::Config& WanTransformer3DModel::get_config() const {
    return m_config;
}

WanTransformer3DModel& WanTransformer3DModel::reshape(int64_t batch_size,
                                                      int64_t latent_num_frames,
                                                      int64_t latent_height,
                                                      int64_t latent_width,
                                                      int64_t max_sequence_length) {
    OPENVINO_ASSERT(m_model, "Model has been already compiled. Cannot reshape already compiled model");

    const auto& patch_size = m_config.patch_size;
    const int64_t video_sequence_length = (latent_num_frames / static_cast<int64_t>(patch_size[0])) *
                                          (latent_height / static_cast<int64_t>(patch_size[1])) *
                                          (latent_width / static_cast<int64_t>(patch_size[2]));

    std::map<std::string, ov::PartialShape> name_to_shape;
    for (auto&& input : m_model->inputs()) {
        const std::string input_name = input.get_any_name();
        ov::PartialShape shape = input.get_partial_shape();
        if (input_name == "hidden_states") {
            shape = {batch_size, shape[1], latent_num_frames, latent_height, latent_width};
        } else if (input_name == "timestep") {
            if (shape.rank().get_length() == 2) {
                shape = {batch_size, video_sequence_length};
            } else {
                shape = {batch_size};
            }
        } else if (input_name == "encoder_hidden_states") {
            shape = {batch_size, max_sequence_length, shape[2]};
        }
        name_to_shape[input_name] = shape;
    }
    m_model->reshape(name_to_shape);

    return *this;
}

WanTransformer3DModel& WanTransformer3DModel::compile(const std::string& device, const ov::AnyMap& properties) {
    OPENVINO_ASSERT(m_model, "Model has been already compiled. Cannot re-compile already compiled model");
    ov::CompiledModel compiled_model = utils::singleton_core().compile_model(m_model, device, properties);
    ov::genai::utils::print_compiled_model_properties(compiled_model, "Wan Transformer 3D model");
    m_request = compiled_model.create_infer_request();
    // release the original model
    m_model.reset();

    return *this;
}

size_t WanTransformer3DModel::get_timestep_rank() const {
    return m_timestep_rank;
}

ov::Tensor WanTransformer3DModel::infer(const ov::Tensor& hidden_states,
                                        const ov::Tensor& timestep,
                                        const ov::Tensor& encoder_hidden_states) {
    OPENVINO_ASSERT(m_request, "Transformer model must be compiled first. Cannot infer non-compiled model");

    m_request.set_tensor("hidden_states", hidden_states);
    m_request.set_tensor("timestep", timestep);
    m_request.set_tensor("encoder_hidden_states", encoder_hidden_states);
    m_request.infer();

    // Copy: the request's output is overwritten by the next call (e.g. the unconditional CFG pass)
    const ov::Tensor output = m_request.get_output_tensor(0);
    ov::Tensor result(output.get_element_type(), output.get_shape());
    output.copy_to(result);
    return result;
}

ov::Tensor WanTransformer3DModel::infer(const ov::Tensor& hidden_states,
                                        float timestep,
                                        const ov::Tensor& encoder_hidden_states) {
    const ov::Shape& latent_shape = hidden_states.get_shape();
    OPENVINO_ASSERT(latent_shape.size() == 5, "Wan latents must be rank-5 [B, C, F, H, W], got rank ", latent_shape.size());

    ov::Shape timestep_shape{latent_shape[0]};
    if (get_timestep_rank() == 2) {
        // `expand_timesteps`: one timestep per latent token, (F / p_t) * (H / p_h) * (W / p_w)
        const auto& patch_size = m_config.patch_size;
        const size_t sequence_length =
            (latent_shape[2] / patch_size[0]) * (latent_shape[3] / patch_size[1]) * (latent_shape[4] / patch_size[2]);
        timestep_shape.push_back(sequence_length);
    }
    ov::Tensor timestep_tensor(ov::element::f32, timestep_shape);
    std::fill_n(timestep_tensor.data<float>(), timestep_tensor.get_size(), timestep);

    return infer(hidden_states, timestep_tensor, encoder_hidden_states);
}

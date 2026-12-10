// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "visual_language/vlm_model_source.hpp"

#include "utils.hpp"

namespace ov::genai {

namespace {
// Logical names are directory file stems (openvino_<name>_model.xml). The ModelsMap key of the LLaVA-NeXT-Video
// resampler is "resampler", which would clash with the MiniCPM "resampler" file stem, so it is aliased explicitly.
const std::string& get_models_map_key(const std::string& name) {
    static const std::string resampler_key = "resampler";
    return name == "vision_resampler" ? resampler_key : name;
}
}  // namespace

std::filesystem::path VLMDirectoryModelSource::get_model_path(const std::string& name) const {
    return m_model_dir / ("openvino_" + name + "_model.xml");
}

VLMConfig VLMModelSource::get_vlm_config() const {
    return utils::from_config_json_if_exists<VLMConfig>(get_config_dir(), "config.json");
}

bool VLMDirectoryModelSource::has_model(const std::string& name) const {
    return std::filesystem::exists(get_model_path(name));
}

std::shared_ptr<ov::Model> VLMDirectoryModelSource::read_model(const std::string& name,
                                                               const ov::AnyMap& read_properties) const {
    return utils::singleton_core().read_model(get_model_path(name), {}, read_properties);
}

ov::CompiledModel VLMDirectoryModelSource::compile_model(const std::string& name,
                                                         const std::string& device,
                                                         const ov::AnyMap& properties) const {
    return utils::singleton_core().compile_model(get_model_path(name), device, properties);
}

bool VLMModelsMapSource::has_model(const std::string& name) const {
    return m_models_map.find(get_models_map_key(name)) != m_models_map.end();
}

std::shared_ptr<ov::Model> VLMModelsMapSource::read_model(const std::string& name, const ov::AnyMap&) const {
    const auto& [model, weights] = utils::get_model_weights_pair(m_models_map, get_models_map_key(name));
    return utils::singleton_core().read_model(model, weights);
}

ov::CompiledModel VLMModelsMapSource::compile_model(const std::string& name,
                                                    const std::string& device,
                                                    const ov::AnyMap& properties) const {
    const auto& [model, weights] = utils::get_model_weights_pair(m_models_map, get_models_map_key(name));
    return utils::singleton_core().compile_model(model, weights, device, properties);
}

bool VLMInMemoryModelSource::has_model(const std::string& name) const {
    return m_models.find(name) != nullptr;
}

std::shared_ptr<ov::Model> VLMInMemoryModelSource::read_model(const std::string& name, const ov::AnyMap&) const {
    // Callers may transform the returned model, so the shared in-memory model is cloned.
    return m_models.at(name)->clone();
}

ov::CompiledModel VLMInMemoryModelSource::compile_model(const std::string& name,
                                                        const std::string& device,
                                                        const ov::AnyMap& properties) const {
    return utils::singleton_core().compile_model(m_models.at(name), device, properties);
}

}  // namespace ov::genai

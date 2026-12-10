// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "visual_language/vlm_model_source.hpp"

#include <fstream>
#include <random>

#include "logger.hpp"
#include "utils.hpp"

namespace ov::genai {

class TemporaryConfigDirectory {
public:
    TemporaryConfigDirectory() {
        std::random_device random;
        const auto root = std::filesystem::temp_directory_path();
        for (size_t attempt = 0; attempt < 10; ++attempt) {
            const auto candidate = root / ("openvino_genai_vlm_" + std::to_string(random()) + "_" +
                                           std::to_string(random()));
            std::error_code error;
            if (std::filesystem::create_directory(candidate, error)) {
                m_path = candidate;
                return;
            }
            OPENVINO_ASSERT(!error || error == std::errc::file_exists,
                            "Failed to create VLM config directory '",
                            candidate.string(),
                            "': ",
                            error.message());
        }
        OPENVINO_THROW("Failed to create a unique temporary VLM config directory in '", root.string(), "'");
    }

    ~TemporaryConfigDirectory() {
        std::error_code error;
        std::filesystem::remove_all(m_path, error);
        if (error)
            GENAI_WARN("Failed to remove temporary VLM config directory '%s': %s",
                       m_path.string().c_str(),
                       error.message().c_str());
    }

    const std::filesystem::path& path() const {
        return m_path;
    }

private:
    std::filesystem::path m_path;
};

namespace {
void write_config(const std::filesystem::path& path, const nlohmann::json& config) {
    std::ofstream stream(path);
    OPENVINO_ASSERT(stream.is_open(), "Failed to open '", path.string(), "' for writing");
    stream << config.dump(2);
    OPENVINO_ASSERT(stream.good(), "Failed to write VLM config '", path.string(), "'");
}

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

VLMInMemoryModelSource::VLMInMemoryModelSource(VLMModelMap models,
                                               const nlohmann::json& config,
                                               const nlohmann::json& preprocessor_config,
                                               const nlohmann::json& video_preprocessor_config,
                                               const nlohmann::json& processor_config)
    : m_models(std::move(models)),
      m_config_dir(std::make_unique<TemporaryConfigDirectory>()) {
    const auto& config_dir = m_config_dir->path();
    write_config(config_dir / "config.json", config);
    write_config(config_dir / "preprocessor_config.json", preprocessor_config);
    write_config(config_dir / "video_preprocessor_config.json", video_preprocessor_config);
    write_config(config_dir / "processor_config.json", processor_config);
}

VLMInMemoryModelSource::~VLMInMemoryModelSource() = default;

const std::filesystem::path& VLMInMemoryModelSource::get_config_dir() const {
    return m_config_dir->path();
}

bool VLMInMemoryModelSource::has_model(const std::string& name) const {
    return m_models.count(name) != 0;
}

std::shared_ptr<ov::Model> VLMInMemoryModelSource::read_model(const std::string& name, const ov::AnyMap&) const {
    // Callers may transform the returned model, so the shared in-memory model is cloned.
    const auto it = m_models.find(name);
    OPENVINO_ASSERT(it != m_models.end() && it->second, "VLM model '", name, "' is missing");
    return it->second->clone();
}

ov::CompiledModel VLMInMemoryModelSource::compile_model(const std::string& name,
                                                        const std::string& device,
                                                        const ov::AnyMap& properties) const {
    const auto it = m_models.find(name);
    OPENVINO_ASSERT(it != m_models.end() && it->second, "VLM model '", name, "' is missing");
    return utils::singleton_core().compile_model(it->second, device, properties);
}

}  // namespace ov::genai

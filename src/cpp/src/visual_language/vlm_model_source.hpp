// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>
#include <memory>
#include <string>

#include "openvino/core/any.hpp"
#include "openvino/core/model.hpp"
#include "openvino/genai/common_types.hpp"
#include "openvino/runtime/compiled_model.hpp"
#include "visual_language/vlm_models.hpp"

namespace ov::genai {

// Abstracts where VLM submodels and config files come from: a model directory, a ModelsMap or in-memory models.
class VLMModelSource {
public:
    virtual ~VLMModelSource() = default;

    virtual bool has_model(const std::string& name) const = 0;

    // read_properties are honoured only by directory sources, matching Core::read_model(path, {}, properties).
    virtual std::shared_ptr<ov::Model> read_model(const std::string& name,
                                                  const ov::AnyMap& read_properties = {}) const = 0;

    // Directory sources compile from the file path so CACHE_DIR can skip model reading.
    virtual ov::CompiledModel compile_model(const std::string& name,
                                            const std::string& device,
                                            const ov::AnyMap& properties) const = 0;

    virtual const std::filesystem::path& get_config_dir() const = 0;

    virtual VLMConfig get_vlm_config() const;

    // Sources without config files return both parsed processor configs; nullptr for both means read them from
    // get_config_dir().
    virtual const ProcessorConfig* get_processor_config() const {
        return nullptr;
    }
    virtual const VideoProcessorConfig* get_video_processor_config() const {
        return nullptr;
    }
};

class VLMDirectoryModelSource final : public VLMModelSource {
public:
    explicit VLMDirectoryModelSource(const std::filesystem::path& model_dir) : m_model_dir(model_dir) {}

    bool has_model(const std::string& name) const override;
    std::shared_ptr<ov::Model> read_model(const std::string& name,
                                          const ov::AnyMap& read_properties = {}) const override;
    ov::CompiledModel compile_model(const std::string& name,
                                    const std::string& device,
                                    const ov::AnyMap& properties) const override;
    const std::filesystem::path& get_config_dir() const override {
        return m_model_dir;
    }

    std::filesystem::path get_model_path(const std::string& name) const;

private:
    std::filesystem::path m_model_dir;
};

class VLMModelsMapSource final : public VLMModelSource {
public:
    // models_map is referenced, not copied; it must outlive the source.
    VLMModelsMapSource(const ModelsMap& models_map, const std::filesystem::path& config_dir_path)
        : m_models_map(models_map),
          m_config_dir(config_dir_path) {}

    bool has_model(const std::string& name) const override;
    std::shared_ptr<ov::Model> read_model(const std::string& name,
                                          const ov::AnyMap& read_properties = {}) const override;
    ov::CompiledModel compile_model(const std::string& name,
                                    const std::string& device,
                                    const ov::AnyMap& properties) const override;
    const std::filesystem::path& get_config_dir() const override {
        return m_config_dir;
    }

private:
    const ModelsMap& m_models_map;
    std::filesystem::path m_config_dir;
};

// In-memory models and parsed configs, e.g. converted from GGUF; get_config_dir() is empty.
class VLMInMemoryModelSource final : public VLMModelSource {
public:
    // models is referenced, not copied; it must outlive the source.
    explicit VLMInMemoryModelSource(const VLMModels& models) : m_models(models) {}

    bool has_model(const std::string& name) const override;
    std::shared_ptr<ov::Model> read_model(const std::string& name,
                                          const ov::AnyMap& read_properties = {}) const override;
    ov::CompiledModel compile_model(const std::string& name,
                                    const std::string& device,
                                    const ov::AnyMap& properties) const override;
    const std::filesystem::path& get_config_dir() const override {
        return m_config_dir;
    }
    VLMConfig get_vlm_config() const override {
        return m_models.config;
    }
    const ProcessorConfig* get_processor_config() const override {
        return &m_models.processor_config;
    }
    const VideoProcessorConfig* get_video_processor_config() const override {
        return &m_models.video_processor_config;
    }

private:
    const VLMModels& m_models;
    std::filesystem::path m_config_dir;
};

}  // namespace ov::genai

// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>
#include <map>
#include <memory>
#include <string>

#include "openvino/core/any.hpp"
#include "openvino/core/model.hpp"
#include "openvino/genai/common_types.hpp"
#include "openvino/runtime/compiled_model.hpp"
#include "temporary_directory.hpp"

namespace ov::genai {

using OVModelPtrMap = std::map<std::string, std::shared_ptr<ov::Model>>;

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

    // Returns an owning copy of this source if it can safely outlive the constructor call
    // (e.g. a directory path), or nullptr if it borrows caller-owned data (e.g. ModelsMap).
    virtual std::unique_ptr<VLMModelSource> clone_if_persistent() const {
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

    std::unique_ptr<VLMModelSource> clone_if_persistent() const override {
        return std::make_unique<VLMDirectoryModelSource>(m_model_dir);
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

// In-memory models with a temporary config directory owned by the source.
class VLMModelPtrMapSource final : public VLMModelSource {
public:
    VLMModelPtrMapSource(OVModelPtrMap models, TemporaryDirectory config_dir);

    bool has_model(const std::string& name) const override;
    std::shared_ptr<ov::Model> read_model(const std::string& name,
                                          const ov::AnyMap& read_properties = {}) const override;
    ov::CompiledModel compile_model(const std::string& name,
                                    const std::string& device,
                                    const ov::AnyMap& properties) const override;
    const std::filesystem::path& get_config_dir() const override;

private:
    OVModelPtrMap m_models;
    TemporaryDirectory m_config_dir;
};

}  // namespace ov::genai

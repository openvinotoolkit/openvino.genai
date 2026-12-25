// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/genai/dev/generic_pipeline.hpp"

#include "extension_host/generic_adapter.hpp"
#include "utils.hpp"

namespace ov {
namespace genai {
namespace dev {

namespace {

// Loads the libraries of the `extensions` property (as dev::add_extension does) before the task is resolved.
ov::AnyMap load_extensions_property(const ov::AnyMap& properties) {
    ov::AnyMap rest = properties;
    utils::extract_extensions_to_core(rest);
    return rest;
}

detail::ExtensionGenericAdapter make_adapter(const std::string& task,
                                             const std::filesystem::path& models_path,
                                             const std::string& device,
                                             const ov::AnyMap& properties) {
    // Order matters: the extensions of the property must be registered before the task is resolved.
    const ov::AnyMap rest = load_extensions_property(properties);
    const auto route = detail::ExtensionRegistry::instance().resolve(task, models_path);
    return {route, models_path, device, rest};
}

}  // namespace

class GenericPipeline::Impl {
public:
    Impl(const std::string& task,
         const std::filesystem::path& models_path,
         const std::string& device,
         const ov::AnyMap& properties)
        : m_adapter(make_adapter(task, models_path, device, properties)) {}

    // The runner the adapter creates owns the properties it needs: the pipeline itself keeps no copy of them.
    detail::ExtensionGenericAdapter m_adapter;
};

GenericPipeline::GenericPipeline(const std::string& task_type,
                                 const std::filesystem::path& models_path,
                                 const std::string& device,
                                 const ov::AnyMap& properties)
    : m_impl(std::make_shared<Impl>(task_type, models_path, device, properties)) {}

GenericPipeline::GenericPipeline(const std::filesystem::path& models_path,
                                 const std::string& device,
                                 const ov::AnyMap& properties)
    : m_impl(std::make_shared<Impl>(std::string{}, models_path, device, properties)) {}

GenericPipeline::~GenericPipeline() = default;

std::string GenericPipeline::task_type() const {
    return m_impl->m_adapter.task();
}

ov::AnyMap GenericPipeline::generate(const ov::AnyMap& inputs) {
    return m_impl->m_adapter.generate(inputs);
}

}  // namespace dev
}  // namespace genai
}  // namespace ov

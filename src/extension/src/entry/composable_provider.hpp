// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <set>
#include <string>
#include <vector>

#include "families/family_registry.hpp"
#include "openvino/genai/extension_sdk/extension_sdk.hpp"
#include "openvino/genai/extension_sdk/generic_pipeline_provider.hpp"
#include "openvino/genai/extension_sdk/model_exporter.hpp"

namespace ov {
namespace genai {
namespace pipeline {
namespace ext {

/// Serves every task declared by the compiled-in families through the YAML pipeline engine.
class ComposablePipelineProvider final : public extension_sdk::IGenericPipelineProvider {
public:
    ComposablePipelineProvider(extension_sdk::IHostServices* host, const std::vector<FamilyDescriptor>& families);

    std::vector<std::string> declared_tasks() const override;

    bool empty() const noexcept {
        return m_tasks.empty();
    }

    std::unique_ptr<extension_sdk::IGenericRunner> create_runner(const std::string& task,
                                                       const std::filesystem::path& models_path,
                                                       const std::string& device,
                                                       const ov::AnyMap& canonical_props) override;

private:
    extension_sdk::IHostServices* m_host;
    std::vector<FamilyDescriptor> m_families;
    std::set<std::string> m_tasks;
};

}  // namespace ext
}  // namespace pipeline
}  // namespace genai
}  // namespace ov

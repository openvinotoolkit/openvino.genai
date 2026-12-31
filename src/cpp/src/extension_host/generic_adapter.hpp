// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <string>

#include "extension_host/extension_registry.hpp"

namespace ov {
namespace genai {
namespace detail {

/** Host side wrapper of an extension runner: validates inputs, translates exceptions, re-wraps outputs. */
class ExtensionGenericAdapter {
public:
    ExtensionGenericAdapter(const RouteMatch& route,
                            const std::filesystem::path& models_path,
                            const std::string& device,
                            const ov::AnyMap& properties);

    ov::AnyMap generate(const ov::AnyMap& inputs);

    const std::string& task() const {
        return m_task;
    }

private:
    // Declaration order matters: the runner is destroyed before the extension module.
    std::shared_ptr<LoadedExtension> m_extension;
    std::unique_ptr<extension_sdk::IGenericRunner> m_runner;
    std::string m_task;
};

}  // namespace detail
}  // namespace genai
}  // namespace ov

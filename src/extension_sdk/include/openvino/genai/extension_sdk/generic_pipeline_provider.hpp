// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "openvino/core/any.hpp"

namespace ov {
namespace genai {
namespace extension_sdk {

/** @brief A constructed pipeline instance owned by the host adapter. */
class IGenericRunner {
public:
    virtual ~IGenericRunner() = default;

    /**
     * @brief Runs the pipeline. Inputs and outputs are restricted to the canonical value set. Returned tensors must own
     * their memory. Input tensors and callbacks must not be retained after the call returns. A streaming callback is
     * invoked by at most one thread at a time; tensors passed to it must not be reused afterwards.
     */
    virtual ov::AnyMap generate(const ov::AnyMap& canonical_inputs) = 0;
};

/** @brief Creates GenericPipeline runners for the tasks it declares. */
class IGenericPipelineProvider {
public:
    virtual ~IGenericPipelineProvider() = default;

    /** @brief Tasks this provider can serve. Static, non-empty, unique. */
    virtual std::vector<std::string> declared_tasks() const = 0;

    virtual std::unique_ptr<IGenericRunner> create_runner(const std::string& task,
                                                          const std::filesystem::path& models_path,
                                                          const std::string& device,
                                                          const ov::AnyMap& canonical_props) = 0;
};

}  // namespace extension_sdk
}  // namespace genai
}  // namespace ov

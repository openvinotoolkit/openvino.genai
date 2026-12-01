// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <filesystem>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "openvino/core/any.hpp"
#include "openvino/core/extension.hpp"

namespace ov {
namespace genai {

using ExtensionList = std::vector<std::variant<std::filesystem::path, std::shared_ptr<ov::Extension>>>;

/**
 * @brief Wrap paths and Extensions into an ov::AnyMap-compatible pair that can be passed to pipeline constructors
 * like LLMPipeline or VLMPipeline. Core-compatible extensions are registered with OpenVINO Core before model loading.
 * When a pipeline uses the GGUF frontend, extensions are also registered on each frontend used for conversion.
 * C++ and Python callers may pass library paths or created `ov::Extension` objects.
 * GGUF extensions are forwarded by LLMPipeline, ContinuousBatchingPipeline and VLMPipeline when the GGUF frontend
 * is used; the `LEGACY` reader ignores them. `ov::frontend::gguf::GenAIExtension` is rejected because GenAI adapts
 * converted GGUF models itself.
 */
template <typename T,
          typename = std::enable_if_t<
              std::is_same_v<std::decay_t<T>,
                             std::vector<std::variant<std::filesystem::path, std::shared_ptr<ov::Extension>>>>>>
std::pair<std::string, ov::Any> extensions(T&& vector) {
    return {"extensions", ov::Any(std::forward<T>(vector))};
}

/**
 * @brief A helper allowing a vector of paths instead of explicit std::variant.
 *
 * The following code is an example usage showing how to pass extensions to pipeline constructors
 *
 * @code
 * ov::AnyMap properties = {ov::genai::extensions(std::vector<std::filesystem::path>{"path1", "path2"})};
 * ov::genai::ContinuousBatchingPipeline pipe(models_path, scheduler_config, device, properties);
 * @endcode
 */
inline std::pair<std::string, ov::Any> extensions(const std::vector<std::filesystem::path>& paths) {
    return extensions(
        std::vector<std::variant<std::filesystem::path, std::shared_ptr<ov::Extension>>>{paths.begin(), paths.end()});
}

/**
 * @brief A helper allowing a vector of ov::Extension pointers instead of explicit std::variant.
 */
inline std::pair<std::string, ov::Any> extensions(const std::vector<std::shared_ptr<ov::Extension>>& extension_list) {
    return extensions(
        std::vector<std::variant<std::filesystem::path, std::shared_ptr<ov::Extension>>>{extension_list.begin(),
                                                                                         extension_list.end()});
}

}  // namespace genai
}  // namespace ov

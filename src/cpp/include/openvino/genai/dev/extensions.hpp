// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <filesystem>
#include <memory>
#include <vector>

#include "openvino/core/extension.hpp"
#include "openvino/genai/visibility.hpp"

namespace ov {
namespace genai {
namespace dev {

/**
 * @brief Experimental. Loads an extension library explicitly (process wide). The library may be an OpenVINO runtime
 * extension, a GenAI extension or both; the Runtime extension a GenAI extension links against is registered
 * automatically. A GenAI extension (one that exports `ov_genai_query_extension`) is loaded once per file: calling it
 * again with the same file is a no-op. Any other library is handed to the OpenVINO Core exactly as it was given, so the
 * Core decides what is a duplicate. Throws ov::Exception and registers no GenAI capability if the library is rejected;
 * like every loaded library it stays mapped until the process exits. The `ov::genai::extensions(...)` property of the
 * pipelines goes through this function too.
 */
OPENVINO_GENAI_EXPORTS void add_extension(const std::filesystem::path& library_path);

}  // namespace dev
}  // namespace genai
}  // namespace ov

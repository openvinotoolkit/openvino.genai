// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "temporary_directory.hpp"

#include <random>
#include <string>
#include <utility>

#include "logger.hpp"
#include "openvino/core/except.hpp"

namespace ov::genai {

TemporaryDirectory::TemporaryDirectory(std::optional<std::string_view> prefix) {
    std::random_device random;
    const auto root = std::filesystem::temp_directory_path();
    const std::string name_prefix = prefix ? std::string(*prefix) : "openvino_genai_";
    for (size_t attempt = 0; attempt < 10; ++attempt) {
        const auto candidate = root / (name_prefix + std::to_string(random()) + "_" + std::to_string(random()));
        std::error_code error;
        if (std::filesystem::create_directory(candidate, error)) {
            m_path = candidate;
            return;
        }
        OPENVINO_ASSERT(!error || error == std::errc::file_exists,
                        "Failed to create temporary directory '",
                        candidate.string(),
                        "': ",
                        error.message());
    }
    OPENVINO_THROW("Failed to create a unique temporary directory in '", root.string(), "'");
}

TemporaryDirectory::~TemporaryDirectory() {
    remove();
}

TemporaryDirectory::TemporaryDirectory(TemporaryDirectory&& other) noexcept : m_path(std::move(other.m_path)) {
    other.m_path.clear();
}

void TemporaryDirectory::remove() noexcept {
    if (m_path.empty())
        return;
    std::error_code error;
    std::filesystem::remove_all(m_path, error);
    if (error)
        GENAI_WARN("Failed to remove temporary directory '%s': %s", m_path.string().c_str(), error.message().c_str());
    m_path.clear();
}

}  // namespace ov::genai

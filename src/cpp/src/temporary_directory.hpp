// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>
#include <optional>
#include <string_view>

namespace ov::genai {

class TemporaryDirectory {
public:
    explicit TemporaryDirectory(std::optional<std::string_view> prefix = std::nullopt);
    ~TemporaryDirectory();

    TemporaryDirectory(const TemporaryDirectory&) = delete;
    TemporaryDirectory& operator=(const TemporaryDirectory&) = delete;
    TemporaryDirectory(TemporaryDirectory&& other) noexcept;
    TemporaryDirectory& operator=(TemporaryDirectory&& other) = delete;

    const std::filesystem::path& path() const {
        return m_path;
    }

private:
    void remove() noexcept;

    std::filesystem::path m_path;
};

}  // namespace ov::genai

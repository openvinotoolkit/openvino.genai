// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cassert>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <variant>

#include "openvino/openvino.hpp"
#include "gguf_metadata.hpp"

extern "C" {
#include <gguflib.h>
}

using GGUFLoad = std::tuple<std::unordered_map<std::string, GGUFMetaData>,
                            std::unordered_map<std::string, ov::Tensor>,
                            std::unordered_map<std::string, gguf_tensor_type>>;

template <typename... Args>
std::string format(const std::string& fmt, Args... args) {
    int size_s = std::snprintf(nullptr, 0, fmt.c_str(), args...);
    OPENVINO_ASSERT(size_s >= 0, "Error during string formatting.");
    auto size = static_cast<size_t>(size_s);
    std::string fmtStr(size, '\0');
    int written = std::snprintf(fmtStr.data(), size + 1, fmt.c_str(), args...);
    OPENVINO_ASSERT(written >= 0 && static_cast<size_t>(written) == size, "Error during string formatting.");
    return fmtStr;
}

ov::Shape get_shape(const gguf_tensor& tensor);

void gguf_load_quantized(std::unordered_map<std::string, ov::Tensor>& a,
                         std::unordered_map<std::string, gguf_tensor_type>& qtype_map,
                         const gguf_tensor& tensor);

std::tuple<std::map<std::string, GGUFMetaData>,
           std::unordered_map<std::string, ov::Tensor>,
           std::unordered_map<std::string, gguf_tensor_type>>
load_gguf(const std::string& file);

GGUFLoad get_gguf_data(const std::string& file);

// Load only GGUF metadata KV pairs, skipping weight tensors.
std::unordered_map<std::string, GGUFMetaData> get_gguf_metadata(const std::string& file);

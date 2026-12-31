// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>
#include <map>
#include <memory>
#include <string>

#include "openvino/core/type/element_type.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/runtime/tensor.hpp"

namespace ov::genai::safetensors_utils {

/**
 * @brief Converts a safetensors element type (SAFETENSORS_* from safetensors.h) to the OpenVINO element type.
 * Supports f32, f16, bf16, i64 and i32.
 */
ov::element::Type safetensors_to_ov_element_type(int dtype);

using ConstantMap = std::map<std::string, std::shared_ptr<ov::op::v0::Constant>>;

/**
 * @brief Parses a buffer in safetensors format. The key in the map is a tensor name; each Constant uses a region of the
 * buffer without a copy and keeps the buffer alive in its runtime info, so the buffer is released with the last Constant.
 */
ConstantMap safetensor_to_constant_map(const ov::Tensor& safetensor);

/**
 * @brief Reads a file in safetensors format: the file is mapped to memory, see safetensor_to_constant_map.
 */
ConstantMap read_safetensors(const std::filesystem::path& filename);

}  // namespace ov::genai::safetensors_utils

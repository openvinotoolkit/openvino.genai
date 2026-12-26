// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <vector>

#include "openvino/core/extension.hpp"

namespace ov {
namespace genai {
namespace detail {

/**
 * Registers one extension object or a list of them with the OpenVINO Core of GenAI, without the object overloads of
 * dev::add_extension(). The `ov::genai::extensions(...)` property (utils::extract_extensions_to_core) goes through here:
 * it is internal to libopenvino_genai, not part of the public dev:: API.
 */
void add_extension_objects(const ov::Extension::Ptr& extension);
void add_extension_objects(const std::vector<ov::Extension::Ptr>& extensions);

}  // namespace detail
}  // namespace genai
}  // namespace ov

// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "openvino/core/any.hpp"
#include "openvino/genai/visibility.hpp"

namespace ov {
namespace genai {
namespace dev {

/**
 * @brief Experimental. Converts a checkpoint with the GenAI extension (loaded with dev::add_extension()) that declares
 * `model_type` (the top level `model_type` of its config.json). Used by `genai-cli export --extension`.
 * @param options genai-cli export options the user set, keyed by long name with '_' (e.g. `weight_format`); canonical
 * values only. The extension throws for options it does not support, before it reads any weight.
 * @param dry_run only validate the options and describe the result: nothing is read or written.
 * @return the conversion report (`submodels`: written IRs with their weight compression, `ov_extensions`: every library
 * this process registered with the OpenVINO Core, `dev::add_extension()` included, so that a caller working in a Core of
 * its own can register them again; report only, nothing is deduplicated by it), or std::nullopt if no loaded extension
 * declares `model_type`: the caller then converts the model itself.
 */
OPENVINO_GENAI_EXPORTS std::optional<ov::AnyMap> export_model_with_extensions(
    const std::string& model_type,
    const std::filesystem::path& model_dir,
    const std::filesystem::path& output_dir,
    const ov::AnyMap& options = {},
    bool dry_run = false);

/**
 * @brief Experimental. The `model_type`s declared by the GenAI extensions loaded with dev::add_extension(), sorted and
 * without duplicates. Diagnostics only: lets a caller explain why export_model_with_extensions() returned nullopt.
 */
OPENVINO_GENAI_EXPORTS std::vector<std::string> declared_model_types();

}  // namespace dev
}  // namespace genai
}  // namespace ov

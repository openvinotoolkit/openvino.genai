// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <string>
#include <vector>

#include "openvino/core/any.hpp"

namespace ov {
namespace genai {
namespace extension_sdk {

/**
 * @brief Optional capability: converts the original checkpoints of the model types the extension serves into the model
 * bundle its pipelines load, with the modeling code of the extension, in the calling process (genai-cli export).
 * Models the extension does not declare are converted by the caller itself.
 */
class IModelExporter {
public:
    virtual ~IModelExporter() = default;

    /** @brief `model_type` values (top level key of the checkpoint's config.json) this exporter converts. Non-empty. */
    virtual std::vector<std::string> declared_model_types() const = 0;

    /**
     * @brief Converts `request["model_dir"]` (original checkpoint) into `request["output_dir"]` (complete bundle:
     * IR, assets, openvino_genai_pipeline*.json) and returns a report.
     *
     * Request keys (canonical value set): `model_type`, `model_dir`, `output_dir` (std::string paths), `dry_run`
     * (bool, present only when true: validate the options and describe the result without reading weights or
     * writing anything) and the genai-cli export options the user set, keyed by their long names with '_' (e.g.
     * `weight_format`). Options are validated before any weight is read; an option the extension does not support
     * fails the export: the caller does not fall back to another converter for a model the extension declared.
     *
     * Report (canonical value set): `submodels` (std::vector<ov::AnyMap>), one entry per written IR with `name`,
     * `file` (relative to the output directory) and, when the IR must be weight compressed by the caller, `compression`
     * (ov::AnyMap with the nncf.compress_weights parameters of genai-cli's WeightCompressionConfig: `mode`, `ratio`,
     * `group_size`, ...). The extension resolves the user's compression options against its policy per IR; the caller
     * only executes the result. May be called from any thread; blocks until the conversion is done.
     */
    virtual ov::AnyMap export_model(const ov::AnyMap& request) = 0;
};

}  // namespace extension_sdk
}  // namespace genai
}  // namespace ov

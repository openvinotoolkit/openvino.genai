// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <map>

#include "openvino/core/core.hpp"
#include <openvino/runtime/properties.hpp>

namespace ov {
namespace genai {

/**
 * @brief A map of models for VLMPipeline constructor.
 * Key is model name (e.g. "vision_embeddings", "text_embeddings", "language", "resampler")
 * and value is a pair of model IR as string and weights as tensor.
 */
using ModelsMap = std::map<std::string, std::pair<std::string, ov::Tensor>>;

/**
 * @brief blob_path property defines a path to a directory containing compiled blobs previously exported with
 * `pipeline.export_model` method.
 *
 * Use of compiled blobs can significantly reduce model load time, especially for large models.
 */
static constexpr ov::Property<std::filesystem::path> blob_path{"blob_path"};

/**
 * @brief Enables sequential phase-based model loading and unloading for multi-network pipelines
 * (e.g. Diffusion and Video generation pipelines).
 *
 * When enabled, heavy sub-models (text encoders and denoising transformers) are compiled lazily on demand
 * and unloaded immediately after their phase finishes instead of staying resident simultaneously, reducing
 * peak device and host memory usage. Setting `ov::cache_dir` is strongly recommended so reloads import directly
 * from cached blobs. On supported Intel GPUs with `ov::cache_dir` enabled, `GPU_ENABLE_ZERO_COPY_CACHE_LOAD`
 * is automatically enabled unless explicitly set by the user. Default is false.
 */
static constexpr ov::Property<bool> sequential_model_loading{"sequential_model_loading"};

}  // namespace genai
}  // namespace ov

// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>
#include <string>
#include <vector>

#include "openvino/core/any.hpp"
#include "openvino/core/model.hpp"
#include "visual_language/vision_encoder.hpp"

namespace ov::genai {

// NPU compiles only static shapes, but the LFM3-VL vision model takes any patch grid. On NPU the model is compiled
// once per fixed patch grid, and each image is padded into the smallest grid that holds it.

inline constexpr const char* lfm3_vl_pixel_attention_mask = "pixel_attention_mask";

/**
 * Pops the GenAI-only option STATIC_VISION_GRIDS, a list of patch grids such as "32x32,64x64,48x86", and returns the
 * grids sorted by area. Without the option the result is {64x64} (1024x1024 pixels) when the vision model goes to NPU,
 * and empty otherwise. VLMPipeline on NPU compiles the vision model on AUTO, so NPU is also read from
 * MULTI_DEVICE_PRIORITIES. On NPU a grid may hold at most 8192 patches.
 */
std::vector<ImageSize> pop_lfm3_vl_static_grids(ov::AnyMap& properties, const std::string& device, size_t merge_size);

/**
 * Pops the GenAI-only option ON_DEMAND_VISION_GRIDS, a subset of grids, and returns one flag per grid. A flagged grid
 * is compiled once at startup to fill CACHE_DIR, then loaded from the cache only while an image uses it, so it holds
 * no memory between images. Needs CACHE_DIR.
 */
std::vector<bool> pop_lfm3_vl_on_demand_grids(ov::AnyMap& properties,
                                              const std::vector<ImageSize>& grids,
                                              size_t merge_size);

/**
 * Returns a copy of the LFM3-VL vision model with input pixel_values [1, grid_h, grid_w, patch_dim] and a new i64 input
 * pixel_attention_mask [1, grid_h, grid_w], 1 for real patches. The image must sit in the top-left corner of the grid:
 * the model derives positions from the row-major patch index, so they stay right. The mask zeroes the padding before
 * every depthwise convolution and hides padded keys from attention.
 */
std::shared_ptr<ov::Model> make_lfm3_vl_static_vision_model(const std::shared_ptr<ov::Model>& model,
                                                            const ImageSize& grid);

}  // namespace ov::genai

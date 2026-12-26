// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>
#include <string>
#include <utility>

#include "openvino/core/model.hpp"
#include "openvino/genai/scheduler_config.hpp"

namespace ov {
namespace genai {
namespace utils {

/// @brief Whether the model implements paged attention in its own NPU kernel: it declares rt_info "npu_paged_kernel" and
/// the device is NPU. Throws for such a model unless NPU_USE_NPUW is NO.
bool use_npu_paged_kernel(const std::string& device,
                          const std::shared_ptr<ov::Model>& model,
                          const ov::AnyMap& properties);

/// @brief Plugin properties and scheduler config of such a model: its static shapes set the KV blocks and the longest
/// prefill step. Throws if continuous batching cannot drive the model, fed with embeddings or with token ids.
std::pair<ov::AnyMap, SchedulerConfig> npu_paged_kernel_config(const std::shared_ptr<ov::Model>& model,
                                                               const ov::AnyMap& properties,
                                                               bool takes_embeddings);

}  // namespace utils
}  // namespace genai
}  // namespace ov

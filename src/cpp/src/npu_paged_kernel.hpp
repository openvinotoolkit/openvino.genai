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

/// @brief Whether the model implements paged attention in its own NPU kernel: it declares rt_info "npu_paged_kernel".
bool is_npu_paged_kernel(const std::shared_ptr<ov::Model>& model);

/// @brief Throws for such a model: a public ContinuousBatchingPipeline constructor neither checks nor configures it.
void assert_not_npu_paged_kernel(const std::shared_ptr<ov::Model>& model);

/// @brief Whether such a model runs on the NPU path. Throws for one on the NPU unless NPU_USE_NPUW is NO.
bool use_npu_paged_kernel(const std::string& device,
                          const std::shared_ptr<ov::Model>& model,
                          const ov::AnyMap& properties);

/// @brief Plugin properties and scheduler config of such a model: its static shapes set the KV blocks and the longest
/// prefill step. Throws for a model of another interface version and for settings it cannot run with.
std::pair<ov::AnyMap, SchedulerConfig> npu_paged_kernel_config(const std::shared_ptr<ov::Model>& model,
                                                               const ov::AnyMap& properties,
                                                               const std::string& attention_backend);

}  // namespace utils
}  // namespace genai
}  // namespace ov

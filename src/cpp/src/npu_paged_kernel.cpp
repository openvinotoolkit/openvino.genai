// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "npu_paged_kernel.hpp"

#include "utils.hpp"

namespace {

// Increase it when what continuous batching binds or reads changes.
constexpr int NPU_PAGED_KERNEL_VERSION = 1;

// The model is generated for this interface: the version is the contract, its shapes are not checked again.
void check_interface(const std::shared_ptr<ov::Model>& model) {
    const int version = model->has_rt_info("npu_paged_kernel", "version")
                            ? model->get_rt_info<int>({"npu_paged_kernel", "version"})
                            : 0;
    OPENVINO_ASSERT(version == NPU_PAGED_KERNEL_VERSION,
                    "The NPU paged-kernel model has interface version ",
                    version,
                    " (0 means none), expected ",
                    NPU_PAGED_KERNEL_VERSION,
                    ": build the model again");
    // without it the sampler expects the logits of every token and reads past the one row the model returns
    OPENVINO_ASSERT(ov::genai::utils::has_input(model, "sampled_tokens_indices"),
                    "The NPU paged-kernel model has no sampled_tokens_indices input");
}

}  // namespace

namespace ov {
namespace genai {
namespace utils {

bool is_npu_paged_kernel(const std::shared_ptr<ov::Model>& model) {
    return model->has_rt_info("npu_paged_kernel");
}

void assert_not_npu_paged_kernel(const std::shared_ptr<ov::Model>& model) {
    OPENVINO_ASSERT(
        !is_npu_paged_kernel(model),
        "A model with paged attention in its own NPU kernel is supported by LLMPipeline and VLMPipeline only");
}

bool use_npu_paged_kernel(const std::string& device,
                          const std::shared_ptr<ov::Model>& model,
                          const ov::AnyMap& properties) {
    if (device != "NPU" || !is_npu_paged_kernel(model)) {
        return false;
    }
    const auto model_properties = get_model_properties(properties, "language_model", device);
    OPENVINO_ASSERT(model_properties.count("NPU_USE_NPUW") != 0 && !is_npuw_enabled(model_properties),
                    "This model has paged attention in its own NPU kernel, set NPU_USE_NPUW=NO");
    return true;
}

std::pair<ov::AnyMap, SchedulerConfig> npu_paged_kernel_config(const std::shared_ptr<ov::Model>& model,
                                                               const ov::AnyMap& properties,
                                                               const std::string& attention_backend) {
    check_interface(model);
    OPENVINO_ASSERT(attention_backend == PA_BACKEND,
                    "This model has paged attention in its own NPU kernel, ATTENTION_BACKEND 'SDPA' is not supported");
    const auto lookup = properties.find(ov::genai::prompt_lookup.name());
    OPENVINO_ASSERT(
        properties.count(DRAFT_MODEL_ARG_NAME) == 0 && (lookup == properties.end() || !lookup->second.as<bool>()),
        "Speculative decoding is not supported by a model with paged attention in its own NPU kernel");
    // A model with recurrent or sliding-window state cannot rewind it
    const bool can_rewind = model->get_rt_info<bool>({"npu_paged_kernel", "prefix_caching"});
    auto [device_properties, scheduler_config] = extract_scheduler_config(properties);
    if (properties.count(ov::genai::scheduler_config.name()) == 0) {
        scheduler_config.enable_prefix_caching = can_rewind;
    } else {
        SchedulerConfig supported;
        supported.enable_prefix_caching = scheduler_config.enable_prefix_caching;
        // operator== does not compare use_sparse_attention
        OPENVINO_ASSERT(scheduler_config == supported && !scheduler_config.use_sparse_attention,
                        "The static shapes of this model set the KV cache and the batch: only enable_prefix_caching of "
                        "scheduler_config can be changed");
        OPENVINO_ASSERT(can_rewind || !scheduler_config.enable_prefix_caching,
                        "This model keeps state that cannot be rewound, set enable_prefix_caching=False");
    }
    scheduler_config.num_kv_blocks = model->input("key_cache.0").get_shape().at(0);
    scheduler_config.max_num_batched_tokens = model->input("position_ids").get_shape().at(0);
    scheduler_config.max_num_seqs = 1;
    return {device_properties, scheduler_config};
}

}  // namespace utils
}  // namespace genai
}  // namespace ov

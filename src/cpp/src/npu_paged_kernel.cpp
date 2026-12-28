// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "npu_paged_kernel.hpp"

#include <algorithm>
#include <set>
#include <vector>

#include "utils.hpp"

namespace {

// Increase it when what continuous batching binds or reads changes.
constexpr int NPU_PAGED_KERNEL_VERSION = 1;

// The text inputs depend on how the pipeline feeds the tokens: as ids, or as the embeddings of a VLM.
bool is_filled_by_continuous_batching(const std::string& name, bool takes_embeddings) {
    static const std::set<std::string> filled{"position_ids",
                                              "past_lens",
                                              "subsequence_begins",
                                              "block_indices",
                                              "block_indices_begins",
                                              "max_context_len",
                                              "sampled_tokens_indices"};
    const bool text = takes_embeddings ? name == "inputs_embeds" || name == "per_layer_inputs" : name == "input_ids";
    return text || filled.count(name) != 0 || name.rfind("key_cache.", 0) == 0 || name.rfind("value_cache.", 0) == 0;
}

void check_interface(const std::shared_ptr<ov::Model>& model, bool takes_embeddings) {
    const int version = model->has_rt_info("npu_paged_kernel", "version")
                            ? model->get_rt_info<int>({"npu_paged_kernel", "version"})
                            : 0;
    OPENVINO_ASSERT(version == NPU_PAGED_KERNEL_VERSION,
                    "The NPU paged-kernel model has interface version ",
                    version,
                    " (0 means none), expected ",
                    NPU_PAGED_KERNEL_VERSION,
                    ": build the model again");
    // an input that is not filled would be read as garbage
    for (const auto& input : model->inputs()) {
        const auto& names = input.get_names();
        OPENVINO_ASSERT(std::any_of(names.begin(),
                                    names.end(),
                                    [takes_embeddings](const std::string& name) {
                                        return is_filled_by_continuous_batching(name, takes_embeddings);
                                    }),
                        "Continuous batching does not fill the input ",
                        input.get_any_name(),
                        " of the NPU paged-kernel model");
    }
    // throws without it: the sampler would expect the logits of every token
    const auto sampled = model->input("sampled_tokens_indices");
    OPENVINO_ASSERT(
        sampled.get_element_type() == ov::element::i64 && sampled.get_partial_shape() == ov::PartialShape{1},
        "sampled_tokens_indices of the NPU paged-kernel model must be i64 [1], got ",
        sampled.get_element_type(),
        " ",
        sampled.get_partial_shape());

    const ov::PartialShape position_ids = model->input("position_ids").get_partial_shape();
    OPENVINO_ASSERT(position_ids.is_static() && position_ids.size() == 1,
                    "position_ids of the NPU paged-kernel model must have a static shape [tokens], got ",
                    position_ids);
    const ov::PartialShape key_cache = model->input("key_cache.0").get_partial_shape();
    OPENVINO_ASSERT(
        key_cache.is_static() && key_cache.size() == 4 && key_cache[0] != 0 && key_cache[2] != 0,
        "key_cache.0 of the NPU paged-kernel model must be static [blocks, heads, block size, head size], got ",
        key_cache);
    // Bound on every step: the first dimension has to hold one full step of one sequence
    const int64_t tokens = position_ids[0].get_length();
    std::vector<std::pair<std::string, int64_t>> bound{{takes_embeddings ? "inputs_embeds" : "input_ids", tokens},
                                                       {"past_lens", 1},
                                                       {"subsequence_begins", 2},
                                                       {"block_indices", key_cache[0].get_length()},
                                                       {"block_indices_begins", 2},
                                                       {"max_context_len", 1}};
    if (ov::genai::utils::has_input(model, "per_layer_inputs")) {
        bound.emplace_back("per_layer_inputs", tokens);
    }
    for (const auto& [name, size] : bound) {
        const ov::PartialShape shape = model->input(name).get_partial_shape();  // throws if it is missing
        OPENVINO_ASSERT(shape.is_static() && (shape.size() == 0 ? 1 : shape[0].get_length()) >= size,
                        name,
                        " of the NPU paged-kernel model must have a static first dimension of at least ",
                        size,
                        ", got ",
                        shape);
    }
    const auto logits = model->output("logits");
    const ov::PartialShape logits_shape = logits.get_partial_shape();
    OPENVINO_ASSERT(logits.get_element_type() == ov::element::f32 && logits_shape.is_static() &&
                        logits_shape.size() == 3 && logits_shape[0] == 1 && logits_shape[1] == 1,
                    "The NPU paged-kernel model must return f32 logits of shape [1, 1, vocab_size], got ",
                    logits.get_element_type(),
                    " ",
                    logits_shape);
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
                                                               bool takes_embeddings) {
    check_interface(model, takes_embeddings);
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

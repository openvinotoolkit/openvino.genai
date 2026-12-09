// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <limits>
#include <optional>
#include <sstream>

#include "openvino/genai/cache_eviction.hpp"
#include "openvino/genai/cache_offload.hpp"
#include "openvino/genai/sparse_attention.hpp"

namespace ov::genai {

inline constexpr std::size_t DEFAULT_LINEAR_ATTENTION_CACHE_INTERVAL_MULTIPLIER = 8;

/**
 * @brief Defines where a hybrid (linear-attention) model saves its linear-attention state for prefix caching.
 * A request can continue a cached prefix only from a position where this state was saved.
 */
enum class LinearAttentionCheckpointMode {
    /// Save the state every KV cache block size * cache_interval_multiplier tokens.
    INTERVAL,
    /// Save the state at message boundaries: where the prompt's generation prompt starts, at the end of each
    /// request and, for requests sharing a prefix, where a request's KV prefix cache hit ends. Positions are
    /// rounded down to a KV cache block. Fits multi-turn chats and agents, which resend the conversation with a
    /// new message appended.
    MESSAGE_BOUNDARY
};

inline const char* to_string(LinearAttentionCheckpointMode mode) {
    switch (mode) {
    case LinearAttentionCheckpointMode::INTERVAL:
        return "INTERVAL";
    case LinearAttentionCheckpointMode::MESSAGE_BOUNDARY:
        return "MESSAGE_BOUNDARY";
    }
    return "UNKNOWN";
}

/**
 * @brief Defines whether higher-priority work may reclaim the KV cache of lower-priority requests.
 */
enum class PriorityPreemptionMode {
    /// Never reclaim a lower-priority request's KV cache for higher-priority work.
    KEEP,
    /// Reclaim lower-priority KV cache when higher-priority work cannot otherwise get capacity;
    /// the affected request restores what remains in the prefix cache and recomputes the rest on continuation.
    KEEP_IF_POSSIBLE
};

inline const char* to_string(PriorityPreemptionMode mode) {
    switch (mode) {
    case PriorityPreemptionMode::KEEP:
        return "KEEP";
    case PriorityPreemptionMode::KEEP_IF_POSSIBLE:
        return "KEEP_IF_POSSIBLE";
    }
    return "UNKNOWN";
}

/**
 * @brief Enables request priority scheduling. Each step fills the token budget class by class, from the
 * highest priority down; within a class, decode is scheduled before prefill. Lower-priority requests use
 * the budget that higher-priority requests leave, up to max_lower_priority_tokens_per_step; their KV cache is
 * reclaimed only when higher-priority work needs the capacity, as allowed by preemption_mode. Request
 * priority is set by GenerationConfig::priority; larger values mean higher priority.
 */
struct PrioritySchedulingConfig {
    PriorityPreemptionMode preemption_mode = PriorityPreemptionMode::KEEP;
    /// Minimum priority difference at which a request may reclaim a lower-priority request's KV cache.
    /// Must be at least 1.
    int64_t preemption_threshold = 1;
    /// Tokens that all lower-priority classes together may use in a step that also schedules the highest
    /// active class. Unset: unlimited, lower classes use whatever the highest class leaves. 0: lower classes
    /// wait until the highest class drains; their KV cache is kept unless preemption_mode reclaims it.
    std::optional<size_t> max_lower_priority_tokens_per_step = std::nullopt;

    bool operator==(const PrioritySchedulingConfig& other) const {
        return preemption_mode == other.preemption_mode && preemption_threshold == other.preemption_threshold &&
               max_lower_priority_tokens_per_step == other.max_lower_priority_tokens_per_step;
    }

    std::string to_string() const {
        return std::string("PrioritySchedulingConfig { preemption_mode: ") + ov::genai::to_string(preemption_mode) +
               ", preemption_threshold: " + std::to_string(preemption_threshold) +
               ", max_lower_priority_tokens_per_step: " +
               (max_lower_priority_tokens_per_step ? std::to_string(*max_lower_priority_tokens_per_step)
                                                   : std::string("unlimited")) +
               " }";
    }
};

struct SchedulerConfig {
    // a maximum number of tokens to batch
    // (in contrast to max_batch_size which combines independent sequences, we consider total amount of tokens in a batch)
    // TODO: benchmark this value and understand a required value to ensure inference is not memory bound
    // When ContinuousBatching is invoked from LLMPipeline (client scenario) by default max_num_batched_tokens is not limited.
    std::size_t max_num_batched_tokens = 256;

    // total number of KV blocks available to scheduler logic
    std::size_t num_kv_blocks = 0;

    // total size of cache in GB
    // When both num_kv_blocks and cache_size are set, num_kv_blocks is used. 
    // When both num_kv_blocks and cache_size are equal to zero dynamic cache allocation is turned on.
    std::size_t cache_size = 0;

    // total number of linear attention blocks available to scheduler logic.
    // Each block holds the full state for one sequence across all linear attention ops.
    // When 0, automatically derived from max_num_seqs if linear attention layers are detected.
    std::size_t num_linear_attention_blocks = 0;

    // Multiplier used to derive the linear-attention checkpoint interval for prefix caching.
    // The internal cache interval is calculated as KV cache block size * cache_interval_multiplier.
    // When unset, the multiplier is derived adaptively from the model's linear-attention state
    // size so one checkpoint costs roughly one KV block (>= the default of 8); this prevents the
    // recurrent-state cache of large hybrid SSM models from exhausting the cache budget on long
    // prompts. Larger values reduce memory at the cost of coarser prefix-cache reuse.
    // For models without linear attention cache inputs, this parameter is ignored.
    // 0 is valid only when prefix caching is disabled.
    // With linear_attention_checkpoint_mode MESSAGE_BOUNDARY, when the LA block count is derived from a
    // configured cache budget, this interval sizes the total pool (live states, saved states and pending writes).
    // It does not determine checkpoint positions in that mode.
    std::optional<std::size_t> cache_interval_multiplier = std::nullopt;

    // Where hybrid (linear-attention) models save their linear-attention state for prefix caching.
    // MESSAGE_BOUNDARY requires enable_prefix_caching. For models without linear attention cache inputs,
    // this parameter is ignored.
    LinearAttentionCheckpointMode linear_attention_checkpoint_mode = LinearAttentionCheckpointMode::INTERVAL;

    // whether to split prompt / generate to different scheduling phases
    // Allows to process prompt partially in case when batch size is limited. 
    // If dynamic_split_fuse is turned off any prompt that is longer than batch size will lead to error.
    bool dynamic_split_fuse = true;


    /**
     * Whether to use cache eviction for all sequences processed by this pipeline. When cache eviction is enabled,
     * the per-sequence KV cache usage is capped by a user-configurable value, leading to memory savings at cost
     * to generation quality.
     */
    bool use_cache_eviction = false;

    /**
     * Configuration struct for the cache eviction algorithm. Setting this has effect only if `use_cache_eviction` is
     * set to `true`.
     */
    CacheEvictionConfig cache_eviction_config;

    //
    // vLLM-like settings
    //

    // max number of scheduled sequences. 
    // You can think of it as "max batch size" on generate phase, on prompt phase number of scheduled tokens usually more than number of sequences.
    std::size_t max_num_seqs = 256;

    // Enable caching of KV-blocks.
    // When turned on all previously calculated KV-caches are kept in memory for future usages.
    // KV-caches can be overridden if KV-cache limit is reached, but blocks are not released.
    // This results in more RAM usage, maximum RAM usage is determined by cache_size or num_kv_blocks parameters. 
    // When turned off only KV-cache required for batch calculation is kept in memory and
    // when a sequence has finished generation its cache is released.
    // When ContinuousBatching is invoked from LLMPipeline (client scenario) by default prefix caching is turned on.
    bool enable_prefix_caching = false;

    /** Whether to apply block-wise sparse attention to the prefill stage.
     */
    bool use_sparse_attention = false;
    /** Configuration struct for the sparse attention prefill functionality.
     */
    SparseAttentionConfig sparse_attention_config;

    /** Strict request priority scheduling. When unset, request priorities are ignored and
     * the existing scheduling behavior is preserved.
     */
    std::optional<PrioritySchedulingConfig> priority_scheduling_config = std::nullopt;

    /** Compute a shared prompt prefix once for requests that run at the same time. A new request whose next
     * prompt blocks are being computed by another running request waits, without taking token budget or KV
     * blocks, and reuses those blocks from the prefix cache as they are computed. It stops waiting when the
     * other request has computed the shared blocks, finishes or is preempted. Generated text is the same;
     * requests with a common prefix that arrive together prefill it once instead of once each.
     * Requires enable_prefix_caching.
     */
    bool share_in_flight_prefix = false;

    /**
     * Offloads KV cache blocks (and the linear attention state of a hybrid model) that are about to be dropped from the
     * in-memory prefix cache to a store, so that a later request with the same prefix can restore them. Setting it
     * enables offload; leaving it unset keeps offload off.
     * Requires `enable_prefix_caching`. Not supported yet together with `use_cache_eviction`, `use_sparse_attention`,
     * or models whose sparse attention keeps index caches per block (QSA).
     */
    std::optional<CacheOffloadConfig> cache_offload;

    std::size_t get_cache_interval(std::size_t kv_block_size) const {
        const std::size_t effective_cache_interval_multiplier =
            cache_interval_multiplier.value_or(DEFAULT_LINEAR_ATTENTION_CACHE_INTERVAL_MULTIPLIER);
        OPENVINO_ASSERT(effective_cache_interval_multiplier == 0 ||
                            kv_block_size <= std::numeric_limits<std::size_t>::max() / effective_cache_interval_multiplier,
                        "SchedulerConfig cache_interval_multiplier is too large for KV cache block size. cache_interval_multiplier: ",
                        effective_cache_interval_multiplier,
                        ", KV cache block size: ",
                        kv_block_size);
        return kv_block_size * effective_cache_interval_multiplier;
    }

    void validate() const {
        OPENVINO_ASSERT(!enable_prefix_caching || !cache_interval_multiplier.has_value() || cache_interval_multiplier.value() > 0,
                "SchedulerConfig cache_interval_multiplier must be greater than 0 when prefix caching is enabled");
        OPENVINO_ASSERT(!share_in_flight_prefix || enable_prefix_caching,
                        "SchedulerConfig share_in_flight_prefix requires enable_prefix_caching = true, got false");
        OPENVINO_ASSERT(linear_attention_checkpoint_mode == LinearAttentionCheckpointMode::INTERVAL ||
                            enable_prefix_caching,
                        "SchedulerConfig linear_attention_checkpoint_mode ",
                        ov::genai::to_string(linear_attention_checkpoint_mode),
                        " requires enable_prefix_caching = true, got false");
        // Offloaded blocks are only rediscoverable through the prefix-cache block hash, and the disk slot layout
        // assumes the single shared block table that is used when cache eviction is off.
        if (cache_offload.has_value()) {
            cache_offload->validate();
            OPENVINO_ASSERT(enable_prefix_caching, "SchedulerConfig cache_offload requires enable_prefix_caching to be enabled");
            OPENVINO_ASSERT(!use_cache_eviction, "SchedulerConfig cache_offload is not supported together with use_cache_eviction");
            OPENVINO_ASSERT(!use_sparse_attention,
                            "SchedulerConfig cache_offload is not supported together with use_sparse_attention yet");
            OPENVINO_ASSERT(!share_in_flight_prefix,
                            "SchedulerConfig cache_offload is not supported together with share_in_flight_prefix yet");
        }
    }

    bool operator==(const SchedulerConfig& other) const {
        return max_num_batched_tokens == other.max_num_batched_tokens && num_kv_blocks == other.num_kv_blocks &&
               cache_size == other.cache_size && num_linear_attention_blocks == other.num_linear_attention_blocks &&
               dynamic_split_fuse == other.dynamic_split_fuse && use_cache_eviction == other.use_cache_eviction &&
               max_num_seqs == other.max_num_seqs && enable_prefix_caching == other.enable_prefix_caching &&
               cache_interval_multiplier == other.cache_interval_multiplier &&
               linear_attention_checkpoint_mode == other.linear_attention_checkpoint_mode &&
               priority_scheduling_config == other.priority_scheduling_config &&
               share_in_flight_prefix == other.share_in_flight_prefix &&
               cache_offload == other.cache_offload;
    }

    /**
     * Returns a human-readable string representation of the SchedulerConfig.
     * The output is a multi-line string listing each configuration field and its value.
     * This is useful for debugging, logging, or inspecting the current configuration.
     *
     * @return A string describing the current SchedulerConfig in a readable format.
     */
    std::string to_string() const {
        std::ostringstream oss;
        oss << "SchedulerConfig { \n";
        oss << "  max_num_batched_tokens: " << max_num_batched_tokens << "\n";
        oss << "  num_kv_blocks: " << num_kv_blocks << "\n";
        oss << "  cache_size: " << cache_size << "\n";
        oss << "  num_linear_attention_blocks: " << num_linear_attention_blocks << "\n";
        if (cache_interval_multiplier.has_value()) {
            oss << "  cache_interval_multiplier: " << cache_interval_multiplier.value() << "\n";
        } else {
            oss << "  cache_interval_multiplier: unset (auto defined model-dependent)\n";
        }
        oss << "  linear_attention_checkpoint_mode: " << ov::genai::to_string(linear_attention_checkpoint_mode) << "\n";
        oss << "  dynamic_split_fuse: " << std::boolalpha << dynamic_split_fuse << "\n";
        oss << "  use_cache_eviction: " << std::boolalpha << use_cache_eviction << "\n";
        if (use_cache_eviction) {
            oss << cache_eviction_config.to_string() << "\n";
        }
        oss << "  max_num_seqs: " << max_num_seqs << "\n";
        oss << "  enable_prefix_caching: " << std::boolalpha << enable_prefix_caching << "\n";
        oss << "  share_in_flight_prefix: " << std::boolalpha << share_in_flight_prefix << "\n";
        oss << "  use_sparse_attention: " << std::boolalpha << use_sparse_attention << "\n";
        if (use_sparse_attention) {
            oss << sparse_attention_config.to_string() << "\n";
        }
        if (priority_scheduling_config.has_value()) {
            oss << "  " << priority_scheduling_config->to_string() << "\n";
        }
        oss << "  cache_offload: " << (cache_offload.has_value() ? "enabled" : "disabled") << "\n";
        if (cache_offload.has_value()) {
            oss << cache_offload->to_string() << "\n";
        }
        oss << " }";
        return oss.str();
    }
};
}

// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "continuous_batching/cache/offload_settings.hpp"
#include "logger.hpp"
#include "openvino/genai/cache_offload.hpp"

namespace ov::genai {

/// What one block of a cache group costs in the store and how many tokens it covers.
struct GroupCost {
    std::size_t block_bytes = 0;   ///< size of a slot in the store, not of the device tensors
    std::size_t block_tokens = 0;  ///< tokens of a KV block, or the checkpoint interval of linear attention
};

/// Blocks of group g needed to reach @p tokens.
inline std::size_t blocks_for_tokens(const GroupCost& group, std::size_t tokens) {
    return (tokens + group.block_tokens - 1) / group.block_tokens;
}

/**
 * @brief The largest token reach t for which sum over groups of ceil(t / block_tokens) * block_bytes fits in
 * @p budget_bytes, i.e. how far into a prompt the store can hold every group.
 */
inline std::size_t max_tokens_within_budget(const std::vector<GroupCost>& groups, std::uint64_t budget_bytes) {
    OPENVINO_ASSERT(!groups.empty(), "A store budget needs at least one cache group");
    constexpr std::size_t max_tokens = std::numeric_limits<std::size_t>::max() / 2;
    // The cost is capped at budget_bytes + 1 instead of wrapping around, so a huge reach never looks affordable.
    const auto bytes_for = [&](std::size_t tokens) {
        std::uint64_t total = 0;
        for (const GroupCost& group : groups) {
            const std::uint64_t blocks = blocks_for_tokens(group, tokens);
            if (blocks > budget_bytes / group.block_bytes) {
                return budget_bytes + 1;
            }
            total += blocks * group.block_bytes;
            if (total > budget_bytes) {
                return budget_bytes + 1;
            }
        }
        return total;
    };
    // No group reaches further than its own whole blocks of the budget cover.
    std::size_t high = max_tokens;
    for (const GroupCost& group : groups) {
        OPENVINO_ASSERT(group.block_bytes > 0 && group.block_tokens > 0, "A cache group needs a block size and a token span");
        const std::uint64_t group_blocks = budget_bytes / group.block_bytes;
        high = std::min<std::size_t>(high, group_blocks > max_tokens / group.block_tokens ? max_tokens : group_blocks * group.block_tokens);
    }
    std::size_t low = 0;
    while (low < high) {
        const std::size_t middle = low + (high - low + 1) / 2;
        if (bytes_for(middle) <= budget_bytes) {
            low = middle;
        } else {
            high = middle - 1;
        }
    }
    return low;
}

/// The bytes of each group when @p budget_bytes is split so that all groups reach the same number of tokens.
struct GroupBudgets {
    std::uint64_t first = 0;   ///< the KV cache
    std::uint64_t second = 0;  ///< linear attention; 0 when the model has none
};

/// Throws, naming @p what, when the budget cannot hold one block of every group.
inline GroupBudgets split_budget(const std::vector<GroupCost>& groups, std::uint64_t budget_bytes, const char* what) {
    const std::size_t tokens = max_tokens_within_budget(groups, budget_bytes);
    std::uint64_t minimum_bytes = 0;
    for (const GroupCost& group : groups) {
        minimum_bytes += group.block_bytes;
    }
    for (const GroupCost& group : groups) {
        OPENVINO_ASSERT(blocks_for_tokens(group, tokens) >= 1,
                        "CacheOffloadConfig ", what, " is too small: one block of every cache group needs ",
                        minimum_bytes, " bytes at least");
    }
    GroupBudgets budgets;
    budgets.first = static_cast<std::uint64_t>(blocks_for_tokens(groups[0], tokens)) * groups[0].block_bytes;
    if (groups.size() > 1) {
        budgets.second = static_cast<std::uint64_t>(blocks_for_tokens(groups[1], tokens)) * groups[1].block_bytes;
    }
    return budgets;
}

/**
 * @brief Resolves what the user configured and the model's cache groups into what the offload internals use.
 *
 * @param groups The cache groups of the model: the KV cache first, then linear attention if the model has it.
 * @param plugin_caps What the configured plugin can do; ignored without a plugin.
 * @return Settings with the SSD budget, and the DRAM budget of a plugin with a DRAM tier, split over the groups so that
 * all of them reach the same number of tokens. Throws when a budget cannot hold one block of every group, or when
 * the DRAM tier is the only one and nothing serves it.
 */
inline OffloadSettings resolve_offload_settings(const CacheOffloadConfig& config,
                                                const std::vector<GroupCost>& groups,
                                                const StorePluginCaps& plugin_caps = {}) {
    config.validate();
    OPENVINO_ASSERT(!groups.empty() && groups.size() <= 2, "Cache offload serves the KV cache and at most one linear attention cache");

    // The built-in DRAM tier does not exist yet; only a plugin that advertises one serves it.
    const bool dram_requested = config.dram_cache_capacity_gb > 0.0;
    const bool dram_served = dram_requested && config.plugin.has_value() && plugin_caps.dram_tier;
    if (dram_requested && !dram_served) {
        OPENVINO_ASSERT(config.ssd_cache_capacity_gb > 0.0,
                        "CacheOffloadConfig dram_cache_capacity_gb alone needs a store plugin that advertises a DRAM tier "
                        "(OV_KVCACHE_CAP_DRAM_TIER); the built-in DRAM tier is not implemented, set ssd_cache_capacity_gb as well");
        GENAI_WARN("CacheOffloadConfig dram_cache_capacity_gb=%g is ignored: %s, so offload runs on the SSD tier only",
                   config.dram_cache_capacity_gb,
                   config.plugin.has_value() ? "the store plugin has no DRAM tier" : "the built-in DRAM tier is not implemented yet");
    }

    OffloadSettings settings;
    settings.kv_cache_dir = config.kv_cache_dir;
    settings.reuse_ssd_cache = config.reuse_ssd_cache;
    settings.store_completed_blocks = config.write_policy == CacheOffloadWritePolicy::WRITE_THROUGH;
    if (config.plugin.has_value()) {
        settings.store_library_path = config.plugin->library_path;
        settings.store_provider_name = config.plugin->provider_name;
        settings.debug_log_path = config.plugin->debug_log_path;
        settings.store_properties = config.plugin->properties;
        settings.store_timeout_ms = config.plugin->timeout_ms;
    }

    if (config.ssd_cache_capacity_gb > 0.0) {
        const auto ssd_bytes = static_cast<std::uint64_t>(std::llround(config.ssd_cache_capacity_gb * (1ull << 30)));
        const GroupBudgets ssd = split_budget(groups, ssd_bytes, "ssd_cache_capacity_gb");
        settings.capacity_bytes = ssd.first;
        settings.linear_attention_capacity_bytes = ssd.second;
    }
    if (dram_served) {
        const auto dram_bytes = static_cast<std::uint64_t>(std::llround(config.dram_cache_capacity_gb * (1ull << 30)));
        const GroupBudgets dram = split_budget(groups, dram_bytes, "dram_cache_capacity_gb");
        settings.dram_capacity_bytes = dram.first;
        settings.linear_attention_dram_capacity_bytes = dram.second;
    }
    return settings;
}

}  // namespace ov::genai

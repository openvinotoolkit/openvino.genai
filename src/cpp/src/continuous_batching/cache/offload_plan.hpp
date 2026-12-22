// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cmath>
#include <cstdint>

#include "continuous_batching/cache/offload_settings.hpp"
#include "openvino/genai/cache_offload.hpp"

namespace ov::genai {

/**
 * @brief Resolves what the user configured into what the offload internals use.
 *
 * The user's CacheOffloadConfig is not changed.
 */
inline OffloadSettings resolve_offload_settings(const CacheOffloadConfig& config) {
    config.validate();

    OffloadSettings settings;
    settings.kv_cache_dir = config.kv_cache_dir;
    settings.store_completed_blocks = config.write_policy == CacheOffloadWritePolicy::WRITE_THROUGH;
    settings.capacity_bytes = static_cast<std::uint64_t>(std::llround(config.ssd_cache_capacity_gb * (1ull << 30)));
    return settings;
}

}  // namespace ov::genai

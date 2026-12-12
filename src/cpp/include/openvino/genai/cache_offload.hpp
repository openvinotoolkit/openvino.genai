// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cmath>
#include <cstdint>
#include <optional>
#include <sstream>
#include <string>

#include "openvino/core/except.hpp"

namespace ov::genai {

/**
 * @brief Controls when device KV / linear attention cache blocks are copied into the offload store.
 * Eviction inside the store is always owned by the store itself.
 */
enum class CacheOffloadWritePolicy {
    ON_EVICT,       ///< Only blocks that are about to be overwritten in device memory (victim cache).
    WRITE_THROUGH,  ///< Also copy every completed block right after the forward pass that completed it.
};

/**
 * @brief Configuration of the tiered KV / linear attention cache offload.
 *
 * Offloaded blocks are rediscovered through the prefix-cache block hash, so offload is only meaningful together with
 * `SchedulerConfig::enable_prefix_caching`. It is not supported together with `SchedulerConfig::use_cache_eviction`,
 * `SchedulerConfig::use_sparse_attention`, or models whose sparse attention keeps index caches per block (QSA).
 * Setting `SchedulerConfig::cache_offload` enables offload; a model with linear attention layers offloads those too,
 * out of the same budget.
 */
struct CacheOffloadConfig {
    /// When blocks are written to the store.
    CacheOffloadWritePolicy write_policy = CacheOffloadWritePolicy::ON_EVICT;

    /// Upper bound of the SSD tier in GiB (2^30 bytes); fractions are allowed. Must be greater than 0.
    double ssd_cache_capacity_gb = 0.0;

    /// Existing, writable directory of the SSD tier. There is no fallback to the system temporary directory.
    std::string kv_cache_dir;

    /// Whether the cache an earlier run left in `kv_cache_dir` for the same model is loaded (true) or purged when
    /// the store is opened (false).
    bool reuse_ssd_cache = true;

    /// Largest accepted capacity in GiB, so that the byte count still fits a signed 64-bit integer.
    static constexpr double MAX_CAPACITY_GB = 4294967296.0;

    /// Model-independent checks of the values; throws ov::Exception.
    void validate() const {
        OPENVINO_ASSERT(std::isfinite(ssd_cache_capacity_gb) && ssd_cache_capacity_gb > 0.0 &&
                            ssd_cache_capacity_gb <= MAX_CAPACITY_GB,
                        "CacheOffloadConfig ssd_cache_capacity_gb must be finite, greater than 0 and at most ", MAX_CAPACITY_GB);
        OPENVINO_ASSERT(!kv_cache_dir.empty(), "CacheOffloadConfig kv_cache_dir is required");
    }

    bool operator==(const CacheOffloadConfig& other) const {
        return write_policy == other.write_policy && ssd_cache_capacity_gb == other.ssd_cache_capacity_gb &&
               kv_cache_dir == other.kv_cache_dir && reuse_ssd_cache == other.reuse_ssd_cache;
    }

    std::string to_string() const {
        std::ostringstream oss;
        oss << "  CacheOffloadConfig { \n";
        oss << "    write_policy: "
            << (write_policy == CacheOffloadWritePolicy::ON_EVICT ? "ON_EVICT" : "WRITE_THROUGH") << "\n";
        oss << "    ssd_cache_capacity_gb: " << ssd_cache_capacity_gb << "\n";
        oss << "    kv_cache_dir: " << kv_cache_dir << "\n";
        oss << "    reuse_ssd_cache: " << std::boolalpha << reuse_ssd_cache << "\n";
        oss << "  }";
        return oss.str();
    }
};

}  // namespace ov::genai

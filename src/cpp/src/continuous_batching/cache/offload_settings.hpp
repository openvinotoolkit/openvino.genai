// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <sstream>
#include <string>

namespace ov::genai {

/**
 * @brief What the offload internals need, resolved from a CacheOffloadConfig and the model by resolve_offload_settings().
 *
 * The user's CacheOffloadConfig is never changed; this is a separate, read-only result.
 */
struct OffloadSettings {
    /// Existing directory of the SSD tier.
    std::string kv_cache_dir;

    /// Byte budget of the KV group of the store, and of the linear attention group (0: no linear attention group).
    std::uint64_t capacity_bytes = 0;
    std::uint64_t linear_attention_capacity_bytes = 0;

    /// The blocks are those of an identified model, so the in-tree store keeps them in kv_cache_dir for later runs.
    /// Otherwise its directory is private to the run and deleted at its end.
    bool persistent = false;

    bool reuse_ssd_cache = true;

    /// Blocks queued for the writer thread per tier before further blocks are skipped. A block that is skipped breaks the
    /// prefix chain behind it, so the queue has to hold the blocks of a long prefill that the writer has not reached yet.
    static constexpr std::size_t DEFAULT_BUFFER_SLOTS = 512;

    /// Also store every block right after the forward pass that completed it.
    bool store_completed_blocks = false;

    /// What was resolved, for the log; the user's own values are printed by CacheOffloadConfig::to_string().
    std::string to_string() const {
        std::ostringstream oss;
        oss << "persistent=" << (persistent ? "true" : "false") << " kv_cache_dir=" << kv_cache_dir
            << " kv_capacity_bytes=" << capacity_bytes << " la_capacity_bytes=" << linear_attention_capacity_bytes
            << " write_policy=" << (store_completed_blocks ? "WRITE_THROUGH" : "ON_EVICT")
            << " reuse_ssd_cache=" << (reuse_ssd_cache ? "true" : "false");
        return oss.str();
    }
};

}  // namespace ov::genai

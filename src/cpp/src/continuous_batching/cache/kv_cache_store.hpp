// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "content_hash.hpp"

namespace ov::genai {

/**
 * @brief Identity of one block for a store: the prefix-cache hash plus, when known, the 128-bit digest behind it.
 *
 * A store that keeps blocks beyond this process keys them by the digest, which is wide and reproducible, and takes no
 * block without one. The size_t hash is only the identity inside this process, for example of a block whose digest is
 * unknown because it was hashed by a hash provider.
 */
struct PrefixKey {
    size_t hash = 0;
    std::optional<ContentHash> digest;
};

/**
 * @brief Host-internal, key-addressed interface to a KV/linear-attention cache block store.
 *
 * The calls that move blocks never throw: a failure is reported per block (false), and a store that fails is simply
 * a store that does not have the block.
 *
 * A block is identified purely by its PrefixKey; implementations own whatever indexing, placement and eviction scheme
 * they like internally, and callers never see or manage a physical storage location. Every store evicts by its own
 * policy when it is full: a write never fails for lack of capacity, and any block written earlier may be gone by the
 * time it is asked for again, in which case the caller recomputes it.
 *
 * This is the in-tree C++ seam behind KVCacheOffloadCache / LinearAttentionOffloadCache.
 */
class IKVCacheStore {
public:
    virtual ~IKVCacheStore() = default;

    /**
     * @brief Probes a whole prefix chain in one call.
     * @param chain The keys of the blocks of one prompt from block 0, in order. A plugin may take the position in
     * this list as a placement hint, so callers pass a complete chain and never a bare block.
     * @return Whether each block of @p chain is stored.
     */
    virtual std::vector<bool> has_blocks(const std::vector<PrefixKey>& chain) const noexcept = 0;

    /**
     * @brief Reads several blocks in one call.
     * @param data Resized to @p keys; entry i holds block i when it was found and is empty otherwise.
     * @return Whether each block of @p keys was found.
     */
    virtual std::vector<bool> read_blocks(const std::vector<PrefixKey>& keys,
                                          std::vector<std::vector<uint8_t>>& data) const noexcept = 0;

    /**
     * @brief Persists several blocks in one call, replacing any existing entry for the same key.
     * @param data One buffer per entry of @p keys.
     * @return Per block whether it was stored. False means an I/O error or a rejected block (a persistent store takes
     * no block without a digest); never a full store.
     */
    virtual std::vector<bool> write_blocks(const std::vector<PrefixKey>& keys,
                                           const std::vector<const std::vector<uint8_t>*>& data) noexcept = 0;

    /// Quarantines the entry for @p key, e.g. a block that failed verification. Never used to make room. Not an error
    /// when missing.
    virtual void invalidate(const PrefixKey& key) noexcept = 0;

    /// @return Byte size of one block, as persisted by this store.
    virtual size_t block_bytes() const = 0;

    /// @return How many blocks this store aims to hold. A hint for diagnostics and for sizing tables; the store may hold
    /// more or fewer.
    virtual size_t capacity_blocks_hint() const = 0;

    /// Whether blocks stay in the store after this pipeline, so that they are keyed by the 128-bit digest.
    virtual bool is_persistent() const = 0;

    /// Makes everything written so far durable. A synchronous write does not imply persistence for a buffering
    /// backend, so callers that report data as saved must flush first. A failure is logged by the store.
    virtual void flush() noexcept {}
};

/**
 * @brief The stores of all cache groups of one pipeline (KV, and linear attention for a hybrid model), opened together.
 *
 * Each group is used through an IKVCacheStore view.
 */
class IGroupedKVCacheStore {
public:
    virtual ~IGroupedKVCacheStore() = default;

    virtual size_t group_count() const = 0;

    /// Hands out the view of group @p index; each view can be taken once.
    virtual std::unique_ptr<IKVCacheStore> group(size_t index) = 0;
};

}  // namespace ov::genai

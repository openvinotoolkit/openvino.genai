// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

#include "content_hash.hpp"

namespace ov::genai {

class CacheBlock;

/// The blocks of one prefix block, one per block-table layer.
using BlocksPerLayer = std::vector<std::shared_ptr<CacheBlock>>;

/**
 * @brief Notified right before prefix-cache block contents are handed out to be overwritten.
 *
 * Implemented by the KV cache offload subsystem, which persists the contents while they are still
 * intact. Callbacks run under the block manager's cache lock, so implementations must not call back
 * into the block manager.
 */
class IOverwrittenBlockObserver {
public:
    virtual ~IOverwrittenBlockObserver() = default;

    /**
     * @param hash The prefix hash the block contents were computed for.
     * @param blocks The blocks still holding those contents, one per block-table layer.
     */
    virtual void on_blocks_overwritten(size_t hash, const BlocksPerLayer& blocks) = 0;

    /**
     * @brief Notified when the forward pass that completed a block has finished and the block got its prefix hash.
     * @param hash The prefix hash of the block.
     * @param blocks The block holding the finished contents, one per block-table layer.
     * The observer may copy the contents out here and store them in the background (chunk store); the default
     * does nothing, so blocks are then only stored when they are about to be overwritten.
     */
    virtual void on_blocks_published(size_t hash, const BlocksPerLayer& blocks) {
        (void)hash;
        (void)blocks;
    }

    /**
     * @brief Notified when a finished request keeps a block with a positive retention hint
     * (GenerationConfig::cache_retention).
     * @param hash The prefix hash of the block.
     * @param blocks The block holding the finished contents, one per block-table layer.
     * The observer stores the block now, whatever its write policy, so the kept context survives an eviction from
     * device memory. The default does nothing.
     */
    virtual void on_blocks_retained(size_t hash, const BlocksPerLayer& blocks) {
        (void)hash;
        (void)blocks;
    }

    /**
     * @brief Stores a linear-attention checkpoint that lives outside the block manager's prefix cache
     * (LinearAttentionCheckpointMode::MESSAGE_BOUNDARY) before its row is reused, or when a request keeps it with a
     * positive retention hint.
     * @param hash The prefix hash at the checkpoint position, the same as the KV block that ends there.
     * @param digest The digest of @p hash taken when the checkpoint was saved, or nothing; a checkpoint can outlive the
     * digests the registry keeps.
     * @param blocks The row holding the checkpoint. The default does nothing.
     */
    virtual void on_checkpoint_stored(size_t hash, const std::optional<ContentHash>& digest, const BlocksPerLayer& blocks) {
        (void)hash;
        (void)digest;
        (void)blocks;
    }

    /**
     * @brief Offers a linear-attention checkpoint outside the block manager's prefix cache when the request that saved
     * or restored it finishes, the counterpart of on_blocks_published for those checkpoints: a write-through tier
     * stores it. Parameters as on_checkpoint_stored; the default does nothing.
     */
    virtual void on_checkpoint_published(size_t hash, const std::optional<ContentHash>& digest, const BlocksPerLayer& blocks) {
        (void)hash;
        (void)digest;
        (void)blocks;
    }

    /**
     * @brief Tells where a published block sits in its prompt's chain.
     * @param hash The prefix hash of the block.
     * @param parent_hash The prefix hash of the preceding block of the same chain; meaningful when @p has_parent.
     * @param has_parent False for the first block of a chain.
     * Lets the observer hand a complete chain from block 0 to the store before it writes a block that was
     * overwritten long after its predecessors were published.
     */
    virtual void on_prefix_link(size_t hash, size_t parent_hash, bool has_parent) {
        (void)hash;
        (void)parent_hash;
        (void)has_parent;
    }
};

/**
 * @brief Supplies prefix-cache block contents that are no longer held in memory.
 *
 * Implemented by the KV cache offload subsystem to bring previously persisted blocks back.
 */
class IExternalPrefixSource {
public:
    virtual ~IExternalPrefixSource() = default;

    /// Answers from what probe() found and what is still queued; it is called under the manager lock, so it never asks the store.
    virtual bool contains(size_t hash) const = 0;

    /**
     * @brief Reports which blocks of a prompt's prefix chain are available, in one query.
     * @param chain The prefix hashes of the prompt's blocks from block 0, in order.
     * By default this asks contains() for each block.
     */
    virtual std::vector<bool> probe(const std::vector<size_t>& chain) {
        std::vector<bool> present;
        present.reserve(chain.size());
        for (const size_t hash : chain) {
            present.push_back(contains(hash));
        }
        return present;
    }

    /**
     * @brief Fills a physical cache block with the contents stored for @p hash.
     *
     * Called under the manager and execution locks, so it only serves blocks that are already in memory: queued for
     * writing, or read ahead by prefetch(). It never reads the store itself.
     * @return false if the contents are unavailable, in which case the block is left untouched.
     */
    virtual bool load_into(size_t hash, size_t block_index) = 0;

    /**
     * @brief Lets the source read the blocks a warm-up is about to load in one batch, with no host lock held.
     * @param hashes At most max_prefetch_blocks() blocks of one prompt's chain, in order; load_into() serves them from
     * memory. The source may read fewer than asked, within its memory budget; the rest is reported by load_into() as
     * unavailable.
     */
    virtual void prefetch(const std::vector<size_t>& /*hashes*/) {}

    /// @return How many blocks one prefetch() call reads at most; a warm-up of a longer chain goes on in rounds.
    virtual size_t max_prefetch_blocks() const {
        return std::numeric_limits<size_t>::max();
    }

    /// Drops whatever prefetch() read ahead that load_into() did not use.
    virtual void release_prefetched() {}
};

/**
 * @brief Called by a warm-up right before it writes into the device cache, and returns the lock that keeps the
 * pipeline from running or growing the cache until the warm-up is done.
 */
using DevicePhaseGuard = std::function<std::unique_lock<std::recursive_mutex>()>;

/**
 * @brief What one warm-up found along a prompt's prefix chain, in tokens.
 *
 * A manager that restores only the latest prefix block (linear attention) counts the position of that block, since
 * it holds the state of every token before it.
 */
struct WarmupStats {
    size_t device_hit_tokens = 0;  ///< blocks that were already in the device cache
    size_t store_hit_tokens = 0;   ///< blocks read from the source and written to the device cache, all rounds together
};

}  // namespace ov::genai

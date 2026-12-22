// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <memory>
#include <mutex>
#include <string>
#include <utility>

#include "continuous_batching/cache/block_manager.hpp"
#include "continuous_batching/cache/kv_cache_manager.hpp"
#include "continuous_batching/cache/kv_cache_offload_cache.hpp"
#include "continuous_batching/cache/offload_settings.hpp"
#include "continuous_batching/cache/store_registry.hpp"
#include "logger.hpp"

namespace ov::genai {

/**
 * @brief Owns the offload tier of the KV cache and everything that connects it to a store: the observer registration
 * on the block manager and the warm-up of the in-memory prefix cache from the tier.
 *
 * The block manager and cache manager stay with the CacheOrchestrator, which only decides where blocks live. The
 * coordinator must be destroyed before the block manager it registered an observer on.
 */
class CacheOffloadCoordinator {
public:
    CacheOffloadCoordinator() = default;

    CacheOffloadCoordinator(const CacheOffloadCoordinator&) = delete;
    CacheOffloadCoordinator& operator=(const CacheOffloadCoordinator&) = delete;

    ~CacheOffloadCoordinator() {
        // The tier is registered as an observer on its block manager, so detach before either is gone.
        if (m_kv_block_manager != nullptr) {
            m_kv_block_manager->set_overwritten_block_observer(nullptr);
        }
    }

    bool enabled() const {
        return m_kv != nullptr;
    }

    /**
     * @brief Opens the store of the KV cache, creates its offload tier and attaches it to the block manager.
     */
    void enable(KVCacheManager& kv_manager,
                BlockManager& kv_block_manager,
                const OffloadSettings& offload_config,
                const std::string& device) {
        GENAI_INFO("KV cache offload plan: %s", offload_config.to_string().c_str());
        auto kv_store = open_kv_cache_store(kv_manager.get_block_layout(), offload_config, device, "kv");
        GENAI_INFO("[KV_TRACE] kv_cache_offload slot_bytes=%zu capacity_blocks=%zu",
                   kv_store->block_bytes(),
                   kv_store->capacity_blocks_hint());
        const size_t device_blocks = kv_block_manager.get_total_block_count();
        if (offload_config.store_completed_blocks && device_blocks > 0 && kv_store->capacity_blocks_hint() <= device_blocks) {
            GENAI_WARN("KV cache offload with WRITE_THROUGH holds %zu blocks, no more than the %zu blocks of the device cache: "
                       "within one run it adds nothing",
                       kv_store->capacity_blocks_hint(),
                       device_blocks);
        }
        m_kv = std::make_unique<KVCacheOffloadCache>(kv_manager, std::move(kv_store), OffloadSettings::DEFAULT_BUFFER_SLOTS);
        kv_block_manager.set_overwritten_block_observer(m_kv.get());
        m_kv_block_manager = &kv_block_manager;
        m_kv->set_store_completed_blocks(offload_config.store_completed_blocks);
    }

    /**
     * @brief Refills the in-memory prefix cache of the block manager from the offload tier, so that the prefix restore
     * that follows sees those blocks as cached.
     *
     * @param begin_device_phase Called before a warm-up writes into the device cache; see DevicePhaseGuard.
     * @return How many tokens were already in memory and how many the warm-up brought back.
     */
    WarmupStats warm(BlockManager& kv_block_manager,
                     const SequenceGroup::Ptr& sequence_group,
                     size_t max_processed_tokens,
                     const DevicePhaseGuard& begin_device_phase) {
        WarmupStats stats;
        // The reclamation pause and the prefetched blocks of the tier belong to one warm-up at a time.
        const std::lock_guard<std::mutex> warm_lock(m_warm_mutex);
        if (m_kv != nullptr) {
            KVCacheOffloadCache::ScopedReclamationPause keep_entries(*m_kv);
            kv_block_manager.warm_prefix_cache(sequence_group, *m_kv, max_processed_tokens, begin_device_phase, &stats);
        }
        return stats;
    }

    /**
     * @brief Logs what the restore of one request found, once the restore is decided.
     *
     * @param reused_tokens Prefix length the request finally uses.
     */
    void report_restore(const SequenceGroup::Ptr& sequence_group, const WarmupStats& found, size_t reused_tokens) {
        GENAI_INFO("KV cache prefix restore: request=%llu prompt=%zu device_hit=%zu store_hit=%zu reused=%zu",
                   static_cast<unsigned long long>(sequence_group->get_request_id()),
                   sequence_group->get_prompt_len(),
                   found.device_hit_tokens,
                   found.store_hit_tokens,
                   reused_tokens);
    }

private:
    std::mutex m_warm_mutex;

    std::unique_ptr<KVCacheOffloadCache> m_kv;
    BlockManager* m_kv_block_manager = nullptr;
};

}  // namespace ov::genai

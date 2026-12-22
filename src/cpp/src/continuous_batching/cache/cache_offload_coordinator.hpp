// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "continuous_batching/cache/block_manager.hpp"
#include "continuous_batching/cache/kv_cache_manager.hpp"
#include "continuous_batching/cache/kv_cache_offload_cache.hpp"
#include "continuous_batching/cache/linear_attention_cache_manager.hpp"
#include "continuous_batching/cache/linear_attention_offload_cache.hpp"
#include "continuous_batching/cache/store_registry.hpp"
#include "logger.hpp"
#include "continuous_batching/cache/offload_settings.hpp"

namespace ov::genai {

/**
 * @brief Owns the offload tiers of the KV and linear-attention caches and everything that connects them to a store:
 * the observer registration on the block managers and the warm-up of the in-memory prefix cache from the tiers.
 *
 * The block managers and cache managers stay with the CacheOrchestrator, which only decides where blocks live. The
 * coordinator must be destroyed before the block managers it registered an observer on.
 */
class CacheOffloadCoordinator {
public:
    CacheOffloadCoordinator() = default;

    CacheOffloadCoordinator(const CacheOffloadCoordinator&) = delete;
    CacheOffloadCoordinator& operator=(const CacheOffloadCoordinator&) = delete;

    ~CacheOffloadCoordinator() {
        // The tiers are registered as observers on their block managers, so detach before either is gone.
        if (m_kv_block_manager != nullptr) {
            m_kv_block_manager->set_overwritten_block_observer(nullptr);
        }
        if (m_la_block_manager != nullptr) {
            m_la_block_manager->set_overwritten_block_observer(nullptr);
        }
    }

    bool enabled() const {
        return m_kv != nullptr || m_la != nullptr;
    }

    /**
     * @brief Opens the store of the KV cache and, for a hybrid model, of the linear attention cache together, creates
     * their offload tiers and attaches each to its block manager.
     *
     * The stores are opened as one set (see open_grouped_kv_cache_store). The slot sizes differ, so each group keeps
     * its own layout and capacity.
     *
     * @param la_manager Linear attention cache manager, or null when that cache is not offloaded.
     */
    void enable(KVCacheManager& kv_manager,
                BlockManager& kv_block_manager,
                LinearAttentionCacheManager* la_manager,
                BlockManager* la_block_manager,
                const OffloadSettings& offload_config,
                const std::string& device) {
        OPENVINO_ASSERT((la_manager == nullptr) == (la_block_manager == nullptr),
                        "The linear attention cache manager and its block manager go together");
        std::vector<StoreGroupSpec> specs;
        specs.push_back(StoreGroupSpec{"kv", kv_manager.get_block_layout(), offload_config.capacity_bytes});
        if (la_manager != nullptr) {
            specs.push_back(StoreGroupSpec{"la", la_manager->get_block_layout(), offload_config.linear_attention_capacity_bytes});
        }

        GENAI_INFO("KV cache offload plan: %s", offload_config.to_string().c_str());
        auto stores = open_grouped_kv_cache_store(specs, offload_config, device);
        auto kv_store = stores->group(0);
        GENAI_INFO("[KV_TRACE] kv_cache_offload slot_bytes=%zu capacity_blocks=%zu",
                   kv_store->block_bytes(),
                   kv_store->capacity_blocks_hint());
        const size_t device_blocks = kv_block_manager.get_total_block_count();
        if (offload_config.store_completed_blocks && device_blocks > 0 && kv_store->capacity_blocks_hint() <= device_blocks) {
            GENAI_WARN("KV cache offload with WRITE_THROUGH holds %zu blocks, no more than the %zu blocks of the device cache: "
                       "within one run it adds nothing, only a later run profits from what it stores",
                       kv_store->capacity_blocks_hint(),
                       device_blocks);
        }
        m_kv = std::make_unique<KVCacheOffloadCache>(kv_manager, std::move(kv_store), OffloadSettings::DEFAULT_BUFFER_SLOTS);
        kv_block_manager.set_overwritten_block_observer(m_kv.get());
        m_kv_block_manager = &kv_block_manager;
        m_kv->set_store_completed_blocks(offload_config.store_completed_blocks);

        if (la_manager != nullptr) {
            auto la_store = stores->group(1);
            GENAI_INFO("[KV_TRACE] la_cache_offload slot_bytes=%zu capacity_blocks=%zu",
                       la_store->block_bytes(),
                       la_store->capacity_blocks_hint());
            m_la = std::make_unique<LinearAttentionOffloadCache>(*la_manager, std::move(la_store), OffloadSettings::DEFAULT_BUFFER_SLOTS);
            la_block_manager->set_overwritten_block_observer(m_la.get());
            m_la_block_manager = la_block_manager;
            m_la->set_store_completed_blocks(offload_config.store_completed_blocks);
        }
    }

    /// What a warm-up found in the KV and in the linear-attention cache; a cache without a tier reports zeros.
    struct WarmupReport {
        WarmupStats kv;
        WarmupStats la;
    };

    /**
     * @brief Refills the in-memory prefix cache of the registered block managers from the offload tiers, so that the
     * prefix restore that follows sees those blocks as cached. A manager without a tier is skipped.
     *
     * @param kv_block_manager Block manager of the KV cache, or null when the model has none.
     * @param la_block_manager Block manager of the linear attention cache, or null when the model has none.
     * @param begin_device_phase Called before a warm-up writes into the device cache; see DevicePhaseGuard.
     * @return How many tokens of each cache were already in memory and how many the warm-up brought back.
     */
    WarmupReport warm(BlockManager* kv_block_manager,
                      BlockManager* la_block_manager,
                      const SequenceGroup::Ptr& sequence_group,
                      size_t max_processed_tokens,
                      const DevicePhaseGuard& begin_device_phase) {
        WarmupReport report;
        // The reclamation pause and the prefetched blocks of a tier belong to one warm-up at a time.
        const std::lock_guard<std::mutex> warm_lock(m_warm_mutex);
        if (m_kv != nullptr && kv_block_manager != nullptr) {
            KVCacheOffloadCache::ScopedReclamationPause keep_entries(*m_kv);
            kv_block_manager->warm_prefix_cache(sequence_group, *m_kv, max_processed_tokens, begin_device_phase,
                                                &report.kv);
        }
        if (m_la != nullptr && la_block_manager != nullptr) {
            // A hybrid restore never goes past the last prompt token or the KV prefix that is in memory, so a
            // checkpoint beyond that would be read for nothing and could crowd out the one that can be used.
            size_t la_warm_ceiling = max_processed_tokens;
            if (kv_block_manager != nullptr) {
                const auto kv_plan = kv_block_manager->get_prefix_restore_plan(sequence_group, max_processed_tokens);
                const size_t last_usable = sequence_group->get_prompt_len() > 0 ? sequence_group->get_prompt_len() - 1 : 0;
                la_warm_ceiling = kv_plan.empty() ? 0 : std::min(kv_plan.cache_token_position, last_usable);
            }
            if (la_warm_ceiling > 0) {
                LinearAttentionOffloadCache::ScopedReclamationPause keep_entries(*m_la);
                la_block_manager->warm_prefix_cache(sequence_group, *m_la, la_warm_ceiling, begin_device_phase,
                                                    &report.la);
            }
        }
        return report;
    }

    /**
     * @brief Logs what the restore of one request found, once the restore is decided.
     *
     * @param reused_tokens Prefix length the request finally uses, the same for both caches of a hybrid model.
     */
    void report_restore(const SequenceGroup::Ptr& sequence_group, const WarmupReport& found, size_t reused_tokens) {
        const size_t prompt_tokens = sequence_group->get_prompt_len();
        const auto report_tier = [&](const auto& tier, const WarmupStats& stats, const char* cache_name) {
            if (tier == nullptr) {
                return;
            }
            GENAI_INFO("%s prefix restore: request=%llu prompt=%zu device_hit=%zu store_hit=%zu reused=%zu",
                       cache_name,
                       static_cast<unsigned long long>(sequence_group->get_request_id()),
                       prompt_tokens,
                       stats.device_hit_tokens,
                       stats.store_hit_tokens,
                       reused_tokens);
        };
        report_tier(m_kv, found.kv, "KV cache");
        report_tier(m_la, found.la, "Linear attention cache");
    }

private:
    std::mutex m_warm_mutex;

    std::unique_ptr<KVCacheOffloadCache> m_kv;
    std::unique_ptr<LinearAttentionOffloadCache> m_la;
    BlockManager* m_kv_block_manager = nullptr;
    BlockManager* m_la_block_manager = nullptr;
};

}  // namespace ov::genai

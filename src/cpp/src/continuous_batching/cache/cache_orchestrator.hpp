// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <functional>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

#include "openvino/runtime/infer_request.hpp"
#include "openvino/genai/scheduler_config.hpp"
#include "continuous_batching/cache/cache_type.hpp"
#include "continuous_batching/cache/i_cache_manager.hpp"
#include "continuous_batching/cache/block_manager.hpp"
#include "continuous_batching/cache/cache_offload_coordinator.hpp"
#include "continuous_batching/cache/offload_plan.hpp"
#include "continuous_batching/cache/kv_cache_manager.hpp"
#include "continuous_batching/cache/kv_cache_offload_cache.hpp"
#include "continuous_batching/cache/linear_attention_cache_manager.hpp"
#include "continuous_batching/cache/linear_attention_checkpoint_strategy.hpp"
#include "continuous_batching/cache/linear_attention_offload_cache.hpp"
#include "continuous_batching/cache/store_registry.hpp"
#include "content_hash.hpp"
#include "logger.hpp"

namespace ov::genai {

/// Where a prefix restore may take cached blocks from.
enum class PrefixRestoreSource {
    /// The device prefix cache and the offload store. Reading the store blocks, so it runs outside a pipeline step.
    DEVICE_AND_STORE,
    /// The device prefix cache only: restores that run during a pipeline step.
    DEVICE_ONLY,
};

/**
 * @brief Aggregates multiple cache type managers and block managers, presenting a unified,
 *        cache-type-agnostic interface.
 *
 * Callers (e.g. the ContinuousBatchingScheduler) interact with the orchestrator without knowing which cache types
 * are registered.  The orchestrator routes every operation to the appropriate per-type
 * manager(s) internally.
 *
 * Adding a new cache type requires:
 *   1. Implementing ICacheManager for the new type.
 *   2. Calling register_cache_type() with the new type, its manager and block manager.
 */
class CacheOrchestrator {
public:
    class LinearAttentionScratchLease {
    public:
        enum class State { ACTIVE, COMMITTED, ABORTED };

        LinearAttentionScratchLease() = default;
        LinearAttentionScratchLease(CacheOrchestrator& owner,
                                    uint64_t seq_id,
                                    size_t base_endpoint,
                                    size_t base_generation,
                                    std::vector<int> block_indices)
            : m_owner(&owner),
              m_seq_id(seq_id),
              m_base_endpoint(base_endpoint),
              m_base_generation(base_generation),
              m_block_indices(std::move(block_indices)),
              m_state(State::ACTIVE) {}

        LinearAttentionScratchLease(const LinearAttentionScratchLease&) = delete;
        LinearAttentionScratchLease& operator=(const LinearAttentionScratchLease&) = delete;

        LinearAttentionScratchLease(LinearAttentionScratchLease&& other) noexcept {
            *this = std::move(other);
        }

        LinearAttentionScratchLease& operator=(LinearAttentionScratchLease&& other) noexcept {
            if (this != &other) {
                abort();
                m_owner = std::exchange(other.m_owner, nullptr);
                m_seq_id = other.m_seq_id;
                m_base_endpoint = other.m_base_endpoint;
                m_base_generation = other.m_base_generation;
                m_block_indices = std::move(other.m_block_indices);
                m_state = other.m_state;
                other.m_state = State::ABORTED;
            }
            return *this;
        }

        ~LinearAttentionScratchLease() {
            abort();
        }

        const std::vector<int>& block_indices() const {
            return m_block_indices;
        }

        BlockManager::TemporaryPromotionRequest promotion_request(size_t accepted_depth) const {
            OPENVINO_ASSERT(m_state == State::ACTIVE && m_owner != nullptr,
                            "Linear-attention scratch lease is not active");
            return {m_seq_id, accepted_depth, m_base_endpoint, m_base_generation};
        }

        void mark_committed() noexcept {
            m_owner = nullptr;
            m_state = State::COMMITTED;
        }

        static BlockManager::PreparedTemporaryPromotions prepare_promotions(
            const std::vector<LinearAttentionScratchLease*>& leases,
            const std::vector<BlockManager::TemporaryPromotionRequest>& requests) {
            OPENVINO_ASSERT(!leases.empty() && leases.size() == requests.size(),
                            "Linear-attention promotion leases and requests must be non-empty and aligned");
            OPENVINO_ASSERT(leases.front() != nullptr, "Linear-attention scratch lease must not be null");
            CacheOrchestrator* owner = leases.front()->m_owner;
            OPENVINO_ASSERT(owner != nullptr, "Linear-attention scratch lease is not active");
            for (size_t lease_index = 0; lease_index < leases.size(); ++lease_index) {
                const LinearAttentionScratchLease* lease = leases[lease_index];
                OPENVINO_ASSERT(lease != nullptr && lease->m_state == State::ACTIVE && lease->m_owner == owner,
                                "Linear-attention scratch leases must be active and share one cache owner");
                const auto& request = requests[lease_index];
                OPENVINO_ASSERT(request.seq_id == lease->m_seq_id &&
                                    request.expected_endpoint == lease->m_base_endpoint &&
                                    request.expected_generation == lease->m_base_generation,
                                "Linear-attention promotion request does not match its scratch lease");
            }
            return owner->get_block_manager(CacheType::LINEAR_ATTENTION_CACHE)
                .prepare_temporary_promotions(requests);
        }

        size_t commit(size_t accepted_depth) {
            const auto request = promotion_request(accepted_depth);
            auto& block_manager = m_owner->get_block_manager(CacheType::LINEAR_ATTENTION_CACHE);
            const size_t promoted = block_manager.promote_temporary_block(request.seq_id,
                                                                          request.checkpoint_slot,
                                                                          request.expected_endpoint,
                                                                          request.expected_generation);
            mark_committed();
            return promoted;
        }

        void abort() noexcept {
            if (m_state != State::ACTIVE || m_owner == nullptr) {
                return;
            }
            m_owner->release_linear_attention_temporary_blocks(m_seq_id);
            m_owner = nullptr;
            m_state = State::ABORTED;
        }

        State state() const noexcept {
            return m_state;
        }

    private:
        CacheOrchestrator* m_owner = nullptr;
        uint64_t m_seq_id = 0;
        size_t m_base_endpoint = 0;
        size_t m_base_generation = 0;
        std::vector<int> m_block_indices;
        State m_state = State::ABORTED;
    };

    CacheOrchestrator() = default;

    const CacheOffloadCoordinator& get_offload_coordinator() const {
        return *m_offload;
    }

    /// The lock the pipeline holds while it runs a step; a prefix warm-up takes it before it allocates or writes cache.
    void set_execution_mutex(std::recursive_mutex* execution_mutex) {
        m_execution_mutex = execution_mutex;
    }

    /// @return The lock on the execution mutex of the pipeline, or no lock when none is set.
    std::unique_lock<std::recursive_mutex> lock_execution() const {
        if (m_execution_mutex == nullptr) {
            return std::unique_lock<std::recursive_mutex>();
        }
        ++m_execution_waiters;
        std::unique_lock<std::recursive_mutex> lock(*m_execution_mutex);
        --m_execution_waiters;
        return lock;
    }

    /// @return Whether a prefix warm-up waits for the execution lock; a step lets it go first, since the steps of a
    /// generation loop follow each other at once and the lock is not fair.
    bool has_execution_waiters() const {
        return m_execution_waiters.load() > 0;
    }

    ~CacheOrchestrator() {
        // The checkpoint cache points at the offload tier, which m_offload destroys first.
        if (m_linear_attention_checkpoints) {
            if (auto* checkpoints = m_linear_attention_checkpoints->get_checkpoint_cache()) {
                checkpoints->set_offload_observer(nullptr);
            }
        }
    }

    /**
     * @brief Detect model cache types, create managers and block managers, normalize config,
     *        and return a fully populated CacheOrchestrator.
     *
     * @param infer_request         The inference request (provides compiled model info).
     * @param[in,out] config        Scheduling configuration.  num_kv_blocks is derived from
     *                              cache_size when it is zero.
     * @param get_available_memory  Returns available device memory in bytes given the device
     *                              string and number of cache tensors across all cache types.
     * @param hidden_state_bytes_per_token  Bytes the pipeline's HiddenStateCache keeps per KV token.
     *                              They share the cache_size budget with KV. 0 when there is no such cache.
     * @param model_identity        Digest of the model's weights. When non-empty, the offload stores are
     *                              opened under namespaces derived from it, so entries a persistent store
     *                              plugin keeps for one model are never served to another.
     * @param model_identity_is_run_private  The identity is not one of the model but a name no later run will
     *                              use, so a plugin purges the blocks of this run when the pipeline is gone.
     */
    static std::shared_ptr<CacheOrchestrator> create(
            ov::InferRequest& infer_request,
            SchedulerConfig& config,
            std::function<size_t(const std::string&, size_t)> get_available_memory,
            size_t hidden_state_bytes_per_token = 0,
            const std::string& model_identity = {},
            bool model_identity_is_run_private = false) {
        config.validate();

        auto orchestrator = std::make_shared<CacheOrchestrator>();
        orchestrator->m_offload = std::make_unique<CacheOffloadCoordinator>(model_identity, model_identity_is_run_private);

        auto [kv_mgr, la_mgr] = detect_cache_managers(infer_request, config);

        const size_t num_cache_tensors =
            (kv_mgr ? kv_mgr->get_num_cache_tensors() : 0) +
            (la_mgr ? la_mgr->get_num_cache_tensors() : 0);
        const std::string allocation_device = kv_mgr ? kv_mgr->get_device()
                                            : (la_mgr ? la_mgr->get_device() : std::string{});
        const size_t total_available_memory = allocation_device.empty()
                                                  ? std::numeric_limits<size_t>::max()
                                                  : get_available_memory(allocation_device, num_cache_tensors);
        const size_t cache_interval = get_linear_attention_cache_interval(kv_mgr.get(), la_mgr.get(), config);

        const size_t requested_num_la_blocks = config.num_linear_attention_blocks;
        const bool bounded_message_checkpoints = la_mgr && config.enable_prefix_caching &&
            config.linear_attention_checkpoint_mode == LinearAttentionCheckpointMode::MESSAGE_BOUNDARY &&
            (config.num_kv_blocks > 0 || config.cache_size > 0);

        auto [num_kv_blocks, num_la_blocks] = normalize_block_counts(
            kv_mgr.get(), la_mgr.get(), config, cache_interval, total_available_memory, hidden_state_bytes_per_token);
        OPENVINO_ASSERT(!bounded_message_checkpoints || num_la_blocks > 0,
                        "The configured cache budget leaves no linear-attention blocks for MESSAGE_BOUNDARY; "
                        "increase the cache budget");
        const size_t max_la_blocks = bounded_message_checkpoints ? num_la_blocks : requested_num_la_blocks;
        config.num_kv_blocks = num_kv_blocks;
        config.num_linear_attention_blocks = num_la_blocks;

        GENAI_INFO("[KV_TRACE] orchestrator kv_cache=%s linear_cache=%s cache_tensors=%zu device=%s kv_blocks=%zu linear_blocks=%zu cache_interval=%zu prefix=%s",
               kv_mgr ? "true" : "false",
               la_mgr ? "true" : "false",
               num_cache_tensors,
               allocation_device.c_str(),
               num_kv_blocks,
               num_la_blocks,
               cache_interval,
               config.enable_prefix_caching ? "true" : "false");

        if (kv_mgr) {
            orchestrator->register_kv_cache(std::move(kv_mgr), config);
        }
        if (la_mgr) {
            orchestrator->register_linear_attention_cache(std::move(la_mgr), config, cache_interval, max_la_blocks);
        }

        OPENVINO_ASSERT(orchestrator->has_registered_types(), "No supported cache types detected in the model");

        if (config.cache_offload.has_value()) {
            orchestrator->enable_cache_offload(*config.cache_offload, allocation_device);
        }

        return orchestrator;
    }

    /**
     * @brief Creates the offload caches of the KV blocks and, for a model with linear attention, of its state blocks,
     * and attaches each to its block manager. Both go to one store set, see CacheOffloadCoordinator::enable, and share
     * the budget of @p offload_config.
     */
    void enable_cache_offload(const CacheOffloadConfig& offload_config, const std::string& device) {
        auto cache_mgr_it = m_cache_managers.find(CacheType::KV_CACHE);
        OPENVINO_ASSERT(cache_mgr_it != m_cache_managers.end(),
                        "KV cache offload requires a model with KV cache inputs");
        auto& kv_manager = static_cast<KVCacheManager&>(*cache_mgr_it->second);
        // The offload slot holds only the key/value blocks; the index caches of the same block would come back stale.
        OPENVINO_ASSERT(!kv_manager.has_qsa_index_caches(),
                        "KV cache offload is not supported yet for models with sparse attention index caches (QSA)");
        BlockManager& kv_block_manager = *m_block_managers.at(CacheType::KV_CACHE);
        std::vector<GroupCost> groups{{kv_manager.get_block_layout().get_slot_size(), kv_block_manager.get_block_size()}};

        LinearAttentionCacheManager* la_manager = nullptr;
        BlockManager* la_block_manager = nullptr;
        LinearAttentionCheckpointCache* la_checkpoints =
            m_linear_attention_checkpoints ? m_linear_attention_checkpoints->get_checkpoint_cache() : nullptr;
        // Tokens between two stored checkpoints: the INTERVAL block size, or the KV block size at whose ends
        // MESSAGE_BOUNDARY saves its states.
        size_t la_block_tokens = 0;
        if (const auto la_mgr_it = m_cache_managers.find(CacheType::LINEAR_ATTENTION_CACHE);
            la_mgr_it != m_cache_managers.end()) {
            la_manager = &static_cast<LinearAttentionCacheManager&>(*la_mgr_it->second);
            la_block_manager = m_block_managers.at(CacheType::LINEAR_ATTENTION_CACHE).get();
            la_block_tokens = la_checkpoints != nullptr ? kv_block_manager.get_block_size() : la_block_manager->get_block_size();
            groups.push_back({la_manager->get_block_layout().get_slot_size(), la_block_tokens});
        }

        // What the plugin can do decides how the budgets are resolved, so it is inspected first.
        StorePluginCaps plugin_caps;
        if (offload_config.plugin.has_value()) {
            plugin_caps = query_store_plugin_capabilities(offload_config.plugin->library_path,
                                                          offload_config.plugin->provider_name,
                                                          offload_config.plugin->debug_log_path);
        }
        m_offload->enable(kv_manager,
                          kv_block_manager,
                          la_manager,
                          la_block_manager,
                          resolve_offload_settings(offload_config, groups, plugin_caps),
                          device,
                          la_block_tokens);
        if (la_checkpoints != nullptr) {
            la_checkpoints->set_offload_observer(m_offload->get_linear_attention_observer());
        }
    }

    /**
     * @brief Register a cache type with its managers.
     *
     * @param type              Cache type identifier.
     * @param cache_mgr         Physical cache manager for this type.
     * @param block_mgr         Block manager for this type.
     * @param per_layer_control If true, the model was compiled with per-layer block index
     *                          inputs for this cache type (e.g. for cache eviction).
     */
    void register_cache_type(
            CacheType type,
            std::unique_ptr<ICacheManager> cache_mgr,
            std::unique_ptr<BlockManager> block_mgr,
            bool per_layer_control = false) {
        OPENVINO_ASSERT(cache_mgr, "Cache manager must not be null");
        OPENVINO_ASSERT(block_mgr, "Block manager must not be null");
        OPENVINO_ASSERT(m_cache_managers.find(type) == m_cache_managers.end(),
                "Cache type is already registered");
        const size_t num_layers = block_mgr->get_num_layers();
        OPENVINO_ASSERT(num_layers > 0, "Cache type must register at least one block-table layer");
        OPENVINO_ASSERT(per_layer_control || num_layers == 1,
            "Cache types without per-layer block-table control must register exactly one shared block-table layer");
        m_cache_managers[type] = std::move(cache_mgr);
        m_block_managers[type] = std::move(block_mgr);
        if (type == CacheType::KV_CACHE) {
            m_use_per_layer_kv_block_indices = per_layer_control;
        } else if (type == CacheType::LINEAR_ATTENTION_CACHE && m_block_managers.at(type)->is_prefix_caching_enabled()) {
            m_linear_attention_checkpoints = std::make_unique<IntervalCheckpointStrategy>(*m_block_managers.at(type));
        }
    }

    // -----------------------------------------------------------------------
    //  Physical cache management  (applies to all registered types)
    // -----------------------------------------------------------------------

    void allocate_cache_if_needed() {
        for (auto& [type, block_mgr] : m_block_managers) {
            const size_t requested_blocks = block_mgr->get_total_block_count();
            if (m_cache_managers.at(type)->get_num_allocated_blocks() < requested_blocks) {
                GENAI_DEBUG("[KV_TRACE] allocate_cache_if_needed type=%d blocks=%zu free_blocks=%zu",
                           static_cast<int>(type),
                           requested_blocks,
                           block_mgr->num_free_blocks());
                m_cache_managers.at(type)->allocate_cache_if_needed(requested_blocks);
            }
        }
        for (auto& [type, block_indices] : m_pending_zero_blocks) {
            m_cache_managers.at(type)->zero_blocks(block_indices);
        }
        m_pending_zero_blocks.clear();
    }

    void copy_blocks(const std::map<CacheType, std::map<size_t, std::list<size_t>>>& per_type_copy_map) {
        for (const auto& [type, copy_map] : per_type_copy_map) {
            GENAI_DEBUG("[KV_TRACE] copy_blocks type=%d source_blocks=%zu",
                       static_cast<int>(type),
                       copy_map.size());
            m_cache_managers.at(type)->copy_blocks(copy_map);
        }
    }

    void clear() {
        if (m_linear_attention_checkpoints) {
            m_linear_attention_checkpoints->clear();
        }
        for (auto& [type, cache_mgr] : m_cache_managers) {
            cache_mgr->clear();
        }
        for (auto& [type, block_mgr] : m_block_managers) {
            block_mgr->clear();
        }
    }

    // -----------------------------------------------------------------------
    //  Block management  (applies to all registered types)
    // -----------------------------------------------------------------------

    const std::vector<BlocksPerLayer>& get_kv_block_tables(uint64_t seq_id) const {
        const auto it = m_block_managers.find(CacheType::KV_CACHE);
        OPENVINO_ASSERT(it != m_block_managers.end(), "No KV cache registered");
        return it->second->get_block_tables(seq_id);
    }

    bool has_block_table(uint64_t seq_id) const {
        return std::any_of(m_block_managers.begin(), m_block_managers.end(),
            [seq_id](const auto& pair) { return pair.second->has_block_table(seq_id); });
    }

    std::map<CacheType, std::map<size_t, std::list<size_t>>> allocate_tokens(
        Sequence::Ptr sequence,
        SequenceGroup::CPtr seq_group,
        size_t num_tokens,
        size_t prompt_size = 0) {
        std::map<CacheType, std::map<size_t, std::list<size_t>>> per_type;
        for (auto& [type, block_mgr] : m_block_managers) {
            auto copy_map = block_mgr->allocate_tokens(sequence, seq_group, num_tokens, prompt_size);
            queue_linear_attention_initial_state_zero(type, *block_mgr, seq_group);
            if (!copy_map.empty()) {
                per_type[type] = std::move(copy_map);
            }
        }
        return per_type;
    }

    size_t available_token_slots(SequenceGroup::CPtr seq_group) const {
        size_t min_slots = std::numeric_limits<size_t>::max();
        for (const auto& [type, block_mgr] : m_block_managers) {
            min_slots = std::min(min_slots, block_mgr->available_token_slots(seq_group));
        }
        return min_slots;
    }

    bool can_allocate_tokens(SequenceGroup::CPtr seq_group, size_t num_tokens) const {
        return std::all_of(m_block_managers.begin(), m_block_managers.end(),
            [&seq_group, num_tokens](const auto& pair) { return pair.second->can_allocate_tokens(seq_group, num_tokens); });
    }

    std::map<CacheType, std::map<size_t, std::list<size_t>>> append_slots(SequenceGroup::Ptr seq_group) {
        std::map<CacheType, std::map<size_t, std::list<size_t>>> per_type;
        const bool reserved_verification = has_reserved_linear_attention_scratch(seq_group);
        for (auto& [type, block_mgr] : m_block_managers) {
            if (type == CacheType::LINEAR_ATTENTION_CACHE && reserved_verification) {
                continue;
            }
            auto copy_map = block_mgr->append_slots(seq_group,
                type == CacheType::KV_CACHE && reserved_verification);
            queue_linear_attention_initial_state_zero(type, *block_mgr, seq_group);
            if (!copy_map.empty()) {
                per_type[type] = std::move(copy_map);
            }
        }
        return per_type;
    }

    bool can_append_slots(SequenceGroup::CPtr seq_group) const {
        const bool reserved_verification = has_reserved_linear_attention_scratch(seq_group);
        return std::all_of(m_block_managers.begin(), m_block_managers.end(),
            [&seq_group, reserved_verification](const auto& pair) {
                return (pair.first == CacheType::LINEAR_ATTENTION_CACHE && reserved_verification) ||
                       pair.second->can_append_slots(seq_group);
            });
    }

    bool has_reserved_linear_attention_scratch(SequenceGroup::CPtr seq_group) const {
        const auto manager = m_block_managers.find(CacheType::LINEAR_ATTENTION_CACHE);
        if (manager == m_block_managers.end()) {
            return false;
        }
        const auto sequences = seq_group->get_running_sequences();
        return !sequences.empty() && std::all_of(sequences.begin(), sequences.end(),
            [&manager](const auto& sequence) { return manager->second->has_temporary_blocks(sequence->get_id()); });
    }

    /**
     * @brief Returns the maximum token deficit for the target across all cache types.
     * Each type independently computes required_blocks * block_size.
     * @param seq_group The target sequence group.
     * @return Maximum number of tokens needed across all cache types.
     */
    size_t required_tokens_count(SequenceGroup::CPtr seq_group) const {
        size_t max_tokens = 0;
        for (const auto& [type, block_mgr] : m_block_managers) {
            max_tokens = std::max(max_tokens, block_mgr->required_tokens_count(seq_group));
        }
        return max_tokens;
    }

    size_t num_free_blocks() const {
        size_t min_free = std::numeric_limits<size_t>::max();
        for (const auto& [type, block_mgr] : m_block_managers) {
            min_free = std::min(min_free, block_mgr->num_free_blocks());
        }
        return min_free;
    }

    bool has_active_scratch_leases(const SequenceGroup::Ptr& sequence_group) {
        for (const auto& sequence : sequence_group->get_not_finished_sequences()) {
            for (const auto& [type, block_manager] : m_block_managers) {
                if (block_manager->has_temporary_blocks(sequence->get_id())) {
                    return true;
                }
            }
        }
        return false;
    }

    /// Frees the sequence's blocks in every cache type. @p retention is the hold a finished request adds to its blocks
    /// in the prefix cache (GenerationConfig::cache_retention); nothing for preempted or dropped sequences.
    void free_sequence(uint64_t seq_id, const std::optional<CacheRetentionConfig>& retention = std::nullopt) {
        for (const auto& [type, block_mgr] : m_block_managers) {
            OPENVINO_ASSERT(!block_mgr->has_temporary_blocks(seq_id),
                            "Cannot free sequence ", seq_id, " while a cache scratch lease is active");
        }
        for (auto& [type, block_mgr] : m_block_managers) {
            if (block_mgr->has_block_table(seq_id)) {
                block_mgr->free_sequence(seq_id, retention);
            }
        }
        if (m_linear_attention_checkpoints) {
            m_linear_attention_checkpoints->free_sequence(seq_id, retention);
        }
    }

    void abort_sequence(uint64_t seq_id) {
        if (m_linear_attention_checkpoints) {
            m_linear_attention_checkpoints->abort_sequence(seq_id);
        }
        free_sequence(seq_id);
    }

    void fork_sequence(uint64_t parent_id, uint64_t child_id) {
        if (has_linear_attention_cache()) {
            // Promotion cannot safely replace a row shared by a mid-verification fork.
            OPENVINO_ASSERT(!m_block_managers.at(CacheType::LINEAR_ATTENTION_CACHE)->has_temporary_blocks(parent_id),
                            "Forking a sequence that holds borrowed speculative linear-attention rows is not "
                            "supported; parent sequence ", parent_id);
        }
        for (auto& [type, block_mgr] : m_block_managers) {
            block_mgr->fork_sequence(parent_id, child_id);
        }
    }

    // Restores a fully preempted group up to the tokens it had processed. Hybrid models restore the prompt only.
    void restore_preempted_group(const SequenceGroup::Ptr& sequence_group, size_t max_processed_tokens) {
        const auto kv_it = m_block_managers.find(CacheType::KV_CACHE);
        if (kv_it != m_block_managers.end() && m_block_managers.size() == 1) {
            kv_it->second->restore_cached_blocks_with_generated(sequence_group, max_processed_tokens);
        } else {
            restore_cached_blocks(sequence_group, max_processed_tokens, PrefixRestoreSource::DEVICE_ONLY);
        }
    }

    /**
     * @return Whether @p sequence_group can be restored from the prefix cache again after its first restore: it
     * has one sequence, its blocks use the regular prefix identities (not a speculative publication policy) and it
     * does not replay intermediate hidden states, which a repeated restore would drop.
     */
    static bool supports_repeated_restore(const SequenceGroup::Ptr& sequence_group) {
        return sequence_group->num_total_seqs() == 1 &&
               !sequence_group->get_sampling_parameters().return_omni_outputs &&
               sequence_group->get_sequences().front()->get_prefix_publication_limit() ==
                   std::numeric_limits<size_t>::max();
    }

    /**
     * Restores the prefix blocks @p sequence_group gained in the prefix cache since its last restore. The group
     * must not have computed tokens itself (see supports_repeated_restore()). KV-only caches append the new
     * blocks; otherwise the group's blocks are freed and its prefix is restored again.
     */
    void restore_more_cached_blocks(const SequenceGroup::Ptr& sequence_group) {
        if (m_block_managers.size() == 1 && m_block_managers.count(CacheType::KV_CACHE) &&
            m_block_managers.at(CacheType::KV_CACHE)->extend_restored_prefix(sequence_group)) {
            return;
        }
        for (const Sequence::Ptr& sequence : sequence_group->get_sequences()) {
            if (has_block_table(sequence->get_id())) {
                free_sequence(sequence->get_id());
            }
        }
        sequence_group->preempt_tokens(sequence_group->get_num_processed_tokens());
        restore_cached_blocks(sequence_group, std::numeric_limits<size_t>::max(), PrefixRestoreSource::DEVICE_ONLY);
    }

    void restore_cached_blocks(const SequenceGroup::Ptr& sequence_group,
                               size_t max_processed_tokens = std::numeric_limits<size_t>::max(),
                               PrefixRestoreSource source = PrefixRestoreSource::DEVICE_AND_STORE) {
        const bool use_store = m_offload->enabled() && source == PrefixRestoreSource::DEVICE_AND_STORE;
        CacheOffloadCoordinator::WarmupReport found;
        size_t reused_tokens = 0;
        restore_cached_blocks_impl(sequence_group, max_processed_tokens, use_store, found, reused_tokens);
        // Once per restore, after it is decided, also when nothing was found, so a store sees every request.
        if (use_store) {
            m_offload->report_restore(sequence_group, found, reused_tokens);
            // The KV blocks found in device memory come first in the chain, the blocks read from the store after them.
            const size_t from_device = std::min(reused_tokens, found.kv.device_hit_tokens);
            sequence_group->set_num_offload_hit_tokens(std::min(found.kv.store_hit_tokens, reused_tokens - from_device));
        }
    }

    /**
     * Reads the prefix of @p sequence_group up to @p max_processed_tokens that is in the offload store back into the
     * device prefix cache (SchedulerConfig::cache_offload), without restoring it to the group: a restore from device
     * memory that follows takes it. Reads the store with no lock held, then writes the device cache under the
     * execution lock, so it runs off a pipeline step; a cache without offload does nothing.
     * @return How many tokens the KV and the linear-attention caches already held and how many were read back.
     */
    CacheOffloadCoordinator::WarmupReport warm_prefix(const SequenceGroup::Ptr& sequence_group,
                                                      size_t max_processed_tokens) {
        if (!m_offload->enabled()) {
            return {};
        }
        const auto kv_it = m_block_managers.find(CacheType::KV_CACHE);
        const auto la_it = m_block_managers.find(CacheType::LINEAR_ATTENTION_CACHE);
        // Warming writes into physical blocks, which a pipeline that has not scheduled anything yet has not
        // allocated. Allocating rebinds the cache tensors, so it must not overlap a step of the pipeline.
        const DevicePhaseGuard begin_device_phase = [this] {
            auto execution_lock = lock_execution();
            allocate_cache_if_needed();
            return execution_lock;
        };
        return m_offload->warm(kv_it != m_block_managers.end() ? kv_it->second.get() : nullptr,
                               la_it != m_block_managers.end() ? la_it->second.get() : nullptr,
                               sequence_group,
                               max_processed_tokens,
                               begin_device_phase,
                               m_linear_attention_checkpoints ? m_linear_attention_checkpoints->get_checkpoint_cache()
                                                              : nullptr);
    }

private:
    /// Restores the cached prefix of @p sequence_group. @p found and @p reused_tokens tell what the warm-up found and
    /// the prefix length that was finally restored; the latter stays 0 when the restore did not happen.
    void restore_cached_blocks_impl(const SequenceGroup::Ptr& sequence_group,
                                    size_t max_processed_tokens,
                                    bool use_store,
                                    CacheOffloadCoordinator::WarmupReport& found,
                                    size_t& reused_tokens) {
        if (m_block_managers.empty()) {
            return;
        }

        const auto kv_it = m_block_managers.find(CacheType::KV_CACHE);
        const auto la_it = m_block_managers.find(CacheType::LINEAR_ATTENTION_CACHE);
        OPENVINO_ASSERT(m_block_managers.size() == (kv_it != m_block_managers.end()) +
                              (la_it != m_block_managers.end()),
                "Prefix restore supports only KV and linear-attention caches");

        // Refill the in-memory prefix cache from disk first, so the restore below sees those blocks as cached.
        if (use_store) {
            found = warm_prefix(sequence_group, max_processed_tokens);
        }

        if (kv_it != m_block_managers.end() && la_it != m_block_managers.end()) {
            if (m_linear_attention_checkpoints) {
                m_linear_attention_checkpoints->restore_prefix(sequence_group, max_processed_tokens, *kv_it->second);
            }
            reused_tokens = sequence_group->get_num_processed_tokens();
            return;
        }

        if (m_block_managers.size() == 1) {
            auto& manager = *m_block_managers.begin()->second;
            const auto plan = manager.get_prefix_restore_plan(sequence_group, max_processed_tokens);
            auto prepared = manager.prepare_prefix_restore(sequence_group, plan);
            if (prepared) {
                prepared->apply();
                reused_tokens = plan.processed_tokens;
                sequence_group->update_processed_tokens_num(reused_tokens);
            }
            return;
        }
    }

public:
    void free_blocks_from_sequence(size_t seq_id,
                                   const std::vector<std::set<size_t>>& per_layer_logical_block_indices,
                                   CacheType cache_type) {
        const auto it = m_block_managers.find(cache_type);
        OPENVINO_ASSERT(it != m_block_managers.end(), "Cache type not registered");
        it->second->free_blocks_from_sequence(seq_id, per_layer_logical_block_indices);
    }

    void free_empty_physical_blocks(SequenceGroup::Ptr seq_group) {
        for (auto& [type, block_mgr] : m_block_managers) {
            block_mgr->free_empty_physical_blocks(seq_group);
        }
    }

    void free_empty_physical_blocks(SequenceGroup::Ptr seq_group, CacheType cache_type) {
        const auto it = m_block_managers.find(cache_type);
        OPENVINO_ASSERT(it != m_block_managers.end(), "Cache type not registered");
        it->second->free_empty_physical_blocks(seq_group);
    }

    BlockManager::PreparedTailReleases prepare_kv_tail_releases(
        const std::vector<BlockManager::TailReleaseTarget>& targets) {
        const auto it = m_block_managers.find(CacheType::KV_CACHE);
        OPENVINO_ASSERT(it != m_block_managers.end(), "KV cache is not registered");
        return it->second->prepare_tail_releases(targets);
    }

    float get_used_percentage() const {
        float max_usage = 0.0f;
        for (const auto& [type, block_mgr] : m_block_managers) {
            max_usage = std::max(max_usage, block_mgr->get_used_percentage());
        }
        return max_usage;
    }

    /// @return Block size in tokens for the given cache type.
    size_t get_block_size(CacheType type) const {
        return m_block_managers.at(type)->get_block_size();
    }

    /// @return Number of KV cache blocks currently allocated for the given sequence group or 0 if model does not have KV cache.
    size_t get_num_kv_logical_blocks(SequenceGroup::CPtr seq_group) const {
        const auto it = m_block_managers.find(CacheType::KV_CACHE);
        return it != m_block_managers.end() ? it->second->get_num_logical_blocks(seq_group) : 0;
    }

    // -----------------------------------------------------------------------
    //  Token-level API  (cache-type-agnostic interface for the ContinuousBatchingScheduler)
    // -----------------------------------------------------------------------

    /// @return Approximate aggregate memory cost per token across all variable-size cache types.
    size_t get_bytes_per_token() const {
        size_t total = 0;
        for (const auto& [type, cache_mgr] : m_cache_managers) {
            if (m_block_managers.at(type)->is_fixed_size_per_sequence())
                continue;
            total += cache_mgr->get_block_size_in_bytes() / m_block_managers.at(type)->get_block_size();
        }
        return total;
    }

    /// @return Exact memory needed to grow all variable-size caches by num_tokens tokens (accounting for block rounding).
    size_t memory_cost_for_additional_tokens(size_t num_tokens) const {
        size_t total = 0;
        for (const auto& [type, block_mgr] : m_block_managers) {
            if (block_mgr->is_fixed_size_per_sequence())
                continue;
            const size_t bs = block_mgr->get_block_size();
            const size_t blocks = (num_tokens + bs - 1) / bs;
            total += blocks * m_cache_managers.at(type)->get_block_size_in_bytes();
        }
        return total;
    }

    /// @return Maximum additional tokens that fit within the memory budget across all cache types.
    size_t max_additional_tokens_for_memory(size_t available_memory) const {
        if (m_block_managers.empty() || available_memory == 0) {
            return 0;
        }
        const size_t bpt = get_bytes_per_token();
        if (bpt == 0) {
            return 0;
        }
        size_t lo = 0, hi = available_memory / bpt;
        while (lo < hi) {
            const size_t mid = lo + (hi - lo + 1) / 2;
            if (memory_cost_for_additional_tokens(mid) <= available_memory) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        return lo;
    }

    /**
     * @brief Partially preempts victim for target using per-cache-type deficits.
     *
     * Fixed-size-per-sequence cache types are skipped: their capacity is sequence-level,
     * not token-level. For token accounting, the return value uses KV cache released tokens
     * when KV cache is present; otherwise it falls back to the minimum released tokens across
     * variable-size cache types.
     */
    size_t free_group_partially_for_target(SequenceGroup::Ptr victim, SequenceGroup::CPtr target) {
        assert_no_active_scratch_leases(victim);
        if (requires_checkpoint_for_partial_preemption()) {
            const auto resume_position = plan_checkpointed_partial_preemption(victim, target);
            OPENVINO_ASSERT(resume_position.has_value(),
                            "Internal error: partial preemption of request ", victim->get_request_id(),
                            " was not allowed by can_partially_preempt");
            return apply_checkpointed_partial_preemption(victim, *resume_position);
        }

        size_t tokens_to_release = 0;

        for (const auto& [type, block_mgr] : m_block_managers) {
            if (block_mgr->is_fixed_size_per_sequence()) {
                continue;
            }
            tokens_to_release = std::max(tokens_to_release, block_mgr->required_tokens_count(target));
        }

        if (tokens_to_release == 0) {
            return 0;
        }

        size_t min_tokens_released = std::numeric_limits<size_t>::max();
        size_t kv_tokens_released = 0;
        bool has_kv = false;
        bool has_variable_types = false;

        for (auto& [type, block_mgr] : m_block_managers) {
            if (block_mgr->is_fixed_size_per_sequence()) {
                continue;
            }

            has_variable_types = true;
            const size_t released = block_mgr->free_group_partially_by_tokens(victim, tokens_to_release);
            min_tokens_released = std::min(min_tokens_released, released);
            if (type == CacheType::KV_CACHE) {
                kv_tokens_released = released;
                has_kv = true;
            }
        }

        if (has_kv) {
            return kv_tokens_released;
        }
        return has_variable_types ? min_tokens_released : 0;
    }

    /**
     * @brief Partially preempts a beam-search victim for target using per-cache-type deficits.
     *
     * Fixed-size-per-sequence cache types are skipped: their capacity is sequence-level,
     * not token-level. For token accounting, the return value uses KV cache released tokens
     * when KV cache is present; otherwise it falls back to the minimum released tokens across
     * variable-size cache types.
     */
    size_t free_partially_beam_search_group_for_target(SequenceGroup::Ptr victim, SequenceGroup::CPtr target) {
        assert_no_active_scratch_leases(victim);
        OPENVINO_ASSERT(!requires_checkpoint_for_partial_preemption(),
                        "Internal error: beam-search request ", victim->get_request_id(),
                        " must be fully preempted when linear attention state is checkpointed");
        size_t tokens_to_release = 0;

        for (const auto& [type, block_mgr] : m_block_managers) {
            if (block_mgr->is_fixed_size_per_sequence()) {
                continue;
            }
            tokens_to_release = std::max(tokens_to_release, block_mgr->required_tokens_count(target));
        }

        if (tokens_to_release == 0) {
            return 0;
        }

        size_t min_tokens_released = std::numeric_limits<size_t>::max();
        size_t kv_tokens_released = 0;
        bool has_kv = false;
        bool has_variable_types = false;

        for (auto& [type, block_mgr] : m_block_managers) {
            if (block_mgr->is_fixed_size_per_sequence()) {
                continue;
            }

            has_variable_types = true;
            const size_t released = block_mgr->free_partially_beam_search_group_by_tokens(victim, tokens_to_release);
            min_tokens_released = std::min(min_tokens_released, released);
            if (type == CacheType::KV_CACHE) {
                kv_tokens_released = released;
                has_kv = true;
            }
        }

        if (has_kv) {
            return kv_tokens_released;
        }
        return has_variable_types ? min_tokens_released : 0;
    }

    /**
     * @brief Checks whether partially preempting victim can free enough blocks in every
     * cache type's pool to satisfy the target sequence group's deficit.
     * @param victim The sequence group to potentially free blocks from.
     * @param target The sequence group that needs blocks allocated.
     * @return Whether partial preemption of victim is sufficient for target in all cache types.
     */
    bool can_partially_preempt(SequenceGroup::Ptr victim, SequenceGroup::CPtr target) {
        if (requires_checkpoint_for_partial_preemption()) {
            return plan_checkpointed_partial_preemption(victim, target).has_value();
        }
        return std::all_of(m_block_managers.begin(), m_block_managers.end(),
            [&](const auto& pair) {
                const auto& block_mgr = pair.second;
                if (block_mgr->is_fixed_size_per_sequence()) {
                    return block_mgr->required_blocks_count(target) == 0 && block_mgr->can_partially_preempt_victim(victim);
                }
                return block_mgr->can_partially_preempt_victim(victim) && block_mgr->can_partially_preempt(victim, target);
            });
    }

    /**
     * @return Whether every registered cache type has an allocated block pool.
     */
    bool has_token_capacity() const {
        return std::all_of(m_block_managers.begin(), m_block_managers.end(),
            [](const auto& pair) {
                return pair.second->has_token_capacity();
            });
    }

    /**
     * @brief Grows each variable-size cache type's block pool to accommodate the given number of additional tokens.
     * Fixed-size-per-sequence managers (e.g. linear attention state) are skipped: their capacity
     * is sequence-count-driven, not token-count-driven.
     * @param num_tokens Number of additional tokens to accommodate.
     */
    bool grow_capacity_by_tokens(size_t num_tokens) {
        bool grew_capacity = false;
        for (auto& [type, block_mgr] : m_block_managers) {
            if (!block_mgr->is_fixed_size_per_sequence()) {
                grew_capacity = block_mgr->grow_capacity_by_tokens(num_tokens) || grew_capacity;
            }
        }
        return grew_capacity;
    }

    /**
     * @brief Ensures variable-size cache pools have sequence-aware capacity for the given token targets.
     * Each target is rounded independently to account for per-sequence block allocation.
     * Fixed-size-per-sequence managers are skipped.
     * @param sequence_token_targets Pairs of tokens per sequence and number of sequences with that target.
     */
    void ensure_sequence_token_capacity(const std::vector<std::pair<size_t, size_t>>& sequence_token_targets) {
        for (auto& [type, block_mgr] : m_block_managers) {
            if (!block_mgr->is_fixed_size_per_sequence()) {
                block_mgr->ensure_sequence_token_capacity(sequence_token_targets);
            }
        }
    }

    /**
     * @brief Grows each fixed-size-per-sequence cache type's block pool by the given number of
     *        additional sequences worth of blocks.  Variable-size managers are skipped.
     * @param num_seqs Number of additional concurrent sequences to accommodate.
     */
    void grow_fixed_size_capacity(size_t num_seqs) {
        for (auto& [type, block_mgr] : m_block_managers) {
            if (block_mgr->is_fixed_size_per_sequence()) {
                const size_t additional_blocks = num_seqs * block_mgr->get_fixed_blocks_per_sequence();
                block_mgr->increase_block_count_up_to(
                    block_mgr->get_total_block_count() + additional_blocks);
            }
        }
    }

    /// @brief Grows the shared LA pool, clamped to its configured ceiling.
    /// @return Whether the pool was grown.
    bool ensure_linear_attention_pool_blocks(size_t num_blocks) {
        const auto it = m_block_managers.find(CacheType::LINEAR_ATTENTION_CACHE);
        if (it == m_block_managers.end()) {
            return false;
        }
        if (it->second->is_prefix_caching_enabled()) {
            num_blocks += it->second->get_num_blocks_in_use() -
                          it->second->get_num_linear_attention_headroom_blocks();
        }
        return it->second->increase_block_count_up_to(num_blocks);
    }

    /**
     * @brief Ensures each fixed-size-per-sequence cache type has enough free blocks for
     *        the sequence group. Variable-size managers are skipped.
     * @return Whether any fixed-size block pool was grown.
     */
    bool ensure_sequence_capacity(SequenceGroup::CPtr seq_group) {
        bool grew_capacity = false;
        for (auto& [type, block_mgr] : m_block_managers) {
            if (!block_mgr->is_fixed_size_per_sequence()) {
                continue;
            }

            const size_t required_blocks = block_mgr->required_blocks_count(seq_group);
            const size_t free_blocks = block_mgr->num_free_blocks();
            if (required_blocks > free_blocks) {
                grew_capacity = block_mgr->increase_block_count_up_to(
                    block_mgr->get_total_block_count() + required_blocks - free_blocks) || grew_capacity;
            }
        }
        return grew_capacity;
    }

    // -----------------------------------------------------------------------
    //  Aggregate queries
    // -----------------------------------------------------------------------

    size_t get_total_cache_size_in_bytes() const {
        size_t total = 0;
        for (const auto& [type, block_mgr] : m_block_managers) {
            total += block_mgr->get_total_block_count() * m_cache_managers.at(type)->get_block_size_in_bytes();
        }
        return total;
    }

    std::string get_device() const {
        OPENVINO_ASSERT(!m_cache_managers.empty(), "No cache types registered");
        const auto& first_cache_manager = *m_cache_managers.begin()->second;
        return first_cache_manager.get_device();
    }

    size_t get_num_cache_tensors() const {
        size_t total = 0;
        for (const auto& [type, cache_mgr] : m_cache_managers) {
            total += cache_mgr->get_num_cache_tensors();
        }
        return total;
    }

    // -----------------------------------------------------------------------
    //  Low-level accessors (for debugging / type-specific edge cases)
    // -----------------------------------------------------------------------

    const ICacheManager& get_cache_manager(CacheType type) const {
        return *m_cache_managers.at(type);
    }

    BlockManager& get_block_manager(CacheType type) {
        return *m_block_managers.at(type);
    }

    const BlockManager& get_block_manager(CacheType type) const {
        return *m_block_managers.at(type);
    }

    // -----------------------------------------------------------------------
    //  Linear attention cache helpers
    // -----------------------------------------------------------------------

    /// @return Whether a KV cache type is registered.
    bool has_kv_cache() const {
        return m_cache_managers.count(CacheType::KV_CACHE) > 0;
    }

    /// @return Whether a linear attention cache type is registered.
    bool has_linear_attention_cache() const {
        return m_cache_managers.count(CacheType::LINEAR_ATTENTION_CACHE) > 0;
    }

    /**
     * @brief Returns the linear attention block table for a sequence (first layer).
     * All linear attention layers share the same block allocation, so a single layer suffices.
     */
    const BlocksPerLayer& get_linear_attention_block_table(uint64_t seq_id) const {
        OPENVINO_ASSERT(has_linear_attention_cache(), "No linear attention cache registered");
        return m_block_managers.at(CacheType::LINEAR_ATTENTION_CACHE)->get_block_tables(seq_id)[0];
    }

    /// @return Whether a temporary LA reservation would succeed.
    bool can_reserve_linear_attention_temporary_blocks(uint64_t seq_id, size_t num_blocks) {
        if (!has_linear_attention_cache() || num_blocks == 0) {
            return false;
        }
        return m_block_managers.at(CacheType::LINEAR_ATTENTION_CACHE)->can_prepare_temporary_blocks(seq_id, num_blocks);
    }

    LinearAttentionScratchLease prepare_linear_attention_scratch(uint64_t seq_id, size_t num_blocks) {
        auto& block_manager = get_block_manager(CacheType::LINEAR_ATTENTION_CACHE);
        auto prepared = block_manager.prepare_temporary_blocks(seq_id, num_blocks);
        return LinearAttentionScratchLease{
            *this, seq_id, prepared.endpoint, prepared.generation, std::move(prepared.block_indices)};
    }

    /// Makes the KV prefix cache restore only computed blocks; every forward pass must then call mark_computed_tokens().
    void enable_computed_token_tracking() {
        const auto kv_it = m_block_managers.find(CacheType::KV_CACHE);
        if (kv_it != m_block_managers.end() && kv_it->second->is_prefix_caching_enabled()) {
            kv_it->second->enable_computed_token_tracking();
        }
    }

    /// @return The running sequence that writes the KV block that ends at @p content_length tokens of @p sequence.
    std::optional<uint64_t> get_kv_block_writer(const Sequence::Ptr& sequence, size_t content_length) {
        const auto kv_it = m_block_managers.find(CacheType::KV_CACHE);
        if (kv_it == m_block_managers.end() || !kv_it->second->is_prefix_caching_enabled()) {
            return std::nullopt;
        }
        return kv_it->second->get_block_writer(sequence, content_length);
    }

    /// @return Whether the KV prefix cache holds the computed block that ends at @p content_length tokens of @p sequence.
    bool has_computed_kv_block(const Sequence::Ptr& sequence, size_t content_length) {
        const auto kv_it = m_block_managers.find(CacheType::KV_CACHE);
        return kv_it != m_block_managers.end() && kv_it->second->is_prefix_caching_enabled() &&
               kv_it->second->has_computed_cached_block(sequence, content_length);
    }

    /// Records the KV tokens a forward pass computed, so the prefix cache restores only computed blocks.
    void mark_computed_tokens(const Sequence::Ptr& sequence, size_t processed_before, size_t processed_after) {
        const auto kv_it = m_block_managers.find(CacheType::KV_CACHE);
        if (kv_it != m_block_managers.end()) {
            kv_it->second->mark_computed_tokens(sequence, processed_before, processed_after);
        }
    }

    void publish_completed_blocks(const Sequence::Ptr& sequence,
                                  size_t processed_before,
                                  size_t processed_after) {
        OPENVINO_ASSERT(processed_after >= processed_before,
                        "Cache block publication cannot precede the scheduled forward pass");
        for (const auto& [cache_type, block_manager] : m_block_managers) {
            if (cache_type == CacheType::LINEAR_ATTENTION_CACHE || !block_manager->is_prefix_caching_enabled()) {
                continue;
            }
            block_manager->publish_completed_blocks(sequence, processed_before, processed_after);
        }
        if (m_linear_attention_checkpoints) {
            m_linear_attention_checkpoints->complete_step(sequence, processed_before, processed_after);
        } else if (has_linear_attention_cache()) {
            m_block_managers.at(CacheType::LINEAR_ATTENTION_CACHE)
                ->advance_linear_attention_live_state(sequence->get_id(), processed_after);
        }
    }

    bool linear_attention_checkpoints_need_prompt_ids() const {
        return m_linear_attention_checkpoints && m_linear_attention_checkpoints->needs_prompt_ids();
    }

    bool supports_linear_attention_verification() const {
        return !m_linear_attention_checkpoints || m_linear_attention_checkpoints->supports_verification();
    }

    bool requires_static_greedy_linear_attention_verification() const {
        return m_linear_attention_checkpoints && m_linear_attention_checkpoints->requires_static_greedy_verification();
    }

    /// Sets the tokens the chat template appends to start a reply, which mark message boundaries in prompts.
    void set_linear_attention_generation_prompt(std::vector<int64_t> generation_prompt) {
        OPENVINO_ASSERT(m_linear_attention_checkpoints, "Linear-attention message-boundary checkpoints are disabled");
        m_linear_attention_checkpoints->set_generation_prompt(std::move(generation_prompt));
    }

    /// @return The number of prompt tokens @p group schedules out of @p num_tokens so the step ends at its next
    /// linear-attention checkpoint.
    size_t limit_linear_attention_scheduled_tokens(const SequenceGroup::CPtr& group, size_t num_tokens) const {
        return m_linear_attention_checkpoints ? m_linear_attention_checkpoints->limit_scheduled_tokens(group, num_tokens)
                                              : num_tokens;
    }

    LinearAttentionCheckpointPaging make_linear_attention_step_paging(const SequenceGroup::CPtr& group,
                                                                      uint64_t seq_id,
                                                                      const BlocksPerLayer& rows,
                                                                      size_t logical_start) {
        if (m_linear_attention_checkpoints) {
            return m_linear_attention_checkpoints->make_step_paging(group, seq_id, rows, logical_start);
        }

        auto& block_manager = *m_block_managers.at(CacheType::LINEAR_ATTENTION_CACHE);
        OPENVINO_ASSERT(!block_manager.has_temporary_blocks(seq_id),
                        "Non-speculative linear-attention sequence ", seq_id, " still owns temporary rows");
        detail::assert_linear_attention_row_is_exclusive(seq_id, rows.back());
        const int32_t live_row = detail::checked_linear_attention_block_index(
            block_manager.get_latest_represented_block(seq_id, 0)->get_index(), seq_id);
        return {{live_row, live_row}};
    }

    void release_linear_attention_temporary_blocks(uint64_t seq_id) noexcept {
        if (!has_linear_attention_cache()) {
            return;
        }
        m_block_managers.at(CacheType::LINEAR_ATTENTION_CACHE)->release_temporary_blocks(seq_id);
    }

    size_t get_linear_attention_block_table_logical_start(uint64_t seq_id) const {
        OPENVINO_ASSERT(has_linear_attention_cache(), "No linear attention cache registered");
        return m_block_managers.at(CacheType::LINEAR_ATTENTION_CACHE)->get_block_table_logical_start(seq_id);
    }

    /// Samples the linear-attention pool-size high-water mark after scheduling allocations complete.
    void sample_linear_attention_pool_blocks_high_water() {
        const auto it = m_block_managers.find(CacheType::LINEAR_ATTENTION_CACHE);
        if (it == m_block_managers.end()) {
            return;
        }
        m_linear_attention_pool_blocks_high_water =
            std::max(m_linear_attention_pool_blocks_high_water, it->second->get_total_block_count());
    }

    /// @return High-water mark of total allocated LA blocks, including free blocks.
    size_t get_linear_attention_pool_blocks_high_water() const {
        return m_linear_attention_pool_blocks_high_water;
    }

    /// @return Physical block index of the latest represented LA row.
    size_t get_linear_attention_latest_row(uint64_t seq_id) const {
        OPENVINO_ASSERT(has_linear_attention_cache(), "No linear attention cache registered");
        const auto& block_manager = m_block_managers.at(CacheType::LINEAR_ATTENTION_CACHE);
        return block_manager->get_latest_represented_block(seq_id, 0)->get_index();
    }

    /// @return Whether the latest represented LA row is shared and therefore read-only.
    bool is_linear_attention_latest_row_shared(uint64_t seq_id) const {
        OPENVINO_ASSERT(has_linear_attention_cache(), "No linear attention cache registered");
        return m_block_managers.at(CacheType::LINEAR_ATTENTION_CACHE)
            ->is_latest_represented_block_shared(seq_id, 0);
    }

    /// @return Number of KV attention layers only (excluding other cache types).
    size_t get_num_kv_layers() const {
        const auto it = m_cache_managers.find(CacheType::KV_CACHE);
        return it != m_cache_managers.end() ? it->second->get_num_layers() : 0;
    }

    /**
     * @brief Whether the model requires per-layer KV block index inputs.
     *
     * Returns true when any registered cache type with shared block_indices inputs
     * has per-layer control enabled. Cache types with their own dedicated inputs
     * (e.g. LINEAR_ATTENTION_CACHE with paged_conv_ / paged_gdn. inputs) do not contribute.
     */
    bool needs_per_layer_kv_block_indices() const {
        return m_use_per_layer_kv_block_indices;
    }

    // Upper bound for the auto-derived linear-attention checkpoint multiplier.
    // Caps how coarse prefix-cache reuse can get for very large recurrent states.
    static constexpr size_t MAX_ADAPTIVE_CACHE_INTERVAL_MULTIPLIER = 256;

    // Derive the linear-attention checkpoint multiplier used when the user did not set one.
    //
    // A linear-attention checkpoint stores the full recurrent state (tens of MiB for large
    // hybrid SSM models). Checkpointing every block_size tokens (multiplier 1) makes the LA
    // state cache dwarf the KV cache and exhaust the cache budget on long prompts, which in
    // turn makes long-prompt requests unschedulable. Size the interval so one LA checkpoint
    // costs roughly one KV block (multiplier ~= la_block_bytes / kv_block_bytes), keeping
    // LA-state overhead comparable to the KV cache regardless of model. Clamp to
    // [default, MAX] so small-state models keep fine-grained prefix reuse and huge-state
    // models do not get an unbounded interval.
    static size_t adaptive_cache_interval_multiplier(size_t la_block_bytes, size_t kv_block_bytes) {
        size_t multiplier = DEFAULT_LINEAR_ATTENTION_CACHE_INTERVAL_MULTIPLIER;
        if (kv_block_bytes > 0) {
            // ceil(la_block_bytes / kv_block_bytes) computed via division + remainder to avoid
            // the intermediate-addition overflow of (la_block_bytes + kv_block_bytes - 1).
            size_t ratio = la_block_bytes / kv_block_bytes;
            if (la_block_bytes % kv_block_bytes != 0) {
                ++ratio;
            }
            multiplier = std::max(multiplier, ratio);
        }
        return std::min(multiplier, MAX_ADAPTIVE_CACHE_INTERVAL_MULTIPLIER);
    }

private:
    void assert_no_active_scratch_leases(const SequenceGroup::Ptr& sequence_group) {
        for (const auto& sequence : sequence_group->get_not_finished_sequences()) {
            const uint64_t seq_id = sequence->get_id();
            for (const auto& [type, block_manager] : m_block_managers) {
                OPENVINO_ASSERT(!block_manager->has_temporary_blocks(seq_id),
                                "Cannot preempt sequence ", seq_id, " while a cache scratch lease is active");
            }
        }
    }

    bool has_registered_types() const {
        return !m_cache_managers.empty();
    }

    bool requires_checkpoint_for_partial_preemption() const {
        return m_linear_attention_checkpoints &&
               m_linear_attention_checkpoints->requires_checkpoint_for_partial_preemption();
    }

    std::optional<size_t> plan_checkpointed_partial_preemption(SequenceGroup::Ptr victim, SequenceGroup::CPtr target) {
        const auto kv_it = m_block_managers.find(CacheType::KV_CACHE);
        return m_linear_attention_checkpoints->plan_partial_preemption(
            victim, target, kv_it == m_block_managers.end() ? nullptr : kv_it->second.get());
    }

    /**
     * @brief Trims every unfinished sequence of the victim back to the planned checkpoint.
     * @return Number of processed tokens to preempt from the victim.
     */
    size_t apply_checkpointed_partial_preemption(SequenceGroup::Ptr victim, size_t resume_position) {
        const auto kv_it = m_block_managers.find(CacheType::KV_CACHE);
        for (const auto& sequence : victim->get_not_finished_sequences()) {
            const uint64_t seq_id = sequence->get_id();
            m_linear_attention_checkpoints->rewind_to_checkpoint(seq_id, resume_position);
            if (kv_it != m_block_managers.end()) {
                auto& kv_mgr = *kv_it->second;
                kv_mgr.trim_sequence(seq_id, resume_position / kv_mgr.get_block_size() - kv_mgr.get_block_table_logical_start(seq_id));
            }
        }
        return victim->get_num_processed_tokens() - resume_position;
    }

    /**
     * @brief Detect and create KV and linear attention cache managers from the compiled model.
     *        Validates that LA-specific config fields are not set when no LA cache is present.
     *        Returns a tuple of (kv_manager, la_manager).
     */
    static std::tuple<std::unique_ptr<KVCacheManager>, std::unique_ptr<LinearAttentionCacheManager>>
    detect_cache_managers(ov::InferRequest& infer_request, const SchedulerConfig& config) {
        ov::CompiledModel compiled_model = infer_request.get_compiled_model();

        std::unique_ptr<KVCacheManager> kv_manager;
        if (KVCacheManager::has_cache_inputs(compiled_model)) {
            kv_manager = std::make_unique<KVCacheManager>(infer_request);
        }

        std::unique_ptr<LinearAttentionCacheManager> la_manager;
        if (LinearAttentionCacheManager::has_cache_inputs(compiled_model)) {
            la_manager = std::make_unique<LinearAttentionCacheManager>(infer_request);
        }

        OPENVINO_ASSERT(la_manager || config.num_linear_attention_blocks == 0,
                        "SchedulerConfig num_linear_attention_blocks can be set only for models with linear attention cache inputs");

        return {std::move(kv_manager), std::move(la_manager)};
    }

    static size_t get_linear_attention_cache_interval(const KVCacheManager* kv_manager,
                                                      const LinearAttentionCacheManager* la_manager,
                                                      const SchedulerConfig& config) {
        if (!la_manager || !config.enable_prefix_caching) {
            return 0;
        }
        OPENVINO_ASSERT(kv_manager,
                        "Prefix caching for hybrid (linear-attention) models requires the model to expose KV cache inputs, but no KV cache manager is registered");
        const size_t kv_block_size = kv_manager->get_block_size();

        size_t multiplier = 0;
        const char* multiplier_source = nullptr;
        if (config.cache_interval_multiplier.has_value()) {
            multiplier = config.cache_interval_multiplier.value();
            multiplier_source = "configured";
        } else {
            multiplier = adaptive_cache_interval_multiplier(la_manager->get_block_size_in_bytes(),
                                                            kv_manager->get_block_size_in_bytes());
            multiplier_source = "auto";
        }

        OPENVINO_ASSERT(multiplier == 0 ||
                            kv_block_size <= std::numeric_limits<std::size_t>::max() / multiplier,
                        "Linear-attention cache_interval_multiplier is too large for KV cache block size. multiplier: ",
                        multiplier, ", kv_block_size: ", kv_block_size);
        const size_t cache_interval = kv_block_size * multiplier;
        GENAI_INFO("Linear-attention prefix cache checkpoint interval: %zu tokens "
                   "(cache_interval_multiplier=%zu, %s; LA checkpoint size=%zu bytes; KV block size=%zu bytes)",
                   cache_interval,
                   multiplier,
                   multiplier_source,
                   la_manager->get_block_size_in_bytes(),
                   kv_manager->get_block_size_in_bytes());
        return cache_interval;
    }

    /**
     * @brief Compute the number of KV and LA blocks to allocate, honouring the memory budget
     *        expressed either as cache_size (GiB) or explicit block counts in config.
     *        Each KV block also pays for the hidden states of its tokens, because the
     *        HiddenStateCache holds as many tokens as the KV cache.
     *        Returns a tuple of (num_kv_blocks, num_la_blocks).
     */
    static std::tuple<size_t, size_t>
    normalize_block_counts(const KVCacheManager* kv_manager,
                          const LinearAttentionCacheManager* la_manager,
                          const SchedulerConfig& config,
                          size_t cache_interval,
                          size_t total_available_memory,
                          size_t hidden_state_bytes_per_token) {
        const size_t kv_block_size = kv_manager ? kv_manager->get_block_size() : 0;
        const size_t kv_block_budget_bytes =
            kv_manager ? kv_manager->get_block_size_in_bytes() + kv_block_size * hidden_state_bytes_per_token : 0;
        const size_t la_block_size_in_bytes = la_manager ? la_manager->get_block_size_in_bytes() : 0;

        size_t normalized_num_kv_blocks = config.num_kv_blocks;
        size_t normalized_num_la_blocks = config.num_linear_attention_blocks;

        if (la_manager && !config.enable_prefix_caching && normalized_num_la_blocks == 0 &&
            (normalized_num_kv_blocks > 0 || config.cache_size > 0)) {
            normalized_num_la_blocks = config.max_num_batched_tokens == std::numeric_limits<size_t>::max()
                                           ? 1
                                           : config.max_num_seqs;
        }

        if (config.cache_size > 0 && normalized_num_kv_blocks == 0) {
            const size_t budget_in_bytes = config.cache_size * 1024ULL * 1024ULL * 1024ULL;
            OPENVINO_ASSERT(budget_in_bytes <= total_available_memory,
                            "Requested cache size is larger than available memory size on the system.");

            if (la_manager && (!config.enable_prefix_caching || config.num_linear_attention_blocks > 0)) {
                const size_t reserved_la_bytes = normalized_num_la_blocks * la_block_size_in_bytes;
                OPENVINO_ASSERT(reserved_la_bytes <= budget_in_bytes,
                                "Requested linear attention cache allocation exceeds the configured cache size.");
                if (kv_manager) {
                    normalized_num_kv_blocks = (budget_in_bytes - reserved_la_bytes) / kv_block_budget_bytes;
                }
            } else {
                std::vector<GroupCost> groups;
                if (kv_manager) {
                    groups.push_back({kv_block_budget_bytes, kv_block_size});
                }
                if (la_manager && config.enable_prefix_caching) {
                    groups.push_back({la_block_size_in_bytes, cache_interval});
                }
                const size_t low = groups.empty() ? 0 : max_tokens_within_budget(groups, budget_in_bytes);

                if (kv_manager) {
                    normalized_num_kv_blocks = (low + kv_block_size - 1) / kv_block_size;
                }
                if (la_manager) {
                    normalized_num_la_blocks = (low + cache_interval - 1) / cache_interval;
                }
            }
        } else if (normalized_num_kv_blocks > 0) {
            if (la_manager && config.enable_prefix_caching && normalized_num_la_blocks == 0) {
                const size_t token_target = normalized_num_kv_blocks * kv_block_size;
                normalized_num_la_blocks = (token_target + cache_interval - 1) / cache_interval;
            }

            size_t total_requested_bytes = 0;
            if (kv_manager) {
                total_requested_bytes += normalized_num_kv_blocks * kv_block_budget_bytes;
            }
            if (la_manager) {
                total_requested_bytes += normalized_num_la_blocks * la_block_size_in_bytes;
            }
            OPENVINO_ASSERT(total_requested_bytes <= total_available_memory,
                            "Requested cache blocks require more memory than available on the system.");
        }

        return {normalized_num_kv_blocks, normalized_num_la_blocks};
    }

    /**
     * @brief Create a BlockManager for KV cache and register it with this orchestrator.
     */
    void register_kv_cache(std::unique_ptr<KVCacheManager> kv_manager,
                           const SchedulerConfig& config) {
        const bool per_layer_control = config.use_cache_eviction;
        const size_t num_block_table_layers = per_layer_control ? kv_manager->get_num_layers() : 1;
        auto block_manager = std::make_unique<BlockManager>(
            config.num_kv_blocks,
            config.enable_prefix_caching,
            kv_manager->get_block_size(),
            num_block_table_layers);

        register_cache_type(CacheType::KV_CACHE, std::move(kv_manager), std::move(block_manager),
                            per_layer_control);
    }

    /**
     * @brief Create a BlockManager for linear attention cache and register it with this orchestrator.
     *
     * @param max_la_blocks Physical pool ceiling, or 0 for dynamic sizing without a ceiling.
     */
    void register_linear_attention_cache(std::unique_ptr<LinearAttentionCacheManager> la_manager,
                                         const SchedulerConfig& config,
                                         size_t cache_interval,
                                         size_t max_la_blocks) {
        std::unique_ptr<BlockManager> la_block_manager;
        const bool message_boundary = config.enable_prefix_caching &&
            config.linear_attention_checkpoint_mode == LinearAttentionCheckpointMode::MESSAGE_BOUNDARY;
        if (config.enable_prefix_caching && !message_boundary) {
            OPENVINO_ASSERT(cache_interval > 0,
                            "Internal error: linear attention cache interval must be greater than 0 when prefix caching is enabled");
            la_block_manager = std::make_unique<BlockManager>(
                config.num_linear_attention_blocks,
                true,
                cache_interval,
                1,
                0,
                true,
                max_la_blocks);
        } else {
            // One committed row per sequence; saved message checkpoints or speculative scratch are outside it.
            la_block_manager = std::make_unique<BlockManager>(
                config.num_linear_attention_blocks,
                false,
                1,
                1,
                /*fixed_blocks_per_sequence=*/1,
                /*restore_latest_prefix_block_only=*/false,
                max_la_blocks);
        }

        // Linear-attention state tensors are per physical layer/group, but share one logical block table.
        register_cache_type(CacheType::LINEAR_ATTENTION_CACHE, std::move(la_manager), std::move(la_block_manager));
        if (message_boundary) {
            const auto kv_it = m_block_managers.find(CacheType::KV_CACHE);
            OPENVINO_ASSERT(kv_it != m_block_managers.end(),
                            "Linear-attention message-boundary checkpoints require a KV cache");
            m_linear_attention_checkpoints = std::make_unique<MessageBoundaryCheckpointStrategy>(
                *m_block_managers.at(CacheType::LINEAR_ATTENTION_CACHE),
                kv_it->second->get_block_size(),
                config.num_linear_attention_blocks);
            GENAI_INFO("Linear-attention prefix cache saves states at message boundaries, up to %zu states",
                       config.num_linear_attention_blocks);
        }
    }

    std::map<CacheType, std::unique_ptr<ICacheManager>> m_cache_managers;
    std::map<CacheType, std::unique_ptr<BlockManager>> m_block_managers;
    // Destroy the strategy before the block managers it uses.
    std::unique_ptr<ILinearAttentionCheckpointStrategy> m_linear_attention_checkpoints;
    std::recursive_mutex* m_execution_mutex = nullptr;
    // Threads waiting in lock_execution().
    mutable std::atomic<size_t> m_execution_waiters{0};
    // Declared after the block managers and the checkpoint strategy so that it is destroyed first and can detach its
    // observers from them.
    std::unique_ptr<CacheOffloadCoordinator> m_offload = std::make_unique<CacheOffloadCoordinator>();
    bool m_use_per_layer_kv_block_indices = false;
    std::map<CacheType, std::set<size_t>> m_pending_zero_blocks;

    // Linear-attention pool footprint high-water mark.
    size_t m_linear_attention_pool_blocks_high_water = 0;

    void queue_linear_attention_initial_state_zero(CacheType type,
                                                   BlockManager& block_mgr,
                                                   SequenceGroup::CPtr seq_group) {
        if (type != CacheType::LINEAR_ATTENTION_CACHE || seq_group->get_num_processed_tokens() != 0) {
            return;
        }

        auto& pending_blocks = m_pending_zero_blocks[type];
        for (const auto& sequence : seq_group->get_running_sequences()) {
            if (!block_mgr.has_block_table(sequence->get_id())) {
                continue;
            }
            const auto& block_tables = block_mgr.get_block_tables(sequence->get_id());
            if (block_tables.empty() || block_tables[0].empty()) {
                continue;
            }
            pending_blocks.insert(block_tables[0].front()->get_index());
        }
    }
};

}  // namespace ov::genai

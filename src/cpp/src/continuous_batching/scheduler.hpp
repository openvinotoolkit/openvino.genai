
// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <utility>
#include <variant>
#include <vector>

#include "openvino/runtime/intel_gpu/properties.hpp"
#include "openvino/genai/scheduler_config.hpp"
#include "continuous_batching/cache/cache_orchestrator.hpp"
#include "sequence_group.hpp"
#include "continuous_batching/sparse_attention.hpp"
#include "utils.hpp"
#include "continuous_batching/cache/cache_eviction.hpp"
#include "continuous_batching/in_flight_prefix_sharing.hpp"
#include "continuous_batching/preempted_request_restorer.hpp"
#include "continuous_batching/priority_scheduling_policy.hpp"

namespace ov::genai {
namespace detail {
enum class LinearAttentionPagingHistory {
    LIVE_ONLY,
    PREFIX_CHECKPOINTS,
};

enum class LinearAttentionPagingStep {
    PREFILL,
    DECODE,
    VERIFY,
};

class LinearAttentionPagingMode {
public:
    LinearAttentionPagingMode(LinearAttentionPagingHistory history, LinearAttentionPagingStep step)
        : m_history(history),
          m_step(step) {}

    LinearAttentionPagingHistory history() const {
        return m_history;
    }

    LinearAttentionPagingStep step() const {
        return m_step;
    }

private:
    LinearAttentionPagingHistory m_history;
    LinearAttentionPagingStep m_step;
};
}  // namespace detail

// Keep this internal scheduler distinct from the public image-generation
// ov::genai::Scheduler. Defining both classes under the same qualified name
// violates the one-definition rule when the complete library is linked.
class ContinuousBatchingScheduler {
public:
    // Stable data that doesn't change across scheduling calls
    struct KVPagedAttentionGlobalData {
        KVPagedAttentionGlobalData() = default;

        explicit KVPagedAttentionGlobalData(const SchedulerConfig& config) :
            apply_sparse_attention_mask(config.use_sparse_attention && config.sparse_attention_config.mode == SparseAttentionMode::TRISHAPE),
            xattention_block_size(config.sparse_attention_config.xattention_block_size),
            xattention_stride(config.sparse_attention_config.xattention_stride),
            adaptive_rkv_start_size(config.cache_eviction_config.get_start_size()) {
        }

        bool apply_sparse_attention_mask = false;
        size_t xattention_block_size = 0;
        size_t xattention_stride = 0;
        size_t adaptive_rkv_start_size = 0;
    };

private:
    bool m_can_use_partial_preemption;

    SchedulerConfig m_config;
    std::shared_ptr<const KVPagedAttentionGlobalData> m_kv_paged_attention_global_data;
    std::shared_ptr<CacheOrchestrator> m_cache_orchestrator;
    friend class CacheStateDumper;

    bool m_dynamic_memory_allocation = false;
    // Dynamic KV-cache allocation params
    size_t m_kv_blocks_initial_multiplier = 2;
    const float m_cache_growth_num_tokens = 256; // Number of tokens by which KV-cache is increased

    size_t m_snapkv_window_size = 1;
    bool m_is_validation_mode_enabled = true;
    // Decides the class order, token budget and victims; see SchedulingPolicy.
    std::unique_ptr<SchedulingPolicy> m_policy;
    // Set when priority scheduling and prefix caching are enabled.
    std::optional<PreemptedRequestRestorer> m_preempted_request_restorer;
    // Set when SchedulerConfig::share_in_flight_prefix is enabled.
    std::optional<InFlightPrefixSharing> m_in_flight_prefix_sharing;
    std::map<uint64_t, size_t> m_expected_num_scheduled_tokens;

    // One part of a schedule() call: the phase functions schedule only the requests of the class.
    struct SchedulingPass {
        RequestClass request_class;
        size_t token_budget;
    };

    class LinearAttentionReservationTransaction {
    public:
        struct GroupReservation {
            std::vector<uint64_t> sequence_ids;
        };

        explicit LinearAttentionReservationTransaction(CacheOrchestrator& cache_orchestrator)
            : m_cache_orchestrator(cache_orchestrator) {}

        LinearAttentionReservationTransaction(const LinearAttentionReservationTransaction&) = delete;
        LinearAttentionReservationTransaction& operator=(const LinearAttentionReservationTransaction&) = delete;

        ~LinearAttentionReservationTransaction() {
            if (m_armed) {
                release_all();
            }
        }

        std::optional<GroupReservation> try_reserve_group(SequenceGroup::CPtr sequence_group,
                                                          size_t num_blocks) {
            GroupReservation group_reservation;
            try {
                for (const auto& sequence : sequence_group->get_running_sequences()) {
                    const uint64_t seq_id = sequence->get_id();
                    if (!m_cache_orchestrator.can_reserve_linear_attention_temporary_blocks(seq_id, num_blocks)) {
                        release_group(group_reservation);
                        return std::nullopt;
                    }

                    OPENVINO_ASSERT(m_reservations.count(seq_id) == 0,
                                    "Linear-attention temporary rows are already owned by this scheduling pass for "
                                    "sequence ",
                                    seq_id);
                    group_reservation.sequence_ids.push_back(seq_id);
                    auto [reservation_it, inserted] =
                        m_reservations.emplace(seq_id, nullptr);
                    OPENVINO_ASSERT(inserted);
                    reservation_it->second = std::make_unique<CacheOrchestrator::LinearAttentionScratchLease>(
                        m_cache_orchestrator.prepare_linear_attention_scratch(seq_id, num_blocks));
                }
            } catch (...) {
                release_group(group_reservation);
                throw;
            }
            return group_reservation;
        }

        void release_group(const GroupReservation& group_reservation) {
            for (uint64_t seq_id : group_reservation.sequence_ids) {
                release(seq_id);
            }
        }

        const std::vector<int>& get(uint64_t seq_id) const {
            const auto reservation_it = m_reservations.find(seq_id);
            OPENVINO_ASSERT(reservation_it != m_reservations.end(),
                            "No linear-attention temporary-row reservation for speculative sequence ",
                            seq_id);
            return reservation_it->second->block_indices();
        }

        std::map<uint64_t, std::unique_ptr<CacheOrchestrator::LinearAttentionScratchLease>> take() {
            m_armed = false;
            return std::move(m_reservations);
        }

    private:
        void release(uint64_t seq_id) {
            const auto reservation_it = m_reservations.find(seq_id);
            if (reservation_it == m_reservations.end()) {
                return;
            }
            m_reservations.erase(reservation_it);
        }

        void release_all() {
            while (!m_reservations.empty()) {
                release(m_reservations.begin()->first);
            }
        }

        CacheOrchestrator& m_cache_orchestrator;
        std::map<uint64_t, std::unique_ptr<CacheOrchestrator::LinearAttentionScratchLease>> m_reservations;
        bool m_armed = true;
    };

public:
    struct Output {
        struct KVPagedAttentionData {
            std::vector<BlocksPerLayer> block_tables;
            size_t num_processed_tokens_before = 0;
            size_t score_aggregation_window = 0;
            bool has_score_aggregation_window = false;
            std::set<size_t> sparse_attention_skipped_logical_blocks;
            float xattention_threshold = 0.0f;
            size_t adaptive_rkv_evictable_size = 0;
            bool has_adaptive_rkv_evictable_size = false;
            std::vector<std::vector<size_t>> adaptive_rkv_diversity_block_sets;
        };

        struct LinearAttentionPagingData {
            std::vector<int32_t> block_indices;
            int32_t past_length = 0;
            int32_t cache_interval = 0;
            bool is_speculative = false;
            size_t num_processed_tokens_before = 0;
        };

        // IDs of scheduled groups
        std::vector<uint64_t> m_scheduled_sequence_groups_ids;
        std::map<uint64_t, KVPagedAttentionData> m_kv_paged_attention_data;
        std::map<uint64_t, LinearAttentionPagingData> m_linear_attention_paging_data;
        std::map<uint64_t, std::unique_ptr<CacheOrchestrator::LinearAttentionScratchLease>>
            m_linear_attention_scratch_leases;
        std::shared_ptr<const KVPagedAttentionGlobalData> m_kv_paged_attention_global_data;

        // total number of scheduled tokens
        size_t m_total_num_scheduled_tokens = 0;
        // dedicated prompt phase
        bool is_prompt = false;
        // requests of the class scheduled first; the pipeline fails them when a step schedules no token
        RequestClass m_first_class;
        // maximum cache usage across registered cache types
        float m_cache_usage = 0.0;
        // total allocated cache size in bytes across registered cache types
        size_t m_cache_size_in_bytes = 0;

        void set_kv_block_tables(uint64_t seq_id,
                                 const std::vector<BlocksPerLayer>& block_tables,
                                 size_t num_processed_tokens_before = 0) {
            KVPagedAttentionData& kv_data = m_kv_paged_attention_data[seq_id];
            kv_data.block_tables = block_tables;
            kv_data.num_processed_tokens_before = num_processed_tokens_before;
        }

        void set_score_aggregation_window(uint64_t seq_id, size_t score_aggregation_window) {
            KVPagedAttentionData& kv_data = m_kv_paged_attention_data[seq_id];
            kv_data.score_aggregation_window = score_aggregation_window;
            kv_data.has_score_aggregation_window = true;
        }

        void set_kv_paged_attention_global_data(const std::shared_ptr<const KVPagedAttentionGlobalData>& global_data) {
            m_kv_paged_attention_global_data = global_data;
        }

        void set_sparse_attention_skipped_logical_blocks(uint64_t seq_id, const std::set<size_t>& skipped_logical_blocks) {
            KVPagedAttentionData& kv_data = m_kv_paged_attention_data[seq_id];
            kv_data.sparse_attention_skipped_logical_blocks = skipped_logical_blocks;
        }

        void set_xattention_threshold(uint64_t seq_id, float threshold) {
            m_kv_paged_attention_data[seq_id].xattention_threshold = threshold;
        }

        void set_adaptive_rkv_evictable_size(uint64_t seq_id, size_t evictable_size) {
            KVPagedAttentionData& kv_data = m_kv_paged_attention_data[seq_id];
            kv_data.adaptive_rkv_evictable_size = evictable_size;
            kv_data.has_adaptive_rkv_evictable_size = evictable_size > 0;
        }

        void set_linear_attention_paging_data(uint64_t seq_id, LinearAttentionPagingData&& paging_data) {
            m_linear_attention_paging_data[seq_id] = std::move(paging_data);
        }

        const std::vector<BlocksPerLayer>& get_kv_block_tables(uint64_t seq_id) const {
            return get_kv_paged_attention_data(seq_id).block_tables;
        }

        const KVPagedAttentionData& get_kv_paged_attention_data(uint64_t seq_id) const {
            auto it = m_kv_paged_attention_data.find(seq_id);
            OPENVINO_ASSERT(it != m_kv_paged_attention_data.end(),
                            "KV paged attention data was not scheduled for sequence ", seq_id);
            return it->second;
        }

        const KVPagedAttentionGlobalData& get_kv_paged_attention_global_data() const {
            static const KVPagedAttentionGlobalData default_global_data;
            return m_kv_paged_attention_global_data != nullptr ? *m_kv_paged_attention_global_data : default_global_data;
        }

        bool has_score_aggregation_window(uint64_t seq_id) const {
            auto it = m_kv_paged_attention_data.find(seq_id);
            return it != m_kv_paged_attention_data.end() && it->second.has_score_aggregation_window;
        }

        size_t get_score_aggregation_window(uint64_t seq_id) const {
            const KVPagedAttentionData& kv_data = get_kv_paged_attention_data(seq_id);
            OPENVINO_ASSERT(kv_data.has_score_aggregation_window, "Score aggregation window was not scheduled for sequence ", seq_id);
            return kv_data.score_aggregation_window;
        }

        const std::set<size_t>& get_sparse_attention_skipped_logical_blocks(uint64_t seq_id) const {
            return get_kv_paged_attention_data(seq_id).sparse_attention_skipped_logical_blocks;
        }

        float get_xattention_threshold(uint64_t seq_id) const {
            auto it = m_kv_paged_attention_data.find(seq_id);
            return it == m_kv_paged_attention_data.end() ? 0.0f : it->second.xattention_threshold;
        }

        size_t get_adaptive_rkv_evictable_size(uint64_t seq_id) const {
            auto it = m_kv_paged_attention_data.find(seq_id);
            return it == m_kv_paged_attention_data.end() ? 0 : it->second.adaptive_rkv_evictable_size;
        }

        bool has_adaptive_rkv_evictable_size(uint64_t seq_id) const {
            auto it = m_kv_paged_attention_data.find(seq_id);
            return it != m_kv_paged_attention_data.end() && it->second.has_adaptive_rkv_evictable_size;
        }

        const std::vector<std::vector<size_t>>& get_adaptive_rkv_diversity_block_sets(uint64_t seq_id) const {
            return get_kv_paged_attention_data(seq_id).adaptive_rkv_diversity_block_sets;
        }

        bool has_linear_attention_paging_data() const {
            return !m_linear_attention_paging_data.empty();
        }

        bool has_linear_attention_paging_data(uint64_t seq_id) const {
            return m_linear_attention_paging_data.find(seq_id) != m_linear_attention_paging_data.end();
        }

        const LinearAttentionPagingData& get_linear_attention_paging_data(uint64_t seq_id) const {
            auto it = m_linear_attention_paging_data.find(seq_id);
            OPENVINO_ASSERT(it != m_linear_attention_paging_data.end(),
                            "Linear attention paging data was not scheduled for sequence ", seq_id);
            return it->second;
        }
    };

    ContinuousBatchingScheduler(std::shared_ptr<CacheOrchestrator> cache_orchestrator, const SchedulerConfig & config = {}, bool can_use_partial_preemption = true, size_t snapkv_window_size = 1, bool is_validation_mode_enabled = true) :
        m_can_use_partial_preemption(can_use_partial_preemption),
        m_config(config),
        m_kv_paged_attention_global_data(std::make_shared<const KVPagedAttentionGlobalData>(config)),
        m_cache_orchestrator(std::move(cache_orchestrator)),
        m_snapkv_window_size(snapkv_window_size),
        m_is_validation_mode_enabled(is_validation_mode_enabled),
        m_policy(create_scheduling_policy(config)) {
        if (config.priority_scheduling_config && config.enable_prefix_caching) {
            m_preempted_request_restorer.emplace();
        }
        if (config.share_in_flight_prefix) {
            m_in_flight_prefix_sharing.emplace();
        }
    }

    void release() {
        m_cache_orchestrator.reset();
    }

    Output schedule(std::vector<SequenceGroup::Ptr>& sequence_groups) {
        _validate_linear_attention_paging_modes(sequence_groups);

        LinearAttentionReservationTransaction linear_attention_reservations(*m_cache_orchestrator);
        Output scheduler_output;
        scheduler_output.set_kv_paged_attention_global_data(m_kv_paged_attention_global_data);
        // map of src -> dst blocks copies per cache type
        std::map<CacheType, std::map<size_t, std::list<size_t>>> typed_block_copy_map;

        // free some blocks taken by non-confirmed candidates in SD / prompt look-up
        clean_empty_blocks(sequence_groups);

        if (!m_cache_orchestrator->has_token_capacity()) {
            _initialize_cache(sequence_groups);
        } else if (m_dynamic_memory_allocation) {
            // Cache already initialized and growing dynamically: make sure a newly-arrived prompt
            // has its capacity (on top of running sequences) reserved in one reallocation rather
            // than growing in small chunks across the prefill.
            _reserve_dynamic_capacity_for_active_sequences(sequence_groups);
        }

        if (m_in_flight_prefix_sharing) {
            m_in_flight_prefix_sharing->update(sequence_groups, *m_cache_orchestrator);
            m_policy->set_in_flight_prefix_waits(sequence_groups,
                                                 m_in_flight_prefix_sharing->get_in_flight_prefix_waits());
        }

        // One class snapshot for the whole call: the step budget is filled class by class.
        const std::vector<RequestClass> request_classes = m_policy->get_classes(sequence_groups);
        scheduler_output.m_first_class = request_classes.front();

        if (m_config.dynamic_split_fuse) {
            // deepspeed-mii case
            // generation phase is always scheduled first within a class
            SchedulingPass pass{RequestClass{}, m_config.max_num_batched_tokens};
            for (const RequestClass& request_class : request_classes) {
                pass.request_class = request_class;
                if (m_preempted_request_restorer) {
                    for (const SequenceGroup::Ptr& sequence_group : sequence_groups) {
                        if (request_class.contains(sequence_group) && !sequence_group->has_finished()) {
                            m_preempted_request_restorer->restore(sequence_group, *m_cache_orchestrator);
                        }
                    }
                }
                _schedule_generate_phase_dynamic_split_fuse(
                    sequence_groups, scheduler_output, typed_block_copy_map, linear_attention_reservations, pass);
                // some tokens from generation prompt are also scheduled
                _schedule_prompt_phase_dynamic_split_fuse(
                    sequence_groups, scheduler_output, typed_block_copy_map, linear_attention_reservations, pass);
                if (&request_class == &request_classes.front()) {
                    pass.token_budget = m_policy->get_step_token_budget(scheduler_output.m_total_num_scheduled_tokens,
                                                                        m_config.max_num_batched_tokens);
                }
                if (scheduler_output.m_total_num_scheduled_tokens >= pass.token_budget)
                    break;
            }
        } else {
            // vLLM case
            // schedule prompt phase using whole prompt's input_ids
            for (const RequestClass& request_class : request_classes) {
                _schedule_prompt_phase_vllm(
                    sequence_groups, scheduler_output, typed_block_copy_map, linear_attention_reservations, request_class);
            }

            if (!scheduler_output.is_prompt) {
                // prompt sequences are not scheduler => scheduler generation phase by dynamic_split_fuse implementation
                for (const RequestClass& request_class : request_classes) {
                    _schedule_generate_phase_dynamic_split_fuse(
                        sequence_groups, scheduler_output, typed_block_copy_map, linear_attention_reservations,
                        SchedulingPass{request_class, m_config.max_num_batched_tokens});
                }
            }
        }
        // The sampler reads logits in sequence group order, so the model inputs must follow that order
        // even when classes were scheduled out of it.
        if (request_classes.size() > 1) {
            std::sort(scheduler_output.m_scheduled_sequence_groups_ids.begin(),
                      scheduler_output.m_scheduled_sequence_groups_ids.end());
        }

        m_cache_orchestrator->allocate_cache_if_needed();
        _clear_waiting_sequences(sequence_groups);
        scheduler_output.m_cache_usage = m_cache_orchestrator->get_used_percentage();
        scheduler_output.m_cache_size_in_bytes = m_cache_orchestrator->get_total_cache_size_in_bytes();
        // Sample after all scheduling allocations are complete.
        m_cache_orchestrator->sample_linear_attention_pool_blocks_high_water();

        m_cache_orchestrator->copy_blocks(typed_block_copy_map);
        scheduler_output.m_linear_attention_scratch_leases = linear_attention_reservations.take();
        return scheduler_output;
    }

    /// @return Whether @p sequence_group waits for another request's in-flight prefix in the last schedule() call
    /// (SchedulerConfig::share_in_flight_prefix).
    bool waits_for_in_flight_prefix(const SequenceGroup::CPtr& sequence_group) const {
        return m_in_flight_prefix_sharing && m_in_flight_prefix_sharing->is_waiting(sequence_group);
    }

    /**
     * Some requests can contain empty blocks after prompt look-up or speculative decoding
     * when candidates are not confirmed by main model and we need to free blocks, taken by these candidates
     */
    void clean_empty_blocks(std::vector<SequenceGroup::Ptr>& seq_groups) {
        for (const auto& seq_group : seq_groups)
            m_cache_orchestrator->free_empty_physical_blocks(seq_group);
    }

    BlockManager::PreparedTailReleases prepare_kv_tail_releases(
        const std::vector<BlockManager::TailReleaseTarget>& targets) {
        return m_cache_orchestrator->prepare_kv_tail_releases(targets);
    }

    const std::vector<BlocksPerLayer>& get_kv_block_tables(const Sequence& seq) const {
        return m_cache_orchestrator->get_kv_block_tables(seq.get_id());
    }

    size_t get_block_size(CacheType type) const {
        return m_cache_orchestrator->get_block_size(type);
    }

    bool has_linear_attention_cache() const {
        return m_cache_orchestrator->has_linear_attention_cache();
    }

    size_t get_linear_attention_latest_row(uint64_t seq_id) const {
        return m_cache_orchestrator->get_linear_attention_latest_row(seq_id);
    }

    size_t get_linear_attention_pool_blocks_high_water() const {
        return m_cache_orchestrator->get_linear_attention_pool_blocks_high_water();
    }

    /// @brief Grows the fixed-size linear-attention pool so it holds at least @p num_blocks blocks.
    /// @return Whether the pool was grown.
    bool ensure_linear_attention_pool_blocks(size_t num_blocks) {
        return m_cache_orchestrator->ensure_linear_attention_pool_blocks(num_blocks);
    }

    /// @brief Validates that a stated pool ceiling can hold all committed rows and one scratch window.
    /// @param num_live_sequences All live sequences, including non-verifying ones. Do not clamp this
    ///        to max_num_seqs; dynamic_split_fuse does not enforce that limit.
    /// @param window_rows Rows one verification window borrows, 1 + num_assistant_tokens.
    void check_linear_attention_borrow_pool_floor(size_t num_live_sequences, size_t window_rows) {
        if (!m_cache_orchestrator->has_linear_attention_cache()) {
            return;
        }
        if (num_live_sequences == 0 || window_rows == 0) {
            return;
        }
        const auto& la_block_manager = m_cache_orchestrator->get_block_manager(CacheType::LINEAR_ATTENTION_CACHE);
        const size_t ceiling_rows = la_block_manager.get_max_total_block_count();
        if (ceiling_rows == 0) {
            return;
        }
        const size_t prefix_headroom_rows = m_config.enable_prefix_caching ? 1 : 0;
        const size_t required_rows = num_live_sequences + window_rows + prefix_headroom_rows;
        OPENVINO_ASSERT(ceiling_rows >= required_rows,
                        "The borrowed speculative linear-attention window needs ", num_live_sequences,
                        " committed recurrent-state rows (one per concurrently live sequence) plus ", window_rows,
                        " borrowed scratch rows (1 + num_assistant_tokens) plus ", prefix_headroom_rows,
                        " prefix continuation headroom rows coexisting in the shared pool, i.e. ",
                        required_rows, " rows, but num_linear_attention_blocks caps the whole pool at ",
                        ceiling_rows, " rows, so admission alone would fill it and every verification window "
                        "would be deferred forever and its request dropped out of memory; raise "
                        "num_linear_attention_blocks to at least ", required_rows,
                        ", or submit at most ", ceiling_rows > window_rows ? ceiling_rows - window_rows : 0,
                        " concurrent requests, or lower num_assistant_tokens to at most ",
                        ceiling_rows > num_live_sequences + 1 ? ceiling_rows - num_live_sequences - 1 : 0, ".");
    }

    // Physical KV block indices (first layer) held by the unfinished sequences of a group.
    std::set<size_t> get_kv_block_indices(const SequenceGroup::Ptr& seq_group) {
        std::set<size_t> indices;
        BlockManager& kv_block_manager = m_cache_orchestrator->get_block_manager(CacheType::KV_CACHE);
        for (const auto& sequence : seq_group->get_not_finished_sequences()) {
            if (kv_block_manager.has_block_table(sequence->get_id())) {
                for (const auto& block : kv_block_manager.get_block_tables(sequence->get_id()).front()) {
                    indices.insert(block->get_index());
                }
            }
        }
        return indices;
    }

    size_t get_num_used_kv_blocks() const {
        return m_cache_orchestrator->get_block_manager(CacheType::KV_CACHE).get_num_blocks_in_use();
    }

    size_t get_total_kv_blocks() const {
        return m_cache_orchestrator->get_block_manager(CacheType::KV_CACHE).get_total_block_count();
    }

    /// @return KV blocks in the prefix cache that no request uses, by retention priority
    /// (GenerationConfig::cache_retention).
    std::map<int64_t, size_t> get_cached_kv_blocks_by_retention_priority() const {
        const BlockManager& kv_block_manager = m_cache_orchestrator->get_block_manager(CacheType::KV_CACHE);
        return kv_block_manager.get_cached_block_counts_by_retention_priority();
    }

    size_t get_num_kv_logical_blocks(SequenceGroup::CPtr seq_group) const {
        return m_cache_orchestrator->get_num_kv_logical_blocks(seq_group);
    }

    const std::vector<BlocksPerLayer>& get_kv_block_tables(size_t seq_id) const {
        return m_cache_orchestrator->get_kv_block_tables(seq_id);
    }

    const bool has_block_table(uint64_t seq_id) {
        return m_cache_orchestrator->has_block_table(seq_id);
    }

    void free_sequence(uint64_t seq_id, const std::optional<CacheRetentionConfig>& retention = std::nullopt) {
        m_cache_orchestrator->free_sequence(seq_id, retention);
    }

    void fork_sequence(uint64_t parent_id, uint64_t child_id) {
        m_cache_orchestrator->fork_sequence(parent_id, child_id);
    }

    void restore_cached_blocks(const SequenceGroup::Ptr& sequence_group,
                               size_t max_processed_tokens = std::numeric_limits<size_t>::max()) {
        m_cache_orchestrator->restore_cached_blocks(sequence_group, max_processed_tokens);
    }

    const SchedulerConfig& get_config() const {
        return m_config;
    }

    void mark_computed_tokens(const Sequence::Ptr& sequence, size_t processed_before, size_t processed_after) {
        m_cache_orchestrator->mark_computed_tokens(sequence, processed_before, processed_after);
    }

    void publish_completed_blocks(const Sequence::Ptr& sequence,
                                  size_t processed_before,
                                  size_t processed_after) {
        m_cache_orchestrator->publish_completed_blocks(sequence, processed_before, processed_after);
    }

    void release_linear_attention_checkpoints(uint64_t seq_id) {
        m_cache_orchestrator->release_linear_attention_temporary_blocks(seq_id);
    }

    /// @return Whether the LA pool can lend @p num_blocks scratch rows to @p seq_id.
    bool can_reserve_linear_attention_checkpoints(uint64_t seq_id, size_t num_blocks) {
        return m_cache_orchestrator->can_reserve_linear_attention_temporary_blocks(seq_id, num_blocks);
    }

    void free_blocks_from_sequence(size_t seq_id, const std::vector<std::set<size_t>>& per_layer_logical_block_indices_to_free, CacheType cache_type) {
        m_cache_orchestrator->free_blocks_from_sequence(seq_id, per_layer_logical_block_indices_to_free, cache_type);
    }

    void clear_cache() {
        OPENVINO_ASSERT(m_config.enable_prefix_caching == false, "Cache should not be cleared if prefix caching is enabled.");
        m_cache_orchestrator->clear();
    }

    void set_expected_num_scheduled_tokens(uint64_t request_id, size_t num_tokens) {
        m_expected_num_scheduled_tokens[request_id] = num_tokens;
    }

    size_t get_expected_num_scheduled_tokens(uint64_t request_id) const {
        auto it = m_expected_num_scheduled_tokens.find(request_id);
        if (it != m_expected_num_scheduled_tokens.end()) {
            return it->second;
        }
        return 0;
    }

    void clear_expected_num_scheduled_tokens(uint64_t request_id) {
        m_expected_num_scheduled_tokens.erase(request_id);
    }

private:
    static size_t _num_running_sequence_groups(const std::vector<SequenceGroup::Ptr>& sequence_groups) {
        size_t num_running = 0;
        for (const SequenceGroup::CPtr& seq_group : sequence_groups) {
            if (seq_group->can_generate_tokens())
                ++num_running;
        }

        return num_running;
    }


    void _preempt_fully(const SequenceGroup::Ptr& victim) {
        const size_t processed_tokens = victim->get_num_processed_tokens();
        const bool was_evicted_from = (victim->get_num_evicted_tokens() != 0);
        for (const auto& sequence : victim->get_not_finished_sequences()) {
            free_sequence(sequence->get_id());
        }
        victim->preempt_tokens(processed_tokens);
        if (was_evicted_from) {
            victim->reset_eviction_token_count();
        } else if (m_preempted_request_restorer) {
            m_preempted_request_restorer->on_full_preemption(victim, processed_tokens);
        }
    }

    bool _preempt_by_recompute(SequenceGroup::Ptr victim, SequenceGroup::CPtr target) {
        size_t processed_tokens = victim->get_num_processed_tokens();
        size_t prev_blocks_count = m_cache_orchestrator->num_free_blocks();
        size_t preempted_tokens = 0;
        bool was_evicted_from = (victim->get_num_evicted_tokens() != 0);

        if (!m_cache_orchestrator->can_partially_preempt(victim, target) || !m_can_use_partial_preemption || was_evicted_from) {
            _preempt_fully(victim);
            victim->set_waiting();
            return m_cache_orchestrator->num_free_blocks() > prev_blocks_count;
        }

        if (victim->get_sampling_parameters().is_beam_search()) {
            preempted_tokens = m_cache_orchestrator->free_partially_beam_search_group_for_target(victim, target);
        }
        else {
            preempted_tokens = m_cache_orchestrator->free_group_partially_for_target(victim, target);
        }

        preempted_tokens = std::min(preempted_tokens, processed_tokens);

        // case when preemption requires preempt prompt tokens
        if (!m_config.dynamic_split_fuse && processed_tokens - preempted_tokens < victim->get_prompt_len()) {
            // preempt prompt fully to not leave partially generated prompt
            preempted_tokens = processed_tokens;
            for (auto sequence: victim->get_not_finished_sequences()) {
                auto seq_id = sequence->get_id();
                if (m_cache_orchestrator->has_block_table(seq_id)) {
                    free_sequence(seq_id);
                }
            }
        }
        victim->preempt_tokens(preempted_tokens);
        victim->set_waiting();
        return m_cache_orchestrator->num_free_blocks() > prev_blocks_count;
    }

    // Whether releasing the group's KV cache in the current schedule() call can free a block.
    bool _is_releasable(const SequenceGroup::Ptr& sequence_group) const {
        return sequence_group->get_num_processed_tokens() > 0 && !sequence_group->is_scheduled() &&
               !m_cache_orchestrator->has_active_scratch_leases(sequence_group) &&
               _count_private_kv_blocks(sequence_group) > 0;
    }

    std::optional<size_t> _select_victim(const std::vector<SequenceGroup::Ptr>& sequence_groups,
                                         size_t sequence_group_id,
                                         VictimSearch search,
                                         const std::set<size_t>& excluded = {}) const {
        return m_policy->select_victim(sequence_groups, sequence_group_id, search, [&](size_t group_idx) {
            return !excluded.count(group_idx) && _is_releasable(sequence_groups[group_idx]);
        });
    }

    // KV blocks referenced only by the request, i.e. the blocks a full preemption returns to the pool.
    size_t _count_private_kv_blocks(const SequenceGroup::Ptr& sequence_group) const {
        BlockManager& kv_block_manager = m_cache_orchestrator->get_block_manager(CacheType::KV_CACHE);
        size_t num_private_blocks = 0;
        for (const auto& sequence : sequence_group->get_not_finished_sequences()) {
            if (kv_block_manager.has_block_table(sequence->get_id())) {
                for (const auto& block : kv_block_manager.get_block_tables(sequence->get_id()).front()) {
                    num_private_blocks += block->get_references_count() == 1;
                }
            }
        }
        return num_private_blocks;
    }

    // Releases lower-class KV cache so that a prompt chunk of @p sequence_group_id gets @p required_tokens slots.
    // All or nothing: victims are preempted only when their private blocks cover the whole deficit.
    void _reclaim_for_prompt(const std::vector<SequenceGroup::Ptr>& sequence_groups,
                             size_t sequence_group_id,
                             size_t required_tokens) {
        const SequenceGroup::Ptr& target = sequence_groups[sequence_group_id];
        const size_t available_tokens = m_cache_orchestrator->available_token_slots(target);
        if (available_tokens >= required_tokens) {
            return;
        }
        const size_t block_size = m_cache_orchestrator->get_block_size(CacheType::KV_CACHE);
        std::set<size_t> planned_victims;
        std::vector<size_t> victims;
        size_t releasable_tokens = 0;
        while (available_tokens + releasable_tokens < required_tokens) {
            const auto victim_id =
                _select_victim(sequence_groups, sequence_group_id, VictimSearch::LOWER_CLASS_ONLY, planned_victims);
            if (!victim_id) {
                return;
            }
            planned_victims.insert(*victim_id);
            victims.push_back(*victim_id);
            releasable_tokens += _count_private_kv_blocks(sequence_groups[*victim_id]) * block_size;
        }
        for (size_t victim_id : victims) {
            if (m_cache_orchestrator->available_token_slots(target) >= required_tokens) {
                break;
            }
            _preempt_fully(sequence_groups[victim_id]);
        }
    }

    void _apply_preemption(size_t sequence_group_id, const std::vector<SequenceGroup::Ptr>& sequence_groups) {
        SequenceGroup::Ptr sequence_group = sequence_groups[sequence_group_id];

        // check whether current sequence requires a new slot / block
        while (!m_cache_orchestrator->can_append_slots(sequence_group)) {
            // let's run a sequence for eviction
            const auto evicted_sequence_group_id = _select_victim(sequence_groups, sequence_group_id, VictimSearch::SAME_OR_LOWER_CLASS);

            if (!evicted_sequence_group_id) {
                break;
            }
            if (!_preempt_by_recompute(sequence_groups[*evicted_sequence_group_id], sequence_group)){
                break;
            }
        }
    }

    // The sampler, the hidden-state sync of EAGLE3 and MTP drafts and the tree mask read all rows of a validation
    // window, the base token and its candidates, from one forward. A forward runs the window whole or stops before
    // its base token; the rows before it, of a prompt or a recompute, split like any others.
    size_t _fit_validation_window(SequenceGroup::CPtr sequence_group,
                                  size_t num_available_tokens,
                                  size_t num_scheduled_tokens) const {
        const size_t num_candidates = sequence_group->get_num_tokens_to_validate();
        if (!m_is_validation_mode_enabled || num_candidates == 0 || num_scheduled_tokens >= num_available_tokens) {
            return num_scheduled_tokens;
        }
        const size_t validation_window = num_candidates + 1;
        const size_t num_running_seqs = sequence_group->num_running_seqs();
        OPENVINO_ASSERT(m_config.max_num_batched_tokens >= validation_window * num_running_seqs,
                        "max_num_batched_tokens (", m_config.max_num_batched_tokens,
                        ") is too small to ever schedule the speculative validation windows of ", num_running_seqs,
                        " running sequences of ", validation_window, " tokens each (1 base + ", num_candidates,
                        " candidates) for sequence group ", sequence_group->get_request_id(),
                        "; increase max_num_batched_tokens to at least (num_assistant_tokens + 1) * num_return_sequences");
        OPENVINO_ASSERT(num_available_tokens >= validation_window,
                        "Sequence group ", sequence_group->get_request_id(), " has ", num_available_tokens,
                        " tokens to schedule, fewer than its validation window of ", validation_window);
        return std::min(num_scheduled_tokens, num_available_tokens - validation_window);
    }

    void _schedule_prompt_phase_dynamic_split_fuse(
        std::vector<SequenceGroup::Ptr>& sequence_groups,
        Output& scheduler_output,
        std::map<CacheType, std::map<size_t, std::list<size_t>>>& typed_block_copy_map,
        LinearAttentionReservationTransaction& linear_attention_reservations,
        const SchedulingPass& pass) {
        // in the current method we need to balance multiple prompts (or parts of prompts) between
        // available amount of tokens in megabatch
        // Considerations:
        // 1. To reduce discrepancy between ragged dimensions (context lengths) in Attention module
        //    we can slice prompt on chunks and schedule only portion of each prompt instead of
        //    greedy scheduling of prompt with higher priority
        // 2. The mechanism below performs greedy scheduling of high priority prompts

        for (size_t sequence_group_id = 0; sequence_group_id < sequence_groups.size(); ++sequence_group_id) {
            SequenceGroup::Ptr sequence_group = sequence_groups[sequence_group_id];
            if (!sequence_group->can_generate_tokens() && !sequence_group->is_waiting() && !sequence_group->handle_stopped() && !sequence_group->handle_cancelled() && pass.request_class.contains(sequence_group) &&
                !waits_for_in_flight_prefix(sequence_group)) {
                size_t num_running_seqs = sequence_group->num_running_seqs();
                // prompt phases can have a single running sequence
                OPENVINO_ASSERT(num_running_seqs == 1);
                Sequence::Ptr sequence = (*sequence_group)[0];
                uint64_t seq_id = sequence->get_id();

                size_t num_tokens_in_megabatch = pass.token_budget - scheduler_output.m_total_num_scheduled_tokens;
                size_t num_available_tokens = sequence_group->get_num_available_tokens_for_batching();

                // apply megabatch limitations
                size_t num_scheduled_tokens = std::min(num_tokens_in_megabatch, num_available_tokens);

                // use externally expected scheduling size when an external expectation is provided.
                auto it_expected_scheduled_tokens =
                    m_expected_num_scheduled_tokens.find(sequence_group->get_request_id());
                if (it_expected_scheduled_tokens != m_expected_num_scheduled_tokens.end()) {
                    const size_t expected_num_scheduled_tokens = it_expected_scheduled_tokens->second;
                    if (expected_num_scheduled_tokens > 0 && expected_num_scheduled_tokens < num_scheduled_tokens) {
                        num_scheduled_tokens = expected_num_scheduled_tokens;
                    }
                }

                // apply KV cache limitations
                while (m_cache_orchestrator->available_token_slots(sequence_group) < num_scheduled_tokens) {
                    if (!_try_increase_cache(sequence_group, num_scheduled_tokens)) {
                        break;
                    }
                }
                _reclaim_for_prompt(sequence_groups, sequence_group_id, num_scheduled_tokens);
                num_scheduled_tokens = std::min(num_scheduled_tokens, m_cache_orchestrator->available_token_slots(sequence_group));
                num_scheduled_tokens = _fit_validation_window(sequence_group, num_available_tokens, num_scheduled_tokens);

                if (num_scheduled_tokens > 0) {
                    // allocate KV blocks if required
                    auto per_type_copy_map = m_cache_orchestrator->allocate_tokens(
                        sequence, sequence_group, num_scheduled_tokens, sequence_group->get_prompt_len());
                    merge_block_copy_maps(typed_block_copy_map, per_type_copy_map);
                    // and schedule tokens
                    sequence_group->schedule_tokens(num_scheduled_tokens);

                    // add information to scheduler_output
                    {
                        scheduler_output.m_scheduled_sequence_groups_ids.push_back(sequence_group_id);
                        _set_kv_paged_attention_data(scheduler_output, sequence_group, seq_id);
                        scheduler_output.m_total_num_scheduled_tokens += num_scheduled_tokens * num_running_seqs;

                        // fill linear attention block tables if registered
                        if (m_cache_orchestrator->has_linear_attention_cache()) {
                            const auto linear_attention_mode =
                                _classify_linear_attention_paging(sequence_group,
                                                                  detail::LinearAttentionPagingStep::PREFILL);
                            const auto& la_blocks = m_cache_orchestrator->get_linear_attention_block_table(seq_id);
                            const size_t la_block_logical_start = m_cache_orchestrator->get_linear_attention_block_table_logical_start(seq_id);
                            _publish_linear_attention_paging_data(scheduler_output,
                                                                 sequence_group,
                                                                 seq_id,
                                                                 linear_attention_mode,
                                                                 la_blocks,
                                                                 la_block_logical_start,
                                                                 linear_attention_reservations);
                        }
                    }
                }

                // if we added maximum amount of tokens to compute
                if (scheduler_output.m_total_num_scheduled_tokens == pass.token_budget)
                    break;
            }
        }
    }

    void _schedule_generate_phase_dynamic_split_fuse(const std::vector<SequenceGroup::Ptr>& sequence_groups,
                                                     Output& scheduler_output,
                                                     std::map<CacheType, std::map<size_t, std::list<size_t>>>& typed_block_copy_map,
                                                     LinearAttentionReservationTransaction& linear_attention_reservations,
        const SchedulingPass& pass) {
        for (size_t sequence_group_id = 0; sequence_group_id < sequence_groups.size(); ++sequence_group_id) {
            SequenceGroup::Ptr sequence_group = sequence_groups[sequence_group_id];
            // Note, that can_generate_tokens will mix preempted sequence groups
            // and real generate ones
            // Question: do we need to schedule preempted first as it's done in vLLM?
            // Answer: preempted sequences have low priority, so they should be after "running" ones. So, here we
            //         keep latencies for sequence groups of high priority
            if (sequence_group->can_generate_tokens() && !sequence_group->is_waiting() && !sequence_group->handle_stopped() && !sequence_group->handle_cancelled() && pass.request_class.contains(sequence_group)) {
                OPENVINO_ASSERT(!sequence_group->has_finished());
                size_t num_running_seqs = sequence_group->num_running_seqs();
                OPENVINO_ASSERT(num_running_seqs);
                size_t num_tokens_in_megabatch = pass.token_budget - scheduler_output.m_total_num_scheduled_tokens;
                size_t available_tokens_per_seq_in_megabatch = num_tokens_in_megabatch / num_running_seqs;

                // we cannot schedule even a single token per each sequence in a group
                if (!available_tokens_per_seq_in_megabatch)
                    continue;

                // Note: current function can return more than 1 token even for generation phase in case of some tokens
                // of current sequence group were evicted before
                size_t num_available_tokens_per_seq = sequence_group->get_num_available_tokens_for_batching();

                const std::optional<detail::LinearAttentionPagingMode> linear_attention_mode =
                    m_cache_orchestrator->has_linear_attention_cache()
                        ? std::make_optional(_classify_linear_attention_paging(
                              sequence_group,
                              detail::LinearAttentionPagingStep::DECODE))
                        : std::nullopt;
                std::optional<LinearAttentionReservationTransaction::GroupReservation>
                    linear_attention_group_reservation;

                // Speculative LA paging runs the whole validation window in one step, with no rows before it.
                const bool is_speculative_linear_attention_window =
                    linear_attention_mode &&
                    linear_attention_mode->step() == detail::LinearAttentionPagingStep::VERIFY;
                if (is_speculative_linear_attention_window) {
                    const size_t validation_window = sequence_group->get_num_tokens_to_validate() + 1;
                    OPENVINO_ASSERT(num_available_tokens_per_seq == validation_window,
                                    "Speculative linear-attention validation window must be scheduled atomically as ",
                                    validation_window, " tokens (1 base + ", sequence_group->get_num_tokens_to_validate(),
                                    " candidates) for sequence group ", sequence_group->get_request_id(), ", but ",
                                    num_available_tokens_per_seq, " tokens are pending; recompute/eviction of a validating "
                                    "sequence is not supported with linear-attention speculative decoding");
                }

                size_t num_scheduled_tokens_per_seq = _fit_validation_window(
                    sequence_group,
                    num_available_tokens_per_seq,
                    std::min(available_tokens_per_seq_in_megabatch, num_available_tokens_per_seq));
                if (!num_scheduled_tokens_per_seq) {
                    // the validation window waits for a step with room for it
                    continue;
                }
                if (is_speculative_linear_attention_window) {
                    linear_attention_group_reservation =
                        linear_attention_reservations.try_reserve_group(sequence_group, num_scheduled_tokens_per_seq);
                    if (!linear_attention_group_reservation) {
                        continue;
                    }
                }
                sequence_group->schedule_tokens(num_scheduled_tokens_per_seq);

                while (!m_cache_orchestrator->can_append_slots(sequence_group)) {
                    if (!_try_increase_cache(sequence_group)) {
                        break;
                    }
                }

                _apply_preemption(sequence_group_id, sequence_groups);

                // if we can't preempt any more sequences, clear scheduled tokens and move to next sequence
                if (!m_cache_orchestrator->can_append_slots(sequence_group)) {
                    sequence_group->unschedule_tokens();
                    if (linear_attention_group_reservation) {
                        linear_attention_reservations.release_group(*linear_attention_group_reservation);
                    }
                    continue;
                }

                // allocate new slots
                std::map<CacheType, std::map<size_t, std::list<size_t>>> per_type_copy_map = m_cache_orchestrator->append_slots(sequence_group);

                // add information to scheduler_output
                {
                    auto request_id = sequence_group->get_request_id();
                    scheduler_output.m_scheduled_sequence_groups_ids.push_back(sequence_group_id);
                    scheduler_output.m_total_num_scheduled_tokens += num_scheduled_tokens_per_seq * num_running_seqs;

                    std::vector<Sequence::Ptr> running_seqs = sequence_group->get_running_sequences();
                    for (const auto & seq : sequence_group->get_running_sequences()) {
                        size_t seq_id = seq->get_id();
                        // block tables for each running sequence within a group
                        _set_kv_paged_attention_data(scheduler_output, sequence_group, seq_id);
                    }

                    merge_block_copy_maps(typed_block_copy_map, per_type_copy_map);

                    // fill linear attention block tables if registered
                    if (m_cache_orchestrator->has_linear_attention_cache()) {
                        for (const auto& seq : sequence_group->get_running_sequences()) {
                            size_t sid = seq->get_id();
                            const auto& la_blocks = m_cache_orchestrator->get_linear_attention_block_table(sid);
                            const size_t la_block_logical_start = m_cache_orchestrator->get_linear_attention_block_table_logical_start(sid);
                            _publish_linear_attention_paging_data(scheduler_output,
                                                                 sequence_group,
                                                                 sid,
                                                                 *linear_attention_mode,
                                                                 la_blocks,
                                                                 la_block_logical_start,
                                                                 linear_attention_reservations);
                        }
                    }
                }

                // if we added maximum amount of tokens to compute
                if (scheduler_output.m_total_num_scheduled_tokens == pass.token_budget)
                    break;
            }
        }
    }

    void _schedule_prompt_phase_vllm(
        std::vector<SequenceGroup::Ptr>& sequence_groups,
        Output& scheduler_output,
        std::map<CacheType, std::map<size_t, std::list<size_t>>>& typed_block_copy_map,
        LinearAttentionReservationTransaction& linear_attention_reservations,
        const RequestClass& request_class) {
        // Current scheduling method schedules prompts only in a manner similar to vLLM:
        // - Limits max batch size by:
        //   - max_num_seqs (256 in vLLM's defaults)
        //   - max_num_batched_tokens (max_model_length (and at least 2048) in vLLM's defaults)

        OPENVINO_ASSERT(!m_config.dynamic_split_fuse, "Internal error: we are in vLLM scheduling");
        OPENVINO_ASSERT(m_config.max_num_seqs <= m_config.max_num_batched_tokens, "Max num batched tokens (", m_config.max_num_batched_tokens,
            ") must be greater or equal to max num sequences (", m_config.max_num_seqs, ")");
        // Earlier priority classes of the same pass may already have scheduled prompts, but never decode.
        OPENVINO_ASSERT(scheduler_output.m_scheduled_sequence_groups_ids.empty() || scheduler_output.is_prompt,
                        "Internal error: in vLLM scheduling, prompt phase is always first one");

        // TODO: it currently does not handle beam search, where beam width should contribute to total number of "num running sequences"
        // Prompts scheduled by earlier priority classes of this pass count as running sequence groups.
        size_t num_running_sequence_groups =
            _num_running_sequence_groups(sequence_groups) + scheduler_output.m_scheduled_sequence_groups_ids.size();

        for (size_t sequence_group_id = 0; sequence_group_id < sequence_groups.size(); ++sequence_group_id) {
            SequenceGroup::Ptr sequence_group = sequence_groups[sequence_group_id];
            const bool recompute_evicted_sequences = sequence_group->get_num_processed_tokens() == 0 && !m_can_use_partial_preemption;
            if ((!sequence_group->can_generate_tokens() || recompute_evicted_sequences) && !sequence_group->is_waiting() && !sequence_group->handle_stopped() && !sequence_group->handle_cancelled() && request_class.contains(sequence_group) &&
                !waits_for_in_flight_prefix(sequence_group)) {
                size_t num_running_seqs = sequence_group->num_running_seqs();
                // prompt phases can have a single running sequence
                OPENVINO_ASSERT(num_running_seqs == 1);
                // here we also assume that sequence must be scheduler in a single shot and has no already generated context
                if (!m_config.enable_prefix_caching)
                    OPENVINO_ASSERT(sequence_group->get_context_len() == 0);
                size_t num_available_tokens_in_megabatch = m_config.max_num_batched_tokens - scheduler_output.m_total_num_scheduled_tokens;
                size_t sequence_len = sequence_group->get_num_available_tokens_for_batching();

                // TODO: better handling
                // e.g. return status that sequence is ignored and cannot be processed by current scheduling algorithm
                OPENVINO_ASSERT(m_config.max_num_batched_tokens >= sequence_len, "Sequence length (", sequence_len, ") is longer than max number of tokens in batch (", m_config.max_num_batched_tokens, ")");

                // if we limited by max_num_seqs condition
                if (num_running_sequence_groups >= m_config.max_num_seqs)
                    break;

                // apply max num batched tokens limitation
                if (num_available_tokens_in_megabatch < sequence_len)
                    break;

                // apply KV cache limitations
                while (!m_cache_orchestrator->can_allocate_tokens(sequence_group, sequence_len)){
                    if (!_try_increase_cache(sequence_group, sequence_len)) {
                        break;
                    }
                }
                _reclaim_for_prompt(sequence_groups, sequence_group_id, sequence_len);
                if (!m_cache_orchestrator->can_allocate_tokens(sequence_group, sequence_len))
                    break;

                // add scheduling information
                {
                    // and schedule tokens
                    sequence_group->schedule_tokens(sequence_len);

                    // allocate KV blocks
                    auto per_type_copy_map = m_cache_orchestrator->append_slots(sequence_group);
                    merge_block_copy_maps(typed_block_copy_map, per_type_copy_map);

                    // add information to scheduler_output
                    {
                        scheduler_output.m_scheduled_sequence_groups_ids.push_back(sequence_group_id);
                        uint64_t seq_id = sequence_group->get_running_sequences()[0]->get_id();
                        _set_kv_paged_attention_data(scheduler_output, sequence_group, seq_id);
                        scheduler_output.m_total_num_scheduled_tokens += sequence_len;

                        // fill linear attention block tables if registered
                        if (m_cache_orchestrator->has_linear_attention_cache()) {
                            const auto linear_attention_mode =
                                _classify_linear_attention_paging(sequence_group,
                                                                  detail::LinearAttentionPagingStep::PREFILL);
                            const auto& la_blocks = m_cache_orchestrator->get_linear_attention_block_table(seq_id);
                            const size_t la_block_logical_start = m_cache_orchestrator->get_linear_attention_block_table_logical_start(seq_id);
                            _publish_linear_attention_paging_data(scheduler_output,
                                                                 sequence_group,
                                                                 seq_id,
                                                                 linear_attention_mode,
                                                                 la_blocks,
                                                                 la_block_logical_start,
                                                                 linear_attention_reservations);
                        }
                    }

                    // update "is_prompt" flag
                    scheduler_output.is_prompt = true;
                }

                num_running_sequence_groups += 1;
            }
        }
    }

    void _clear_waiting_sequences(const std::vector<SequenceGroup::Ptr>& sequence_groups) {
        for (size_t sequence_group_id = 0; sequence_group_id < sequence_groups.size(); ++sequence_group_id) {
            sequence_groups[sequence_group_id]->clear_waiting_sequences();
        }
    }

    // Build (tokens-per-sequence, num-sequences) capacity targets for the given sequence groups,
    // sized to each group's expected total length. Also accumulates the total concurrent sequence
    // count (for fixed-size-per-sequence pools).
    std::vector<std::pair<size_t, size_t>> _build_sequence_token_targets(
            const std::vector<SequenceGroup::Ptr>& sequence_groups,
            size_t& total_concurrent_seqs) {
        std::vector<std::pair<size_t, size_t>> sequence_token_targets;
        sequence_token_targets.reserve(sequence_groups.size());
        total_concurrent_seqs = 0;
        for (size_t idx = 0; idx < sequence_groups.size(); idx++) {
            size_t seq_length = sequence_groups[idx]->get_prompt_len() * m_kv_blocks_initial_multiplier;
            const auto& gen_config = sequence_groups[idx]->get_sampling_parameters();
            seq_length = std::min(seq_length, sequence_groups[idx]->get_prompt_len() + sequence_groups[idx]->get_max_new_tokens());
            size_t concurrent_seqs = 1;
            if (gen_config.is_beam_search()) {
                concurrent_seqs = gen_config.num_beams;
            } else if (gen_config.is_multinomial()) {
                concurrent_seqs = gen_config.num_return_sequences;
            }
            total_concurrent_seqs += concurrent_seqs;
            sequence_token_targets.emplace_back(seq_length, concurrent_seqs);
        }
        return sequence_token_targets;
    }

    void _initialize_cache(const std::vector<SequenceGroup::Ptr>& sequence_groups) {
        size_t total_concurrent_seqs = 0;
        auto sequence_token_targets = _build_sequence_token_targets(sequence_groups, total_concurrent_seqs);
        m_cache_orchestrator->ensure_sequence_token_capacity(sequence_token_targets);
        // Fixed-size-per-sequence managers (e.g. linear attention) are not covered by
        // ensure_sequence_token_capacity.  Pre-grow their pool to the number of arriving sequences
        // so the prompt phase can allocate without triggering _try_increase_cache.
        m_cache_orchestrator->grow_fixed_size_capacity(total_concurrent_seqs);
        m_dynamic_memory_allocation = true;
    }

    // In dynamic-allocation mode, pre-grow the variable-size caches so a newly-arriving prompt
    // fits in a single reallocation. Without this, a long prompt that arrives after the cache was
    // sized for a smaller one grows m_cache_growth_num_tokens (256) at a time across the whole
    // prefill; every growth reallocates and copies the entire cache, which is O(n^2) copy work and
    // produces the unstable memory spikes observed for hybrid models.
    //
    // The reservation targets ALL active sequences (both prompt- and generate-phase), not just the
    // arriving prompt: ensure_sequence_token_capacity grows to the absolute sum of the supplied
    // targets, so it must include the footprint already held by running sequences, otherwise a new
    // prompt arriving alongside running ones would be under-reserved and fall back to chunked
    // growth. It is idempotent (grows only when the required level exceeds the current one), so the
    // work is skipped entirely on pure generation steps and is a no-op once capacity is sufficient.
    void _reserve_dynamic_capacity_for_active_sequences(const std::vector<SequenceGroup::Ptr>& sequence_groups) {
        auto is_active = [](const SequenceGroup::Ptr& sg) {
            return !sg->is_waiting() && !sg->has_finished() && !sg->handle_stopped() && !sg->handle_cancelled();
        };

        // Only (re)reserve when a prompt-phase sequence is entering this round; pure generation
        // steps need no capacity change.
        const bool has_pending_prompt = std::any_of(sequence_groups.begin(), sequence_groups.end(),
            [&](const SequenceGroup::Ptr& sg) { return is_active(sg) && !sg->can_generate_tokens(); });
        if (!has_pending_prompt) {
            return;
        }

        std::vector<SequenceGroup::Ptr> active_sequences;
        active_sequences.reserve(sequence_groups.size());
        for (const auto& sequence_group : sequence_groups) {
            if (is_active(sequence_group)) {
                active_sequences.push_back(sequence_group);
            }
        }
        if (active_sequences.empty()) {
            return;
        }
        size_t total_concurrent_seqs = 0;
        auto sequence_token_targets = _build_sequence_token_targets(active_sequences, total_concurrent_seqs);
        m_cache_orchestrator->ensure_sequence_token_capacity(sequence_token_targets);
    }

    bool _try_increase_cache(SequenceGroup::CPtr sequence_group = nullptr, size_t num_prompt_tokens = 0) {
        if (!m_dynamic_memory_allocation) {
            return false;
        }
        if (sequence_group && m_cache_orchestrator->has_linear_attention_cache()) {
            auto& la_manager = m_cache_orchestrator->get_block_manager(CacheType::LINEAR_ATTENTION_CACHE);
            const size_t ceiling = la_manager.get_max_total_block_count();
            if (ceiling > 0 && la_manager.get_total_block_count() == ceiling) {
                if (num_prompt_tokens > 0 && m_config.dynamic_split_fuse) {
                    const size_t useful_token_target =
                        std::min(num_prompt_tokens, la_manager.available_token_slots(sequence_group));
                    if (m_cache_orchestrator->available_token_slots(sequence_group) >= useful_token_target) {
                        return false;
                    }
                } else {
                    const bool can_admit = num_prompt_tokens > 0
                                               ? la_manager.can_allocate_tokens(sequence_group, num_prompt_tokens)
                                               : la_manager.can_append_slots(sequence_group);
                    if (!can_admit) {
                        return false;
                    }
                }
            }
        }
        bool grew_capacity = false;
        if (sequence_group) {
            grew_capacity = m_cache_orchestrator->ensure_sequence_capacity(sequence_group);
        }

        auto device = m_cache_orchestrator->get_device();
        const size_t growth_tokens = static_cast<size_t>(m_cache_growth_num_tokens);
        if (growth_tokens == 0) {
            return grew_capacity;
        }

        if (device.find("GPU") == std::string::npos) {
            grew_capacity = m_cache_orchestrator->grow_capacity_by_tokens(growth_tokens) || grew_capacity;
        } else {
            const size_t available_gpu_memory = utils::get_available_gpu_memory(
                m_cache_orchestrator->get_device(),
                m_cache_orchestrator->get_num_cache_tensors());
            size_t required_memory = m_cache_orchestrator->memory_cost_for_additional_tokens(growth_tokens);
            if (required_memory <= available_gpu_memory) {
                grew_capacity = m_cache_orchestrator->grow_capacity_by_tokens(growth_tokens) || grew_capacity;
            } else {
                size_t possible_tokens = m_cache_orchestrator->max_additional_tokens_for_memory(available_gpu_memory);
                if (possible_tokens > 0) {
                    grew_capacity = m_cache_orchestrator->grow_capacity_by_tokens(possible_tokens) || grew_capacity;
                } else {
                    return grew_capacity;
                }
            }
        }
        return grew_capacity;
    }

    struct NonSpeculativeLinearAttentionPlan {
        uint64_t seq_id;
        size_t num_processed_tokens;
        size_t latest_row_index;
    };

    struct SpeculativeLinearAttentionPlan {
        SpeculativeLinearAttentionPlan(uint64_t id,
                                       size_t processed_tokens,
                                       size_t scheduled_tokens,
                                       size_t latest_row,
                                       std::vector<int> reserved_blocks)
            : seq_id(id),
              num_processed_tokens(processed_tokens),
              num_scheduled_tokens(scheduled_tokens),
              latest_row_index(latest_row),
              reserved_block_indices(std::move(reserved_blocks)) {
            OPENVINO_ASSERT(!reserved_block_indices.empty(),
                            "Speculative linear-attention plan requires reserved rows for sequence ", seq_id);
        }

        uint64_t seq_id;
        size_t num_processed_tokens;
        size_t num_scheduled_tokens;
        size_t latest_row_index;
        std::vector<int> reserved_block_indices;
    };

    struct PrefixLinearAttentionPlan {
        uint64_t seq_id;
        size_t num_processed_tokens;
        size_t num_scheduled_tokens;
        size_t cache_interval;
        size_t block_table_logical_start;
        BlocksPerLayer blocks;
        size_t read_block_table_position;
        size_t write_block_table_begin;
        size_t write_block_table_end;
    };

    using LinearAttentionPagingPlan = std::variant<NonSpeculativeLinearAttentionPlan,
                                                   SpeculativeLinearAttentionPlan,
                                                   PrefixLinearAttentionPlan>;

    void _validate_linear_attention_paging_modes(
        const std::vector<SequenceGroup::Ptr>& sequence_groups) const {
        if (!m_cache_orchestrator->has_linear_attention_cache()) {
            return;
        }
        for (const auto& sequence_group : sequence_groups) {
            const auto current_step = sequence_group->can_generate_tokens()
                                          ? detail::LinearAttentionPagingStep::DECODE
                                          : detail::LinearAttentionPagingStep::PREFILL;
            const auto mode = _classify_linear_attention_paging(sequence_group, current_step);
            if (mode.history() == detail::LinearAttentionPagingHistory::PREFIX_CHECKPOINTS &&
                mode.step() == detail::LinearAttentionPagingStep::VERIFY) {
                const auto& params = sequence_group->get_sampling_parameters();
                OPENVINO_ASSERT(params.is_greedy_decoding() && params.num_return_sequences == 1 &&
                                    params.assistant_confidence_threshold == 0.f,
                                "Prefix linear-attention verification requires one greedy sequence and a static window");
            }
        }
    }

    detail::LinearAttentionPagingMode _classify_linear_attention_paging(
        SequenceGroup::CPtr sequence_group,
        detail::LinearAttentionPagingStep current_step) const {
        const size_t num_tokens_to_validate = sequence_group->get_num_tokens_to_validate();
        const auto history = m_config.enable_prefix_caching
                                 ? detail::LinearAttentionPagingHistory::PREFIX_CHECKPOINTS
                                 : detail::LinearAttentionPagingHistory::LIVE_ONLY;
        const auto step = m_is_validation_mode_enabled &&
                      current_step != detail::LinearAttentionPagingStep::PREFILL && num_tokens_to_validate > 0
                              ? detail::LinearAttentionPagingStep::VERIFY
                              : current_step;
        return {history, step};
    }

    static void assert_linear_attention_row_is_exclusive(uint64_t seq_id,
                                                         const CacheBlock::Ptr& block) {
        OPENVINO_ASSERT(!block->copy_on_write(),
                        "Linear-attention sequence ", seq_id,
                        " cannot publish shared row ", block->get_index(),
                        " for writing; cache row copy-on-write is required before constructing paging data");
    }

    static std::array<size_t, 3> get_prefix_linear_attention_block_range(
        uint64_t seq_id,
        size_t num_processed_tokens,
        size_t num_scheduled_tokens,
        size_t cache_interval,
        size_t block_table_logical_start,
        size_t block_table_size) {
        const size_t read_block_position =
            num_processed_tokens == 0 ? 0 : (num_processed_tokens - 1) / cache_interval;
        const size_t write_block_begin = num_processed_tokens / cache_interval;
        const size_t write_blocks_count =
            (num_processed_tokens % cache_interval + num_scheduled_tokens + cache_interval - 1) /
            cache_interval;
        OPENVINO_ASSERT(read_block_position >= block_table_logical_start,
                        "Linear attention read block precedes restored block table for sequence ", seq_id,
                        ": read position ", read_block_position, ", table starts at ",
                        block_table_logical_start);
        OPENVINO_ASSERT(write_block_begin >= block_table_logical_start,
                        "Linear attention write blocks precede restored block table for sequence ", seq_id,
                        ": write position ", write_block_begin, ", table starts at ",
                        block_table_logical_start);
        const size_t read_block_table_position = read_block_position - block_table_logical_start;
        const size_t write_block_table_begin = write_block_begin - block_table_logical_start;
        const size_t write_block_table_end = write_block_table_begin + write_blocks_count;
        OPENVINO_ASSERT(write_block_table_end <= block_table_size,
                        "Linear attention block table has insufficient writable blocks for sequence ", seq_id,
                        ": expected at least ", write_block_table_end, " blocks from logical start ",
                        block_table_logical_start, ", got ", block_table_size);
        return {read_block_table_position, write_block_table_begin, write_block_table_end};
    }

    LinearAttentionPagingPlan _make_linear_attention_paging_plan(const detail::LinearAttentionPagingMode& mode,
                                                                 SequenceGroup::CPtr sequence_group,
                                                                 uint64_t seq_id,
                                                                 const BlocksPerLayer& la_blocks,
                                                                 size_t block_table_logical_start,
                                                                 const LinearAttentionReservationTransaction&
                                                                     linear_attention_reservations) {
        const size_t num_processed_tokens = sequence_group->get_num_processed_tokens();
        const size_t num_scheduled_tokens = sequence_group->get_num_scheduled_tokens();
        if (mode.history() == detail::LinearAttentionPagingHistory::PREFIX_CHECKPOINTS &&
            mode.step() != detail::LinearAttentionPagingStep::VERIFY) {
            OPENVINO_ASSERT(num_scheduled_tokens > 0,
                            "Linear attention paging requires scheduled tokens for sequence ", seq_id);
            const size_t cache_interval =
                m_cache_orchestrator->get_block_size(CacheType::LINEAR_ATTENTION_CACHE);
            OPENVINO_ASSERT(cache_interval > 0,
                            "Internal error: linear attention cache interval must be greater than 0 when prefix "
                            "caching is enabled");
            const auto block_range = get_prefix_linear_attention_block_range(
                seq_id,
                num_processed_tokens,
                num_scheduled_tokens,
                cache_interval,
                block_table_logical_start,
                la_blocks.size());
            const size_t write_block_table_begin = block_range[1];
            const size_t write_block_table_end = block_range[2];
            for (size_t block_position = write_block_table_begin;
                 block_position < write_block_table_end;
                 ++block_position) {
                assert_linear_attention_row_is_exclusive(seq_id, la_blocks[block_position]);
            }
            return PrefixLinearAttentionPlan{
                seq_id,
                num_processed_tokens,
                num_scheduled_tokens,
                cache_interval,
                block_table_logical_start,
                la_blocks,
                block_range[0],
                write_block_table_begin,
                write_block_table_end,
            };
        }

        switch (mode.step()) {
        case detail::LinearAttentionPagingStep::PREFILL:
        case detail::LinearAttentionPagingStep::DECODE: {
            auto& block_manager =
                m_cache_orchestrator->get_block_manager(CacheType::LINEAR_ATTENTION_CACHE);
            OPENVINO_ASSERT(!block_manager.has_temporary_blocks(seq_id),
                            "Non-speculative linear-attention sequence ", seq_id,
                            " still owns temporary rows");
            assert_linear_attention_row_is_exclusive(seq_id, la_blocks.back());
            return NonSpeculativeLinearAttentionPlan{
                seq_id,
                num_processed_tokens,
                get_linear_attention_latest_row(seq_id),
            };
        }
        case detail::LinearAttentionPagingStep::VERIFY: {
            const size_t num_tokens_to_validate = sequence_group->get_num_tokens_to_validate();
            OPENVINO_ASSERT(num_scheduled_tokens == num_tokens_to_validate + 1,
                            "Speculative linear-attention validation window was not scheduled atomically for sequence ",
                            seq_id, ": scheduled ", num_scheduled_tokens, " tokens, expected ",
                            num_tokens_to_validate + 1, " (", num_tokens_to_validate,
                            " candidates + 1 base token)");
            return SpeculativeLinearAttentionPlan{
                seq_id,
                num_processed_tokens,
                num_scheduled_tokens,
                get_linear_attention_latest_row(seq_id),
                linear_attention_reservations.get(seq_id),
            };
        }
        }
        OPENVINO_THROW("Unknown linear-attention paging step");
    }

    static Output::LinearAttentionPagingData _build_linear_attention_paging_data(
        const NonSpeculativeLinearAttentionPlan& plan) {
        Output::LinearAttentionPagingData paging_data;
        paging_data.past_length =
            checked_size_to_int32(plan.num_processed_tokens, "past length", plan.seq_id);
        paging_data.num_processed_tokens_before = plan.num_processed_tokens;
        const int32_t latest_row =
            checked_size_to_int32(plan.latest_row_index, "latest row index", plan.seq_id);
        paging_data.block_indices = {latest_row, latest_row};
        return paging_data;
    }

    static Output::LinearAttentionPagingData _build_linear_attention_paging_data(
        const SpeculativeLinearAttentionPlan& plan) {
        Output::LinearAttentionPagingData paging_data;
        paging_data.past_length =
            checked_size_to_int32(plan.num_processed_tokens, "past length", plan.seq_id);
        paging_data.block_indices.reserve(1 + plan.reserved_block_indices.size());
        paging_data.block_indices.push_back(
            checked_size_to_int32(plan.latest_row_index, "latest row index", plan.seq_id));
        for (int block_index : plan.reserved_block_indices) {
            paging_data.block_indices.push_back(checked_block_index_to_int32(block_index, plan.seq_id));
        }
        OPENVINO_ASSERT(paging_data.block_indices.size() == plan.num_scheduled_tokens + 1,
                        "Borrowed speculative linear-attention window for sequence ", plan.seq_id,
                        " has ", paging_data.block_indices.size(), " entries, expected ",
                        plan.num_scheduled_tokens + 1);
        paging_data.cache_interval = 1;
        paging_data.is_speculative = true;
        paging_data.num_processed_tokens_before = plan.num_processed_tokens;
        return paging_data;
    }

    static Output::LinearAttentionPagingData _build_linear_attention_paging_data(
        const PrefixLinearAttentionPlan& plan) {
        Output::LinearAttentionPagingData paging_data;
        paging_data.past_length =
            checked_size_to_int32(plan.num_processed_tokens, "past length", plan.seq_id);
        paging_data.num_processed_tokens_before = plan.num_processed_tokens;
        paging_data.cache_interval =
            checked_size_to_int32(plan.cache_interval, "cache interval", plan.seq_id);
        const size_t write_blocks_count = plan.write_block_table_end - plan.write_block_table_begin;
        paging_data.block_indices.reserve(1 + write_blocks_count);
        paging_data.block_indices.push_back(
            checked_block_index_to_int32(plan.blocks[plan.read_block_table_position]->get_index(), plan.seq_id));
        for (size_t block_position = plan.write_block_table_begin;
             block_position < plan.write_block_table_end;
             ++block_position) {
            paging_data.block_indices.push_back(
                checked_block_index_to_int32(plan.blocks[block_position]->get_index(), plan.seq_id));
        }
        return paging_data;
    }

    void _publish_linear_attention_paging_data(Output& scheduler_output,
                                               SequenceGroup::CPtr sequence_group,
                                               uint64_t seq_id,
                                               const detail::LinearAttentionPagingMode& mode,
                                               const BlocksPerLayer& la_blocks,
                                               size_t block_table_logical_start,
                                               const LinearAttentionReservationTransaction&
                                                   linear_attention_reservations) {
        OPENVINO_ASSERT(!la_blocks.empty(), "Linear attention block table empty for sequence ", seq_id);
        auto plan = _make_linear_attention_paging_plan(
            mode,
            sequence_group,
            seq_id,
            la_blocks,
            block_table_logical_start,
            linear_attention_reservations);
        auto paging_data = std::visit(
            utils::overloaded{
                [](const NonSpeculativeLinearAttentionPlan& non_speculative_plan) {
                    return _build_linear_attention_paging_data(non_speculative_plan);
                },
                [](const SpeculativeLinearAttentionPlan& speculative_plan) {
                    return _build_linear_attention_paging_data(speculative_plan);
                },
                [](const PrefixLinearAttentionPlan& prefix_plan) {
                    return _build_linear_attention_paging_data(prefix_plan);
                },
            },
            plan);
        scheduler_output.set_linear_attention_paging_data(seq_id, std::move(paging_data));
    }

    void _set_kv_paged_attention_data(Output& scheduler_output,
                                      SequenceGroup::Ptr sequence_group,
                                      uint64_t seq_id) {
        if (!m_cache_orchestrator->has_kv_cache()) {
            return;
        }

        scheduler_output.set_kv_block_tables(seq_id,
                             m_cache_orchestrator->get_kv_block_tables(seq_id),
                             sequence_group->get_num_processed_tokens());
        scheduler_output.set_score_aggregation_window(seq_id, _schedule_scores_to_aggregate(sequence_group));
        const size_t num_processed_tokens_after_chunk = sequence_group->get_num_processed_tokens() +
                                                        sequence_group->get_num_scheduled_tokens();
        if (m_kv_paged_attention_global_data->apply_sparse_attention_mask &&
            num_processed_tokens_after_chunk <= sequence_group->get_prompt_len()) {
            TriShapeSparseAttentionTokenSkipper skipper(get_block_size(CacheType::KV_CACHE),
                    m_config.sparse_attention_config.num_last_dense_tokens_in_prefill,
                    m_config.sparse_attention_config.num_retained_start_tokens_in_cache,
                    m_config.sparse_attention_config.num_retained_recent_tokens_in_cache);
            scheduler_output.set_sparse_attention_skipped_logical_blocks(seq_id, skipper.get_skipped_blocks(sequence_group));
        }
        scheduler_output.set_xattention_threshold(seq_id, _schedule_xattention_threshold(sequence_group));
        scheduler_output.set_adaptive_rkv_evictable_size(seq_id, _schedule_adaptive_rkv_evictable_size(sequence_group));
    }

    static void merge_block_copy_maps(
        std::map<CacheType, std::map<size_t, std::list<size_t>>>& destination,
        std::map<CacheType, std::map<size_t, std::list<size_t>>>& source) {
        for (auto& [type, copy_map] : source) {
            auto& destination_copy_map = destination[type];
            for (auto& [source_index, destination_indexes] : copy_map) {
                auto& accumulated_indexes = destination_copy_map[source_index];
                accumulated_indexes.splice(accumulated_indexes.end(), destination_indexes);
            }
        }
    }

    static int32_t checked_size_to_int32(size_t value, const char* value_name, uint64_t seq_id) {
        OPENVINO_ASSERT(value <= static_cast<size_t>(std::numeric_limits<int32_t>::max()),
                        "Linear attention paging ", value_name, " for sequence ", seq_id,
                        " exceeds int32_t maximum: ", value);
        return static_cast<int32_t>(value);
    }

    static int32_t checked_block_index_to_int32(int block_index, uint64_t seq_id) {
        OPENVINO_ASSERT(block_index >= 0,
                        "Linear attention paging block index for sequence ", seq_id,
                        " must be non-negative: ", block_index);
        OPENVINO_ASSERT(static_cast<uint64_t>(block_index) <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max()),
                        "Linear attention paging block index for sequence ", seq_id,
                        " exceeds int32_t maximum: ", block_index);
        return static_cast<int32_t>(block_index);
    }

    size_t _schedule_scores_to_aggregate(SequenceGroup::Ptr sequence_group) {
        auto calculator = SnapKVScoreAggregationCalculator(m_snapkv_window_size);

        size_t num_scheduled_tokens = sequence_group->get_num_scheduled_tokens();
        size_t num_processed_tokens = sequence_group->get_num_processed_tokens();
        size_t prompt_len = sequence_group->get_prompt_len();

        return calculator.get_num_token_scores_to_aggregate(prompt_len, num_scheduled_tokens, num_processed_tokens);
    }

    float _schedule_xattention_threshold(SequenceGroup::Ptr sequence_group) {
        if (!(m_config.use_sparse_attention && m_config.sparse_attention_config.mode == SparseAttentionMode::XATTENTION)) {
            return 0.0;
        }
        if (sequence_group->can_generate_tokens() && sequence_group->get_num_scheduled_tokens() == 1) {
            // generation phase, excluding last prompt chunk
            return 0.0;
        }

        size_t prompt_len = sequence_group->get_prompt_len();
        size_t num_processed_tokens_after_this_chunk = sequence_group->get_num_processed_tokens() + sequence_group->get_num_scheduled_tokens();

        if (num_processed_tokens_after_this_chunk < prompt_len && (prompt_len - num_processed_tokens_after_this_chunk) < m_config.sparse_attention_config.num_last_dense_tokens_in_prefill) {
            // dense attention chunk, potentially overspilling to an extra chunk before that
            return 0.0;
        }

        return m_config.sparse_attention_config.xattention_threshold;
    }

    size_t _schedule_adaptive_rkv_evictable_size(SequenceGroup::Ptr sequence_group) {
        if (!(m_config.use_cache_eviction && m_config.cache_eviction_config.aggregation_mode == AggregationMode::ADAPTIVE_RKV)) {
            return 0;
        }
        if (!sequence_group->can_generate_tokens()) {
            // Won't evict during prefill
            return 0;
        }

        // First similarity/diversity calculation will be scheduled when at least `max_cache_size` tokens are filled
        if (sequence_group->get_num_processed_tokens() < m_config.cache_eviction_config.get_max_cache_size()) {
            return 0;
        }

        const size_t kv_block_size = get_block_size(CacheType::KV_CACHE);
        if (sequence_group->get_num_cached_tokens() % kv_block_size != 0) {
            // Only request similarity computation once every block since eviction can only occur with a block granularity
            return 0;
        }

        size_t non_evictable_size = m_config.cache_eviction_config.get_max_cache_size() - m_config.cache_eviction_config.get_evictable_size();
        OPENVINO_ASSERT(get_num_kv_logical_blocks(sequence_group) * kv_block_size >= non_evictable_size);

        return get_num_kv_logical_blocks(sequence_group) * kv_block_size - non_evictable_size;
    }
};

}

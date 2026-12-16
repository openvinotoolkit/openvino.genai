// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <map>
#include <optional>
#include <vector>

#include "continuous_batching/cache/cache_orchestrator.hpp"
#include "continuous_batching/scheduling_policy.hpp"
#include "sequence_group.hpp"

namespace ov::genai {

/**
 * In-flight prefix sharing (SchedulerConfig::share_in_flight_prefix): computes a prompt prefix once when several
 * running requests need it at the same time.
 *
 * Every step, before scheduling, a request that has not computed any prompt tokens itself restores the blocks the
 * prefix cache now holds computed, and checks its next prompt block. When another running request (the writer)
 * still has to compute that block, the request waits: it is not scheduled, so it takes no token budget and
 * allocates no blocks. Otherwise it is scheduled as usual.
 *
 *   step 1:  A: [P1 P2]           B: next block P1 is being computed by A -> waits
 *   step 2:  A: [P3 P4] a1        B: restores P1 P2, next block P3 is being computed by A -> waits
 *   step 3:  A: decode            B: restores P1..P4, next block b1 is not computed by anyone -> computes it
 *
 * The writer is the request that allocated the block (BlockManager::get_block_writer). A block that is not
 * allocated yet, because the writer allocates its next chunk only when it is scheduled or because both requests
 * arrived in the same step, is matched to an earlier request whose remaining prompt has the same tokens there.
 * A request waits only for an earlier request that does not wait itself, so waiting can't form a cycle, and
 * every waiting request has a writer that is scheduled before it. Waiting therefore can't empty a step: when the
 * writer doesn't fit, the waiting request, which needs a new block too, wouldn't fit either. Priorities are the
 * scheduling policy's concern: get_in_flight_prefix_waits() lets it run a writer at the priority of its waiters
 * (SchedulingPolicy::set_in_flight_prefix_waits), so a writer is never scheduled after its waiter.
 */
class InFlightPrefixSharing {
public:
    /// Restores computed prefix blocks and decides which requests wait in this step. Call once per step, before
    /// scheduling, when the processed token counts of the previous step are final.
    void update(const std::vector<SequenceGroup::Ptr>& sequence_groups, CacheOrchestrator& cache_orchestrator) {
        m_waits.clear();
        std::map<uint64_t, SequenceGroup::Ptr> groups_by_sequence;
        for (const SequenceGroup::Ptr& sequence_group : sequence_groups) {
            for (const Sequence::Ptr& sequence : sequence_group->get_sequences()) {
                groups_by_sequence.emplace(sequence->get_id(), sequence_group);
            }
        }
        const size_t block_size = cache_orchestrator.get_block_size(CacheType::KV_CACHE);
        for (const SequenceGroup::Ptr& sequence_group : sequence_groups) {
            if (!_can_wait(sequence_group)) {
                continue;
            }
            const Sequence::Ptr& sequence = sequence_group->get_sequences().front();
            std::optional<size_t> next_block_end = _next_block_end(sequence_group, block_size);
            if (next_block_end && cache_orchestrator.has_computed_kv_block(sequence, *next_block_end)) {
                cache_orchestrator.restore_more_cached_blocks(sequence_group);
                sequence_group->set_num_prefix_cache_hit_tokens(sequence_group->get_num_processed_tokens());
                next_block_end = _next_block_end(sequence_group, block_size);
            }
            if (!next_block_end) {
                continue;
            }
            if (const SequenceGroup::Ptr writer = _find_writer(sequence_group,
                                                               *next_block_end,
                                                               sequence_groups,
                                                               groups_by_sequence,
                                                               cache_orchestrator)) {
                m_waits.emplace(sequence_group->get_request_id(), writer->get_request_id());
            }
        }
    }

    /// @return Whether @p sequence_group waits for another request's in-flight prefix in this step.
    bool is_waiting(const SequenceGroup::CPtr& sequence_group) const {
        return m_waits.count(sequence_group->get_request_id()) > 0;
    }

    /// @return The waiting requests of this step and the requests they wait for.
    std::vector<InFlightPrefixWait> get_in_flight_prefix_waits() const {
        std::vector<InFlightPrefixWait> prefix_waits;
        prefix_waits.reserve(m_waits.size());
        for (const auto& [waiter_id, writer_id] : m_waits) {
            prefix_waits.push_back({waiter_id, writer_id});
        }
        return prefix_waits;
    }

private:
    static bool _is_active(const SequenceGroup::Ptr& sequence_group) {
        return !sequence_group->has_finished() && !sequence_group->handle_stopped() &&
               !sequence_group->handle_cancelled() && !sequence_group->is_waiting();
    }

    static bool _can_wait(const SequenceGroup::Ptr& sequence_group) {
        // Only requests whose processed tokens all come from the prefix cache wait, so a request never waits
        // after computing prompt tokens itself.
        return _is_active(sequence_group) && !sequence_group->can_generate_tokens() &&
               sequence_group->get_num_processed_tokens() == sequence_group->get_num_prefix_cache_hit_tokens() &&
               CacheOrchestrator::supports_repeated_restore(sequence_group);
    }

    /// @return Whether @p writer still has to compute the waiter's block that ends at @p block_end.
    bool _is_writing(const SequenceGroup::Ptr& waiter, const SequenceGroup::Ptr& writer, size_t block_end) const {
        return writer != waiter && _is_active(writer) && !is_waiting(writer) && !writer->can_generate_tokens() &&
               writer->get_num_processed_tokens() < block_end && block_end <= writer->get_prompt_len();
    }

    /// @return The request that will compute the waiter's block that ends at @p block_end, or nullptr.
    SequenceGroup::Ptr _find_writer(const SequenceGroup::Ptr& waiter,
                                    size_t block_end,
                                    const std::vector<SequenceGroup::Ptr>& sequence_groups,
                                    const std::map<uint64_t, SequenceGroup::Ptr>& groups_by_sequence,
                                    CacheOrchestrator& cache_orchestrator) const {
        const Sequence::Ptr& sequence = waiter->get_sequences().front();
        if (const std::optional<uint64_t> writer_id = cache_orchestrator.get_kv_block_writer(sequence, block_end)) {
            const auto writer_it = groups_by_sequence.find(*writer_id);
            return writer_it != groups_by_sequence.end() && _is_writing(waiter, writer_it->second, block_end)
                       ? writer_it->second
                       : nullptr;
        }
        const size_t block_size = cache_orchestrator.get_block_size(CacheType::KV_CACHE);
        for (const SequenceGroup::Ptr& candidate : sequence_groups) {
            if (candidate == waiter) {
                return nullptr;
            }
            if (_is_writing(waiter, candidate, block_end) &&
                candidate->get_sequences().front()->get_hash(block_end, block_size) ==
                    sequence->get_hash(block_end, block_size)) {
                return candidate;
            }
        }
        return nullptr;
    }

    /// @return End of the request's next full prompt block, or nothing when its prompt ends before that block does.
    static std::optional<size_t> _next_block_end(const SequenceGroup::Ptr& sequence_group, size_t block_size) {
        const size_t end = (sequence_group->get_num_processed_tokens() / block_size + 1) * block_size;
        return end <= sequence_group->get_prompt_len() ? std::optional<size_t>{end} : std::nullopt;
    }

    // Request id of each request that waits in the current step -> request id of its writer.
    std::map<uint64_t, uint64_t> m_waits;
};

}  // namespace ov::genai

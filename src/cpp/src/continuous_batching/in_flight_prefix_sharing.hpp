// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <map>
#include <optional>
#include <set>
#include <vector>

#include "continuous_batching/cache/cache_orchestrator.hpp"
#include "sequence_group.hpp"

namespace ov::genai {

/**
 * In-flight prefix sharing (SchedulerConfig::share_in_flight_prefix): computes a prompt prefix once when several
 * running requests need it at the same time.
 *
 * Every step, before scheduling, a request that has not computed any prompt tokens itself restores the blocks the
 * prefix cache now holds computed, and checks the next position it could restore to: the end of its next prompt
 * block (CacheOrchestrator::get_prefix_restore_granularity()). That is a KV block, or on a hybrid model the next
 * linear-attention checkpoint, since a request resumes only where the linear-attention state is saved. When
 * another running request (the writer) still has to compute the tokens up to that position, the request waits: it
 * is not scheduled, so it takes no token budget and allocates no blocks. Otherwise it is scheduled as usual.
 *
 *   step 1:  A: [P1 P2]           B: next block P1 is being computed by A -> waits
 *   step 2:  A: [P3 P4] a1        B: restores P1 P2, next block P3 is being computed by A -> waits
 *   step 3:  A: decode            B: restores P1..P4, next block b1 is not computed by anyone -> computes it
 *
 * On a hybrid model with a checkpoint every 4 KV blocks, a waiter keeps waiting while the writer passes blocks 1-3:
 * resuming at block 1 would recompute the shared tokens up to block 4.
 *
 * The writer is the request that registered the block in the prefix cache (BlockManager::get_block_writer). A
 * block that is not registered yet, because the writer allocates its next chunk only when it is scheduled or
 * because both requests arrived in the same step, is matched to an earlier request whose prompt has the same
 * tokens up to the end of the block. A request waits only for a request that does not wait itself, so waiting
 * can't form a cycle. Waiting can't empty a step either: when the writer doesn't fit, the waiting request, which
 * needs a new block too, wouldn't fit either.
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
        const size_t restore_granularity = cache_orchestrator.get_prefix_restore_granularity();
        // A hybrid restore leaves at least one prompt token to compute (CacheOrchestrator::restore_cached_blocks).
        const size_t unrestorable_prompt_tail = cache_orchestrator.has_linear_attention_cache() ? 1 : 0;
        for (const SequenceGroup::Ptr& sequence_group : sequence_groups) {
            if (!_can_wait(sequence_group)) {
                continue;
            }
            const Sequence::Ptr& sequence = sequence_group->get_sequences().front();
            std::optional<size_t> next_block_end =
                _next_block_end(sequence_group, restore_granularity, unrestorable_prompt_tail);
            if (next_block_end && cache_orchestrator.has_computed_kv_block(sequence, *next_block_end)) {
                cache_orchestrator.restore_more_cached_blocks(sequence_group);
                sequence_group->set_num_prefix_cache_hit_tokens(sequence_group->get_num_processed_tokens());
                next_block_end = _next_block_end(sequence_group, restore_granularity, unrestorable_prompt_tail);
            }
            if (!next_block_end) {
                continue;
            }
            if (_find_writer(sequence_group,
                             *next_block_end,
                             sequence_groups,
                             groups_by_sequence,
                             cache_orchestrator)) {
                m_waits.insert(sequence_group->get_request_id());
            }
        }
    }

    /// @return Whether @p sequence_group waits for another request's in-flight prefix in this step.
    bool is_waiting(const SequenceGroup::CPtr& sequence_group) const {
        return m_waits.count(sequence_group->get_request_id()) > 0;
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

    /// @return End of the request's next full prompt block of @p block_size tokens, or nothing when a restore can't
    /// reach it: the prompt ends before the block does, or less than @p unrestorable_prompt_tail tokens after it.
    static std::optional<size_t> _next_block_end(const SequenceGroup::Ptr& sequence_group,
                                                 size_t block_size,
                                                 size_t unrestorable_prompt_tail) {
        const size_t end = (sequence_group->get_num_processed_tokens() / block_size + 1) * block_size;
        return end + unrestorable_prompt_tail <= sequence_group->get_prompt_len() ? std::optional<size_t>{end}
                                                                                  : std::nullopt;
    }

    // Request ids of the requests that wait in the current step.
    std::set<uint64_t> m_waits;
};

}  // namespace ov::genai

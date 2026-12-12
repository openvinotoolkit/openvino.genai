// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <map>
#include <optional>
#include <utility>
#include <vector>

#include "continuous_batching/cache/cache_orchestrator.hpp"
#include "sequence_group.hpp"

namespace ov::genai {

/**
 * Restores fully preempted requests from the prefix cache when they resume, so they recompute only the blocks
 * that were overwritten while they waited. Without it, a resumed request recomputes its whole context.
 * Requires prefix caching; requests that don't support a repeated restore
 * (CacheOrchestrator::supports_repeated_restore) are recomputed as before.
 *
 * The scheduler resumes a released request only once taking its context back leaves the higher-priority requests
 * room to finish (ContinuousBatchingScheduler::_has_room_to_resume); until then it holds no blocks. Resumed at once, it
 * would re-pin its blocks and be released again as soon as those requests grow.
 *
 * With KV cache offload (SchedulerConfig::cache_offload), the blocks overwritten while a request waited are in the
 * store. Reading them blocks, so a step doesn't: restore() hands the request out through take_store_reads(), it
 * waits without being scheduled (is_reading_store()), and complete_store_read() restores it once its prefix is back
 * in device memory. Every call runs under the pipeline's execution lock.
 */
class PreemptedRequestRestorer {
public:
    /// Records a full preemption of a group that had processed @p processed_tokens tokens.
    void on_full_preemption(const SequenceGroup::Ptr& sequence_group, size_t processed_tokens) {
        if (processed_tokens > 0 && CacheOrchestrator::supports_repeated_restore(sequence_group)) {
            m_processed_tokens[sequence_group->get_request_id()] = processed_tokens;
        }
    }

    /// Restores a recorded group before the scheduler schedules it again; with @p read_store, hands it out to read
    /// its prefix from the offload store first.
    void restore(const SequenceGroup::Ptr& sequence_group, CacheOrchestrator& cache_orchestrator, bool read_store) {
        const uint64_t request_id = sequence_group->get_request_id();
        const auto it = m_processed_tokens.find(request_id);
        if (it == m_processed_tokens.end() || m_store_reads.count(request_id) != 0) {
            return;
        }
        if (sequence_group->get_num_processed_tokens() != 0 ||
            cache_orchestrator.has_block_table(sequence_group->get_sequences().front()->get_id())) {
            m_processed_tokens.erase(it);
            return;
        }
        if (read_store) {
            m_store_reads.emplace(request_id, it->second);
            m_pending_store_reads.push_back(sequence_group);
            return;
        }
        const size_t max_processed_tokens = it->second;
        m_processed_tokens.erase(it);
        restore_now(sequence_group, cache_orchestrator, max_processed_tokens);
    }

    /// @return The groups restore() handed out since the last call, with the tokens each had processed.
    std::vector<std::pair<SequenceGroup::Ptr, size_t>> take_store_reads() {
        std::vector<std::pair<SequenceGroup::Ptr, size_t>> reads;
        for (const SequenceGroup::Ptr& sequence_group : m_pending_store_reads) {
            reads.emplace_back(sequence_group, m_store_reads.at(sequence_group->get_request_id()));
        }
        m_pending_store_reads.clear();
        return reads;
    }

    /// @return Whether @p sequence_group waits for its prefix to be read from the offload store.
    bool is_reading_store(const SequenceGroup::CPtr& sequence_group) const {
        return m_store_reads.count(sequence_group->get_request_id()) != 0;
    }

    /// @return The tokens a released group had processed, while it waits to resume and its store read hasn't started;
    /// nothing otherwise.
    std::optional<size_t> get_released_tokens(const SequenceGroup::CPtr& sequence_group) const {
        const uint64_t request_id = sequence_group->get_request_id();
        const auto it = m_processed_tokens.find(request_id);
        if (it == m_processed_tokens.end() || m_store_reads.count(request_id) != 0) {
            return std::nullopt;
        }
        return it->second;
    }

    /// Restores a group that restore() handed out, after its prefix was read back into device memory.
    void complete_store_read(const SequenceGroup::Ptr& sequence_group, CacheOrchestrator& cache_orchestrator) {
        const uint64_t request_id = sequence_group->get_request_id();
        const auto read = m_store_reads.find(request_id);
        OPENVINO_ASSERT(read != m_store_reads.end(), "Request ", request_id, " does not wait for a store read");
        const size_t max_processed_tokens = read->second;
        m_store_reads.erase(read);
        m_processed_tokens.erase(request_id);
        // A cancelled request may have been dropped meanwhile; it no longer needs its prefix.
        if (sequence_group->handle_stopped() || sequence_group->handle_cancelled() || sequence_group->has_finished()) {
            return;
        }
        restore_now(sequence_group, cache_orchestrator, max_processed_tokens);
    }

private:
    static void restore_now(const SequenceGroup::Ptr& sequence_group,
                            CacheOrchestrator& cache_orchestrator,
                            size_t max_processed_tokens) {
        cache_orchestrator.restore_preempted_group(sequence_group, max_processed_tokens);
        // The restore sets the max content length to the restored tokens, which would sample the already
        // generated tokens again. Keep it at the last position whose next token is already generated.
        const size_t restored = sequence_group->get_num_processed_tokens();
        const size_t generated = sequence_group->get_sequences().front()->get_generated_len();
        const size_t max_content_len = generated > 0 ? sequence_group->get_prompt_len() + generated - 1 : restored;
        if (restored > 0 && max_content_len > restored) {
            sequence_group->update_processed_tokens_num(max_content_len);
            sequence_group->preempt_tokens(max_content_len - restored);
        }
    }

    // Request id -> tokens processed before the full preemption.
    std::map<uint64_t, size_t> m_processed_tokens;
    // Request id -> tokens processed before the full preemption, for requests whose prefix is read from the store.
    std::map<uint64_t, size_t> m_store_reads;
    // Requests restore() handed out that take_store_reads() hasn't returned yet.
    std::vector<SequenceGroup::Ptr> m_pending_store_reads;
};

}  // namespace ov::genai

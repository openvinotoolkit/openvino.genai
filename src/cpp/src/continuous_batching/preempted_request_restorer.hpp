// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <limits>
#include <map>

#include "continuous_batching/cache/cache_orchestrator.hpp"
#include "sequence_group.hpp"

namespace ov::genai {

/**
 * Restores fully preempted requests from the prefix cache when they resume, so they recompute only the blocks
 * that were overwritten while they waited. Without it, a resumed request recomputes its whole context.
 * Requires prefix caching; requests with a prefix publication limit (speculative pipelines) and multi-sequence
 * groups are recomputed as before.
 */
class PreemptedRequestRestorer {
public:
    /// Records a full preemption of a group that had processed @p processed_tokens tokens.
    void on_full_preemption(const SequenceGroup::Ptr& sequence_group, size_t processed_tokens) {
        if (processed_tokens > 0 && sequence_group->num_total_seqs() == 1 &&
            sequence_group->get_sequences().front()->get_prefix_publication_limit() ==
                std::numeric_limits<size_t>::max()) {
            m_processed_tokens[sequence_group->get_request_id()] = processed_tokens;
        }
    }

    /// Restores a recorded group before the scheduler schedules it again.
    void restore(const SequenceGroup::Ptr& sequence_group, CacheOrchestrator& cache_orchestrator) {
        const auto it = m_processed_tokens.find(sequence_group->get_request_id());
        if (it == m_processed_tokens.end()) {
            return;
        }
        const size_t max_processed_tokens = it->second;
        m_processed_tokens.erase(it);
        if (sequence_group->get_num_processed_tokens() != 0 ||
            cache_orchestrator.has_block_table(sequence_group->get_sequences().front()->get_id())) {
            return;
        }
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

private:
    // Request id -> tokens processed before the full preemption.
    std::map<uint64_t, size_t> m_processed_tokens;
};

}  // namespace ov::genai

// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "speculative_decoding/continuous_batching/dflash_draft_pipeline.hpp"

namespace ov::genai {

detail::DFlashDraftWindow detail::make_dflash_draft_window(const SequenceGroup& request,
                                                           size_t target_processed_tokens,
                                                           size_t candidate_position_offset,
                                                           bool block_may_follow_prompt_rows) {
    const auto running_sequences = request.get_running_sequences();
    OPENVINO_ASSERT(running_sequences.size() == 1, "DFlash draft supports one sequence per request.");
    DFlashDraftWindow window;
    window.committed_rows = request.get_num_processed_tokens();
    // The draft KV below the committed rows stays valid while the target recomputes preempted tokens.
    window.context_rows =
        target_processed_tokens > window.committed_rows ? target_processed_tokens - window.committed_rows : 0;

    // A block follows once the context reaches the token before the seed (the last generated token). Without
    // dynamic split fuse it also waits for a window after the prompt rows, since a step then runs either prompt or
    // generation windows; dynamic split fuse schedules the rest of the prompt and the block as one window. Near
    // max_new_tokens only the candidates the target can still validate are sampled. Every block follows at least one
    // context row, which keeps the blocks of different requests apart in the packed block rows that the DFlash-2
    // convolutions run over.
    const size_t num_assistant_tokens = request.get_sampling_parameters().num_assistant_tokens.value_or(0);
    const size_t generated_len = running_sequences.front()->get_generated_len();
    const size_t max_new_tokens = request.get_max_new_tokens();
    const size_t remaining_tokens = max_new_tokens > generated_len ? max_new_tokens - generated_len : 0;
    const bool starts_after_prompt = window.committed_rows >= request.get_prompt_len();
    const bool reaches_seed =
        generated_len > 0 && window.context_rows > 0 &&
        window.committed_rows + window.context_rows == request.get_prompt_len() + generated_len - 1;
    if (num_assistant_tokens > 0 && (starts_after_prompt || block_may_follow_prompt_rows) && reaches_seed &&
        remaining_tokens > 1) {
        window.block_rows = num_assistant_tokens + candidate_position_offset;
        window.candidate_rows = std::min(num_assistant_tokens, remaining_tokens - 1);
    }
    return window;
}

size_t detail::count_target_rows_up_to_processed_length(const GeneratedSequence& target) {
    const size_t rows = target.hidden_states ? target.hidden_states.get_shape()[0] : 0;
    const size_t first_position = target.hidden_states_first_position;
    return target.num_processed_tokens > first_position ? std::min(target.num_processed_tokens - first_position, rows)
                                                        : 0;
}

UpdateRequestResult
ContinuousBatchingPipeline::ContinuousBatchingForSpeculativeDecodingImpl::update_dflash_draft_request(
    const SequenceGroup::Ptr& request,
    const GeneratedSequences& candidates,
    bool is_update_logit_processor) {
    UpdateRequestResult result{0, 0};
    const uint64_t request_id = request->get_request_id();
    std::vector<Sequence::Ptr> running_sequences = request->get_running_sequences();
    if (candidates.empty() || running_sequences.empty()) {
        return result;
    }
    OPENVINO_ASSERT(running_sequences.size() == 1 && candidates.size() == 1,
                    "DFlash draft supports one sequence per request.");
    Sequence::Ptr sequence = running_sequences.front();
    const GeneratedSequence& target = candidates.begin()->second;

    // Sync tokens: drop the rejected candidates and append the target's tokens.
    m_sampler->create_logit_processor(request_id, request->get_sampling_parameters(), request->get_prompt_ids());
    auto& logit_processor = m_sampler->get_logit_processor(request_id);
    const size_t common_len = detail::get_prefix_len(running_sequences, candidates).first;
    result.removed_tokens_cnt = detail::remove_tokens_from_sequence(sequence, common_len, logit_processor);
    result.inserted_tokens_cnt = detail::insert_tokens_to_sequence(sequence,
                                                                   target.token_ids,
                                                                   target.log_probs,
                                                                   logit_processor,
                                                                   is_update_logit_processor,
                                                                   {});
    if (is_update_logit_processor) {
        logit_processor.update_generated_len(sequence->get_generated_len());
    }
    // The target has validated the candidates the proposals came with.
    sequence->clear_draft_proposals();

    // Plan the window. It reads the target's rows up to its processed length.
    const detail::DFlashDraftWindow window = detail::make_dflash_draft_window(*request,
                                                                              target.num_processed_tokens,
                                                                              m_dflash_candidate_position_offset,
                                                                              m_dflash_block_may_follow_prompt_rows);
    const size_t hidden_rows = detail::count_target_rows_up_to_processed_length(target);
    // The per-request runner and scheduler inputs are always overwritten, so no earlier request with the
    // same id leaves them behind.
    m_model_runner->set_initial_hidden_state(request_id, ov::Tensor{});
    if (m_scheduler) {
        m_scheduler->clear_expected_num_scheduled_tokens(request_id);
    }
    request->set_num_validated_tokens(0);
    if (hidden_rows < window.context_rows) {
        // The rows no longer reach the committed positions because an earlier window did not run, and the
        // draft cannot rebuild them. The draft request stops and proposes nothing; the hook releases it at the next
        // step result, and the target continues the request without speculation.
        GENAI_WARN("Request %llu: the DFlash draft could not run its window; continuing without speculative decoding.",
                   static_cast<unsigned long long>(request_id));
        request->set_generation_status(GenerationStatus::STOP);
        return result;
    }

    // Schedule the window: its target rows, the mask placeholders, and the processed length.
    if (window.context_rows > 0) {
        auto [roi_begin, roi_end] =
            utils::make_roi(target.hidden_states.get_shape(), 0, hidden_rows - window.context_rows, hidden_rows);
        // The view keeps the owned step-result rows alive until the next draft forward reads them.
        m_model_runner->set_initial_hidden_state(request_id,
                                                 ov::Tensor(target.hidden_states, roi_begin, roi_end));
    }
    for (size_t i = 1; i < window.block_rows; ++i) {
        sequence->append_token(m_dflash_mask_token_id, 0.0f);
    }
    const size_t window_rows = window.context_rows + window.block_rows;
    if (window_rows > 0) {
        // The committed rows are the only draft KV the window builds on. The rows past what the request
        // offers by itself are asked for as extra rows, as the Eagle3 and fast-draft updates do.
        request->update_processed_tokens_num(window.committed_rows);
        const size_t base_rows = request->get_num_available_tokens_for_batching();
        if (window_rows > base_rows) {
            request->set_num_validated_tokens(window_rows - base_rows);
        } else if (m_scheduler && window_rows < base_rows) {
            // A prefill chunk: the request offers the rest of its prompt, but the target exported rows only for
            // this chunk.
            m_scheduler->set_expected_num_scheduled_tokens(request_id, window_rows);
        }
        m_dflash_draft_windows[sequence->get_id()] = window;
    }
    request->pause_generation(window_rows == 0);
    return result;
}

void ContinuousBatchingPipeline::ContinuousBatchingForSpeculativeDecodingImpl::dflash_draft_multistep() {
    bool ran_forward = false;
    // step() frees the requests that run out of KV cache, so their per-request inputs are cleared by id.
    std::vector<uint64_t> request_ids;
    request_ids.reserve(m_requests.size());
    for (const auto& request : m_requests) {
        request_ids.push_back(request->get_request_id());
    }
    if (!m_dflash_draft_windows.empty()) {
        step();
        // A step that schedules nothing returns before the forward and keeps the previous step's durations.
        ran_forward = get_metrics().scheduled_requests > 0;
    }
    for (const uint64_t request_id : request_ids) {
        m_scheduler->clear_expected_num_scheduled_tokens(request_id);
        m_model_runner->set_initial_hidden_state(request_id, ov::Tensor{});
    }

    size_t num_candidates = 0;
    size_t num_forwarded_rows = 0;
    for (auto& request : m_requests) {
        request->pause_generation(true);
        const auto running_sequences = request->get_running_sequences();
        if (running_sequences.empty()) {
            continue;
        }
        const auto window_it = m_dflash_draft_windows.find(running_sequences.front()->get_id());
        if (window_it == m_dflash_draft_windows.end()) {
            continue;
        }
        const detail::DFlashDraftWindow& window = window_it->second;
        const size_t processed_tokens = request->get_num_processed_tokens();
        const size_t forwarded_rows =
            processed_tokens > window.committed_rows ? processed_tokens - window.committed_rows : 0;
        num_forwarded_rows += forwarded_rows;
        const size_t first_candidate_row = window.context_rows + m_dflash_candidate_position_offset;
        if (forwarded_rows > first_candidate_row) {
            // The forward reached candidate rows, so the sampler removed every placeholder and appended the
            // candidates it sampled after the seed. A row source can end a block before its last candidate row.
            const size_t seed_generated_len =
                window.committed_rows + window.context_rows + 1 - request->get_prompt_len();
            num_candidates += running_sequences.front()->get_generated_len() - seed_generated_len;
        } else if (window.block_rows > 0) {
            // The sampler did not run, so the mask placeholders are still in the sequence.
            running_sequences.front()->remove_last_tokens(window.block_rows - 1);
        }
        // The next window starts at the seed: only the forwarded context rows keep their KV, and the block is
        // rewritten. The next update stops drafting if the target's rows no longer reach the committed rows.
        request->update_processed_tokens_num(std::min(processed_tokens, window.committed_rows + window.context_rows));
    }
    m_dflash_draft_windows.clear();
    // Candidates need embeddings before the next update can remove the rejected ones.
    sync_generated_embeddings();

    const float markov_head_duration =
        m_dflash_candidate_selector ? m_dflash_candidate_selector->take_inference_duration() : 0.0f;
    if (ran_forward) {
        const auto record = [](RawPerfMetrics& metrics, float duration, size_t batch_size) {
            metrics.m_durations.emplace_back(duration);
            metrics.m_inference_durations[0] += MicroSeconds(duration);
            metrics.m_batch_sizes.emplace_back(batch_size);
        };
        // The draft forward of step() is the step's backbone and counts the rows it ran, context rows included. Its
        // sampler call is the sampling, which runs the Markov head, and both count the candidates the step drafted.
        // A copy of the pipeline metrics drops the sampling duration.
        record(raw_perf_metrics, m_pipeline_metrics.inference_duration, num_forwarded_rows);
        if (m_dflash_candidate_selector && m_dflash_candidate_selector->has_markov_head()) {
            record(dflash_markov_head_perf_metrics, markov_head_duration, num_candidates);
        }
        record(dflash_sampling_perf_metrics,
               std::max(m_pipeline_metrics.sampling_duration - markov_head_duration, 0.0f),
               num_candidates);
    }
}

}  // namespace ov::genai

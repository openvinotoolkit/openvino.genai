// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "speculative_decoding/continuous_batching/draft_pipeline_hook.hpp"

#include <algorithm>
#include <chrono>

#include "logger.hpp"

namespace ov::genai {

GeneratedSequences detail::make_generated_sequences(const SequenceGroup::Ptr& request,
                                                    const SpeculationStepResult& result) {
    const std::vector<Sequence::Ptr> running = request->get_running_sequences();
    const bool is_tree_search = request->get_sampling_parameters().is_tree_search();
    GeneratedSequences generated;
    for (const SpeculationSequenceResult& sequence_result : result.sequences) {
        const auto found = std::find_if(running.begin(), running.end(), [&](const Sequence::Ptr& sequence) {
            return sequence->get_grouped_id() == sequence_result.sequence_id;
        });
        OPENVINO_ASSERT(found != running.end(),
                        "The step result of request ",
                        request->get_request_id(),
                        " names sequence ",
                        sequence_result.sequence_id,
                        ", which is not running");
        const Sequence::Ptr& sequence = *found;
        std::shared_ptr<const TreeMetaData> tree;
        if (is_tree_search) {
            // The sequence keeps the indices of its last tree, so a step without a window must report none.
            TreeMetaData snapshot = sequence->get_tree_metadata();
            snapshot.validated_indices = sequence_result.validated_indices;
            tree = std::make_shared<const TreeMetaData>(std::move(snapshot));
        }
        // The step rows are already an owned copy, so they are shared, not copied again.
        const ov::Tensor rows = sequence_result.hidden_states ? sequence_result.hidden_states
                                                              : ov::Tensor(ov::element::f32, ov::Shape{0, 1, 0});
        auto& entry = generated
                          .emplace(sequence_result.sequence_id,
                                   GeneratedSequence{sequence->get_generated_ids(),
                                                     sequence->get_generated_log_probs(),
                                                     result.num_processed_tokens,
                                                     rows,
                                                     std::move(tree),
                                                     sequence->get_draft_proposals()})
                          .first->second;
        entry.hidden_states_first_position = sequence_result.hidden_states_first_position;
    }
    return generated;
}

void detail::MainStepCounter::record(const SequenceGroup::Ptr& request,
                                     const SamplerOutput::ValidatedWindow& window,
                                     SDPerModelsPerfMetrics& perf_metrics,
                                     SpeculativeDecodingMetrics& metrics) {
    const uint64_t request_id = request->get_request_id();
    const bool is_beam_search = request->get_sampling_parameters().is_beam_search();
    size_t generated_len = 0;
    for (const Sequence::Ptr& sequence : request->get_sequences()) {
        generated_len = is_beam_search ? std::max(generated_len, sequence->get_generated_len())
                                       : generated_len + sequence->get_generated_len();
    }
    // Candidates are appended after the step result, so the delta is what the sampler generated (accepted + 1).
    size_t& recorded = m_generated_lens[request_id];
    m_generated_tokens += generated_len > recorded ? generated_len - recorded : 0;
    recorded = generated_len;

    if (window.num_candidates > 0) {
        perf_metrics.num_draft_tokens += window.num_candidates;
        perf_metrics.num_accepted_tokens += window.num_accepted;
        metrics.update_acceptance_rate(
            static_cast<int64_t>(request_id),
            100.f * static_cast<float>(window.num_accepted) / static_cast<float>(window.num_candidates));
        metrics.update_draft_accepted_tokens(static_cast<int64_t>(request_id), window.num_accepted);
    }
}

void detail::MainStepCounter::forget(uint64_t request_id) {
    m_generated_lens.erase(request_id);
}

void detail::MainStepCounter::clear() {
    m_generated_lens.clear();
}

size_t detail::MainStepCounter::generated_tokens() const {
    return m_generated_tokens;
}

ContinuousBatchingPipeline::DraftPipelineHook::DraftPipelineHook(
    std::shared_ptr<ContinuousBatchingForSpeculativeDecodingImpl> draft,
    Callbacks callbacks,
    std::function<void()> draft_forward,
    bool needs_hidden_states)
    : m_draft(std::move(draft)),
      m_callbacks(std::move(callbacks)),
      m_draft_forward(std::move(draft_forward)),
      m_needs_hidden_states(needs_hidden_states) {
    OPENVINO_ASSERT(m_draft, "A draft pipeline hook needs a draft pipeline");
    // multistep() writes m_inference_durations[0], which the SDPI constructor leaves unsized.
    m_draft->reset_draft_perf_metrics();
}

bool ContinuousBatchingPipeline::DraftPipelineHook::needs_hidden_states() const {
    return m_needs_hidden_states;
}

void ContinuousBatchingPipeline::DraftPipelineHook::register_draft_request(uint64_t request_id,
                                                                           GenerationHandle draft_handle) {
    std::lock_guard<std::mutex> lock{m_draft_handles_mutex};
    const bool inserted = m_draft_handles.emplace(request_id, std::move(draft_handle)).second;
    OPENVINO_ASSERT(inserted, "Request ", request_id, " already has a draft request");
}

void ContinuousBatchingPipeline::DraftPipelineHook::discard_draft_request(uint64_t request_id) {
    // The request must be gone before its handle drops, since dropping a live handle stops the request.
    m_draft->discard_awaiting_request(request_id);
    std::lock_guard<std::mutex> lock{m_draft_handles_mutex};
    m_draft_handles.erase(request_id);
}

bool ContinuousBatchingPipeline::DraftPipelineHook::has_draft_request(uint64_t request_id) {
    std::lock_guard<std::mutex> lock{m_draft_handles_mutex};
    return m_draft_handles.count(request_id) > 0;
}

GenerationHandle ContinuousBatchingPipeline::DraftPipelineHook::find_draft_handle(uint64_t request_id) {
    std::lock_guard<std::mutex> lock{m_draft_handles_mutex};
    const auto found = m_draft_handles.find(request_id);
    return found == m_draft_handles.end() ? nullptr : found->second;
}

void ContinuousBatchingPipeline::DraftPipelineHook::release_draft_request(uint64_t request_id) {
    GenerationHandle handle;
    {
        std::lock_guard<std::mutex> lock{m_draft_handles_mutex};
        const auto found = m_draft_handles.find(request_id);
        if (found == m_draft_handles.end()) {
            return;
        }
        handle = std::move(found->second);
        m_draft_handles.erase(found);
    }
    m_draft->finish_request(static_cast<int64_t>(request_id));
}

size_t ContinuousBatchingPipeline::DraftPipelineHook::on_request_added(const SequenceGroup::Ptr& request) {
    const uint64_t request_id = request->get_request_id();
    if (!find_draft_handle(request_id)) {
        return request->get_num_processed_tokens();
    }
    // Alignment runs first, because strategies restore and rewind the draft copy while it is awaiting.
    const size_t prefix = m_callbacks.align_restored_prefix ? m_callbacks.align_restored_prefix(request)
                                                            : request->get_num_processed_tokens();
    m_draft->pull_awaiting_request(request_id);
    return prefix;
}

void ContinuousBatchingPipeline::DraftPipelineHook::on_request_removed(uint64_t request_id, GenerationStatus) {
    release_draft_request(request_id);
    // A later request with the same id must not look ahead of its prefill.
    m_drafted.erase(request_id);
    m_metrics.finish_request(static_cast<int64_t>(request_id));
    m_step_counter.forget(request_id);
}

void ContinuousBatchingPipeline::DraftPipelineHook::on_pipeline_failed(std::exception_ptr error) noexcept {
    m_draft->fail_pipeline(std::move(error));
    m_drafted.clear();
    m_step_counter.clear();
    std::lock_guard<std::mutex> lock{m_draft_handles_mutex};
    m_draft_handles.clear();
}

void ContinuousBatchingPipeline::DraftPipelineHook::before_forward() {
    if (m_callbacks.before_main_forward) {
        m_callbacks.before_main_forward();
    }
}

void ContinuousBatchingPipeline::DraftPipelineHook::on_step_result(const SequenceGroup::Ptr& request,
                                                                   const SpeculationStepResult& result) {
    const uint64_t request_id = request->get_request_id();
    m_step_counter.record(request, result.window, m_perf_metrics, m_metrics);

    const GenerationHandle handle = find_draft_handle(request_id);
    if (!handle) {
        return;
    }
    const GenerationStatus status = handle->get_status();
    // The main request goes on alone when its draft ran out of KV cache or stopped; a finished main request leaves
    // nothing to draft.
    if (status == GenerationStatus::IGNORED || status == GenerationStatus::STOP || request->has_finished()) {
        if (status == GenerationStatus::IGNORED && !request->has_finished()) {
            GENAI_WARN("Request %llu: the draft model ran out of KV cache; continuing without speculative decoding.",
                       static_cast<unsigned long long>(request_id));
        }
        release_draft_request(request_id);
        return;
    }
    // The draft keeps its tokens until the main has its first one; the next sync checks them against it.
    if (is_draft_ahead_of_prefill(request)) {
        return;
    }
    m_draft->update_request(request_id, detail::make_generated_sequences(request, result));
    m_draft->sync_generated_embeddings();
    if (m_callbacks.after_draft_sync) {
        m_callbacks.after_draft_sync(request, result);
    }
}

bool ContinuousBatchingPipeline::DraftPipelineHook::is_draft_ahead_of_prefill(const SequenceGroup::Ptr& request) const {
    for (const Sequence::Ptr& sequence : request->get_running_sequences()) {
        if (sequence->get_generated_len() > 0) {
            return false;
        }
    }
    const auto drafted = m_drafted.find(request->get_request_id());
    if (drafted == m_drafted.end()) {
        return false;
    }
    return std::any_of(drafted->second.begin(), drafted->second.end(), [](const auto& sequence) {
        return !sequence.second.token_ids.empty();
    });
}

void ContinuousBatchingPipeline::DraftPipelineHook::prepare_proposals(const std::vector<SequenceGroup::Ptr>&) {
    m_drafted.clear();
    m_counts_draft_step = false;
    {
        // A step with no draft copies runs no draft forward.
        std::lock_guard<std::mutex> lock{m_draft_handles_mutex};
        if (m_draft_handles.empty()) {
            return;
        }
    }

    const auto start = std::chrono::steady_clock::now();
    const size_t recorded = m_draft->raw_perf_metrics.m_durations.size();
    if (m_draft_forward) {
        m_draft_forward();
    } else {
        m_draft->multistep();
    }
    m_drafted = m_draft->get_generated_requests();
    const float duration = PerfMetrics::get_microsec(std::chrono::steady_clock::now() - start);
    m_metrics.draft_duration += duration / 1e6;
    m_draft_microseconds += duration;

    // Count only the steps the draft recorded, so the parts a DFlash draft records line up with its steps.
    if (m_draft->raw_perf_metrics.m_durations.size() > recorded) {
        RawPerfMetrics& draft_step_metrics = m_perf_metrics.draft_step_metrics.raw_metrics;
        draft_step_metrics.m_durations.emplace_back(duration);
        draft_step_metrics.m_batch_sizes.push_back(0);
        draft_step_metrics.m_inference_durations[0] += MicroSeconds(duration);
        m_counts_draft_step = true;
    }
}

SpeculationProposal ContinuousBatchingPipeline::DraftPipelineHook::propose_candidates(const SequenceGroup::Ptr& request,
                                                                                      const Sequence::Ptr& sequence,
                                                                                      size_t max_candidates) {
    const uint64_t request_id = request->get_request_id();
    const auto drafted_request = m_drafted.find(request_id);
    if (drafted_request == m_drafted.end()) {
        return {};
    }
    auto drafted_sequence = drafted_request->second.find(sequence->get_grouped_id());
    // The draft tree search keeps a forked survivor, whose grouped id differs from the main sequence's.
    if (drafted_sequence == drafted_request->second.end() && drafted_request->second.size() == 1 &&
        request->get_running_sequences().size() == 1) {
        drafted_sequence = drafted_request->second.begin();
    }
    if (drafted_sequence == drafted_request->second.end()) {
        return {};
    }
    const GeneratedSequence& drafted = drafted_sequence->second;
    const size_t generated_len = sequence->get_generated_len();
    if (drafted.token_ids.size() <= generated_len) {
        return {};
    }

    SpeculationProposal proposal;
    const size_t available = drafted.token_ids.size() - generated_len;
    if (drafted.tree_metadata) {
        // Cutting a tree would leave its mask and positions wrong.
        OPENVINO_ASSERT(available <= max_candidates,
                        "The draft tree for sequence ",
                        sequence->get_id(),
                        " of request ",
                        request_id,
                        " has ",
                        available,
                        " candidates, more than the limit of ",
                        max_candidates);
        proposal.tree = drafted.tree_metadata;
    }
    const size_t count = std::min(available, max_candidates);
    const auto begin = static_cast<std::ptrdiff_t>(generated_len);
    const auto end = static_cast<std::ptrdiff_t>(generated_len + count);
    proposal.tokens.assign(drafted.token_ids.begin() + begin, drafted.token_ids.begin() + end);
    proposal.log_probs.assign(drafted.log_probs.begin() + begin, drafted.log_probs.begin() + end);
    if (!drafted.draft_proposals.empty()) {
        proposal.draft_proposals.assign(drafted.draft_proposals.begin() + begin,
                                        drafted.draft_proposals.begin() + end);
    }

    m_metrics.update_draft_generated_len(static_cast<int64_t>(request_id), count);
    if (m_counts_draft_step) {
        m_perf_metrics.draft_step_metrics.raw_metrics.m_batch_sizes.back() += count;
    }
    return proposal;
}

SDPerModelsPerfMetrics ContinuousBatchingPipeline::DraftPipelineHook::perf_metrics() const {
    SDPerModelsPerfMetrics metrics = m_perf_metrics;
    metrics.draft_model_metrics.raw_metrics = m_draft->raw_perf_metrics;
    metrics.draft_markov_head_metrics.raw_metrics = m_draft->dflash_markov_head_perf_metrics;
    metrics.draft_sampling_metrics.raw_metrics = m_draft->dflash_sampling_perf_metrics;
    return metrics;
}

SpeculativeDecodingMetrics ContinuousBatchingPipeline::DraftPipelineHook::get_metrics() const {
    return m_metrics;
}

void ContinuousBatchingPipeline::DraftPipelineHook::reset_perf_metrics() {
    m_perf_metrics = SDPerModelsPerfMetrics();
    m_metrics.drop_finished_requests();
    m_draft->reset_draft_perf_metrics();
}

void ContinuousBatchingPipeline::DraftPipelineHook::drop_finished_requests() {
    m_metrics.drop_finished_requests();
}

double ContinuousBatchingPipeline::DraftPipelineHook::draft_microseconds() const {
    return m_draft_microseconds;
}

size_t ContinuousBatchingPipeline::DraftPipelineHook::generated_tokens() const {
    return m_step_counter.generated_tokens();
}

}  // namespace ov::genai

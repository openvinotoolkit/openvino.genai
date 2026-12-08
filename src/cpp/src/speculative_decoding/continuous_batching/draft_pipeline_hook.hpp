// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

#include "continuous_batching/speculation_hook.hpp"
#include "openvino/genai/continuous_batching_pipeline.hpp"
#include "openvino/genai/generation_handle.hpp"
#include "openvino/genai/speculative_decoding/perf_metrics.hpp"
#include "speculative_decoding/continuous_batching/pipeline_impl.hpp"
#include "speculative_decoding/speculative_decoding_metrics.hpp"

namespace ov::genai {

namespace detail {
/// @brief The main-to-draft hand-off: the main tokens and rows of request, as the draft update_request() takes them.
GeneratedSequences make_generated_sequences(const SequenceGroup::Ptr& request, const SpeculationStepResult& result);

/// @brief Counts the tokens the main model generated and the windows it accepted; every draft-side hook needs both.
class MainStepCounter {
public:
    void record(const SequenceGroup::Ptr& request,
                const SamplerOutput::ValidatedWindow& window,
                SDPerModelsPerfMetrics& perf_metrics,
                SpeculativeDecodingMetrics& metrics);
    void forget(uint64_t request_id);
    void clear();
    size_t generated_tokens() const;

private:
    size_t m_generated_tokens = 0;
    // The generated length of each request at its last step result.
    std::map<uint64_t, size_t> m_generated_lens;
};
}  // namespace detail

/// @brief The draft-side metrics a speculative forwarder reads from the hook that proposes its candidates.
/// All of them are read on the main step thread or after it stops.
class IDraftMetrics {
public:
    virtual ~IDraftMetrics() = default;
    virtual SDPerModelsPerfMetrics perf_metrics() const = 0;
    virtual SpeculativeDecodingMetrics get_metrics() const = 0;
    /// @brief Starts new per-generate draft metrics; the cumulative counters below keep running.
    virtual void reset_perf_metrics() = 0;
    /// @brief Drops the per-request rows kept for the debug summary once it has printed.
    virtual void drop_finished_requests() = 0;
    // Cumulative since construction; the forwarder diffs them around one main step.
    virtual double draft_microseconds() const = 0;
    virtual size_t generated_tokens() const = 0;
};

/// @brief Runs a draft pipeline around the steps of a main pipeline in validation mode.
/// register_draft_request(), discard_draft_request() and has_draft_request() may run on any thread, the rest on the
/// main step thread.
class ContinuousBatchingPipeline::DraftPipelineHook final : public ISpeculationHook, public IDraftMetrics {
public:
    /// @brief Strategy work around the draft; an empty member keeps the fast-draft behavior.
    struct Callbacks {
        /// @brief Aligns the awaiting draft copy with the restored main request; returns at most its processed tokens.
        /// It runs under the main pipeline's awaiting lock, so it must not call back into the main pipeline.
        std::function<size_t(const SequenceGroup::Ptr& request)> align_restored_prefix;
        /// @brief After the draft took the main tokens of request, before the next draft forward.
        std::function<void(const SequenceGroup::Ptr& request, const SpeculationStepResult& result)> after_draft_sync;
        /// @brief Before the main forward; joins work on the main KV cache.
        std::function<void()> before_main_forward;
    };

    /// @param draft_forward Replaces draft->multistep() when set, so tests run without a model.
    /// @param needs_hidden_states What needs_hidden_states() reports; the main exports Window rows when true.
    DraftPipelineHook(std::shared_ptr<ContinuousBatchingForSpeculativeDecodingImpl> draft,
                      Callbacks callbacks,
                      std::function<void()> draft_forward = {},
                      bool needs_hidden_states = false);

    bool needs_hidden_states() const override;

    /// @brief Registers the draft copy the caller added to the draft pipeline; call it before adding the main request.
    void register_draft_request(uint64_t request_id, GenerationHandle draft_handle);
    /// @brief Removes the awaiting draft copy of a request whose main add_request() failed.
    void discard_draft_request(uint64_t request_id);
    /// @brief True while a draft copy of the request is registered.
    bool has_draft_request(uint64_t request_id);

    size_t on_request_added(const SequenceGroup::Ptr& request) override;
    void on_request_removed(uint64_t request_id, GenerationStatus status) override;
    void on_pipeline_failed(std::exception_ptr error) noexcept override;
    void before_forward() override;
    void on_step_result(const SequenceGroup::Ptr& request, const SpeculationStepResult& result) override;
    void prepare_proposals(const std::vector<SequenceGroup::Ptr>& requests) override;
    SpeculationProposal propose_candidates(const SequenceGroup::Ptr& request,
                                           const Sequence::Ptr& sequence,
                                           size_t max_candidates) override;

    SDPerModelsPerfMetrics perf_metrics() const override;
    SpeculativeDecodingMetrics get_metrics() const override;
    void reset_perf_metrics() override;
    void drop_finished_requests() override;
    double draft_microseconds() const override;
    size_t generated_tokens() const override;

private:
    /// @brief Null for a request that runs on the main pipeline alone.
    GenerationHandle find_draft_handle(uint64_t request_id);
    /// @brief Finishes the draft request before its handle drops, since dropping a live handle stops the request.
    void release_draft_request(uint64_t request_id);
    /// @brief True when the draft finished the prompt and generated tokens while the main still prefills it.
    /// Syncing then strips those tokens, and the unpaused draft forwards a position that holds no token.
    bool is_draft_ahead_of_prefill(const SequenceGroup::Ptr& request) const;

    std::shared_ptr<ContinuousBatchingForSpeculativeDecodingImpl> m_draft;
    Callbacks m_callbacks;
    std::function<void()> m_draft_forward;
    bool m_needs_hidden_states;
    // register_draft_request(), discard_draft_request() and has_draft_request() run on the caller's thread.
    std::mutex m_draft_handles_mutex;
    std::map<uint64_t, GenerationHandle> m_draft_handles;
    // The draft's tokens after the last prepare_proposals().
    GeneratedRequests m_drafted;
    // True when the last prepare_proposals() pushed a draft_step_metrics entry; propose_candidates() adds to it.
    bool m_counts_draft_step = false;
    SDPerModelsPerfMetrics m_perf_metrics;
    SpeculativeDecodingMetrics m_metrics;
    double m_draft_microseconds = 0;
    // Touched only on the main step thread.
    detail::MainStepCounter m_step_counter;
};

}  // namespace ov::genai

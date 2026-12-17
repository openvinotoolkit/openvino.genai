// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "continuous_batching/paged_kv_view.hpp"
#include "continuous_batching/pipeline_impl.hpp"
#include "continuous_batching/speculation_hook.hpp"
#include "model_desc.hpp"
#include "openvino/genai/continuous_batching_pipeline.hpp"
#include "openvino/runtime/infer_request.hpp"
#include "speculative_decoding/continuous_batching/draft_pipeline_hook.hpp"

namespace ov::genai {

/// @brief Drafts with an assistant model that reads the main model's paged K/V in place (Gemma4 MTP), one greedy
/// sequence at a time on the main step thread. The assistant is converted to paged attention as a draft model, so it
/// never writes the caches.
class ContinuousBatchingPipeline::SharedKvAssistantHook final : public ISpeculationHook, public IDraftMetrics {
public:
    /// @brief What the hook reads from the main pipeline; the callbacks run on the main step thread.
    struct MainAccess {
        std::function<PagedKvView(uint64_t request_id, const std::vector<size_t>& layer_ids)> kv_view;
        /// @brief The f32 token embedding the main model gives token_id.
        std::function<ov::Tensor(int64_t token_id)> embed_token;
        /// @brief The main cache layers by layer id; only element types and shapes past axis 0 count.
        std::vector<PagedKvLayer> kv_layers;
        size_t max_num_batched_tokens = 0;
    };

    SharedKvAssistantHook(ov::InferRequest assistant, MainAccess main);

    /// @brief Converts and compiles the assistant of assistant_desc for main, which must outlive the hook.
    static std::shared_ptr<SharedKvAssistantHook> create(ContinuousBatchingImpl& main,
                                                         const ModelDesc& main_desc,
                                                         const ModelDesc& assistant_desc);
    /// @brief Throws for a main pipeline whose K/V the assistant cannot read in place.
    static void validate_pipeline(const SchedulerConfig& main_scheduler_config,
                                  const std::string& main_device,
                                  const std::string& assistant_device);
    /// @brief Keeps an existing last_hidden_state or hidden_states output, else names mtp_last_hidden_state
    /// last_hidden_state, else exports the lm_head input as last_hidden_state.
    static void expose_hidden_state_output(const std::shared_ptr<ov::Model>& main_model);

    /// @brief Throws for a request the assistant cannot draft for.
    void validate_request(const GenerationConfig& config) const;

    bool needs_hidden_states() const override;
    void on_request_removed(uint64_t request_id, GenerationStatus status) override;
    void on_pipeline_failed(std::exception_ptr error) noexcept override;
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
    struct CacheBinding {
        std::string key_port;
        std::string value_port;
        // Index into m_source_layers.
        size_t view_index = 0;
    };

    /// @brief Binds each assistant cache port to the last main layer of the same cache shape; asserts equal precision.
    void match_source_layers();
    void bind_caches(const PagedKvView& view);
    /// @brief One assistant step after token_id; returns its greedy token and moves hidden_row to the assistant's.
    int64_t infer_step(int64_t token_id, std::vector<float>& hidden_row);

    ov::InferRequest m_assistant;
    MainAccess m_main;
    size_t m_embedding_size = 0;
    size_t m_hidden_size = 0;
    std::vector<size_t> m_source_layers;
    std::vector<CacheBinding> m_bindings;
    // The main hidden row that produced each request's last token, an owned copy.
    std::map<uint64_t, std::vector<float>> m_hidden_rows;
    // True once this step's draft_step_metrics entry exists; propose_candidates() adds to it.
    bool m_step_entry_open = false;
    detail::MainStepCounter m_step_counter;
    SDPerModelsPerfMetrics m_perf_metrics;
    SpeculativeDecodingMetrics m_metrics;
    double m_draft_microseconds = 0;
};

}  // namespace ov::genai

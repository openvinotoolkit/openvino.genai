// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <unordered_set>

#include "continuous_batching/pipeline_base.hpp"

#include "openvino/genai/lora_adapter.hpp"
#include "continuous_batching/cache/cache_eviction.hpp"
#include "continuous_batching/cache/hidden_state_cache.hpp"
#include "continuous_batching/paged_kv_view.hpp"
#include "continuous_batching/step_hook.hpp"
#include "continuous_batching/speculation_hook.hpp"
#include "visual_language/inputs_embedder.hpp"

namespace ov::genai {

void prepare_model_for_paged_attention(const std::shared_ptr<ov::Model>& model,
                                       const SchedulerConfig& scheduler_config);

class ContinuousBatchingPipeline::ContinuousBatchingImpl : public ContinuousBatchingPipeline::IContinuousBatchingPipeline {
protected:
    std::shared_ptr<ContinuousBatchingScheduler> m_scheduler;
    std::shared_ptr<ModelRunner> m_model_runner;
    // Not owning: it must not keep the caches alive past Scheduler::release().
    std::weak_ptr<CacheOrchestrator> m_cache_orchestrator;
    // Only for models exporting intermediate hidden states, with prefix caching on.
    std::unique_ptr<HiddenStateCache> m_hidden_state_cache;
    std::optional<AdapterController> m_adapter_controller;
    std::shared_ptr<Sampler> m_sampler;

    // current requests to process
    std::vector<SequenceGroup::Ptr> m_requests;
    // requests added to the pipeline that will be added to m_requests in the next iteration
    std::vector<SequenceGroup::Ptr> m_awaiting_requests;
    // Mutex protecting access to m_awaiting_requests, so add_request and step methods can be called from different threads
    std::mutex m_awaiting_requests_mutex;
    std::exception_ptr m_failure;

    std::map<size_t, CacheEvictionAlgorithm> m_seq_group_id_to_cache_eviction_algo_map;

    static const size_t AVG_CACHE_USAGE_WINDOW_SIZE_IN_STEPS = 1000;
    std::deque<float> m_previous_step_cache_usages;

    // for perf metrics
    size_t m_batch_size = 0; // stored number of processed tokens on last step

    // flag to enable validation mode for sampler
    bool m_is_validation_mode_enabled = false;

    size_t m_num_decoder_layers = 0;

    // Vocabulary size of the "logits" output, 0 if it is dynamic.
    size_t m_vocab_size = 0;

    // Pre-allocated per-layer storages for the per-token cache re-rotation deltas used in cache eviction case
    std::vector<ov::Tensor> m_rotation_deltas_stores;

    std::map<size_t, std::vector<std::set<size_t>>> m_previous_evicted_block_logical_indices_per_sequence;
    std::map<size_t, size_t> m_previous_num_blocks_before_eviction_per_sequence;

    std::vector<std::map<size_t, std::vector<size_t>>> m_current_step_rotated_block_indices_per_sequence;
    std::vector<ov::Tensor> m_current_step_rotation_deltas;

    std::shared_ptr<ov::genai::CacheRotationCalculator> m_cache_rotation_calculator;

    // Model-specific step work (LFM3-Omni speech frames), or the omni streamer hook installed by the first
    // generate_with_omni_streamer() call; null otherwise.
    std::shared_ptr<IStepHook> m_step_hook;
    // Proposes the candidates of each next validation window; null otherwise.
    std::shared_ptr<ISpeculationHook> m_speculation_hook;
    // Ids of the requests m_speculation_hook got through on_request_added() and has not seen removed yet.
    std::unordered_set<uint64_t> m_speculation_requests;
    // m_speculation_hook->needs_hidden_states() as asked at install.
    bool m_speculation_needs_hidden_states = false;


#ifdef DEBUG_CACHE_STATE_DUMP
    size_t step_count = 0;
#endif

    // used by tests only
    ContinuousBatchingImpl() = default;

    void initialize_pipeline(std::shared_ptr<ov::Model> model,
                             const SchedulerConfig& scheduler_config,
                             const std::string& device,
                             const ov::AnyMap& plugin_config);

    /**
     * Pulls requests from awaiting queue to running queue
     * Should be called within each call of step()
     */
    virtual void _pull_awaiting_requests();

    /**
     * Releases non-running (finished, dropped or OOM) requests from running queue
     */
    void _free_non_running_requests();

    /**
     * Sets load_time and commits perf metrics onto the request's GenerationStream.
     * Must run before any terminal/echo notification so readers never observe stale metrics.
     */
    void _commit_perf_metrics(const SequenceGroup::Ptr& request);

    /**
     * Handles 'echo' generation parameter
     */
    void _fill_prompt_log_probs(std::vector<SequenceGroup::Ptr>& sequence_groups, ov::Tensor& logits);

    /**
     * Performs KV cache eviction is enabled / required
     */
    void _maybe_evict_cache_blocks(const SchedulerConfig& sched_config, const ContinuousBatchingScheduler::Output& scheduler_output);


    void _register_step_cache_usage(float step_cache_usage);
    void _reset_cache_usage_statistics();
    float _get_current_running_average_cache_usage() const;
    void _compute_cache_rotation_data(const std::vector<SequenceGroup::Ptr>& sequence_groups, const ContinuousBatchingScheduler::Output& scheduler_output);
    void _prepare_rotation_data_storage(const SchedulerConfig& normalized_config, size_t embedding_size);
    void _set_adaptive_rkv_diversity_blocks(const SchedulerConfig& sched_config, const ContinuousBatchingScheduler::Output& scheduler_output);

    /// Switches to embeddings inputs; without m_inputs_embedder a step hook supplies every input and position id.
    void _init_embeddings_inputs();

    void _validate_linear_verifier_constraints() const;

    /// Reserves LA live + scratch rows for speculative verification.
    void _reserve_linear_attention_scratch();

    /// Publishes canonical completed COW rows after successful non-speculative inference.
    void _publish_completed_cache_blocks(const ContinuousBatchingScheduler::Output& scheduler_output);

    /// Caches the intermediate hidden states of the full blocks each scheduled sequence completed.
    void _cache_completed_hidden_state_blocks(const ContinuousBatchingScheduler::Output& scheduler_output);

    /// Restores KV only up to the prefix m_hidden_state_cache covers, and replays its hidden states.
    void _restore_prefix_with_hidden_states(const SequenceGroup::Ptr& group);

    virtual bool _can_publish_kv_only_completed_blocks() const {
        return true;
    }

    /// Commits speculative LA checkpoint transactions after sampling.
    virtual void _commit_linear_attention_checkpoint_transactions(ContinuousBatchingScheduler::Output& scheduler_output,
                                                                  const SamplerOutput& sampler_output);

    /// Mirrors the scheduler's cumulative speculative LA counters into the pipeline metrics.
    void _publish_linear_attention_pool_metric();

    /// Returns borrowed LA rows of every scheduled sequence to the pool (used on the failure path).
    void _release_linear_attention_borrowed_rows(const ContinuousBatchingScheduler::Output& scheduler_output);

    void _fail_pipeline(std::exception_ptr error) noexcept;
    void _throw_if_failed() const;
    /// Lets m_model_runner ask per request what to export; the rule reads m_step_hook on every call.
    void _install_hidden_state_export_policy();
    /// What m_model_runner exports for request: Accumulate for return_omni_outputs, else the step hook's answer.
    HiddenStateExport _hidden_state_export_of(const SequenceGroup& request) const;
    /// The caller holds m_awaiting_requests_mutex.
    void _install_step_hook_locked(std::shared_ptr<IStepHook> hook);
    /// Installs the omni streamer hook unless a hook is installed, and returns the installed hook.
    std::shared_ptr<IStepHook> _install_omni_streamer_hook();
    /// What m_model_runner exports for request: Accumulate for return_omni_outputs, else the step hook's answer.
    HiddenStateExport _hidden_state_export_of(const SequenceGroup& request) const;
    void _step();
    /// Tells m_speculation_hook what the main model ran for each request scheduled in this step.
    void _report_step_results(const ContinuousBatchingScheduler::Output& scheduler_output,
                              const std::unordered_map<uint64_t, SamplerOutput::ValidatedWindow>& validated_windows);
    /// Appends the hook's candidates to requests scheduled in this step without a pending window.
    void _append_proposed_candidates(const ContinuousBatchingScheduler::Output& scheduler_output);
    /// The largest window the hook may fill for a sequence with generated_len tokens.
    size_t _max_candidates(const SequenceGroup& request, size_t generated_len) const;
    /// Moves the processed prefix of a request that no step has scheduled yet back to at most processed_tokens.
    /// Returns false when a linear-attention re-restore ran out of memory; the request then carries the error.
    bool _rewind_awaiting_request_prefix(const SequenceGroup::Ptr& request, size_t processed_tokens);
    /// Frees the blocks of a request that no step has scheduled yet and restores its prefix up to ceiling.
    virtual void _restore_awaiting_request_prefix(const SequenceGroup::Ptr& request, size_t ceiling);

    virtual void drop_requests();

    /// Ends the step state of request once, if it has one.
    void _end_step_state(const SequenceGroup::Ptr& request, GenerationStatus status);
    /// Tells m_speculation_hook once that a pulled request is removed; awaiting requests were never added.
    void _end_speculation_request(const SequenceGroup::Ptr& request, GenerationStatus status);

    /// Requests with step state that sample in this step, without a stopped or cancelled handle.
    std::vector<SequenceGroup::Ptr> _collect_step_requests() const;

    /// Checks the step hook's outcomes against its requests and applies their next inputs and endings.
    /// @return Requests failed by an outcome with an error, kept until the end of the step.
    std::vector<SequenceGroup::Ptr> _apply_request_outcomes(const std::vector<SequenceGroup::Ptr>& requests,
                                                            std::vector<IStepHook::RequestOutcome> outcomes,
                                                            SamplerOutput& sampler_output);

    /// Frees the blocks of a failed request and ends it in both hooks. Keeps the first error and logs each one.
    void _end_failed_request(const SequenceGroup::Ptr& request, const char* action, std::exception_ptr& first_error);

    /// Frees and removes the requests a step hook failed in this step, then rethrows the first cleanup error.
    void _release_failed_requests(const std::vector<SequenceGroup::Ptr>& failed);

    /// Applies a model's ending to request; finished sequences go to sampler_output.m_dropped_sequences.
    void _apply_model_ending(const SequenceGroup::Ptr& request,
                             const IStepHook::Ending& ending,
                             SamplerOutput& sampler_output);

    /// add_request() with the step hook payload of the request; a non-null payload must be taken by the step hook.
    GenerationHandle _add_request(uint64_t request_id,
                                  const ov::Tensor& input_ids,
                                  const GenerationConfig& sampling_params,
                                  std::optional<ov::Tensor> prompt_ids,
                                  std::optional<std::unordered_map<std::string, ov::Tensor>> lm_extra_inputs,
                                  std::shared_ptr<StepRequestPayload> step_payload);

public:
    ContinuousBatchingImpl(const std::shared_ptr<ov::Model>& model,
                           const Tokenizer& tokenizer,
                           const SchedulerConfig& scheduler_config,
                           const std::string& device,
                           const ov::AnyMap& properties,
                           const ov::genai::GenerationConfig& generation_config,
                           bool is_validation_mode_enabled = false);

    ContinuousBatchingImpl(const std::shared_ptr<ov::Model>& model,
                           std::shared_ptr<InputsEmbedder> inputs_embedder,
                           const Tokenizer& tokenizer,
                           const SchedulerConfig& scheduler_config,
                           const std::string& device,
                           const ov::AnyMap& properties,
                           const ov::genai::GenerationConfig& generation_config,
                           bool is_validation_mode_enabled = false);

    virtual ~ContinuousBatchingImpl();

    GenerationHandle add_request(uint64_t request_id,
                                 const ov::Tensor& input_ids,
                                 const ov::genai::GenerationConfig& sampling_params,
                                 std::optional<ov::Tensor> prompt_ids = std::nullopt,
                                 std::optional<std::unordered_map<std::string, ov::Tensor>> lm_extra_inputs = std::nullopt) override;

    GenerationHandle add_request(uint64_t request_id,
                                 const std::string& prompt,
                                 const ov::genai::GenerationConfig& sampling_params) override;

    bool has_non_finished_requests() override;

    // Removes a request that add_request() queued and no step has pulled yet.
    void discard_awaiting_request(uint64_t request_id);

    virtual bool supports_embedding_prefix_verification() const {
        return m_speculation_hook != nullptr;
    }

    virtual void initialize_prefix_cache(const SequenceGroup::Ptr& group) {
        if (!m_scheduler->get_config().enable_prefix_caching) {
            return;
        }
        if (m_hidden_state_cache && _hidden_state_export_of(*group) == HiddenStateExport::Accumulate) {
            _restore_prefix_with_hidden_states(group);
        } else {
            m_scheduler->restore_cached_blocks(group);
        }
    }

    void step() override;

    /// @brief Installs write-once step work, which supplies all embeddings and position ids without an inputs embedder.
    /// Prefers "hidden_states" to "last_hidden_state"; throws if a hook exists, requests are queued or neither exists.
    void set_step_hook(std::shared_ptr<IStepHook> hook);

    /// @brief Installs write-once draft proposals; needs validation mode. Call it before the first step or on the
    /// thread that drives step().
    void set_speculation_hook(std::shared_ptr<ISpeculationHook> hook);

    /// @brief The token embedding of a model with embedding inputs, else null.
    EmbeddingsModel::Ptr get_embedding_model() const;

    /// @brief The main infer request's tensor called name; the Eagle3 tree KV reorder binds caches through it.
    ov::Tensor get_tensor_by_name(const std::string& name);

    /// @brief The live paged K/V of layer_ids for request_id, whose past_len is its processed token count.
    /// Needs one running sequence and no cache eviction; call it on the thread that drives step().
    PagedKvView get_paged_kv_view(uint64_t request_id, const std::vector<size_t>& layer_ids);

    /**
     * input_ids is a batch of input ids for generation, which can be either raw prompts or already encoded token ids,
     * depending on the pipeline configuration. prompt_ids is an optional batch of prompt ids, which represents the
     * token IDs of the prompt portion for each sequence in the batch.
     */
    std::vector<EncodedGenerationResult>
    generate(const std::vector<ov::Tensor>& input_ids,
             const std::vector<GenerationConfig>& sampling_params,
             const StreamerVariant& streamer,
             const std::optional<std::vector<std::pair<ov::Tensor, std::optional<int64_t>>>>& position_ids_list = std::nullopt,
             const std::optional<std::vector<ov::Tensor>>& prompt_ids = std::nullopt,
             const std::optional<std::vector<std::unordered_map<std::string, ov::Tensor>>>& lm_extra_inputs_list = std::nullopt) override;

    std::vector<EncodedGenerationResult> generate_with_omni_streamer(
        const std::vector<ov::Tensor>& input_ids,
        const std::vector<GenerationConfig>& sampling_params,
        const StreamerVariant& streamer,
        std::shared_ptr<OmniStreamerBase> omni_streamer,
        const std::optional<std::vector<std::pair<ov::Tensor, std::optional<int64_t>>>>& position_ids_list = std::nullopt,
        const std::optional<std::vector<ov::Tensor>>& prompt_ids = std::nullopt,
        const std::optional<std::vector<std::unordered_map<std::string, ov::Tensor>>>& lm_extra_inputs_list = std::nullopt,
        const std::vector<std::shared_ptr<StepRequestPayload>>& step_payloads = {}) override;

    /**
     * Updates LoRA adapters for current generation call
     */
    void set_adapters(const std::optional<AdapterConfig>& adapters);

    std::vector<SequenceGroup::Ptr> get_awaiting_requests();
};
} // namespace ov::genai

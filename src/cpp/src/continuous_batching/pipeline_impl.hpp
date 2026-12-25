// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "continuous_batching/pipeline_base.hpp"

#include "openvino/genai/lora_adapter.hpp"
#include "continuous_batching/cache/cache_eviction.hpp"
#include "continuous_batching/cache/hidden_state_cache.hpp"
#include "continuous_batching/step_embed_feedback.hpp"
#include "visual_language/inputs_embedder.hpp"

namespace ov::genai {

void prepare_model_for_paged_attention(const std::shared_ptr<ov::Model>& model,
                                       const SchedulerConfig& scheduler_config);

class ContinuousBatchingPipeline::ContinuousBatchingImpl : public ContinuousBatchingPipeline::IContinuousBatchingPipeline {
protected:
    std::shared_ptr<ContinuousBatchingScheduler> m_scheduler;
    std::shared_ptr<ModelRunner> m_model_runner;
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
    // the validation windows that the last step validated, by request id
    std::unordered_map<uint64_t, SamplerOutput::ValidatedWindow> m_validated_windows;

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

    // Optional post-sample embedding feedback hook for embedding-input models without a VLM InputsEmbedder.
    PostSampleEmbedCallback m_post_sample_embed_cb;
    std::set<int64_t> m_suppressed_token_ids;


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
    void _invoke_post_sample_embed_callback(const ContinuousBatchingScheduler::Output& scheduler_output);
    void _step();

    virtual void drop_requests();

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

    // Constructor for embedding-input models driven by a custom per-step feedback callback
    // (no VLM InputsEmbedder required; e.g. Qwen3-TTS PagedAttention talker).
    ContinuousBatchingImpl(const std::shared_ptr<ov::Model>& model,
                           const Tokenizer& tokenizer,
                           const SchedulerConfig& scheduler_config,
                           const std::string& device,
                           const ov::AnyMap& properties,
                           const ov::genai::GenerationConfig& generation_config,
                           PostSampleEmbedCallback post_sample_embed_cb,
                           std::set<int64_t> suppressed_token_ids = {},
                           bool enable_hidden_state_export = true);

    virtual ~ContinuousBatchingImpl();

    void set_post_sample_embed_callback(PostSampleEmbedCallback callback) {
        m_post_sample_embed_cb = std::move(callback);
    }

    // Adds an embedding-input request directly with explicit position_ids (bypasses VLM InputsEmbedder).
    GenerationHandle add_request_with_embeddings(uint64_t request_id,
                                                 const ov::Tensor& inputs_embeds,
                                                 const ov::Tensor& position_ids,
                                                 const ov::genai::GenerationConfig& sampling_params,
                                                 std::optional<int64_t> rope_delta = std::nullopt,
                                                 std::optional<ov::Tensor> prompt_ids = std::nullopt);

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

    virtual void generate_candidates_for_prompt_lookup();

    virtual bool supports_embedding_prefix_verification() const {
        return false;
    }

    virtual void initialize_prefix_cache(const SequenceGroup::Ptr& group) {
        if (!m_scheduler->get_config().enable_prefix_caching) {
            return;
        }
        if (m_hidden_state_cache && group->get_sampling_parameters().return_omni_outputs) {
            _restore_prefix_with_hidden_states(group);
        } else {
            m_scheduler->restore_cached_blocks(group);
        }
    }

    virtual bool sync_embeddings_after_candidates() const {
        return !m_is_validation_mode_enabled;
    }

    void step() override;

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
        const std::optional<std::vector<std::unordered_map<std::string, ov::Tensor>>>& lm_extra_inputs_list = std::nullopt) override;

    /**
     * Updates LoRA adapters for current generation call
     */
    void set_adapters(const std::optional<AdapterConfig>& adapters);

    std::vector<SequenceGroup::Ptr> get_awaiting_requests();
};

// Internal facade exposing ContinuousBatchingImpl in ModelInputType::EMBEDDINGS mode
// with PostSampleEmbedCallback to non-VLM pipelines (e.g. Qwen3TTSPagedImpl) and unit tests.
class EmbeddingContinuousBatchingPipeline {
public:
    EmbeddingContinuousBatchingPipeline(const std::shared_ptr<ov::Model>& model,
                                        const Tokenizer& tokenizer,
                                        const SchedulerConfig& scheduler_config,
                                        const std::string& device,
                                        const ov::AnyMap& properties,
                                        const ov::genai::GenerationConfig& generation_config,
                                        PostSampleEmbedCallback post_sample_embed_cb,
                                        std::set<int64_t> suppressed_token_ids = {},
                                        bool enable_hidden_state_export = true)
        : m_impl(std::make_unique<ContinuousBatchingPipeline::ContinuousBatchingImpl>(
              model,
              tokenizer,
              scheduler_config,
              device,
              properties,
              generation_config,
              std::move(post_sample_embed_cb),
              std::move(suppressed_token_ids),
              enable_hidden_state_export)) {}

    void set_post_sample_embed_callback(PostSampleEmbedCallback callback) {
        m_impl->set_post_sample_embed_callback(std::move(callback));
    }

    GenerationHandle add_request_with_embeddings(uint64_t request_id,
                                                 const ov::Tensor& inputs_embeds,
                                                 const ov::Tensor& position_ids,
                                                 const ov::genai::GenerationConfig& sampling_params,
                                                 std::optional<int64_t> rope_delta = std::nullopt,
                                                 std::optional<ov::Tensor> prompt_ids = std::nullopt) {
        return m_impl->add_request_with_embeddings(
            request_id, inputs_embeds, position_ids, sampling_params, rope_delta, prompt_ids);
    }

    bool has_non_finished_requests() {
        return m_impl->has_non_finished_requests();
    }

    void step() {
        m_impl->step();
    }

    std::vector<SequenceGroup::Ptr> get_awaiting_requests() {
        return m_impl->get_awaiting_requests();
    }

    PipelineMetrics get_metrics() const {
        return m_impl->get_metrics();
    }

private:
    std::unique_ptr<ContinuousBatchingPipeline::ContinuousBatchingImpl> m_impl;
};

} // namespace ov::genai

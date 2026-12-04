// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <future>
#include <random>
#include "openvino/genai/continuous_batching_pipeline.hpp"
#include "continuous_batching/pipeline_impl.hpp"
#include "openvino/genai/speculative_decoding/perf_metrics.hpp"
#include "speculative_decoding/continuous_batching/pipeline_impl.hpp"
#include "speculative_decoding/speculative_decoding_metrics.hpp"
#include "utils.hpp"
#include "model_desc.hpp"

namespace ov::genai {
struct GenerateStrategy {
    std::function<void(size_t,
                       const ov::Tensor& in_ids,
                       GenerationConfig& main_cfg,
                       ov::Tensor& main_in)> prepare_request;
    std::function<void(const std::shared_ptr<ThreadedStreamerWrapper>&,
                       const std::vector<ov::Tensor>&,
                       const std::vector<GenerationConfig>&)> check_streaming;
    std::function<TimePoint()> start_timer;
    std::function<uint64_t(TimePoint)> stop_timer;
};

template<class Impl>
std::vector<EncodedGenerationResult> generate_common(
    Impl* self,
    const std::vector<ov::Tensor>& input_ids,
    const std::vector<GenerationConfig>& sampling_params,
    const StreamerVariant& streamer,
    std::optional<std::vector<std::pair<ov::Tensor, std::optional<int64_t>>>> position_ids,
    std::optional<std::vector<ov::Tensor>> prompt_ids,
    const std::optional<std::vector<std::unordered_map<std::string, ov::Tensor>>>& lm_extra_inputs_list,
    GenerateStrategy& strategy) {
    self->reset_generate_metrics();

    OPENVINO_ASSERT(!self->has_non_finished_requests(),
                    "Generate cannot be called while ContinuousBatchingPipeline is already running");
    OPENVINO_ASSERT(input_ids.size() == sampling_params.size());

    auto t_start = strategy.start_timer();

    for (size_t i = 1; i < sampling_params.size(); ++i) {
        OPENVINO_ASSERT(sampling_params[i - 1].adapters == sampling_params[i].adapters,
                        "LoRA adapters must be same for all requests");
    }
    self->main_pipeline()->set_adapters(sampling_params[0].adapters);
    self->draft_pipeline()->set_adapters(sampling_params[0].adapters);

    auto streamer_ptr = std::make_shared<ThreadedStreamerWrapper>(streamer, self->tokenizer());

    strategy.check_streaming(streamer_ptr, input_ids, sampling_params);
    if (position_ids.has_value()) {
        OPENVINO_ASSERT(position_ids->size() == input_ids.size(),
                        "position_ids size must match input_ids size.");
    }
    if (lm_extra_inputs_list.has_value()) {
        OPENVINO_ASSERT(lm_extra_inputs_list->size() == input_ids.size(),
                        "lm_extra_inputs_list size must match input_ids size.");
    }

    std::vector<GenerationConfig> prepared_configs;
    std::vector<ov::Tensor> prepared_inputs;
    prepared_configs.reserve(input_ids.size());
    prepared_inputs.reserve(input_ids.size());
    for (size_t rid = 0; rid < input_ids.size(); ++rid) {
        OPENVINO_ASSERT(1 == input_ids[rid].get_shape().at(0), "Use multiple tensors to pass a batch.");
        GenerationConfig main_cfg = sampling_params[rid];
        ov::Tensor main_in;
        strategy.prepare_request(rid, input_ids[rid], main_cfg, main_in);
        const size_t prompt_len = main_in.get_shape().size() > 1 ? main_in.get_shape()[1] : main_in.get_size();
        OPENVINO_ASSERT(main_cfg.max_length > prompt_len,
                        "'max_length' must be greater than the number of prompt tokens");
        detail::validate_request_cache_capacity(
            prompt_len, main_cfg, self->get_max_request_tokens_for_config(main_cfg));
        prepared_configs.push_back(std::move(main_cfg));
        prepared_inputs.push_back(std::move(main_in));
    }

    std::vector<GenerationHandle> main_generations;
    try {
        for (size_t rid = 0; rid < input_ids.size(); ++rid) {
            const bool has_valid_prompt_ids = prompt_ids.has_value() && rid < prompt_ids->size();

            if (position_ids.has_value() && self->m_inputs_embedder) {
                const auto [position_ids_tensor, rope_delta] = (*position_ids)[rid];
                self->m_inputs_embedder->set_position_ids(position_ids_tensor);
                // TODO: The rope_delta here has to be recomputed, if rope_delta is not provided then a stale value is used
                if (rope_delta.has_value()) {
                    self->m_inputs_embedder->set_rope_delta(*rope_delta);
                }
            }

            main_generations.push_back(self->add_request(
                rid,
                prepared_inputs[rid],
                prepared_configs[rid],
                has_valid_prompt_ids ? std::make_optional((*prompt_ids)[rid]) : std::nullopt,
                lm_extra_inputs_list.has_value() ? std::make_optional((*lm_extra_inputs_list)[rid]) : std::nullopt));
        }
    } catch (...) {
        std::lock_guard<std::mutex> lock{self->m_draft_generations_mutex};
        for (size_t rid = 0; rid < main_generations.size(); ++rid) {
            self->discard_awaiting_request(rid);
        }
        throw;
    }

    auto all_requests = self->get_awaiting_requests();
    GenerationHandle& generation = main_generations.at(0);

    streamer_ptr->start();
    while (self->has_non_finished_requests()) {
        try {
            self->step();
        } catch (...) {
            self->drop_requests();
            streamer_ptr->end();
            std::rethrow_exception(std::current_exception());
        }
        self->stream_tokens(streamer_ptr, generation);
    }
    streamer_ptr->end();

    // clear kv status if any
    if (self->m_sync_future.valid()) {
        self->m_sync_future.get();
    }

    OPENVINO_ASSERT(self->is_requests_empty(), "Internal error: current request is supposed to be dropped within step() function as completed");

    self->perf_metrics().draft_model_metrics.raw_metrics = self->draft_pipeline()->raw_perf_metrics;
    self->perf_metrics().draft_markov_head_metrics.raw_metrics = self->draft_pipeline()->dflash_markov_head_perf_metrics;
    self->perf_metrics().draft_sampling_metrics.raw_metrics = self->draft_pipeline()->dflash_sampling_perf_metrics;
    uint64_t generate_duration_us = strategy.stop_timer(t_start);

    std::vector<EncodedGenerationResult> results;
    results.reserve(all_requests.size());

    for (size_t rid = 0; rid < all_requests.size(); ++rid) {
        const auto& request = all_requests[rid];
        const auto& cfg = request->get_sampling_parameters();
        const auto& seqs = request->get_finished_sequences();
        size_t num_out = std::min(cfg.num_return_sequences, seqs.size());

        EncodedGenerationResult result;
        result.m_request_id = rid;
        result.m_generation_ids.resize(num_out);
        result.m_scores.resize(num_out);
        result.m_finish_reasons.resize(num_out, GenerationFinishReason::NONE);
        result.m_status = main_generations[rid]->get_status();

        for (size_t i = 0; i < num_out; ++i) {
            const auto& seq = seqs[i];
            float score = cfg.is_beam_search() ?
                        seq->get_beam_search_score(cfg) :
                        seq->get_cumulative_log_prob();
            const auto& gen_ids = seq->get_generated_ids();
            if (cfg.echo) {
                result.m_generation_ids[i] = request->get_prompt_ids();
            }
            std::copy(gen_ids.begin(), gen_ids.end(),
                    std::back_inserter(result.m_generation_ids[i]));
            result.m_scores[i] = score;
            result.m_finish_reasons[i] = seq->get_finish_reason();
            if (result.m_finish_reasons[i] == GenerationFinishReason::NONE && request->handle_stopped()) {
                result.m_finish_reasons[i] = request->get_generation_stream()->get_finish_reason();
            }
        }

        self->perf_metrics().raw_metrics.generate_durations.clear();
        self->perf_metrics().raw_metrics.generate_durations.emplace_back(generate_duration_us);
        self->perf_metrics().num_input_tokens = request->get_prompt_len();
        self->perf_metrics().num_prefix_cache_hit_tokens = request->get_num_prefix_cache_hit_tokens();
        self->perf_metrics().evaluate_statistics(t_start);

        result.perf_metrics = self->perf_metrics();
        result.extended_perf_metrics = std::make_shared<SDPerModelsPerfMetrics>(self->perf_metrics());
        results.push_back(std::move(result));
    }

    OPENVINO_ASSERT(results.size() == input_ids.size());
    return results;
}

namespace detail {
inline constexpr uint32_t PROPOSAL_RNG_SEED_SALT = 0x9E3779B9U;

// Seed of the draft copy of a request (make_draft_sampling_params). It differs from the main request's seed so that
// the uniform draws accepting draft tokens are independent of the draws that proposed them.
inline std::mt19937::result_type proposal_rng_seed(size_t generation_seed) {
    return static_cast<std::mt19937::result_type>(generation_seed) ^ PROPOSAL_RNG_SEED_SALT;
}
}  // namespace detail

class ContinuousBatchingPipeline::SpeculativeDecodingImpl : public ContinuousBatchingPipeline::IContinuousBatchingPipeline {
protected:
    std::shared_ptr<ContinuousBatchingForSpeculativeDecodingImpl> m_main_pipeline, m_draft_pipeline;
    // Metrics
    SpeculativeDecodingMetrics m_sd_metrics;
    ov::genai::SDPerModelsPerfMetrics m_perf_metrics;

    // Mutex protecting access to m_draft_generations, so add_request and step methods can be called from different threads
    std::mutex m_draft_generations_mutex;
    std::map<uint64_t, GenerationHandle> m_draft_generations;

    void reset_generate_metrics() {
        m_perf_metrics = ov::genai::SDPerModelsPerfMetrics();
        m_draft_pipeline->reset_draft_perf_metrics();
    }

    static int64_t compute_rope_delta(const ov::Tensor& position_ids);
    // The draft copy of a request never stops on its own, and it samples from a stream independent of the
    // main request's, whose draws accept or reject the drafted tokens. A sampled draft requests no log-probs.
    static GenerationConfig make_draft_sampling_params(const GenerationConfig& sampling_params);
    void drop_requests();
    // Removes a request that add_request() queued from both pipelines. Callers hold m_draft_generations_mutex.
    void discard_awaiting_request(uint64_t request_id);
    virtual void align_request_pair_processed_prefix(uint64_t) {}
    virtual void validate_awaiting_requests(const std::vector<SequenceGroup::Ptr>& main_awaiting_requests,
                                            const std::vector<SequenceGroup::Ptr>& draft_awaiting_requests) const {
        OPENVINO_ASSERT(main_awaiting_requests.size() == draft_awaiting_requests.size());
    }
    bool is_requests_empty();
    std::vector<SequenceGroup::Ptr> get_awaiting_requests();
    std::pair<ov::genai::SchedulerConfig, ov::genai::SchedulerConfig> init_speculative_models(const ov::genai::ModelDesc& main_model_desc, const ov::genai::ModelDesc& draft_model_desc);
public:
    template<class Impl>
    friend std::vector<EncodedGenerationResult> generate_common(
            Impl* self,
            const std::vector<ov::Tensor>& input_ids,
            const std::vector<GenerationConfig>& sampling_params,
            const StreamerVariant& streamer,
            std::optional<std::vector<std::pair<ov::Tensor, std::optional<int64_t>>>> position_ids,
            std::optional<std::vector<ov::Tensor>> prompt_ids,
            const std::optional<std::vector<std::unordered_map<std::string, ov::Tensor>>>& lm_extra_inputs_list,
            GenerateStrategy& strategy);

    SpeculativeDecodingImpl() = default;
    SpeculativeDecodingImpl(const ov::genai::ModelDesc& main_model_desc, const ov::genai::ModelDesc& draft_model_desc);

    GenerationHandle add_request(uint64_t request_id,
                                 const ov::Tensor& input_ids,
                                 const ov::genai::GenerationConfig& sampling_params,
                                 std::optional<ov::Tensor> prompt_ids = std::nullopt,
                                 std::optional<std::unordered_map<std::string, ov::Tensor>> lm_extra_inputs = std::nullopt) override;
    GenerationHandle add_request(uint64_t request_id,
                                 const std::string& prompt,
                                 const ov::genai::GenerationConfig& sampling_params) override;

    std::optional<AdapterConfig> get_pipeline_adapters() const override {
        return m_main_pipeline->get_pipeline_adapters();
    }

    std::optional<size_t> get_max_request_tokens() const override {
        if (!m_main_pipeline && !m_draft_pipeline) {
            return std::nullopt;
        }
        auto main_cap = m_main_pipeline ? m_main_pipeline->get_max_request_tokens() : std::nullopt;
        auto draft_cap = m_draft_pipeline ? m_draft_pipeline->get_max_request_tokens() : std::nullopt;
        if (main_cap.has_value() && draft_cap.has_value()) {
            return std::min(*main_cap, *draft_cap);
        }
        return main_cap.has_value() ? main_cap : draft_cap;
    }

    virtual std::optional<size_t> get_max_request_tokens_for_config(const GenerationConfig&) const {
        return get_max_request_tokens();
    }

    bool has_non_finished_requests() override;

    void step() override;

    std::vector<EncodedGenerationResult>
    generate(const std::vector<ov::Tensor>& input_ids,
             const std::vector<GenerationConfig>& sampling_params,
             const StreamerVariant& streamer,
             const std::optional<std::vector<std::pair<ov::Tensor, std::optional<int64_t>>>>& position_ids = std::nullopt,
             const std::optional<std::vector<ov::Tensor>>& prompt_ids = std::nullopt,
             const std::optional<std::vector<std::unordered_map<std::string, ov::Tensor>>>& lm_extra_inputs_list = std::nullopt) override;

    SpeculativeDecodingMetrics get_speculative_decoding_metrics();
    SDPerModelsPerfMetrics& perf_metrics() { return m_perf_metrics; }
    SDPerModelsPerfMetrics const& perf_metrics() const { return m_perf_metrics; }
    std::shared_ptr<ContinuousBatchingForSpeculativeDecodingImpl>& draft_pipeline() { return m_draft_pipeline; }
    std::shared_ptr<ContinuousBatchingForSpeculativeDecodingImpl>& main_pipeline() { return m_main_pipeline; }

    Tokenizer& tokenizer() { return m_tokenizer; }
    const Tokenizer& tokenizer() const { return m_tokenizer; }
    // extra sync point for main and draft pipelines, if valid
    std::future<void> m_sync_future;
};

}  // namespace ov::genai

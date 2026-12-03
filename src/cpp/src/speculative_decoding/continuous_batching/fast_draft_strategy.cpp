// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <thread>

#include "openvino/genai/text_streamer.hpp"
#include "openvino/pass/sdpa_to_paged_attention.hpp"
#include "fast_draft_strategy.hpp"
#include "continuous_batching/paged_attention_transformations.hpp"
#include "utils.hpp"


namespace ov::genai {
template<class... Ts> struct overloaded : Ts... {using Ts::operator()...;};
template<class... Ts> overloaded(Ts...) -> overloaded<Ts...>;

bool are_tokenizers_equal(Tokenizer& lhs, Tokenizer& rhs) {
    std::string test_string = "Could you please tell me something about OpenVINO.GenAI?";
    ov::Tensor encoded_string_lhs = lhs.encode(test_string).input_ids,
               encoded_string_rhs = rhs.encode(test_string).input_ids;
    
    ov::Shape shape_lhs = encoded_string_lhs.get_shape(),
              shape_rhs = encoded_string_rhs.get_shape();
    if (shape_lhs != shape_rhs) {
        return false;
    }
    const int64_t* ids_lhs = encoded_string_lhs.data<const int64_t>();
    const int64_t* ids_rhs = encoded_string_rhs.data<const int64_t>();

    return std::equal(ids_lhs, ids_lhs + encoded_string_lhs.get_size(), ids_rhs) &&
           lhs.get_eos_token_id() == rhs.get_eos_token_id() &&
           lhs.get_bos_token_id() == rhs.get_bos_token_id() && lhs.get_pad_token_id() == rhs.get_pad_token_id();
}

int64_t ContinuousBatchingPipeline::SpeculativeDecodingImpl::compute_rope_delta(const ov::Tensor& position_ids) {
    const ov::Shape shape = position_ids.get_shape();
    OPENVINO_ASSERT(shape.size() == 2 || shape.size() == 3,
                    "Expected position_ids rank 2 or 3 when computing rope_delta.");

    const size_t seq_axis = shape.size() == 3 ? 2 : 1;
    OPENVINO_ASSERT(shape[seq_axis] > 0, "position_ids sequence length must be greater than 0.");
    OPENVINO_ASSERT(position_ids.get_element_type() == ov::element::i64,
                    "Expected position_ids element type i64 when computing rope_delta.");

    const int64_t* data = position_ids.data<const int64_t>();
    const int64_t max_position_id = *std::max_element(data, data + position_ids.get_size());
    return max_position_id + 1 - static_cast<int64_t>(shape[seq_axis]);
}

GenerationConfig ContinuousBatchingPipeline::SpeculativeDecodingImpl::make_draft_sampling_params(
    const GenerationConfig& sampling_params) {
    GenerationConfig draft_sampling_params = sampling_params;
    draft_sampling_params.ignore_eos = true;
    draft_sampling_params.stop_strings = {};
    draft_sampling_params.rng_seed = detail::proposal_rng_seed(sampling_params.rng_seed);
    // Only the main model returns omni outputs; a draft model has no output to accumulate them from.
    draft_sampling_params.return_omni_outputs = false;
    // Log-probs move the row to a candidate list, so without top-k or top-p truncation a recorded proposal would pair
    // every token id with its probability instead of holding a dense row, and the draft would compute a full-vocabulary
    // log-sum-exp per token. The main model reports the log-probs of accepted tokens. A greedy draft keeps them:
    // without log-probs its tokens report log-prob 0, which assistant_confidence_threshold treats as unconfident.
    if (draft_sampling_params.is_multinomial()) {
        draft_sampling_params.logprobs = 0;
    }
    return draft_sampling_params;
}

std::pair<ov::genai::SchedulerConfig, ov::genai::SchedulerConfig>
ContinuousBatchingPipeline::SpeculativeDecodingImpl::init_speculative_models(const ov::genai::ModelDesc& main_model_desc, const ov::genai::ModelDesc& draft_model_desc) {
    auto main_model = main_model_desc.model;
    auto draft_model = draft_model_desc.model;
    OPENVINO_ASSERT(main_model != nullptr, "Main model cannot be null");
    OPENVINO_ASSERT(draft_model != nullptr, "Draft model cannot be null");

    auto main_scheduler_config = main_model_desc.scheduler_config;
    bool allow_score_aggregation = true;
    bool allow_cache_rotation = false;
    bool allow_xattention = false;
    bool allow_adaptive_rkv = false;
    bool main_allow_qq_bias = main_model_desc.properties.count("query_to_query_bias") > 0 && main_model_desc.properties.at("query_to_query_bias").as<bool>();

    ov::pass::SDPAToPagedAttention(main_model_desc.scheduler_config.use_cache_eviction,
                                   main_model_desc.scheduler_config.use_cache_eviction,
                                   allow_score_aggregation,
                                   allow_cache_rotation,
                                   allow_xattention,
                                   allow_adaptive_rkv,
                                   main_allow_qq_bias).run_on_model(main_model);
    ov::pass::SDPAToPagedAttention(main_model_desc.scheduler_config.use_cache_eviction,
                                   main_model_desc.scheduler_config.use_cache_eviction,
                                   allow_score_aggregation,
                                   allow_cache_rotation,
                                   allow_xattention,
                                   allow_adaptive_rkv).run_on_model(draft_model);

    utils::apply_gather_before_matmul_transformation(main_model);
    utils::apply_gather_before_matmul_transformation(draft_model);

    bool is_draft_scheduler_undefined = draft_model_desc.scheduler_config == SchedulerConfig();

    ov::genai::SchedulerConfig main_scheduler_config_updated = main_scheduler_config,
                               draft_scheduler_config = is_draft_scheduler_undefined ? main_scheduler_config : draft_model_desc.scheduler_config;

    if (is_draft_scheduler_undefined) {
        // split KV cache to 2 caches for main and draft models
        auto compute_total_hidden_size = [] (const std::shared_ptr<ov::Model>& model) -> size_t {
            size_t total_hidden_size = 0;
            for (const auto& param_ptr : model->get_parameters()) {
                const auto& name = param_ptr->get_friendly_name();
                if (name.find("key_cache.") == 0) {
                    auto pa_op = param_ptr->get_output_target_inputs(0).begin()->get_node();
                    const auto& rt_info = pa_op->get_rt_info();
                    total_hidden_size += rt_info.at("num_k_heads").as<int>() * rt_info.at("k_head_size").as<int>() +
                                         rt_info.at("num_v_heads").as<int>() * rt_info.at("v_head_size").as<int>();
                }
            }
            return total_hidden_size;
        };

        float main_model_hidden_size = compute_total_hidden_size(main_model),
              draft_model_hidden_size = compute_total_hidden_size(draft_model);
        auto k = draft_model_hidden_size / (main_model_hidden_size + draft_model_hidden_size);

        // TODO: work with KV blocks as it will be more precise instead of GBs
        size_t main_cache_size = std::ceil(main_scheduler_config.cache_size * (1.f - k)),
               draft_cache_size = main_scheduler_config.cache_size - main_cache_size;
        if (draft_cache_size == 0 && main_cache_size > 0) {
            main_cache_size -= (main_cache_size > 1 ? 1 : 0);
            draft_cache_size = 1;
        }

        main_scheduler_config_updated.cache_size = main_cache_size;
        draft_scheduler_config.cache_size = draft_cache_size;
    } else {
        draft_scheduler_config.dynamic_split_fuse = main_scheduler_config_updated.dynamic_split_fuse;
        draft_scheduler_config.max_num_batched_tokens = main_scheduler_config_updated.max_num_batched_tokens;
    }

    return std::make_pair(main_scheduler_config_updated, draft_scheduler_config);
}

ContinuousBatchingPipeline::SpeculativeDecodingImpl::SpeculativeDecodingImpl(const ov::genai::ModelDesc& main_model_desc,
                                                                             const ov::genai::ModelDesc& draft_model_desc) {
    auto scheduler_configs = init_speculative_models(main_model_desc, draft_model_desc);

    auto main_device = main_model_desc.device;
    std::string draft_device = draft_model_desc.device.empty() ? main_model_desc.device : draft_model_desc.device;
    // main and draft model can have different tokenizers
    // to do: support retokenization: 154103
    Tokenizer main_model_tokenizer = main_model_desc.tokenizer;
    Tokenizer draft_model_tokenizer = draft_model_desc.tokenizer;

    // todo: remove this condition after support of CVS-154103
    OPENVINO_ASSERT(are_tokenizers_equal(main_model_tokenizer, draft_model_tokenizer), "Tokenizers for draft and main models are different!");
    m_tokenizer = main_model_tokenizer;
    ov::AnyMap draft_properties = draft_model_desc.properties.empty() ? main_model_desc.properties : draft_model_desc.properties;
    // The main validates in a core pipeline; the draft keeps validation mode off. Fast draft never has an embedder.
    auto main = std::make_shared<ContinuousBatchingImpl>(main_model_desc.model,
                                                         main_model_tokenizer,
                                                         scheduler_configs.first,
                                                         main_device,
                                                         main_model_desc.properties,
                                                         main_model_desc.generation_config,
                                                         true);
    auto draft = std::make_shared<ContinuousBatchingForSpeculativeDecodingImpl>(
        draft_model_desc.model, draft_model_tokenizer, draft_model_desc.generation_config,
        scheduler_configs.second, draft_device, draft_properties, false);
    use_draft_hook(std::move(main), std::move(draft), {}, false);

    m_perf_metrics = ov::genai::SDPerModelsPerfMetrics();
}

void ContinuousBatchingPipeline::SpeculativeDecodingImpl::use_draft_hook(
    std::shared_ptr<ContinuousBatchingImpl> main,
    std::shared_ptr<ContinuousBatchingForSpeculativeDecodingImpl> draft,
    DraftPipelineHook::Callbacks callbacks,
    bool needs_hidden_states) {
    OPENVINO_ASSERT(!m_draft_hook, "use_draft_hook() was already called");
    OPENVINO_ASSERT(main, "A draft hook needs a main pipeline");
    m_draft_pipeline = std::move(draft);
    m_draft_hook = std::make_shared<DraftPipelineHook>(m_draft_pipeline,
                                                       std::move(callbacks),
                                                       std::function<void()>{},
                                                       needs_hidden_states);
    main->set_speculation_hook(m_draft_hook);
    m_hooked_main = std::move(main);
    GENAI_DEBUG("Speculative decoding runs the draft through a hook on the main pipeline (hidden states: %d)",
                static_cast<int>(needs_hidden_states));
}

ContinuousBatchingPipeline::ContinuousBatchingImpl&
ContinuousBatchingPipeline::SpeculativeDecodingImpl::main_impl() const {
    return m_draft_hook ? *m_hooked_main : *m_main_pipeline;
}

void ContinuousBatchingPipeline::SpeculativeDecodingImpl::copy_draft_metrics() {
    if (!m_draft_hook) {
        m_perf_metrics.draft_model_metrics.raw_metrics = m_draft_pipeline->raw_perf_metrics;
        m_perf_metrics.draft_markov_head_metrics.raw_metrics = m_draft_pipeline->dflash_markov_head_perf_metrics;
        m_perf_metrics.draft_sampling_metrics.raw_metrics = m_draft_pipeline->dflash_sampling_perf_metrics;
        return;
    }
    const SDPerModelsPerfMetrics draft = m_draft_hook->perf_metrics();
    m_perf_metrics.num_draft_tokens = draft.num_draft_tokens;
    m_perf_metrics.num_accepted_tokens = draft.num_accepted_tokens;
    m_perf_metrics.draft_step_metrics.raw_metrics = draft.draft_step_metrics.raw_metrics;
    m_perf_metrics.draft_model_metrics.raw_metrics = draft.draft_model_metrics.raw_metrics;
    m_perf_metrics.draft_markov_head_metrics.raw_metrics = draft.draft_markov_head_metrics.raw_metrics;
    m_perf_metrics.draft_sampling_metrics.raw_metrics = draft.draft_sampling_metrics.raw_metrics;
}

GenerationHandle
ContinuousBatchingPipeline::SpeculativeDecodingImpl::add_request(uint64_t request_id,
                                                                 const ov::Tensor& input_ids,
                                                                 const ov::genai::GenerationConfig& sampling_params,
                                                                 std::optional<ov::Tensor> prompt_ids,
                                                                 std::optional<std::unordered_map<std::string, ov::Tensor>> lm_extra_inputs) {
    std::lock_guard<std::mutex> lock(m_draft_generations_mutex);
    if (m_draft_hook) {
        // A request without assistant tokens or a confidence threshold runs on the main alone.
        if (!sampling_params.is_assisting_generation()) {
            return m_hooked_main->add_request(request_id, input_ids, sampling_params, prompt_ids, lm_extra_inputs);
        }
        OPENVINO_ASSERT(!m_draft_hook->has_draft_request(request_id),
                        "Request ",
                        request_id,
                        " already has a draft request");
        // lm_extra_inputs feed the main model only, as on the legacy path.
        const GenerationConfig draft_sampling_params = make_draft_sampling_params(sampling_params);
        m_draft_hook->register_draft_request(
            request_id,
            m_draft_pipeline->add_request(request_id, input_ids, draft_sampling_params, prompt_ids));
        try {
            return m_hooked_main->add_request(request_id, input_ids, sampling_params, prompt_ids, lm_extra_inputs);
        } catch (...) {
            m_draft_hook->discard_draft_request(request_id);
            throw;
        }
    }
    const auto draft_sampling_params = make_draft_sampling_params(sampling_params);
    try {
        // The speculative draft path only uses language-model inputs. Multimodal auxiliary inputs such as
        // deepstack/visual tensors are consumed only by the main model, so lm_extra_inputs are not forwarded here.
        m_draft_generations.insert({request_id, m_draft_pipeline->add_request(request_id, input_ids, draft_sampling_params, prompt_ids)});
        return m_main_pipeline->add_request(request_id,
                                            input_ids,
                                            sampling_params,
                                            prompt_ids,
                                            lm_extra_inputs);
    } catch (...) {
        discard_awaiting_request(request_id);
        throw;
    }
}

GenerationHandle
ContinuousBatchingPipeline::SpeculativeDecodingImpl::add_request(uint64_t request_id,
                                                                 const std::string& prompt,
                                                                 const ov::genai::GenerationConfig& sampling_params) {
    std::lock_guard<std::mutex> lock(m_draft_generations_mutex);
    if (m_draft_hook) {
        if (!sampling_params.is_assisting_generation()) {
            return m_hooked_main->add_request(request_id, prompt, sampling_params);
        }
        OPENVINO_ASSERT(!m_draft_hook->has_draft_request(request_id),
                        "Request ",
                        request_id,
                        " already has a draft request");
        m_draft_hook->register_draft_request(
            request_id,
            m_draft_pipeline->add_request(request_id, prompt, make_draft_sampling_params(sampling_params)));
        try {
            return m_hooked_main->add_request(request_id, prompt, sampling_params);
        } catch (...) {
            m_draft_hook->discard_draft_request(request_id);
            throw;
        }
    }
    const auto draft_sampling_params = make_draft_sampling_params(sampling_params);
    try {
        m_draft_generations.insert({request_id, m_draft_pipeline->add_request(request_id, prompt, draft_sampling_params)});
        return m_main_pipeline->add_request(request_id, prompt, sampling_params);
    } catch (...) {
        discard_awaiting_request(request_id);
        throw;
    }
}

bool ContinuousBatchingPipeline::SpeculativeDecodingImpl::has_non_finished_requests() {
    return main_impl().has_non_finished_requests();
}

void print_generated_request(const ov::genai::GeneratedRequests& requests) {
    for (const auto& request : requests) {
        for (const auto& sequence : request.second) {
            std::cout << "request_id: " << request.first << " | sequence_id: " << sequence.first << " | ";
            for (const auto& token_id : sequence.second.token_ids) {
                std::cout << token_id << " ";
            }
            std::cout << std::endl;
        }
        std::cout << std::endl;
    }
}

void ContinuousBatchingPipeline::SpeculativeDecodingImpl::step() {
    if (m_draft_hook) {
        step_with_hook();
        return;
    }
    // this blocks adding new requests during step as it may break coherence between main and draft models
    std::lock_guard<std::mutex> lock{m_draft_generations_mutex};

    try {
        auto& raw_perf_counters = m_perf_metrics.raw_metrics;
        auto& main_raw_perf_counters = m_perf_metrics.main_model_metrics.raw_metrics;

        const auto step_start = std::chrono::steady_clock::now();

        m_draft_pipeline->pull_awaiting_requests(true);
        m_main_pipeline->pull_awaiting_requests();

        // generate candidates by draft model
        const auto draft_start = std::chrono::steady_clock::now();
        const size_t num_recorded_draft_steps = m_draft_pipeline->raw_perf_metrics.m_durations.size();
        m_draft_pipeline->multistep();
        const auto draft_end = std::chrono::steady_clock::now();
        m_sd_metrics.draft_duration += PerfMetrics::get_microsec(draft_end - draft_start) / 1e6;
        m_pipeline_metrics = m_main_pipeline->get_metrics();

        // to generate num_matches statistic
        std::map<int64_t, UpdateRequestResult> update_sequence_info;
        // put candidates to model KV cache
        auto draft_generated_requests = m_draft_pipeline->get_generated_requests();
        size_t num_submitted_candidates = 0;
        for (const auto& candidate : draft_generated_requests) {
            auto update_result = m_main_pipeline->update_request(candidate.first, candidate.second, false);
            num_submitted_candidates += update_result.inserted_tokens_cnt;
            update_sequence_info.insert({{candidate.first, update_result}});
        }
        m_main_pipeline->sync_generated_embeddings();
        // only steps the draft pipeline recorded, so that the parts a DFlash draft records line up with its steps
        if (m_draft_pipeline->raw_perf_metrics.m_durations.size() > num_recorded_draft_steps) {
            const MicroSeconds draft_step_duration(
                PerfMetrics::get_microsec(std::chrono::steady_clock::now() - draft_start));
            auto& draft_step_raw_metrics = m_perf_metrics.draft_step_metrics.raw_metrics;
            draft_step_raw_metrics.m_durations.push_back(draft_step_duration);
            draft_step_raw_metrics.m_batch_sizes.push_back(num_submitted_candidates);
            draft_step_raw_metrics.m_inference_durations[0] += draft_step_duration;
        }

        // to ensure extras steps, if any, are finished before main model generation
        if (m_sync_future.valid()) {
            m_sync_future.get();
        }

        const auto main_start = std::chrono::steady_clock::now();
        m_main_pipeline->step();
        const auto main_end = std::chrono::steady_clock::now();
        const auto main_duration = PerfMetrics::get_microsec(main_end - main_start);
        m_sd_metrics.main_duration += main_duration / 1e6;
        m_pipeline_metrics = m_main_pipeline->get_metrics();

        auto main_generated_requests = m_main_pipeline->get_generated_requests();
        for (const auto& checked_sequence : main_generated_requests) {
            m_draft_pipeline->update_request(checked_sequence.first, checked_sequence.second, true);
        }
        m_draft_pipeline->sync_generated_embeddings();

        // The main request continues alone when its draft request ended: the draft pipeline ran out of KV cache
        // (IGNORED, logged here) or stopped the request itself (STOP, logged where it stopped; only a DFlash window
        // that could not run). A handle is dropped only after its request ended, since dropping it stops the request.
        // An ended draft request is no longer among the draft's generated requests, so it is dropped here even when
        // the main request finished in this step.
        for (auto draft_it = m_draft_generations.begin(); draft_it != m_draft_generations.end();) {
            const uint64_t request_id = draft_it->first;
            const GenerationStatus draft_status = draft_it->second->get_status();
            if (draft_status != GenerationStatus::IGNORED && draft_status != GenerationStatus::STOP) {
                ++draft_it;
                continue;
            }
            if (draft_status == GenerationStatus::IGNORED && main_generated_requests.count(request_id)) {
                GENAI_WARN("Request %llu: the draft model ran out of KV cache; continuing without speculative decoding.",
                           static_cast<unsigned long long>(request_id));
            }
            m_draft_pipeline->finish_request(request_id);
            draft_it = m_draft_generations.erase(draft_it);
        }

        // finish draft request if the generation was completed
        for (const auto& draft_request : draft_generated_requests) {
            auto request_id = draft_request.first;
            if (!main_generated_requests.count(request_id)) {
                m_draft_pipeline->finish_request(request_id);
                // remove draft_generation_handle from queue
                m_draft_generations.erase(request_id);
            }
            auto updated_seq_info = update_sequence_info[request_id];
            m_sd_metrics.update_draft_generated_len(request_id, updated_seq_info.inserted_tokens_cnt);
        }
        // A validation window runs in one forward, so the main model's step validated each of its windows in full.
        for (const auto& [request_id, window] : m_main_pipeline->get_validated_windows()) {
            m_perf_metrics.num_draft_tokens += window.num_candidates;
            m_perf_metrics.num_accepted_tokens += window.num_accepted;
            m_sd_metrics.update_acceptance_rate(request_id,
                                                100.f * static_cast<float>(window.num_accepted) / window.num_candidates);
            m_sd_metrics.update_draft_accepted_tokens(request_id, window.num_accepted);
        }

        const auto step_end = std::chrono::steady_clock::now();
        const auto step_microsec_duration = PerfMetrics::get_microsec(step_end - step_start);

        // update perf metrics
        const auto num_generated_tokens = m_main_pipeline->get_processed_tokens_per_iteration();
        if (num_generated_tokens > 0) {
            raw_perf_counters.m_token_infer_durations.emplace_back(step_microsec_duration);
            raw_perf_counters.m_inference_durations[0] += MicroSeconds(step_microsec_duration);
            raw_perf_counters.m_new_token_times.emplace_back(main_end);
            raw_perf_counters.m_batch_sizes.emplace_back(num_generated_tokens);

            auto m_main_pipeline_metrics = m_main_pipeline->get_metrics();
            main_raw_perf_counters.m_durations.push_back(MicroSeconds(main_duration));
            main_raw_perf_counters.m_inference_durations[0] += MicroSeconds(m_main_pipeline_metrics.inference_duration);
            main_raw_perf_counters.m_batch_sizes.push_back(num_generated_tokens);  // or should be processed + generated
            m_sd_metrics.update_generated_len(num_generated_tokens);
        }

        if (main_generated_requests.empty() && utils::env_setup_for_print_debug_info()) {
            m_sd_metrics.print(true);
            m_sd_metrics.clean_up();
        }
    } catch (...) {
        const std::exception_ptr error = std::current_exception();
        if (m_sync_future.valid()) {
            try {
                m_sync_future.get();
            } catch (...) {
                // Preserve the failure that entered this cleanup path.
            }
        }
        m_main_pipeline->fail_pipeline(error);
        m_draft_pipeline->fail_pipeline(error);
        m_draft_generations.clear();
        std::rethrow_exception(error);
    }
}

void ContinuousBatchingPipeline::SpeculativeDecodingImpl::step_with_hook() {
    std::lock_guard<std::mutex> lock{m_draft_generations_mutex};
    const auto step_start = std::chrono::steady_clock::now();
    const double draft_before = m_draft_hook->draft_microseconds();
    const size_t generated_before = m_draft_hook->generated_tokens();

    // A failure needs no cleanup here: the core main fails its requests, and the hook fails the draft.
    m_hooked_main->step();

    const auto step_end = std::chrono::steady_clock::now();
    m_pipeline_metrics = m_hooked_main->get_metrics();
    const float step_duration = PerfMetrics::get_microsec(step_end - step_start);
    // The draft forward runs inside the main step and the hook times it; max() only absorbs rounding. The draft
    // update_request() and sync in on_step_result() stay in the main duration.
    const float main_duration =
        std::max(0.f, step_duration - static_cast<float>(m_draft_hook->draft_microseconds() - draft_before));
    m_sd_metrics.main_duration += main_duration / 1e6;

    const size_t num_generated_tokens = m_draft_hook->generated_tokens() - generated_before;
    if (num_generated_tokens > 0) {
        RawPerfMetrics& raw_perf_counters = m_perf_metrics.raw_metrics;
        raw_perf_counters.m_token_infer_durations.emplace_back(step_duration);
        raw_perf_counters.m_inference_durations[0] += MicroSeconds(step_duration);
        raw_perf_counters.m_new_token_times.emplace_back(step_end);
        raw_perf_counters.m_batch_sizes.emplace_back(num_generated_tokens);

        RawPerfMetrics& main_raw_perf_counters = m_perf_metrics.main_model_metrics.raw_metrics;
        main_raw_perf_counters.m_durations.push_back(MicroSeconds(main_duration));
        main_raw_perf_counters.m_inference_durations[0] += MicroSeconds(m_pipeline_metrics.inference_duration);
        main_raw_perf_counters.m_batch_sizes.push_back(num_generated_tokens);
        m_sd_metrics.update_generated_len(num_generated_tokens);
    }
}

std::vector<EncodedGenerationResult>
ContinuousBatchingPipeline::SpeculativeDecodingImpl::generate(const std::vector<ov::Tensor>& input_ids,
                                                              const std::vector<GenerationConfig>& sampling_params,
                                                              const StreamerVariant& streamer,
                                                              const std::optional<std::vector<std::pair<ov::Tensor, std::optional<int64_t>>>>& position_ids,
                                                              const std::optional<std::vector<ov::Tensor>>& prompt_ids,
                                                              const std::optional<std::vector<std::unordered_map<std::string, ov::Tensor>>>& lm_extra_inputs_list) {
    GenerateStrategy strategy;
    strategy.prepare_request = [this](size_t,
                                  const ov::Tensor& in_ids,
                                  GenerationConfig& main_cfg,
                                  ov::Tensor& main_in) {
        if (main_cfg.assistant_confidence_threshold == 0.f) {
            if (!main_cfg.num_assistant_tokens.has_value() || main_cfg.num_assistant_tokens.value() == 0) {
                main_cfg.num_assistant_tokens = m_draft_pipeline->default_num_assistant_tokens;
            }
        }
        main_in = in_ids;
    };
    strategy.check_streaming = [](const std::shared_ptr<ThreadedStreamerWrapper>& streamer_ptr,
                                  const std::vector<ov::Tensor>& input_ids,
                                  const std::vector<GenerationConfig>& sampling_params) {
        OPENVINO_ASSERT(!streamer_ptr->has_callback() ||
                        (input_ids.size() == 1 &&
                         (sampling_params[0].is_greedy_decoding() || sampling_params[0].is_multinomial())),
                        "Streaming only supports batch size=1 with greedy/multinomial");
    };
    strategy.start_timer = [](){ return std::chrono::steady_clock::now(); };
    strategy.stop_timer  = [](const TimePoint& start){
        return PerfMetrics::get_microsec(std::chrono::steady_clock::now() - start);
    };

    return generate_common(this, input_ids, sampling_params, streamer, position_ids, prompt_ids, lm_extra_inputs_list, strategy);
}

SpeculativeDecodingMetrics
ContinuousBatchingPipeline::SpeculativeDecodingImpl::get_speculative_decoding_metrics() {
    std::lock_guard<std::mutex> lock{m_draft_generations_mutex};
    if (!m_draft_hook) {
        return m_sd_metrics;
    }
    // The hook keeps the draft side; this instance times the main steps and counts their tokens.
    SpeculativeDecodingMetrics metrics = m_draft_hook->get_metrics();
    metrics.main_duration = m_sd_metrics.main_duration;
    metrics.m_generated_len = m_sd_metrics.m_generated_len;
    return metrics;
};

void ContinuousBatchingPipeline::SpeculativeDecodingImpl::drop_requests() {
    m_draft_pipeline->finish_request();
    // A core main that fails a step fails and releases its requests itself.
    if (!m_draft_hook) {
        m_main_pipeline->finish_request();
    }
}

void ContinuousBatchingPipeline::SpeculativeDecodingImpl::discard_awaiting_request(uint64_t request_id) {
    main_impl().discard_awaiting_request(request_id);
    if (m_draft_hook) {
        m_draft_hook->discard_draft_request(request_id);
        return;
    }
    m_draft_pipeline->discard_awaiting_request(request_id);
    m_draft_generations.erase(request_id);
}


bool ContinuousBatchingPipeline::SpeculativeDecodingImpl::is_requests_empty() {
    if (m_draft_hook) {
        return !m_hooked_main->has_non_finished_requests() && m_draft_pipeline->is_requests_empty();
    }
    return m_main_pipeline->is_requests_empty() && m_draft_pipeline->is_requests_empty();
}

std::vector<SequenceGroup::Ptr> ContinuousBatchingPipeline::SpeculativeDecodingImpl::get_awaiting_requests() {
    // A main-only request has no draft copy, so the awaiting counts may differ.
    if (m_draft_hook) {
        return m_hooked_main->get_awaiting_requests();
    }
    auto main_awaiting_requests = m_main_pipeline->get_awaiting_requests();
    auto draft_awaiting_requests = m_draft_pipeline->get_awaiting_requests();
    validate_awaiting_requests(main_awaiting_requests, draft_awaiting_requests);
    return main_awaiting_requests;
}

}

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

ContinuousBatchingPipeline::SpeculativeDecodingImpl::Pipelines
ContinuousBatchingPipeline::SpeculativeDecodingImpl::create_pipelines(const ov::genai::ModelDesc& main_model_desc,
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
    ov::AnyMap draft_properties = draft_model_desc.properties.empty() ? main_model_desc.properties : draft_model_desc.properties;
    // The main validates in a core pipeline. Fast draft never has an embedder.
    auto main = std::make_shared<ContinuousBatchingImpl>(main_model_desc.model,
                                                         main_model_tokenizer,
                                                         scheduler_configs.first,
                                                         main_device,
                                                         main_model_desc.properties,
                                                         main_model_desc.generation_config,
                                                         true);
    auto draft = std::make_shared<ContinuousBatchingForSpeculativeDecodingImpl>(
        draft_model_desc.model, draft_model_tokenizer, draft_model_desc.generation_config,
        scheduler_configs.second, draft_device, draft_properties);
    return {std::move(main), std::move(draft)};
}

ContinuousBatchingPipeline::SpeculativeDecodingImpl::SpeculativeDecodingImpl(const ov::genai::ModelDesc& main_model_desc,
                                                                             const ov::genai::ModelDesc& draft_model_desc)
    : SpeculativeDecodingImpl(create_pipelines(main_model_desc, draft_model_desc), {}, false) {
    m_tokenizer = main_model_desc.tokenizer;
}

ContinuousBatchingPipeline::SpeculativeDecodingImpl::SpeculativeDecodingImpl(Pipelines pipelines,
                                                                             DraftPipelineHook::Callbacks callbacks,
                                                                             bool needs_hidden_states)
    : m_main_pipeline(std::move(pipelines.main)),
      m_draft_pipeline(std::move(pipelines.draft)) {
    OPENVINO_ASSERT(m_main_pipeline, "Speculative decoding needs a main pipeline");
    m_draft_hook = std::make_shared<DraftPipelineHook>(m_draft_pipeline,
                                                       std::move(callbacks),
                                                       std::function<void()>{},
                                                       needs_hidden_states);
    m_draft_metrics = m_draft_hook;
    m_main_pipeline->set_speculation_hook(m_draft_hook);
    GENAI_DEBUG("Speculative decoding runs the draft through a hook on the main pipeline (hidden states: %d)",
                static_cast<int>(needs_hidden_states));
}

ContinuousBatchingPipeline::SpeculativeDecodingImpl::SpeculativeDecodingImpl(
    std::shared_ptr<ContinuousBatchingImpl> main,
    std::shared_ptr<SharedKvAssistantHook> assistant_hook)
    : m_main_pipeline(std::move(main)),
      m_assistant_hook(std::move(assistant_hook)) {
    OPENVINO_ASSERT(m_main_pipeline, "Speculative decoding needs a main pipeline");
    OPENVINO_ASSERT(m_assistant_hook, "Speculative decoding with a shared-KV assistant needs its hook");
    m_draft_metrics = m_assistant_hook;
    m_main_pipeline->set_speculation_hook(m_assistant_hook);
    GENAI_DEBUG("Speculative decoding drafts with a shared-KV assistant on the main pipeline");
}

std::shared_ptr<ContinuousBatchingPipeline::SpeculativeDecodingImpl>
ContinuousBatchingPipeline::SpeculativeDecodingImpl::create_with_shared_kv_assistant(
    const ov::genai::ModelDesc& main_model_desc,
    const ov::genai::ModelDesc& assistant_model_desc) {
    OPENVINO_ASSERT(main_model_desc.model, "The main model must not be null");
    OPENVINO_ASSERT(main_model_desc.inputs_embedder,
                    "The shared-KV assistant embeds tokens with the main text embeddings model, but the main model "
                    "has no inputs embedder");
    // Checked before the main model compiles, which is the slow part.
    SharedKvAssistantHook::validate_pipeline(main_model_desc.scheduler_config,
                                             main_model_desc.device,
                                             assistant_model_desc.device);
    SharedKvAssistantHook::expose_hidden_state_output(main_model_desc.model);
    auto main = std::make_shared<ContinuousBatchingImpl>(main_model_desc.model,
                                                         main_model_desc.inputs_embedder,
                                                         main_model_desc.tokenizer,
                                                         main_model_desc.scheduler_config,
                                                         main_model_desc.device,
                                                         main_model_desc.properties,
                                                         main_model_desc.generation_config,
                                                         true);
    auto hook = SharedKvAssistantHook::create(*main, main_model_desc, assistant_model_desc);
    // The constructor is protected, which make_shared cannot reach.
    std::shared_ptr<SpeculativeDecodingImpl> pipeline(new SpeculativeDecodingImpl(std::move(main), std::move(hook)));
    pipeline->m_tokenizer = main_model_desc.tokenizer;
    pipeline->m_inputs_embedder = main_model_desc.inputs_embedder;
    pipeline->m_model_input_type = ModelInputType::EMBEDDINGS;
    pipeline->m_embeddings_registry = std::make_shared<EmbeddingsRegistry>();
    return pipeline;
}

void ContinuousBatchingPipeline::SpeculativeDecodingImpl::reset_generate_metrics() {
    m_perf_metrics = ov::genai::SDPerModelsPerfMetrics();
    m_draft_metrics->reset_perf_metrics();
}

void ContinuousBatchingPipeline::SpeculativeDecodingImpl::copy_draft_metrics() {
    const SDPerModelsPerfMetrics draft = m_draft_metrics->perf_metrics();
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
    std::lock_guard<std::mutex> lock(m_step_mutex);
    if (m_assistant_hook) {
        m_assistant_hook->validate_request(sampling_params);
        return m_main_pipeline->add_request(request_id, input_ids, sampling_params, prompt_ids, lm_extra_inputs);
    }
    // A request without assistant tokens or a confidence threshold runs on the main alone.
    if (!sampling_params.is_assisting_generation()) {
        return m_main_pipeline->add_request(request_id, input_ids, sampling_params, prompt_ids, lm_extra_inputs);
    }
    OPENVINO_ASSERT(!m_draft_hook->has_draft_request(request_id),
                    "Request ",
                    request_id,
                    " already has a draft request");
    // Multimodal auxiliary inputs such as deepstack/visual tensors feed the main model only.
    const GenerationConfig draft_sampling_params = make_draft_sampling_params(sampling_params);
    m_draft_hook->register_draft_request(
        request_id,
        m_draft_pipeline->add_request(request_id, input_ids, draft_sampling_params, prompt_ids));
    try {
        return m_main_pipeline->add_request(request_id, input_ids, sampling_params, prompt_ids, lm_extra_inputs);
    } catch (...) {
        m_draft_hook->discard_draft_request(request_id);
        throw;
    }
}

GenerationHandle
ContinuousBatchingPipeline::SpeculativeDecodingImpl::add_request(uint64_t request_id,
                                                                 const std::string& prompt,
                                                                 const ov::genai::GenerationConfig& sampling_params) {
    std::lock_guard<std::mutex> lock(m_step_mutex);
    if (m_assistant_hook) {
        m_assistant_hook->validate_request(sampling_params);
        return m_main_pipeline->add_request(request_id, prompt, sampling_params);
    }
    if (!sampling_params.is_assisting_generation()) {
        return m_main_pipeline->add_request(request_id, prompt, sampling_params);
    }
    OPENVINO_ASSERT(!m_draft_hook->has_draft_request(request_id),
                    "Request ",
                    request_id,
                    " already has a draft request");
    m_draft_hook->register_draft_request(
        request_id,
        m_draft_pipeline->add_request(request_id, prompt, make_draft_sampling_params(sampling_params)));
    try {
        return m_main_pipeline->add_request(request_id, prompt, sampling_params);
    } catch (...) {
        m_draft_hook->discard_draft_request(request_id);
        throw;
    }
}

bool ContinuousBatchingPipeline::SpeculativeDecodingImpl::has_non_finished_requests() {
    return m_main_pipeline->has_non_finished_requests();
}

void ContinuousBatchingPipeline::SpeculativeDecodingImpl::step() {
    std::lock_guard<std::mutex> lock{m_step_mutex};
    const auto step_start = std::chrono::steady_clock::now();
    const double draft_before = m_draft_metrics->draft_microseconds();
    const size_t generated_before = m_draft_metrics->generated_tokens();

    // A failure needs no cleanup here: the core main fails its requests, and the hook fails the draft.
    m_main_pipeline->step();

    const auto step_end = std::chrono::steady_clock::now();
    m_pipeline_metrics = m_main_pipeline->get_metrics();
    const float step_duration = PerfMetrics::get_microsec(step_end - step_start);
    // The draft forward runs inside the main step and the hook times it; max() only absorbs rounding. The draft
    // update_request() and sync in on_step_result() stay in the main duration.
    const float main_duration =
        std::max(0.f, step_duration - static_cast<float>(m_draft_metrics->draft_microseconds() - draft_before));
    m_sd_metrics.main_duration += main_duration / 1e6;
    m_sd_metrics.draft_duration += (m_draft_metrics->draft_microseconds() - draft_before) / 1e6;

    const size_t num_generated_tokens = m_draft_metrics->generated_tokens() - generated_before;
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

    if (utils::env_setup_for_print_debug_info() && !m_main_pipeline->has_non_finished_requests()) {
        merged_sd_metrics().print(true);
        m_sd_metrics.clean_up();
        m_draft_metrics->drop_finished_requests();
    }
}

std::vector<EncodedGenerationResult>
ContinuousBatchingPipeline::SpeculativeDecodingImpl::generate(const std::vector<ov::Tensor>& input_ids,
                                                              const std::vector<GenerationConfig>& sampling_params,
                                                              const StreamerVariant& streamer,
                                                              const std::optional<std::vector<std::pair<ov::Tensor, std::optional<int64_t>>>>& position_ids,
                                                              const std::optional<std::vector<ov::Tensor>>& prompt_ids,
                                                              const std::optional<std::vector<std::unordered_map<std::string, ov::Tensor>>>& lm_extra_inputs_list) {
    OPENVINO_ASSERT(input_ids.size() == sampling_params.size(),
                    "generate() needs one generation config per prompt, got ",
                    sampling_params.size(),
                    " for ",
                    input_ids.size());
    const auto streamer_ptr = std::make_shared<ThreadedStreamerWrapper>(streamer, m_tokenizer);
    OPENVINO_ASSERT(!streamer_ptr->has_callback() ||
                    (input_ids.size() == 1 &&
                     (sampling_params[0].is_greedy_decoding() || sampling_params[0].is_multinomial())),
                    "Streaming only supports batch size=1 with greedy/multinomial");
    std::vector<GenerationConfig> configs = sampling_params;
    for (GenerationConfig& config : configs) {
        if (config.assistant_confidence_threshold == 0.f &&
            (!config.num_assistant_tokens.has_value() || config.num_assistant_tokens.value() == 0)) {
            // The assistant has no default of its own; the main generation config may set one.
            config.num_assistant_tokens = m_draft_pipeline
                                              ? std::optional<size_t>(m_draft_pipeline->default_num_assistant_tokens)
                                              : m_main_pipeline->get_config().num_assistant_tokens;
        }
    }
    return generate_requests(input_ids, configs, streamer_ptr, position_ids, prompt_ids, lm_extra_inputs_list);
}

std::vector<EncodedGenerationResult> ContinuousBatchingPipeline::SpeculativeDecodingImpl::generate_requests(
    const std::vector<ov::Tensor>& input_ids,
    const std::vector<GenerationConfig>& sampling_params,
    const std::shared_ptr<ThreadedStreamerWrapper>& streamer_ptr,
    const std::optional<std::vector<std::pair<ov::Tensor, std::optional<int64_t>>>>& position_ids,
    const std::optional<std::vector<ov::Tensor>>& prompt_ids,
    const std::optional<std::vector<std::unordered_map<std::string, ov::Tensor>>>& lm_extra_inputs_list) {
    reset_generate_metrics();

    OPENVINO_ASSERT(!has_non_finished_requests(),
                    "Generate cannot be called while ContinuousBatchingPipeline is already running");

    const auto t_start = std::chrono::steady_clock::now();

    for (size_t i = 1; i < sampling_params.size(); ++i) {
        OPENVINO_ASSERT(sampling_params[i - 1].adapters == sampling_params[i].adapters,
                        "LoRA adapters must be same for all requests");
    }
    m_main_pipeline->set_adapters(sampling_params[0].adapters);
    if (m_draft_pipeline) {
        m_draft_pipeline->set_adapters(sampling_params[0].adapters);
    }

    if (position_ids.has_value()) {
        OPENVINO_ASSERT(position_ids->size() == input_ids.size(),
                        "position_ids size must match input_ids size.");
    }
    if (lm_extra_inputs_list.has_value()) {
        OPENVINO_ASSERT(lm_extra_inputs_list->size() == input_ids.size(),
                        "lm_extra_inputs_list size must match input_ids size.");
    }

    std::vector<GenerationHandle> main_generations;
    try {
        for (size_t rid = 0; rid < input_ids.size(); ++rid) {
            const bool has_valid_prompt_ids = prompt_ids.has_value() && rid < prompt_ids->size();

            if (position_ids.has_value() && m_inputs_embedder) {
                const auto [position_ids_tensor, rope_delta] = (*position_ids)[rid];
                m_inputs_embedder->set_position_ids(position_ids_tensor);
                // TODO: The rope_delta here has to be recomputed, if rope_delta is not provided then a stale value is used
                if (rope_delta.has_value()) {
                    m_inputs_embedder->set_rope_delta(*rope_delta);
                }
            }

            main_generations.push_back(add_request(
                rid,
                input_ids[rid],
                sampling_params[rid],
                has_valid_prompt_ids ? std::make_optional((*prompt_ids)[rid]) : std::nullopt,
                lm_extra_inputs_list.has_value() ? std::make_optional((*lm_extra_inputs_list)[rid]) : std::nullopt));
        }
    } catch (...) {
        std::lock_guard<std::mutex> lock{m_step_mutex};
        for (size_t rid = 0; rid < main_generations.size(); ++rid) {
            discard_request(rid);
        }
        throw;
    }

    const std::vector<SequenceGroup::Ptr> all_requests = m_main_pipeline->get_awaiting_requests();
    GenerationHandle& generation = main_generations.at(0);

    streamer_ptr->start();
    while (has_non_finished_requests()) {
        try {
            step();
        } catch (...) {
            // The core main released its requests when its step failed.
            if (m_draft_pipeline) {
                m_draft_pipeline->finish_request();
            }
            streamer_ptr->end();
            std::rethrow_exception(std::current_exception());
        }
        stream_tokens(streamer_ptr, generation);
    }
    streamer_ptr->end();

    OPENVINO_ASSERT(!m_draft_pipeline || m_draft_pipeline->is_requests_empty(),
                    "Internal error: the draft requests are supposed to be dropped within step() function as completed");

    copy_draft_metrics();
    const uint64_t generate_duration_us = PerfMetrics::get_microsec(std::chrono::steady_clock::now() - t_start);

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

        m_perf_metrics.raw_metrics.generate_durations.clear();
        m_perf_metrics.raw_metrics.generate_durations.emplace_back(generate_duration_us);
        m_perf_metrics.num_input_tokens = request->get_prompt_len();
        m_perf_metrics.num_prefix_cache_hit_tokens = request->get_num_prefix_cache_hit_tokens();
        m_perf_metrics.evaluate_statistics(t_start);

        result.perf_metrics = m_perf_metrics;
        result.extended_perf_metrics = std::make_shared<SDPerModelsPerfMetrics>(m_perf_metrics);
        results.push_back(std::move(result));
    }

    OPENVINO_ASSERT(results.size() == input_ids.size());
    return results;
}

void ContinuousBatchingPipeline::SpeculativeDecodingImpl::discard_request(uint64_t request_id) {
    m_main_pipeline->discard_awaiting_request(request_id);
    if (m_draft_hook) {
        m_draft_hook->discard_draft_request(request_id);
    }
}

SpeculativeDecodingMetrics
ContinuousBatchingPipeline::SpeculativeDecodingImpl::get_speculative_decoding_metrics() {
    std::lock_guard<std::mutex> lock{m_step_mutex};
    return merged_sd_metrics();
}

SpeculativeDecodingMetrics ContinuousBatchingPipeline::SpeculativeDecodingImpl::merged_sd_metrics() const {
    // The hook keeps the per-request draft metrics; this instance keeps the totals the debug summary cleans up.
    SpeculativeDecodingMetrics metrics = m_draft_metrics->get_metrics();
    metrics.draft_duration = m_sd_metrics.draft_duration;
    metrics.main_duration = m_sd_metrics.main_duration;
    metrics.m_generated_len = m_sd_metrics.m_generated_len;
    return metrics;
}

}  // namespace ov::genai

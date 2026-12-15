// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <atomic>
#include <new>
#include <optional>
#include <thread>
#include <utility>

#include "les_predictor/les_predictor.hpp"
#include "openvino/genai/cache_eviction.hpp"

#ifdef __APPLE__
#    include <sys/sysctl.h>
#    include <sys/types.h>
#elif !defined(_WIN32)
#    include <sys/sysinfo.h>
#endif

#include "continuous_batching/cache/cache_orchestrator.hpp"
#include "continuous_batching/cache/cache_state_dumper.hpp"
#include "continuous_batching/paged_attention_transformations.hpp"
#include "continuous_batching/pipeline_impl.hpp"
#include "lora/helper.hpp"
#include "omni/omni_streamer_step_hook.hpp"
#include "openvino/genai/text_streamer.hpp"
#include "openvino/pass/sdpa_to_paged_attention.hpp"
#include "sampling/candidates_validation.hpp"
#include "utils.hpp"

namespace {

// Returns available RAM memory on system if possible, otherwise returns std::numeric_limits<std::streamsize>::max()
size_t get_available_cpu_memory() {
#ifdef __APPLE__
    int64_t memsize;
    size_t len = sizeof(memsize);
    if (sysctlbyname("hw.memsize", &memsize, &len, NULL, 0) == 0) {
        return memsize;
    }
#endif

#if !defined(_WIN32)
    std::string token;
    std::ifstream file("/proc/meminfo");
    if (file.is_open()) {
        while (file >> token) {
            if (token == "MemTotal:") {
                size_t mem;
                if (file >> mem) {
                    constexpr auto max_bytes = std::numeric_limits<size_t>::max() / 1024;
                    if (mem > max_bytes) {
                        return std::numeric_limits<size_t>::max();
                    }
                    return mem * 1024;
                } else {
                    return std::numeric_limits<size_t>::max();
                }
            }
            file.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
        }
    }
#endif
    return std::numeric_limits<size_t>::max();
}

// Returns 0 when the model does not export intermediate hidden states.
size_t get_hidden_state_bytes_per_token(const ov::CompiledModel& compiled_model) {
    for (const auto& output : compiled_model.outputs()) {
        if (output.get_names().count("intermediate_hidden_states") == 0) {
            continue;
        }
        const ov::PartialShape& shape = output.get_partial_shape();
        OPENVINO_ASSERT(shape.rank().is_static() && shape.size() > 0 && shape[shape.size() - 1].is_static(),
                        "intermediate_hidden_states must have a static hidden size, got shape ",
                        shape);
        return static_cast<size_t>(shape[shape.size() - 1].get_length()) * output.get_element_type().size();
    }
    return 0;
}

}  // namespace

namespace ov::genai {
template <class... Ts>
struct overloaded : Ts... {
    using Ts::operator()...;
};

namespace {

// Pads a window to its static width; the sampler never accepts -1.
constexpr int64_t PADDING_TOKEN_ID = -1;

GenerationFinishReason model_stop_reason(GenerationFinishReason reason) {
    return reason == GenerationFinishReason::TOOL_CALL || reason == GenerationFinishReason::LENGTH
               ? reason
               : GenerationFinishReason::STOP;
}

void set_finish_reason(const std::vector<Sequence::Ptr>& sequences, GenerationFinishReason reason) {
    for (const auto& sequence : sequences) {
        sequence->set_finish_reason(reason);
    }
}

// ov::Exception has no public constructor, so the error that fails only this request is thrown and caught.
std::exception_ptr missing_next_input_error(uint64_t request_id) {
    try {
        OPENVINO_THROW("Request ",
                       request_id,
                       " goes on but its step hook outcome lacks next_embedding or position_ids, which a pipeline "
                       "without an inputs embedder needs");
    } catch (...) {
        return std::current_exception();
    }
}

}  // namespace
template <class... Ts>
overloaded(Ts...) -> overloaded<Ts...>;

void prepare_model_for_paged_attention(const std::shared_ptr<ov::Model>& model,
                                       const SchedulerConfig& scheduler_config) {
    // A speculative strategy converts the main model itself, for example with a query-to-query bias input.
    const auto& ops = model->get_ops();
    if (std::any_of(ops.begin(), ops.end(), [](const std::shared_ptr<ov::Node>& op) {
            return std::string(op->get_type_name()) == "PagedAttentionExtension";
        })) {
        GENAI_DEBUG("The model already has PagedAttentionExtension operations, so it is not converted again");
        return;
    }
    const bool need_per_layer_kv_cache_control = scheduler_config.use_cache_eviction;
    const bool allow_cache_rotation = scheduler_config.cache_eviction_config.apply_rotation;
    const bool allow_xattention = scheduler_config.use_sparse_attention &&
                                  scheduler_config.sparse_attention_config.mode == SparseAttentionMode::XATTENTION;
    const bool allow_score_aggregation = true;
    const bool allow_adaptive_rkv = scheduler_config.use_cache_eviction &&
                                    scheduler_config.cache_eviction_config.aggregation_mode == AggregationMode::ADAPTIVE_RKV;

    ov::pass::SDPAToPagedAttention(need_per_layer_kv_cache_control,
                                   need_per_layer_kv_cache_control,
                                   allow_score_aggregation,
                                   allow_cache_rotation,
                                   allow_xattention,
                                   allow_adaptive_rkv)
        .run_on_model(model);
    model->validate_nodes_and_infer_types();
    utils::apply_gather_before_matmul_transformation(model);
}

ContinuousBatchingPipeline::ContinuousBatchingImpl::ContinuousBatchingImpl(
    const std::shared_ptr<ov::Model>& model,
    const Tokenizer& tokenizer,
    const SchedulerConfig& scheduler_config,
    const std::string& device,
    const ov::AnyMap& properties,
    const ov::genai::GenerationConfig& generation_config,
    bool is_validation_mode_enabled) {
    m_tokenizer = tokenizer;
    m_generation_config = generation_config;
    m_is_validation_mode_enabled = is_validation_mode_enabled;

    prepare_model_for_paged_attention(model, scheduler_config);
    initialize_pipeline(model, scheduler_config, device, properties);
}

ContinuousBatchingPipeline::ContinuousBatchingImpl::ContinuousBatchingImpl(
    const std::shared_ptr<ov::Model>& model,
    std::shared_ptr<InputsEmbedder> inputs_embedder,
    const Tokenizer& tokenizer,
    const SchedulerConfig& scheduler_config,
    const std::string& device,
    const ov::AnyMap& properties,
    const ov::genai::GenerationConfig& generation_config,
    bool is_validation_mode_enabled) {
    m_tokenizer = tokenizer;
    m_generation_config = generation_config;
    m_is_validation_mode_enabled = is_validation_mode_enabled;
    m_inputs_embedder = inputs_embedder;

    prepare_model_for_paged_attention(model, scheduler_config);
    initialize_pipeline(model, scheduler_config, device, properties);
    _init_embeddings_inputs();
}

void ContinuousBatchingPipeline::ContinuousBatchingImpl::_init_embeddings_inputs() {
    if (m_inputs_embedder) {
        m_sampler->set_suppressed_token_ids(m_inputs_embedder->get_suppressed_token_ids());
        // Note: set_inputs_embedder also sets the embedding model internally.
        m_model_runner->set_inputs_embedder(m_inputs_embedder);
    } else {
        // forward() needs the fillers for embeddings inputs; null callbacks fail only if a request carries their input.
        m_model_runner->set_extra_input_fillers(create_extra_input_fillers(nullptr, nullptr));
    }
    m_model_input_type = ModelInputType::EMBEDDINGS;
    m_embeddings_registry = std::make_shared<EmbeddingsRegistry>();
}

ContinuousBatchingPipeline::ContinuousBatchingImpl::~ContinuousBatchingImpl() {
    // manually release all blocks, which can re-initialize OpenVINO plugins during destruction
    if (m_model_runner) {
        try {
            m_model_runner->get_infer_request().get_compiled_model().release_memory();
        } catch (...) {
        }
    }

    if (m_scheduler) {
        try {
            m_scheduler->release();
        } catch (...) {
        }
    }
}

void ContinuousBatchingPipeline::ContinuousBatchingImpl::_pull_awaiting_requests() {
    std::lock_guard<std::mutex> lock{m_awaiting_requests_mutex};
    // Every pulled request is in m_requests before the hook runs, so a throwing hook leaves it to _fail_pipeline.
    m_requests.insert(m_requests.end(), m_awaiting_requests.begin(), m_awaiting_requests.end());
    const std::vector<SequenceGroup::Ptr> pulled = std::move(m_awaiting_requests);
    m_awaiting_requests.clear();
    if (m_speculation_hook) {
        std::vector<SequenceGroup::Ptr> failed;
        // The lock stays held because add_request() restores prefixes in the scheduler under it.
        for (const SequenceGroup::Ptr& request : pulled) {
            const size_t matched_prefix = m_speculation_hook->on_request_added(request);
            // Inserted before the rewind, whose assert fails the pipeline, so the hook still hears of the removal.
            m_speculation_requests.insert(request->get_request_id());
            if (!_rewind_awaiting_request_prefix(request, matched_prefix)) {
                failed.push_back(request);
            }
        }
        _release_failed_requests(failed);
    }
    m_pipeline_metrics.requests = m_requests.size();
}

bool ContinuousBatchingPipeline::ContinuousBatchingImpl::_rewind_awaiting_request_prefix(
    const SequenceGroup::Ptr& request,
    size_t processed_tokens) {
    const size_t current_processed_tokens = request->get_num_processed_tokens();
    OPENVINO_ASSERT(processed_tokens <= current_processed_tokens,
                    "Cannot rewind awaiting request forward, request_id=",
                    request->get_request_id(),
                    ", current_processed_tokens=",
                    current_processed_tokens,
                    ", target_processed_tokens=",
                    processed_tokens);
    if (processed_tokens == current_processed_tokens) {
        return true;
    }
    if (!m_scheduler->has_linear_attention_cache()) {
        request->update_processed_tokens_num(processed_tokens);
        request->set_num_prefix_cache_hit_tokens(processed_tokens);
        std::vector<SequenceGroup::Ptr> requests_to_cleanup{request};
        m_scheduler->clean_empty_blocks(requests_to_cleanup);
        return true;
    }
    // A plain rewind would keep the live linear-attention state at the restored checkpoint. The restore picks a
    // KV position and a checkpoint that agree, at or below the hook's prefix.
    try {
        _restore_awaiting_request_prefix(request, processed_tokens);
    } catch (const std::bad_alloc&) {
        GENAI_WARN("Request %llu failed: out of memory while restoring its prefix up to %zu tokens",
                   static_cast<unsigned long long>(request->get_request_id()),
                   processed_tokens);
        request->fail_generation(std::current_exception());
        return false;
    }
    GENAI_DEBUG("Request %llu prefix restored again: hook=%zu main=%zu",
                static_cast<unsigned long long>(request->get_request_id()),
                processed_tokens,
                request->get_num_processed_tokens());
    return true;
}

void ContinuousBatchingPipeline::ContinuousBatchingImpl::_restore_awaiting_request_prefix(
    const SequenceGroup::Ptr& request,
    size_t ceiling) {
    for (const auto& sequence : request->get_sequences()) {
        m_scheduler->free_sequence(sequence->get_id());
    }
    request->update_processed_tokens_num(0);
    m_scheduler->restore_cached_blocks(request, ceiling);
    request->set_num_prefix_cache_hit_tokens(request->get_num_processed_tokens());
}

void ContinuousBatchingPipeline::ContinuousBatchingImpl::initialize_pipeline(std::shared_ptr<ov::Model> model,
                                                                             const SchedulerConfig& scheduler_config,
                                                                             const std::string& device,
                                                                             const ov::AnyMap& properties) {
    m_device = device;
    SchedulerConfig normalized_config = scheduler_config;
    normalized_config.validate();

    // Resolve per-role MODEL_PROPERTIES overlay for the language model and
    // strip the GenAI-only MODEL_PROPERTIES meta key before reaching the OV plugin.
    const auto language_model_properties = utils::get_model_properties(properties, "language_model", device);

    // apply LoRA
    auto filtered_properties = extract_adapters_from_properties(language_model_properties, &m_generation_config.adapters);
    if (m_generation_config.adapters) {
        m_generation_config.adapters->set_tensor_name_prefix("base_model.model.");
        set_foreign_tensor_name_prefix(*m_generation_config.adapters,
                                      m_inputs_embedder ? m_inputs_embedder->get_lora_tensor_prefix() : std::nullopt);
        m_adapter_controller = AdapterController(model, *m_generation_config.adapters, device);
    }
    // lookahead expert scheduling: the LES predictor heads run in the device plugin, apart from the model
    std::optional<LESPredictor> les_predictor;
    if (les::extract_from_properties(filtered_properties, les_predictor)) {
        les::add_plugin_properties(filtered_properties, device, model, *les_predictor);
    }
    // Extract sampler_num_threads property if exists and remove it from properties
    size_t sampler_num_threads = std::thread::hardware_concurrency();
    auto sampler_num_threads_it = filtered_properties->find("sampler_num_threads");
    if (sampler_num_threads_it != filtered_properties->end()) {
        sampler_num_threads = sampler_num_threads_it->second.as<size_t>();
        filtered_properties.fork().erase("sampler_num_threads");  // do not use iterator sampler_num_threads_it because
                                                                  // a forked container may not be the same container
    }

    ov::CompiledModel compiled_model = utils::singleton_core().compile_model(model, device, *filtered_properties);
    std::vector<std::string> execution_devices = compiled_model.get_property(ov::execution_devices);
    const bool all_gpu_device =
        std::all_of(execution_devices.begin(), execution_devices.end(), [&](const std::string& device) {
            return device.find("GPU") != std::string::npos;
        });
    OPENVINO_ASSERT(all_gpu_device || execution_devices.size() == 1,
                    "Continuous batching: execution device is expected to be single CPU / single GPU / multi GPUs");
    const std::string execution_device = execution_devices[0];

    ov::genai::utils::print_compiled_model_properties(compiled_model, "LLM with Paged Attention");
    ov::InferRequest infer_request = compiled_model.create_infer_request();

    // Detect cache types, create managers and block managers, normalize config
    auto get_available_memory = [&execution_device](const std::string& /*device*/, size_t num_cache_tensors) -> size_t {
        if (execution_device.find("GPU") != std::string::npos) {
            return utils::get_available_gpu_memory(execution_device, num_cache_tensors);
        }
        return get_available_cpu_memory();
    };
    const size_t hidden_state_bytes_per_token =
        normalized_config.enable_prefix_caching ? get_hidden_state_bytes_per_token(compiled_model) : 0;
    auto cache_orchestrator =
        CacheOrchestrator::create(infer_request, normalized_config, get_available_memory, hidden_state_bytes_per_token);
    m_cache_orchestrator = cache_orchestrator;
    m_num_decoder_layers = cache_orchestrator->get_num_kv_layers();

    if (cache_orchestrator->has_kv_cache()) {
        const auto& kv_cache_manager = static_cast<const KVCacheManager&>(cache_orchestrator->get_cache_manager(CacheType::KV_CACHE));
        // Sparse attention selects KV blocks by logical index, so blocks can't be evicted or skipped.
        OPENVINO_ASSERT(!kv_cache_manager.has_qsa_index_caches()
            || (!normalized_config.use_cache_eviction && !normalized_config.use_sparse_attention),
            "SchedulerConfig use_cache_eviction and use_sparse_attention must be false for models with sparse attention"
            ", got use_cache_eviction=", normalized_config.use_cache_eviction,
            ", use_sparse_attention=", normalized_config.use_sparse_attention);
    }
    // The sampler reads logprob_token_ids from the "logits" output, so they are checked against its vocabulary size.
    const auto logits_pshape = model->output("logits").get_partial_shape();
    if (logits_pshape.rank().is_static()) {
        const auto& vocab_dim = logits_pshape[logits_pshape.rank().get_length() - 1];
        if (vocab_dim.is_static()) {
            m_vocab_size = static_cast<size_t>(vocab_dim.get_length());
        }
    }

    bool can_use_partial_preemption = true;
    if (execution_device.find("GPU") != std::string::npos && !normalized_config.dynamic_split_fuse) {
        // in case of executing a `vLLM-like` pipeline, it's better not to use partial eviction on the GPU,
        // as it may lead to performance slowdown
        can_use_partial_preemption = false;
    }

    // Continuous batching scheduler and model runner instantiation
    bool is_use_xattention = scheduler_config.use_sparse_attention &&
                             scheduler_config.sparse_attention_config.mode == SparseAttentionMode::XATTENTION;
    bool is_use_cache_eviction = scheduler_config.use_cache_eviction;
    bool is_use_per_layer_kv_block_indices = cache_orchestrator->needs_per_layer_kv_block_indices();
    const size_t kv_block_size = cache_orchestrator->get_block_size(CacheType::KV_CACHE);
    if (is_use_cache_eviction) {
        const auto& eviction_config = scheduler_config.cache_eviction_config;
        m_scheduler = std::make_shared<ContinuousBatchingScheduler>(cache_orchestrator, normalized_config, can_use_partial_preemption, eviction_config.snapkv_window_size, m_is_validation_mode_enabled);

        bool is_apply_rotation = eviction_config.apply_rotation;
        bool is_use_adaptive_rkv = (eviction_config.aggregation_mode == AggregationMode::ADAPTIVE_RKV);
        m_model_runner = std::make_shared<ModelRunner>(infer_request,
                                                       kv_block_size,
                                                       m_num_decoder_layers,
                                                       /* collect_attention_scores = */ true,
                                                       is_use_per_layer_kv_block_indices,
                                                       /* is_use_rotation_inputs = */ is_apply_rotation,
                                                       /* is_aggregate_attention_scores = */ true,
                                                       is_use_xattention,
                                                       is_use_adaptive_rkv);
        if (eviction_config.apply_rotation) {
            const auto& kv_mgr = static_cast<const KVCacheManager&>(cache_orchestrator->get_cache_manager(CacheType::KV_CACHE));
            _prepare_rotation_data_storage(normalized_config, kv_mgr.get_v_head_size(0));
        }
    } else {
        m_scheduler = std::make_shared<ContinuousBatchingScheduler>(cache_orchestrator, normalized_config, can_use_partial_preemption, 1, m_is_validation_mode_enabled);
        m_model_runner =
            std::make_shared<ModelRunner>(infer_request, kv_block_size, m_num_decoder_layers,
                                                       /* collect_attention_scores = */ false,
                                                       is_use_per_layer_kv_block_indices,
                                                       /* is_use_rotation_inputs = */ false,
                                                       /* is_aggregate_attention_scores = */ false,
                                                       is_use_xattention,
                                                       /* is_use_adaptive_rkv = */ false);
    }
    _install_hidden_state_export_policy();

    if (hidden_state_bytes_per_token > 0) {
        m_hidden_state_cache = std::make_unique<HiddenStateCache>([cache_orchestrator, kv_block_size] {
            return cache_orchestrator->get_block_manager(CacheType::KV_CACHE).get_total_block_count() * kv_block_size;
        });
    }

    m_sampler = std::make_shared<Sampler>(m_tokenizer, sampler_num_threads);

    // If eos_token_id was not provided, take value
    if (m_generation_config.eos_token_id == -1)
        m_generation_config.set_eos_token_id(m_tokenizer.get_eos_token_id());
};

void ContinuousBatchingPipeline::ContinuousBatchingImpl::_prepare_rotation_data_storage(
    const SchedulerConfig& normalized_config,
    size_t embedding_size) {
    m_rotation_deltas_stores.reserve(m_num_decoder_layers);
    ov::Shape rotation_deltas_store_shape{normalized_config.num_kv_blocks,
                                          1};  // last dim can be later changed to BLOCK_SIZE for per-token granularity
    for (size_t i = 0; i < m_num_decoder_layers; i++) {
        ov::Tensor store(ov::element::i32, rotation_deltas_store_shape);
        std::memset(store.data(), 0, store.get_byte_size());
        m_rotation_deltas_stores.push_back(store);
    }

    size_t max_sequence_cache_occupation_length_in_blocks = normalized_config.max_num_batched_tokens / m_scheduler->get_block_size(CacheType::KV_CACHE)  + 1;
    m_cache_rotation_calculator = std::make_shared<CacheRotationCalculator>(
        m_scheduler->get_block_size(CacheType::KV_CACHE),
        max_sequence_cache_occupation_length_in_blocks,
        embedding_size);
    auto rotation_trig_lut = ov::Tensor(ov::element::f32, ov::Shape{max_sequence_cache_occupation_length_in_blocks, embedding_size});
    float* rotation_trig_lut_data = rotation_trig_lut.data<float>();
    std::memset(rotation_trig_lut_data, 0, rotation_trig_lut.get_byte_size());

    const auto& cos_lut = m_cache_rotation_calculator->get_cos_lut();
    const auto& sin_lut = m_cache_rotation_calculator->get_sin_lut();

    for (size_t pos_idx = 0; pos_idx < max_sequence_cache_occupation_length_in_blocks; pos_idx++) {
        for (size_t embedding_pair_idx = 0; embedding_pair_idx < cos_lut[0].size(); embedding_pair_idx++) {
            rotation_trig_lut_data[pos_idx * embedding_size + embedding_pair_idx] =
                cos_lut[pos_idx][embedding_pair_idx];
            rotation_trig_lut_data[pos_idx * embedding_size + embedding_size / 2 + embedding_pair_idx] =
                sin_lut[pos_idx][embedding_pair_idx];
        }
    }

    m_model_runner->set_cache_rotation_trig_lut(std::move(rotation_trig_lut));
}

GenerationHandle ContinuousBatchingPipeline::ContinuousBatchingImpl::add_request(
    uint64_t request_id,
    const ov::Tensor& input_ids,
    const ov::genai::GenerationConfig& sampling_params,
    std::optional<ov::Tensor> prompt_ids,
    std::optional<std::unordered_map<std::string, ov::Tensor>> lm_extra_inputs) {
    return _add_request(request_id,
                        input_ids,
                        sampling_params,
                        std::move(prompt_ids),
                        std::move(lm_extra_inputs),
                        nullptr);
}

GenerationHandle ContinuousBatchingPipeline::ContinuousBatchingImpl::_add_request(
    uint64_t request_id,
    const ov::Tensor& input_ids,
    const GenerationConfig& sampling_params,
    std::optional<ov::Tensor> prompt_ids,
    std::optional<std::unordered_map<std::string, ov::Tensor>> lm_extra_inputs,
    std::shared_ptr<StepRequestPayload> step_payload) {
    std::shared_ptr<IStepHook> step_hook;
    {
        std::lock_guard<std::mutex> lock{m_awaiting_requests_mutex};
        _throw_if_failed();
        // A null copy is harmless: a hook installs only on an empty pipeline, and this request is pushed later.
        step_hook = m_step_hook;
    }

    auto sampling_params_copy = sampling_params;
    // If stop_token_ids were not provided, take value from default m_generation_config
    if (sampling_params_copy.stop_token_ids.empty())
        sampling_params_copy.stop_token_ids = m_generation_config.stop_token_ids;
    // If eos_token_id was not provided, take value from default m_generation_config
    if (sampling_params_copy.eos_token_id == -1)
        sampling_params_copy.set_eos_token_id(m_generation_config.eos_token_id);
    sampling_params_copy.validate();
    // Beam search selects tokens without the LogitProcessor, so it would sample suppressed ids
    OPENVINO_ASSERT(!sampling_params_copy.is_beam_search() || !m_inputs_embedder ||
                        m_inputs_embedder->get_suppressed_token_ids().empty(),
                    "Beam search is not supported for this model because it has suppressed token ids");

    if (utils::requests_token_logprobs(sampling_params_copy)) {
        // The pipeline that verifies draft candidates takes their tokens without the results.
        OPENVINO_ASSERT(!m_is_validation_mode_enabled,
                        "'top_logprobs' and 'logprob_token_ids' are not supported with assisting generation");
        // A failure in step() would fail every running request.
        OPENVINO_ASSERT(sampling_params_copy.logprob_token_ids.empty() || m_vocab_size > 0,
                        "'logprob_token_ids' requires a model with a static vocabulary size");
        utils::assert_logprob_token_ids_in_vocab(sampling_params_copy, m_vocab_size);
    }

    StepRequestInputs request_inputs{input_ids, std::move(prompt_ids), {}, std::nullopt};
    std::unique_ptr<StepRequestState> step_state;
    if (step_hook) {
        step_state = step_hook->before_add_request(request_inputs, step_payload);
    }
    const ov::Tensor& inputs = request_inputs.inputs;
    // Step work assumes one running sequence per request.
    OPENVINO_ASSERT(!step_state ||
                        ((sampling_params_copy.is_greedy_decoding() || sampling_params_copy.is_multinomial()) &&
                         sampling_params_copy.num_return_sequences == 1 &&
                         !sampling_params_copy.is_assisting_generation() && !m_is_validation_mode_enabled),
                    "Model-specific step work supports one greedy or sampled sequence per request, without beam "
                    "search, tree search, assisted generation or prompt lookup");
    OPENVINO_ASSERT(!step_payload || step_state,
                    "Request ", request_id, " carries a step payload that no step hook took");
    OPENVINO_ASSERT(m_inputs_embedder || m_model_input_type != ModelInputType::EMBEDDINGS || step_state,
                    "Request ",
                    request_id,
                    " needs a step hook state on a pipeline without an inputs embedder");
    OPENVINO_ASSERT(
        m_inputs_embedder || m_model_input_type != ModelInputType::EMBEDDINGS || request_inputs.position_ids,
        "Request ",
        request_id,
        " needs prefill position ids from the step hook on a pipeline without an inputs embedder");

    size_t prompt_len;
    if (inputs.get_shape().size() > 1) {
        prompt_len = inputs.get_shape()[1];
    } else {
        prompt_len = inputs.get_size();
    }
    OPENVINO_ASSERT(sampling_params_copy.max_length > prompt_len,
                    "'max_length' must be greater than the number of prompt tokens");
    if (m_is_validation_mode_enabled && sampling_params_copy.is_assisting_generation()) {
        // The scheduler runs the validation windows of all sequences of a request in one forward, so a request whose
        // windows exceed the budget would fail every request of the pipeline. A confidence-driven draft proposes at
        // least one candidate.
        const size_t num_candidates = std::max<size_t>(sampling_params_copy.num_assistant_tokens.value_or(0), 1);
        const size_t validation_window = num_candidates + 1;
        const size_t max_num_batched_tokens = m_scheduler->get_config().max_num_batched_tokens;
        OPENVINO_ASSERT(max_num_batched_tokens >= validation_window * sampling_params_copy.num_return_sequences,
                        "max_num_batched_tokens (", max_num_batched_tokens,
                        ") is too small to ever schedule the speculative validation windows of ",
                        sampling_params_copy.num_return_sequences, " sequences of ", validation_window,
                        " tokens each (1 base + ", num_candidates, " candidates) for request ", request_id,
                        "; increase max_num_batched_tokens to at least (num_assistant_tokens + 1) * num_return_sequences");
    }

    OPENVINO_ASSERT(!request_inputs.position_ids || m_model_input_type == ModelInputType::EMBEDDINGS,
                    "Request ",
                    request_id,
                    " got prefill position ids from the step hook, which only an embeddings pipeline takes");
    std::shared_ptr<SequenceGroup> sequence_group;
    if (m_model_input_type == ModelInputType::EMBEDDINGS) {
        ov::Tensor position_ids;
        std::optional<int64_t> rope_delta;
        if (request_inputs.position_ids) {
            const auto& hook_position_ids = *request_inputs.position_ids;
            const auto rank = hook_position_ids.get_shape().size();
            OPENVINO_ASSERT(hook_position_ids.get_element_type() == ov::element::i64 && (rank == 2 || rank == 3),
                            "Prefill position ids of request ",
                            request_id,
                            " must be i64 [1, n] or [3, 1, n], got ",
                            hook_position_ids.get_element_type(),
                            " ",
                            hook_position_ids.get_shape());
            // The sequence keeps a one-token tensor as is, and the hook may reuse its buffer.
            position_ids = ov::Tensor(ov::element::i64, hook_position_ids.get_shape());
            hook_position_ids.copy_to(position_ids);
            OPENVINO_ASSERT(position_ids.get_shape().back() == prompt_len,
                            "Prefill position ids of request ",
                            request_id,
                            " cover ",
                            position_ids.get_shape().back(),
                            " tokens, but the prompt has ",
                            prompt_len);
            rope_delta = 0;
        } else {
            std::tie(position_ids, rope_delta) = m_inputs_embedder->get_position_ids(prompt_len, 0);
        }
        sequence_group = std::make_shared<SequenceGroup>(request_id,
                                                         inputs,
                                                         sampling_params_copy,
                                                         lm_extra_inputs,
                                                         position_ids,
                                                         rope_delta,
                                                         request_inputs.prompt_ids);
    }
    else {
        sequence_group = std::make_shared<SequenceGroup>(request_id,
                                                         inputs,
                                                         sampling_params_copy);
    }
    sequence_group->set_sampling_overrides(std::move(request_inputs.sampling_overrides));
    // Until the queue push below, a throw destroys the state without after_remove_request().
    sequence_group->set_step_state(std::move(step_state));

    {
        std::lock_guard<std::mutex> lock{m_awaiting_requests_mutex};
        _throw_if_failed();
        initialize_prefix_cache(sequence_group);
        sequence_group->set_num_prefix_cache_hit_tokens(sequence_group->get_num_processed_tokens());
        m_awaiting_requests.push_back(sequence_group);
    }

    return std::make_shared<GenerationHandleImpl>(sequence_group->get_generation_stream(), sampling_params_copy);
}

GenerationHandle ContinuousBatchingPipeline::ContinuousBatchingImpl::add_request(
    uint64_t request_id,
    const std::string& prompt,
    const ov::genai::GenerationConfig& sampling_params) {
    {
        std::lock_guard<std::mutex> lock{m_awaiting_requests_mutex};
        _throw_if_failed();
    }

    if (m_model_input_type == ModelInputType::TOKENS) {
        static ManualTimer timer("tokenize");
        timer.start();
        ov::Tensor inputs = m_tokenizer.encode(prompt).input_ids;
        timer.end();
        return add_request(request_id, inputs, sampling_params);
    } else if (m_model_input_type == ModelInputType::EMBEDDINGS) {
        return ContinuousBatchingPipeline::IContinuousBatchingPipeline::add_request(request_id,
                                                                                    prompt,
                                                                                    {},
                                                                                    sampling_params);
    } else {
        OPENVINO_THROW("Unknown model input type.");
    }
}

bool ContinuousBatchingPipeline::ContinuousBatchingImpl::has_non_finished_requests() {
    std::lock_guard<std::mutex> lock{m_awaiting_requests_mutex};
    _throw_if_failed();
    return !m_awaiting_requests.empty() || !m_requests.empty();
}

void ContinuousBatchingPipeline::ContinuousBatchingImpl::discard_awaiting_request(uint64_t request_id) {
    std::exception_ptr error;
    std::unique_lock<std::mutex> lock{m_awaiting_requests_mutex};
    for (auto request = m_awaiting_requests.begin(); request != m_awaiting_requests.end(); ++request) {
        if ((*request)->get_request_id() != request_id) {
            continue;
        }
        for (const auto& sequence : (*request)->get_sequences()) {
            m_scheduler->free_sequence(sequence->get_id());
        }
        const SequenceGroup::Ptr discarded = *request;
        m_awaiting_requests.erase(request);
        try {
            _end_step_state(discarded, GenerationStatus::FAILED);
        } catch (...) {
            error = std::current_exception();
        }
        break;
    }
    // _fail_pipeline takes the lock itself. generate() discards requests in a loop, so the error must not escape.
    lock.unlock();
    if (error) {
        _fail_pipeline(error);
    }
}

void ContinuousBatchingPipeline::ContinuousBatchingImpl::_validate_linear_verifier_constraints() const {
    if (!m_scheduler->has_linear_attention_cache()) {
        return;
    }

    for (const auto& sequence_group : m_requests) {
        if (sequence_group->get_num_tokens_to_validate() == 0) {
            continue;
        }

        const auto& sampling_params = sequence_group->get_sampling_parameters();
        OPENVINO_ASSERT(!m_scheduler->get_config().enable_prefix_caching ||
                            ((m_model_input_type == ModelInputType::TOKENS || supports_embedding_prefix_verification()) &&
                             sampling_params.is_greedy_decoding()),
                        "Prefix linear-attention verification requires greedy decoding and a supported strategy for embedding input");
        OPENVINO_ASSERT(sampling_params.assistant_confidence_threshold == 0.f,
                        "Linear-attention verifier speculative decoding supports a static candidate count only; assistant_confidence_threshold>0 (dynamic candidate count) is not yet supported.");
        OPENVINO_ASSERT(sampling_params.num_return_sequences == 1,
                        "Linear-attention verifier speculative decoding requires num_return_sequences=1; parallel sampling / fork is not yet supported.");
    }
}

void ContinuousBatchingPipeline::ContinuousBatchingImpl::_reserve_linear_attention_scratch() {
    if (!m_scheduler->has_linear_attention_cache()) {
        return;
    }

    size_t max_num_assistant_tokens = 0;
    size_t num_verifying_sequences = 0;
    // Non-verifying sequences also hold one committed row.
    size_t num_live_sequences = 0;
    for (const auto& sequence_group : m_requests) {
        const auto& params = sequence_group->get_sampling_parameters();
        num_live_sequences += sequence_group->num_running_seqs();
        if (m_speculation_hook) {
            max_num_assistant_tokens = std::max(max_num_assistant_tokens, params.num_assistant_tokens.value_or(0));
            num_verifying_sequences += sequence_group->num_running_seqs();
        }
    }
    if (max_num_assistant_tokens == 0) {
        return;
    }

    // Pre-size for committed rows plus every verifier's full scratch window.
    const size_t window_blocks = 1 + max_num_assistant_tokens;
    m_scheduler->check_linear_attention_borrow_pool_floor(num_live_sequences, window_blocks);
    const size_t prefix_headroom_rows = m_scheduler->get_config().enable_prefix_caching ? 1 : 0;
    const size_t required_pool_blocks = num_live_sequences + num_verifying_sequences * (window_blocks + prefix_headroom_rows);
    m_scheduler->ensure_linear_attention_pool_blocks(required_pool_blocks);
}

void ContinuousBatchingPipeline::ContinuousBatchingImpl::_publish_linear_attention_pool_metric() {
    m_pipeline_metrics.la_peak_pool_blocks = m_scheduler->get_linear_attention_pool_blocks_high_water();
}

void ContinuousBatchingPipeline::ContinuousBatchingImpl::_release_linear_attention_borrowed_rows(
    const ContinuousBatchingScheduler::Output& scheduler_output) {
    if (!m_scheduler->has_linear_attention_cache()) {
        return;
    }

    // Sampling may finish a sequence before throwing. Release from the immutable
    // schedule instead of consulting mutable post-sampling sequence status.
    for (const auto& [seq_id, paging_data] : scheduler_output.m_linear_attention_paging_data) {
        if (paging_data.is_speculative) {
            m_scheduler->release_linear_attention_checkpoints(seq_id);
        }
    }
}

void ContinuousBatchingPipeline::ContinuousBatchingImpl::_publish_completed_cache_blocks(
    const ContinuousBatchingScheduler::Output& scheduler_output) {
    for (size_t seq_group_id : scheduler_output.m_scheduled_sequence_groups_ids) {
        const SequenceGroup::Ptr& sequence_group = m_requests[seq_group_id];
        const size_t processed_after = sequence_group->get_num_processed_tokens();
        for (const Sequence::Ptr& sequence : sequence_group->get_sequences()) {
            const uint64_t seq_id = sequence->get_id();
            size_t processed_before = 0;
            if (scheduler_output.has_linear_attention_paging_data(seq_id)) {
                const auto& paging_data = scheduler_output.get_linear_attention_paging_data(seq_id);
                if (paging_data.is_speculative) {
                    continue;
                }
                processed_before = paging_data.num_processed_tokens_before;
            } else {
                if (!_can_publish_kv_only_completed_blocks()) {
                    continue;
                }
                const auto kv_data_it = scheduler_output.m_kv_paged_attention_data.find(seq_id);
                if (kv_data_it == scheduler_output.m_kv_paged_attention_data.end()) {
                    continue;
                }
                processed_before = kv_data_it->second.num_processed_tokens_before;
            }
            m_scheduler->publish_completed_blocks(sequence, processed_before, processed_after);
        }
    }
}

void ContinuousBatchingPipeline::ContinuousBatchingImpl::_cache_completed_hidden_state_blocks(
    const ContinuousBatchingScheduler::Output& scheduler_output) {
    if (!m_hidden_state_cache) {
        return;
    }
    const size_t block_size = m_scheduler->get_block_size(CacheType::KV_CACHE);
    for (size_t seq_group_id : scheduler_output.m_scheduled_sequence_groups_ids) {
        const SequenceGroup::Ptr& sequence_group = m_requests[seq_group_id];
        const size_t processed_after = sequence_group->get_num_processed_tokens();
        for (const Sequence::Ptr& sequence : sequence_group->get_sequences()) {
            const auto kv_data_it = scheduler_output.m_kv_paged_attention_data.find(sequence->get_id());
            if (kv_data_it == scheduler_output.m_kv_paged_attention_data.end()) {
                continue;
            }
            const std::vector<ov::Tensor>& hidden_states = sequence->get_all_intermediate_hidden_states();
            // Blocks completed before this step are already cached or were restored from the cache.
            const size_t first_block = kv_data_it->second.num_processed_tokens_before / block_size;
            const size_t end_block =
                std::min({processed_after, hidden_states.size(), sequence->get_prefix_identity_length()}) / block_size;
            for (size_t block = first_block; block < end_block; ++block) {
                const size_t block_end = (block + 1) * block_size;
                m_hidden_state_cache->put(sequence->get_hash(block_end, block_size),
                                          std::vector<ov::Tensor>(hidden_states.begin() + (block_end - block_size),
                                                                  hidden_states.begin() + block_end));
            }
        }
    }
}

void ContinuousBatchingPipeline::ContinuousBatchingImpl::_restore_prefix_with_hidden_states(
    const SequenceGroup::Ptr& group) {
    const size_t block_size = m_scheduler->get_block_size(CacheType::KV_CACHE);
    const Sequence::Ptr& sequence = group->get_sequences().at(0);
    std::vector<uint64_t> block_hashes;
    for (size_t block_end = block_size; block_end <= group->get_prompt_len(); block_end += block_size) {
        block_hashes.push_back(sequence->get_hash(block_end, block_size));
    }
    std::vector<ov::Tensor> hidden_states = m_hidden_state_cache->get_prefix(block_hashes);
    // The talker indexes hidden states by absolute position, so KV must not be restored past them.
    m_scheduler->restore_cached_blocks(group, hidden_states.size());
    const size_t restored = group->get_num_processed_tokens();
    OPENVINO_ASSERT(restored <= hidden_states.size(),
                    "Restored ",
                    restored,
                    " prefix tokens but cached hidden states cover ",
                    hidden_states.size());
    hidden_states.resize(restored);
    sequence->prefill_intermediate_hidden_states(std::move(hidden_states));
}

void ContinuousBatchingPipeline::ContinuousBatchingImpl::_commit_linear_attention_checkpoint_transactions(
    ContinuousBatchingScheduler::Output& scheduler_output,
    const SamplerOutput& sampler_output) {
    if (!m_scheduler->has_linear_attention_cache()) {
        return;
    }

    struct PendingPromotion {
        CacheOrchestrator::LinearAttentionScratchLease* lease;
        uint64_t seq_id;
        SequenceGroup::Ptr sequence_group;
        size_t processed_tokens_after;
    };
    std::vector<PendingPromotion> pending_promotions;
    pending_promotions.reserve(scheduler_output.m_linear_attention_scratch_leases.size());
    std::vector<CacheOrchestrator::LinearAttentionScratchLease*> promotion_leases;
    promotion_leases.reserve(scheduler_output.m_linear_attention_scratch_leases.size());
    std::vector<BlockManager::TemporaryPromotionRequest> promotion_requests;
    promotion_requests.reserve(scheduler_output.m_linear_attention_scratch_leases.size());
    for (size_t seq_group_id : scheduler_output.m_scheduled_sequence_groups_ids) {
        const SequenceGroup::Ptr& sequence_group = m_requests[seq_group_id];
        for (const auto& sequence : sequence_group->get_sequences()) {
            const uint64_t seq_id = sequence->get_id();
            if (!scheduler_output.has_linear_attention_paging_data(seq_id)) {
                continue;
            }
            const auto& paging_data = scheduler_output.get_linear_attention_paging_data(seq_id);
            if (!paging_data.is_speculative) {
                continue;
            }

            const bool uses_explicit_greedy_acceptance =
                sequence_group->get_sampling_parameters().is_greedy_decoding() &&
                sequence_group->num_total_seqs() == 1;
            size_t checkpoint_slot = 0;
            if (uses_explicit_greedy_acceptance) {
                const auto acceptance_it = sampler_output.acceptance_by_sequence.find(seq_id);
                OPENVINO_ASSERT(acceptance_it != sampler_output.acceptance_by_sequence.end(),
                                "Missing explicit linear-attention acceptance result for greedy sequence ", seq_id);
                checkpoint_slot = acceptance_it->second.accepted_depth;
                const auto kv_data_it = scheduler_output.m_kv_paged_attention_data.find(seq_id);
                OPENVINO_ASSERT(kv_data_it != scheduler_output.m_kv_paged_attention_data.end(),
                                "Missing KV transition plan for greedy sequence ", seq_id);
                OPENVINO_ASSERT(kv_data_it->second.num_processed_tokens_before ==
                                    paging_data.num_processed_tokens_before,
                                "KV and linear-attention transition plans disagree for greedy sequence ", seq_id);
                OPENVINO_ASSERT(sequence_group->get_num_processed_tokens() == paging_data.num_processed_tokens_before,
                                "Greedy verifier counter changed before cache transition preparation for sequence ", seq_id);
                OPENVINO_ASSERT(acceptance_it->second.processed_tokens_after ==
                                    paging_data.num_processed_tokens_before + checkpoint_slot,
                                "Accepted processed-token endpoint disagrees with the scheduled transition for sequence ",
                                seq_id);
            } else {
                const size_t processed_after = sequence_group->get_num_processed_tokens();
                OPENVINO_ASSERT(processed_after > paging_data.num_processed_tokens_before,
                                "Linear-attention speculative verification did not advance sequence ", seq_id);
                checkpoint_slot = processed_after - paging_data.num_processed_tokens_before;
            }
            OPENVINO_ASSERT(checkpoint_slot > 0,
                            "Linear-attention speculative verification must advance through at least the seed token "
                            "for sequence ", seq_id);
            const auto lease_it = scheduler_output.m_linear_attention_scratch_leases.find(seq_id);
            OPENVINO_ASSERT(lease_it != scheduler_output.m_linear_attention_scratch_leases.end(),
                            "Missing linear-attention scratch lease for sequence ", seq_id);
            pending_promotions.push_back({lease_it->second.get(),
                                          seq_id,
                                          sequence_group,
                                          paging_data.num_processed_tokens_before + checkpoint_slot});
            promotion_leases.push_back(lease_it->second.get());
            promotion_requests.push_back(lease_it->second->promotion_request(checkpoint_slot));
        }
    }
    if (pending_promotions.empty()) {
        return;
    }
    std::vector<BlockManager::TailReleaseTarget> kv_release_targets;
    kv_release_targets.reserve(pending_promotions.size());
    for (const PendingPromotion& promotion : pending_promotions) {
        kv_release_targets.push_back({promotion.seq_id, promotion.processed_tokens_after});
    }
    auto prepared_kv_releases = m_scheduler->prepare_kv_tail_releases(kv_release_targets);
    auto prepared = CacheOrchestrator::LinearAttentionScratchLease::prepare_promotions(
        promotion_leases, promotion_requests);
    for (const PendingPromotion& promotion : pending_promotions) {
        promotion.sequence_group->update_processed_tokens_num(promotion.processed_tokens_after);
        promotion.sequence_group->clear_scheduled_tokens();
    }
    prepared_kv_releases.apply();
    std::ignore = prepared.apply();
    for (const PendingPromotion& promotion : pending_promotions) {
        promotion.lease->mark_committed();
        scheduler_output.m_linear_attention_scratch_leases.erase(promotion.seq_id);
        if (m_scheduler->get_config().enable_prefix_caching) {
            m_scheduler->publish_completed_blocks(
                promotion.sequence_group->get_sequences().front(),
                scheduler_output.get_linear_attention_paging_data(promotion.seq_id).num_processed_tokens_before,
                promotion.processed_tokens_after);
        }
    }
}

void ContinuousBatchingPipeline::ContinuousBatchingImpl::step() {
    {
        std::lock_guard<std::mutex> lock{m_awaiting_requests_mutex};
        _throw_if_failed();
    }

    try {
        _step();
    } catch (...) {
        const std::exception_ptr error = std::current_exception();
        _fail_pipeline(error);
        std::rethrow_exception(error);
    }
}

void ContinuousBatchingPipeline::ContinuousBatchingImpl::_step() {
    static ManualTimer step_timer("step()");
    step_timer.start();

    _pull_awaiting_requests();
    _validate_linear_verifier_constraints();
    _reserve_linear_attention_scratch();

    ContinuousBatchingScheduler::Output scheduler_output;

    {
        static ManualTimer scheduling_timer("scheduling");
        scheduling_timer.start();
        scheduler_output = m_scheduler->schedule(m_requests);
        scheduling_timer.end();

        m_pipeline_metrics.cache_size_in_bytes = scheduler_output.m_cache_size_in_bytes;
        m_pipeline_metrics.scheduled_requests = scheduler_output.m_scheduled_sequence_groups_ids.size();
        m_pipeline_metrics.cache_usage = scheduler_output.m_cache_usage;
        m_pipeline_metrics.max_cache_usage =
            std::max(m_pipeline_metrics.max_cache_usage, scheduler_output.m_cache_usage);
        _register_step_cache_usage(scheduler_output.m_cache_usage);
        m_pipeline_metrics.avg_cache_usage = _get_current_running_average_cache_usage();
        _publish_linear_attention_pool_metric();

        const auto& sched_config = m_scheduler->get_config();
        if (sched_config.use_cache_eviction) {
            if (sched_config.cache_eviction_config.apply_rotation) {
                _compute_cache_rotation_data(m_requests, scheduler_output);
                m_model_runner->set_cache_rotation_data(std::move(m_current_step_rotated_block_indices_per_sequence),
                                                        std::move(m_current_step_rotation_deltas));
            }
        }
    }

    // if no tokens were scheduled, we are out of memory => free all requests and return
    if (scheduler_output.m_total_num_scheduled_tokens == 0) {
        for (size_t i = 0; i < m_requests.size(); ++i) {
            SequenceGroup::Ptr sequence_group = m_requests[i];
            if (!sequence_group->is_waiting()) {
                _commit_perf_metrics(sequence_group);
                sequence_group->set_out_of_memory();
                sequence_group->notify_handle_oom();
            }
        }
        _free_non_running_requests();
        return;
    }

    std::vector<SequenceGroup::Ptr> step_requests;
    if (m_step_hook) {
        step_requests = _collect_step_requests();
    }

    // Return borrowed rows if forward or sampling fails before commit.
    struct BorrowedLinearAttentionRowsGuard {
        ContinuousBatchingImpl& m_impl;
        const ContinuousBatchingScheduler::Output& m_scheduler_output;
        bool m_armed = true;

        BorrowedLinearAttentionRowsGuard(ContinuousBatchingImpl& impl,
                                         const ContinuousBatchingScheduler::Output& scheduler_output)
            : m_impl(impl), m_scheduler_output(scheduler_output) {
        }

        ~BorrowedLinearAttentionRowsGuard() noexcept {
            if (m_armed) {
                try {
                    m_impl._release_linear_attention_borrowed_rows(m_scheduler_output);
                } catch (...) {
                }
            }
        }
        BorrowedLinearAttentionRowsGuard(const BorrowedLinearAttentionRowsGuard&) = delete;
        BorrowedLinearAttentionRowsGuard& operator=(const BorrowedLinearAttentionRowsGuard&) = delete;
    };
    BorrowedLinearAttentionRowsGuard borrowed_rows_guard{*this, scheduler_output};

    if (m_speculation_hook) {
        m_speculation_hook->before_forward();
    }

    ov::Tensor logits;

    {
        static ManualTimer timer("forward");
        const auto infer_start = std::chrono::steady_clock::now();
        timer.start();
        logits = m_model_runner->forward(m_requests, scheduler_output);
        const auto infer_end = std::chrono::steady_clock::now();
        m_pipeline_metrics.inference_duration = PerfMetrics::get_microsec(infer_end - infer_start);
        timer.end();
    }

#ifdef DEBUG_CACHE_STATE_DUMP
    CacheStateDumper dumper(CacheStateDumper::get_run_id_for_generation_step(step_count, "before_eviction"));
    dumper.dump_cache_state(*m_scheduler, m_requests, step_count);
#endif

    // evict unimportant blocks from KV cache, if requested
    const auto& sched_config = m_scheduler->get_config();
    if (sched_config.use_cache_eviction) {
        _maybe_evict_cache_blocks(sched_config, scheduler_output);
    }

#ifdef DEBUG_CACHE_STATE_DUMP
    CacheStateDumper dumper_after(CacheStateDumper::get_run_id_for_generation_step(step_count, "eviction"));
    dumper_after.dump_cache_state(*m_scheduler, m_requests, step_count);
    step_count++;
#endif

    std::vector<SequenceGroup::Ptr> sampled_sequence_groups;
    std::vector<std::pair<SequenceGroup::Ptr, std::pair<size_t, size_t>>> echo_sequence_groups;
    for (const SequenceGroup::Ptr& sequence_group : m_requests) {
        if (!sequence_group->is_scheduled()) {
            continue;
        }
        if (sequence_group->requires_sampling()) {
            sampled_sequence_groups.push_back(sequence_group);
        } else if (sequence_group->get_max_new_tokens() == 0) {
            echo_sequence_groups.emplace_back(
                sequence_group,
                std::make_pair(sequence_group->get_num_processed_tokens(), sequence_group->get_context_len()));
        }
    }

    // process generation_config.echo parameter
    _fill_prompt_log_probs(m_requests, logits);

    SamplerOutput sampler_output;
    {
        static ManualTimer timer("sample");
        timer.start();
        const auto sample_start = std::chrono::steady_clock::now();
        const bool defer_sequence_group_updates =
            m_scheduler->has_linear_attention_cache() && m_is_validation_mode_enabled;
        sampler_output = m_sampler->sample(m_requests,
                                           logits,
                                           m_is_validation_mode_enabled,
                                           false,
                                           defer_sequence_group_updates);
        m_pipeline_metrics.sampling_duration =
            PerfMetrics::get_microsec(std::chrono::steady_clock::now() - sample_start);
        m_batch_size = sampler_output.num_generated_tokens;
        timer.end();
    }

    // Requests a step hook failed stay in m_requests until the end of the step, which scheduler_output indexes.
    std::vector<SequenceGroup::Ptr> failed_requests;
    if (!step_requests.empty()) {
        // Next inputs land before append_embeddings() below, which then skips them, and endings before notifications.
        failed_requests =
            _apply_request_outcomes(step_requests, m_step_hook->after_sampling(step_requests), sampler_output);
    }

    std::vector<std::pair<SequenceGroup::Ptr, SequenceGroup::PendingNotification>> deferred_notifications;
    deferred_notifications.reserve(sampled_sequence_groups.size() + echo_sequence_groups.size());
    for (const SequenceGroup::Ptr& sequence_group : sampled_sequence_groups) {
        deferred_notifications.emplace_back(sequence_group, sequence_group->prepare_notification());
    }
    for (const auto& [sequence_group, echo_range] : echo_sequence_groups) {
        deferred_notifications.emplace_back(
            sequence_group,
            sequence_group->prepare_echo_only_notification(echo_range.first, echo_range.second));
    }

    _publish_completed_cache_blocks(scheduler_output);
    _cache_completed_hidden_state_blocks(scheduler_output);

    // Promote the committed linear-attention state to the correct physical row for any
    // Commit after sampling rewinds the accepted prefix and before fork/free can release LA rows.
    _commit_linear_attention_checkpoint_transactions(scheduler_output, sampler_output);
    borrowed_rows_guard.m_armed = false;

    // process sampler_output (e.g. fork or drop sequences from BlockScheduler)
    {
        static ManualTimer free_fork_timer("fork / free sequence");
        free_fork_timer.start();

        for (const auto& pair : sampler_output.m_forked_sequences) {
            uint64_t parent_id = pair.first;
            const std::list<uint64_t>& child_ids = pair.second;
            for (auto& child_id : child_ids)
                m_scheduler->fork_sequence(parent_id, child_id);
        }

        for (auto seq_id : sampler_output.m_dropped_sequences)
            m_scheduler->free_sequence(seq_id);

        free_fork_timer.end();
    }

    if (m_speculation_hook) {
        static ManualTimer speculation_timer("speculation hook");
        speculation_timer.start();
        _report_step_results(scheduler_output, sampler_output);
        _append_proposed_candidates(scheduler_output);
        speculation_timer.end();
    }

    // Validation mode commits no embeddings here unless a speculation hook appended candidates above. Without an
    // inputs embedder the step hook has set every next input, and the requests it did not are ending.
    const bool commits_embeddings = !m_is_validation_mode_enabled || m_speculation_hook != nullptr;
    if (m_model_input_type == ModelInputType::EMBEDDINGS && m_inputs_embedder && commits_embeddings) {
        m_model_runner->append_embeddings(m_requests, scheduler_output);
    }

    const auto step_end_time = std::chrono::steady_clock::now();
    for (const auto request_index : scheduler_output.m_scheduled_sequence_groups_ids) {
        const auto& request = m_requests.at(request_index);
        const auto generated_tokens_it =
            sampler_output.num_generated_tokens_per_request.find(request->get_request_id());
        const size_t num_generated_tokens =
            generated_tokens_it == sampler_output.num_generated_tokens_per_request.end()
                ? 0
                : generated_tokens_it->second;
        request->update_perf_metrics(MicroSeconds(m_pipeline_metrics.inference_duration),
                                     MicroSeconds(m_pipeline_metrics.sampling_duration),
                                     num_generated_tokens,
                                     step_end_time);
    }

    for (auto& [sequence_group, notification] : deferred_notifications) {
        if (notification.publish && notification.status != GenerationStatus::RUNNING) {
            _commit_perf_metrics(sequence_group);
        }
        sequence_group->deliver_notification(std::move(notification));
    }

    if (!failed_requests.empty()) {
        _release_failed_requests(failed_requests);
    }

    {
        static ManualTimer clean_up_requests_timer("free non running requests");
        clean_up_requests_timer.start();
        _free_non_running_requests();
        clean_up_requests_timer.end();
    }

    step_timer.end();
}

void ContinuousBatchingPipeline::ContinuousBatchingImpl::set_step_hook(std::shared_ptr<IStepHook> hook) {
    OPENVINO_ASSERT(hook, "A step hook must not be null");
    std::lock_guard<std::mutex> lock{m_awaiting_requests_mutex};
    _install_step_hook_locked(std::move(hook));
}

void ContinuousBatchingPipeline::ContinuousBatchingImpl::set_speculation_hook(std::shared_ptr<ISpeculationHook> hook) {
    OPENVINO_ASSERT(hook, "A speculation hook must not be null");
    OPENVINO_ASSERT(m_is_validation_mode_enabled,
                    "A speculation hook needs a pipeline in validation mode, which validates the candidates it "
                    "proposes");
    std::lock_guard<std::mutex> lock{m_awaiting_requests_mutex};
    OPENVINO_ASSERT(!m_speculation_hook, "A speculation hook is already installed");
    OPENVINO_ASSERT(!m_step_hook, "A speculation hook cannot be installed on a pipeline with a step hook");
    // A request already in the pipeline would never get on_request_added().
    OPENVINO_ASSERT(m_awaiting_requests.empty() && m_requests.empty(),
                    "A speculation hook can be installed only while the pipeline has no requests, running=",
                    m_requests.size(),
                    ", awaiting=",
                    m_awaiting_requests.size());
    const bool needs_hidden_states = hook->needs_hidden_states();
    if (needs_hidden_states) {
        OPENVINO_ASSERT(m_model_runner, "A speculation hook that needs hidden states needs a model runner");
        m_model_runner->use_hidden_states_output();
        _install_hidden_state_export_policy();
    }
    // Production pipelines always have a model runner here; tests install hooks on a pipeline without one.
    if (m_model_runner) {
        m_model_runner->enable_tree_verification();
    }
    m_speculation_hook = std::move(hook);
    m_speculation_needs_hidden_states = needs_hidden_states;
    GENAI_DEBUG("Installed a speculation hook, needs_hidden_states=%d", static_cast<int>(needs_hidden_states));
}

void ContinuousBatchingPipeline::ContinuousBatchingImpl::_report_step_results(
    const ContinuousBatchingScheduler::Output& scheduler_output,
    const SamplerOutput& sampler_output) {
    const auto& scheduled = scheduler_output.m_scheduled_sequence_groups_ids;
    for (size_t forward_index = 0; forward_index < scheduled.size(); ++forward_index) {
        const SequenceGroup::Ptr& request = m_requests.at(scheduled[forward_index]);
        // A skipped request still ran in the forward, so it keeps its position.
        if (request->handle_stopped() || request->handle_cancelled()) {
            continue;
        }
        SpeculationStepResult result;
        result.forward_index = forward_index;
        const auto request_id = request->get_request_id();
        const auto window = sampler_output.validated_windows.find(request_id);
        if (window != sampler_output.validated_windows.end()) {
            result.window = window->second;
        }
        const auto count = sampler_output.num_generated_tokens_per_request.find(request_id);
        if (count != sampler_output.num_generated_tokens_per_request.end()) {
            result.num_generated_tokens = count->second;
        }
        result.num_processed_tokens = request->get_num_processed_tokens();
        for (const Sequence::Ptr& sequence : request->get_running_sequences()) {
            SpeculationSequenceResult sequence_result;
            sequence_result.sequence_id = sequence->get_grouped_id();
            const ov::Tensor hidden_state = sequence->get_hidden_state();
            if (m_speculation_needs_hidden_states && hidden_state) {
                // The rows are a view of the infer request output, which the next forward overwrites.
                sequence_result.hidden_states = ov::Tensor(hidden_state.get_element_type(), hidden_state.get_shape());
                hidden_state.copy_to(sequence_result.hidden_states);
                sequence_result.hidden_states_first_position = sequence->get_hidden_state_first_position();
            }
            // verify_draft_tree keeps the indices in the metadata until the next tree, so a step without a window
            // would report stale ones.
            if (result.window.num_candidates > 0 && request->get_sampling_parameters().is_tree_search()) {
                sequence_result.validated_indices = sequence->get_tree_metadata().validated_indices;
            }
            result.sequences.push_back(std::move(sequence_result));
        }
        m_speculation_hook->on_step_result(request, result);
    }
}

size_t ContinuousBatchingPipeline::ContinuousBatchingImpl::_max_candidates(const SequenceGroup& request,
                                                                           size_t generated_len) const {
    const GenerationConfig& params = request.get_sampling_parameters();
    const size_t num_assistant_tokens = params.num_assistant_tokens.value_or(0);
    // verify_draft_tree stops at max_new_tokens, and a tree's node count is not its depth.
    if (params.is_tree_search()) {
        return num_assistant_tokens;
    }
    // The window, base token included, runs in one forward of at most max_num_batched_tokens.
    const size_t bound = num_assistant_tokens > 0 || params.assistant_confidence_threshold == 0.f
                             ? num_assistant_tokens
                             : m_scheduler->get_config().max_num_batched_tokens - 1;
    const size_t max_new_tokens = request.get_max_new_tokens();
    return std::min(bound, max_new_tokens > generated_len ? max_new_tokens - generated_len - 1 : 0);
}

void ContinuousBatchingPipeline::ContinuousBatchingImpl::_append_proposed_candidates(
    const ContinuousBatchingScheduler::Output& scheduler_output) {
    std::vector<SequenceGroup::Ptr> requests;
    // The hook got a fresh step result only for requests that ran in this step.
    for (const auto request_index : scheduler_output.m_scheduled_sequence_groups_ids) {
        const SequenceGroup::Ptr& request = m_requests.at(request_index);
        // _free_non_running_requests() removes a stopped or cancelled request at the end of this step.
        if (request->handle_stopped() || request->handle_cancelled()) {
            continue;
        }
        if (request->get_num_tokens_to_validate() > 0) {
            // The window of the previous candidates has not run yet.
            continue;
        }
        requests.push_back(request);
    }
    m_speculation_hook->prepare_proposals(requests);
    const bool pads_short_proposals = m_speculation_hook->pads_short_proposals();
    for (const SequenceGroup::Ptr& request : requests) {
        const bool is_tree_search = request->get_sampling_parameters().is_tree_search();
        const size_t num_assistant_tokens = request->get_sampling_parameters().num_assistant_tokens.value_or(0);
        size_t max_validation_len = 0;
        for (const Sequence::Ptr& sequence : request->get_running_sequences()) {
            const size_t generated_len = sequence->get_generated_len();
            if (generated_len == 0) {
                continue;
            }
            const size_t max_candidates = _max_candidates(*request, generated_len);
            SpeculationProposal proposal;
            if (max_candidates > 0) {
                proposal = m_speculation_hook->propose_candidates(request, sequence, max_candidates);
                OPENVINO_ASSERT(proposal.tokens.size() <= max_candidates,
                                "The speculation hook proposed ",
                                proposal.tokens.size(),
                                " candidates for sequence ",
                                sequence->get_id(),
                                " of request ",
                                request->get_request_id(),
                                ", more than the limit of ",
                                max_candidates);
                OPENVINO_ASSERT(proposal.log_probs.empty() || proposal.log_probs.size() == proposal.tokens.size(),
                                "The speculation hook proposed ",
                                proposal.log_probs.size(),
                                " log-probs for ",
                                proposal.tokens.size(),
                                " candidates of sequence ",
                                sequence->get_id(),
                                " of request ",
                                request->get_request_id());
                OPENVINO_ASSERT(
                    proposal.draft_proposals.empty() || proposal.draft_proposals.size() == proposal.tokens.size(),
                    "The speculation hook proposed ",
                    proposal.draft_proposals.size(),
                    " draft proposals for ",
                    proposal.tokens.size(),
                    " candidates of sequence ",
                    sequence->get_id(),
                    " of request ",
                    request->get_request_id());
            }
            for (size_t i = 0; i < proposal.tokens.size(); ++i) {
                sequence->append_token(proposal.tokens[i], proposal.log_probs.empty() ? 0.f : proposal.log_probs[i]);
                const DraftProposalPtr draft_proposal =
                    proposal.draft_proposals.empty() ? nullptr : proposal.draft_proposals[i];
                if (draft_proposal && !draft_proposal->empty()) {
                    detail::validate_draft_proposal(*draft_proposal);
                    sequence->set_draft_proposal(sequence->get_generated_len() - 1, draft_proposal);
                }
            }
            size_t window = proposal.tokens.size();
            // Pads without truncating: a threshold-mode proposal has no num_assistant_tokens to resize to.
            for (; pads_short_proposals && window < num_assistant_tokens; ++window) {
                sequence->append_token(PADDING_TOKEN_ID, 0);
            }
            if (proposal.tree) {
                OPENVINO_ASSERT(is_tree_search,
                                "The speculation hook proposed a tree for sequence ",
                                sequence->get_id(),
                                " of request ",
                                request->get_request_id(),
                                ", which does not use tree search");
                OPENVINO_ASSERT(proposal.tree->tree_mask.size() == window + 1,
                                "The tree mask proposed for sequence ",
                                sequence->get_id(),
                                " of request ",
                                request->get_request_id(),
                                " has ",
                                proposal.tree->tree_mask.size(),
                                " rows, but the window has ",
                                window + 1,
                                " tokens");
                OPENVINO_ASSERT(proposal.tree->tree_position_ids.size() == window + 1,
                                "The tree proposed for sequence ",
                                sequence->get_id(),
                                " of request ",
                                request->get_request_id(),
                                " has ",
                                proposal.tree->tree_position_ids.size(),
                                " position ids, but the window has ",
                                window + 1,
                                " tokens");
                TreeMetaData tree = *proposal.tree;
                // validated_indices describe the window that just ran, which the hook reads in the next step result.
                tree.validated_indices = sequence->get_tree_metadata().validated_indices;
                sequence->set_tree_metadata(std::move(tree));
            } else {
                OPENVINO_ASSERT(window == 0 || !is_tree_search,
                                "The speculation hook proposed ",
                                proposal.tokens.size(),
                                " candidates without a tree for tree-search sequence ",
                                sequence->get_id(),
                                " of request ",
                                request->get_request_id());
            }
            max_validation_len = std::max(max_validation_len, window);
        }
        request->set_num_validated_tokens(max_validation_len);
    }
}

std::shared_ptr<IStepHook> ContinuousBatchingPipeline::ContinuousBatchingImpl::_install_omni_streamer_hook() {
    std::lock_guard<std::mutex> lock{m_awaiting_requests_mutex};
    if (!m_step_hook) {
        OPENVINO_ASSERT(m_model_runner->can_export(HiddenStateExport::Accumulate),
                        "Streaming the thinker's output to a talker needs a language model with an "
                        "intermediate_hidden_states output");
        _install_step_hook_locked(std::make_shared<OmniStreamerStepHook>());
    }
    return m_step_hook;
}

// Installs happen in constructors or on the thread that drives step(), which reads m_step_hook without the lock.
void ContinuousBatchingPipeline::ContinuousBatchingImpl::_install_step_hook_locked(std::shared_ptr<IStepHook> hook) {
    // In-flight step states belong to the hook that created them, so a hook is never replaced.
    OPENVINO_ASSERT(!m_step_hook, "A step hook is already installed");
    OPENVINO_ASSERT(!m_speculation_hook, "A step hook cannot be installed on a pipeline with a speculation hook");
    // The output switch below would mix in-flight rows, so the first omni streaming call on a busy pipeline fails.
    OPENVINO_ASSERT(m_awaiting_requests.empty() && m_requests.empty(),
                    "A step hook can be installed only while the pipeline has no requests");
    m_model_runner->use_hidden_states_output();
    _install_hidden_state_export_policy();
    m_step_hook = std::move(hook);
    GENAI_DEBUG("Installed a step hook");
}

void ContinuousBatchingPipeline::ContinuousBatchingImpl::_install_hidden_state_export_policy() {
    m_model_runner->set_hidden_state_export_policy([this](const SequenceGroup& request) {
        return _hidden_state_export_of(request);
    });
}

HiddenStateExport ContinuousBatchingPipeline::ContinuousBatchingImpl::_hidden_state_export_of(
    const SequenceGroup& request) const {
    // Omni outputs and the hidden-state prefix cache read every row, with or without a step hook. A model without
    // intermediate_hidden_states, such as LFM3-Omni, has no rows, so its omni outputs are the full token ids only.
    if (request.get_sampling_parameters().return_omni_outputs &&
        m_model_runner->can_export(HiddenStateExport::Accumulate)) {
        return HiddenStateExport::Accumulate;
    }
    const HiddenStateExport step_hook_export = m_step_hook && request.get_step_state()
                                                   ? m_step_hook->hidden_state_export(request)
                                                   : HiddenStateExport::None;
    const HiddenStateExport speculation_export =
        m_speculation_needs_hidden_states && request.get_sampling_parameters().is_assisting_generation()
            ? HiddenStateExport::Window
            : HiddenStateExport::None;
    return std::max(step_hook_export, speculation_export);
}

EmbeddingsModel::Ptr ContinuousBatchingPipeline::ContinuousBatchingImpl::get_embedding_model() const {
    return m_inputs_embedder ? m_inputs_embedder->get_embedding_model() : nullptr;
}

ov::Tensor ContinuousBatchingPipeline::ContinuousBatchingImpl::get_tensor_by_name(const std::string& name) {
    OPENVINO_ASSERT(m_model_runner, "Cannot read tensor ", name, " of a pipeline without a model runner");
    return m_model_runner->get_infer_request().get_tensor(name);
}

PagedKvView ContinuousBatchingPipeline::ContinuousBatchingImpl::get_paged_kv_view(uint64_t request_id,
                                                                                  const std::vector<size_t>& layer_ids) {
    const auto cache_orchestrator = m_cache_orchestrator.lock();
    OPENVINO_ASSERT(cache_orchestrator && cache_orchestrator->has_kv_cache(),
                    "Cannot view the paged K/V of request ", request_id, ": the pipeline has no KV cache");
    const auto group_it = std::find_if(m_requests.begin(), m_requests.end(), [request_id](const SequenceGroup::Ptr& group) {
        return group->get_request_id() == request_id;
    });
    OPENVINO_ASSERT(group_it != m_requests.end(), "Cannot view the paged K/V of request ", request_id, ": it is not running");
    const SequenceGroup::Ptr& group = *group_it;
    const auto running_sequences = group->get_running_sequences();
    OPENVINO_ASSERT(running_sequences.size() == 1,
                    "A paged K/V view needs one running sequence, request ", request_id, " has ", running_sequences.size(),
                    " (0 when it is preempted)");
    OPENVINO_ASSERT(!m_scheduler->get_config().use_cache_eviction,
                    "A paged K/V view needs one block table shared by all layers, which cache eviction breaks; "
                    "request ", request_id, " runs with use_cache_eviction=true");
    const uint64_t seq_id = running_sequences[0]->get_id();
    OPENVINO_ASSERT(cache_orchestrator->get_block_manager(CacheType::KV_CACHE).has_block_table(seq_id),
                    "Sequence ", seq_id, " of request ", request_id, " holds no KV blocks; it has not been scheduled yet");
    const auto& kv_cache_manager =
        static_cast<const KVCacheManager&>(cache_orchestrator->get_cache_manager(CacheType::KV_CACHE));
    OPENVINO_ASSERT(cache_orchestrator->get_block_size(CacheType::KV_CACHE) == kv_cache_manager.get_block_size(),
                    "The KV block table uses blocks of ", cache_orchestrator->get_block_size(CacheType::KV_CACHE),
                    " tokens, but the KV cache tensors hold ", kv_cache_manager.get_block_size());
    const auto& block_table = cache_orchestrator->get_kv_block_tables(seq_id)[0];
    return make_paged_kv_view(kv_cache_manager, block_table, group->get_num_processed_tokens(), layer_ids);
}

void ContinuousBatchingPipeline::ContinuousBatchingImpl::set_adapters(const std::optional<AdapterConfig>& adapters) {
    if (m_adapter_controller) {
        m_adapter_controller->apply(m_model_runner->get_infer_request(), adapters);
    }
}

std::vector<EncodedGenerationResult> ContinuousBatchingPipeline::ContinuousBatchingImpl::generate(
    const std::vector<ov::Tensor>& input_ids,
    const std::vector<GenerationConfig>& sampling_params,
    const StreamerVariant& streamer,
    const std::optional<std::vector<std::pair<ov::Tensor, std::optional<int64_t>>>>& position_ids_list,
    const std::optional<std::vector<ov::Tensor>>& prompt_ids,
    const std::optional<std::vector<std::unordered_map<std::string, ov::Tensor>>>& lm_extra_inputs_list) {
    return generate_with_omni_streamer(input_ids,
                                       sampling_params,
                                       streamer,
                                       nullptr,
                                       position_ids_list,
                                       prompt_ids,
                                       lm_extra_inputs_list);
}

std::vector<EncodedGenerationResult> ContinuousBatchingPipeline::ContinuousBatchingImpl::generate_with_omni_streamer(
    const std::vector<ov::Tensor>& input_ids,
    const std::vector<GenerationConfig>& sampling_params,
    const StreamerVariant& streamer,
    std::shared_ptr<OmniStreamerBase> omni_streamer,
    const std::optional<std::vector<std::pair<ov::Tensor, std::optional<int64_t>>>>& position_ids_list,
    const std::optional<std::vector<ov::Tensor>>& prompt_ids,
    const std::optional<std::vector<std::unordered_map<std::string, ov::Tensor>>>& lm_extra_inputs_list,
    const std::vector<std::shared_ptr<StepRequestPayload>>& step_payloads) {
    PendingOmniStreamerGuard bridge_guard{omni_streamer};
    _reset_cache_usage_statistics();
    ManualTimer generate_timer("generate()");
    generate_timer.start();

    OPENVINO_ASSERT(!has_non_finished_requests(),
                    "Generate cannot be called while ContinuousBatchingPipeline is already in running state. Use "
                    "ContinuousBatchingPipeline::add_request");
    OPENVINO_ASSERT(input_ids.size() == sampling_params.size());
    OPENVINO_ASSERT(step_payloads.empty() || step_payloads.size() == input_ids.size(),
                    "Expected one step payload per request, got ", step_payloads.size(), " for ", input_ids.size(),
                    " requests");

    if (position_ids_list.has_value()) {
        OPENVINO_ASSERT((*position_ids_list).size() == input_ids.size());
    }
    if (lm_extra_inputs_list.has_value()) {
        OPENVINO_ASSERT((*lm_extra_inputs_list).size() == input_ids.size());
    }

    auto start_time = std::chrono::steady_clock::now();
    PerfMetrics perf_metrics;
    auto& raw_perf_counters = perf_metrics.raw_metrics;
    raw_perf_counters.m_inference_durations = {{ MicroSeconds(0.0f) }};

    // checks that all requests has the same LoRA adapters property value
    for (size_t i = 1; i < sampling_params.size(); ++i) {
        OPENVINO_ASSERT(sampling_params[i - 1].adapters == sampling_params[i].adapters,
                        "LoRA adapters value must be the same for all requests");
    }
    set_adapters(sampling_params[0].adapters);

    const auto streamer_ptr = std::make_shared<ThreadedStreamerWrapper>(streamer, m_tokenizer);

    OPENVINO_ASSERT(
        !streamer_ptr->has_callback() ||
            input_ids.size() == 1 && sampling_params[0].num_return_sequences == 1 &&
                (sampling_params[0].is_greedy_decoding() || sampling_params[0].is_multinomial()),
        "Currently streaming is possible only with batch size=1 and only for greedy or multinomial decoding");

    // Checked before add_request so a rejected call leaves no request behind.
    OPENVINO_ASSERT(!omni_streamer || input_ids.size() == 1,
                    "Streaming the thinker's output to a talker requires batch size 1, got ",
                    input_ids.size(), " requests");
    OPENVINO_ASSERT(!omni_streamer ||
                        sampling_params[0].num_return_sequences == 1 && !sampling_params[0].is_beam_search(),
                    "Streaming the thinker's output to a talker requires a single sequence per request "
                    "(num_return_sequences == 1, no beam search)");
    OPENVINO_ASSERT(!position_ids_list || m_inputs_embedder,
                    "A pipeline without an inputs embedder takes prefill position ids from its step hook");

    std::vector<std::shared_ptr<StepRequestPayload>> request_payloads = step_payloads;
    if (omni_streamer) {
        OPENVINO_ASSERT(step_payloads.empty(),
                        "Streaming the thinker's output to a talker cannot be combined with step payloads");
        OPENVINO_ASSERT(std::dynamic_pointer_cast<OmniStreamerStepHook>(_install_omni_streamer_hook()),
                        "Streaming the thinker's output to a talker cannot be combined with this model's step work");
        request_payloads = {std::make_shared<OmniStreamerPayload>(omni_streamer)};
    }

    std::vector<GenerationHandle> generations;
    try {
        for (size_t request_id = 0; request_id < input_ids.size(); ++request_id) {
            OPENVINO_ASSERT(1 == input_ids[request_id].get_shape().at(0), "Use multiple tensors to pass a batch.");
            if (position_ids_list.has_value()) {
                const auto [position_ids, rope_delta] = (*position_ids_list)[request_id];
                m_inputs_embedder->set_position_ids(position_ids);
                if (rope_delta.has_value()) {
                    m_inputs_embedder->set_rope_delta(*rope_delta);
                }
            }

            const bool has_valid_prompt_ids = prompt_ids.has_value() && request_id < prompt_ids->size();
            const bool has_valid_lm_extra_inputs =
                lm_extra_inputs_list.has_value() && request_id < lm_extra_inputs_list->size();

            generations.push_back(_add_request(
                request_id,
                input_ids[request_id],
                sampling_params[request_id],
                has_valid_prompt_ids ? std::make_optional((*prompt_ids)[request_id]) : std::nullopt,
                has_valid_lm_extra_inputs ? std::make_optional((*lm_extra_inputs_list)[request_id]) : std::nullopt,
                request_payloads.empty() ? nullptr : request_payloads[request_id]));
        }
        // The request's hook state owns the bridge now and closes it when the request is removed.
        omni_streamer.reset();
        // A throwing start() must fail the added requests too, so their hook states close the omni bridge.
        streamer_ptr->start();
    } catch (...) {
        for (size_t request_id = 0; request_id < generations.size(); ++request_id) {
            discard_awaiting_request(request_id);
        }
        throw;
    }
    request_payloads.clear();

    auto all_requests =
        get_awaiting_requests();  // we need to store all requests to get results from them once generation has finished

    GenerationHandle& generation = generations.at(0);

    m_sampler->clear_structured_output_compile_times();
    while (has_non_finished_requests()) {
        try {
            const auto infer_start = std::chrono::steady_clock::now();
            step();

            // During prefill step (or steps if max_batch_size < prompt_len) we don't generate new tokens,
            // but still inference took place, so we need to add this time to the total inference duration.
            raw_perf_counters.m_inference_durations[0] += MicroSeconds(m_pipeline_metrics.inference_duration);
            if (m_batch_size > 0) {
                const auto infer_end = std::chrono::steady_clock::now();
                const auto infer_ms = PerfMetrics::get_microsec(infer_end - infer_start);
                raw_perf_counters.m_token_infer_durations.emplace_back(infer_ms);
                raw_perf_counters.m_new_token_times.emplace_back(infer_end);
                raw_perf_counters.m_batch_sizes.emplace_back(m_batch_size);
                raw_perf_counters.m_sampling_durations.emplace_back(m_pipeline_metrics.sampling_duration);
            }

            stream_tokens(streamer_ptr, generation);
        } catch (...) {
            const std::exception_ptr error = std::current_exception();
            bool pipeline_failed = false;
            {
                std::lock_guard<std::mutex> lock{m_awaiting_requests_mutex};
                pipeline_failed = static_cast<bool>(m_failure);
            }
            if (!pipeline_failed) {
                try {
                    drop_requests();
                } catch (...) {
                }
            }
            try {
                streamer_ptr->end();
            } catch (...) {
            }
            std::rethrow_exception(error);
        }
    }

    auto times = m_sampler->get_structured_output_times();
    perf_metrics.grammar_compiler_init_times = times.first;
    for (const auto& t : times.second) {
        raw_perf_counters.m_grammar_compile_times.emplace_back(t);
    }

    // waiting for completion of streaming
    streamer_ptr->end();

    // A request that failed alone leaves the pipeline usable, but its caller still gets the error.
    for (const GenerationHandle& handle : generations) {
        if (handle->get_status() == GenerationStatus::FAILED) {
            handle->read_all();
            OPENVINO_THROW("Internal error: request failed without an error");
        }
    }

    OPENVINO_ASSERT(m_requests.empty(),
                    "Internal error: current request is supposed to be dropped within step() function as completed");

    std::vector<EncodedGenerationResult> results;
    results.reserve(all_requests.size());

    for (size_t request_id = 0; request_id < all_requests.size(); ++request_id) {
        const auto& request = all_requests[request_id];
        auto sampling_params = request->get_sampling_parameters();
        const auto& sequences = request->get_finished_sequences();
        size_t num_outputs = std::min(sampling_params.num_return_sequences, sequences.size());

        EncodedGenerationResult result;
        result.m_request_id = request_id;
        result.m_generation_ids.resize(num_outputs);
        result.m_scores.resize(num_outputs);
        result.m_finish_reasons.resize(num_outputs, GenerationFinishReason::NONE);
        result.m_top_logprobs.resize(num_outputs);
        result.m_token_id_logprobs.resize(num_outputs);
        result.m_status = request->get_generation_stream()->get_status();

        // Rows exist only for requests that exported Accumulate (return_omni_outputs or the omni streamer hook).
        result.m_intermediate_hidden_states.resize(num_outputs);
        result.m_full_token_ids.resize(num_outputs);
        const auto& prompt_ids = request->get_prompt_ids();

        for (size_t i = 0; i < num_outputs; ++i) {
            const auto& sequence = sequences[i];
            const float score = sampling_params.is_beam_search() ? sequence->get_beam_search_score(sampling_params)
                                                                 : sequence->get_cumulative_log_prob();
            const auto& generated_ids = sequence->get_generated_ids();

            if (sampling_params.echo)
                result.m_generation_ids[i] = request->get_prompt_ids();
            std::copy(generated_ids.begin(), generated_ids.end(), std::back_inserter(result.m_generation_ids[i]));
            result.m_scores[i] = score;
            result.m_finish_reasons[i] = sequence->get_finish_reason();
            result.m_top_logprobs[i] = sequence->get_top_logprobs();
            result.m_token_id_logprobs[i] = sequence->get_token_id_logprobs();
            if (result.m_finish_reasons[i] == GenerationFinishReason::NONE && request->handle_stopped()) {
                result.m_finish_reasons[i] = request->get_generation_stream()->get_finish_reason();
            }

            // Extract accumulated intermediate hidden states for speech generation.
            result.m_intermediate_hidden_states[i] = sequence->get_all_intermediate_hidden_states();

            // Full token ids for this sequence: prompt followed by its generated ids.
            auto& seq_full_ids = result.m_full_token_ids[i];
            seq_full_ids.reserve(prompt_ids.size() + generated_ids.size());
            seq_full_ids.insert(seq_full_ids.end(), prompt_ids.begin(), prompt_ids.end());
            seq_full_ids.insert(seq_full_ids.end(), generated_ids.begin(), generated_ids.end());
        }

        result.m_status = generations[request_id]->get_status();

        // The same perf metrics for each sequence, only tokenization/detokenization will differ.
        perf_metrics.raw_metrics.generate_durations.clear();
        perf_metrics.raw_metrics.generate_durations.emplace_back(
            PerfMetrics::get_microsec(std::chrono::steady_clock::now() - start_time));
        perf_metrics.num_input_tokens = request->get_prompt_len();
        perf_metrics.num_prefix_cache_hit_tokens = request->get_num_prefix_cache_hit_tokens();
        perf_metrics.evaluate_statistics(start_time);

        result.perf_metrics = perf_metrics;
        results.push_back(std::move(result));
    }

    OPENVINO_ASSERT(results.size() == input_ids.size());

    generate_timer.end();

    const auto& scheduler_config = m_scheduler->get_config();
    // Clear cache in case of dynamic cache allocation and no prefix caching
    if (!scheduler_config.enable_prefix_caching && scheduler_config.cache_size == 0 && scheduler_config.num_kv_blocks == 0) {
        m_scheduler->clear_cache();
    }
    return results;
}

void ContinuousBatchingPipeline::ContinuousBatchingImpl::_free_non_running_requests() {
    std::vector<SequenceGroup::Ptr>::iterator requests_iterator = m_requests.begin();
    while (requests_iterator != m_requests.end()) {
        const auto& request = *requests_iterator;
        const bool is_finished = request->has_finished();
        const bool is_stopped = request->handle_stopped();
        const bool is_cancelled = request->handle_cancelled();

        if (is_finished || is_stopped || is_cancelled) {
            const auto& sequences = request->get_sequences();
            const bool is_out_of_memory =
                std::any_of(sequences.begin(), sequences.end(), [](const Sequence::Ptr& sequence) {
                    return sequence->out_of_memory();
                });
            const auto status = is_cancelled       ? GenerationStatus::CANCEL
                                : is_stopped       ? GenerationStatus::STOP
                                : is_out_of_memory ? GenerationStatus::IGNORED
                                                   : GenerationStatus::FINISHED;
            _end_speculation_request(request, status);
            _end_step_state(request, status);
            if (!request->notified_terminal()) {
                _commit_perf_metrics(request);
                if (is_finished) {
                    request->notify_handle_final();
                } else {
                    request->notify_handle_stopped_or_cancelled();
                }
            }

            for (const auto& sequence : request->get_sequences()) {
                if (m_scheduler->has_block_table(sequence->get_id())) {
                    m_scheduler->free_sequence(sequence->get_id());
                }
            }
            m_sampler->clear_request_info(request->get_request_id());
            requests_iterator = m_requests.erase(requests_iterator);
        } else {
            requests_iterator++;
        }
    }
}

void ContinuousBatchingPipeline::ContinuousBatchingImpl::_commit_perf_metrics(const SequenceGroup::Ptr& request) {
    auto perf_metrics = request->get_perf_metrics();
    perf_metrics.load_time = m_load_time_ms;
    request->get_generation_stream()->set_perf_metrics(std::move(perf_metrics));
}

void ContinuousBatchingPipeline::ContinuousBatchingImpl::_register_step_cache_usage(float step_cache_usage) {
    if (m_previous_step_cache_usages.size() >= AVG_CACHE_USAGE_WINDOW_SIZE_IN_STEPS) {
        m_previous_step_cache_usages.pop_front();
    }
    m_previous_step_cache_usages.push_back(step_cache_usage);
}

float ContinuousBatchingPipeline::ContinuousBatchingImpl::_get_current_running_average_cache_usage() const {
    return std::accumulate(m_previous_step_cache_usages.begin(), m_previous_step_cache_usages.end(), 0.0) /
           m_previous_step_cache_usages.size();
}

void ContinuousBatchingPipeline::ContinuousBatchingImpl::_reset_cache_usage_statistics() {
    m_previous_step_cache_usages.clear();
    m_pipeline_metrics.max_cache_usage = 0.0;
    m_pipeline_metrics.avg_cache_usage = 0.0;
    m_pipeline_metrics.cache_size_in_bytes = 0;
}

void ContinuousBatchingPipeline::ContinuousBatchingImpl::drop_requests() {
    std::exception_ptr first_error;
    // A throwing after_remove_request must not skip clear_request_info, or a sampler context keeps a reference
    // to the destroyed step state. The error fails the pipeline after cleanup instead.
    const auto end_request = [this, &first_error](const SequenceGroup::Ptr& request) {
        _end_failed_request(request, "dropped", first_error);
        // Another caller may own the request, so its handle must end instead of waiting for a step.
        request->fail_generation(std::make_exception_ptr(std::runtime_error(
            "Request " + std::to_string(request->get_request_id()) + " was dropped because generation failed")));
    };
    for (const std::shared_ptr<ov::genai::SequenceGroup> request : m_requests) {
        end_request(request);
        m_sampler->clear_request_info(request->get_request_id());
    }
    m_requests.clear();
    {
        // A dropped request still waiting to be pulled would otherwise run on the next step without its state.
        std::lock_guard<std::mutex> lock{m_awaiting_requests_mutex};
        for (const auto& request : m_awaiting_requests) {
            // end_request also frees blocks that prefix caching restored when the request was added.
            end_request(request);
        }
        m_awaiting_requests.clear();
    }
    // _fail_pipeline locks m_awaiting_requests_mutex, so it must run after the lock above is released.
    if (first_error) {
        _fail_pipeline(first_error);
    }
}

void ContinuousBatchingPipeline::ContinuousBatchingImpl::_end_step_state(const SequenceGroup::Ptr& request,
                                                                         GenerationStatus status) {
    const auto state = request->take_step_state();
    if (!state) {
        return;
    }
    OPENVINO_ASSERT(m_step_hook,
                    "Request ", request->get_request_id(), " has step state but the pipeline has no step hook");
    try {
        m_step_hook->after_remove_request(*state, request, status);
    } catch (...) {
        if (status == GenerationStatus::FAILED) {
            throw;
        }
        request->fail_generation(std::current_exception());
        // A handle that already reported FINISHED or IGNORED cannot carry the error, so the step must fail instead.
        if (request->get_generation_stream()->get_status() != GenerationStatus::FAILED) {
            throw;
        }
        std::string message;
        try {
            throw;
        } catch (const std::exception& error) {
            message = error.what();
        } catch (...) {
            message = "unknown exception";
        }
        GENAI_WARN("Request %lu failed in the step hook's after_remove_request, status %d: %s",
                   static_cast<unsigned long>(request->get_request_id()),
                   static_cast<int>(status),
                   message.c_str());
    }
}

void ContinuousBatchingPipeline::ContinuousBatchingImpl::_end_speculation_request(const SequenceGroup::Ptr& request,
                                                                                  GenerationStatus status) {
    if (m_speculation_requests.erase(request->get_request_id()) > 0) {
        m_speculation_hook->on_request_removed(request->get_request_id(), status);
    }
}

void ContinuousBatchingPipeline::ContinuousBatchingImpl::_end_failed_request(const SequenceGroup::Ptr& request,
                                                                             const char* action,
                                                                             std::exception_ptr& first_error) {
    const auto guarded = [&request, action, &first_error](const auto& stage) {
        try {
            stage();
        } catch (...) {
            if (!first_error) {
                first_error = std::current_exception();
            }
            std::string message;
            try {
                throw;
            } catch (const std::exception& error) {
                message = error.what();
            } catch (...) {
                message = "unknown exception";
            }
            GENAI_WARN("Request %lu failed while being %s: %s",
                       static_cast<unsigned long>(request->get_request_id()),
                       action,
                       message.c_str());
        }
    };
    // Separate stages, so a failed free_sequence still frees later sequences and ends the request in both hooks.
    for (const auto& sequence : request->get_sequences()) {
        guarded([this, &sequence] {
            if (m_scheduler->has_block_table(sequence->get_id())) {
                m_scheduler->free_sequence(sequence->get_id());
            }
        });
    }
    guarded([this, &request] {
        _end_speculation_request(request, GenerationStatus::FAILED);
    });
    guarded([this, &request] {
        _end_step_state(request, GenerationStatus::FAILED);
    });
}

void ContinuousBatchingPipeline::ContinuousBatchingImpl::_release_failed_requests(
    const std::vector<SequenceGroup::Ptr>& failed) {
    std::exception_ptr first_error;
    for (const auto& request : failed) {
        // A throwing hook must not skip clear_request_info or the other requests; step() fails the pipeline after.
        _end_failed_request(request, "released", first_error);
        m_sampler->clear_request_info(request->get_request_id());
        m_requests.erase(std::remove(m_requests.begin(), m_requests.end(), request), m_requests.end());
    }
    if (first_error) {
        std::rethrow_exception(first_error);
    }
}

std::vector<SequenceGroup::Ptr> ContinuousBatchingPipeline::ContinuousBatchingImpl::_collect_step_requests() const {
    std::vector<SequenceGroup::Ptr> requests;
    for (const SequenceGroup::Ptr& request : m_requests) {
        if (!request->get_step_state() || !request->is_scheduled() || !request->requires_sampling() ||
            request->handle_stopped() || request->handle_cancelled()) {
            continue;
        }
        OPENVINO_ASSERT(request->num_total_seqs() == 1 && request->num_running_seqs() == 1,
                        "A request with step state must have one sequence, and it must be running, request ",
                        request->get_request_id(),
                        " has ",
                        request->num_total_seqs(),
                        " sequences, ",
                        request->num_running_seqs(),
                        " running");
        requests.push_back(request);
    }
    return requests;
}

std::vector<SequenceGroup::Ptr> ContinuousBatchingPipeline::ContinuousBatchingImpl::_apply_request_outcomes(
    const std::vector<SequenceGroup::Ptr>& requests,
    std::vector<IStepHook::RequestOutcome> outcomes,
    SamplerOutput& sampler_output) {
    OPENVINO_ASSERT(outcomes.size() == requests.size(),
                    "A step hook must return one outcome per request, got ",
                    outcomes.size(),
                    " for ",
                    requests.size());
    std::vector<SequenceGroup::Ptr> failed;
    for (size_t i = 0; i < requests.size(); ++i) {
        const auto& request = requests[i];
        const auto& outcome = outcomes[i];
        const auto request_id = request->get_request_id();
        if (outcome.error) {
            OPENVINO_ASSERT(!outcome.next_embedding && !outcome.position_ids && !outcome.ending,
                            "A failed request must return nothing else, request ",
                            request_id);
            GENAI_DEBUG("A step hook failed request %lu", static_cast<unsigned long>(request_id));
            request->fail_generation(outcome.error);
            failed.push_back(request);
            continue;
        }
        // The sampler may have finished the only sequence, so it is no longer among the running ones.
        const auto& sequence = request->get_sequences().front();
        OPENVINO_ASSERT(!(outcome.ending && outcome.next_embedding),
                        "A request that ends must not return a next input, request ",
                        request_id);
        const bool goes_on = !outcome.ending && !sequence->has_finished();
        if (m_model_input_type == ModelInputType::EMBEDDINGS && !m_inputs_embedder && goes_on &&
            !(outcome.next_embedding && outcome.position_ids)) {
            GENAI_DEBUG("A step hook gave no next input to request %lu", static_cast<unsigned long>(request_id));
            request->fail_generation(missing_next_input_error(request_id));
            failed.push_back(request);
            continue;
        }
        OPENVINO_ASSERT(!outcome.position_ids || outcome.next_embedding,
                        "Position ids need a next input, request ",
                        request_id);
        if (outcome.next_embedding) {
            m_model_runner->append_generated_embedding(request,
                                                       sequence,
                                                       *outcome.next_embedding,
                                                       outcome.position_ids);
        }
        if (outcome.ending) {
            _apply_model_ending(request, *outcome.ending, sampler_output);
        }
    }
    return failed;
}

void ContinuousBatchingPipeline::ContinuousBatchingImpl::_apply_model_ending(const SequenceGroup::Ptr& request,
                                                                             const IStepHook::Ending& ending,
                                                                             SamplerOutput& sampler_output) {
    OPENVINO_ASSERT(ending.status == GenerationStatus::FINISHED || ending.status == GenerationStatus::STOP ||
                        ending.status == GenerationStatus::CANCEL,
                    "A model can end a request only as FINISHED, STOP or CANCEL, got ",
                    static_cast<int>(ending.status));
    const bool sampler_finished = request->has_finished();
    const auto stream = request->get_generation_stream();
    if (ending.status == GenerationStatus::CANCEL) {
        stream->cancel();
        // Results read the sequence reason, which is NONE or the sampler's LENGTH here, not the model's.
        set_finish_reason(request->get_sequences(), ending.reason);
    } else if (ending.status == GenerationStatus::STOP) {
        const auto reason = model_stop_reason(ending.reason);
        stream->stop(reason);
        if (sampler_finished) {
            // A stop on the last allowed token: results read the sequence reason first, so LENGTH must not stay.
            set_finish_reason(request->get_sequences(), reason);
        }
    } else if (sampler_finished) {
        set_finish_reason(request->get_sequences(), ending.reason);
    } else {
        for (const auto& sequence : request->get_running_sequences()) {
            sequence->set_status(SequenceStatus::FINISHED);
            sequence->set_finish_reason(ending.reason);
            sampler_output.m_dropped_sequences.push_back(sequence->get_id());
        }
    }
}

void ContinuousBatchingPipeline::ContinuousBatchingImpl::_throw_if_failed() const {
    if (m_failure) {
        std::rethrow_exception(m_failure);
    }
}

void ContinuousBatchingPipeline::ContinuousBatchingImpl::_fail_pipeline(std::exception_ptr error) noexcept {
    std::lock_guard<std::mutex> lock{m_awaiting_requests_mutex};
    if (m_failure) {
        return;
    }
    m_failure = std::move(error);
    if (m_speculation_hook) {
        m_speculation_hook->on_pipeline_failed(m_failure);
    }

    for (const SequenceGroup::Ptr& request : m_requests) {
        request->fail_generation(m_failure);
    }
    for (const SequenceGroup::Ptr& request : m_awaiting_requests) {
        request->fail_generation(m_failure);
    }

    const auto release_request = [this](const SequenceGroup::Ptr& request) noexcept {
        bool released = true;
        for (const auto& sequence : request->get_sequences()) {
            bool sequence_released = true;
            try {
                if (m_scheduler->has_block_table(sequence->get_id())) {
                    m_scheduler->free_sequence(sequence->get_id());
                }
            } catch (...) {
                sequence_released = false;
                released = false;
            }
            if (sequence_released) {
                m_seq_group_id_to_cache_eviction_algo_map.erase(sequence->get_id());
            }
        }
        // Separate stages, so a failed hook teardown still drops the sampler callbacks bound to the ended state.
        try {
            _end_speculation_request(request, GenerationStatus::FAILED);
            _end_step_state(request, GenerationStatus::FAILED);
        } catch (...) {
            released = false;
        }
        try {
            m_sampler->clear_request_info(request->get_request_id());
        } catch (...) {
            released = false;
        }
        return released;
    };
    const auto release_cleaned_requests = [&release_request](std::vector<SequenceGroup::Ptr>& requests) {
        requests.erase(std::remove_if(requests.begin(), requests.end(), release_request), requests.end());
    };
    release_cleaned_requests(m_requests);
    release_cleaned_requests(m_awaiting_requests);
}

void ContinuousBatchingPipeline::ContinuousBatchingImpl::_compute_cache_rotation_data(
    const std::vector<SequenceGroup::Ptr>& sequence_groups,
    const ContinuousBatchingScheduler::Output& scheduler_output) {
    size_t num_sequence_groups = scheduler_output.m_scheduled_sequence_groups_ids.size();
    std::map<size_t, size_t> live_seq_ids_to_num_occupied_blocks;
    for (size_t i = 0; i < num_sequence_groups; ++i) {
        size_t seq_group_id = scheduler_output.m_scheduled_sequence_groups_ids[i];
        SequenceGroup::CPtr sequence_group = sequence_groups[seq_group_id];
        std::vector<Sequence::CPtr> running_sequences = sequence_group->get_running_sequences();
        size_t num_running_sequences = running_sequences.size();

        for (size_t i = 0; i < num_running_sequences; ++i) {
            Sequence::CPtr sequence = running_sequences[i];
            size_t num_blocks = m_scheduler->get_num_kv_logical_blocks(sequence_group);
            size_t seq_id = sequence->get_id();
            OPENVINO_ASSERT(
                live_seq_ids_to_num_occupied_blocks.find(seq_id) == live_seq_ids_to_num_occupied_blocks.end(),
                "duplicate seq_id ",
                seq_id,
                " among sequence groups");
            live_seq_ids_to_num_occupied_blocks[seq_id] = num_blocks;
        }
    }

    // necessary since we move from these members during previous steps
    m_current_step_rotated_block_indices_per_sequence.clear();
    m_current_step_rotated_block_indices_per_sequence.resize(m_num_decoder_layers);
    m_current_step_rotation_deltas.clear();

    std::vector<size_t> num_blocks_to_rotate_for_each_layer(m_num_decoder_layers, 0);

    for (const auto& seq_id_and_evicted_blocks : m_previous_evicted_block_logical_indices_per_sequence) {
        size_t seq_id = seq_id_and_evicted_blocks.first;
        // Skip sequences that, in the meanwhile before previous step's forward execution and now,
        // have left the cache (e.g. finished or were preempted)
        if (live_seq_ids_to_num_occupied_blocks.find(seq_id) == live_seq_ids_to_num_occupied_blocks.end()) {
            continue;
        }

        const auto& logical_blocks_to_evict = seq_id_and_evicted_blocks.second;

        for (size_t layer_idx = 0; layer_idx < logical_blocks_to_evict.size(); layer_idx++) {
            if (logical_blocks_to_evict[layer_idx].empty()) {
                continue;
            }
            size_t num_blocks_before_eviction = m_previous_num_blocks_before_eviction_per_sequence[seq_id];
            auto rotation_multipliers =
                m_cache_rotation_calculator->get_rotation_data(logical_blocks_to_evict[layer_idx],
                                                               num_blocks_before_eviction);
            for (size_t i = 0; i < rotation_multipliers.size(); i++) {
                const auto& block_rotation_data = rotation_multipliers[i];

                m_current_step_rotated_block_indices_per_sequence[layer_idx][seq_id].push_back(
                    block_rotation_data.logical_block_idx);

                size_t block_offset = num_blocks_to_rotate_for_each_layer[layer_idx];
                auto rotation_deltas_tensor_data =
                    m_rotation_deltas_stores[layer_idx].data<int32_t>() + block_offset;
                const size_t kv_block_size = m_scheduler->get_block_size(CacheType::KV_CACHE);
                for (size_t tok_idx = 0; tok_idx < kv_block_size; tok_idx++) {
                   rotation_deltas_tensor_data[tok_idx] = block_rotation_data.rotation_delta / kv_block_size;
                }
                num_blocks_to_rotate_for_each_layer[layer_idx] += 1;
            }
        }
    }
    // Select the previously filled rotation coefficients from the store tensor
    for (size_t i = 0; i < m_num_decoder_layers; i++) {
        m_current_step_rotation_deltas.emplace_back(m_rotation_deltas_stores[i],
                                                    ov::Coordinate{0, 0},
                                                    ov::Coordinate{num_blocks_to_rotate_for_each_layer[i], 1});
    }
}

void ContinuousBatchingPipeline::ContinuousBatchingImpl::_maybe_evict_cache_blocks(
    const SchedulerConfig& sched_config,
    const ContinuousBatchingScheduler::Output& scheduler_output) {
    std::unordered_map<SequenceGroup::Ptr, size_t> seq_group_to_num_blocks_evicted_map;
    const auto& sequence_attention_scores = m_model_runner->get_last_attention_scores();

    OPENVINO_ASSERT(!sequence_attention_scores.empty());
    size_t num_decoder_layers = sequence_attention_scores.begin()->second.size();

    m_previous_evicted_block_logical_indices_per_sequence.clear();
    m_previous_num_blocks_before_eviction_per_sequence.clear();

    for (auto& seq_id_and_attention_scores : sequence_attention_scores) {
        auto seq_id = seq_id_and_attention_scores.first;
        const auto& attention_scores_for_all_decoder_layers = seq_id_and_attention_scores.second;
        if (m_seq_group_id_to_cache_eviction_algo_map.find(seq_id) == m_seq_group_id_to_cache_eviction_algo_map.end()) {
            constexpr size_t MAX_POOL_WINDOW_SIZE = 7;
            m_seq_group_id_to_cache_eviction_algo_map[seq_id] = CacheEvictionAlgorithm(sched_config.cache_eviction_config, m_scheduler->get_block_size(CacheType::KV_CACHE), num_decoder_layers, MAX_POOL_WINDOW_SIZE);
        }
        auto& cache_eviction_algo = m_seq_group_id_to_cache_eviction_algo_map[seq_id];
        std::set<size_t> skip_set;
        if (scheduler_output.get_kv_paged_attention_global_data().apply_sparse_attention_mask) {
            skip_set = scheduler_output.get_sparse_attention_skipped_logical_blocks(seq_id);
        }

        if (skip_set.empty()) {
            // For now, will only register token scores from the dense attention stages
            cache_eviction_algo.register_new_token_scores(attention_scores_for_all_decoder_layers, skip_set, scheduler_output.get_score_aggregation_window(seq_id));
        }

        auto seq_group_ptr_it =
            std::find_if(m_requests.begin(), m_requests.end(), [seq_id](const SequenceGroup::Ptr& val) {
                return val->has_sequence_with_id(seq_id);
            });
        OPENVINO_ASSERT(seq_group_ptr_it != m_requests.end(), "could not find sequence group with sequence ", seq_id);
        auto seq_group_ptr = *seq_group_ptr_it;

        if (!seq_group_ptr->can_generate_tokens()) {
            // do not evict during prefill
            continue;
        }

        if (sched_config.cache_eviction_config.aggregation_mode == AggregationMode::ADAPTIVE_RKV) {
            const auto& block_diversities = m_model_runner->get_last_block_diversities();
            auto it = block_diversities.find(seq_id);
            if (it != block_diversities.end()) {
                cache_eviction_algo.register_block_diversity(it->second);
            }
        }

        m_previous_num_blocks_before_eviction_per_sequence[seq_id] = m_scheduler->get_num_kv_logical_blocks(seq_group_ptr);

        auto logical_blocks_to_evict = cache_eviction_algo.evict_logical_blocks();
        m_previous_evicted_block_logical_indices_per_sequence[seq_id] = logical_blocks_to_evict;

        m_scheduler->free_blocks_from_sequence(seq_id, logical_blocks_to_evict, CacheType::KV_CACHE);

        size_t num_blocks_evicted = logical_blocks_to_evict[0].size();

        if (seq_group_to_num_blocks_evicted_map.find(seq_group_ptr) != seq_group_to_num_blocks_evicted_map.end()) {
            OPENVINO_ASSERT(
                seq_group_to_num_blocks_evicted_map[seq_group_ptr] == num_blocks_evicted,
                "internal error - each sequence in the same group must have the same number of blocks evicted");
        } else {
            seq_group_to_num_blocks_evicted_map[seq_group_ptr] = num_blocks_evicted;
        }
    }

    for (const auto& seq_group_ptr_and_num_blocks_evicted : seq_group_to_num_blocks_evicted_map) {
        // Assuming that the evicted blocks are always full (since they by design are only selected from
        // intermediate-age blocks)
        auto seq_group_ptr = seq_group_ptr_and_num_blocks_evicted.first;
        auto num_blocks_evicted = seq_group_ptr_and_num_blocks_evicted.second;
        seq_group_ptr->register_token_eviction(num_blocks_evicted * m_scheduler->get_block_size(CacheType::KV_CACHE));
    }
}

void ContinuousBatchingPipeline::ContinuousBatchingImpl::_set_adaptive_rkv_diversity_blocks(
    const SchedulerConfig& sched_config,
    const ContinuousBatchingScheduler::Output& scheduler_output) {
    // TODO(vshampor): implement
}

void ContinuousBatchingPipeline::ContinuousBatchingImpl::_fill_prompt_log_probs(
    std::vector<SequenceGroup::Ptr>& sequence_groups,
    ov::Tensor& logits) {
    const float* logits_data = logits.data<float>();
    ov::Shape logits_shape = logits.get_shape();
    OPENVINO_ASSERT(logits_shape.size() == 3);
    size_t vocab_size = logits_shape[2];
    for (size_t sequence_group_id = 0, currently_processed_tokens = 0; sequence_group_id < sequence_groups.size();
         ++sequence_group_id) {
        SequenceGroup::Ptr sequence_group = sequence_groups[sequence_group_id];
        // requests not scheduled, in decoding phase or not echoing are not processed
        if (!sequence_group->is_scheduled() || sequence_group->get_context_len() > sequence_group->get_prompt_len() ||
            !sequence_group->get_sampling_parameters().echo)
            continue;

        size_t num_running_sequences = sequence_group->num_running_seqs();
        OPENVINO_ASSERT(num_running_sequences == 1);
        size_t output_seq_len = sequence_group->get_output_seq_len();

        const float* sequence_group_logits_data = logits_data + vocab_size * currently_processed_tokens;

        size_t num_prompt_tokens_processed = sequence_group->get_num_processed_tokens();
        OPENVINO_ASSERT(num_prompt_tokens_processed + output_seq_len <= sequence_group->get_prompt_len());

        // if we processed the whole prompt we don't include last logprob as it will be processed by the sampler (it's
        // already completion) otherwise we include it as it will be used in the next part of the prompt
        int exclude_last_logprob = 1;
        if (num_prompt_tokens_processed + output_seq_len < sequence_group->get_prompt_len())
            exclude_last_logprob = 0;

        // if we start processing the prompt we add "fake" log prob for the first position (begin of sequence)
        if (num_prompt_tokens_processed == 0)
            sequence_group->append_prompt_log_prob(1.0);

        for (int token_logits_offset = 0, token_id_offset = num_prompt_tokens_processed + 1;
             token_logits_offset < output_seq_len - exclude_last_logprob;
             token_logits_offset++, token_id_offset++) {
            const float* token_logits = (sequence_group_logits_data + token_logits_offset * vocab_size);
            int64_t token_id = sequence_group->get_prompt_ids()[token_id_offset];
            float token_logit = token_logits[token_id];

            // find max value for log softmax
            float max_value = -std::numeric_limits<float>::infinity();
            size_t max_index = 0;
            for (size_t i = 0; i < vocab_size; ++i) {
                if (token_logits[i] > max_value) {
                    max_value = token_logits[i];
                    max_index = i;
                }
            }

            // apply log softmax to token logit
            float log_sum = std::log(std::accumulate(token_logits,
                                                     token_logits + vocab_size,
                                                     0.0f,
                                                     [max_value](float accumulated, float to_add) {
                                                         return accumulated + std::exp(to_add - max_value);
                                                     }));

            sequence_group->append_prompt_log_prob(token_logit - max_value - log_sum);
        }
        currently_processed_tokens += output_seq_len * num_running_sequences;
    }
}

std::vector<SequenceGroup::Ptr> ContinuousBatchingPipeline::ContinuousBatchingImpl::get_awaiting_requests() {
    std::lock_guard<std::mutex> lock{m_awaiting_requests_mutex};
    _throw_if_failed();
    return m_awaiting_requests;
}
}  // namespace ov::genai

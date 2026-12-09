// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <atomic>
#include <future>
#include <optional>
#include <random>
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
#include "continuous_batching/cache/default_file_store.hpp"
#include "continuous_batching/cache/model_identity.hpp"
#include "continuous_batching/cache/model_identity_memo.hpp"
#include "continuous_batching/paged_attention_transformations.hpp"
#include "continuous_batching/pipeline_impl.hpp"
#include "lora/helper.hpp"
#include "openvino/genai/text_streamer.hpp"
#include "openvino/pass/sdpa_to_paged_attention.hpp"
#include "logger.hpp"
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

// Returns the tokens the chat template appends to start a reply, or none when the tokenizer has no chat template.
std::vector<int64_t> get_generation_prompt_tokens(ov::genai::Tokenizer tokenizer) {
    if (tokenizer.get_chat_template().empty()) {
        return {};
    }
    const ov::genai::ChatHistory history({{{"role", "user"}, {"content", "x"}}});
    const std::string with_generation_prompt = tokenizer.apply_chat_template(history, true);
    const std::string without_generation_prompt = tokenizer.apply_chat_template(history, false);
    if (with_generation_prompt.size() <= without_generation_prompt.size() ||
        with_generation_prompt.compare(0, without_generation_prompt.size(), without_generation_prompt) != 0) {
        return {};
    }
    const ov::Tensor ids = tokenizer
                               .encode(with_generation_prompt.substr(without_generation_prompt.size()),
                                       {ov::genai::add_special_tokens(false)})
                               .input_ids;
    const int64_t* data = ids.data<int64_t>();
    return std::vector<int64_t>(data, data + ids.get_size());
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

/// @return The retention hold that @p request adds to its cached blocks when it finishes
/// (GenerationConfig::cache_retention): its hint, or priority 0 without one. A cancelled request adds none.
std::optional<ov::genai::CacheRetentionConfig> get_retention_on_finish(const ov::genai::SequenceGroup::Ptr& request) {
    if (request->handle_cancelled()) {
        return std::nullopt;
    }
    return request->get_sampling_parameters().cache_retention.value_or(ov::genai::CacheRetentionConfig{});
}

}  // namespace

namespace ov::genai {
template <class... Ts>
struct overloaded : Ts... {
    using Ts::operator()...;
};
template <class... Ts>
overloaded(Ts...) -> overloaded<Ts...>;

void prepare_model_for_paged_attention(const std::shared_ptr<ov::Model>& model,
                                       const SchedulerConfig& scheduler_config) {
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
    m_sampler->set_suppressed_token_ids(inputs_embedder->get_suppressed_token_ids());

    // Note: set_inputs_embedder also sets the embedding model internally.
    m_model_runner->set_inputs_embedder(inputs_embedder);
    m_model_input_type = ModelInputType::EMBEDDINGS;
    m_embeddings_registry = std::make_shared<EmbeddingsRegistry>();
}

ContinuousBatchingPipeline::ContinuousBatchingImpl::~ContinuousBatchingImpl() {
    // Its jobs use the scheduler and the requests, so it stops before anything else goes.
    m_prefix_fetch_worker.reset();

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

void ContinuousBatchingPipeline::ContinuousBatchingImpl::generate_candidates_for_prompt_lookup() {}

void ContinuousBatchingPipeline::ContinuousBatchingImpl::_pull_awaiting_requests() {
    std::lock_guard<std::mutex> lock{m_awaiting_requests_mutex};
    m_requests.insert(m_requests.end(), m_awaiting_requests.begin(), m_awaiting_requests.end());
    m_awaiting_requests.clear();
    m_pipeline_metrics.requests = m_requests.size();
}

void ContinuousBatchingPipeline::ContinuousBatchingImpl::initialize_pipeline(std::shared_ptr<ov::Model> model,
                                                                             const SchedulerConfig& scheduler_config,
                                                                             const std::string& device,
                                                                             const ov::AnyMap& all_properties) {
    m_device = device;
    ov::AnyMap properties = all_properties;
    const bool model_read_from_directory = properties.erase(MODEL_READ_FROM_DIRECTORY_PROPERTY) != 0;
    SchedulerConfig normalized_config = scheduler_config;
    normalized_config.validate();
    m_scheduler_trace = SchedulerTrace::create_from_env();

    // Offloaded blocks stay in the SSD tier after this pipeline (a plugin or the in-tree store), so the namespaces
    // they are stored under need to tell models apart.
    std::string model_identity;
    bool model_identity_is_run_private = false;
    const bool offload_requested = normalized_config.cache_offload.has_value();

    // Resolve per-role MODEL_PROPERTIES overlay for the language model and
    // strip the GenAI-only MODEL_PROPERTIES meta key before reaching the OV plugin.
    const auto language_model_properties = utils::get_model_properties(properties, "language_model", device);

    // apply LoRA
    auto filtered_properties = extract_adapters_from_properties(language_model_properties, &m_generation_config.adapters);
    // The namespace a plugin-backed store opens under is derived from the base model's weights alone (see
    // compute_model_identity), computed before any adapter is applied below. A pipeline configured with a static
    // LoRA adapter would therefore share that namespace with the same base model under a different adapter (or
    // none), silently reusing KV blocks computed under the wrong weights. Until adapters are folded into cache
    // identity, reject the combination instead of risking that.
    OPENVINO_ASSERT(!offload_requested || !m_generation_config.adapters,
                    "KV cache offload is not supported together with LoRA adapters yet, since the store namespace "
                    "does not distinguish adapters from the base model. Remove cache_offload or the adapters to proceed.");

    // The weights are digested while the device compiles the model. The graph is walked and the constants are collected
    // here, before compile_model(): only the constants are read on the other thread, since a model must not be used by
    // two threads at once. A store, the in-tree one or a plugin, opens under the identity only after the compile, so it
    // never runs under a provisional name; the wait is a memo lookup of milliseconds or the rest of the hashing.
    struct ModelIdentityTask {
        std::shared_ptr<std::atomic<bool>> cancel = std::make_shared<std::atomic<bool>>(false);
        std::future<std::string> weights_digest;
        std::optional<std::string> structure_digest;
        std::optional<std::string> failure;
        // A failed compile must not wait for the hashing to finish.
        ~ModelIdentityTask() {
            if (weights_digest.valid()) {
                cancel->store(true);
                weights_digest.wait();
            }
        }
    } identity_task;
    if (offload_requested) {
        try {
            identity_task.structure_digest = compute_structure_digest(model);
            // A model read from a directory remembers its weights digest in the offload directory, so a later run
            // checks a few pages of the files instead of hashing every weight.
            std::optional<std::filesystem::path> model_directory;
            std::filesystem::path memo_directory;
            if (const auto path_property = properties.find(ov::cache_model_path.name());
                model_read_from_directory && path_property != properties.end()) {
                if (path_property->second.is<std::filesystem::path>()) {
                    model_directory = path_property->second.as<std::filesystem::path>();
                } else if (path_property->second.is<std::string>()) {
                    model_directory = std::filesystem::path(path_property->second.as<std::string>());
                }
            }
            const std::string& kv_cache_dir = normalized_config.cache_offload->kv_cache_dir;
            std::error_code directory_error;
            if (model_directory.has_value() && !kv_cache_dir.empty() && std::filesystem::is_directory(kv_cache_dir, directory_error)) {
                memo_directory = std::filesystem::path(kv_cache_dir) / default_file_store_detail::ROOT_DIRECTORY_NAME / ".identity";
            }
            identity_task.weights_digest = std::async(
                std::launch::async,
                [constants = collect_constants(*model), model_directory, memo_directory, cancel = identity_task.cancel] {
                    const auto identity_start = std::chrono::steady_clock::now();
                    bool memo_hit = false;
                    const std::string digest = model_directory.has_value() && !memo_directory.empty()
                                                   ? compute_weights_digest_memoized(constants, *model_directory, memo_directory, memo_hit, cancel.get())
                                                   : compute_weights_digest(constants, cancel.get());
                    GENAI_DEBUG("Model weights digested in %lld ms, memo %s",
                                static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                                           std::chrono::steady_clock::now() - identity_start)
                                                           .count()),
                                memo_hit ? "hit" : "miss");
                    return digest;
                });
        } catch (const std::exception& error) {
            identity_task.failure = error.what();
        }
    }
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

    if (offload_requested) {
        try {
            OPENVINO_ASSERT(!identity_task.failure.has_value(), *identity_task.failure);
            model_identity = combine_model_identity(*identity_task.structure_digest, identity_task.weights_digest.get()) + '|' +
                             compute_numerics_fingerprint(compiled_model, utils::singleton_core());
        } catch (const std::exception& error) {
            // A model that cannot be told apart from another gets a store of its own for this run: the default store
            // deletes it on exit, and a plugin gets a namespace that no later run will open.
            GENAI_WARN("KV cache offload cannot identify the model, so its blocks are not reused by a later run: %s", error.what());
            if (normalized_config.cache_offload->plugin.has_value()) {
                std::random_device random_device;
                model_identity = "run_private_" + std::to_string(random_device()) + "_" + std::to_string(random_device());
                model_identity_is_run_private = true;
            }
        }
    }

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
    auto cache_orchestrator = CacheOrchestrator::create(infer_request,
                                                        normalized_config,
                                                        get_available_memory,
                                                        hidden_state_bytes_per_token,
                                                        model_identity,
                                                        model_identity_is_run_private);
    cache_orchestrator->set_execution_mutex(&m_execution_mutex);
    m_num_decoder_layers = cache_orchestrator->get_num_kv_layers();
    // _publish_completed_cache_blocks() reports every forward pass.
    cache_orchestrator->enable_computed_token_tracking();

    if (cache_orchestrator->has_kv_cache()) {
        const auto& kv_cache_manager = static_cast<const KVCacheManager&>(cache_orchestrator->get_cache_manager(CacheType::KV_CACHE));
        // Sparse attention selects KV blocks by logical index, so blocks can't be evicted or skipped.
        OPENVINO_ASSERT(!kv_cache_manager.has_qsa_index_caches()
            || (!normalized_config.use_cache_eviction && !normalized_config.use_sparse_attention),
            "SchedulerConfig use_cache_eviction and use_sparse_attention must be false for models with sparse attention"
            ", got use_cache_eviction=", normalized_config.use_cache_eviction,
            ", use_sparse_attention=", normalized_config.use_sparse_attention);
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

    if (hidden_state_bytes_per_token > 0) {
        m_hidden_state_cache = std::make_unique<HiddenStateCache>([cache_orchestrator, kv_block_size] {
            return cache_orchestrator->get_block_manager(CacheType::KV_CACHE).get_total_block_count() * kv_block_size;
        });
    }

    // Restores that read the offload store run on the worker, off the thread that adds a request and off the steps.
    // Speculative decoding restores the prefixes of its two models together when it adds a request, so it keeps
    // restoring there.
    if (normalized_config.cache_offload.has_value() && !is_speculative_decoding_component()) {
        m_prefix_fetch_worker = std::make_unique<PrefixFetchWorker>();
        m_scheduler->enable_store_reads_for_resumed_requests();
    }

    if (m_scheduler->linear_attention_checkpoints_need_prompt_ids()) {
        m_scheduler->set_linear_attention_generation_prompt(get_generation_prompt_tokens(m_tokenizer));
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
    {
        std::lock_guard<std::mutex> lock{m_awaiting_requests_mutex};
        _throw_if_failed();
    }

    auto sampling_params_copy = sampling_params;
    // If stop_token_ids were not provided, take value from default m_generation_config
    if (sampling_params_copy.stop_token_ids.empty())
        sampling_params_copy.stop_token_ids = m_generation_config.stop_token_ids;
    // If eos_token_id was not provided, take value from default m_generation_config
    if (sampling_params_copy.eos_token_id == -1)
        sampling_params_copy.set_eos_token_id(m_generation_config.eos_token_id);
    sampling_params_copy.validate();
    // The main and the draft model each have an offload store; keeping the same prefixes in both is not done yet.
    OPENVINO_ASSERT(!sampling_params_copy.cache_retention.has_value() ||
                        !m_scheduler->get_config().cache_offload.has_value() || !is_speculative_decoding_component(),
                    "GenerationConfig cache_retention is not supported yet with speculative decoding when "
                    "SchedulerConfig cache_offload is set");
    // Beam search selects tokens without the LogitProcessor, so it would sample suppressed ids
    OPENVINO_ASSERT(!sampling_params_copy.is_beam_search() || !m_inputs_embedder ||
                        m_inputs_embedder->get_suppressed_token_ids().empty(),
                    "Beam search is not supported for this model because it has suppressed token ids");
    size_t prompt_len;
    if (input_ids.get_shape().size() > 1) {
        prompt_len = input_ids.get_shape()[1];
    } else {
        prompt_len = input_ids.get_size();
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

    std::shared_ptr<SequenceGroup> sequence_group;
    if (m_model_input_type == ModelInputType::EMBEDDINGS) {
        const auto [position_ids, rope_delta] = m_inputs_embedder->get_position_ids(input_ids.get_shape()[1], 0);
        sequence_group = std::make_shared<SequenceGroup>(request_id,
                                                         input_ids,
                                                         sampling_params_copy,
                                                         lm_extra_inputs,
                                                         position_ids,
                                                         rope_delta,
                                                         prompt_ids);
    }
    else {
        sequence_group = std::make_shared<SequenceGroup>(request_id,
                                                         input_ids,
                                                         sampling_params_copy);
    }

    // Enable hidden state accumulation for speech output (Qwen3-Omni).
    // Always collect when model outputs hidden states.
    for (auto& seq : sequence_group->get_running_sequences()) {
        seq->set_accumulate_hidden_states(true);
    }

    {
        std::lock_guard<std::mutex> lock{m_awaiting_requests_mutex};
        _throw_if_failed();
    }
    const auto handle =
        std::make_shared<GenerationHandleImpl>(sequence_group->get_generation_stream(), sampling_params_copy);
    if (m_prefix_fetch_worker) {
        m_prefix_fetch_worker->submit(sampling_params_copy.priority, [this, sequence_group] {
            _restore_prefix_and_queue(sequence_group);
        });
        return handle;
    }
    // Restoring may read from a slow store, and step() waits for the awaiting-requests lock, so it runs outside it.
    initialize_prefix_cache(sequence_group);
    sequence_group->set_num_prefix_cache_hit_tokens(sequence_group->get_num_processed_tokens());
    {
        std::lock_guard<std::mutex> lock{m_awaiting_requests_mutex};
        _throw_if_failed();
        m_awaiting_requests.push_back(sequence_group);
    }

    return handle;
}

void ContinuousBatchingPipeline::ContinuousBatchingImpl::_restore_prefix_and_queue(
    const SequenceGroup::Ptr& sequence_group) noexcept {
    std::exception_ptr error;
    try {
        initialize_prefix_cache(sequence_group);
        sequence_group->set_num_prefix_cache_hit_tokens(sequence_group->get_num_processed_tokens());
    } catch (...) {
        error = std::current_exception();
    }
    {
        std::lock_guard<std::mutex> lock{m_awaiting_requests_mutex};
        // _fail_pipeline() fails and releases the queued requests, and only on the first failure.
        m_awaiting_requests.push_back(sequence_group);
        if (m_failure) {
            sequence_group->fail_generation(m_failure);
            return;
        }
    }
    if (error) {
        _fail_pipeline(error);
    }
}

void ContinuousBatchingPipeline::ContinuousBatchingImpl::_read_resumed_prefix(const SequenceGroup::Ptr& sequence_group,
                                                                             size_t max_processed_tokens) noexcept {
    try {
        m_scheduler->warm_prefix(sequence_group, max_processed_tokens);
        // The blocks just read back are the first ones the cache overwrites, so the request takes them before a step
        // can run.
        const auto execution_lock = m_scheduler->lock_execution();
        m_scheduler->complete_store_read(sequence_group);
    } catch (...) {
        _fail_pipeline(std::current_exception());
    }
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
    return !m_awaiting_requests.empty() || !m_requests.empty() ||
           (m_prefix_fetch_worker && m_prefix_fetch_worker->num_pending() > 0);
}

void ContinuousBatchingPipeline::ContinuousBatchingImpl::discard_awaiting_request(uint64_t request_id) {
    std::lock_guard<std::mutex> lock{m_awaiting_requests_mutex};
    for (auto request = m_awaiting_requests.begin(); request != m_awaiting_requests.end(); ++request) {
        if ((*request)->get_request_id() != request_id) {
            continue;
        }
        for (const auto& sequence : (*request)->get_sequences()) {
            m_scheduler->free_sequence(sequence->get_id());
        }
        m_awaiting_requests.erase(request);
        return;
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
        if (params.is_prompt_lookup() || params.is_assisting_generation()) {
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
            if (const auto kv_data = scheduler_output.m_kv_paged_attention_data.find(seq_id);
                kv_data != scheduler_output.m_kv_paged_attention_data.end()) {
                m_scheduler->mark_computed_tokens(sequence, kv_data->second.num_processed_tokens_before, processed_after);
            }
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
    bool nothing_to_run = false;
    {
        std::lock_guard<std::mutex> lock{m_awaiting_requests_mutex};
        _throw_if_failed();
        nothing_to_run = m_awaiting_requests.empty() && m_requests.empty();
    }
    // The only requests are still having their prefix read from the store: wait for one instead of running empty
    // steps. Outside the execution lock, which the read needs. m_requests changes only in steps of this thread.
    const bool all_reading_store =
        m_prefix_fetch_worker && !m_requests.empty() &&
        std::all_of(m_requests.begin(), m_requests.end(), [this](const SequenceGroup::Ptr& request) {
            return m_scheduler->waits_for_store_read(request);
        });
    if ((nothing_to_run || all_reading_store) && m_prefix_fetch_worker) {
        m_prefix_fetch_worker->wait_for_progress(std::chrono::milliseconds(10));
    }
    // A warm-up that waits to write the device cache goes first: it holds the lock for a block copy, while the steps of
    // a generation loop follow each other at once and would keep taking it. Bounded, so a step is never held long.
    if (m_prefix_fetch_worker) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(50);
        while (m_scheduler->has_device_cache_writers_waiting() && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::yield();
        }
    }

    const std::lock_guard<std::recursive_mutex> execution_lock{m_execution_mutex};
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
    m_validated_windows.clear();

    _pull_awaiting_requests();
    _validate_linear_verifier_constraints();
    _reserve_linear_attention_scratch();

    ContinuousBatchingScheduler::Output scheduler_output;

    {
        static ManualTimer scheduling_timer("scheduling");
        scheduling_timer.start();
        scheduler_output = m_scheduler->schedule(m_requests);
        scheduling_timer.end();

        if (m_prefix_fetch_worker) {
            for (const auto& [sequence_group, max_processed_tokens] : m_scheduler->take_store_reads()) {
                m_prefix_fetch_worker->submit(sequence_group->get_sampling_parameters().priority,
                                              [this, sequence_group = sequence_group, max_processed_tokens = max_processed_tokens] {
                                                  _read_resumed_prefix(sequence_group, max_processed_tokens);
                                              });
            }
        }

        m_pipeline_metrics.cache_size_in_bytes = scheduler_output.m_cache_size_in_bytes;
        m_pipeline_metrics.scheduled_requests = scheduler_output.m_scheduled_sequence_groups_ids.size();
        m_pipeline_metrics.cache_usage = scheduler_output.m_cache_usage;
        m_pipeline_metrics.max_cache_usage =
            std::max(m_pipeline_metrics.max_cache_usage, scheduler_output.m_cache_usage);
        _register_step_cache_usage(scheduler_output.m_cache_usage);
        m_pipeline_metrics.avg_cache_usage = _get_current_running_average_cache_usage();
        _publish_linear_attention_pool_metric();

        if (m_scheduler_trace) {
            m_scheduler_trace->record(m_requests, scheduler_output, *m_scheduler);
        }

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
    // Only requests of the first scheduled class are failed; requests of later classes keep their state
    // and run once that class becomes terminal.
    if (scheduler_output.m_total_num_scheduled_tokens == 0) {
        for (size_t i = 0; i < m_requests.size(); ++i) {
            SequenceGroup::Ptr sequence_group = m_requests[i];
            // A released request that waits for its store read or for room to resume runs once that is done.
            if (m_scheduler->waits_for_store_read(sequence_group) || m_scheduler->waits_to_resume(sequence_group)) {
                continue;
            }
            if (!sequence_group->is_waiting() && scheduler_output.m_first_class.contains(sequence_group)) {
                _commit_perf_metrics(sequence_group);
                sequence_group->set_out_of_memory();
                sequence_group->notify_handle_oom();
            }
        }
        _free_non_running_requests();
        return;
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
        sampler_output = m_sampler->sample(
            m_requests, logits, m_is_validation_mode_enabled, false, defer_sequence_group_updates);
        m_pipeline_metrics.sampling_duration =
            PerfMetrics::get_microsec(std::chrono::steady_clock::now() - sample_start);
        m_batch_size = sampler_output.num_generated_tokens;
        m_validated_windows = sampler_output.validated_windows;
        timer.end();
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

        // A sequence that finished keeps its request's retention hint; a pruned beam is no longer in its group.
        std::map<uint64_t, SequenceGroup::Ptr> finished_sequence_requests;
        if (!sampler_output.m_dropped_sequences.empty()) {
            for (const SequenceGroup::Ptr& request : m_requests) {
                for (const Sequence::Ptr& sequence : request->get_sequences()) {
                    if (sequence->has_finished()) {
                        finished_sequence_requests.emplace(sequence->get_id(), request);
                    }
                }
            }
        }
        for (auto seq_id : sampler_output.m_dropped_sequences) {
            const auto finished = finished_sequence_requests.find(seq_id);
            m_scheduler->free_sequence(seq_id,
                                       finished != finished_sequence_requests.end()
                                           ? get_retention_on_finish(finished->second)
                                           : std::nullopt);
        }

        free_fork_timer.end();
    }

    {
        static ManualTimer candidates_timer("generate_candidates_for_prompt_lookup()");
        candidates_timer.start();
        generate_candidates_for_prompt_lookup();
        candidates_timer.end();
    }

    // Append embeddings for tokens produced in this step.
    // Validation mode usually skips this because speculative validation reuses/rewinds
    // candidate tokens instead of committing them here. prompt_lookup is the exception:
    // it appends validation candidates after sampling and must keep embeddings in sync
    // before the next scheduling/hash step.
    if (m_model_input_type == ModelInputType::EMBEDDINGS && sync_embeddings_after_candidates()) {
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

    {
        static ManualTimer clean_up_requests_timer("free non running requests");
        clean_up_requests_timer.start();
        _free_non_running_requests();
        clean_up_requests_timer.end();
    }

    if (m_scheduler_trace) {
        m_scheduler_trace->complete_step(m_pipeline_metrics.inference_duration, m_pipeline_metrics.sampling_duration);
    }
    step_timer.end();
}

void ContinuousBatchingPipeline::ContinuousBatchingImpl::set_adapters(const std::optional<AdapterConfig>& adapters) {
    if (m_adapter_controller) {
        m_adapter_controller->apply(m_model_runner->get_infer_request(), adapters);
    }
}

namespace {

/// @brief Forwards the thinker's per-step output to a talker bridge while the decode loop is still
/// running. No-op (and zero cost beyond a null check) when no bridge was passed.
///
/// The batch path hands the talker two co-indexed arrays: the full token ids (prompt ids followed
/// by generated ids) and the intermediate hidden states. Both only ever grow, so this tracks a
/// cursor into each and writes whatever tail is new. Concatenating every write reproduces both
/// arrays exactly as the batch path would have built them.
///
/// The two cursors move independently on purpose: the arrays are the same length only in the
/// middle of generation. A hidden state at position i is what *predicted* the token at position
/// i + 1, so the very last generated token (typically EOS) is sampled from position n-1's state and
/// never fed back — it never gets a hidden state of its own. Clamping tokens to the hidden-state
/// count would silently drop it, and the talker would speak a sentence short of its ending.
///
/// Generated tokens follow the text streamer's buffering: one is written once
/// SequenceGroup::prepare_notification() has released it to the generation stream, which holds back
/// the tokens a stop string can still remove. The bridge therefore never carries text that is cut
/// from the result.
class OmniStepForwarder {
public:
    /// @param requests Exactly one request with one running sequence; checked by the caller before
    ///                 the request was added, so a rejected call leaves no request behind.
    OmniStepForwarder(std::shared_ptr<OmniStreamerBase> streamer,
                      const std::vector<SequenceGroup::Ptr>& requests)
        : m_streamer(std::move(streamer)) {
        if (!m_streamer) {
            return;
        }
        m_request = requests.front();
        const auto& running_sequences = m_request->get_running_sequences();
        OPENVINO_ASSERT(requests.size() == 1 && running_sequences.size() == 1,
                        "Internal error: the omni_streamer constraints were supposed to be validated before add_request");
        // Held by shared_ptr so it stays reachable after the group drops it from the running list.
        m_sequence = running_sequences.front();
        m_prompt_ids = m_request->get_prompt_ids();
    }

    OmniStepForwarder(const OmniStepForwarder&) = delete;
    OmniStepForwarder& operator=(const OmniStepForwarder&) = delete;

    /// @brief A bridge still open here was neither ended nor abandoned by the decode loop, so the
    /// loop left through an exception the loop's own catch did not see (a throwing text streamer,
    /// or the bridge's write()). Abandon it so the reader does not block forever.
    ~OmniStepForwarder() noexcept {
        abandon();
    }

    /// @brief Write whatever the last step released, if anything.
    /// @return What the bridge asked the decode loop to do; RUNNING when there is no bridge.
    StreamingStatus flush() {
        if (!m_streamer) {
            return StreamingStatus::RUNNING;
        }
        return write(std::min(m_request->get_num_streamed_tokens(), m_sequence->get_generated_ids().size()));
    }

    /// @brief Write the generated tokens that were still held back, then close the write end. A
    /// finished sequence has released everything already; a stopped one keeps its held back tokens
    /// in the result, so the talker gets them too. Idempotent.
    void end() {
        if (m_streamer) {
            write(m_sequence->get_generated_ids().size());
            // Released first, so an end() that throws is not followed by abandon() in the destructor.
            std::exchange(m_streamer, nullptr)->end();
        }
    }

    /// @brief Close the write end after the decode loop threw or the request was cancelled, so the
    /// talker can tell the tokens it got are a prefix and stop instead of speaking a half sentence to
    /// its end. @see end.
    void abandon() {
        if (m_streamer) {
            auto streamer = std::exchange(m_streamer, nullptr);
            try {
                streamer->abandon();
            } catch (...) {
            }
        }
    }

private:
    /// @param num_generated How many of the sequence's generated tokens may be on the bridge after
    ///                      this write.
    StreamingStatus write(size_t num_generated) {
        const auto& hidden_states = m_sequence->get_all_intermediate_hidden_states();
        const auto& generated_ids = m_sequence->get_generated_ids();
        const size_t total_tokens = m_prompt_ids.size() + num_generated;
        const size_t new_tokens = total_tokens > m_forwarded_tokens ? total_tokens - m_forwarded_tokens : 0;
        const size_t new_hidden_states = hidden_states.size() - m_forwarded_hidden_states;
        if (new_tokens == 0 && new_hidden_states == 0) {
            return StreamingStatus::RUNNING;
        }

        std::vector<int64_t> step_tokens;
        step_tokens.reserve(new_tokens);
        for (size_t pos = m_forwarded_tokens; pos < m_forwarded_tokens + new_tokens; ++pos) {
            step_tokens.push_back(pos < m_prompt_ids.size() ? m_prompt_ids[pos]
                                                            : generated_ids[pos - m_prompt_ids.size()]);
        }
        std::vector<ov::Tensor> step_hidden_states(hidden_states.begin() + m_forwarded_hidden_states,
                                                   hidden_states.end());
        m_forwarded_tokens += new_tokens;
        m_forwarded_hidden_states = hidden_states.size();

        return m_streamer->write({omni_stream::tokens(step_tokens),
                                  omni_stream::hidden_states(step_hidden_states),
                                  omni_stream::prompt_length(m_prompt_ids.size())});
    }

    std::shared_ptr<OmniStreamerBase> m_streamer;
    SequenceGroup::Ptr m_request;
    Sequence::Ptr m_sequence;
    TokenIds m_prompt_ids;
    /// How far into each stream the writes have gotten. Kept apart because the streams end at
    /// different lengths — see the class comment.
    size_t m_forwarded_tokens = 0;
    size_t m_forwarded_hidden_states = 0;
};

}  // namespace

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
    const std::optional<std::vector<std::unordered_map<std::string, ov::Tensor>>>& lm_extra_inputs_list) {
    PendingOmniStreamerGuard bridge_guard{omni_streamer};
    _reset_cache_usage_statistics();
    ManualTimer generate_timer("generate()");
    generate_timer.start();

    OPENVINO_ASSERT(!has_non_finished_requests(),
                    "Generate cannot be called while ContinuousBatchingPipeline is already in running state. Use "
                    "ContinuousBatchingPipeline::add_request");
    OPENVINO_ASSERT(input_ids.size() == sampling_params.size());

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

    // RAII guard so the flag is restored on every exit path (including exceptions).
    struct HiddenStateExportGuard {
        std::shared_ptr<ModelRunner>& m_runner;
        explicit HiddenStateExportGuard(std::shared_ptr<ModelRunner>& runner) : m_runner(runner) {
            if (m_runner)
                m_runner->enable_hidden_state_export(true);
        }
        ~HiddenStateExportGuard() {
            if (m_runner)
                m_runner->enable_hidden_state_export(false);
        }
        HiddenStateExportGuard(const HiddenStateExportGuard&) = delete;
        HiddenStateExportGuard& operator=(const HiddenStateExportGuard&) = delete;
    };

    // Enable hidden state export only when a request opts in via GenerationConfig::return_omni_outputs
    // (set by OmniPipeline on the audio path).
    const bool collect_hidden_states = std::any_of(sampling_params.begin(), sampling_params.end(),
                                                   [](const GenerationConfig& params) {
                                                       return params.return_omni_outputs;
                                                   });
    std::optional<HiddenStateExportGuard> hidden_state_guard;
    if (collect_hidden_states) {
        hidden_state_guard.emplace(m_model_runner);
    }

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

            generations.push_back(add_request(
                request_id,
                input_ids[request_id],
                sampling_params[request_id],
                has_valid_prompt_ids ? std::make_optional((*prompt_ids)[request_id]) : std::nullopt,
                has_valid_lm_extra_inputs ? std::make_optional((*lm_extra_inputs_list)[request_id]) : std::nullopt));
        }
    } catch (...) {
        for (size_t request_id = 0; request_id < generations.size(); ++request_id) {
            discard_awaiting_request(request_id);
        }
        throw;
    }

    auto all_requests =
        get_awaiting_requests();  // we need to store all requests to get results from them once generation has finished

    GenerationHandle& generation = generations.at(0);

    // Build the bridge forwarder after add_request so the sequence it follows exists.
    OmniStepForwarder omni_forwarder(omni_streamer, all_requests);
    omni_streamer.reset();
    // The last step finishes the request before the bridge sees its tokens, and cancel() cannot undo that.
    bool cancelled_by_omni_streamer = false;

    streamer_ptr->start();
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

            switch (omni_forwarder.flush()) {
            case StreamingStatus::CANCEL:
                generation->cancel();
                cancelled_by_omni_streamer = true;
                break;
            case StreamingStatus::STOP:
                generation->stop();
                break;
            case StreamingStatus::TOOL_CALL_STOP:
                generation->stop(GenerationFinishReason::TOOL_CALL);
                break;
            default:
                break;
            }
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
            // Released before the text streamer is joined, so the talker never waits on user callbacks.
            omni_forwarder.abandon();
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

    // Closed before the text streamer: joining that one waits on user callbacks, which must neither
    // delay the talker's last read nor, by throwing, abandon a finished run. A cancelled response is
    // dropped, so the talker must not voice it to its end.
    if (cancelled_by_omni_streamer || generation->get_status() == GenerationStatus::CANCEL) {
        omni_forwarder.abandon();
    } else {
        omni_forwarder.end();
    }
    // waiting for completion of streaming
    streamer_ptr->end();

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
        result.m_status = request->get_generation_stream()->get_status();

        // Always collect intermediate hidden states when model outputs them.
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
            if (!request->notified_terminal()) {
                _commit_perf_metrics(request);
                if (is_finished) {
                    request->notify_handle_final();
                } else {
                    request->notify_handle_stopped_or_cancelled();
                }
            }

            const std::optional<CacheRetentionConfig> retention = get_retention_on_finish(request);
            for (const auto& sequence : request->get_sequences()) {
                m_scheduler->free_sequence(sequence->get_id(), retention);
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
    for (const std::shared_ptr<ov::genai::SequenceGroup> request : m_requests) {
        for (const auto& sequence : request->get_sequences()) {
            m_scheduler->free_sequence(sequence->get_id());
        }
        m_sampler->clear_request_info(request->get_request_id());
    }
    m_requests.clear();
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
                m_scheduler->abort_sequence(sequence->get_id());
            } catch (...) {
                sequence_released = false;
                released = false;
            }
            if (sequence_released) {
                m_seq_group_id_to_cache_eviction_algo_map.erase(sequence->get_id());
            }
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
    // With offload the fetch worker restores the added requests and then queues them; wait for that. The caller holds
    // no lock the worker needs.
    if (m_prefix_fetch_worker) {
        while (m_prefix_fetch_worker->num_pending() > 0) {
            m_prefix_fetch_worker->wait_for_progress(std::chrono::milliseconds(10));
        }
    }
    std::lock_guard<std::mutex> lock{m_awaiting_requests_mutex};
    _throw_if_failed();
    std::vector<SequenceGroup::Ptr> requests = m_awaiting_requests;
    // The worker queues higher priorities first; callers index the requests by request id, in the order they added them.
    if (m_prefix_fetch_worker) {
        std::stable_sort(requests.begin(), requests.end(), [](const SequenceGroup::Ptr& lhs, const SequenceGroup::Ptr& rhs) {
            return lhs->get_request_id() < rhs->get_request_id();
        });
    }
    return requests;
}
}  // namespace ov::genai

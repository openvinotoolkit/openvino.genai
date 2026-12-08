// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "speculative_decoding/continuous_batching/shared_kv_assistant_hook.hpp"

#include <algorithm>
#include <chrono>
#include <optional>
#include <tuple>

#include "circular_buffer_queue.hpp"
#include "logger.hpp"
#include "lora/helper.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/pass/sdpa_to_paged_attention.hpp"
#include "utils.hpp"
#include "visual_language/embedding_model.hpp"

namespace ov::genai {
namespace {

constexpr const char* KEY_CACHE_PREFIX = "key_cache.";
constexpr const char* VALUE_CACHE_PREFIX = "value_cache.";

bool has_output(const std::shared_ptr<ov::Model>& model, const std::string& name) {
    // outputs() returns a copy, so both iterators must come from one vector.
    const std::vector<ov::Output<ov::Node>> outputs = model->outputs();
    return std::any_of(outputs.begin(), outputs.end(), [&name](const ov::Output<ov::Node>& output) {
        return output.get_names().count(name) > 0;
    });
}

// Only the block count may differ: a cache of another width or precision layout holds another layer type.
bool is_same_cache_layout(const ov::PartialShape& port_shape, const ov::Shape& cache_shape) {
    if (port_shape.rank().is_dynamic() || port_shape.size() != cache_shape.size() || cache_shape.size() != 4) {
        return false;
    }
    for (size_t axis = 1; axis < cache_shape.size(); ++axis) {
        if (!port_shape[axis].compatible(static_cast<int64_t>(cache_shape[axis]))) {
            return false;
        }
    }
    return true;
}

ov::Tensor make_i32_tensor(const std::vector<int32_t>& values) {
    ov::Tensor tensor(ov::element::i32, ov::Shape{values.size()});
    std::copy(values.begin(), values.end(), tensor.data<int32_t>());
    return tensor;
}

// GPU and GPU.0 name one device: compare the plugin names, then the device ids the plugin resolves.
bool is_same_device(const std::string& lhs, const std::string& rhs) {
    if (lhs == rhs) {
        return true;
    }
    // Virtual devices such as MULTI:GPU.0 may not report ov::device::id, so only plain names are resolved.
    const bool is_plain = lhs.find(':') == std::string::npos && rhs.find(':') == std::string::npos;
    if (!is_plain || lhs.substr(0, lhs.find('.')) != rhs.substr(0, rhs.find('.'))) {
        return false;
    }
    const ov::Core& core = utils::singleton_core();
    return core.get_property(lhs, ov::device::id) == core.get_property(rhs, ov::device::id);
}

bool is_stop_token(int64_t token_id, const GenerationConfig& config) {
    return (!config.ignore_eos && token_id == config.eos_token_id) || config.stop_token_ids.count(token_id) > 0;
}

}  // namespace

ContinuousBatchingPipeline::SharedKvAssistantHook::SharedKvAssistantHook(ov::InferRequest assistant, MainAccess main)
    : m_assistant(std::move(assistant)),
      m_main(std::move(main)) {
    OPENVINO_ASSERT(m_main.kv_view && m_main.embed_token,
                    "The shared-KV assistant needs a main K/V view and a main token embedding");
    OPENVINO_ASSERT(!m_main.kv_layers.empty(),
                    "The shared-KV assistant needs a main model with KV cache layers, got 0");
    const ov::CompiledModel compiled = m_assistant.get_compiled_model();
    const ov::PartialShape embeds_shape = compiled.input("inputs_embeds").get_partial_shape();
    const ov::PartialShape hidden_shape = compiled.output("last_hidden_state").get_partial_shape();
    OPENVINO_ASSERT(embeds_shape.rank().is_static() && embeds_shape.size() == 2 && embeds_shape[1].is_static(),
                    "The shared-KV assistant needs inputs_embeds [tokens, embedding + hidden] with a static width, got ",
                    embeds_shape);
    OPENVINO_ASSERT(hidden_shape.rank().is_static() && hidden_shape.size() > 0 &&
                        hidden_shape[hidden_shape.size() - 1].is_static(),
                    "The shared-KV assistant needs last_hidden_state with a static width, got ",
                    hidden_shape);
    const size_t embeds_width = static_cast<size_t>(embeds_shape[1].get_length());
    m_hidden_size = static_cast<size_t>(hidden_shape[hidden_shape.size() - 1].get_length());
    OPENVINO_ASSERT(embeds_width > m_hidden_size,
                    "The shared-KV assistant inputs_embeds width ",
                    embeds_width,
                    " leaves no room for a token embedding next to the hidden row of width ",
                    m_hidden_size);
    m_embedding_size = embeds_width - m_hidden_size;

    for (const ov::Output<const ov::Node>& input : compiled.inputs()) {
        for (const std::string& name : input.get_names()) {
            if (name.rfind(KEY_CACHE_PREFIX, 0) != 0) {
                continue;
            }
            const std::string value_port = VALUE_CACHE_PREFIX + name.substr(std::string(KEY_CACHE_PREFIX).size());
            // input() throws when the pair is incomplete.
            compiled.input(value_port);
            m_bindings.push_back({name, value_port, 0});
        }
    }
    OPENVINO_ASSERT(!m_bindings.empty(),
                    "The shared-KV assistant has no key_cache inputs; convert it to paged attention as a draft model");
    match_source_layers();
    m_assistant.set_tensor("subsequence_begins", make_i32_tensor({0, 1}));
}

std::shared_ptr<ContinuousBatchingPipeline::SharedKvAssistantHook>
ContinuousBatchingPipeline::SharedKvAssistantHook::create(ContinuousBatchingImpl& main,
                                                          const ModelDesc& main_desc,
                                                          const ModelDesc& assistant_desc) {
    OPENVINO_ASSERT(assistant_desc.model, "The shared-KV assistant model must not be null");
    const EmbeddingsModel::Ptr embedding = main.get_embedding_model();
    OPENVINO_ASSERT(embedding,
                    "The shared-KV assistant embeds tokens with the main text embeddings model, but the main "
                    "pipeline has no inputs embedder");

    // The conversion is in place, and the caller may hold the same model.
    const std::shared_ptr<ov::Model> assistant_model = assistant_desc.model->clone();
    ov::pass::Manager manager;
    // The last argument makes a draft model: it reads the main caches and never writes them.
    manager.register_pass<ov::pass::SDPAToPagedAttention>(false, false, true, false, false, false, false, true);
    manager.run_passes(assistant_model);
    // The conversion flattens inputs_embeds to [?, ?]; restore the static width the exported model declares.
    const ov::PartialShape exported_embeds_shape = assistant_desc.model->input("inputs_embeds").get_partial_shape();
    OPENVINO_ASSERT(exported_embeds_shape.rank().is_static() && exported_embeds_shape.size() == 3,
                    "The shared-KV assistant needs inputs_embeds [batch, tokens, width], got ",
                    exported_embeds_shape);
    const auto embeds =
        ov::as_type_ptr<ov::op::v0::Parameter>(assistant_model->input("inputs_embeds").get_node_shared_ptr());
    OPENVINO_ASSERT(embeds,
                    "The shared-KV assistant inputs_embeds is not a Parameter after paged attention conversion");
    ov::PartialShape converted_embeds_shape = embeds->get_output_partial_shape(0);
    OPENVINO_ASSERT(converted_embeds_shape.rank().is_static() && converted_embeds_shape.size() == 2,
                    "The shared-KV assistant needs inputs_embeds [tokens, width] after paged attention conversion, "
                    "got ",
                    converted_embeds_shape);
    converted_embeds_shape[1] = exported_embeds_shape[2];
    embeds->set_partial_shape(converted_embeds_shape);
    assistant_model->validate_nodes_and_infer_types();
    const std::string device = assistant_desc.device.empty() ? main_desc.device : assistant_desc.device;
    // Resolved as the main language model's properties, so KV_CACHE_PRECISION matches, without GenAI-only keys.
    const ov::AnyMap model_properties =
        utils::get_model_properties(assistant_desc.properties.empty() ? main_desc.properties : assistant_desc.properties,
                                    "language_model",
                                    device);
    std::optional<AdapterConfig> adapters;
    auto properties = extract_adapters_from_properties(model_properties, &adapters);
    // Adapters inherited from the main properties belong to the main model, which applies them itself.
    OPENVINO_ASSERT(assistant_desc.properties.empty() || !adapters,
                    "The shared-KV assistant does not support LoRA adapters, got ",
                    adapters ? adapters->get_adapters().size() : 0,
                    " adapters in the assistant properties");
    if (properties->count("sampler_num_threads") > 0) {
        properties.fork().erase("sampler_num_threads");
    }
    ov::InferRequest assistant =
        utils::singleton_core().compile_model(assistant_model, device, *properties).create_infer_request();

    // The main pipeline converted main_desc.model in place, so its inputs are the paged caches.
    size_t num_kv_layers = 0;
    for (const ov::Output<ov::Node>& input : main_desc.model->inputs()) {
        const auto& names = input.get_names();
        num_kv_layers += std::any_of(names.begin(), names.end(), [](const std::string& name) {
            return name.rfind(KEY_CACHE_PREFIX, 0) == 0;
        });
    }

    MainAccess access;
    // Empty copies, so the hook keeps no cache buffer alive after a reallocation.
    const auto cache_layout = [&main](const std::string& name) {
        const ov::Tensor cache = main.get_tensor_by_name(name);
        ov::Shape shape = cache.get_shape();
        shape.at(0) = 0;
        return ov::Tensor(cache.get_element_type(), shape);
    };
    for (size_t layer_id = 0; layer_id < num_kv_layers; ++layer_id) {
        const std::string suffix = std::to_string(layer_id);
        access.kv_layers.push_back(
            {layer_id, cache_layout(KEY_CACHE_PREFIX + suffix), cache_layout(VALUE_CACHE_PREFIX + suffix)});
    }
    ContinuousBatchingImpl* main_pipeline = &main;
    access.kv_view = [main_pipeline](uint64_t request_id, const std::vector<size_t>& layer_ids) {
        return main_pipeline->get_paged_kv_view(request_id, layer_ids);
    };
    access.embed_token = [embedding](int64_t token_id) {
        CircularBufferQueueElementGuard<EmbeddingsRequest> guard(embedding->get_request_queue().get());
        ov::Tensor input_ids(ov::element::i64, ov::Shape{1, 1});
        input_ids.data<int64_t>()[0] = token_id;
        const ov::Tensor embeds = embedding->infer(guard.get(), input_ids);
        // The output belongs to the pooled request, which the guard hands back.
        ov::Tensor owned(embeds.get_element_type(), embeds.get_shape());
        embeds.copy_to(owned);
        return owned;
    };
    access.max_num_batched_tokens = main_desc.scheduler_config.max_num_batched_tokens;
    GENAI_INFO("Shared-KV assistant compiled on %s over %zu main KV cache layers", device.c_str(), num_kv_layers);
    return std::make_shared<SharedKvAssistantHook>(std::move(assistant), std::move(access));
}

void ContinuousBatchingPipeline::SharedKvAssistantHook::validate_pipeline(const SchedulerConfig& main_scheduler_config,
                                                                          const std::string& main_device,
                                                                          const std::string& assistant_device) {
    // The view needs one block table for all layers and blocks that no cache restore shares with other requests.
    OPENVINO_ASSERT(!main_scheduler_config.enable_prefix_caching,
                    "The shared-KV assistant does not support prefix caching, got enable_prefix_caching=true");
    OPENVINO_ASSERT(!main_scheduler_config.use_cache_eviction,
                    "The shared-KV assistant does not support cache eviction, got use_cache_eviction=true");
    OPENVINO_ASSERT(assistant_device.empty() || is_same_device(assistant_device, main_device),
                    "The shared-KV assistant reads the main KV cache in place, so it must run on the main device ",
                    main_device,
                    ", got ",
                    assistant_device);
}

void ContinuousBatchingPipeline::SharedKvAssistantHook::expose_hidden_state_output(
    const std::shared_ptr<ov::Model>& main_model) {
    if (has_output(main_model, "last_hidden_state") || has_output(main_model, "hidden_states")) {
        return;
    }
    for (ov::Output<ov::Node> output : main_model->outputs()) {
        if (output.get_names().count("mtp_last_hidden_state") > 0) {
            output.add_names({"last_hidden_state"});
            return;
        }
    }
    // Without mtp_last_hidden_state, export the activation input of the lm_head, which is the final-norm row.
    // find_llm_matmul falls back to output(0) for a model without logits, so require the name first.
    OPENVINO_ASSERT(has_output(main_model, "logits"),
                    "The main model has no hidden-state output and no logits output to find the lm_head input from");
    const std::shared_ptr<ov::Node> lm_head = std::get<0>(utils::find_llm_matmul(main_model));
    OPENVINO_ASSERT(lm_head, "Cannot find the lm_head MatMul above the logits output");
    ov::Output<ov::Node> hidden = lm_head->input_value(0);
    hidden.add_names({"last_hidden_state"});
    main_model->add_results({std::make_shared<ov::op::v0::Result>(hidden)});
}

void ContinuousBatchingPipeline::SharedKvAssistantHook::validate_request(const GenerationConfig& config) const {
    OPENVINO_ASSERT(config.is_greedy_decoding(),
                    "The shared-KV assistant drafts for greedy decoding only, got do_sample=",
                    config.do_sample,
                    ", num_beams=",
                    config.num_beams);
    OPENVINO_ASSERT(config.num_return_sequences == 1,
                    "The shared-KV assistant drafts for one sequence per request, got num_return_sequences=",
                    config.num_return_sequences);
    const size_t num_assistant_tokens = config.num_assistant_tokens.value_or(0);
    OPENVINO_ASSERT(num_assistant_tokens > 0,
                    "The shared-KV assistant needs num_assistant_tokens > 0, got ",
                    num_assistant_tokens,
                    " with assistant_confidence_threshold=",
                    config.assistant_confidence_threshold);
    // The last token and its candidates run in one forward.
    OPENVINO_ASSERT(m_main.max_num_batched_tokens > num_assistant_tokens,
                    "The shared-KV assistant needs max_num_batched_tokens > num_assistant_tokens, got ",
                    m_main.max_num_batched_tokens,
                    " and ",
                    num_assistant_tokens);
}

bool ContinuousBatchingPipeline::SharedKvAssistantHook::needs_hidden_states() const {
    return true;
}

void ContinuousBatchingPipeline::SharedKvAssistantHook::on_request_removed(uint64_t request_id, GenerationStatus) {
    m_hidden_rows.erase(request_id);
    m_step_counter.forget(request_id);
    m_metrics.finish_request(static_cast<int64_t>(request_id));
}

void ContinuousBatchingPipeline::SharedKvAssistantHook::on_pipeline_failed(std::exception_ptr) noexcept {
    m_hidden_rows.clear();
    m_step_counter.clear();
}

void ContinuousBatchingPipeline::SharedKvAssistantHook::on_step_result(const SequenceGroup::Ptr& request,
                                                                       const SpeculationStepResult& result) {
    const uint64_t request_id = request->get_request_id();
    m_step_counter.record(request, result.window, m_perf_metrics, m_metrics);
    m_hidden_rows.erase(request_id);
    const std::vector<Sequence::Ptr> running = request->get_running_sequences();
    // A prefill chunk that sampled nothing has no row to draft from.
    if (running.size() != 1 || result.sequences.size() != 1 || running[0]->get_generated_len() == 0) {
        return;
    }
    const ov::Tensor& rows = result.sequences[0].hidden_states;
    if (!rows || rows.get_size() == 0) {
        return;
    }
    // The last token came from the row of the token before it; after a window that is row num_accepted.
    const size_t position = request->get_prompt_len() + running[0]->get_generated_len() - 2;
    const size_t first_position = result.sequences[0].hidden_states_first_position;
    const size_t num_rows = rows.get_shape().at(0);
    const bool has_row = position >= first_position && position - first_position < num_rows;
    // A recompute chunk after preemption, or a chunk cut before a pending window, samples nothing.
    if (!has_row && result.window.num_candidates == 0) {
        return;
    }
    OPENVINO_ASSERT(has_row,
                    "Request ",
                    request_id,
                    " needs the main hidden row of position ",
                    position,
                    ", but the main model exported ",
                    num_rows,
                    " rows from position ",
                    first_position);
    OPENVINO_ASSERT(rows.get_element_type() == ov::element::f32,
                    "The shared-KV assistant needs f32 main hidden rows, got ",
                    rows.get_element_type());
    OPENVINO_ASSERT(rows.get_size() / num_rows == m_hidden_size,
                    "The main hidden rows have width ",
                    rows.get_size() / num_rows,
                    ", but the assistant takes ",
                    m_hidden_size);
    const float* row = rows.data<const float>() + (position - first_position) * m_hidden_size;
    m_hidden_rows[request_id].assign(row, row + m_hidden_size);
}

void ContinuousBatchingPipeline::SharedKvAssistantHook::prepare_proposals(const std::vector<SequenceGroup::Ptr>&) {
    m_step_entry_open = false;
}

SpeculationProposal ContinuousBatchingPipeline::SharedKvAssistantHook::propose_candidates(
    const SequenceGroup::Ptr& request,
    const Sequence::Ptr& sequence,
    size_t max_candidates) {
    const uint64_t request_id = request->get_request_id();
    const auto hidden_row = m_hidden_rows.find(request_id);
    // The view throws for a preempted request, and only a step result gives the row to draft from.
    if (hidden_row == m_hidden_rows.end() || request->is_waiting() || request->get_running_sequences().size() != 1) {
        return {};
    }
    const auto start = std::chrono::steady_clock::now();
    const PagedKvView view = m_main.kv_view(request_id, m_source_layers);
    const size_t cur_len = request->get_prompt_len() + sequence->get_generated_len();
    // The last token has no K/V yet, so the assistant reads cur_len - 1 entries at a position held for the round.
    const size_t position = cur_len - 1;
    OPENVINO_ASSERT(view.past_len == position,
                    "Request ",
                    request_id,
                    " has ",
                    cur_len,
                    " tokens, so the assistant reads ",
                    position,
                    " K/V entries, but the main model wrote ",
                    view.past_len);
    bind_caches(view);
    ov::Tensor position_ids(ov::element::i64, ov::Shape{1});
    position_ids.data<int64_t>()[0] = static_cast<int64_t>(position);
    m_assistant.set_tensor("position_ids", position_ids);
    m_assistant.set_tensor("past_lens", make_i32_tensor({static_cast<int32_t>(position)}));
    m_assistant.set_tensor("block_indices", make_i32_tensor(view.block_indices));
    m_assistant.set_tensor("block_indices_begins",
                           make_i32_tensor({0, static_cast<int32_t>(view.block_indices.size())}));
    ov::Tensor max_context_len(ov::element::i32, ov::Shape{});
    max_context_len.data<int32_t>()[0] = static_cast<int32_t>(position);
    m_assistant.set_tensor("max_context_len", max_context_len);

    const GenerationConfig& config = request->get_sampling_parameters();
    std::vector<float> hidden = hidden_row->second;
    int64_t token_id = sequence->get_generated_ids().back();
    SpeculationProposal proposal;
    while (proposal.tokens.size() < max_candidates) {
        token_id = infer_step(token_id, hidden);
        proposal.tokens.push_back(token_id);
        if (is_stop_token(token_id, config)) {
            break;
        }
    }

    const float duration = PerfMetrics::get_microsec(std::chrono::steady_clock::now() - start);
    m_draft_microseconds += duration;
    m_metrics.draft_duration += duration / 1e6;
    m_metrics.update_draft_generated_len(static_cast<int64_t>(request_id), proposal.tokens.size());
    // One draft_step_metrics entry per main step, as a batched draft forward records.
    RawPerfMetrics& draft_step_metrics = m_perf_metrics.draft_step_metrics.raw_metrics;
    if (m_step_entry_open) {
        draft_step_metrics.m_durations.back() += MicroSeconds(duration);
        draft_step_metrics.m_batch_sizes.back() += proposal.tokens.size();
    } else {
        draft_step_metrics.m_durations.emplace_back(duration);
        draft_step_metrics.m_batch_sizes.push_back(proposal.tokens.size());
        m_step_entry_open = true;
    }
    draft_step_metrics.m_inference_durations[0] += MicroSeconds(duration);
    return proposal;
}

void ContinuousBatchingPipeline::SharedKvAssistantHook::match_source_layers() {
    const ov::CompiledModel compiled = m_assistant.get_compiled_model();
    std::vector<size_t> source_layers;
    for (CacheBinding& binding : m_bindings) {
        const ov::PartialShape key_shape = compiled.input(binding.key_port).get_partial_shape();
        const ov::PartialShape value_shape = compiled.input(binding.value_port).get_partial_shape();
        // The assistant attends to the last main layer of each attention type, and the cache width tells the types
        // apart.
        std::optional<size_t> source_index;
        for (size_t index = m_main.kv_layers.size(); index-- > 0;) {
            const PagedKvLayer& layer = m_main.kv_layers[index];
            if (is_same_cache_layout(key_shape, layer.key_cache.get_shape()) &&
                is_same_cache_layout(value_shape, layer.value_cache.get_shape())) {
                source_index = index;
                break;
            }
        }
        OPENVINO_ASSERT(source_index.has_value(),
                        "No main KV cache layer has the layout of assistant port ",
                        binding.key_port,
                        " ",
                        key_shape,
                        " / ",
                        value_shape);
        const PagedKvLayer& layer = m_main.kv_layers[*source_index];
        const ov::element::Type key_type = compiled.input(binding.key_port).get_element_type();
        const ov::element::Type value_type = compiled.input(binding.value_port).get_element_type();
        OPENVINO_ASSERT(layer.key_cache.get_element_type() == key_type &&
                            layer.value_cache.get_element_type() == value_type,
                        "The assistant ports ",
                        binding.key_port,
                        " / ",
                        binding.value_port,
                        " hold ",
                        key_type,
                        " / ",
                        value_type,
                        ", but main KV layer ",
                        layer.layer_id,
                        " holds ",
                        layer.key_cache.get_element_type(),
                        " / ",
                        layer.value_cache.get_element_type(),
                        "; compile both models with the same KV_CACHE_PRECISION");
        binding.view_index = source_layers.size();
        source_layers.push_back(layer.layer_id);
        GENAI_DEBUG("Shared-KV assistant port %s reads main KV layer %zu", binding.key_port.c_str(), layer.layer_id);
    }
    m_source_layers = std::move(source_layers);
}

void ContinuousBatchingPipeline::SharedKvAssistantHook::bind_caches(const PagedKvView& view) {
    for (const CacheBinding& binding : m_bindings) {
        const PagedKvLayer& layer = view.layers.at(binding.view_index);
        m_assistant.set_tensor(binding.key_port, layer.key_cache);
        m_assistant.set_tensor(binding.value_port, layer.value_cache);
    }
}

int64_t ContinuousBatchingPipeline::SharedKvAssistantHook::infer_step(int64_t token_id, std::vector<float>& hidden_row) {
    const ov::Tensor embedding = m_main.embed_token(token_id);
    OPENVINO_ASSERT(embedding.get_element_type() == ov::element::f32 && embedding.get_size() == m_embedding_size,
                    "The main embedding of token ",
                    token_id,
                    " is ",
                    embedding.get_element_type(),
                    " ",
                    embedding.get_shape(),
                    ", but the assistant takes f32 rows of ",
                    m_embedding_size);
    ov::Tensor inputs_embeds(ov::element::f32, ov::Shape{1, m_embedding_size + m_hidden_size});
    float* destination = inputs_embeds.data<float>();
    std::copy_n(embedding.data<const float>(), m_embedding_size, destination);
    std::copy(hidden_row.begin(), hidden_row.end(), destination + m_embedding_size);
    m_assistant.set_tensor("inputs_embeds", inputs_embeds);

    const auto start = std::chrono::steady_clock::now();
    m_assistant.infer();
    const float duration = PerfMetrics::get_microsec(std::chrono::steady_clock::now() - start);
    RawPerfMetrics& draft_model_metrics = m_perf_metrics.draft_model_metrics.raw_metrics;
    draft_model_metrics.m_durations.emplace_back(duration);
    draft_model_metrics.m_inference_durations[0] += MicroSeconds(duration);
    draft_model_metrics.m_batch_sizes.push_back(1);

    const ov::Tensor logits = m_assistant.get_tensor("logits");
    OPENVINO_ASSERT(logits.get_element_type() == ov::element::f32 && logits.get_shape().size() > 0,
                    "The shared-KV assistant needs f32 logits, got ",
                    logits.get_element_type(),
                    " ",
                    logits.get_shape());
    const size_t vocab_size = logits.get_shape().back();
    const float* last_row = logits.data<const float>() + logits.get_size() - vocab_size;
    const auto next_token = static_cast<int64_t>(std::max_element(last_row, last_row + vocab_size) - last_row);

    // The assistant feeds its own hidden state to its next step.
    const ov::Tensor next_hidden = m_assistant.get_tensor("last_hidden_state");
    OPENVINO_ASSERT(next_hidden.get_element_type() == ov::element::f32 && next_hidden.get_size() == m_hidden_size,
                    "The shared-KV assistant last_hidden_state is ",
                    next_hidden.get_element_type(),
                    " ",
                    next_hidden.get_shape(),
                    ", expected f32 of ",
                    m_hidden_size);
    std::copy_n(next_hidden.data<const float>(), m_hidden_size, hidden_row.begin());
    return next_token;
}

SDPerModelsPerfMetrics ContinuousBatchingPipeline::SharedKvAssistantHook::perf_metrics() const {
    return m_perf_metrics;
}

SpeculativeDecodingMetrics ContinuousBatchingPipeline::SharedKvAssistantHook::get_metrics() const {
    return m_metrics;
}

void ContinuousBatchingPipeline::SharedKvAssistantHook::reset_perf_metrics() {
    m_perf_metrics = SDPerModelsPerfMetrics();
    m_metrics.drop_finished_requests();
}

void ContinuousBatchingPipeline::SharedKvAssistantHook::drop_finished_requests() {
    m_metrics.drop_finished_requests();
}

double ContinuousBatchingPipeline::SharedKvAssistantHook::draft_microseconds() const {
    return m_draft_microseconds;
}

size_t ContinuousBatchingPipeline::SharedKvAssistantHook::generated_tokens() const {
    return m_step_counter.generated_tokens();
}

}  // namespace ov::genai

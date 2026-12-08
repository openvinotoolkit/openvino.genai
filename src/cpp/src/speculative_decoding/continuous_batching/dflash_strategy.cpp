// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "dflash_strategy.hpp"

#include <algorithm>
#include <chrono>
#include <limits>
#include <string>
#include <vector>

#include "sequence_group.hpp"
#include "speculative_decoding/continuous_batching/dflash_candidate_selector.hpp"
#include "speculative_decoding/continuous_batching/dflash_draft_pipeline.hpp"
#include "utils.hpp"
#include "visual_language/inputs_embedder.hpp"

namespace ov::genai {

namespace {

bool model_has_output(const std::shared_ptr<ov::Model>& model, const std::string& name) {
    const auto outputs = model->outputs();
    return std::find_if(outputs.begin(), outputs.end(), [&](const ov::Output<ov::Node>& port) {
        return port.get_names().count(name) != 0;
    }) != outputs.end();
}

void validate_target_has_no_unmanaged_state(const std::shared_ptr<ov::Model>& model) {
    OPENVINO_ASSERT(model, "DFlash target model cannot be null.");
    std::vector<std::string> unmanaged_state_ops;
    for (const auto& op : model->get_ordered_ops()) {
        const std::string type_name = op->get_type_name();
        if (type_name == "ReadValue" || type_name == "Assign") {
            unmanaged_state_ops.push_back(op->get_friendly_name());
        }
    }
    OPENVINO_ASSERT(unmanaged_state_ops.empty(),
                    "DFlash CB/PA target model contains unmanaged state op(s) after paging conversion. ",
                    "First unmanaged op: ", unmanaged_state_ops.empty() ? std::string{} : unmanaged_state_ops.front(),
                    ". Convert KV, conv, and GatedDeltaNet state to managed paging before enabling DFlash.");
}

// The target decodes a request alone with num_assistant_tokens == 0, and an echo-only request
// (max_new_tokens == 0) generates nothing to draft.
bool has_draft_request(const GenerationConfig& config) {
    return config.num_assistant_tokens.value_or(0) > 0 && config.max_new_tokens > 0;
}

}  // namespace

ContinuousBatchingPipeline::DFlashDecodingImpl::DFlashDecodingImpl(
    const ov::genai::ModelDesc& main_model_desc,
    const ov::genai::ModelDesc& draft_model_desc,
    const ov::genai::utils::dflash::DFlashRTInfo& rt_info)
    : DFlashDecodingImpl(create_pipelines(main_model_desc, draft_model_desc, rt_info)) {
    m_tokenizer = main_model_desc.tokenizer;
    m_generation_config = main_model_desc.generation_config;
    if (main_model_desc.inputs_embedder) {
        m_inputs_embedder = main_model_desc.inputs_embedder;
        m_model_input_type = ModelInputType::EMBEDDINGS;
        m_embeddings_registry = std::make_shared<EmbeddingsRegistry>();
    }
}

ContinuousBatchingPipeline::DFlashDecodingImpl::DFlashDecodingImpl(DFlashPipelines pipelines)
    : DFlashDecodingImpl(std::move(pipelines.main), std::move(pipelines.draft)) {
    m_target_has_linear_attention = pipelines.target_has_linear_attention;
}

ContinuousBatchingPipeline::DFlashDecodingImpl::DFlashDecodingImpl(
    std::shared_ptr<ContinuousBatchingImpl> main,
    std::shared_ptr<ContinuousBatchingForDFlashDecodingImpl> draft)
    // Runs under the main's awaiting lock, so it touches only the passed main request and the draft.
    : SpeculativeDecodingImpl({std::move(main), draft},
                              DraftPipelineHook::Callbacks{[draft](const SequenceGroup::Ptr& request) {
                                  const size_t main_prefix = request->get_num_processed_tokens();
                                  if (!draft->is_prefix_caching_enabled()) {
                                      return main_prefix;
                                  }
                                  // The draft needs target rows from its restored length on, so the main rewinds to
                                  // the draft's prefix. A linear-attention main may restore below it; the draft KV
                                  // stays valid then, as after a preemption.
                                  const size_t prefix =
                                      draft->restore_awaiting_prefix(request->get_request_id(), main_prefix);
                                  request->set_num_prefix_cache_hit_tokens(prefix);
                                  return prefix;
                              }},
                              true) {}

ContinuousBatchingPipeline::DFlashDecodingImpl::DFlashPipelines
ContinuousBatchingPipeline::DFlashDecodingImpl::create_pipelines(const ov::genai::ModelDesc& main_model_desc,
                                                                 const ov::genai::ModelDesc& draft_model_desc,
                                                                 ov::genai::utils::dflash::DFlashRTInfo rt_info) {
    OPENVINO_ASSERT(rt_info.dflash_mode, "DFlash continuous batching requires dflash_mode=true.");
    OPENVINO_ASSERT(!rt_info.target_layer_ids.empty(), "DFlash target_layer_ids cannot be empty.");
    auto main_model = main_model_desc.model;
    auto draft_model = draft_model_desc.model;
    OPENVINO_ASSERT(main_model && draft_model, "DFlash requires both target and draft models.");
    // Read before init_speculative_models() converts the target's states to paged inputs.
    const bool target_has_linear_attention = utils::has_linear_attention_states(main_model);
    OPENVINO_ASSERT(utils::has_input(draft_model, "token_type_ids"),
                    "DFlash draft model has no 'token_type_ids' input. It was exported for the removed stateful "
                    "DFlash draft runner; re-export the draft with the current optimum-intel.");
    // TODO: support cache eviction. The draft runs with an unlimited max_num_batched_tokens, which sizes the cache
    // rotation table, and the draft windows were not validated with evicted draft KV.
    OPENVINO_ASSERT(!main_model_desc.scheduler_config.use_cache_eviction &&
                        !draft_model_desc.scheduler_config.use_cache_eviction,
                    "DFlash speculative decoding does not support cache eviction.");
    const std::string draft_device = draft_model_desc.device.empty() ? main_model_desc.device : draft_model_desc.device;
    const bool draft_inherits_target_properties = draft_model_desc.properties.empty();
    // PagedAttention is the only DFlash draft backend.
    auto [draft_properties, draft_attention_backend] = utils::extract_attention_backend(
        draft_inherits_target_properties ? main_model_desc.properties : draft_model_desc.properties);
    if (draft_inherits_target_properties) {
        // The target's model path keys its model cache in place of its weights, so drafts or Markov heads that differ
        // only in their weights would share a cached blob.
        draft_properties.erase(ov::cache_model_path.name());
    }
    OPENVINO_ASSERT(draft_attention_backend == PA_BACKEND,
                    "DFlash drafts run on PagedAttention only; the draft ATTENTION_BACKEND must be '",
                    PA_BACKEND,
                    "', got '",
                    draft_attention_backend,
                    "'.");
    const std::shared_ptr<InputsEmbedder>& inputs_embedder = main_model_desc.inputs_embedder;

    // Detect each draft capability independently from its I/O signature (no RT-info markers) and
    // apply only the missing transform(s); a well-formed draft has exactly one input/output per pair.
    const bool needs_embedding_attach = utils::has_input(draft_model, "inputs_embeds");
    const bool needs_lm_head_graft = model_has_output(draft_model, "last_hidden_state");
    OPENVINO_ASSERT(needs_embedding_attach != utils::has_input(draft_model, "input_ids"),
                    "DFlash draft model must have exactly one of 'inputs_embeds' or 'input_ids' input.");
    OPENVINO_ASSERT(needs_lm_head_graft != model_has_output(draft_model, "logits"),
                    "DFlash draft model must have exactly one of 'last_hidden_state' or 'logits' output.");

    // Resolve authoritative metadata before mutating either model so a malformed target leaves the draft reusable.
    auto retained_hidden_state_locators =
        utils::dflash::resolve_target_hidden_state_locators(main_model, rt_info.target_layer_ids);

    // The VLM draft keeps its external inputs_embeds; the LLM draft gets the target embedding grafted in.
    if (inputs_embedder) {
        OPENVINO_ASSERT(needs_embedding_attach, "DFlash VLM draft model must be inputs_embeds-native.");
        utils::dflash::scale_draft_inputs_embeds(draft_model, rt_info.input_embedding_scale);
    } else if (needs_embedding_attach) {
        utils::dflash::attach_target_embedding_to_draft(main_model, draft_model, rt_info.input_embedding_scale);
    }
    // A gated Markov head scores the candidates from the draft hidden states as well as from its logits.
    const bool markov_head_reads_hidden_states =
        rt_info.markov_head_computation && utils::has_input(rt_info.markov_head_computation, "draft_hidden_states");
    if (needs_lm_head_graft) {
        utils::dflash::attach_target_lm_head_to_draft(main_model, draft_model, markov_head_reads_hidden_states);
    }
    OPENVINO_ASSERT(!markov_head_reads_hidden_states || model_has_output(draft_model, "last_hidden_state"),
                    "A DFlash draft with a gated Markov head must expose 'last_hidden_state'.");

    auto [main_scheduler_config, draft_scheduler_config] = init_speculative_models(main_model_desc, draft_model_desc);
    OPENVINO_ASSERT(main_scheduler_config.enable_prefix_caching == draft_scheduler_config.enable_prefix_caching,
                    "DFlash main and draft pipelines must use the same enable_prefix_caching setting.");
    // The draft candidates are read at fixed rows of the gathered logits.
    OPENVINO_ASSERT(utils::has_input(draft_model, "sampled_tokens_indices"),
                    "DFlash draft model has no 'sampled_tokens_indices' input, so its candidate logits cannot be gathered.");
    if (markov_head_reads_hidden_states) {
        utils::dflash::gather_last_hidden_state_with_logits(draft_model);
    }
    validate_target_has_no_unmanaged_state(main_model);
    utils::dflash::expose_target_hidden_states(main_model, retained_hidden_state_locators, rt_info.target_layer_ids);
    utils::dflash::move_fc_from_draft_to_main(draft_model, main_model);

    // The budget never limits a draft window, so the scheduler never splits a bidirectional block. A draft
    // step is still bounded by the target's previous step plus one block per request.
    draft_scheduler_config.num_linear_attention_blocks = 0;
    draft_scheduler_config.max_num_batched_tokens = std::numeric_limits<size_t>::max();

    const Tokenizer& tokenizer = main_model_desc.tokenizer;
    const GenerationConfig& generation_config = main_model_desc.generation_config;
    auto candidate_selector = std::make_shared<dflash_cb::CandidateSelector>(rt_info, draft_device, draft_properties);
    rt_info.markov_head_computation.reset();
    utils::dflash::apply_dflash_gpu_compile_properties(rt_info,
                                                       draft_device,
                                                       draft_inherits_target_properties,
                                                       draft_properties);

    std::shared_ptr<ContinuousBatchingImpl> main;
    std::shared_ptr<ContinuousBatchingForDFlashDecodingImpl> draft;
    if (inputs_embedder) {
        main = std::make_shared<ContinuousBatchingImpl>(main_model,
                                                        inputs_embedder,
                                                        tokenizer,
                                                        main_scheduler_config,
                                                        main_model_desc.device,
                                                        main_model_desc.properties,
                                                        generation_config,
                                                        true);
        draft = std::make_shared<ContinuousBatchingForDFlashDecodingImpl>(draft_model,
                                                                          inputs_embedder,
                                                                          tokenizer,
                                                                          generation_config,
                                                                          draft_scheduler_config,
                                                                          draft_device,
                                                                          draft_properties,
                                                                          rt_info.mask_token_id,
                                                                          rt_info.candidate_position_offset,
                                                                          candidate_selector);
    } else {
        main = std::make_shared<ContinuousBatchingImpl>(main_model,
                                                        tokenizer,
                                                        main_scheduler_config,
                                                        main_model_desc.device,
                                                        main_model_desc.properties,
                                                        generation_config,
                                                        true);
        draft = std::make_shared<ContinuousBatchingForDFlashDecodingImpl>(draft_model,
                                                                          tokenizer,
                                                                          generation_config,
                                                                          draft_scheduler_config,
                                                                          draft_device,
                                                                          draft_properties,
                                                                          rt_info.mask_token_id,
                                                                          rt_info.candidate_position_offset,
                                                                          candidate_selector);
    }
    return {std::move(main), std::move(draft), target_has_linear_attention};
}

void ContinuousBatchingPipeline::DFlashDecodingImpl::validate_request_config(const GenerationConfig& config) const {
    OPENVINO_ASSERT(config.is_greedy_decoding() || config.is_multinomial(),
                    "DFlash supports greedy and multinomial decoding only.");
    OPENVINO_ASSERT(config.num_return_sequences == 1,
                    "DFlash supports one sequence per request; num_return_sequences must be 1, got ",
                    config.num_return_sequences,
                    ".");
    OPENVINO_ASSERT(!config.adapters.has_value(),
                    "DFlash does not support adapters until target and draft adapter parity is validated.");
    OPENVINO_ASSERT(config.assistant_confidence_threshold == 0.f,
                    "DFlash supports num_assistant_tokens only; assistant_confidence_threshold must be 0.f.");
    OPENVINO_ASSERT(config.max_ngram_size == 0, "DFlash does not support prompt lookup decoding; max_ngram_size must be 0.");
    OPENVINO_ASSERT(!config.return_omni_outputs, "DFlash does not support Omni intermediate outputs.");
}

GenerationConfig ContinuousBatchingPipeline::DFlashDecodingImpl::make_draft_generation_config(
    const GenerationConfig& config) {
    // The target decides when to stop and what to return; the draft only proposes candidates, drawn independently
    // of the target's draws. ignore_eos disables the stop tokens; they stay because validate() requires
    // eos_token_id among them.
    GenerationConfig draft_config = make_draft_sampling_params(config);
    draft_config.include_stop_str_in_output = false;
    draft_config.structured_output_config.reset();
    draft_config.parsers.clear();
    draft_config.echo = false;
    draft_config.logprobs = 0;
    if (draft_config.max_new_tokens == SIZE_MAX && draft_config.max_length == SIZE_MAX) {
        // ignore_eos requires a finite generation limit.
        draft_config.max_new_tokens = SIZE_MAX - 1;
    }
    return draft_config;
}

GenerationHandle ContinuousBatchingPipeline::DFlashDecodingImpl::add_request(
    uint64_t request_id,
    const ov::Tensor& input_ids,
    const ov::genai::GenerationConfig& sampling_params,
    std::optional<ov::Tensor> prompt_ids,
    std::optional<std::unordered_map<std::string, ov::Tensor>> lm_extra_inputs) {
    std::lock_guard<std::mutex> lock(m_step_mutex);
    validate_request_config(sampling_params);
    const auto input_shape = input_ids.get_shape();
    if (m_model_input_type == ModelInputType::EMBEDDINGS) {
        OPENVINO_ASSERT(input_ids.get_element_type() == ov::element::f32 && input_shape.size() == 3 &&
                            input_shape[0] == 1 && input_shape[1] > 0,
                        "DFlash expects input embeddings with shape [1, rows, hidden]; got ", input_shape);
    } else {
        OPENVINO_ASSERT(input_ids.get_element_type() == ov::element::i64 && input_shape.size() == 2 &&
                            input_shape[0] == 1 && input_shape[1] > 0,
                        "DFlash expects input_ids with shape [1, seq_len]; got ", input_shape);
    }
    OPENVINO_ASSERT(m_model_input_type != ModelInputType::EMBEDDINGS || !m_draft_pipeline->is_prefix_caching_enabled() ||
                        (prompt_ids.has_value() && prompt_ids->get_element_type() == ov::element::i64 &&
                         prompt_ids->get_size() == input_ids.get_shape()[1]),
                    "DFlash prefix caching requires built-in prompt preparation with one token ID per embedding");
    auto main_sampling_params = sampling_params;
    if (!main_sampling_params.num_assistant_tokens.has_value()) {
        main_sampling_params.num_assistant_tokens = m_draft_pipeline->default_num_assistant_tokens;
    }
    OPENVINO_ASSERT(!has_draft_request(main_sampling_params) || main_sampling_params.is_greedy_decoding() ||
                        !m_draft_pipeline->is_prefix_caching_enabled() || !m_target_has_linear_attention,
                    "DFlash speculative decoding of models with linear-attention state supports greedy decoding only "
                    "when prefix caching is enabled; set enable_prefix_caching to false to use multinomial sampling.");

    if (!has_draft_request(main_sampling_params)) {
        return m_main_pipeline->add_request(request_id, input_ids, main_sampling_params, prompt_ids, lm_extra_inputs);
    }
    OPENVINO_ASSERT(!m_draft_hook->has_draft_request(request_id),
                    "Request ",
                    request_id,
                    " already has a draft request");
    // The draft prompt is the target prompt: draft position t pairs with target hidden state t.
    m_draft_hook->register_draft_request(
        request_id,
        m_draft_pipeline->add_request(request_id,
                                      input_ids,
                                      make_draft_generation_config(main_sampling_params),
                                      prompt_ids));
    try {
        return m_main_pipeline->add_request(request_id, input_ids, main_sampling_params, prompt_ids, lm_extra_inputs);
    } catch (...) {
        m_draft_hook->discard_draft_request(request_id);
        throw;
    }
}

GenerationHandle ContinuousBatchingPipeline::DFlashDecodingImpl::add_request(
    uint64_t request_id,
    const std::string& prompt,
    const ov::genai::GenerationConfig& sampling_params) {
    if (m_model_input_type == ModelInputType::EMBEDDINGS) {
        return ContinuousBatchingPipeline::IContinuousBatchingPipeline::add_request(request_id, prompt, {}, sampling_params);
    }
    return add_request(request_id, m_tokenizer.encode(prompt).input_ids, sampling_params);
}

std::vector<EncodedGenerationResult> ContinuousBatchingPipeline::DFlashDecodingImpl::generate(
    const std::vector<ov::Tensor>& input_ids,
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
    OPENVINO_ASSERT(!streamer_ptr->has_callback() || input_ids.size() == 1,
                    "DFlash streaming only supports batch size=1.");
    // The configs pass through unchanged: add_request fills an unset num_assistant_tokens with the default and
    // keeps an explicit 0, which runs the request on the target alone.
    return generate_requests(input_ids, sampling_params, streamer_ptr, position_ids, prompt_ids, lm_extra_inputs_list);
}

}  // namespace ov::genai

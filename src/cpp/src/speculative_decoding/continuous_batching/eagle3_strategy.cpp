// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>

#include "continuous_batching/pipeline_base.hpp"
#include "eagle3_strategy.hpp"
#include "openvino/pass/pa_kv_reorder_fusion.hpp"
#include "speculative_decoding/eagle3_model_transforms.hpp"

namespace ov::genai {
namespace {

constexpr char kDraftEmbeddingsExtraInputName[] = "__ov_genai_internal_draft_embeddings";

ov::Tensor extract_draft_embeddings(std::optional<std::unordered_map<std::string, ov::Tensor>>& lm_extra_inputs) {
    if (!lm_extra_inputs.has_value()) {
        return {};
    }

    auto it = lm_extra_inputs->find(kDraftEmbeddingsExtraInputName);
    if (it == lm_extra_inputs->end()) {
        return {};
    }

    ov::Tensor draft_embeddings = it->second;
    lm_extra_inputs->erase(it);
    return draft_embeddings;
}

// The main model's KV cache update after every step handles one sequence per request, so this holds also for a
// request that runs the main model only.
void validate_single_sequence(const GenerationConfig& sampling_params) {
    OPENVINO_ASSERT(!sampling_params.is_beam_search() && sampling_params.num_return_sequences == 1,
                    "Eagle3 speculative decoding supports one sequence per request, also with num_assistant_tokens=0; "
                    "got num_beams=",
                    sampling_params.num_beams,
                    ", num_return_sequences=",
                    sampling_params.num_return_sequences,
                    ".");
}

}  // namespace

void ContinuousBatchingPipeline::Eagle3DecodingImpl::configure_draft(ContinuousBatchingForEagle3DecodingImpl& draft,
                                                                      const std::shared_ptr<ov::op::v0::Constant>& d2t) {
    draft.set_hidden_state_export_needed(true);
    draft.set_hidden_state_import_needed(true);
    draft.set_hidden_state_internal_needed(true);
    draft.set_d2t_for_draft_decoding(d2t);
}

KVUpdateWrapper::KVUpdateWrapper(const ov::genai::ModelDesc& kv_model_desc) {
    m_compiled_model =
            utils::singleton_core().compile_model(kv_model_desc.model, kv_model_desc.device, kv_model_desc.properties);
    m_request = m_compiled_model.create_infer_request();
}

ContinuousBatchingPipeline::Eagle3DecodingImpl::Eagle3DecodingImpl(const ov::genai::ModelDesc& main_model_desc,
                                                                 const ov::genai::ModelDesc& draft_model_desc,
                                                                 const std::vector<int32_t>& hidden_layers) {
    // Enable query-to-query bias for Eagle3 main model only
    ov::genai::ModelDesc main_model_desc_with_qq_bias = main_model_desc;
    main_model_desc_with_qq_bias.properties["query_to_query_bias"] = true;
    auto scheduler_configs = init_speculative_models(main_model_desc_with_qq_bias, draft_model_desc);

    if (main_model_desc.inputs_embedder) {
        m_inputs_embedder = main_model_desc.inputs_embedder;
        m_model_input_type = ModelInputType::EMBEDDINGS;
        m_embeddings_registry = std::make_shared<EmbeddingsRegistry>();
    }

    auto main_model = main_model_desc.model;
    auto draft_model = draft_model_desc.model;
    OPENVINO_ASSERT(main_model && draft_model);

    auto main_device = main_model_desc.device;
    std::string draft_device = draft_model_desc.device.empty() ? main_model_desc.device : draft_model_desc.device;

    ov::AnyMap draft_properties =
        draft_model_desc.properties.empty() ? main_model_desc.properties : draft_model_desc.properties;

    // main and draft model use same tokenizer, but could differ in configurations
    // for example, llama3 draft model has different eos_token_id in config.json
    const Tokenizer& main_model_tokenizer = main_model_desc.tokenizer;
    const Tokenizer& draft_model_tokenizer = draft_model_desc.tokenizer;
    m_tokenizer = main_model_tokenizer;
    // for eagle model, we need to obtain hidden layer state as extra output
    // apply transformations needed to run eagle model
    utils::eagle3::share_vocabulary(main_model, draft_model);
    utils::eagle3::transform_hidden_state(main_model, hidden_layers);
    // move the FC layer from draft model to main model
    utils::eagle3::move_fc_from_draft_to_main(draft_model, main_model);
    utils::eagle3::transform_hidden_state(draft_model, {-1});

    // to create kv cache update pipeline for main model post-validation
    auto kv_model = utils::eagle3::create_eagle3_kv_update_model(main_model);
    // to create `main_pipeline` with enabled validation_mode and `draft_pipeline` with disabled validation mode

    if (m_model_input_type == ModelInputType::EMBEDDINGS) {
        m_main_pipeline = std::make_shared<ContinuousBatchingForEagle3DecodingImpl>(main_model,
                                                                                    m_inputs_embedder,
                                                                                    main_model_tokenizer,
                                                                                    main_model_desc.generation_config,
                                                                                    scheduler_configs.first,
                                                                                    main_device,
                                                                                    main_model_desc.properties,
                                                                                    true);
        m_draft_pipeline = std::make_shared<ContinuousBatchingForEagle3DecodingImpl>(draft_model,
                                                                                     m_inputs_embedder,
                                                                                     draft_model_tokenizer,
                                                                                     draft_model_desc.generation_config,
                                                                                     scheduler_configs.second,
                                                                                     draft_device,
                                                                                     draft_properties,
                                                                                     false);
    } else {
        m_main_pipeline = std::make_shared<ContinuousBatchingForEagle3DecodingImpl>(main_model,
                                                                                    main_model_tokenizer,
                                                                                    main_model_desc.generation_config,
                                                                                    scheduler_configs.first,
                                                                                    main_device,
                                                                                    main_model_desc.properties,
                                                                                    true);
        m_draft_pipeline = std::make_shared<ContinuousBatchingForEagle3DecodingImpl>(draft_model,
                                                                                     draft_model_tokenizer,
                                                                                     draft_model_desc.generation_config,
                                                                                     scheduler_configs.second,
                                                                                     draft_device,
                                                                                     draft_properties,
                                                                                     false);
    }
    ov::genai::ModelDesc kv_model_desc;
    kv_model_desc.model = kv_model;
    kv_model_desc.device = std::move(main_device);
    // as of now, only kv cache information is needed for kv update model
    if (main_model_desc.properties.count(ov::hint::kv_cache_precision.name()) > 0) {
        kv_model_desc.properties[ov::hint::kv_cache_precision.name()] =
            main_model_desc.properties.at(ov::hint::kv_cache_precision.name());
    } else {
        GENAI_INFO("kv cache precision not specified in main model properties. Leave to the plugin for default precision.");
    }

    // Read the runtime KV cache precision from the compiled main model's key_cache input port: plugins may resolve the
    // actual cache precision independently of that hint (e.g. CPU promoting to bf16 when kv cache precision hint is
    // fp16, GPU promoting to i8 when kv cache precision hint is u8, and for GPU, when the hint is u4, the kv data are
    // packed as uint8 and be reinterpreted to u4 inside plugin), and the reorder model must match the precision of the
    // tensors actually bound by the runtime.
    const auto rt_kv_cache_precision = m_main_pipeline->get_kv_cache_element_type();
    const auto kv_cache_precision =
        m_main_pipeline->get_model_property(ov::hint::kv_cache_precision.name()).as<ov::element::Type>();
    // transformation for kv update model: u4 KV cache is stored as u8 internally,
    // so the reorder pass operates on u8 while the original precision is preserved in rt_info.
    kv_model->set_rt_info(kv_cache_precision, "auxiliary_kv_cache_precision");
    ov::pass::PaKVReorderFusion(rt_kv_cache_precision).run_on_model(kv_model);

    m_kv_update_wrapper = std::make_shared<KVUpdateWrapper>(kv_model_desc);

    m_perf_metrics = ov::genai::SDPerModelsPerfMetrics();
    m_perf_metrics.raw_metrics.m_inference_durations = {{MicroSeconds(0.0f)}};
    m_draft_pipeline->raw_perf_metrics.m_inference_durations = {{ MicroSeconds(0.0f) }};

    // specific params update for eagle pipeline
    // check draft_model, retrieve d2t table if exists
    auto d2t_tensor = utils::eagle3::extract_d2t_mapping_table(draft_model);
    update_eagle_pipeline_params(d2t_tensor);
}

ov::Tensor ContinuousBatchingPipeline::Eagle3DecodingImpl::create_draft_input(const ov::Tensor& original_input) {
    if (m_model_input_type == ModelInputType::TOKENS) {
        return create_draft_input_ids(original_input);
    } else {
        return create_draft_input_embeddings(original_input);
    }
}

ov::Tensor ContinuousBatchingPipeline::Eagle3DecodingImpl::create_draft_input_ids(const ov::Tensor& original_input_ids) {
    auto shape = original_input_ids.get_shape();
    OPENVINO_ASSERT(shape.size() != 0u && shape.back() > 1u, "input_ids shape is invalid for creating eagle3 draft input_ids");

    size_t original_length = shape.back();
    size_t new_length = original_length - 1;

    ov::Tensor draft_input_ids(ov::element::i64, {1, new_length});
    // Shift the input ids by one token.
    // E.g., [a1, b1, b2, c1, c2, c3] -> [b1, b2, c1, c2, c3]
    const int64_t* src_data = original_input_ids.data<int64_t>();
    int64_t* dst_data = draft_input_ids.data<int64_t>();

    std::copy(src_data + 1, src_data + original_length, dst_data);

    return draft_input_ids;
}

size_t ContinuousBatchingPipeline::Eagle3DecodingImpl::align_restored_prefix(const SequenceGroup::Ptr& main_request) {
    const uint64_t request_id = main_request->get_request_id();
    auto draft_request = m_draft_pipeline->find_awaiting_request(request_id);
    OPENVINO_ASSERT(draft_request,
                    "Failed to find the awaiting draft request for Eagle3 alignment, request_id=",
                    request_id);

    // These values represent the processed-prefix lengths after each pipeline
    // independently restores cached prompt prefix blocks.
    const size_t main_processed = main_request->get_num_processed_tokens();
    size_t draft_processed = draft_request->get_num_processed_tokens();

    if (m_model_input_type == ModelInputType::EMBEDDINGS) {
        // The draft (embeddings) restore was deferred so its cache identity can be bound to the main
        // model's image-aware hash here. The draft input is the main sequence shifted by one token, so a
        // draft prefix of length L maps to the main prefix of length L + 1. This prevents reusing draft
        // blocks cached for a prompt with identical text but a different image.
        auto draft_pipeline = std::static_pointer_cast<ContinuousBatchingForEagle3DecodingImpl>(m_draft_pipeline);
        draft_processed = draft_pipeline->restore_draft_prefix_with_identity(
            request_id,
            main_processed,
            [main_request](size_t length, size_t block_size) {
                return main_request->get_sequences().front()->get_hash(length + 1, block_size);
            });
    }

    // Enforce a shared processed prefix to keep main/draft cache states coherent.
    // For Eagle3 prompt restore, both pipelines must schedule the same number of tokens so
    // that main exported hidden-state length matches draft imported sequence length.
    const size_t common_restored_prefix = std::min(main_processed, draft_processed);
    if (common_restored_prefix < draft_processed) {
        const bool rewound = m_draft_pipeline->rewind_awaiting_request_prefix(request_id, common_restored_prefix);
        OPENVINO_ASSERT(rewound,
                        "Failed to rewind draft awaiting request for Eagle3 alignment, request_id=",
                        request_id,
                        ", target_processed_tokens=",
                        common_restored_prefix);
    }

    // Report the aligned prefix both pipelines actually restart from, overriding each pipeline's
    // independent pre-alignment restore count.
    main_request->set_num_prefix_cache_hit_tokens(common_restored_prefix);
    draft_request->set_num_prefix_cache_hit_tokens(common_restored_prefix);
    return common_restored_prefix;
}

void ContinuousBatchingPipeline::Eagle3DecodingImpl::align_request_pair_processed_prefix(uint64_t request_id) {
    auto main_request = m_main_pipeline->find_awaiting_request(request_id);
    OPENVINO_ASSERT(main_request,
                    "Failed to find the awaiting main request for Eagle3 alignment, request_id=",
                    request_id);
    const size_t main_processed = main_request->get_num_processed_tokens();
    const size_t aligned_prefix = align_restored_prefix(main_request);
    if (aligned_prefix < main_processed) {
        const bool rewound = m_main_pipeline->rewind_awaiting_request_prefix(request_id, aligned_prefix);
        OPENVINO_ASSERT(rewound,
                        "Failed to rewind main awaiting request for Eagle3 alignment, request_id=",
                        request_id,
                        ", target_processed_tokens=",
                        aligned_prefix);
    }
}

void ContinuousBatchingPipeline::Eagle3DecodingImpl::init_hook_mode(
    std::shared_ptr<ContinuousBatchingImpl> main,
    std::shared_ptr<ContinuousBatchingForEagle3DecodingImpl> draft,
    const std::shared_ptr<ov::op::v0::Constant>& d2t) {
    OPENVINO_ASSERT(draft, "The Eagle3 hook mode needs a draft pipeline");
    configure_draft(*draft, d2t);
    DraftPipelineHook::Callbacks callbacks;
    // The core rewinds the main request to the returned prefix.
    callbacks.align_restored_prefix = [this](const SequenceGroup::Ptr& main_request) {
        return align_restored_prefix(main_request);
    };
    // The main exports the hidden rows of its fused aux layers, which the draft reads.
    use_draft_hook(std::move(main), std::move(draft), std::move(callbacks), true);
}

bool ContinuousBatchingPipeline::Eagle3DecodingImpl::runs_main_only(uint64_t request_id,
                                                                     const GenerationConfig& sampling_params) {
    if (!m_draft_hook) {
        return sampling_params.num_assistant_tokens.has_value() && sampling_params.num_assistant_tokens.value() == 0;
    }
    OPENVINO_ASSERT(!sampling_params.is_tree_search(),
                    "Eagle3 tree search is not supported on the speculation hook path yet, request_id=",
                    request_id,
                    ", tree_depth=",
                    sampling_params.tree_depth);
    // The core exports hidden rows and proposes candidates only for assisting requests.
    if (!sampling_params.is_assisting_generation()) {
        return true;
    }
    OPENVINO_ASSERT(!m_draft_hook->has_draft_request(request_id), "Request ", request_id, " already has a draft request");
    return false;
}

void ContinuousBatchingPipeline::Eagle3DecodingImpl::keep_draft_handle(uint64_t request_id,
                                                                        GenerationHandle draft_handle) {
    if (m_draft_hook) {
        m_draft_hook->register_draft_request(request_id, std::move(draft_handle));
    } else {
        m_draft_generations.insert({request_id, std::move(draft_handle)});
    }
}

void ContinuousBatchingPipeline::Eagle3DecodingImpl::validate_awaiting_requests(
    const std::vector<SequenceGroup::Ptr>& main_awaiting_requests,
    const std::vector<SequenceGroup::Ptr>& draft_awaiting_requests) const {
    size_t expected_draft_requests = 0;

    for (const auto& request : main_awaiting_requests) {
        OPENVINO_ASSERT(request, "Eagle3 main awaiting request pointer is null.");

        const auto& sampling_params = request->get_sampling_parameters();
        const bool is_main_only =
            sampling_params.num_assistant_tokens.has_value() && sampling_params.num_assistant_tokens.value() == 0;
        if (!is_main_only) {
            ++expected_draft_requests;
        }
    }

    OPENVINO_ASSERT(draft_awaiting_requests.size() == expected_draft_requests,
                    "Eagle3 awaiting request mismatch: draft queue size is ",
                    draft_awaiting_requests.size(),
                    ", but expected ",
                    expected_draft_requests,
                    " (number of main requests with speculative decoding enabled).");
}

ov::Tensor ContinuousBatchingPipeline::Eagle3DecodingImpl::create_draft_input_embeddings(const ov::Tensor& original_input_embeddings) {
    auto shape = original_input_embeddings.get_shape();

    OPENVINO_ASSERT(shape.size() == 3u, "Input embedding tensor shape size should be 3.");
    OPENVINO_ASSERT(shape[0] == 1u, "Input embedding tensor only supports batch == 1.");
    OPENVINO_ASSERT(shape[1] > 1u,
                    "Input embedding tensor sequence length must be greater than 1 for creating eagle3 draft input embeddings.");

    // Return a ROI tensor that skips the first token row, i.e. embeddings[1:, :].
    return ov::Tensor(original_input_embeddings,
                      ov::Coordinate{0, 1, 0},
                      ov::Coordinate{1, shape[1], shape[2]});
}

void ContinuousBatchingPipeline::Eagle3DecodingImpl::update_eagle_pipeline_params(const std::shared_ptr<ov::op::v0::Constant>& d2t_tensor) {
    m_main_pipeline->set_hidden_state_export_needed(true);
    configure_draft(*std::static_pointer_cast<ContinuousBatchingForEagle3DecodingImpl>(m_draft_pipeline), d2t_tensor);
}

std::unordered_map<std::string, ov::Tensor>
ContinuousBatchingPipeline::Eagle3DecodingImpl::prepare_lm_extra_inputs(
    std::unordered_map<std::string, ov::Tensor> lm_extra_inputs) const {
    auto prepared_inputs = IContinuousBatchingPipeline::prepare_lm_extra_inputs(std::move(lm_extra_inputs));
    if (m_inputs_embedder) {
        // Preserve each request's text embeddings before the embedder reuses its cache.
        const ov::Tensor cached_text_embeds = m_inputs_embedder->get_cached_text_embeds();
        if (cached_text_embeds) {
            ov::Tensor cached_text_embeds_copy(cached_text_embeds.get_element_type(), cached_text_embeds.get_shape());
            cached_text_embeds.copy_to(cached_text_embeds_copy);
            prepared_inputs[kDraftEmbeddingsExtraInputName] = std::move(cached_text_embeds_copy);
        }
    }
    return prepared_inputs;
}

void ContinuousBatchingPipeline::Eagle3DecodingImpl::prepare_inputs_embedder(
    const GenerationConfig& sampling_params) const {
    if (m_inputs_embedder) {
        const bool drafting_disabled = sampling_params.num_assistant_tokens.has_value() &&
                                       sampling_params.num_assistant_tokens.value() == 0;
        m_inputs_embedder->set_cached_text_embeds_enabled(!drafting_disabled);
    }
}

GenerationHandle
ContinuousBatchingPipeline::Eagle3DecodingImpl::add_request(uint64_t request_id,
                                                                 const ov::Tensor& input_ids,
                                                                 const ov::genai::GenerationConfig& sampling_params,
                                                                 std::optional<ov::Tensor> prompt_ids,
                                                                 std::optional<std::unordered_map<std::string, ov::Tensor>> lm_extra_inputs) {
    validate_single_sequence(sampling_params);
    std::lock_guard<std::mutex> lock(m_draft_generations_mutex);
    if (runs_main_only(request_id, sampling_params)) {
        // No speculative draft for this request: run only the main model.
        extract_draft_embeddings(lm_extra_inputs);
        return main_impl().add_request(request_id, input_ids, sampling_params, prompt_ids, lm_extra_inputs);
    }

    const auto draft_sampling_params = make_draft_sampling_params(sampling_params);

    // Extract draft-only embeddings that were staged in lm_extra_inputs and remove
    // them so the main pipeline receives only its regular auxiliary inputs.
    ov::Tensor draft_embeddings = extract_draft_embeddings(lm_extra_inputs);
    // remove first token from input_ids to create the draft model input
    // refer to: https://github.com/SafeAILab/EAGLE/blob/main/eagle/model/cnets.py#L617
    ov::Tensor draft_input = create_draft_input(draft_embeddings ? draft_embeddings : input_ids);
    std::optional<ov::Tensor> draft_prompt_ids = prompt_ids;
    ov::Tensor main_position_ids;
    std::optional<int64_t> main_rope_delta;

    if (draft_prompt_ids.has_value()) {
        draft_prompt_ids = trim_first_token_sequence_tensor(*draft_prompt_ids, "prompt_ids");
    }
    // Temporarily set draft position_ids/rope_delta (first token trimmed) for the draft pipeline.
    if (m_model_input_type == ModelInputType::EMBEDDINGS && m_inputs_embedder) {
        std::tie(main_position_ids, main_rope_delta) = m_inputs_embedder->get_position_ids(input_ids.get_shape()[1], 0);
        ov::Tensor draft_position_ids = trim_first_token_sequence_tensor(main_position_ids, "position_ids");
        m_inputs_embedder->set_position_ids(draft_position_ids);
        m_inputs_embedder->set_rope_delta(compute_rope_delta(draft_position_ids));
    }
    const auto restore_main_position_ids = [&]() {
        if (m_model_input_type == ModelInputType::EMBEDDINGS && m_inputs_embedder && main_position_ids.get_size() > 0) {
            m_inputs_embedder->set_position_ids(main_position_ids);
            m_inputs_embedder->set_rope_delta(main_rope_delta.value_or(compute_rope_delta(main_position_ids)));
        }
    };
    try {
        // The speculative draft path only uses language-model inputs. Multimodal auxiliary inputs such as
        // deepstack/visual tensors are consumed only by the main model, so lm_extra_inputs are not forwarded here.
        keep_draft_handle(request_id,
                          m_draft_pipeline->add_request(request_id, draft_input, draft_sampling_params, draft_prompt_ids));
        // Restore main position_ids/rope_delta before adding to the main pipeline.
        restore_main_position_ids();
        if (m_draft_hook) {
            // The hook aligns the prefixes when the core takes the request.
            return m_hooked_main->add_request(request_id, input_ids, sampling_params, prompt_ids, lm_extra_inputs);
        }
        auto main_generation = m_main_pipeline->add_request(request_id,
                                                            input_ids,
                                                            sampling_params,
                                                            prompt_ids,
                                                            lm_extra_inputs);
        align_request_pair_processed_prefix(request_id);
        return main_generation;
    } catch (...) {
        restore_main_position_ids();
        // A failed core add queued nothing, and a main-only request with the same id must stay.
        if (m_draft_hook) {
            m_draft_hook->discard_draft_request(request_id);
        } else {
            discard_awaiting_request(request_id);
        }
        throw;
    }
}

GenerationHandle
ContinuousBatchingPipeline::Eagle3DecodingImpl::add_request(uint64_t request_id,
                                                                 const std::string& prompt,
                                                                 const ov::genai::GenerationConfig& sampling_params) {
    validate_single_sequence(sampling_params);
    if (m_model_input_type == ModelInputType::EMBEDDINGS) {
        return ContinuousBatchingPipeline::IContinuousBatchingPipeline::add_request(request_id, prompt, {}, sampling_params);
    }

    std::lock_guard<std::mutex> lock(m_draft_generations_mutex);

    if (runs_main_only(request_id, sampling_params)) {
        return main_impl().add_request(request_id, prompt, sampling_params);
    }

    const auto draft_sampling_params = make_draft_sampling_params(sampling_params);
    // remove first token from input_ids to create draft_input_ids
    // add_special_tokens is false for better compression rate
    auto input_ids = m_tokenizer.encode(prompt, ov::genai::add_special_tokens(false)).input_ids;
    ov::Tensor draft_input_ids = create_draft_input(input_ids);
    try {
        keep_draft_handle(request_id, m_draft_pipeline->add_request(request_id, draft_input_ids, draft_sampling_params));
        if (m_draft_hook) {
            return m_hooked_main->add_request(request_id, input_ids, sampling_params);
        }
        auto main_generation = m_main_pipeline->add_request(request_id, input_ids, sampling_params);
        align_request_pair_processed_prefix(request_id);
        return main_generation;
    } catch (...) {
        if (m_draft_hook) {
            m_draft_hook->discard_draft_request(request_id);
        } else {
            discard_awaiting_request(request_id);
        }
        throw;
    }
}

std::vector<EncodedGenerationResult> ContinuousBatchingPipeline::Eagle3DecodingImpl::generate(
    const std::vector<ov::Tensor>& input_ids,
    const std::vector<GenerationConfig>& sampling_params,
    const StreamerVariant& streamer,
    const std::optional<std::vector<std::pair<ov::Tensor, std::optional<int64_t>>>>& position_ids,
    const std::optional<std::vector<ov::Tensor>>& prompt_ids,
    const std::optional<std::vector<std::unordered_map<std::string, ov::Tensor>>>& lm_extra_inputs_list
) {
    GenerateStrategy strategy;
    strategy.prepare_request = [this](size_t,
                                      const ov::Tensor& in_ids,
                                      GenerationConfig& main_cfg,
                                      ov::Tensor& main_in) {
        OPENVINO_ASSERT(main_cfg.assistant_confidence_threshold == 0.f,
                        "Eagle3 only supports num_assistant_tokens (assistant_confidence_threshold must be 0.f)");
        if (!main_cfg.num_assistant_tokens.has_value()) {
            main_cfg.num_assistant_tokens = m_draft_pipeline->default_num_assistant_tokens;
        }
        main_in = in_ids;
    };

    strategy.check_streaming = [](const std::shared_ptr<ThreadedStreamerWrapper>& streamer_ptr,
                                  const std::vector<ov::Tensor>& input_ids,
                                  const std::vector<GenerationConfig>& sampling_params) {
        OPENVINO_ASSERT(!streamer_ptr->has_callback() ||
                        (input_ids.size() == 1 &&
                         (sampling_params[0].is_greedy_decoding() || sampling_params[0].is_multinomial() ||
                          sampling_params[0].is_tree_search())),
                        "Eagle3 streaming only supports batch size=1 with greedy, multinomial or tree search");
    };
    strategy.start_timer = [](){
        return std::chrono::steady_clock::now();
    };
    strategy.stop_timer = [](const TimePoint& start){
        return PerfMetrics::get_microsec(std::chrono::steady_clock::now() - start);
    };

    return generate_common(this, input_ids, sampling_params, streamer, position_ids, prompt_ids, lm_extra_inputs_list, strategy);
}

ov::Tensor ContinuousBatchingPipeline::Eagle3DecodingImpl::trim_first_token_sequence_tensor(const ov::Tensor& tensor,
                                                                                             const char* tensor_name) {
    const ov::Shape shape = tensor.get_shape();
    OPENVINO_ASSERT(shape.size() == 2 || shape.size() == 3,
                    "Expected ", tensor_name, " rank 2 or 3 for Eagle3 draft path.");

    const size_t seq_axis = shape.size() == 3 ? 2 : 1;
    OPENVINO_ASSERT(shape[seq_axis] > 1,
                    tensor_name,
                    " sequence length must be greater than 1 for Eagle3 draft path.");

    ov::Coordinate begin(shape.size(), 0);
    ov::Coordinate end(shape.begin(), shape.end());
    begin[seq_axis] = 1;

    // Return a ROI tensor skipping the first token along the sequence axis.
    return ov::Tensor(tensor, begin, end);
}

void ContinuousBatchingPipeline::Eagle3DecodingImpl::step() {
    // general step for speculative decoding
    ContinuousBatchingPipeline::SpeculativeDecodingImpl::step();
    // The KV reorder below serves only tree windows, which the hook path does not take yet.
    if (m_draft_hook) {
        return;
    }
    auto main_pipeline = std::static_pointer_cast<ContinuousBatchingForEagle3DecodingImpl>(m_main_pipeline);
    // specific step for eagle3 to update main model kv cache after validation
    {
        // Launch KV update asynchronously
        m_sync_future = std::async(std::launch::async, [wrapper = m_kv_update_wrapper, main_pipeline = std::move(main_pipeline)]() mutable {
            auto main_generated_requests = main_pipeline->get_generated_requests();
            std::vector<int32_t> block_update_indices, block_update_begins;
            main_pipeline->collect_block_update_info(main_generated_requests,
                                                     block_update_indices,
                                                     block_update_begins);

            if (block_update_indices.empty()) {
                return;
            }

            ov::Tensor block_indices_tensor = main_pipeline->get_tensor_by_name("block_indices");
            ov::Tensor block_indices_begins_tensor = main_pipeline->get_tensor_by_name("block_indices_begins");
            ov::Tensor block_update_indices_tensor(ov::element::i32,
                                                   {block_update_indices.size()},
                                                   block_update_indices.data());
            ov::Tensor block_update_indices_begins_tensor(ov::element::i32,
                                                          {block_update_begins.size()},
                                                          block_update_begins.data());

            // Collect KV caches directly from main model's infer request
            // The infer request already has all KV cache tensors set by cache_manager
            std::vector<ov::Tensor> key_caches, value_caches;
            for (const auto& input : wrapper->get_compiled_model().inputs()) {
                auto input_name = input.get_any_name();
                if (input_name.find("key_cache.") == 0) {
                    // Extract layer_id from "key_cache.N" format (note: uses dot, not underscore)
                    size_t layer_id = std::stoul(input_name.substr(std::string("key_cache.").size()));
                    if (layer_id >= key_caches.size()) {
                        key_caches.resize(layer_id + 1);
                        value_caches.resize(layer_id + 1);
                    }
                    // Get tensors directly from main model's infer request instead of going through scheduler
                    key_caches[layer_id] = main_pipeline->get_tensor_by_name(input_name);
                    value_caches[layer_id] = main_pipeline->get_tensor_by_name("value_cache." + std::to_string(layer_id));
                }
            }

            wrapper->infer(block_indices_tensor,
                          block_indices_begins_tensor,
                          block_update_indices_tensor,
                          block_update_indices_begins_tensor,
                          key_caches,
                          value_caches);
        });
    }
}
}  // namespace ov::genai

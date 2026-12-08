// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <future>
#include <optional>

#include "continuous_batching/pipeline_base.hpp"
#include "eagle3_strategy.hpp"
#include "openvino/pass/pa_kv_reorder_fusion.hpp"
#include "speculative_decoding/continuous_batching/eagle3_draft_pipeline.hpp"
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
                                                                 const std::vector<int32_t>& hidden_layers)
    : Eagle3DecodingImpl(create_pipelines(main_model_desc, draft_model_desc, hidden_layers)) {
    m_tokenizer = main_model_desc.tokenizer;
    if (main_model_desc.inputs_embedder) {
        m_inputs_embedder = main_model_desc.inputs_embedder;
        m_model_input_type = ModelInputType::EMBEDDINGS;
        m_embeddings_registry = std::make_shared<EmbeddingsRegistry>();
    }
}

ContinuousBatchingPipeline::Eagle3DecodingImpl::Eagle3DecodingImpl(Eagle3Pipelines pipelines)
    : Eagle3DecodingImpl(std::move(pipelines.main),
                         std::move(pipelines.draft),
                         pipelines.d2t,
                         std::move(pipelines.kv_reorder)) {
    m_main_may_restore_below_aligned_prefix = pipelines.main_may_restore_below_aligned_prefix;
}

ContinuousBatchingPipeline::Eagle3DecodingImpl::Eagle3DecodingImpl(
    std::shared_ptr<ContinuousBatchingImpl> main,
    std::shared_ptr<ContinuousBatchingForEagle3DecodingImpl> draft,
    const std::shared_ptr<ov::op::v0::Constant>& d2t,
    KVReorder kv_reorder)
    // The core rewinds the main request to the prefix align_restored_prefix() returns. The main exports the hidden
    // rows of its fused aux layers, which the draft reads.
    : SpeculativeDecodingImpl({std::move(main), draft},
                              DraftPipelineHook::Callbacks{
                                  [this](const SequenceGroup::Ptr& main_request) {
                                      return align_restored_prefix(main_request);
                                  },
                                  [this](const SequenceGroup::Ptr&, const SpeculationStepResult& result) {
                                      launch_kv_reorder(result);
                                  },
                                  [this]() {
                                      join_kv_reorder();
                                  }},
                              true),
      m_kv_reorder(std::move(kv_reorder)) {
    OPENVINO_ASSERT(m_kv_reorder, "Eagle3 speculative decoding needs a KV reorder for tree windows");
    configure_draft(*draft, d2t);
}

ContinuousBatchingPipeline::Eagle3DecodingImpl::Eagle3Pipelines
ContinuousBatchingPipeline::Eagle3DecodingImpl::create_pipelines(const ov::genai::ModelDesc& main_model_desc,
                                                                 const ov::genai::ModelDesc& draft_model_desc,
                                                                 const std::vector<int32_t>& hidden_layers) {
    auto main_model = main_model_desc.model;
    auto draft_model = draft_model_desc.model;
    OPENVINO_ASSERT(main_model && draft_model, "Eagle3 speculative decoding needs a main and a draft model");
    // Read before init_speculative_models() converts the linear-attention states to paged inputs.
    const bool main_may_restore_below_aligned_prefix =
        utils::has_linear_attention_states(main_model) && main_model_desc.scheduler_config.enable_prefix_caching;

    // Enable query-to-query bias for Eagle3 main model only
    ov::genai::ModelDesc main_model_desc_with_qq_bias = main_model_desc;
    main_model_desc_with_qq_bias.properties["query_to_query_bias"] = true;
    auto scheduler_configs = init_speculative_models(main_model_desc_with_qq_bias, draft_model_desc);

    const std::shared_ptr<InputsEmbedder>& inputs_embedder = main_model_desc.inputs_embedder;

    auto main_device = main_model_desc.device;
    std::string draft_device = draft_model_desc.device.empty() ? main_model_desc.device : draft_model_desc.device;

    ov::AnyMap draft_properties =
        draft_model_desc.properties.empty() ? main_model_desc.properties : draft_model_desc.properties;

    // main and draft model use same tokenizer, but could differ in configurations
    // for example, llama3 draft model has different eos_token_id in config.json
    const Tokenizer& main_model_tokenizer = main_model_desc.tokenizer;
    const Tokenizer& draft_model_tokenizer = draft_model_desc.tokenizer;
    // for eagle model, we need to obtain hidden layer state as extra output
    // apply transformations needed to run eagle model
    utils::eagle3::share_vocabulary(main_model, draft_model);
    utils::eagle3::transform_hidden_state(main_model, hidden_layers);
    // move the FC layer from draft model to main model
    utils::eagle3::move_fc_from_draft_to_main(draft_model, main_model);
    utils::eagle3::transform_hidden_state(draft_model, {-1});

    // to create kv cache update pipeline for main model post-validation
    auto kv_model = utils::eagle3::create_eagle3_kv_update_model(main_model);

    // The main validates in a core pipeline.
    std::shared_ptr<ContinuousBatchingImpl> main;
    std::shared_ptr<ContinuousBatchingForEagle3DecodingImpl> draft;
    if (inputs_embedder) {
        main = std::make_shared<ContinuousBatchingImpl>(main_model,
                                                        inputs_embedder,
                                                        main_model_tokenizer,
                                                        scheduler_configs.first,
                                                        main_device,
                                                        main_model_desc.properties,
                                                        main_model_desc.generation_config,
                                                        true);
        draft = std::make_shared<ContinuousBatchingForEagle3DecodingImpl>(draft_model,
                                                                          inputs_embedder,
                                                                          draft_model_tokenizer,
                                                                          draft_model_desc.generation_config,
                                                                          scheduler_configs.second,
                                                                          draft_device,
                                                                          draft_properties);
    } else {
        main = std::make_shared<ContinuousBatchingImpl>(main_model,
                                                        main_model_tokenizer,
                                                        scheduler_configs.first,
                                                        main_device,
                                                        main_model_desc.properties,
                                                        main_model_desc.generation_config,
                                                        true);
        draft = std::make_shared<ContinuousBatchingForEagle3DecodingImpl>(draft_model,
                                                                          draft_model_tokenizer,
                                                                          draft_model_desc.generation_config,
                                                                          scheduler_configs.second,
                                                                          draft_device,
                                                                          draft_properties);
    }
    ov::genai::ModelDesc kv_model_desc;
    kv_model_desc.model = kv_model;
    kv_model_desc.device = std::move(main_device);
    // as of now, only kv cache information is needed for kv update model
    std::optional<ov::element::Type> kv_cache_precision_hint;
    if (main_model_desc.properties.count(ov::hint::kv_cache_precision.name()) > 0) {
        const ov::Any& hint = main_model_desc.properties.at(ov::hint::kv_cache_precision.name());
        kv_model_desc.properties[ov::hint::kv_cache_precision.name()] = hint;
        kv_cache_precision_hint = hint.as<ov::element::Type>();
    } else {
        GENAI_INFO("kv cache precision not specified in main model properties. Leave to the plugin for default precision.");
    }

    const auto& kv_inputs = kv_model->inputs();
    const auto first_key_cache =
        std::find_if(kv_inputs.begin(), kv_inputs.end(), [](const ov::Output<ov::Node>& input) {
            return input.get_any_name().find("key_cache.") == 0;
        });
    OPENVINO_ASSERT(first_key_cache != kv_inputs.end(), "The Eagle3 KV update model has no key_cache input");
    // Read the runtime KV cache precision from the main model's key_cache input: plugins may resolve the actual cache
    // precision independently of the hint (e.g. CPU promoting to bf16 when the hint is fp16, GPU promoting to i8 when
    // the hint is u8, and for GPU, when the hint is u4, the kv data are packed as uint8 and reinterpreted to u4 inside
    // the plugin), and the reorder model must match the precision of the tensors actually bound by the runtime.
    const auto rt_kv_cache_precision = main->get_tensor_by_name(first_key_cache->get_any_name()).get_element_type();
    // transformation for kv update model: u4 KV cache is stored as u8 internally,
    // so the reorder pass operates on u8 while the original precision is preserved in rt_info.
    kv_model->set_rt_info(kv_cache_precision_hint.value_or(rt_kv_cache_precision), "auxiliary_kv_cache_precision");
    ov::pass::PaKVReorderFusion(rt_kv_cache_precision).run_on_model(kv_model);

    // The reorder binds the main tensors of the last forward; the destructor joins it before main goes away.
    KVReorder kv_reorder = [wrapper = std::make_shared<KVUpdateWrapper>(kv_model_desc), main_pipeline = main.get()](
                               const ov::Tensor& block_update_indices,
                               const ov::Tensor& block_update_indices_begins) {
        std::vector<ov::Tensor> key_caches, value_caches;
        for (const auto& input : wrapper->get_compiled_model().inputs()) {
            const std::string input_name = input.get_any_name();
            if (input_name.find("key_cache.") != 0) {
                continue;
            }
            // Extract layer_id from "key_cache.N" format (note: uses dot, not underscore)
            const size_t layer_id = std::stoul(input_name.substr(std::string("key_cache.").size()));
            if (layer_id >= key_caches.size()) {
                key_caches.resize(layer_id + 1);
                value_caches.resize(layer_id + 1);
            }
            key_caches[layer_id] = main_pipeline->get_tensor_by_name(input_name);
            value_caches[layer_id] = main_pipeline->get_tensor_by_name("value_cache." + std::to_string(layer_id));
        }
        wrapper->infer(main_pipeline->get_tensor_by_name("block_indices"),
                       main_pipeline->get_tensor_by_name("block_indices_begins"),
                       block_update_indices,
                       block_update_indices_begins,
                       key_caches,
                       value_caches);
    };

    return {std::move(main),
            std::move(draft),
            utils::eagle3::extract_d2t_mapping_table(draft_model),
            std::move(kv_reorder),
            main_may_restore_below_aligned_prefix};
}

ContinuousBatchingPipeline::Eagle3DecodingImpl::~Eagle3DecodingImpl() {
    if (!m_kv_reorder_future.valid()) {
        return;
    }
    try {
        m_kv_reorder_future.get();
    } catch (const std::exception& error) {
        GENAI_WARN("The Eagle3 KV cache reorder failed while the pipeline was destroyed: %s", error.what());
    } catch (...) {
        GENAI_WARN("The Eagle3 KV cache reorder failed while the pipeline was destroyed");
    }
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
        const bool rewound = m_draft_pipeline->rewind_awaiting_prefix(request_id, common_restored_prefix);
        OPENVINO_ASSERT(rewound,
                        "Failed to rewind draft awaiting request for Eagle3 alignment, request_id=",
                        request_id,
                        ", target_processed_tokens=",
                        common_restored_prefix);
        // A linear-attention draft re-restores its prefix, which may land below the aligned one.
        OPENVINO_ASSERT(draft_request->get_num_processed_tokens() == common_restored_prefix,
                        "The Eagle3 draft request ",
                        request_id,
                        " rewound to ",
                        draft_request->get_num_processed_tokens(),
                        " tokens instead of the aligned prefix ",
                        common_restored_prefix);
    }

    // Report the aligned prefix both pipelines actually restart from, overriding each pipeline's
    // independent pre-alignment restore count.
    main_request->set_num_prefix_cache_hit_tokens(common_restored_prefix);
    draft_request->set_num_prefix_cache_hit_tokens(common_restored_prefix);
    return common_restored_prefix;
}

bool ContinuousBatchingPipeline::Eagle3DecodingImpl::runs_main_only(uint64_t request_id,
                                                                     const GenerationConfig& sampling_params) {
    // The core exports hidden rows and proposes candidates only for assisting requests.
    if (!sampling_params.is_assisting_generation()) {
        return true;
    }
    OPENVINO_ASSERT(!m_main_may_restore_below_aligned_prefix,
                    "Request ",
                    request_id,
                    ": Eagle3 speculative decoding of a main model with linear-attention state does not support "
                    "prefix caching, because the main model may restore a shorter prompt prefix than the draft model. "
                    "Set enable_prefix_caching to false, or num_assistant_tokens to 0 for this request.");
    OPENVINO_ASSERT(!m_draft_hook->has_draft_request(request_id), "Request ", request_id, " already has a draft request");
    return false;
}

void ContinuousBatchingPipeline::Eagle3DecodingImpl::launch_kv_reorder(const SpeculationStepResult& result) {
    // validate_single_sequence() keeps every Eagle3 request at one sequence.
    OPENVINO_ASSERT(result.sequences.size() == 1,
                    "The Eagle3 KV reorder expects one sequence per request, got ",
                    result.sequences.size());
    const std::vector<size_t>& validated_indices = result.sequences.front().validated_indices;
    if (validated_indices.empty()) {
        return;
    }
    OPENVINO_ASSERT(result.num_processed_tokens >= validated_indices.size(),
                    "The Eagle3 KV reorder got num_processed_tokens ",
                    result.num_processed_tokens,
                    ", smaller than the ",
                    validated_indices.size(),
                    " validated indices");
    // The window starts at its base token, and the accepted path moves to the positions right after it.
    const size_t window_begin = result.num_processed_tokens - validated_indices.size();
    std::vector<int32_t> remap;
    for (size_t dst = 0; dst < validated_indices.size(); ++dst) {
        if (validated_indices[dst] != dst) {
            remap.push_back(static_cast<int32_t>(window_begin + validated_indices[dst]));
            remap.push_back(static_cast<int32_t>(window_begin + dst));
        }
    }
    if (remap.empty()) {
        return;
    }

    // Reorders of one step share the main infer request, so they run one at a time.
    join_kv_reorder();
    // The op reads block_update_indices_begins in step with the block_indices_begins of the forward that ran.
    const size_t batch_size = m_main_pipeline->get_tensor_by_name("block_indices_begins").get_size() - 1;
    OPENVINO_ASSERT(result.forward_index < batch_size,
                    "The Eagle3 KV reorder got forward_index ",
                    result.forward_index,
                    " outside the forward batch of ",
                    batch_size,
                    " sequences");
    ov::Tensor block_update_indices(ov::element::i32, ov::Shape{remap.size()});
    std::copy(remap.begin(), remap.end(), block_update_indices.data<int32_t>());
    ov::Tensor block_update_indices_begins(ov::element::i32, ov::Shape{batch_size + 1});
    int32_t* begins = block_update_indices_begins.data<int32_t>();
    for (size_t sequence = 0; sequence <= batch_size; ++sequence) {
        begins[sequence] = sequence <= result.forward_index ? 0 : static_cast<int32_t>(remap.size() / 2);
    }

    m_kv_reorder_future = std::async(std::launch::async,
                               [reorder = m_kv_reorder,
                                block_update_indices = std::move(block_update_indices),
                                block_update_indices_begins = std::move(block_update_indices_begins)]() {
                                   reorder(block_update_indices, block_update_indices_begins);
                               });
}

void ContinuousBatchingPipeline::Eagle3DecodingImpl::join_kv_reorder() {
    if (m_kv_reorder_future.valid()) {
        m_kv_reorder_future.get();
    }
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
    std::lock_guard<std::mutex> lock(m_step_mutex);
    if (runs_main_only(request_id, sampling_params)) {
        // No speculative draft for this request: run only the main model.
        extract_draft_embeddings(lm_extra_inputs);
        return m_main_pipeline->add_request(request_id, input_ids, sampling_params, prompt_ids, lm_extra_inputs);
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
        m_draft_hook->register_draft_request(
            request_id,
            m_draft_pipeline->add_request(request_id, draft_input, draft_sampling_params, draft_prompt_ids));
        // Restore main position_ids/rope_delta before adding to the main pipeline.
        restore_main_position_ids();
        // The hook aligns the prefixes when the core takes the request.
        return m_main_pipeline->add_request(request_id, input_ids, sampling_params, prompt_ids, lm_extra_inputs);
    } catch (...) {
        restore_main_position_ids();
        // A failed core add queued nothing, and a main-only request with the same id must stay.
        m_draft_hook->discard_draft_request(request_id);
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

    std::lock_guard<std::mutex> lock(m_step_mutex);

    if (runs_main_only(request_id, sampling_params)) {
        return m_main_pipeline->add_request(request_id, prompt, sampling_params);
    }

    const auto draft_sampling_params = make_draft_sampling_params(sampling_params);
    // remove first token from input_ids to create draft_input_ids
    // add_special_tokens is false for better compression rate
    auto input_ids = m_tokenizer.encode(prompt, ov::genai::add_special_tokens(false)).input_ids;
    ov::Tensor draft_input_ids = create_draft_input(input_ids);
    try {
        m_draft_hook->register_draft_request(
            request_id,
            m_draft_pipeline->add_request(request_id, draft_input_ids, draft_sampling_params));
        return m_main_pipeline->add_request(request_id, input_ids, sampling_params);
    } catch (...) {
        m_draft_hook->discard_draft_request(request_id);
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
    OPENVINO_ASSERT(input_ids.size() == sampling_params.size(),
                    "generate() needs one generation config per prompt, got ",
                    sampling_params.size(),
                    " for ",
                    input_ids.size());
    const auto streamer_ptr = std::make_shared<ThreadedStreamerWrapper>(streamer, m_tokenizer);
    OPENVINO_ASSERT(!streamer_ptr->has_callback() ||
                    (input_ids.size() == 1 &&
                     (sampling_params[0].is_greedy_decoding() || sampling_params[0].is_multinomial() ||
                      sampling_params[0].is_tree_search())),
                    "Eagle3 streaming only supports batch size=1 with greedy, multinomial or tree search");
    std::vector<GenerationConfig> configs = sampling_params;
    for (GenerationConfig& config : configs) {
        OPENVINO_ASSERT(config.assistant_confidence_threshold == 0.f,
                        "Eagle3 only supports num_assistant_tokens (assistant_confidence_threshold must be 0.f)");
        if (!config.num_assistant_tokens.has_value()) {
            config.num_assistant_tokens = m_draft_pipeline->default_num_assistant_tokens;
        }
    }
    std::vector<EncodedGenerationResult> results =
        generate_requests(input_ids, configs, streamer_ptr, position_ids, prompt_ids, lm_extra_inputs_list);
    // The KV reorder of the last step still runs on the main pipeline.
    join_kv_reorder();
    return results;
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
    // schedule() may grow or copy the main KV cache before before_forward(), so the reorder must end first. Its error
    // comes out of before_forward(), where the core fails its requests.
    if (m_kv_reorder_future.valid()) {
        m_kv_reorder_future.wait();
    }
    try {
        ContinuousBatchingPipeline::SpeculativeDecodingImpl::step();
    } catch (...) {
        // DraftPipelineHook::on_pipeline_failed() calls no strategy callback, so a reorder started in this step is
        // joined here. The step failure is the one to report.
        try {
            join_kv_reorder();
        } catch (const std::exception& error) {
            GENAI_WARN("The Eagle3 KV cache reorder also failed: %s", error.what());
        } catch (...) {
            GENAI_WARN("The Eagle3 KV cache reorder also failed");
        }
        throw;
    }
}
}  // namespace ov::genai

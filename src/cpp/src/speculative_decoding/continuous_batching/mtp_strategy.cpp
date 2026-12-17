// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "mtp_strategy.hpp"

#include "openvino/pass/sdpa_to_paged_attention.hpp"

#include "continuous_batching/paged_attention_transformations.hpp"
#include "logger.hpp"
#include "speculative_decoding/draft_model_transforms.hpp"
#include "speculative_decoding/mtp_model_transforms.hpp"
#include "utils.hpp"

namespace ov::genai {

namespace {

void validate_mtp_generation_config(const GenerationConfig& config) {
    OPENVINO_ASSERT(config.assistant_confidence_threshold == 0.f,
                    "MTP speculative decoding supports static candidate counts only; "
                    "assistant_confidence_threshold must be 0.f.");
    OPENVINO_ASSERT(!config.is_tree_search(),
                    "MTP speculative decoding does not support tree search.");
    OPENVINO_ASSERT(config.is_greedy_decoding() || config.is_multinomial(),
                    "MTP speculative decoding supports greedy and multinomial decoding only.");
    OPENVINO_ASSERT(config.num_return_sequences == 1,
                    "MTP speculative decoding does not support parallel sampling; "
                    "num_return_sequences must be 1.");
    OPENVINO_ASSERT(config.num_assistant_tokens > 0,
                    "MTP speculative decoding requires num_assistant_tokens > 0.");
}

// Align hidden[t] with embed(token[t+1]).
ov::Tensor create_draft_input_embeds(const ov::Tensor& input_embeds) {
    const auto shape = input_embeds.get_shape();
    OPENVINO_ASSERT(shape.size() == 3 && shape[0] == 1 && shape[1] > 1,
                    "MTP draft input embeds expect shape [1, seq_len>1, hidden_size], got ", shape);

    auto [start_coord, end_coord] = ov::genai::utils::make_roi(shape, 1, 1, shape[1]);
    ov::Tensor shifted(input_embeds.get_element_type(), {shape[0], shape[1] - 1, shape[2]});
    ov::Tensor(input_embeds, start_coord, end_coord).copy_to(shifted);
    return shifted;
}

// Align hidden[t] with token[t+1] on the token-ID frontend.
ov::Tensor create_draft_input_ids(const ov::Tensor& input_ids) {
    const ov::Tensor normalized = InputsEmbedder::normalize_token_ids(input_ids);
    const auto shape = normalized.get_shape();
    OPENVINO_ASSERT(shape.size() == 2 && shape[0] == 1 && shape[1] > 1,
                    "MTP draft input ids expect seq_len > 1, got shape ",
                    input_ids.get_shape());

    const size_t new_len = shape[1] - 1;
    ov::Tensor shifted(ov::element::i64, {1, new_len});
    const int64_t* src = normalized.data<const int64_t>();
    std::copy_n(src + 1, new_len, shifted.data<int64_t>());
    return shifted;
}

// The draft prompt holds the embeddings of tokens 1..L-1 at the positions of tokens 0..L-2.
ov::Tensor create_draft_position_ids(const ov::Tensor& position_ids) {
    const auto shape = position_ids.get_shape();
    const size_t seq_len_dim = shape.size() - 1;
    OPENVINO_ASSERT(shape[seq_len_dim] > 1, "MTP draft position ids expect seq_len > 1, got shape ", shape);

    auto [start_coord, end_coord] = ov::genai::utils::make_roi(shape, seq_len_dim, 0, shape[seq_len_dim] - 1);
    ov::Shape draft_shape = shape;
    draft_shape[seq_len_dim] -= 1;
    ov::Tensor draft_position_ids(position_ids.get_element_type(), draft_shape);
    ov::Tensor(position_ids, start_coord, end_coord).copy_to(draft_position_ids);
    return draft_position_ids;
}

}  // namespace

ContinuousBatchingPipeline::MtpDecodingImpl::MtpDecodingImpl(const ov::genai::ModelDesc& main_model_desc,
                                                            const ov::genai::ModelDesc& draft_model_desc)
    : MtpDecodingImpl(main_model_desc, draft_model_desc, main_model_desc.inputs_embedder) {}

ContinuousBatchingPipeline::MtpDecodingImpl::MtpDecodingImpl(const ov::genai::ModelDesc& main_model_desc,
                                                            const ov::genai::ModelDesc& draft_model_desc,
                                                            const std::shared_ptr<InputsEmbedder>& inputs_embedder) {
    auto main_model = main_model_desc.model;
    auto draft_model = draft_model_desc.model;
    OPENVINO_ASSERT(main_model && draft_model, "MTP requires both a main and a draft (MTP) model.");

    auto main_device = main_model_desc.device;
    std::string draft_device = draft_model_desc.device.empty() ? main_model_desc.device : draft_model_desc.device;
    ov::AnyMap draft_properties =
        draft_model_desc.properties.empty() ? main_model_desc.properties : draft_model_desc.properties;

    const Tokenizer& main_model_tokenizer = main_model_desc.tokenizer;
    const Tokenizer& draft_model_tokenizer = draft_model_desc.tokenizer;
    m_tokenizer = main_model_tokenizer;
    if (inputs_embedder) {
        m_inputs_embedder = inputs_embedder;
        m_model_input_type = ModelInputType::EMBEDDINGS;
        m_embeddings_registry = std::make_shared<EmbeddingsRegistry>();
    } else {
        m_model_input_type = ModelInputType::TOKENS;
    }

    // On the token frontend, attach main_model's token-embedding Gather onto draft_model's inputs_embeds
    // before PagedAttention conversion reshapes input_ids.
    utils::draft::attach_draft_token_embeddings(draft_model,
                                                    ensure_frontend()->get_draft_embedding_source(main_model));

    // PA conversion must precede the MTP lm_head graft.
    bool allow_score_aggregation = true;
    bool allow_xattention = false;
    ov::pass::SDPAToPagedAttention(main_model_desc.scheduler_config.use_cache_eviction,
                                   main_model_desc.scheduler_config.use_cache_eviction,
                                   allow_score_aggregation,
                                   allow_xattention).run_on_model(main_model);
    ov::pass::SDPAToPagedAttention(false, false, allow_score_aggregation, allow_xattention).run_on_model(draft_model);

    utils::draft::attach_draft_lm_head(draft_model, main_model, /*keep_hidden_state=*/true, "mtp_lm_head_matmul");
    utils::draft::TargetHiddenLayerSpec hidden_spec;
    hidden_spec.mode = utils::draft::TargetHiddenLayerMode::LAST_OR_ANNOTATED;
    utils::draft::expose_target_hidden_layers(main_model, hidden_spec);

    utils::apply_gather_before_matmul_transformation(main_model);
    utils::apply_gather_before_matmul_transformation(draft_model);

    // Bypass default KV-ratio split: MTP draft needs only a small cache slice.
    auto main_scheduler_config = main_model_desc.scheduler_config;
    auto draft_scheduler_config = main_scheduler_config;
    if (draft_model_desc.scheduler_config == SchedulerConfig()) {
        draft_scheduler_config.num_linear_attention_blocks = 0;
        constexpr size_t MTP_DRAFT_CACHE_SIZE_GB = 1;
        if (main_scheduler_config.cache_size > MTP_DRAFT_CACHE_SIZE_GB) {
            draft_scheduler_config.cache_size = MTP_DRAFT_CACHE_SIZE_GB;
            main_scheduler_config.cache_size -= MTP_DRAFT_CACHE_SIZE_GB;
        }
    } else {
        draft_scheduler_config = draft_model_desc.scheduler_config;
        draft_scheduler_config.dynamic_split_fuse = main_scheduler_config.dynamic_split_fuse;
        draft_scheduler_config.max_num_batched_tokens = main_scheduler_config.max_num_batched_tokens;
    }
    OPENVINO_ASSERT(main_scheduler_config.enable_prefix_caching == draft_scheduler_config.enable_prefix_caching,
                    "MTP main and draft pipelines must use the same enable_prefix_caching setting");

    const auto draft_cb_properties =
        draft_model_desc.cb_properties.with_inherited_from(main_model_desc.cb_properties, draft_model_desc.properties.empty());
    if (m_model_input_type == ModelInputType::EMBEDDINGS) {
        m_main_pipeline = std::make_shared<ContinuousBatchingForMtpDecodingImpl>(main_model,
                                                                                 inputs_embedder,
                                                                                 main_model_tokenizer,
                                                                                 main_model_desc.generation_config,
                                                                                 main_scheduler_config,
                                                                                 main_device,
                                                                                 main_model_desc.properties,
                                                                                 true,
                                                                                 main_model_desc.cb_properties);
        m_draft_pipeline = std::make_shared<ContinuousBatchingForMtpDecodingImpl>(draft_model,
                                                                                  inputs_embedder,
                                                                                  draft_model_tokenizer,
                                                                                  draft_model_desc.generation_config,
                                                                                  draft_scheduler_config,
                                                                                  draft_device,
                                                                                  draft_properties,
                                                                                  false,
                                                                                  draft_cb_properties);
    } else {
        m_main_pipeline = std::make_shared<ContinuousBatchingForMtpDecodingImpl>(main_model,
                                                                                 main_model_tokenizer,
                                                                                 main_model_desc.generation_config,
                                                                                 main_scheduler_config,
                                                                                 main_device,
                                                                                 main_model_desc.properties,
                                                                                 true,
                                                                                 main_model_desc.cb_properties);
        m_draft_pipeline = std::make_shared<ContinuousBatchingForMtpDecodingImpl>(draft_model,
                                                                                  draft_model_tokenizer,
                                                                                  draft_model_desc.generation_config,
                                                                                  draft_scheduler_config,
                                                                                  draft_device,
                                                                                  draft_properties,
                                                                                  false,
                                                                                  draft_cb_properties);
    }

    m_perf_metrics = ov::genai::SDPerModelsPerfMetrics();
    m_perf_metrics.raw_metrics.m_inference_durations = {{MicroSeconds(0.0f)}};
    m_draft_pipeline->raw_perf_metrics.m_inference_durations = {{MicroSeconds(0.0f)}};

    enable_mtp_hidden_state_pairing();
}

void ContinuousBatchingPipeline::MtpDecodingImpl::enable_mtp_hidden_state_pairing() {
    auto main_mtp_pipeline = std::dynamic_pointer_cast<ContinuousBatchingForMtpDecodingImpl>(m_main_pipeline);
    auto draft_mtp_pipeline = std::dynamic_pointer_cast<ContinuousBatchingForMtpDecodingImpl>(m_draft_pipeline);
    OPENVINO_ASSERT(main_mtp_pipeline && draft_mtp_pipeline,
                    "Internal error: expected MTP pipelines to be ContinuousBatchingForMtpDecodingImpl.");
    main_mtp_pipeline->set_hidden_state_export_needed(true);
    draft_mtp_pipeline->set_hidden_state_export_needed(true);
    draft_mtp_pipeline->set_hidden_state_import_needed(true);
    draft_mtp_pipeline->set_hidden_state_internal_needed(true);
    draft_mtp_pipeline->set_mtp_draft_positions_needed(true);
}

GenerationConfig ContinuousBatchingPipeline::MtpDecodingImpl::make_draft_generation_config(
    const GenerationConfig& config) {
    GenerationConfig draft_config = make_draft_sampling_params(config);
    if (draft_config.max_new_tokens == SIZE_MAX && draft_config.max_length == SIZE_MAX) {
        // The draft is stopped by the target, but ignore_eos requires a finite generation limit.
        draft_config.max_new_tokens = SIZE_MAX - 1;
    }
    return draft_config;
}

GenerationHandle ContinuousBatchingPipeline::MtpDecodingImpl::add_prepared_request(
    uint64_t request_id,
    const PreparedPrompt& prompt,
    const ov::genai::GenerationConfig& sampling_params) {
    validate_mtp_generation_config(sampling_params);

    std::lock_guard<std::mutex> lock(m_draft_generations_mutex);
    GenerationConfig draft_sampling_params = make_draft_generation_config(sampling_params);

    PreparedPrompt main_prompt = prompt;
    PreparedPrompt draft_prompt;
    if (m_model_input_type == ModelInputType::EMBEDDINGS) {
        draft_prompt.inputs = create_draft_input_embeds(prompt.inputs);
        OPENVINO_ASSERT(!m_main_pipeline->is_prefix_caching_enabled() ||
                            (prompt.prompt_ids.has_value() && prompt.prompt_ids->get_element_type() == ov::element::i64 &&
                             prompt.prompt_ids->get_size() == prompt.inputs.get_shape()[1]),
                        "MTP prefix caching requires built-in prompt preparation with one token ID per embedding");
    } else {
        main_prompt.inputs = InputsEmbedder::normalize_token_ids(prompt.inputs);
        draft_prompt.inputs = create_draft_input_ids(main_prompt.inputs);
    }

    OPENVINO_ASSERT(sampling_params.is_greedy_decoding() || !m_main_pipeline->is_prefix_caching_enabled() ||
                        !m_main_pipeline->has_linear_attention_cache(),
                    "MTP speculative decoding of models with linear-attention state supports greedy decoding only "
                    "when prefix caching is enabled; set enable_prefix_caching to false to use multinomial sampling.");

    if (m_model_input_type == ModelInputType::EMBEDDINGS && m_inputs_embedder) {
        if (!main_prompt.position_ids.has_value()) {
            main_prompt.position_ids = m_inputs_embedder->get_position_ids(prompt.inputs.get_shape()[1], 0);
        }
        if (m_draft_pipeline->has_mrope_position_ids()) {
            const auto& [positions, rope_delta] = *main_prompt.position_ids;
            draft_prompt.position_ids = PreparedPrompt::PositionIds{create_draft_position_ids(positions), rope_delta};
        }
    }

    // Use insert_or_assign, not insert: a finished prior request may leave a stale (stopped) handle
    // under the same request_id. insert() would be a no-op there, dropping the new handle as a
    // temporary whose destructor stops the freshly added draft request before it can draft.
    try {
        m_draft_generations.insert_or_assign(
            request_id,
            m_draft_pipeline->add_prepared_request(request_id, draft_prompt, draft_sampling_params));
        auto main_handle = m_main_pipeline->add_prepared_request(request_id, main_prompt, sampling_params);
        align_request_pair_processed_prefix(request_id);
        return main_handle;
    } catch (...) {
        discard_awaiting_request(request_id);
        throw;
    }
}

GenerationHandle ContinuousBatchingPipeline::MtpDecodingImpl::add_request(
    uint64_t request_id,
    const ov::Tensor& input_ids,
    const ov::genai::GenerationConfig& sampling_params,
    std::optional<ov::Tensor> prompt_ids,
    std::optional<std::unordered_map<std::string, ov::Tensor>> lm_extra_inputs) {
    PreparedPrompt prepared;
    prepared.inputs = input_ids;
    prepared.prompt_ids = std::move(prompt_ids);
    if (lm_extra_inputs.has_value()) {
        prepared.lm_extra_inputs = std::move(*lm_extra_inputs);
    }
    return add_prepared_request(request_id, prepared, sampling_params);
}

void ContinuousBatchingPipeline::MtpDecodingImpl::align_request_pair_processed_prefix(uint64_t request_id) {
    const auto main_group = m_main_pipeline->find_awaiting_request(request_id);
    const auto draft_group = m_draft_pipeline->find_awaiting_request(request_id);
    OPENVINO_ASSERT(main_group && draft_group, "MTP alignment requires both awaiting requests: ", request_id);
    draft_group->get_sequences().front()->set_prefix_cache_policy(draft_group->get_prompt_len(),
        [main_group](size_t length, size_t block_size) {
            return main_group->get_sequences().front()->get_hash(length + 1, block_size);
        });
    size_t ceiling = draft_group->get_prompt_len() - 1;
    while (true) {
        const size_t main_processed = m_main_pipeline->restore_awaiting_prefix(request_id, ceiling);
        const size_t draft_processed = m_draft_pipeline->restore_awaiting_prefix(request_id, main_processed);
        if (main_processed == draft_processed) {
            if (main_processed > 0) {
                GENAI_DEBUG("MTP paired prefix replay: request=%llu main=%zu draft=%zu",
                            static_cast<unsigned long long>(request_id), main_processed, draft_processed);
            }
            return;
        }
        OPENVINO_ASSERT(draft_processed < ceiling, "MTP prefix alignment must select an earlier checkpoint");
        ceiling = draft_processed;
    }
}

GenerationHandle ContinuousBatchingPipeline::MtpDecodingImpl::add_request(
    uint64_t request_id,
    const std::string& prompt,
    const ov::genai::GenerationConfig& sampling_params) {
    validate_mtp_generation_config(sampling_params);
    if (m_model_input_type == ModelInputType::TOKENS) {
        return add_request(request_id, m_tokenizer.encode(prompt).input_ids, sampling_params);
    }
    return ContinuousBatchingPipeline::IContinuousBatchingPipeline::add_request(request_id, prompt, {}, sampling_params);
}

std::vector<EncodedGenerationResult> ContinuousBatchingPipeline::MtpDecodingImpl::generate_prepared(
    const std::vector<PreparedPrompt>& prompts,
    const std::vector<GenerationConfig>& sampling_params,
    const StreamerVariant& streamer) {
    GenerateStrategy strategy;
    strategy.prepare_request = [](size_t,
                                  const PreparedPrompt& in_prompt,
                                  GenerationConfig& main_cfg,
                                  PreparedPrompt& main_prompt) {
        (void)main_cfg;
        main_prompt = in_prompt;
    };

    strategy.check_streaming = [](const std::shared_ptr<ThreadedStreamerWrapper>& streamer_ptr,
                                  const std::vector<PreparedPrompt>& prompts,
                                  const std::vector<GenerationConfig>& sampling_params) {
        OPENVINO_ASSERT(!streamer_ptr->has_callback() ||
                            (prompts.size() == 1 &&
                             (sampling_params[0].is_greedy_decoding() || sampling_params[0].is_multinomial())),
                        "MTP streaming only supports batch size=1 with greedy/multinomial decoding.");
    };
    strategy.start_timer = []() { return std::chrono::steady_clock::now(); };
    strategy.stop_timer = [](const TimePoint& start) {
        return PerfMetrics::get_microsec(std::chrono::steady_clock::now() - start);
    };

    return generate_common(this, prompts, sampling_params, streamer, strategy);
}
}  // namespace ov::genai

// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "mtp_strategy.hpp"

#include "openvino/pass/sdpa_to_paged_attention.hpp"

#include "circular_buffer_queue.hpp"
#include "continuous_batching/paged_attention_transformations.hpp"
#include "logger.hpp"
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

// Matches the llama.cpp --spec-draft-n-max default.
constexpr size_t MTP_DEFAULT_NUM_ASSISTANT_TOKENS = 3;

GenerationConfig with_default_num_assistant_tokens(GenerationConfig config) {
    if (!config.num_assistant_tokens.has_value() && config.assistant_confidence_threshold == 0.f) {
        config.num_assistant_tokens = MTP_DEFAULT_NUM_ASSISTANT_TOKENS;
    }
    return config;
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

ov::Tensor copy_tensor(const ov::Tensor& tensor) {
    ov::Tensor copy(tensor.get_element_type(), tensor.get_shape());
    tensor.copy_to(copy);
    return copy;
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

ov::Tensor ContinuousBatchingPipeline::MtpDecodingImpl::embed_prompt_ids(const ov::Tensor& input_ids) {
    const auto shape = input_ids.get_shape();
    OPENVINO_ASSERT(shape.size() == 2 && shape[0] == 1 && shape[1] > 0,
                    "MTP token input expects shape [1, seq_len], got ", shape);
    auto embedding_model = m_inputs_embedder->get_embedding_model();
    CircularBufferQueueElementGuard<EmbeddingsRequest> guard(embedding_model->get_request_queue().get());
    return copy_tensor(embedding_model->infer(guard.get(), input_ids));
}

ContinuousBatchingPipeline::MtpDecodingImpl::MtpDecodingImpl(const ov::genai::ModelDesc& main_model_desc,
                                                            const ov::genai::ModelDesc& draft_model_desc,
                                                            const std::shared_ptr<InputsEmbedder>& inputs_embedder) {
    auto main_model = main_model_desc.model;
    auto draft_model = draft_model_desc.model;
    OPENVINO_ASSERT(main_model && draft_model, "MTP requires both a main and a draft (MTP) model.");
    OPENVINO_ASSERT(inputs_embedder, "MTP requires a shared InputsEmbedder for the text embeddings model.");

    auto main_device = main_model_desc.device;
    std::string draft_device = draft_model_desc.device.empty() ? main_model_desc.device : draft_model_desc.device;
    ov::AnyMap draft_properties =
        draft_model_desc.properties.empty() ? main_model_desc.properties : draft_model_desc.properties;

    const Tokenizer& main_model_tokenizer = main_model_desc.tokenizer;
    const Tokenizer& draft_model_tokenizer = draft_model_desc.tokenizer;
    m_tokenizer = main_model_tokenizer;
    m_inputs_embedder = inputs_embedder;
    m_model_input_type = ModelInputType::EMBEDDINGS;
    m_embeddings_registry = std::make_shared<EmbeddingsRegistry>();

    // PA conversion must precede the MTP lm_head graft.
    bool allow_score_aggregation = true;
    bool allow_xattention = false;
    ov::pass::SDPAToPagedAttention(main_model_desc.scheduler_config.use_cache_eviction,
                                   main_model_desc.scheduler_config.use_cache_eviction,
                                   allow_score_aggregation,
                                   allow_xattention).run_on_model(main_model);
    ov::pass::SDPAToPagedAttention(false, false, allow_score_aggregation, allow_xattention).run_on_model(draft_model);

    utils::mtp::graft_lm_head_on_mtp(draft_model, main_model);
    utils::mtp::expose_last_hidden_state(main_model);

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

    m_main_pipeline = std::make_shared<ContinuousBatchingForMtpDecodingImpl>(main_model,
                                                                            inputs_embedder,
                                                                            main_model_tokenizer,
                                                                            main_model_desc.generation_config,
                                                                            main_scheduler_config,
                                                                            main_device,
                                                                            main_model_desc.properties,
                                                                            true);
    m_draft_pipeline = std::make_shared<ContinuousBatchingForMtpDecodingImpl>(draft_model,
                                                                             inputs_embedder,
                                                                             draft_model_tokenizer,
                                                                             draft_model_desc.generation_config,
                                                                             draft_scheduler_config,
                                                                             draft_device,
                                                                             draft_properties,
                                                                             false);

    // The main pipeline resolves EOS and stop tokens from the tokenizer; keep the user's assistant settings.
    m_generation_config = m_main_pipeline->get_config();
    m_generation_config.num_assistant_tokens = main_model_desc.generation_config.num_assistant_tokens;
    m_generation_config.assistant_confidence_threshold = main_model_desc.generation_config.assistant_confidence_threshold;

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

GenerationHandle ContinuousBatchingPipeline::MtpDecodingImpl::add_request(
    uint64_t request_id,
    const ov::Tensor& input_ids,
    const ov::genai::GenerationConfig& user_sampling_params,
    std::optional<ov::Tensor> prompt_ids,
    std::optional<std::unordered_map<std::string, ov::Tensor>> lm_extra_inputs) {
    const auto sampling_params = with_default_num_assistant_tokens(user_sampling_params);
    validate_mtp_generation_config(sampling_params);
    if (input_ids.get_element_type() == ov::element::i64) {
        OPENVINO_ASSERT(!m_main_pipeline->has_mrope_position_ids() && !m_draft_pipeline->has_mrope_position_ids(),
                        "MTP token-ID inputs are not supported for models with M-RoPE positions; use text prompts.");
        // Pre-tokenized input; both MTP models consume embeddings.
        if (!lm_extra_inputs.has_value()) {
            auto token_extra_inputs = m_inputs_embedder->get_token_prompt_lm_extra_inputs(input_ids);
            if (!token_extra_inputs.empty())
                lm_extra_inputs = std::move(token_extra_inputs);
        }
        return add_request(request_id,
                           embed_prompt_ids(input_ids),
                           sampling_params,
                           prompt_ids.has_value() ? prompt_ids : std::optional<ov::Tensor>(copy_tensor(input_ids)),
                           std::move(lm_extra_inputs));
    }

    std::lock_guard<std::mutex> lock(m_draft_generations_mutex);
    const auto input_shape = input_ids.get_shape();
    OPENVINO_ASSERT(input_shape.size() == 3 && input_shape[0] == 1 && input_shape[1] > 0,
                    "MTP draft input embeds expect shape [1, sequence length, hidden size].");
    OPENVINO_ASSERT((prompt_ids.has_value() && prompt_ids->get_element_type() == ov::element::i64 &&
                     prompt_ids->get_size() == input_shape[1]) || !m_main_pipeline->is_prefix_caching_enabled(),
                    "MTP prefix caching requires built-in prompt preparation with one token ID per embedding");
    if (input_shape[1] == 1) {
        // No draft context: run the target alone, without reserving verification windows.
        m_draft_generations.erase(request_id);
        auto target_only_params = sampling_params;
        target_only_params.num_assistant_tokens = 0;
        return m_main_pipeline->add_request(request_id, input_ids, target_only_params, prompt_ids, lm_extra_inputs);
    }
    const auto draft_sampling_params = make_draft_generation_config(sampling_params);
    const auto draft_input_embeds = create_draft_input_embeds(input_ids);
    // Use insert_or_assign, not insert: a finished prior request may leave a stale (stopped) handle
    // under the same request_id. insert() would be a no-op there, dropping the new handle as a
    // temporary whose destructor stops the freshly added draft request before it can draft.
    // ContinuousBatchingImpl::add_request() reads prompt positions from the shared embedder,
    // ModelRunner uses them only for a draft with M-RoPE position_ids, other drafts get sequential positions.
    ov::Tensor main_position_ids;
    if (m_draft_pipeline->has_mrope_position_ids()) {
        main_position_ids = m_inputs_embedder->get_position_ids(input_ids.get_shape()[1], 0).first;
    }
    try {
        if (main_position_ids) {
            m_inputs_embedder->set_position_ids(create_draft_position_ids(main_position_ids));
        }
        m_draft_generations.insert_or_assign(request_id, m_draft_pipeline->add_request(request_id, draft_input_embeds, draft_sampling_params));
        if (main_position_ids) {
            m_inputs_embedder->set_position_ids(main_position_ids);
        }
        auto main_handle = m_main_pipeline->add_request(request_id, input_ids, sampling_params, prompt_ids, lm_extra_inputs);
        align_request_pair_processed_prefix(request_id);
        return main_handle;
    } catch (...) {
        if (main_position_ids) {
            m_inputs_embedder->set_position_ids(main_position_ids);
        }
        discard_awaiting_request(request_id);
        throw;
    }
}

void ContinuousBatchingPipeline::MtpDecodingImpl::validate_awaiting_requests(
    const std::vector<SequenceGroup::Ptr>& main_awaiting_requests,
    const std::vector<SequenceGroup::Ptr>& draft_awaiting_requests) const {
    const size_t expected_draft_requests =
        std::count_if(main_awaiting_requests.begin(), main_awaiting_requests.end(), [](const SequenceGroup::Ptr& request) {
            return request->get_prompt_len() > 1;
        });
    OPENVINO_ASSERT(draft_awaiting_requests.size() == expected_draft_requests,
                    "MTP draft queue must contain one request per main prompt longer than one token.");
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
    const ov::genai::GenerationConfig& user_sampling_params) {
    const auto sampling_params = with_default_num_assistant_tokens(user_sampling_params);
    validate_mtp_generation_config(sampling_params);

    // Text-only serving path.
    ov::genai::VLMPerfMetrics metrics;
    ov::Tensor inputs_embeds;
    ov::Tensor prompt_ids;
    std::unordered_map<std::string, ov::Tensor> lm_extra_inputs;
    {
        std::lock_guard<std::mutex> lock(m_embeddings_mutex);
        m_inputs_embedder->set_prompt_formatting(
            sampling_params.apply_chat_template ? PromptFormatting::NeedsTemplate : PromptFormatting::Raw);
        const size_t previous_tokens = m_inputs_embedder->get_cache_state().get_state().size();
        const std::vector<ov::genai::EncodedImage> no_images;
        // add_request() takes no audio. Normalizing with none still rejects an <ov_genai_audio_N> tag,
        // which would otherwise reach the model as plain text.
        const auto [unified_prompt, image_sequence, video_sequence, unused_audio_sequence] =
            m_inputs_embedder->normalize_prompt(prompt, 0, 0, 0, no_images, {}, {});
        inputs_embeds = m_inputs_embedder->get_inputs_embeds(unified_prompt, no_images, metrics, true, image_sequence);
        const auto& cached_ids = m_inputs_embedder->get_cache_state().get_state();
        OPENVINO_ASSERT(cached_ids.size() >= previous_tokens, "MTP prompt preparation cannot shrink token history");
        prompt_ids = ov::Tensor(ov::element::i64, {1, cached_ids.size() - previous_tokens});
        std::copy(cached_ids.begin() + previous_tokens, cached_ids.end(), prompt_ids.data<int64_t>());
        const auto [position_ids, rope_delta] = m_inputs_embedder->get_position_ids(inputs_embeds.get_shape()[1], 0);
        m_inputs_embedder->set_position_ids(position_ids);
        if (rope_delta.has_value()) {
            m_inputs_embedder->set_rope_delta(*rope_delta);
        }
        lm_extra_inputs = m_inputs_embedder->get_lm_extra_inputs();
        return add_request(request_id, inputs_embeds, sampling_params, prompt_ids, std::move(lm_extra_inputs));
    }
}

std::vector<EncodedGenerationResult> ContinuousBatchingPipeline::MtpDecodingImpl::generate(
    const std::vector<ov::Tensor>& input_ids,
    const std::vector<GenerationConfig>& sampling_params,
    const StreamerVariant& streamer,
    const std::optional<std::vector<std::pair<ov::Tensor, std::optional<int64_t>>>>& position_ids,
    const std::optional<std::vector<ov::Tensor>>& prompt_ids,
    const std::optional<std::vector<std::unordered_map<std::string, ov::Tensor>>>& lm_extra_inputs_list) {
    GenerateStrategy strategy;
    strategy.prepare_request = [](size_t,
                                  const ov::Tensor& in_embeds,
                                  GenerationConfig& main_cfg,
                                  ov::Tensor& main_in) {
        (void)main_cfg;
        main_in = in_embeds;
    };

    strategy.check_streaming = [](const std::shared_ptr<ThreadedStreamerWrapper>& streamer_ptr,
                                  const std::vector<ov::Tensor>& input_ids,
                                  const std::vector<GenerationConfig>& sampling_params) {
        OPENVINO_ASSERT(!streamer_ptr->has_callback() ||
                            (input_ids.size() == 1 &&
                             (sampling_params[0].is_greedy_decoding() || sampling_params[0].is_multinomial())),
                        "MTP streaming only supports batch size=1 with greedy/multinomial decoding.");
    };
    strategy.start_timer = []() { return std::chrono::steady_clock::now(); };
    strategy.stop_timer = [](const TimePoint& start) {
        return PerfMetrics::get_microsec(std::chrono::steady_clock::now() - start);
    };

    // generate_common threads position_ids / lm_extra_inputs to the main pipeline
    // (priming the shared embedder's M-RoPE positions) via self->add_request(); the MTP draft ignores
    // them (sequential positions, no VLM inputs) inside MtpDecodingImpl::add_request.
    return generate_common(this, input_ids, sampling_params, streamer, position_ids,
                           prompt_ids, lm_extra_inputs_list, strategy);
}
}  // namespace ov::genai

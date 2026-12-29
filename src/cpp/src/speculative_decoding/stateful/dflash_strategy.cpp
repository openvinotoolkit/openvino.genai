// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "dflash_strategy.hpp"

#include <algorithm>
#include <chrono>

#include "logger.hpp"
#include "openvino/genai/generation_handle.hpp"
#include "openvino/openvino.hpp"
#include "speculative_decoding/dflash_model_transforms.hpp"
#include "speculative_decoding/eagle3_model_transforms.hpp"

namespace ov {
namespace genai {
namespace {

constexpr size_t MIN_RESPONSE_LEN = 256;

void set_default(ov::AnyMap& properties, const std::string& key, const ov::Any& value) {
    properties.insert({key, value});
}

// The last `rows` rows of a [1, length, width] tensor as f32; NPUW pads multi-token outputs on the left.
ov::Tensor last_rows_f32(const ov::Tensor& tensor, size_t rows) {
    const auto shape = tensor.get_shape();
    OPENVINO_ASSERT(shape.size() == 3 && shape[0] == 1 && shape[1] >= rows, "Unexpected output shape ", shape);
    const size_t width = shape[2];
    ov::Tensor result(ov::element::f32, {1, rows, width});
    ov::Tensor(tensor, ov::Coordinate{0, shape[1] - rows, 0}, ov::Coordinate{1, shape[1], width}).copy_to(result);
    return result;
}

ov::Tensor int64_row(size_t length, int64_t first, int64_t step = 1) {
    ov::Tensor tensor(ov::element::i64, {1, length});
    for (size_t i = 0; i < length; ++i) {
        tensor.data<int64_t>()[i] = first + step * static_cast<int64_t>(i);
    }
    return tensor;
}

void set_beam_idx(ov::InferRequest& request, const ov::CompiledModel& model) {
    for (const auto& input : model.inputs()) {
        if (input.get_names().count("beam_idx")) {
            ov::Tensor beam_idx(ov::element::i32, {1});
            beam_idx.data<int32_t>()[0] = 0;
            request.set_tensor("beam_idx", beam_idx);
        }
    }
}

}  // namespace

StatefulDFlash::StatefulDFlash(const std::shared_ptr<ov::Model>& target,
                               ov::AnyMap target_properties,
                               const utils::KVAxesPosition& kv_pos,
                               ModelDesc draft,
                               EmbeddingsModel::Ptr embedding)
    : m_embedding(std::move(embedding)) {
    OPENVINO_ASSERT(m_embedding, "DFlash on NPU needs the text embeddings model");
    OPENVINO_ASSERT(draft.device.find("NPU") != std::string::npos, "The DFlash draft must run on NPU as well");
    auto draft_properties = draft.properties;
    auto info = utils::dflash::extract_dflash_info_from_config(draft_properties);
    OPENVINO_ASSERT(info.dflash_mode, "Only DFlash draft models are supported by VLMPipeline on NPU");
    OPENVINO_ASSERT(info.markov_head_computation && !utils::dflash::is_markov_step(info.markov_head_computation),
                    "DFlash on NPU needs a draft with a Markov head candidate scorer");
    OPENVINO_ASSERT(draft.model->has_rt_info({"dflash", "block_size"}), "DFlash draft is missing dflash/block_size");
    m_block_size = std::stoul(draft.model->get_rt_info<std::string>({"dflash", "block_size"}));
    m_mask_token_id = info.mask_token_id;
    m_candidate_offset = info.candidate_position_offset;
    auto core = utils::singleton_core();

    // Target: the draft's layers as an extra output, a tree mask input, and multi-token verification in NPUW.
    auto target_model = target;
    const auto lm_head = utils::dflash::make_target_lm_head_model(target_model, m_block_size - 1);
    const auto locators = utils::dflash::resolve_target_hidden_state_locators(target_model, info.target_layer_ids);
    utils::dflash::expose_target_hidden_states(target_model, locators, info.target_layer_ids);
    utils::eagle3::apply_eagle3_attention_mask_transform(target_model);
    // Both graphs are edited before the long target compile, so that graph errors show early.
    auto draft_model = draft.model;
    utils::dflash::scale_draft_inputs_embeds(draft_model, info.input_embedding_scale);
    utils::dflash::make_draft_block_static(draft_model, m_block_size);

    set_default(target_properties, "MIN_RESPONSE_LEN", static_cast<int64_t>(MIN_RESPONSE_LEN));
    set_default(target_properties, "NPUW_EAGLE", std::string{"TRUE"});
    set_default(target_properties, "NPUW_LLM_MAX_GENERATION_TOKEN_LEN", static_cast<uint32_t>(m_block_size));
    set_default(target_properties, "NPUW_SLICE_OUT", std::string{"NO"});
    utils::KVDesc kv_desc;
    std::tie(m_compiled_target, kv_desc) = utils::compile_decoder_for_npu(target_model, target_properties, kv_pos);
    m_target = m_compiled_target.create_infer_request();

    // Draft: same KV size, and a generate window of up to block_size context rows plus the block.
    const size_t draft_window = 2 * m_block_size;
    m_max_prompt_len = kv_desc.max_prompt_len;
    m_target_capacity = kv_desc.max_prompt_len + kv_desc.min_response_len - m_block_size;
    m_draft_capacity = kv_desc.max_prompt_len + kv_desc.min_response_len - draft_window;
    set_default(draft_properties, "NPU_USE_NPUW", std::string{"YES"});
    set_default(draft_properties, "NPUW_LLM", std::string{"YES"});
    set_default(draft_properties, "NPUW_EAGLE", std::string{"TRUE"});
    set_default(draft_properties, "NPUW_LLM_BATCH_DIM", static_cast<uint32_t>(kv_pos.batch));
    set_default(draft_properties, "NPUW_LLM_SEQ_LEN_DIM", static_cast<uint32_t>(kv_pos.seq_len));
    set_default(draft_properties, "NPUW_LLM_MAX_PROMPT_LEN", kv_desc.max_prompt_len);
    set_default(draft_properties, "NPUW_LLM_MIN_RESPONSE_LEN", kv_desc.min_response_len);
    set_default(draft_properties, "NPUW_LLM_MAX_GENERATION_TOKEN_LEN", static_cast<uint32_t>(draft_window));
    // The prefill takes the whole prompt in one chunk.
    set_default(draft_properties, "NPUW_LLM_PREFILL_CHUNK_SIZE", kv_desc.max_prompt_len);
    set_default(draft_properties, "NPUW_SLICE_OUT", std::string{"NO"});
    if (const auto turbo = target_properties.find("NPU_TURBO"); turbo != target_properties.end()) {
        set_default(draft_properties, "NPU_TURBO", turbo->second);
    }
    // With FUNCALL_FOR_ALL the generate step of this draft is several times slower.
    set_default(draft_properties, "NPUW_LLM_GENERATE_CONFIG", ov::AnyMap{{"NPUW_FUNCALL_FOR_ALL", "NO"}});
    m_draft = core.compile_model(draft_model, "NPU", draft_properties).create_infer_request();

    ov::AnyMap lm_head_properties;
    if (const auto cache = draft_properties.find("NPUW_CACHE_DIR"); cache != draft_properties.end()) {
        lm_head_properties["CACHE_DIR"] = cache->second;
    }
    m_lm_head = core.compile_model(lm_head, "NPU", lm_head_properties).create_infer_request();
    // The Markov head hangs the NPU, so it runs on CPU.
    m_markov = core.compile_model(info.markov_head_computation, "CPU").create_infer_request();
}

ov::Tensor StatefulDFlash::embed(const std::vector<int64_t>& token_ids) {
    ov::Tensor ids(ov::element::i64, {1, token_ids.size()}, const_cast<int64_t*>(token_ids.data()));
    CircularBufferQueueElementGuard<EmbeddingsRequest> guard(m_embedding->get_request_queue().get());
    const ov::Tensor embeds = m_embedding->infer(guard.get(), ids);
    ov::Tensor copy(embeds.get_element_type(), embeds.get_shape());
    embeds.copy_to(copy);
    return copy;
}

StatefulDFlash::TargetOutput StatefulDFlash::run_target(const ov::Tensor& embeds, size_t start) {
    const size_t rows = embeds.get_shape().at(1);
    // The tree of a speculative step is a chain: each drafted token sees itself and the ones before it.
    const bool tree = rows > 1 && start > 0;
    const auto mask_port = m_compiled_target.input("eagle_tree_mask");
    ov::Tensor tree_mask(ov::element::f32, tree ? ov::Shape{1, 1, rows, rows} : ov::Shape{1, 1, 1, 1});
    for (size_t i = 0; i < tree_mask.get_size(); ++i) {
        tree_mask.data<float>()[i] = tree && i % rows > i / rows ? -std::numeric_limits<float>::infinity() : 0.0f;
    }
    ov::Tensor typed_mask(mask_port.get_element_type(), tree_mask.get_shape());
    tree_mask.copy_to(typed_mask);
    m_target.set_tensor("inputs_embeds", embeds);
    m_target.set_tensor("attention_mask", int64_row(start + rows, 1, 0));
    m_target.set_tensor("position_ids", int64_row(rows, static_cast<int64_t>(start)));
    m_target.set_tensor("eagle_tree_mask", typed_mask);
    set_beam_idx(m_target, m_compiled_target);
    m_target.infer();

    // A prefill returns logits for its last rows only, but hidden states for the whole prompt.
    const ov::Tensor logits = m_target.get_tensor("logits");
    return {last_rows_f32(logits, std::min<size_t>(rows, logits.get_shape().at(1))),
            last_rows_f32(m_target.get_tensor("last_hidden_state"), rows)};
}

ov::Tensor StatefulDFlash::run_draft(const ov::Tensor& context, const ov::Tensor& block_embeds) {
    const size_t context_rows = context ? context.get_shape()[1] : 0;
    const size_t block_rows = block_embeds ? block_embeds.get_shape()[1] : 0;
    const size_t rows = context_rows + block_rows;
    const auto& model = m_draft.get_compiled_model();
    const size_t hidden_width = model.input("hidden_states").get_partial_shape()[2].get_length();
    const size_t embed_width = model.input("inputs_embeds").get_partial_shape()[2].get_length();

    ov::Tensor embeds(ov::element::f32, {1, rows, embed_width});
    ov::Tensor hidden(ov::element::f32, {1, rows, hidden_width});
    std::fill_n(embeds.data<float>(), embeds.get_size(), 0.0f);
    std::fill_n(hidden.data<float>(), hidden.get_size(), 0.0f);
    if (context_rows) {
        std::copy_n(context.data<const float>(), context.get_size(), hidden.data<float>());
    }
    if (block_rows) {
        const ov::Tensor block = last_rows_f32(block_embeds, block_rows);
        std::copy_n(block.data<const float>(), block.get_size(), embeds.data<float>() + context_rows * embed_width);
    }
    ov::Tensor token_type_ids = int64_row(rows, 0, 0);
    std::fill_n(token_type_ids.data<int64_t>() + context_rows, block_rows, 1);

    m_draft.set_tensor("inputs_embeds", embeds);
    m_draft.set_tensor("hidden_states", hidden);
    m_draft.set_tensor("attention_mask", int64_row(m_draft_filled + rows, 1, 0));
    // NPUW drops the block rows of the previous call, since these positions start before them.
    m_draft.set_tensor("position_ids", int64_row(rows, static_cast<int64_t>(m_draft_filled)));
    m_draft.set_tensor("token_type_ids", token_type_ids);
    set_beam_idx(m_draft, model);
    m_draft.infer();
    m_draft_filled += context_rows;
    return block_rows ? last_rows_f32(m_draft.get_tensor("last_hidden_state"), block_rows) : ov::Tensor{};
}

std::vector<int64_t> StatefulDFlash::draft_candidates(const ov::Tensor& context, int64_t anchor) {
    std::vector<int64_t> block(m_block_size, m_mask_token_id);
    block[0] = anchor;
    const ov::Tensor block_embeds = embed(block);
    ov::Tensor pending = context;
    if (m_draft_filled == 0) {
        // The first call of a sequence is the prefill; the block goes to generate, which sees it bidirectionally.
        run_draft(pending, {});
        pending = ov::Tensor{};
    }
    const ov::Tensor states = run_draft(pending, block_embeds);

    const size_t num_rows = m_block_size - 1;
    const size_t width = states.get_shape()[2];
    ov::Tensor hidden(ov::element::f32, {num_rows, width});
    std::copy_n(states.data<const float>() + m_candidate_offset * width, hidden.get_size(), hidden.data<float>());
    m_lm_head.set_tensor("hidden", hidden);
    m_lm_head.infer();

    m_markov.set_tensor("draft_logits", m_lm_head.get_tensor("logits"));
    for (const auto& input : m_markov.get_compiled_model().inputs()) {
        if (input.get_names().count("draft_hidden_states")) {
            m_markov.set_tensor("draft_hidden_states", hidden);
        }
    }
    ov::Tensor anchor_ids(ov::element::i64, {1});
    anchor_ids.data<int64_t>()[0] = anchor;
    ov::Tensor begins(ov::element::i64, {2});
    begins.data<int64_t>()[0] = 0;
    begins.data<int64_t>()[1] = static_cast<int64_t>(num_rows);
    m_markov.set_tensor("anchor_token_ids", anchor_ids);
    m_markov.set_tensor("subsequence_begins", begins);
    m_markov.infer();

    // Greedy walk: each row picks the best candidate given the one picked in the row before.
    const ov::Tensor scores = m_markov.get_tensor("edge_scores");
    const ov::Tensor candidate_ids = m_markov.get_tensor("candidate_ids");
    const size_t top_k = candidate_ids.get_shape()[1];
    const float* score = scores.data<const float>();
    const int64_t* ids = candidate_ids.data<const int64_t>();
    std::vector<int64_t> path;
    size_t previous = 0;
    for (size_t row = 0; row < num_rows; ++row) {
        const float* row_scores = score + (row * top_k + previous) * top_k;
        size_t best = 0;
        for (size_t j = 1; j < top_k; ++j) {
            if (row_scores[j] > row_scores[best] ||
                (row_scores[j] == row_scores[best] && ids[row * top_k + j] < ids[row * top_k + best])) {
                best = j;
            }
        }
        previous = best;
        path.push_back(ids[row * top_k + best]);
    }
    return path;
}

utils::GenerationFinishInfo StatefulDFlash::generate(const ov::Tensor& inputs_embeds,
                                                     const SequenceGroup::Ptr& sequence_group,
                                                     Sampler& sampler,
                                                     const std::shared_ptr<StreamerBase>& streamer) {
    const GenerationConfig& config = sequence_group->get_sampling_parameters();
    OPENVINO_ASSERT(config.is_greedy_decoding(), "DFlash on NPU supports greedy decoding only");
    OPENVINO_ASSERT(config.num_return_sequences == 1, "DFlash on NPU supports num_return_sequences 1 only");
    OPENVINO_ASSERT(config.assistant_confidence_threshold == 0.0f,
                    "DFlash on NPU does not support assistant_confidence_threshold");
    OPENVINO_ASSERT(inputs_embeds.get_shape().at(0) == 1, "DFlash on NPU supports batch size 1 only");
    const size_t prompt_len = inputs_embeds.get_shape().at(1);
    const size_t max_drafted = std::min(config.num_assistant_tokens.value_or(m_block_size - 1), m_block_size - 1);
    const auto sequence = sequence_group->get_running_sequences().at(0);

    GenerationHandle handle = std::make_shared<GenerationHandleImpl>(sequence_group->get_generation_stream(), config);
    const auto stream_tokens = [&]() {
        if (!streamer || !handle->can_read()) {
            return;
        }
        const auto outputs = handle->read();
        if (outputs.empty()) {
            return;
        }
        const auto status = streamer->write(outputs.begin()->second.generated_ids);
        if (status == StreamingStatus::TOOL_CALL_STOP) {
            handle->stop(GenerationFinishReason::TOOL_CALL);
        } else if (status == StreamingStatus::CANCEL) {
            handle->cancel();
        } else if (status == StreamingStatus::STOP) {
            handle->stop();
        }
    };

    utils::GenerationFinishInfo finish_info;
    auto& metrics = finish_info.results.perf_metrics.raw_metrics;
    metrics.m_inference_durations = {{MicroSeconds(0.0f)}};
    const auto record_inference = [&](const std::chrono::steady_clock::time_point& start) {
        const auto duration = PerfMetrics::get_microsec(std::chrono::steady_clock::now() - start);
        metrics.m_inference_durations[0] += MicroSeconds(duration);
        metrics.m_token_infer_durations.emplace_back(duration);
    };
    // The sampler checks the drafted tokens already appended to the sequence against the target's logits.
    const auto sample = [&](const ov::Tensor& logits, size_t scheduled, size_t num_drafted) {
        const auto start = std::chrono::steady_clock::now();
        sequence_group->schedule_tokens(scheduled);
        sequence_group->set_output_seq_len(num_drafted + 1);
        sequence_group->set_num_validated_tokens(num_drafted);
        const size_t previous_len = sequence->get_generated_len() - num_drafted;
        const auto output = sampler.sample({sequence_group},
                                           last_rows_f32(logits, num_drafted + 1),
                                           /*is_validation_mode_enabled=*/true);
        metrics.m_sampling_durations.emplace_back(PerfMetrics::get_microsec(std::chrono::steady_clock::now() - start));
        metrics.m_new_token_times.emplace_back(std::chrono::steady_clock::now());
        // Kept tokens only: a stop string can remove drafted tokens, and also ones of earlier steps.
        const size_t len = sequence->get_generated_len();
        metrics.m_batch_sizes.emplace_back(len > previous_len ? len - previous_len : 0);
        stream_tokens();
        return output;
    };
    const auto is_done = [&]() {
        return sequence_group->has_finished() || sequence_group->handle_stopped() || sequence_group->handle_cancelled();
    };

    m_draft_filled = 0;
    auto start = std::chrono::steady_clock::now();
    auto output = run_target(inputs_embeds, 0);
    record_inference(start);
    ov::Tensor pending = output.hidden;
    sample(output.logits, prompt_len, 0);

    size_t steps = 0, drafted = 0, accepted = 0;
    while (!is_done()) {
        const size_t num_generated = sequence->get_generated_len();
        const size_t position = prompt_len + num_generated - 1;
        if (position >= m_target_capacity) {
            sequence->set_status(SequenceStatus::OUT_OF_MEMORY);
            sequence_group->notify_handle();
            break;
        }
        const int64_t anchor = sequence->get_generated_ids().back();
        start = std::chrono::steady_clock::now();
        std::vector<int64_t> candidates;
        const size_t limit = std::min(
            {max_drafted, sequence_group->get_max_new_tokens() - num_generated - 1, m_target_capacity - position - 1});
        // The draft's cache ends earlier than the target's, which finishes the last tokens alone.
        if (limit > 0 && position + m_block_size <= m_draft_capacity) {
            candidates = draft_candidates(pending, anchor);
            candidates.resize(limit);
        }
        std::vector<int64_t> verify{anchor};
        verify.insert(verify.end(), candidates.begin(), candidates.end());
        output = run_target(embed(verify), position);
        record_inference(start);
        for (const auto token : candidates) {
            sequence->append_token(token, 0.0f);
        }
        const auto sampled = sample(output.logits, verify.size(), candidates.size());
        ++steps;
        drafted += candidates.size();
        if (const auto window = sampled.validated_windows.find(sequence_group->get_request_id());
            window != sampled.validated_windows.end()) {
            accepted += window->second.num_accepted;
        }
        if (is_done()) {
            break;
        }
        // Only the rows of the anchor and the accepted tokens stay; NPUW drops the rest on the next call.
        const size_t kept = sequence->get_generated_len() - num_generated;
        const size_t width = output.hidden.get_shape()[2];
        pending = ov::Tensor(ov::element::f32, {1, kept, width});
        std::copy_n(output.hidden.data<const float>(), pending.get_size(), pending.data<float>());
    }
    stream_tokens();
    if (streamer) {
        streamer->end();
    }
    GENAI_INFO("DFlash NPU: %zu target steps, %zu of %zu drafted tokens accepted", steps, accepted, drafted);

    finish_info.streaming_finish_status = sequence_group->get_generation_stream()->get_status();
    const auto stream_finish_reason = sequence_group->get_generation_stream()->get_finish_reason();
    for (const auto& finished : sequence_group->get_finished_sequences()) {
        auto finish_reason = finished->get_finish_reason();
        if (finish_reason == GenerationFinishReason::NONE && sequence_group->handle_stopped()) {
            finish_reason = stream_finish_reason;
        }
        finish_info.results.tokens.push_back(finished->get_generated_ids());
        finish_info.results.scores.push_back(finished->get_cumulative_log_prob());
        finish_info.results.finish_reasons.push_back(finish_reason);
        finish_info.results.top_logprobs.push_back(finished->get_top_logprobs());
        finish_info.results.token_id_logprobs.push_back(finished->get_token_id_logprobs());
    }
    sampler.clear_request_info(sequence_group->get_request_id());
    return finish_info;
}

}  // namespace genai
}  // namespace ov

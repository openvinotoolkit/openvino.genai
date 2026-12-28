// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <numeric>
#include <vector>

#include "utils.hpp"
#include "lm_encoding.hpp"
#include "continuous_batching/step_hook.hpp"
#include "logger.hpp"
#include "openvino/genai/perf_metrics.hpp"
#include "openvino/genai/streamer_base.hpp"

namespace {

/**
 * Set position ids tensor data for next token inference based on provided attention mask
 * Supports multi batch
 * Supports sparse attention_mask
 */
void update_position_ids(ov::Tensor&& position_ids, const ov::Tensor&& attention_mask) {
    const size_t batch_size = attention_mask.get_shape().at(0);
    const size_t sequence_length = attention_mask.get_shape().at(1);
    position_ids.set_shape({batch_size, 1});

    for (size_t batch = 0; batch < batch_size; batch++) {
        auto mask_start = attention_mask.data<int64_t>() + batch * sequence_length;
        position_ids.data<int64_t>()[batch] = std::accumulate(mask_start, mask_start + sequence_length - 1, 0);
    }
}

void update_3d_position_ids(ov::Tensor&& position_ids, const ov::Tensor& attention_mask, const int64_t rope_delta) {
    constexpr size_t thw_dim_size = 3;
    constexpr size_t text_thw_dim_size = 4;
    
    const size_t batch_size = attention_mask.get_shape().at(0);
    const size_t sequence_length = attention_mask.get_shape().at(1);
    const size_t dim_0_size = position_ids.get_shape().at(0);

    OPENVINO_ASSERT(dim_0_size == thw_dim_size || dim_0_size == text_thw_dim_size,
        "Unsupported first dimension in 3D position ids: ", dim_0_size);

    position_ids.set_shape({dim_0_size, batch_size, 1});
    int64_t* position_ids_data = position_ids.data<int64_t>();

    const int64_t vision_position_id = static_cast<int64_t>(sequence_length) - 1 + rope_delta;

    // For THW-only layout, all dims use vision_position_id.
    // For text + THW layout (e.g. Qwen3.5), text position id (without rope_delta) is prepended to dim 0.
    const size_t vision_dim_idx = (dim_0_size == text_thw_dim_size) ? 1 : 0;

    if (dim_0_size == text_thw_dim_size) {
        const int64_t text_position_id = static_cast<int64_t>(sequence_length) - 1;
        for (size_t batch = 0; batch < batch_size; ++batch) {
            position_ids_data[batch] = text_position_id;
        }
    }

    for (size_t dim = vision_dim_idx; dim < dim_0_size; ++dim) {
        for (size_t batch = 0; batch < batch_size; ++batch) {
            position_ids_data[dim * batch_size + batch] = vision_position_id;
        }
    }
}

void update_attention_mask_with_beams(ov::Tensor&& attention_mask, std::vector<int32_t> next_beams) {
    ov::Tensor original_mask{ov::element::i64, attention_mask.get_shape()};
    ov::Shape original_shape = original_mask.get_shape();
    attention_mask.copy_to(original_mask);

    ov::Shape new_shape{next_beams.size(), original_mask.get_shape().at(1) + 1};
    attention_mask.set_shape(new_shape);

    for (size_t beam_id = 0; beam_id < next_beams.size(); beam_id++) {
        const size_t original_prompt_offset = next_beams.at(beam_id) * original_shape.at(1);
        const size_t result_prompt_offset = beam_id * new_shape.at(1);

        int64_t* dest = attention_mask.data<int64_t>() + result_prompt_offset;
        const int64_t* src = original_mask.data<int64_t>() + original_prompt_offset;

        std::memcpy(dest, src, original_shape.at(1) * sizeof(int64_t));
        attention_mask.data<int64_t>()[result_prompt_offset + new_shape.at(1) - 1] = 1;
    }
}
}

namespace ov {
namespace genai {

void fill_ngram_history(
    const ov::Tensor& prompt_ngram_history,
    const TokenIds& generated_ids,
    const size_t generated_offset,
    int64_t* dst
) {
    OPENVINO_ASSERT(prompt_ngram_history.get_element_type() == ov::element::i64,
        "ngram_history must have element type i64, got ", prompt_ngram_history.get_element_type());
    const size_t ngram_history_size = prompt_ngram_history.get_size();
    const int64_t* prompt_ngram_history_data = prompt_ngram_history.data<const int64_t>();
    // Window [generated_offset, generated_offset + ngram_history_size) of prompt_ngram_history followed by generated_ids
    for (size_t i = 0; i < ngram_history_size; ++i) {
        const size_t index = generated_offset + i;
        dst[i] = index < ngram_history_size
            ? prompt_ngram_history_data[index]
            : generated_ids.at(index - ngram_history_size);
    }
}

ov::genai::utils::GenerationFinishInfo get_lm_encoded_results(
    ov::InferRequest& m_llm,
    const ov::Tensor& input_ids,
    const ov::Tensor& attention_mask,
    const std::shared_ptr<StreamerBase>& streamer_ptr,
    Sampler& sampler,
    std::vector<SequenceGroup::Ptr> sequence_groups,
    std::optional<ov::Tensor> position_ids,
    utils::CacheState& cache_state,
    EmbeddingsModel::Ptr m_embedding,
    std::optional<int64_t> rope_delta,
    const size_t max_kv_cache_size,
    const bool use_intermediate_remote_tensor,
    const std::unordered_map<std::string, ov::Tensor>& lm_extra_inputs,
    std::function<ov::Tensor(const ov::Tensor& new_input_ids)> per_layer_embeddings_callback,
    std::function<ov::Tensor(const ov::Tensor& input_ids, const ov::Tensor& ngram_history)> ngram_embeddings_callback,
    IStepHook* step_hook
) try {
    OPENVINO_ASSERT(!step_hook || (sequence_groups.size() == 1 && sequence_groups.front()->get_step_state() &&
                                   sequence_groups.front()->num_total_seqs() == 1 && m_embedding),
                    "SDPA step hooks require a single sequence with embeddings and request state");
    std::vector<GenerationHandle> generations;
    for (SequenceGroup::Ptr sequence_group : sequence_groups) {
        generations.push_back(std::make_shared<GenerationHandleImpl>(sequence_group->get_generation_stream(), sequence_group->get_sampling_parameters()));
    }

    auto active_sequence_groups{sequence_groups};

    auto stream_generated_tokens = [&streamer_ptr, &generations, &active_sequence_groups]() {
        GenerationHandle& handle = generations.at(0);
        if (streamer_ptr && handle->can_read()) {
            std::unordered_map<uint64_t, GenerationOutput> generation_outputs = handle->read();
            OPENVINO_ASSERT(generation_outputs.size() <= 1);
            if (!generation_outputs.empty()) {
                auto streaming_status = streamer_ptr->write(generation_outputs.begin()->second.generated_ids);
                if (streaming_status == ov::genai::StreamingStatus::TOOL_CALL_STOP) {
                    handle->stop(ov::genai::GenerationFinishReason::TOOL_CALL);
                } else if (streaming_status == ov::genai::StreamingStatus::CANCEL) {
                    handle->cancel();
                } else if (streaming_status == ov::genai::StreamingStatus::STOP) {
                    handle->stop();
                }
            }
        }
    };

    auto free_non_running_requests = [&active_sequence_groups, max_kv_cache_size, step_hook]() {
        for (auto& sg : active_sequence_groups) {
            for (auto& seq : sg->get_sequences()) {
                if (sg->get_prompt_len() + seq->get_generated_len() - 1 == max_kv_cache_size) {
                    seq->set_status(SequenceStatus::OUT_OF_MEMORY);
                    if (step_hook) {
                        sg->notify_handle_oom();
                    }
                }
            }
        }
        auto removed_it = std::remove_if(active_sequence_groups.begin(), active_sequence_groups.end(),
            [](SequenceGroup::Ptr sg) -> bool {
                return sg->has_finished() || sg->handle_stopped() || sg->handle_cancelled();
            });
        active_sequence_groups.erase(removed_it, active_sequence_groups.end());
    };

    ov::Shape prompts_shape = input_ids.get_shape();
    const size_t batch_size = prompts_shape[0];

    ov::Tensor prompt_ngram_history;
    if (ngram_embeddings_callback) {
        const auto ngram_history_it = lm_extra_inputs.find("ngram_history");
        OPENVINO_ASSERT(ngram_history_it != lm_extra_inputs.end(),
            "ngram_history extra input is required to compute ngram embeddings of generated tokens");
        prompt_ngram_history = ngram_history_it->second;
    }

    // Initialize results and performance metrics.

    ov::genai::utils::GenerationFinishInfo finish_info;
    auto& raw_perf_counters = finish_info.results.perf_metrics.raw_metrics;
    raw_perf_counters.m_inference_durations = {{ MicroSeconds(0.0f) }};

    // Initialize inputs

    if (m_embedding) {
        m_llm.set_tensor("inputs_embeds", input_ids);

        // Set extra inputs for LLM if any
        for (const auto& [name, tensor] : lm_extra_inputs) {
            // Skip ngram_history as it is not actual LM input, used to compute ngram embeddings of generated tokens
            if (name == "ngram_history") {
                continue;
            }
            m_llm.set_tensor(name, tensor);
        }
    } else {
        cache_state.add_inputs(input_ids);
        m_llm.set_tensor("input_ids", input_ids);
    }
    m_llm.set_tensor("attention_mask", attention_mask);
    if (position_ids.has_value())
        m_llm.set_tensor("position_ids", *position_ids);

    ov::Tensor beam_idx = ov::Tensor(ov::element::i32, {batch_size});
    std::fill_n(beam_idx.data<int32_t>(), batch_size, 0);
    m_llm.set_tensor("beam_idx", beam_idx);

    // "Prompt" phase

    const auto infer_start = std::chrono::steady_clock::now();
    m_llm.infer();

    const auto infer_end = std::chrono::steady_clock::now();
    const auto infer_ms = PerfMetrics::get_microsec(infer_end - infer_start);
    raw_perf_counters.m_inference_durations[0] += MicroSeconds(infer_ms);
    raw_perf_counters.m_token_infer_durations.emplace_back(infer_ms);

    auto logits = m_llm.get_tensor("logits");

    int64_t output_sequence_len = logits.get_shape().at(1);
    for (auto& sequence_group : sequence_groups) {
        sequence_group->schedule_tokens(sequence_group->get_prompt_len());
        sequence_group->set_output_seq_len(output_sequence_len);
    }

    std::map<size_t, size_t> beam_offsets;
    for (size_t i = 0; i < sequence_groups.size(); i++)
        beam_offsets.insert({sequence_groups.at(i)->get_request_id(), i});

    std::optional<ov::Tensor> next_embedding;
    auto sample_step = [&](const std::vector<SequenceGroup::Ptr>& groups, ov::Tensor step_logits) {
        if (step_hook) {
            const auto& group = groups.front();
            OPENVINO_ASSERT(group->requires_sampling(), "SDPA step hooks require at least one generated token");
            const auto export_kind = step_hook->hidden_state_export(*group);
            OPENVINO_ASSERT(export_kind != HiddenStateExport::Accumulate, "SDPA does not accumulate hidden states");
            group->get_sequences().front()->update_hidden_state(
                export_kind == HiddenStateExport::Window ? m_llm.get_tensor("hidden_states") : ov::Tensor{},
                group->get_num_processed_tokens());
        }
        const auto start = std::chrono::steady_clock::now();
        auto output = sampler.sample(groups, step_logits, false, !step_hook);
        raw_perf_counters.m_sampling_durations.emplace_back(
            PerfMetrics::get_microsec(std::chrono::steady_clock::now() - start));
        if (step_hook) {
            auto outcomes = step_hook->after_sampling(groups);
            OPENVINO_ASSERT(outcomes.size() == 1, "Expected one SDPA hook outcome, got ", outcomes.size());
            auto& outcome = outcomes.front();
            if (outcome.error) {
                std::rethrow_exception(outcome.error);
            }
            OPENVINO_ASSERT(!outcome.position_ids, "SDPA step hooks do not support custom position ids");
            OPENVINO_ASSERT(!outcome.ending || !outcome.next_embedding, "A finished request cannot supply an input");
            if (outcome.ending) {
                apply_model_ending(groups.front(), *outcome.ending, output);
            }
            next_embedding = std::move(outcome.next_embedding);
        }
        for (const auto& group : groups) {
            group->notify_handle();
        }
        return output;
    };

    auto sampler_output = sample_step(sequence_groups, logits);
    free_non_running_requests(); // handle sampler output

    raw_perf_counters.m_new_token_times.emplace_back(std::chrono::steady_clock::now());
    raw_perf_counters.m_batch_sizes.emplace_back(sampler_output.num_generated_tokens);

    // "Generation" phase

    while (!active_sequence_groups.empty()) {
        size_t total_num_tokens = 0;

        for (auto& sequence_group : active_sequence_groups) {
            sequence_group->schedule_tokens(1);
            // compute aggregated values
            size_t num_sequences = sequence_group->num_running_seqs();
            total_num_tokens += sequence_group->get_num_scheduled_tokens() * num_sequences;
        }

        ov::Tensor new_input_ids(ov::element::i64, {total_num_tokens, 1});
        int64_t * input_ids_data = new_input_ids.data<int64_t>();

        ov::Tensor ngram_history;
        int64_t* ngram_history_data = nullptr;
        if (ngram_embeddings_callback) {
            ngram_history = ov::Tensor(ov::element::i64, {total_num_tokens, prompt_ngram_history.get_size()});
            ngram_history_data = ngram_history.data<int64_t>();
        }

        std::vector<int32_t> next_beams;
        size_t current_batch_size = 0;

        for (auto& sequence_group : active_sequence_groups) {
            std::vector<Sequence::Ptr> running_sequences = sequence_group->get_running_sequences();
            size_t num_running_sequences = running_sequences.size();
            size_t num_scheduled_tokens = sequence_group->get_num_scheduled_tokens();
            size_t group_position_id = sequence_group->get_num_processed_tokens();

            std::map<size_t, int32_t> beam_idxs = sampler.get_beam_idxs(sequence_group);

            for (size_t seq_id = 0; seq_id < num_running_sequences; ++seq_id) {
                Sequence::CPtr sequence = running_sequences[seq_id];

                for (size_t token_id = 0, position_id = group_position_id; token_id < num_scheduled_tokens; ++token_id, ++position_id) {
                    // compute token for current sequence
                    input_ids_data[token_id] = position_id < sequence_group->get_prompt_len() ?
                        sequence_group->get_prompt_ids()[position_id] :
                        sequence->get_generated_ids()[position_id - sequence_group->get_prompt_len()];
                }

                // apply strides to shift to a next sequence
                input_ids_data += num_scheduled_tokens;

                if (ngram_embeddings_callback) {
                    const size_t generated_offset_from_prompt = group_position_id - sequence_group->get_prompt_len();
                    fill_ngram_history(
                        prompt_ngram_history,
                        sequence->get_generated_ids(),
                        generated_offset_from_prompt,
                        ngram_history_data
                    );
                    ngram_history_data += prompt_ngram_history.get_size();
                }

                // for different sequences iteration of beams started from 0, but we collect it to one input_ids
                next_beams.push_back(beam_idxs[sequence->get_id()] + beam_offsets.at(sequence_group->get_request_id()));
            }

            current_batch_size += num_running_sequences;
        }

        for (size_t i = 0; i < active_sequence_groups.size(); i++) {
            beam_offsets[active_sequence_groups.at(i)->get_request_id()] = i == 0 ? 0 : (active_sequence_groups.at(i - 1)->num_running_seqs() + beam_offsets.at(active_sequence_groups.at(i - 1)->get_request_id()));
        }

        if (m_embedding) {
            if (next_embedding) {
                m_llm.set_tensor("inputs_embeds", *next_embedding);
            } else {
                CircularBufferQueueElementGuard<EmbeddingsRequest> guard(m_embedding->get_request_queue().get());
                const auto& embeds = m_embedding->infer(guard.get(), new_input_ids, use_intermediate_remote_tensor);
                m_llm.set_tensor("inputs_embeds", embeds);
            }

            // Update extra inputs for LLM if any
            for (const auto& [name, tensor] : lm_extra_inputs) {
                if (name == "deepstack_visual_embeds") {
                    ov::Shape new_shape = tensor.get_shape();
                    new_shape[1] = 1;
                    ov::Tensor new_deepstack_visual_embeds{tensor.get_element_type(), new_shape};
                    std::fill_n(new_deepstack_visual_embeds.data<float>(), new_deepstack_visual_embeds.get_size(), 0.0f);
                    m_llm.set_tensor(name, new_deepstack_visual_embeds);
                } else if (name == "visual_pos_masks") {
                    ov::Tensor new_visual_pos_masks{tensor.get_element_type(), {batch_size, 1}};
                    std::fill_n(new_visual_pos_masks.data<bool>(), new_visual_pos_masks.get_size(), false);
                    m_llm.set_tensor(name, new_visual_pos_masks);
                } else if (name == "per_layer_inputs" && per_layer_embeddings_callback) {
                    m_llm.set_tensor(name, per_layer_embeddings_callback(new_input_ids));
                } else if (name == "token_type_ids") {
                    ov::Tensor new_token_type_ids(tensor.get_element_type(), {total_num_tokens, 1});
                    std::fill_n(new_token_type_ids.data<int64_t>(), new_token_type_ids.get_size(), 0);
                    m_llm.set_tensor(name, new_token_type_ids);
                } else if (name == "ngram_embeddings" && ngram_embeddings_callback) {
                    // TODO Unify callbacks handling (per_layer_embeddings_callback, ngram_embeddings_callback)
                    m_llm.set_tensor(name, ngram_embeddings_callback(new_input_ids, ngram_history));
                }
            }
        } else {
            m_llm.set_tensor("input_ids", new_input_ids);
        }

        // we don't need to keep state for non chat mode and for beam_search in chat mode
        // in case of beam_search in chat mode, kv cache contains info about longest generated result among all sequences
        // last answer will be removed from kv_cache and will be included to the prompt on the next step
        if (new_input_ids.get_size() == 1)
            cache_state.add_inputs(new_input_ids);

        update_attention_mask_with_beams(m_llm.get_tensor("attention_mask"), next_beams);

        if (position_ids.has_value()) {
            if (position_ids->get_shape().size() == 3 && rope_delta.has_value()) {
                update_3d_position_ids(m_llm.get_tensor("position_ids"), m_llm.get_tensor("attention_mask"), rope_delta.value());
            } else {
                update_position_ids(m_llm.get_tensor("position_ids"), m_llm.get_tensor("attention_mask"));
            }
        }

        m_llm.set_tensor("beam_idx", ov::Tensor{ov::element::i32, {total_num_tokens}, next_beams.data()});

        const auto infer_start = std::chrono::steady_clock::now();
        m_llm.start_async();

        try {
            stream_generated_tokens();
            free_non_running_requests();  // to handle streaming response
        } catch (...) {
            // A busy request would fail the next call and keep the caller from rolling back the KV cache.
            // An inference error from this wait must not replace the original streamer error.
            try {
                m_llm.wait();
            } catch (...) {
            }
            throw;
        }

        m_llm.wait();

        const auto infer_end = std::chrono::steady_clock::now();
        const auto infer_ms = PerfMetrics::get_microsec(infer_end - infer_start);
        raw_perf_counters.m_inference_durations[0] += MicroSeconds(infer_ms);
        raw_perf_counters.m_token_infer_durations.emplace_back(infer_ms);

        if (active_sequence_groups.empty()) {
            break;
        }
        sampler_output = sample_step(active_sequence_groups, m_llm.get_tensor("logits"));
        free_non_running_requests(); // handle sampler output

        raw_perf_counters.m_new_token_times.emplace_back(std::chrono::steady_clock::now());
        raw_perf_counters.m_batch_sizes.emplace_back(sampler_output.num_generated_tokens);
    }

    stream_generated_tokens();
    if (streamer_ptr) { // push streamer's cache
        streamer_ptr->end();
    }

    for (auto& sequence_group : sequence_groups) {
        auto sampling_params = sequence_group->get_sampling_parameters();
        const auto& sequences = sequence_group->get_finished_sequences();
        size_t num_outputs = std::min(sequence_group->get_sampling_parameters().num_return_sequences, sequences.size());
        finish_info.streaming_finish_status = sequence_group->get_generation_stream()->get_status();
        const auto stream_finish_reason = sequence_group->get_generation_stream()->get_finish_reason();

        for (size_t seq_id = 0; seq_id < num_outputs; ++seq_id) {
            const auto & sequence = sequences[seq_id];
            const float score = sampling_params.is_beam_search() ? sequence->get_beam_search_score(sampling_params) : sequence->get_cumulative_log_prob();
            auto finish_reason = sequence->get_finish_reason();
            if (finish_reason == GenerationFinishReason::NONE && sequence_group->handle_stopped()) {
                finish_reason = stream_finish_reason;
            }

            finish_info.results.tokens.push_back(sequence->get_generated_ids());
            finish_info.results.scores.push_back(score);
            finish_info.results.finish_reasons.push_back(finish_reason);
            finish_info.results.top_logprobs.push_back(sequence->get_top_logprobs());
            finish_info.results.token_id_logprobs.push_back(sequence->get_token_id_logprobs());
        }
    }

    finish_info.streaming_finish_status = sequence_groups[0]->get_generation_stream()->get_status();

    for (SequenceGroup::Ptr sequence_group : sequence_groups)
        sampler.clear_request_info(sequence_group->get_request_id());

    if (step_hook) {
        const auto& group = sequence_groups.front();
        auto state = group->take_step_state();
        step_hook->after_remove_request(*state, group, finish_info.streaming_finish_status);
    }
    return finish_info;
} catch (...) {
    // Clear every request before releasing any state borrowed by a forced-token callback.
    for (const auto& group : sequence_groups) {
        sampler.clear_request_info(group->get_request_id());
    }
    if (step_hook && sequence_groups.size() == 1) {
        const auto& group = sequence_groups.front();
        if (auto state = group->take_step_state()) {
            try {
                step_hook->after_remove_request(*state, group, GenerationStatus::FAILED);
            } catch (...) {
                GENAI_WARN("SDPA hook cleanup failed while handling a generation error");
            }
        }
    }
    throw;
}


TokenizedInputs get_chat_encoded_input(const ov::Tensor& new_chat_tokens, utils::CacheState& cache_state) {
    TokenizedInputs encoded_input;
    size_t cache_len = cache_state.get_state().size();
    if (
        cache_len == 0 
        || cache_state.needs_reset()  // models with linear attention need full input if prefix is altered
    ) {
        encoded_input.input_ids = new_chat_tokens;
        ov::Tensor new_attention_mask(ov::element::i64, new_chat_tokens.get_shape());
        std::fill_n(new_attention_mask.data<int64_t>(), new_chat_tokens.get_shape()[1], 1);
        encoded_input.attention_mask = new_attention_mask;
    } else {
        ov::Tensor new_tensor = ov::Tensor(new_chat_tokens.get_element_type(),
                                            {1, new_chat_tokens.get_shape().at(1) - cache_len},
                                            new_chat_tokens.data<int64_t>() + cache_len);

        ov::Tensor new_attention_mask(ov::element::i64, new_tensor.get_shape());
        std::fill_n(new_attention_mask.data<int64_t>(), new_tensor.get_shape()[1], 1);

        encoded_input.input_ids = ov::Tensor(new_chat_tokens.get_element_type(),
                                             {1, new_chat_tokens.get_shape().at(1) - cache_len});
        new_tensor.copy_to(encoded_input.input_ids);

        encoded_input.attention_mask = new_attention_mask;
    }

    return encoded_input;
}


void align_cache_and_history(const ov::Tensor& new_chat_tokens, utils::CacheState& cache_state) {
    // KV cache in model already contains prompts and answers from previous iterations.
    // So only new prompt wrapped into chat template to be sent into model. Tokenizer always returns
    // token_ids = {<bos token>, ...<valuable tokens>}. So if tokenizer applies only to the new prompt,
    // <bos token> will be inserted on every iteration.
    // So actual pipeline calculates input_ids for whole chat history + for whole chat history without the new prompt
    // and takes only the difference between them.
    // Also some symbols combinations can be encoded by the tokenizer in different ways.
    // So let's check it out, find the same part of tokenized history and templated one, and use that part on the next step.

    std::vector<int64_t>& state = cache_state.get_state();

    if (state.empty()) {
        return;
    }

    size_t first_diverse_tokens_idx = ov::genai::utils::get_first_history_difference(new_chat_tokens, state);
    // in the case of beam_search the longest answer is in the kv cache, but the best one is needed
    // so generated tokens were not added to KV CacheState and num_tokens_to_trim was set to the size of the generated sequence
    cache_state.num_tokens_to_trim += state.size() - first_diverse_tokens_idx;
    state.resize(first_diverse_tokens_idx);
    cache_state.reset_mem_state = cache_state.needs_reset();
}

}  // namespace genai
}  // namespace ov

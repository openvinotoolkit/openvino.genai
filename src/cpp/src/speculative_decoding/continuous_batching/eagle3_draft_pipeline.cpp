// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "speculative_decoding/continuous_batching/eagle3_draft_pipeline.hpp"

#include <map>
#include <numeric>
#include <optional>

namespace ov::genai {

UpdateRequestResult ContinuousBatchingPipeline::ContinuousBatchingForSpeculativeDecodingImpl::update_eagle3_request(
    const SequenceGroup::Ptr& request,
    const GeneratedSequences& candidates,
    bool is_update_logit_processor) {
    UpdateRequestResult result{0, 0};
    const uint64_t request_id = request->get_request_id();
    std::vector<Sequence::Ptr> running_sequences = request->get_running_sequences();
    OPENVINO_ASSERT(running_sequences.size() > 0);
    size_t min_generated_tokens, min_candidate_len;
    int num_tokens_needs_kv_update = -1;
    // Pause hidden-state-paired drafting when the main request was deferred.
    const bool requires_main_hidden_state = !m_is_validation_mode_enabled;
    // get_generated_requests() duplicates this request-level value into every candidate.
    // Keep one copy here and verify that producer invariant before using it for group-wide alignment.
    std::optional<size_t> main_num_processed_tokens;
    for (const auto& candidate : candidates) {
        if (!main_num_processed_tokens.has_value()) {
            main_num_processed_tokens = candidate.second.num_processed_tokens;
        } else {
            OPENVINO_ASSERT(*main_num_processed_tokens == candidate.second.num_processed_tokens,
                            "Candidates from one request must report the same num_processed_tokens. "
                            "get_generated_requests() copies one request-level value into every "
                            "candidate; a producer that publishes per-sequence progress instead must "
                            "also rework the group-wide Eagle alignment and pause decisions here.");
        }
    }
    const auto published_hidden_state_it =
        std::find_if(candidates.begin(), candidates.end(), [](const auto& candidate) {
            return candidate.second.hidden_states && candidate.second.hidden_states.get_size() > 0;
        });
    const bool main_published_hidden_state = published_hidden_state_it != candidates.end();
    const bool should_pause_for_missing_main_hidden_state = requires_main_hidden_state && !main_published_hidden_state;
    if (running_sequences.front()->get_generated_len() == 0 && !request->get_num_tokens_to_validate()) {
        m_sampler->create_logit_processor(request_id, request->get_sampling_parameters(), request->get_prompt_ids());
        auto& logit_processor = m_sampler->get_logit_processor(request_id);
        result.inserted_tokens_cnt =
            detail::init_request(request, candidates, logit_processor, is_update_logit_processor);
        min_generated_tokens = result.inserted_tokens_cnt;
        running_sequences = request->get_running_sequences();
        min_candidate_len = result.inserted_tokens_cnt;
        if (requires_main_hidden_state && main_published_hidden_state) {
            m_model_runner->set_initial_hidden_state(request_id, published_hidden_state_it->second.hidden_states);
        }
    } else {
        // update existing sequences by the candidates
        auto& logit_processor = m_sampler->get_logit_processor(request_id);
        // in tree search case, we only consider the prefix with the same token ids and same positions as valid prefix
        auto need_prefix_adjustment =
            request->get_sampling_parameters().is_tree_search() && !m_is_validation_mode_enabled;
        std::tie(min_generated_tokens, min_candidate_len) =
            detail::get_prefix_len(running_sequences, candidates, need_prefix_adjustment);

        for (auto& running_sequence : running_sequences) {
            const GeneratedSequence* candidate_ptr = detail::find_candidate_for(running_sequence, candidates);
            if (candidate_ptr == nullptr) {
                continue;
            }

            result.removed_tokens_cnt =
                detail::remove_tokens_from_sequence(running_sequence, min_generated_tokens, logit_processor);

            const auto& candidate_sequence = *candidate_ptr;
            std::vector<int64_t> candidate_token_ids = candidate_sequence.token_ids;
            std::vector<float> candidate_token_log_probs = candidate_sequence.log_probs;
            candidate_token_ids.resize(min_candidate_len);
            candidate_token_log_probs.resize(min_candidate_len);
            result.inserted_tokens_cnt = detail::insert_tokens_to_sequence(running_sequence,
                                                                           candidate_token_ids,
                                                                           candidate_token_log_probs,
                                                                           logit_processor,
                                                                           is_update_logit_processor,
                                                                           candidate_sequence.draft_proposals);
            // handle hidden states for eagle mode
            if (!m_is_validation_mode_enabled && result.inserted_tokens_cnt > 0) {
                // Eagle mode hidden state management currently supports only single sequence
                OPENVINO_ASSERT(running_sequences.size() == 1,
                                "Eagle mode hidden state update currently supports only single sequence generation. "
                                "Found ",
                                running_sequences.size(),
                                " sequences.");
                // update hidden states for draft model
                const auto& hidden_state = candidate_sequence.hidden_states;
                OPENVINO_ASSERT(
                    hidden_state && hidden_state.get_size() > 0,
                    "Hidden states are required for eagle mode but the main model returned an empty tensor.");
                OPENVINO_ASSERT(
                    !hidden_state.get_shape().empty(),
                    "Hidden states are required for eagle mode but the main model returned a scalar tensor.");
                const size_t current_len = hidden_state.get_shape()[0];

                std::vector<size_t> indices;
                if (!request->get_sampling_parameters().is_tree_search()) {
                    OPENVINO_ASSERT(result.removed_tokens_cnt < current_len,
                                    "Cannot remove ",
                                    result.removed_tokens_cnt,
                                    " tokens from hidden state with length ",
                                    current_len);
                    const size_t keep_len = current_len - result.removed_tokens_cnt;
                    indices.resize(keep_len);
                    std::iota(indices.begin(), indices.end(), 0);
                } else {
                    result.inserted_tokens_cnt = 1;  // reset to 1
                    OPENVINO_ASSERT(candidate_sequence.tree_metadata,
                                    "tree_search candidate is missing tree_metadata snapshot");
                    indices = candidate_sequence.tree_metadata->validated_indices;
                    auto total_candidates_count = candidate_sequence.tree_metadata->tree_position_ids.size();
                    result.removed_tokens_cnt = total_candidates_count - indices.size() + 1;
                }

                OPENVINO_ASSERT(!indices.empty(), "indices cannot be empty for hidden state selection");

                // Select hidden states based on computed indices
                ov::Tensor selected_hidden_state = detail::select_rows_by_indices(hidden_state, indices);
                OPENVINO_ASSERT(selected_hidden_state.get_shape()[0] >= 1,
                                "Unexpected hidden state shape from the main model.");
                m_model_runner->set_initial_hidden_state(request_id, selected_hidden_state);

                // Calculate the number of tokens that need KV cache re-generation in draft model
                // Safe cast: we know indices is not empty (asserted above)
                num_tokens_needs_kv_update = static_cast<int>(indices.size()) - 1;
            }
            if (candidate_sequence.tree_metadata && m_is_validation_mode_enabled && result.inserted_tokens_cnt > 0) {
                TreeMetaData merged = *candidate_sequence.tree_metadata;
                merged.validated_indices = running_sequence->get_tree_metadata().validated_indices;
                running_sequence->set_tree_metadata(std::move(merged));
            }
            if (is_update_logit_processor) {
                // Main-model synchronization commits every retained draft
                // token; proposal distributions are only needed until then.
                running_sequence->clear_draft_proposals();
            }
        }
        // we should update a logit processor just for draft model to generate the same tokens
        // logit processors of main model will be updated in sampler while validation mode
        if (is_update_logit_processor) {
            logit_processor.update_generated_len(min_candidate_len);
        }
    }

    // update request context information to provide correct scheduling phase
    const size_t num_processed_tokens = request->get_num_processed_tokens(), prompt_len = request->get_prompt_len(),
                 max_new_tokens = request->get_max_new_tokens();
    size_t generated_len = request->get_context_len() >= request->get_prompt_len()
                               ? request->get_context_len() - request->get_prompt_len() + 1
                               : 0;

    // Update processed tokens count based on KV cache update requirements
    if (generated_len > 0) {
        if (num_tokens_needs_kv_update > 0) {
            // rewind to stable KV position accounting for tree structure
            request->update_processed_tokens_num(num_processed_tokens - result.removed_tokens_cnt + 1 -
                                                 num_tokens_needs_kv_update);
        } else if (result.removed_tokens_cnt > 0) {
            // Sequential EAGLE mode: rewind to last accepted token
            request->update_processed_tokens_num(num_processed_tokens - result.removed_tokens_cnt + 1);
        }
    }

    update_num_validated_tokens(request, result, num_tokens_needs_kv_update);
    restore_hybrid_draft_prefix(request, running_sequences, num_processed_tokens);

    // During prefill, the draft model should process the same number of prompt tokens as the main model to keep
    // them aligned. For the final prompt chunk, draft additionally processes the token generated by main.
    // This does not make draft exceed main in expected scheduling: draft prompt is one token shorter than main,
    // so this extra token only compensates that offset and keeps expected scheduled tokens bounded by main.
    const size_t current_num_processed_tokens = request->get_num_processed_tokens();
    const bool is_prompt_phase = current_num_processed_tokens < prompt_len;
    if (!m_is_validation_mode_enabled && m_scheduler && m_scheduler->get_config().dynamic_split_fuse &&
        is_prompt_phase) {
        const size_t main_processed_tokens = main_num_processed_tokens.value_or(0);
        const size_t scheduled_delta = main_processed_tokens > current_num_processed_tokens
                                           ? main_processed_tokens - current_num_processed_tokens
                                           : 0;
        const size_t expected_num_scheduled_tokens = scheduled_delta + request->get_num_tokens_to_validate();
        if (expected_num_scheduled_tokens > 0) {
            m_scheduler->set_expected_num_scheduled_tokens(request_id, expected_num_scheduled_tokens);
        }
    }

    // Pause `draft_model` generation in four cases:
    // 1. `generated_len >= max_new_tokens - 1` to ensure the last token is generated by `main_model`.
    // 2. `result.inserted_tokens_cnt == 0` when generation has already started but `main_model` does not insert a
    //    new token in the current step, so the candidates of `main_model` wait for validation. A recompute
    //    preemption rewinds the processed tokens of the draft request, so `main_model` tells whether generation
    //    has started.
    // 3. `main_model` has not started processing this request yet
    //    (common with multiple requests); this prevents `draft_model` from running ahead of `main_model`.
    // 4. Hidden-state-paired drafting is waiting for a deferred main-model request.
    // Start `draft_model` generation after the first `main_model` generation is finished. There are two scenarios:
    // 1. When `main_model` generates a new token, in which case `draft_model` naturally starts its generation.
    // 2. When `main_model` does not generate a new token, which usually happens when processing a portion of prompt (we can
    //    slice prompt into chunks when dynamic_split_fuse is enabled),
    //    in this case, `draft_model` can also begin processing the same portion of prompt.
    if (!m_is_validation_mode_enabled) {
        bool pause_gen_status = false;
        generated_len -= result.removed_tokens_cnt;
        generated_len += result.inserted_tokens_cnt;
        const bool has_generation_started = generated_len != 0 || min_candidate_len != 0;
        const bool should_pause_for_main_alignment = main_num_processed_tokens.value_or(0) == 0;
        if (generated_len >= max_new_tokens - 1 || (has_generation_started && result.inserted_tokens_cnt == 0) ||
            should_pause_for_main_alignment || should_pause_for_missing_main_hidden_state) {
            pause_gen_status = true;
        }
        request->pause_generation(pause_gen_status);
    }
    return result;
}

bool ContinuousBatchingPipeline::ContinuousBatchingForSpeculativeDecodingImpl::should_pause_eagle3_generation(
    const SequenceGroup::Ptr& request,
    size_t generated_tokens_cnt) const {
    if (should_pause_fast_draft_generation(request, generated_tokens_cnt)) {
        return true;
    }
    // During the prompt processing phase, this is a safety measure to prevent `draft model` from
    // processing too many tokens that `main model` has not yet processed.
    return m_scheduler->get_config().dynamic_split_fuse &&
           m_scheduler->get_expected_num_scheduled_tokens(request->get_request_id()) > 0 &&
           request->get_num_processed_tokens() < request->get_prompt_len();
}

void ContinuousBatchingPipeline::ContinuousBatchingForEagle3DecodingImpl::collect_block_update_info(
    const GeneratedRequests& main_generated_requests,
    std::vector<int32_t>& block_update_indices,
    std::vector<int32_t>& block_update_begins) const {
    block_update_indices.clear();
    block_update_begins.clear();
    block_update_begins.resize(main_generated_requests.size() + 1, 0);

    std::map<size_t, std::map<size_t, size_t>> remap_indices;
    size_t total_indices_to_remap = 0;
    size_t i = 0;
    for (auto& request_entry : main_generated_requests) {
        const auto request_id = request_entry.first;
        const auto& sequences = request_entry.second;

        auto seq_group_it = std::find_if(m_requests.begin(), m_requests.end(),
                                         [request_id](const SequenceGroup::Ptr& sg) { return sg->get_request_id() == request_id; });
        if (seq_group_it == m_requests.end()) {
            block_update_begins[i + 1] = static_cast<int32_t>(total_indices_to_remap);
            i++;
            continue;
        }

        OPENVINO_ASSERT(sequences.size() == 1);
        for (const auto& seq_entry : sequences) {
            if (!seq_entry.second.tree_metadata) {
                continue;
            }
            const auto& validated_indices = seq_entry.second.tree_metadata->validated_indices;
            if (validated_indices.empty()) {
                continue;
            }

            const size_t num_processed_tokens = (*seq_group_it)->get_num_processed_tokens();
            OPENVINO_ASSERT(num_processed_tokens >= validated_indices.size(),
                            "collect_block_update_info: num_processed_tokens (",
                            num_processed_tokens,
                            ") is smaller than validated_indices.size() (",
                            validated_indices.size(),
                            ")");
            const size_t prev_num_processed_tokens = num_processed_tokens - validated_indices.size();
            size_t index = prev_num_processed_tokens;

            for (const auto& idx : validated_indices) {
                const size_t src_idx = prev_num_processed_tokens + idx;
                if (src_idx == index) {
                    ++index;
                    continue;
                }

                remap_indices[i].emplace(src_idx, index);  // src idx, dst idx
                ++index;
            }

            const auto remap_it = remap_indices.find(i);
            if (remap_it != remap_indices.end() && !remap_it->second.empty()) {
                total_indices_to_remap += remap_it->second.size();
            }
        }
        block_update_begins[i + 1] = static_cast<int32_t>(total_indices_to_remap);
        i++;
    }

    if (!remap_indices.empty()) {
        block_update_indices.resize(2 * total_indices_to_remap);  // each remap index has src and dst idx
        size_t filled_count = 0;
        for (const auto& [_, indices_map] : remap_indices) {
            for (const auto& [src_idx, dst_idx] : indices_map) {
                const size_t tensor_offset = 2 * filled_count;
                block_update_indices[tensor_offset] = static_cast<int32_t>(src_idx);
                block_update_indices[tensor_offset + 1] = static_cast<int32_t>(dst_idx);
                ++filled_count;
            }
        }
    }
}

}  // namespace ov::genai

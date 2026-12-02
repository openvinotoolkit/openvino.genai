// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "speculative_decoding/continuous_batching/mtp_draft_pipeline.hpp"

#include <numeric>

namespace ov::genai {

detail::MtpDraftUpdatePlan detail::make_mtp_draft_update_plan(size_t main_hidden_state_len,
                                                              size_t removed_draft_tokens) {
    OPENVINO_ASSERT(main_hidden_state_len > 0, "MTP requires at least one main-model hidden state.");
    OPENVINO_ASSERT(removed_draft_tokens < main_hidden_state_len,
                    "Cannot remove ",
                    removed_draft_tokens,
                    " draft tokens with ",
                    main_hidden_state_len,
                    " main-model hidden states.");

    if (removed_draft_tokens > 0) {
        // For N candidates and k accepted candidates, draft KV already ends at candidate k.
        // Rewind past the rejected KV suffix and forward only the target's replacement token,
        // pairing it with target hidden[k].
        return {main_hidden_state_len - removed_draft_tokens - 1, 1, removed_draft_tokens - 1, 0};
    }

    OPENVINO_ASSERT(main_hidden_state_len >= 2,
                    "Full MTP acceptance requires hidden states for the last draft candidate and verifier bonus.");
    // Draft KV ends at candidate N-1. Candidate N and the target's bonus token are the only
    // unprocessed tokens; one validation token tells the draft sampler to consume both and
    // sample only after the bonus token.
    return {main_hidden_state_len - 2, 2, 0, 1};
}

UpdateRequestResult ContinuousBatchingPipeline::ContinuousBatchingForSpeculativeDecodingImpl::update_mtp_request(
    const SequenceGroup::Ptr& request,
    const GeneratedSequences& candidates,
    bool is_update_logit_processor) {
    UpdateRequestResult result{0, 0};
    const uint64_t request_id = request->get_request_id();
    std::vector<Sequence::Ptr> running_sequences = request->get_running_sequences();
    OPENVINO_ASSERT(running_sequences.size() > 0);
    size_t min_generated_tokens, min_candidate_len;
    int num_tokens_needs_kv_update = -1;
    detail::MtpDraftUpdatePlan mtp_update_plan;
    bool has_mtp_update_plan = false;
    // Pause hidden-state-paired drafting when the main request was deferred.
    const bool requires_main_hidden_state = !m_is_validation_mode_enabled;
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
            if (m_scheduler) {
                m_scheduler->set_expected_num_scheduled_tokens(
                    request_id,
                    published_hidden_state_it->second.hidden_states.get_shape()[0]);
            }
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
            if (!m_is_validation_mode_enabled && result.inserted_tokens_cnt > 0) {
                const auto& hidden_state = candidate_sequence.hidden_states;
                OPENVINO_ASSERT(hidden_state && hidden_state.get_size() > 0,
                                "Hidden states are required for MTP but the main model returned an empty tensor.");
                OPENVINO_ASSERT(!hidden_state.get_shape().empty(),
                                "Hidden states are required for MTP but the main model returned a scalar tensor.");

                mtp_update_plan =
                    detail::make_mtp_draft_update_plan(hidden_state.get_shape()[0], result.removed_tokens_cnt);
                has_mtp_update_plan = true;

                std::vector<size_t> indices(mtp_update_plan.hidden_state_count);
                std::iota(indices.begin(), indices.end(), mtp_update_plan.hidden_state_start);
                m_model_runner->set_initial_hidden_state(request_id,
                                                         detail::select_rows_by_indices(hidden_state, indices));
                if (m_scheduler) {
                    m_scheduler->set_expected_num_scheduled_tokens(request_id, mtp_update_plan.hidden_state_count);
                }
                num_tokens_needs_kv_update = static_cast<int>(mtp_update_plan.num_tokens_to_validate);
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
    const size_t num_processed_tokens = request->get_num_processed_tokens(),
                 max_new_tokens = request->get_max_new_tokens();
    size_t generated_len = request->get_context_len() >= request->get_prompt_len()
                               ? request->get_context_len() - request->get_prompt_len() + 1
                               : 0;

    // Update processed tokens count based on KV cache update requirements
    if (generated_len > 0) {
        if (has_mtp_update_plan) {
            OPENVINO_ASSERT(mtp_update_plan.processed_tokens_to_rewind <= num_processed_tokens,
                            "MTP processed-token rewind exceeds the processed prefix.");
            request->update_processed_tokens_num(num_processed_tokens - mtp_update_plan.processed_tokens_to_rewind);
        } else if (result.removed_tokens_cnt > 0) {
            // Rewind to last accepted token
            request->update_processed_tokens_num(num_processed_tokens - result.removed_tokens_cnt + 1);
        }
    }

    update_num_validated_tokens(request, result, num_tokens_needs_kv_update);
    restore_hybrid_draft_prefix(request, running_sequences, num_processed_tokens);

    // Pause `draft_model` generation in three cases:
    // 1. `generated_len >= max_new_tokens - 1` to ensure the last token is generated by `main_model`.
    // 2. `result.inserted_tokens_cnt == 0` when generation has already started but `main_model` does not insert a
    //    new token in the current step, so the candidates of `main_model` wait for validation. A recompute
    //    preemption rewinds the processed tokens of the draft request, so `main_model` tells whether generation
    //    has started.
    // 3. Hidden-state-paired drafting is waiting for a deferred main-model request.
    if (!m_is_validation_mode_enabled) {
        bool pause_gen_status = false;
        generated_len -= result.removed_tokens_cnt;
        generated_len += result.inserted_tokens_cnt;
        const bool has_generation_started = generated_len != 0 || min_candidate_len != 0;
        if (generated_len >= max_new_tokens - 1 || (has_generation_started && result.inserted_tokens_cnt == 0) ||
            should_pause_for_missing_main_hidden_state) {
            pause_gen_status = true;
        }
        request->pause_generation(pause_gen_status);
    }
    return result;
}

bool ContinuousBatchingPipeline::ContinuousBatchingForSpeculativeDecodingImpl::should_pause_mtp_generation(
    const SequenceGroup::Ptr& request,
    size_t generated_tokens_cnt) const {
    return should_pause_fast_draft_generation(request, generated_tokens_cnt) ||
           request->get_num_processed_tokens() < request->get_prompt_len();
}

}  // namespace ov::genai

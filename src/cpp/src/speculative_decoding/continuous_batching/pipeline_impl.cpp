// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "pipeline_impl.hpp"
#include <algorithm>
#include <chrono>
#include <limits>

#include "sampling/candidates_validation.hpp"
#include "sequence_group.hpp"

namespace ov::genai {
ContinuousBatchingPipeline::ContinuousBatchingForSpeculativeDecodingImpl::ContinuousBatchingForSpeculativeDecodingImpl(
    const std::shared_ptr<ov::Model>& model,
    const Tokenizer& tokenizer,
    const GenerationConfig& generation_config,
    const SchedulerConfig& scheduler_config,
    const std::string& device,
    const ov::AnyMap& plugin_config,
    bool is_validation_mode_enabled) {
    m_tokenizer = tokenizer;
    m_generation_config = generation_config;
    if (m_generation_config.assistant_confidence_threshold == 0.f) {
        if (!m_generation_config.num_assistant_tokens.has_value()) {
            m_generation_config.num_assistant_tokens = default_num_assistant_tokens;
        }
    }
    m_is_validation_mode_enabled = is_validation_mode_enabled;
    initialize_pipeline(model, scheduler_config, device, plugin_config);
    m_sampler->set_collect_draft_proposals(!is_validation_mode_enabled);
}

ContinuousBatchingPipeline::ContinuousBatchingForSpeculativeDecodingImpl::ContinuousBatchingForSpeculativeDecodingImpl(
    const std::shared_ptr<ov::Model>& model,
    std::shared_ptr<InputsEmbedder> inputs_embedder,
    const Tokenizer& tokenizer,
    const GenerationConfig& generation_config,
    const SchedulerConfig& scheduler_config,
    const std::string& device,
    const ov::AnyMap& plugin_config,
    bool is_validation_mode_enabled)
    : ContinuousBatchingForSpeculativeDecodingImpl(model,
                                                   tokenizer,
                                                   generation_config,
                                                   scheduler_config,
                                                   device,
                                                   plugin_config,
                                                   is_validation_mode_enabled) {
    m_inputs_embedder = inputs_embedder;
    // Note: set_inputs_embedder also sets the embedding model internally.
    m_model_runner->set_inputs_embedder(inputs_embedder);
    m_model_input_type = ModelInputType::EMBEDDINGS;
}

void
ContinuousBatchingPipeline::ContinuousBatchingForSpeculativeDecodingImpl::finish_request(SequenceGroup::Ptr request) {
    for (const auto& sequence: request->get_sequences()) {
        if (m_scheduler->has_block_table(sequence->get_id())) {
            m_scheduler->free_sequence(sequence->get_id());
        }
    }
    m_sampler->clear_request_info(request->get_request_id());
    request->set_generation_status(GenerationStatus::STOP);
}

void ContinuousBatchingPipeline::ContinuousBatchingForSpeculativeDecodingImpl::finish_request(int64_t request_id) {
    auto it = m_requests.begin();
    while (it != m_requests.end()) {
        auto& request = *it;
        if (request->get_request_id() != request_id && request_id != -1) {
            it++;
            continue;
        }
        finish_request(request);
        m_requests.erase(it);
        it = request_id == -1 ? m_requests.begin() : m_requests.end();
    }
    if (request_id == -1) {
        OPENVINO_ASSERT(m_requests.empty());
    }
}

GeneratedRequests
ContinuousBatchingPipeline::ContinuousBatchingForSpeculativeDecodingImpl::get_generated_requests() {
    GeneratedRequests result;
    for (const auto& request : m_requests) {
        const auto& request_id = request->get_request_id();
        if (!result.count(request_id)) {
            result.insert({request_id, {{}} });
        }
        auto& generated_request = result[request_id];
        auto num_processed_tokens = request->get_num_processed_tokens();
        const bool is_tree_search = request->get_sampling_parameters().is_tree_search();
        for (const auto& sequence : request->get_running_sequences()) {
            const auto& sequence_id = sequence->get_grouped_id();
            OPENVINO_ASSERT(!generated_request.count(sequence_id));
            std::shared_ptr<const TreeMetaData> tree_metadata_snapshot;
            if (is_tree_search) {
                tree_metadata_snapshot = std::make_shared<const TreeMetaData>(sequence->get_tree_metadata());
            }
            // Only Eagle3 and DFlash main models (validation stage) report processed token count for draft alignment.
            if (!((eagle_mode_enabled || dflash_mode_enabled) && m_is_validation_mode_enabled)) {
                num_processed_tokens = 0;
            }
            // Publish an initialized empty tensor for unscheduled sequences.
            const ov::Tensor hidden_state = sequence->get_hidden_state();
            generated_request.insert({{sequence_id,
                                       {sequence->get_generated_ids(),
                                        sequence->get_generated_log_probs(),
                                        num_processed_tokens,
                                        hidden_state ? hidden_state : ov::Tensor(ov::element::f32, ov::Shape{0, 1, 0}),
                                        std::move(tree_metadata_snapshot),
                                        sequence->get_draft_proposals()}}});
            generated_request.at(sequence_id).hidden_states_first_position =
                sequence->get_hidden_state_first_position();
        }
    }
    return result;
}

namespace detail {

ov::Tensor select_rows_by_indices(const ov::Tensor& tensor, const std::vector<size_t>& indices) {
    OPENVINO_ASSERT(!indices.empty(), "Indices vector is empty");

    const auto& input_shape = tensor.get_shape();
    OPENVINO_ASSERT(input_shape.size() >= 1, "Tensor must have at least 1 dimension");

    // Optimization: Check if indices form a contiguous range [0, 1, 2, ..., n-1]
    // This allows zero-copy slice for common truncation scenarios
    bool is_contiguous = true;
    for (size_t i = 0; i < indices.size(); ++i) {
        if (indices[i] != i) {
            is_contiguous = false;
            break;
        }
    }

    // Fast path: contiguous indices - use zero-copy ROI slice
    if (is_contiguous) {
        OPENVINO_ASSERT(indices.size() <= input_shape[0],
                       "Contiguous index range [0..", indices.size(),
                       ") exceeds tensor dimension 0 size (", input_shape[0], ")");
        auto [start, end] = ov::genai::utils::make_roi(input_shape, 0, 0, indices.size());
        return ov::Tensor(tensor, start, end);
    }

    ov::Shape output_shape = input_shape;
    output_shape[0] = indices.size();
    ov::Tensor result(tensor.get_element_type(), output_shape);

    for (size_t i = 0; i < indices.size(); ++i) {
        const size_t src_index = indices[i];
        OPENVINO_ASSERT(src_index < input_shape[0],
                       "Index ", src_index, " is out of bounds for tensor dimension 0 (size ", input_shape[0], ")");

        auto [src_start, src_end] = ov::genai::utils::make_roi(input_shape, 0, src_index, src_index + 1);
        auto [dst_start, dst_end] = ov::genai::utils::make_roi(output_shape, 0, i, i + 1);

        ov::Tensor src_slice(tensor, src_start, src_end);
        ov::Tensor dst_slice(result, dst_start, dst_end);
        src_slice.copy_to(dst_slice);
    }

    return result;
}

// Look up a candidate for the given running sequence.
// Tree-search drafting may produce a candidate whose grouped_id no longer matches any
// surviving running sequence on the consuming side.
const GeneratedSequence* find_candidate_for(const Sequence::Ptr& running_sequence,
                                            const GeneratedSequences& candidates) {
    auto it = candidates.find(running_sequence->get_grouped_id());
    if (it != candidates.end())
        return &it->second;
    if (candidates.size() == 1)
        return &candidates.begin()->second;
    return nullptr;
}

// { min_len_of_prefix, min_length_of_candidate }
std::pair<size_t, size_t>
get_prefix_len(
    const std::vector<Sequence::Ptr>& running_sequences,
    const GeneratedSequences& candidates,
    bool need_adjust) {
    size_t min_generated_tokens = std::numeric_limits<size_t>::max(),
           min_candidate_len = std::numeric_limits<size_t>::max();
    for (const auto& running_sequence : running_sequences) {
        const GeneratedSequence* candidate_ptr = find_candidate_for(running_sequence, candidates);
        if (candidate_ptr == nullptr) {
            continue;
        }
        const auto& candidate_sequence = *candidate_ptr;

        const std::vector<int64_t>& candidate_token_ids = candidate_sequence.token_ids,
                                    running_token_ids = running_sequence->get_generated_ids();

        const size_t candidate_sequence_gen_len = candidate_token_ids.size(),
                     running_sequence_gen_len = running_sequence->get_generated_len();
        
        // to find the len of prefix
        size_t sequence_prefix_len = std::min(candidate_sequence_gen_len, running_sequence_gen_len);
        for (size_t i = 0; i < sequence_prefix_len; ++i) {
            if (candidate_token_ids[i] != running_token_ids[i]) {
                sequence_prefix_len = i;
                break;
            }
        }
        // adjust the len of prefix in tree mode
        // handle situation of token match but position mismatch
        if (need_adjust) {
            auto& tree_metadata = running_sequence->get_tree_metadata();
            const auto& position_ids = tree_metadata.tree_position_ids;
            const size_t prev_generated_len = running_sequence->get_generated_len() - position_ids.size();
            if (!position_ids.empty() && sequence_prefix_len > prev_generated_len) {
                const size_t prefix_len_from_last_generated = sequence_prefix_len - prev_generated_len;
                const size_t adjustment_len = std::min(prefix_len_from_last_generated, position_ids.size());
                for (size_t i = 0; i < adjustment_len; ++i) {
                    if (position_ids[i] != i) {
                        sequence_prefix_len = prev_generated_len + i;
                        break;
                    }
                }
            }
        }
        min_generated_tokens = std::min(sequence_prefix_len, min_generated_tokens);
        min_candidate_len = std::min(candidate_sequence_gen_len, min_candidate_len);
    }
    return { min_generated_tokens, min_candidate_len };
}

size_t
remove_tokens_from_sequence(Sequence::Ptr& sequence,
                            size_t min_generated_tokens,
                            LogitProcessor& logit_processor) {
    const auto generated_token_ids = sequence->get_generated_ids(); 
    const auto sequence_generated_len = generated_token_ids.size();
    OPENVINO_ASSERT(sequence_generated_len >= min_generated_tokens);

    size_t removed_token_cnt = sequence_generated_len - min_generated_tokens;
    for (size_t i = min_generated_tokens; i < sequence_generated_len; ++i) {
        logit_processor.decrease_generated_token_occurrence(generated_token_ids[i]);
    }
    sequence->remove_last_tokens(removed_token_cnt);
    return (sequence_generated_len - min_generated_tokens);
}

void attach_draft_proposal(Sequence::Ptr& sequence, const DraftProposalPtr& proposal) {
    if (proposal && !proposal->empty()) {
        detail::validate_draft_proposal(*proposal);
        sequence->set_draft_proposal(sequence->get_generated_len() - 1, proposal);
    }
}

size_t
insert_tokens_to_sequence(Sequence::Ptr& sequence,
                          const std::vector<int64_t>& token_ids,
                          const std::vector<float>& token_log_probs,
                          LogitProcessor& logit_processor,
                          bool is_update_sampler,
                          const std::vector<DraftProposalPtr>& draft_proposals) {
    size_t generated_len = sequence->get_generated_len(), candidate_len = token_ids.size();
    OPENVINO_ASSERT(generated_len <= candidate_len);
    for (size_t i = generated_len; i < candidate_len; ++i) {
        sequence->append_token(token_ids[i], token_log_probs[i]);
        if (!draft_proposals.empty()) {
            attach_draft_proposal(sequence, draft_proposals[i]);
        }
        if (is_update_sampler) {
            logit_processor.register_new_generated_token(token_ids[i]);
        }
    }
    return (candidate_len - generated_len);
}


// `is_init_all_sequences_in_request` is flag to enable initialization of all sequences in case of `num_return_sequences > 1`.
// Only first sequence from all will be initialized if flag is set to `false` state.
// This approach helped to process prompt once in speculative decoding multisequence case.
size_t
init_request(
    SequenceGroup::Ptr request,
    const GeneratedSequences& candidates,
    LogitProcessor& logit_processor,
    bool is_update_logit_processor,
    bool is_init_all_sequences_in_request) {
    OPENVINO_ASSERT(request->get_sampling_parameters().is_assisting_generation(),
                    "Speculative decoding should have initialized options `assistant_confidence_threshold` xor `num_assistant_tokens` in `GenerationConfig`.");
    if (candidates.begin()->second.token_ids.empty() && !is_init_all_sequences_in_request) {
        return 0;
    }
    size_t min_candidate_len = std::numeric_limits<size_t>::max();
    if (is_init_all_sequences_in_request) {
        for (const auto& candidate_sequence : candidates) {
            min_candidate_len = std::min(candidate_sequence.second.token_ids.size(), min_candidate_len);
        }
    } else {
        // place only one token to first sequence in case of multisequence generation.
        // Left sequences in request will be initialized in sampler and validated after (only one token).
        min_candidate_len = request->get_sampling_parameters().num_return_sequences == 1 ? candidates.begin()->second.token_ids.size() : 1;
    }
    for (const auto& candidate_sequence : candidates) {
        Sequence::Ptr sequence;
        if (is_init_all_sequences_in_request && candidate_sequence.first > 0) {
            sequence = Sequence::create(candidate_sequence.first);
            sequence->set_status(ov::genai::SequenceStatus::RUNNING);
            request->add_sequence(sequence);
        } else {
            auto running_sequences = request->get_running_sequences();
            OPENVINO_ASSERT(!running_sequences.empty());
            sequence = request->get_running_sequences()[0];
        }
        auto token_ids = candidate_sequence.second.token_ids;
        auto log_probs = candidate_sequence.second.log_probs;
        token_ids.resize(min_candidate_len);
        log_probs.resize(min_candidate_len);

        for (size_t i = 0; i < min_candidate_len; ++i) {
            sequence->append_token(token_ids[i], log_probs[i]);
            if (!candidate_sequence.second.draft_proposals.empty()) {
                attach_draft_proposal(sequence, candidate_sequence.second.draft_proposals[i]);
            }
            if (is_update_logit_processor) {
                logit_processor.register_new_generated_token(token_ids[i]);
                logit_processor.update_generated_len(sequence->get_generated_len());
            }
        }

        if (!is_init_all_sequences_in_request) {
            break;
        }
    }
    return min_candidate_len;
}

}  // namespace detail

UpdateRequestResult 
ContinuousBatchingPipeline::ContinuousBatchingForSpeculativeDecodingImpl::init_request_by_candidate(
    uint64_t request_id,
    const GeneratedSequences& candidates) {
    for (auto& request : m_requests) {
        if (request->get_request_id() != request_id) {
            continue;
        }
        
        UpdateRequestResult result;
        m_sampler->create_logit_processor(request_id, request->get_sampling_parameters(), request->get_prompt_ids());
        auto& logit_processor = m_sampler->get_logit_processor(request_id);
        result.inserted_tokens_cnt = detail::init_request(request, candidates, logit_processor, true, true);
        request->set_num_validated_tokens(result.inserted_tokens_cnt);
        return result;
    }
    return {0, 0};
}

UpdateRequestResult
ContinuousBatchingPipeline::ContinuousBatchingForSpeculativeDecodingImpl::update_request(uint64_t request_id,
                                                                                         const GeneratedSequences& candidates,
                                                                                         bool is_update_logit_processor) {
    for (auto& request : m_requests) {
        if (request_id != request->get_request_id()) {
            continue;
        }
        if (dflash_mode_enabled && !m_is_validation_mode_enabled) {
            return update_dflash_draft_request(request, candidates, is_update_logit_processor);
        }
        if (eagle_mode_enabled) {
            return update_eagle3_request(request, candidates, is_update_logit_processor);
        }
        if (mtp_mode_enabled) {
            return update_mtp_request(request, candidates, is_update_logit_processor);
        }
        return update_fast_draft_request(request, candidates, is_update_logit_processor);
    }
    return {0, 0};
}

UpdateRequestResult ContinuousBatchingPipeline::ContinuousBatchingForSpeculativeDecodingImpl::update_fast_draft_request(
    const SequenceGroup::Ptr& request,
    const GeneratedSequences& candidates,
    bool is_update_logit_processor) {
    UpdateRequestResult result{0, 0};
    const uint64_t request_id = request->get_request_id();
    std::vector<Sequence::Ptr> running_sequences = request->get_running_sequences();
    OPENVINO_ASSERT(running_sequences.size() > 0);
    size_t min_generated_tokens, min_candidate_len;
    if (running_sequences.front()->get_generated_len() == 0 && !request->get_num_tokens_to_validate()) {
        m_sampler->create_logit_processor(request_id, request->get_sampling_parameters(), request->get_prompt_ids());
        auto& logit_processor = m_sampler->get_logit_processor(request_id);
        result.inserted_tokens_cnt =
            detail::init_request(request, candidates, logit_processor, is_update_logit_processor);
        min_generated_tokens = result.inserted_tokens_cnt;
        running_sequences = request->get_running_sequences();
        min_candidate_len = result.inserted_tokens_cnt;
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

    if (generated_len > 0 && result.removed_tokens_cnt > 0) {
        // Fast draft: rewind to last accepted token
        request->update_processed_tokens_num(num_processed_tokens - result.removed_tokens_cnt + 1);
    }

    update_num_validated_tokens(request, result, -1);
    restore_hybrid_draft_prefix(request, running_sequences, num_processed_tokens);

    // Pause `draft_model` generation in two cases:
    // 1. `generated_len >= max_new_tokens - 1` to ensure the last token is generated by `main_model`.
    // 2. `result.inserted_tokens_cnt == 0` when generation has already started but `main_model` does not insert a
    //    new token in the current step, so the candidates of `main_model` wait for validation. A recompute
    //    preemption rewinds the processed tokens of the draft request, so `main_model` tells whether generation
    //    has started.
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
        if (generated_len >= max_new_tokens - 1 || (has_generation_started && result.inserted_tokens_cnt == 0)) {
            pause_gen_status = true;
        }
        request->pause_generation(pause_gen_status);
    }
    return result;
}

void ContinuousBatchingPipeline::ContinuousBatchingForSpeculativeDecodingImpl::update_num_validated_tokens(
    const SequenceGroup::Ptr& request,
    const UpdateRequestResult& result,
    int num_tokens_needs_kv_update) {
    if (num_tokens_needs_kv_update >= 0) {
        // Generation stage: use KV update count
        request->set_num_validated_tokens(num_tokens_needs_kv_update);
    } else if (m_is_validation_mode_enabled) {
        // Validation stage: the candidates of a window the main model has not run yet stay in the window
        const uint64_t request_id = request->get_request_id();
        const size_t num_pending_candidates = request->get_num_tokens_to_validate();
        OPENVINO_ASSERT(result.removed_tokens_cnt <= num_pending_candidates,
                        "Request ", request_id, ": the draft model dropped ", result.removed_tokens_cnt,
                        " tokens, more than the ", num_pending_candidates,
                        " candidates the main model has not validated");
        OPENVINO_ASSERT(num_pending_candidates == 0 || result.inserted_tokens_cnt <= result.removed_tokens_cnt,
                        "Request ",
                        request_id,
                        ": the draft model added ",
                        result.inserted_tokens_cnt - result.removed_tokens_cnt,
                        " candidates to a validation window the main model has not run");
        request->set_num_validated_tokens(num_pending_candidates - result.removed_tokens_cnt +
                                          result.inserted_tokens_cnt);
    } else if (result.inserted_tokens_cnt > 0 && result.removed_tokens_cnt == 0) {
        // All inserted tokens were accepted
        request->set_num_validated_tokens(result.inserted_tokens_cnt);
    }
}

void ContinuousBatchingPipeline::ContinuousBatchingForSpeculativeDecodingImpl::restore_hybrid_draft_prefix(
    const SequenceGroup::Ptr& request,
    const std::vector<Sequence::Ptr>& running_sequences,
    size_t num_processed_tokens) {
    if (!m_is_validation_mode_enabled && m_scheduler && m_scheduler->has_linear_attention_cache() &&
        request->get_num_processed_tokens() < num_processed_tokens) {
        const size_t accepted_endpoint = request->get_num_processed_tokens();
        for (const auto& sequence : running_sequences) {
            m_scheduler->free_sequence(sequence->get_id());
        }
        request->update_processed_tokens_num(0);
        if (m_scheduler->get_config().enable_prefix_caching) {
            m_scheduler->restore_cached_blocks(request);
        }
        const size_t restored_endpoint = request->get_num_processed_tokens();
        OPENVINO_ASSERT(restored_endpoint <= accepted_endpoint,
                        "Hybrid draft restore exceeds the accepted endpoint");
        request->update_processed_tokens_num(accepted_endpoint);
        request->preempt_tokens(accepted_endpoint - restored_endpoint);
    }
}

void ContinuousBatchingPipeline::ContinuousBatchingForSpeculativeDecodingImpl::sync_generated_embeddings() {
    if (m_model_input_type != ModelInputType::EMBEDDINGS || m_requests.empty()) {
        return;
    }

    ContinuousBatchingScheduler::Output scheduler_output;
    scheduler_output.m_scheduled_sequence_groups_ids.reserve(m_requests.size());

    for (size_t request_idx = 0; request_idx < m_requests.size(); ++request_idx) {
        const auto& request = m_requests[request_idx];
        if (request->get_sequence_group_type() != SequenceGroupType::EMBEDDINGS) {
            continue;
        }

        bool has_missing_embeddings = false;
        for (const auto& sequence : request->get_running_sequences()) {
            OPENVINO_ASSERT(sequence->get_generated_len() >= sequence->get_generated_ids_embeds().size(),
                            "Generated embeddings count exceeds generated ids count.");
            has_missing_embeddings |= sequence->get_generated_len() != sequence->get_generated_ids_embeds().size();
        }

        if (has_missing_embeddings) {
            scheduler_output.m_scheduled_sequence_groups_ids.push_back(request_idx);
        }
    }

    if (!scheduler_output.m_scheduled_sequence_groups_ids.empty()) {
        m_model_runner->append_embeddings(m_requests, scheduler_output);
    }
}

bool ContinuousBatchingPipeline::ContinuousBatchingForSpeculativeDecodingImpl::is_requests_empty() {
    return m_requests.empty();
}

size_t ContinuousBatchingPipeline::ContinuousBatchingForSpeculativeDecodingImpl::get_processed_tokens_per_iteration() {
    return m_batch_size;
}

bool ContinuousBatchingPipeline::ContinuousBatchingForSpeculativeDecodingImpl::rewind_awaiting_request_prefix(
    uint64_t request_id,
    size_t processed_tokens) {
    std::lock_guard<std::mutex> lock{m_awaiting_requests_mutex};

    for (auto& request : m_awaiting_requests) {
        if (request->get_request_id() != request_id) {
            continue;
        }

        const size_t current_processed_tokens = request->get_num_processed_tokens();
        OPENVINO_ASSERT(processed_tokens <= current_processed_tokens,
                        "Cannot rewind awaiting request forward, request_id=",
                        request_id,
                        ", current_processed_tokens=",
                        current_processed_tokens,
                        ", target_processed_tokens=",
                        processed_tokens);
        if (processed_tokens < current_processed_tokens) {
            request->update_processed_tokens_num(processed_tokens);
            std::vector<SequenceGroup::Ptr> requests_to_cleanup{request};
            m_scheduler->clean_empty_blocks(requests_to_cleanup);
        }
        return true;
    }

    return false;
}

void
ContinuousBatchingPipeline::ContinuousBatchingForSpeculativeDecodingImpl::pull_awaiting_requests(bool is_pause_request) {
    std::lock_guard<std::mutex> lock{m_awaiting_requests_mutex};
    if (is_pause_request) {
        for (auto& awaiting_request : m_awaiting_requests) {
            awaiting_request->pause_generation(true);
        }
    }
    m_requests.insert(m_requests.end(), m_awaiting_requests.begin(), m_awaiting_requests.end());
    m_awaiting_requests.clear();
}

void ContinuousBatchingPipeline::ContinuousBatchingForSpeculativeDecodingImpl::pull_awaiting_request(
    uint64_t request_id) {
    std::lock_guard<std::mutex> lock{m_awaiting_requests_mutex};
    const auto found = std::find_if(m_awaiting_requests.begin(),
                                    m_awaiting_requests.end(),
                                    [request_id](const SequenceGroup::Ptr& request) {
                                        return request->get_request_id() == request_id;
                                    });
    OPENVINO_ASSERT(found != m_awaiting_requests.end(),
                    "Request ",
                    request_id,
                    " is not awaiting in the draft pipeline");
    (*found)->pause_generation(true);
    m_requests.push_back(*found);
    m_awaiting_requests.erase(found);
}

void ContinuousBatchingPipeline::ContinuousBatchingForSpeculativeDecodingImpl::multistep() {
    if (dflash_mode_enabled && !m_is_validation_mode_enabled) {
        dflash_draft_multistep();
        return;
    }
    bool to_generate = true;
    size_t generated_tokens_cnt = 0;

    // cycle to generate several tokens per one iteration for speculative decoding case
    while (to_generate) {
        generated_tokens_cnt++;

        const auto step_start = std::chrono::steady_clock::now();
        step();
        const auto step_end = std::chrono::steady_clock::now();
        const auto generation_duration = PerfMetrics::get_microsec(step_end - step_start);

        const auto num_generated_tokens = get_processed_tokens_per_iteration();
        auto pipeline_metrics = get_metrics();
        if (num_generated_tokens > 0) {
            raw_perf_metrics.m_durations.emplace_back(generation_duration);
            raw_perf_metrics.m_inference_durations[0] += MicroSeconds(pipeline_metrics.inference_duration);
            raw_perf_metrics.m_batch_sizes.emplace_back(num_generated_tokens);
        }

        if (eagle_mode_enabled || mtp_mode_enabled)
            m_model_runner->enable_hidden_state_import(false);
        to_generate = false;
        for (auto& request : m_requests) {
            if (should_pause_draft_generation(request, generated_tokens_cnt)) {
                request->pause_generation(true);
            }
            to_generate |= request->can_generate_tokens();
            m_scheduler->clear_expected_num_scheduled_tokens(request->get_request_id());
        }
    }
    if (eagle_mode_enabled || mtp_mode_enabled)
        m_model_runner->enable_hidden_state_import(true);
}

bool ContinuousBatchingPipeline::ContinuousBatchingForSpeculativeDecodingImpl::should_pause_draft_generation(
    const SequenceGroup::Ptr& request,
    size_t generated_tokens_cnt) const {
    if (eagle_mode_enabled) {
        return should_pause_eagle3_generation(request, generated_tokens_cnt);
    }
    if (mtp_mode_enabled) {
        return should_pause_mtp_generation(request, generated_tokens_cnt);
    }
    return should_pause_fast_draft_generation(request, generated_tokens_cnt);
}

bool ContinuousBatchingPipeline::ContinuousBatchingForSpeculativeDecodingImpl::should_pause_fast_draft_generation(
    const SequenceGroup::Ptr& request,
    size_t generated_tokens_cnt) const {
    const auto& sampling_params = request->get_sampling_parameters();
    if (!sampling_params.is_assisting_generation()) {
        // generate only one token in case of non speculative decoding
        return true;
    }
    if (!sampling_params.is_tree_search() && request->get_num_processed_tokens() >= request->get_prompt_len() &&
        (request->get_num_processed_tokens() - request->get_prompt_len() + 1) >= request->get_max_new_tokens() - 1) {
        return true;
    }
    if (request->get_num_processed_tokens() == 0 && sampling_params.num_return_sequences > 1) {
        return true;
    }
    if (sampling_params.assistant_confidence_threshold == 0.f && sampling_params.num_assistant_tokens.has_value() &&
        sampling_params.num_assistant_tokens.value() > 0 &&
        sampling_params.num_assistant_tokens.value() <= generated_tokens_cnt) {
        return true;
    }
    if (sampling_params.assistant_confidence_threshold > 0.f &&
        generated_tokens_cnt + 1 >= m_scheduler->get_config().max_num_batched_tokens) {
        // the target validates the candidates and their base token in one forward
        return true;
    }
    if (request->get_max_new_tokens() == 0) {
        return true;
    }
    if (request->get_num_processed_tokens() == request->get_prompt_len()) {
        return true;
    }
    if (!sampling_params.is_tree_search() && is_stop_token_id_hit_in_sequence_group(request, sampling_params.stop_token_ids)) {
        // in branching tree mode, we ignore the stop token, as we may have several candidates at the same tree layer
        return true;
    }
    if (sampling_params.is_tree_search() && sampling_params.tree_depth <= generated_tokens_cnt) {
        // ensure a stable tree structure
        return true;
    }
    return false;
}

}  // namespace ov::genai

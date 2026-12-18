// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "pipeline_impl.hpp"
#include <algorithm>
#include <chrono>
#include <numeric>
#include <optional>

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
    if (m_model_runner) {
        m_model_runner->set_initial_hidden_state(request->get_request_id(), ov::Tensor{});
    }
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

// `context` is the one of the device tensors of the draft runner, empty unless it runs on a single GPU.
ov::Tensor select_rows_by_indices(const ov::Tensor& tensor,
                                  const std::vector<size_t>& indices,
                                  const ov::RemoteContext& context = {}) {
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
    // the rows stay in the memory of `tensor`: on the device when the target's output is a device tensor
    ov::Tensor result;
    if (tensor.is<ov::RemoteTensor>() && context) {
        ov::RemoteContext remote_context = context;
        result = remote_context.create_tensor(tensor.get_element_type(), output_shape);
    } else {
        result = ov::Tensor(tensor.get_element_type(), output_shape);
    }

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

detail::DFlashDraftWindow detail::make_dflash_draft_window(const SequenceGroup& request,
                                                           size_t target_processed_tokens,
                                                           size_t candidate_position_offset,
                                                           bool block_may_follow_prompt_rows) {
    const auto running_sequences = request.get_running_sequences();
    OPENVINO_ASSERT(running_sequences.size() == 1, "DFlash draft supports one sequence per request.");
    DFlashDraftWindow window;
    window.committed_rows = request.get_num_processed_tokens();
    // The draft KV below the committed rows stays valid while the target recomputes preempted tokens.
    window.context_rows =
        target_processed_tokens > window.committed_rows ? target_processed_tokens - window.committed_rows : 0;

    // A block follows once the context reaches the token before the seed (the last generated token). Without
    // dynamic split fuse it also waits for a window after the prompt rows, since a step then runs either prompt or
    // generation windows; dynamic split fuse schedules the rest of the prompt and the block as one window. Near
    // max_new_tokens only the candidates the target can still validate are sampled. Every block follows at least one
    // context row, which keeps the blocks of different requests apart in the packed block rows that the DFlash-2
    // convolutions run over.
    const size_t num_assistant_tokens = request.get_sampling_parameters().num_assistant_tokens.value_or(0);
    const size_t generated_len = running_sequences.front()->get_generated_len();
    const size_t max_new_tokens = request.get_max_new_tokens();
    const size_t remaining_tokens = max_new_tokens > generated_len ? max_new_tokens - generated_len : 0;
    const bool starts_after_prompt = window.committed_rows >= request.get_prompt_len();
    const bool reaches_seed =
        generated_len > 0 && window.context_rows > 0 &&
        window.committed_rows + window.context_rows == request.get_prompt_len() + generated_len - 1;
    if (num_assistant_tokens > 0 && (starts_after_prompt || block_may_follow_prompt_rows) && reaches_seed &&
        remaining_tokens > 1) {
        window.block_rows = num_assistant_tokens + candidate_position_offset;
        window.candidate_rows = std::min(num_assistant_tokens, remaining_tokens - 1);
    }
    return window;
}

size_t detail::count_target_rows_up_to_processed_length(const GeneratedSequence& target) {
    const size_t rows = target.hidden_states ? target.hidden_states.get_shape()[0] : 0;
    const size_t first_position = target.hidden_states_first_position;
    return target.num_processed_tokens > first_position ? std::min(target.num_processed_tokens - first_position, rows)
                                                        : 0;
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
    bool need_adjust = false) {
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
    bool is_init_all_sequences_in_request = false) {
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
        result.inserted_tokens_cnt = init_request(request, candidates, logit_processor, true, true);
        request->set_num_validated_tokens(result.inserted_tokens_cnt);
        return result;
    }
    return {0, 0};
}

UpdateRequestResult
ContinuousBatchingPipeline::ContinuousBatchingForSpeculativeDecodingImpl::update_dflash_draft_request(
    const SequenceGroup::Ptr& request,
    const GeneratedSequences& candidates,
    bool is_update_logit_processor) {
    UpdateRequestResult result{0, 0};
    const uint64_t request_id = request->get_request_id();
    std::vector<Sequence::Ptr> running_sequences = request->get_running_sequences();
    if (candidates.empty() || running_sequences.empty()) {
        return result;
    }
    OPENVINO_ASSERT(running_sequences.size() == 1 && candidates.size() == 1,
                    "DFlash draft supports one sequence per request.");
    Sequence::Ptr sequence = running_sequences.front();
    const GeneratedSequence& target = candidates.begin()->second;

    // Sync tokens: drop the rejected candidates and append the target's tokens.
    m_sampler->create_logit_processor(request_id, request->get_sampling_parameters(), request->get_prompt_ids());
    auto& logit_processor = m_sampler->get_logit_processor(request_id);
    const size_t common_len = get_prefix_len(running_sequences, candidates).first;
    result.removed_tokens_cnt = remove_tokens_from_sequence(sequence, common_len, logit_processor);
    result.inserted_tokens_cnt = insert_tokens_to_sequence(sequence,
                                                           target.token_ids,
                                                           target.log_probs,
                                                           logit_processor,
                                                           is_update_logit_processor,
                                                           {});
    if (is_update_logit_processor) {
        logit_processor.update_generated_len(sequence->get_generated_len());
    }
    // The target has validated the candidates the proposals came with.
    sequence->clear_draft_proposals();

    // Plan the window. It reads the target's rows up to its processed length.
    const detail::DFlashDraftWindow window = detail::make_dflash_draft_window(*request,
                                                                              target.num_processed_tokens,
                                                                              m_dflash_candidate_position_offset,
                                                                              m_dflash_block_may_follow_prompt_rows);
    const size_t hidden_rows = detail::count_target_rows_up_to_processed_length(target);
    // The per-request runner and scheduler inputs are always overwritten, so no earlier request with the
    // same id leaves them behind.
    m_model_runner->set_initial_hidden_state(request_id, ov::Tensor{});
    if (m_scheduler) {
        m_scheduler->clear_expected_num_scheduled_tokens(request_id);
    }
    request->set_num_validated_tokens(0);
    if (hidden_rows < window.context_rows) {
        // The rows no longer reach the committed positions because an earlier window did not run, and the
        // draft cannot rebuild them. The draft request stops; the speculative step removes it, and the target
        // continues the request without speculation.
        GENAI_WARN("Request %llu: the DFlash draft could not run its window; continuing without speculative decoding.",
                   static_cast<unsigned long long>(request_id));
        request->set_generation_status(GenerationStatus::STOP);
        return result;
    }

    // Schedule the window: its target rows, the mask placeholders, and the processed length.
    if (window.context_rows > 0) {
        auto [roi_begin, roi_end] =
            utils::make_roi(target.hidden_states.get_shape(), 0, hidden_rows - window.context_rows, hidden_rows);
        // The view is read by the next draft forward, before the next target inference overwrites it.
        m_model_runner->set_initial_hidden_state(request_id,
                                                 ov::Tensor(target.hidden_states, roi_begin, roi_end));
    }
    for (size_t i = 1; i < window.block_rows; ++i) {
        sequence->append_token(m_dflash_mask_token_id, 0.0f);
    }
    const size_t window_rows = window.context_rows + window.block_rows;
    if (window_rows > 0) {
        // The committed rows are the only draft KV the window builds on. The rows past what the request
        // offers by itself are asked for as extra rows, as the Eagle3 and fast-draft updates do.
        request->update_processed_tokens_num(window.committed_rows);
        const size_t base_rows = request->get_num_available_tokens_for_batching();
        if (window_rows > base_rows) {
            request->set_num_validated_tokens(window_rows - base_rows);
        } else if (m_scheduler && window_rows < base_rows) {
            // A prefill chunk: the request offers the rest of its prompt, but the target exported rows only for
            // this chunk.
            m_scheduler->set_expected_num_scheduled_tokens(request_id, window_rows);
        }
        m_dflash_draft_windows[sequence->get_id()] = window;
    }
    request->pause_generation(window_rows == 0);
    return result;
}

UpdateRequestResult
ContinuousBatchingPipeline::ContinuousBatchingForSpeculativeDecodingImpl::update_request(uint64_t request_id,
                                                                                         const GeneratedSequences& candidates,
                                                                                         bool is_update_logit_processor) {
    UpdateRequestResult result{0, 0};
    for (auto& request : m_requests) {
        if (request_id != request->get_request_id()) {
            continue;
        }
        if (dflash_mode_enabled && !m_is_validation_mode_enabled) {
            return update_dflash_draft_request(request, candidates, is_update_logit_processor);
        }

        std::vector<Sequence::Ptr> running_sequences = request->get_running_sequences();
        OPENVINO_ASSERT(running_sequences.size() > 0);
        size_t min_generated_tokens, min_candidate_len;
        int num_tokens_needs_kv_update = -1;
        detail::MtpDraftUpdatePlan mtp_update_plan;
        bool has_mtp_update_plan = false;
        // Pause hidden-state-paired drafting when the main request was deferred.
        const bool requires_main_hidden_state =
            (eagle_mode_enabled || mtp_mode_enabled) && !m_is_validation_mode_enabled;
        // get_generated_requests() duplicates this request-level value into every candidate.
        // Keep one copy here and verify that producer invariant before using it for group-wide alignment.
        // Only the Eagle paths below read it, so the check stays off other strategies' hot path.
        std::optional<size_t> main_num_processed_tokens;
        if (eagle_mode_enabled) {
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
        }
        const auto published_hidden_state_it =
            std::find_if(candidates.begin(), candidates.end(), [](const auto& candidate) {
                return candidate.second.hidden_states && candidate.second.hidden_states.get_size() > 0;
            });
        const bool main_published_hidden_state = published_hidden_state_it != candidates.end();
        const bool should_pause_for_missing_main_hidden_state =
            requires_main_hidden_state && !main_published_hidden_state;
        if (running_sequences.front()->get_generated_len() == 0 && !request->get_num_tokens_to_validate()) {
            m_sampler->create_logit_processor(request_id, request->get_sampling_parameters(), request->get_prompt_ids());
            auto& logit_processor = m_sampler->get_logit_processor(request_id);
            result.inserted_tokens_cnt = init_request(request, candidates, logit_processor, is_update_logit_processor);
            min_generated_tokens = result.inserted_tokens_cnt;
            running_sequences = request->get_running_sequences();
            min_candidate_len = result.inserted_tokens_cnt;
            if (requires_main_hidden_state && main_published_hidden_state) {
                m_model_runner->set_initial_hidden_state(request_id,
                                                         published_hidden_state_it->second.hidden_states);
                if (mtp_mode_enabled && m_scheduler) {
                    m_scheduler->set_expected_num_scheduled_tokens(
                        request_id,
                        published_hidden_state_it->second.hidden_states.get_shape()[0]);
                }
            }
        } else {
            // update existing sequences by the candidates
            auto& logit_processor = m_sampler->get_logit_processor(request_id);
            // in tree search case, we only consider the prefix with the same token ids and same positions as valid prefix
            auto need_prefix_adjustment = request->get_sampling_parameters().is_tree_search() && !m_is_validation_mode_enabled;
            std::tie(min_generated_tokens, min_candidate_len) = get_prefix_len(running_sequences, candidates, need_prefix_adjustment);

            for (auto& running_sequence : running_sequences) {
                const GeneratedSequence* candidate_ptr = find_candidate_for(running_sequence, candidates);
                if (candidate_ptr == nullptr) {
                    continue;
                }

                result.removed_tokens_cnt = remove_tokens_from_sequence(running_sequence, min_generated_tokens, logit_processor);

                const auto& candidate_sequence = *candidate_ptr;
                std::vector<int64_t> candidate_token_ids = candidate_sequence.token_ids;
                std::vector<float> candidate_token_log_probs = candidate_sequence.log_probs;
                candidate_token_ids.resize(min_candidate_len);
                candidate_token_log_probs.resize(min_candidate_len);
                result.inserted_tokens_cnt = insert_tokens_to_sequence(running_sequence,
                                                                       candidate_token_ids,
                                                                       candidate_token_log_probs,
                                                                       logit_processor,
                                                                       is_update_logit_processor,
                                                                       candidate_sequence.draft_proposals);
                // handle hidden states for eagle mode
                if (eagle_mode_enabled && !m_is_validation_mode_enabled && result.inserted_tokens_cnt > 0) {
                    // Eagle mode hidden state management currently supports only single sequence
                    OPENVINO_ASSERT(running_sequences.size() == 1,
                                   "Eagle mode hidden state update currently supports only single sequence generation. "
                                   "Found ", running_sequences.size(), " sequences.");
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
                                       "Cannot remove ", result.removed_tokens_cnt,
                                       " tokens from hidden state with length ", current_len);
                        const size_t keep_len = current_len - result.removed_tokens_cnt;
                        indices.resize(keep_len);
                        std::iota(indices.begin(), indices.end(), 0);
                    } else {
                        result.inserted_tokens_cnt = 1; // reset to 1
                        OPENVINO_ASSERT(candidate_sequence.tree_metadata,
                                        "tree_search candidate is missing tree_metadata snapshot");
                        indices = candidate_sequence.tree_metadata->validated_indices;
                        auto total_candidates_count = candidate_sequence.tree_metadata->tree_position_ids.size();
                        result.removed_tokens_cnt = total_candidates_count - indices.size() + 1;
                    }

                    OPENVINO_ASSERT(!indices.empty(), "indices cannot be empty for hidden state selection");

                    // Select hidden states based on computed indices
                    ov::Tensor selected_hidden_state =
                        select_rows_by_indices(hidden_state, indices, m_model_runner->get_hidden_state_context());
                    OPENVINO_ASSERT(selected_hidden_state.get_shape()[0] >= 1,
                                   "Unexpected hidden state shape from the main model.");
                    m_model_runner->set_initial_hidden_state(request_id, selected_hidden_state);

                    // Calculate the number of tokens that need KV cache re-generation in draft model
                    // Safe cast: we know indices is not empty (asserted above)
                    num_tokens_needs_kv_update = static_cast<int>(indices.size()) - 1;
                } else if (mtp_mode_enabled && !m_is_validation_mode_enabled && result.inserted_tokens_cnt > 0) {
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
                    m_model_runner->set_initial_hidden_state(
                        request_id,
                        select_rows_by_indices(hidden_state, indices, m_model_runner->get_hidden_state_context()));
                    if (m_scheduler) {
                        m_scheduler->set_expected_num_scheduled_tokens(request_id,
                                                                       mtp_update_plan.hidden_state_count);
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
                     prompt_len = request->get_prompt_len(),
                     updated_context_len = min_candidate_len + prompt_len,
                     max_new_tokens = request->get_max_new_tokens();
        size_t generated_len = request->get_context_len() >= request->get_prompt_len() ? request->get_context_len() - request->get_prompt_len() + 1 : 0;

        // Update processed tokens count based on KV cache update requirements
        if (generated_len > 0) {
            if (has_mtp_update_plan) {
                OPENVINO_ASSERT(mtp_update_plan.processed_tokens_to_rewind <= num_processed_tokens,
                                "MTP processed-token rewind exceeds the processed prefix.");
                request->update_processed_tokens_num(num_processed_tokens -
                                                     mtp_update_plan.processed_tokens_to_rewind);
            } else if (num_tokens_needs_kv_update > 0) {
                // rewind to stable KV position accounting for tree structure
                request->update_processed_tokens_num(num_processed_tokens - result.removed_tokens_cnt + 1 - num_tokens_needs_kv_update);
            } else if (result.removed_tokens_cnt > 0) {
                // Fast draft or sequential EAGLE mode: rewind to last accepted token
                request->update_processed_tokens_num(num_processed_tokens - result.removed_tokens_cnt + 1);
            }
        }

        // Update validated token count for next generation phase
        if (num_tokens_needs_kv_update >= 0) {
            // Generation stage: use KV update count
            request->set_num_validated_tokens(num_tokens_needs_kv_update);
        } else if (m_is_validation_mode_enabled) {
            // Validation stage: the candidates of a window the main model has not run yet stay in the window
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

        // During prefill, the draft model should process the same number of prompt tokens as the main model to keep
        // them aligned. For the final prompt chunk, draft additionally processes the token generated by main.
        // This does not make draft exceed main in expected scheduling: draft prompt is one token shorter than main,
        // so this extra token only compensates that offset and keeps expected scheduled tokens bounded by main.
        const size_t current_num_processed_tokens = request->get_num_processed_tokens();
        const bool is_prompt_phase = current_num_processed_tokens < prompt_len;
        if (eagle_mode_enabled && !m_is_validation_mode_enabled && m_scheduler &&
            m_scheduler->get_config().dynamic_split_fuse && is_prompt_phase) {
            const size_t main_processed_tokens = main_num_processed_tokens.value_or(0);
            const size_t scheduled_delta = main_processed_tokens > current_num_processed_tokens
                                               ? main_processed_tokens - current_num_processed_tokens
                                               : 0;
            const size_t expected_num_scheduled_tokens = scheduled_delta + request->get_num_tokens_to_validate();
            if (expected_num_scheduled_tokens > 0) {
                m_scheduler->set_expected_num_scheduled_tokens(request_id, expected_num_scheduled_tokens);
            }
        }

        // Pause `draft_model` generation in three cases:
        // 1. `generated_len >= max_new_tokens - 1` to ensure the last token is generated by `main_model`.
        // 2. `result.inserted_tokens_cnt == 0` when generation has already started but `main_model` does not insert a
        //    new token in the current step, so the candidates of `main_model` wait for validation. A recompute
        //    preemption rewinds the processed tokens of the draft request, so `main_model` tells whether generation
        //    has started.
        // 3. (Eagle3 only) `main_model` has not started processing this request yet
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
            const bool should_pause_for_main_alignment =
                eagle_mode_enabled && main_num_processed_tokens.value_or(0) == 0;
            if (generated_len >= max_new_tokens - 1 || (has_generation_started && result.inserted_tokens_cnt == 0) ||
                should_pause_for_main_alignment || should_pause_for_missing_main_hidden_state) {
                pause_gen_status = true;
            }
            request->pause_generation(pause_gen_status);
        }
        break;
    }
    return result;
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

void ContinuousBatchingPipeline::ContinuousBatchingForSpeculativeDecodingImpl::dflash_draft_multistep() {
    bool ran_forward = false;
    // step() frees the requests that run out of KV cache, so their per-request inputs are cleared by id.
    std::vector<uint64_t> request_ids;
    request_ids.reserve(m_requests.size());
    for (const auto& request : m_requests) {
        request_ids.push_back(request->get_request_id());
    }
    if (!m_dflash_draft_windows.empty()) {
        step();
        // A step that schedules nothing returns before the forward and keeps the previous step's durations.
        ran_forward = get_metrics().scheduled_requests > 0;
    }
    for (const uint64_t request_id : request_ids) {
        m_scheduler->clear_expected_num_scheduled_tokens(request_id);
        m_model_runner->set_initial_hidden_state(request_id, ov::Tensor{});
    }

    size_t num_candidates = 0;
    size_t num_forwarded_rows = 0;
    for (auto& request : m_requests) {
        request->pause_generation(true);
        const auto running_sequences = request->get_running_sequences();
        if (running_sequences.empty()) {
            continue;
        }
        const auto window_it = m_dflash_draft_windows.find(running_sequences.front()->get_id());
        if (window_it == m_dflash_draft_windows.end()) {
            continue;
        }
        const detail::DFlashDraftWindow& window = window_it->second;
        const size_t processed_tokens = request->get_num_processed_tokens();
        const size_t forwarded_rows =
            processed_tokens > window.committed_rows ? processed_tokens - window.committed_rows : 0;
        num_forwarded_rows += forwarded_rows;
        const size_t first_candidate_row = window.context_rows + m_dflash_candidate_position_offset;
        if (forwarded_rows > first_candidate_row) {
            // The forward reached candidate rows, so the sampler removed every placeholder and appended the
            // candidates it sampled after the seed. A row source can end a block before its last candidate row.
            const size_t seed_generated_len =
                window.committed_rows + window.context_rows + 1 - request->get_prompt_len();
            num_candidates += running_sequences.front()->get_generated_len() - seed_generated_len;
        } else if (window.block_rows > 0) {
            // The sampler did not run, so the mask placeholders are still in the sequence.
            running_sequences.front()->remove_last_tokens(window.block_rows - 1);
        }
        // The next window starts at the seed: only the forwarded context rows keep their KV, and the block is
        // rewritten. The next update stops drafting if the target's rows no longer reach the committed rows.
        request->update_processed_tokens_num(std::min(processed_tokens, window.committed_rows + window.context_rows));
    }
    m_dflash_draft_windows.clear();
    // Candidates need embeddings before the next update can remove the rejected ones.
    sync_generated_embeddings();

    const float markov_head_duration =
        m_dflash_candidate_selector ? m_dflash_candidate_selector->take_inference_duration() : 0.0f;
    if (ran_forward) {
        const auto record = [](RawPerfMetrics& metrics, float duration, size_t batch_size) {
            metrics.m_durations.emplace_back(duration);
            metrics.m_inference_durations[0] += MicroSeconds(duration);
            metrics.m_batch_sizes.emplace_back(batch_size);
        };
        // The draft forward of step() is the step's backbone and counts the rows it ran, context rows included. Its
        // sampler call is the sampling, which runs the Markov head, and both count the candidates the step drafted.
        // A copy of the pipeline metrics drops the sampling duration.
        record(raw_perf_metrics, m_pipeline_metrics.inference_duration, num_forwarded_rows);
        if (m_dflash_candidate_selector && m_dflash_candidate_selector->has_markov_head()) {
            record(dflash_markov_head_perf_metrics, markov_head_duration, num_candidates);
        }
        record(dflash_sampling_perf_metrics,
               std::max(m_pipeline_metrics.sampling_duration - markov_head_duration, 0.0f),
               num_candidates);
    }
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
            const auto& sampling_params = request->get_sampling_parameters();
            if (!sampling_params.is_assisting_generation()) {
                // generate only one token in case of non speculative decoding
                request->pause_generation(true);
            } else if (!sampling_params.is_tree_search() && request->get_num_processed_tokens() >= request->get_prompt_len() &&
                (request->get_num_processed_tokens() - request->get_prompt_len() + 1) >= request->get_max_new_tokens() - 1) {
                request->pause_generation(true);
            } else if (request->get_num_processed_tokens() == 0 && sampling_params.num_return_sequences > 1) {
                request->pause_generation(true);
            } else if (sampling_params.assistant_confidence_threshold == 0.f &&
                       sampling_params.num_assistant_tokens.has_value() &&
                       sampling_params.num_assistant_tokens.value() > 0 &&
                       sampling_params.num_assistant_tokens.value() <= generated_tokens_cnt) {
                request->pause_generation(true);
            } else if (sampling_params.assistant_confidence_threshold > 0.f &&
                       generated_tokens_cnt + 1 >= m_scheduler->get_config().max_num_batched_tokens) {
                // the target validates the candidates and their base token in one forward
                request->pause_generation(true);
            } else if (request->get_max_new_tokens() == 0) {
                request->pause_generation(true);
            } else if (request->get_num_processed_tokens() == request->get_prompt_len()) {
                request->pause_generation(true);
            } else if (mtp_mode_enabled && request->get_num_processed_tokens() < request->get_prompt_len()) {
                request->pause_generation(true);
            } else if (!sampling_params.is_tree_search() && is_stop_token_id_hit_in_sequence_group(request, sampling_params.stop_token_ids)) {
                // in branching tree mode, we ignore the stop token, as we may have several candidates at the same tree layer
                request->pause_generation(true);
            } else if (sampling_params.is_tree_search() && sampling_params.tree_depth <= generated_tokens_cnt) {
                // ensure a stable tree structure
                request->pause_generation(true);
            } else if (eagle_mode_enabled && m_scheduler->get_config().dynamic_split_fuse &&
                       m_scheduler->get_expected_num_scheduled_tokens(request->get_request_id()) > 0 &&
                       request->get_num_processed_tokens() < request->get_prompt_len()) {
                // During the prompt processing phase, this is a safety measure to prevent `draft model` from
                // processing too many tokens that `main model` has not yet processed.
                request->pause_generation(true);
            }
            to_generate |= request->can_generate_tokens();
            m_scheduler->clear_expected_num_scheduled_tokens(request->get_request_id());
        }
    }
    if (eagle_mode_enabled || mtp_mode_enabled)
        m_model_runner->enable_hidden_state_import(true);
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

}

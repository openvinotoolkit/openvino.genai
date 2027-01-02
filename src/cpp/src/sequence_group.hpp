// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <vector>
#include <cassert>
#include <chrono>
#include <functional>
#include <limits>
#include <set>
#include <cstdlib>
#include <string_view>
#include <memory>
#include <optional>
#include <unordered_map>

#include "openvino/genai/generation_handle.hpp"
#include "openvino/genai/generation_config.hpp"
#include "generation_stream.hpp"
#include "logger.hpp"
#include "sampling/draft_proposal.hpp"

namespace ov::genai {
enum class SequenceStatus {
    RUNNING = 0,
    FINISHED = 1,
    OUT_OF_MEMORY = 2,
    WAITING = 3
};

enum class SequenceGroupType {
    TOKENS,
    EMBEDDINGS
};

// Representation of the values stored in the logits tensor passed to the sampler.
enum class LogitsType {
    RAW,
    LOG_PROBS
};

using TokenIds = std::vector<int64_t>;
using LogProbs = std::vector<float>;

struct TreeMetaData {
    std::vector<std::vector<uint8_t>> tree_mask;
    std::vector<std::vector<int64_t>> retrieve_indices;
    std::vector<int64_t> tree_position_ids;
    std::vector<size_t> validated_indices;
};

class SequenceGroup;

class Sequence {
    // This can be a problem if we launch two pipelines in the same application.
    static uint64_t _get_next_global_sequence_id() {
        const std::lock_guard<std::mutex> lock(m_counter_mutex);
        static uint64_t m_counter = 0;
        return m_counter++;
    }

    TokenIds m_generated_ids;
    LogProbs m_generated_log_probs;
    // Each is empty or has a row per generated token.
    std::vector<TokenLogprobs> m_top_logprobs;
    std::vector<std::vector<float>> m_token_id_logprobs;
    // Empty until a proposal is recorded, then aligned with m_generated_ids.
    std::vector<DraftProposalPtr> m_draft_proposals;
    uint64_t m_grouped_id;
    uint64_t m_id = _get_next_global_sequence_id();
    ov::Tensor m_hidden_state = ov::Tensor();
    size_t m_hidden_state_first_position = 0;
    // When enabled, one intermediate hidden state is kept per token position
    // (prefill batches are sliced into per-token tensors before accumulation)
    static constexpr size_t kMaxAccumulatedHiddenStates = 512;
    bool m_accumulate_hidden_states = false;
    bool m_hidden_state_cap_warned = false;
    std::vector<ov::Tensor> m_all_intermediate_hidden_states;
    SequenceStatus m_status = SequenceStatus::RUNNING;
    GenerationFinishReason m_finish_reason = GenerationFinishReason::NONE;
    float m_cumulative_log_prob = 0.0f;
    std::unordered_map<size_t, std::vector<int64_t>> m_prefix_hashes;
    size_t m_prefix_publication_limit = std::numeric_limits<size_t>::max();
    std::function<size_t(size_t, size_t)> m_prefix_hash_provider;
    SequenceGroup* m_sequence_group = nullptr;
    static std::mutex m_counter_mutex;
    std::vector<std::vector<float>> m_generated_ids_embeds;
    SequenceGroupType m_type;
    size_t m_hidden_size;
    std::vector<ov::Tensor> m_position_ids_list;
    int64_t m_rope_delta;
    TreeMetaData m_tree_metadata;

    // Embeddings hash calculation params
    static constexpr size_t m_embeddings_hash_max_num_values = 10; // max number of values used for embeddings hash calculation
    static constexpr size_t m_embeddings_hash_calculation_stride = 50; // the stride with which values are taken from embeddings vector

    size_t _make_hash(size_t content_length, size_t block_size);
    void truncate_prefix_hashes();

    static std::vector<int64_t> _reduce_embedding(const std::vector<float>& embedding);

    explicit Sequence(const uint64_t id, const SequenceGroupType type, const size_t hidden_size) : m_grouped_id(id), m_type(type), m_hidden_size(hidden_size) {}

    Sequence(const Sequence& seq, const uint64_t id) :
        m_generated_ids(seq.m_generated_ids),
        m_generated_log_probs(seq.m_generated_log_probs),
        m_top_logprobs(seq.m_top_logprobs),
        m_token_id_logprobs(seq.m_token_id_logprobs),
        m_draft_proposals(seq.m_draft_proposals),
        m_grouped_id(id),
        m_hidden_state(seq.m_hidden_state),
        m_hidden_state_first_position(seq.m_hidden_state_first_position),
        m_accumulate_hidden_states(seq.m_accumulate_hidden_states),
        m_hidden_state_cap_warned(seq.m_hidden_state_cap_warned),
        m_all_intermediate_hidden_states(seq.m_all_intermediate_hidden_states),
        m_status(seq.m_status),
        m_cumulative_log_prob(seq.m_cumulative_log_prob),
        m_prefix_hashes(seq.m_prefix_hashes),
        m_prefix_publication_limit(seq.m_prefix_publication_limit),
        m_prefix_hash_provider(seq.m_prefix_hash_provider),
        m_sequence_group(seq.m_sequence_group),
        m_generated_ids_embeds(seq.m_generated_ids_embeds),
        m_type(seq.m_type),
        m_hidden_size(seq.m_hidden_size),
        m_position_ids_list(seq.m_position_ids_list),
        m_rope_delta(seq.m_rope_delta),
        m_tree_metadata(seq.m_tree_metadata)
         {
        OPENVINO_ASSERT(seq.m_id != m_id);
    }

public:
    using Ptr = std::shared_ptr<Sequence>;
    using CPtr = std::shared_ptr<const Sequence>;

    static Sequence::Ptr create(const uint64_t id, const SequenceGroupType type = SequenceGroupType::TOKENS, const size_t hidden_size = 0) {
        return Sequence::Ptr(new Sequence(id, type, hidden_size));
    }

    static Sequence::Ptr fork(Sequence::CPtr sequence, const uint64_t id) {
        return Sequence::Ptr(new Sequence(*sequence, id));
    }

    bool operator ==(const Sequence& other) const {
        return other.m_id == m_id;
    }

    uint64_t get_id() const {
        return m_id;
    }

    uint64_t get_grouped_id() const {
        return m_grouped_id;
    }

    bool has_finished() const {
        return m_status == SequenceStatus::FINISHED;
    }

    bool is_running() const {
        return m_status == SequenceStatus::RUNNING;
    }

    bool out_of_memory() const {
        return m_status == SequenceStatus::OUT_OF_MEMORY;
    }

    bool is_waiting() const {
        return m_status == SequenceStatus::WAITING;
    }

    void set_status(SequenceStatus status) {
        m_status = status;
    }

    GenerationFinishReason get_finish_reason() const {
        return m_finish_reason;
    }

    void set_finish_reason(GenerationFinishReason finish_reason) {
        m_finish_reason = finish_reason;
    }

    void append_token(int64_t token_id, float log_prob) {
        m_cumulative_log_prob += log_prob;
        m_generated_log_probs.push_back(log_prob);
        m_generated_ids.push_back(token_id);
        if (!m_draft_proposals.empty()) {
            m_draft_proposals.emplace_back();
        }
    }

    // Rows of the last appended token.
    void append_top_logprobs(TokenLogprobs&& top_logprobs) {
        m_top_logprobs.push_back(std::move(top_logprobs));
    }

    void append_token_id_logprobs(std::vector<float>&& token_id_logprobs) {
        m_token_id_logprobs.push_back(std::move(token_id_logprobs));
    }

    // first_position is the token position of the first row.
    void update_hidden_state(const ov::Tensor& tensor, size_t first_position = 0) {
        m_hidden_state = tensor;
        m_hidden_state_first_position = first_position;
    }

    ov::Tensor get_hidden_state() const {
        return m_hidden_state;
    }

    size_t get_hidden_state_first_position() const {
        return m_hidden_state_first_position;
    }

    void set_tree_metadata(TreeMetaData metadata) {
        m_tree_metadata = std::move(metadata);
    }

    const TreeMetaData& get_tree_metadata() const {
        return m_tree_metadata;
    }

    // A position computed again after preemption replaces its earlier state, so the vector stays
    // indexed by absolute token position.
    void set_intermediate_hidden_state(size_t position, const ov::Tensor& tensor) {
        if (!m_accumulate_hidden_states || tensor.get_size() == 0) {
            return;
        }
        if (position >= kMaxAccumulatedHiddenStates && !m_hidden_state_cap_warned) {
            GENAI_WARN("Hidden state accumulation cap reached (%zu tokens); stopping accumulation",
                       kMaxAccumulatedHiddenStates);
            m_hidden_state_cap_warned = true;
            return;
        }
        // Preemption can compute a position past the cap again after the warning was logged.
        // A prefix restored without prefill_intermediate_hidden_states() belongs to a request that did
        // not ask for hidden states; its later hidden states cannot be indexed, so they are dropped.
        if (position >= kMaxAccumulatedHiddenStates || position > m_all_intermediate_hidden_states.size()) {
            return;
        }
        ov::Tensor copy(tensor.get_element_type(), tensor.get_shape());
        tensor.copy_to(copy);
        if (position == m_all_intermediate_hidden_states.size()) {
            m_all_intermediate_hidden_states.push_back(std::move(copy));
        } else {
            m_all_intermediate_hidden_states[position] = std::move(copy);
        }
    }

    /// @param hidden_states Hidden states restored from the prefix cache, for positions [0, hidden_states.size()).
    void prefill_intermediate_hidden_states(std::vector<ov::Tensor> hidden_states) {
        OPENVINO_ASSERT(m_all_intermediate_hidden_states.empty(),
                        "Restored hidden states must precede every computed one");
        if (hidden_states.size() > kMaxAccumulatedHiddenStates) {
            hidden_states.resize(kMaxAccumulatedHiddenStates);
        }
        m_all_intermediate_hidden_states = std::move(hidden_states);
    }

    void set_accumulate_hidden_states(bool enable) {
        m_accumulate_hidden_states = enable;
        m_hidden_state_cap_warned = false;
        if (enable) {
            m_all_intermediate_hidden_states.reserve(256);
        }
    }

    const std::vector<ov::Tensor>& get_all_intermediate_hidden_states() const {
        return m_all_intermediate_hidden_states;
    }

    // removes n last tokens and updates cumulative log prob
    // used to remove stop_string from the output
    void remove_last_tokens(int n) {
        OPENVINO_ASSERT(n >= 0, "Number of tokens to remove must be greater than or equal to 0");
        OPENVINO_ASSERT(m_generated_ids.size() >= n, "Cannot remove more tokens than has been generated");
        for (int i = 0; i < n; i++) {
            m_cumulative_log_prob -= m_generated_log_probs.back();
            m_generated_log_probs.pop_back();
            m_generated_ids.pop_back();
            if (!m_top_logprobs.empty()) {
                m_top_logprobs.pop_back();
            }
            if (!m_token_id_logprobs.empty()) {
                m_token_id_logprobs.pop_back();
            }
            if (!m_draft_proposals.empty()) {
                m_draft_proposals.pop_back();
            }
        }
        if (m_type == SequenceGroupType::EMBEDDINGS) {
            const size_t tokens_to_remove = static_cast<size_t>(n);
            const size_t embeds_to_remove = tokens_to_remove;
            const size_t position_ids_to_remove = tokens_to_remove;
            OPENVINO_ASSERT(embeds_to_remove <= m_generated_ids_embeds.size(), "Cannot remove more embeds than has been generated in embeddings");
            OPENVINO_ASSERT(position_ids_to_remove <= m_position_ids_list.size(), "Cannot remove more position ids than has been generated in position_ids");

            truncate_generated_ids_embeds(embeds_to_remove);
            truncate_position_ids(position_ids_to_remove);
        }
        truncate_prefix_hashes();
    }

    GenerationOutput get_last_generation_output(size_t token_cnt = 1, size_t num_token_to_ignore = 0) {
        GenerationOutput output;
        if (token_cnt > 0) {
            OPENVINO_ASSERT(m_generated_ids.size());
            output.score = get_cumulative_log_prob();

            auto generated_token_id = get_generated_ids();
            auto generated_log_probs = get_generated_log_probs();

            OPENVINO_ASSERT(get_generated_len() >= token_cnt);
            if (get_generated_len() > num_token_to_ignore) {
                auto offset = get_generated_len() - token_cnt - num_token_to_ignore;
                auto offset_back = get_generated_len() - num_token_to_ignore;

                std::vector<int64_t> token_id(generated_token_id.begin() + offset, generated_token_id.begin() + offset_back);
                std::vector<float> log_probs(generated_log_probs.begin() + offset, generated_log_probs.begin() + offset_back);

                output.generated_ids = std::move(token_id);
                output.generated_log_probs = std::move(log_probs);
                output.finish_reason = get_finish_reason();
                if (!m_top_logprobs.empty()) {
                    output.top_logprobs.assign(m_top_logprobs.begin() + offset, m_top_logprobs.begin() + offset_back);
                }
                if (!m_token_id_logprobs.empty()) {
                    output.token_id_logprobs.assign(m_token_id_logprobs.begin() + offset,
                                                    m_token_id_logprobs.begin() + offset_back);
                }
            }
        }
        return output;
    }

    size_t get_generated_len() const {
        return m_generated_ids.size();
    }

    const TokenIds & get_generated_ids() const {
        return m_generated_ids;
    }

    const std::vector<TokenLogprobs>& get_top_logprobs() const {
        return m_top_logprobs;
    }

    const std::vector<std::vector<float>>& get_token_id_logprobs() const {
        return m_token_id_logprobs;
    }

    const LogProbs & get_generated_log_probs() const {
        return m_generated_log_probs;
    }

    float get_cumulative_log_prob() const {
        return m_cumulative_log_prob;
    }

    void update_generated_log_prob(size_t idx, float log_prob) {
        OPENVINO_ASSERT(idx < m_generated_log_probs.size());
        m_cumulative_log_prob += log_prob - m_generated_log_probs[idx];
        m_generated_log_probs[idx] = log_prob;
    }

    void set_draft_proposal(size_t idx, DraftProposalPtr proposal) {
        if (m_draft_proposals.empty()) {
            m_draft_proposals.resize(m_generated_ids.size());
        }
        OPENVINO_ASSERT(idx < m_draft_proposals.size());
        m_draft_proposals[idx] = std::move(proposal);
    }

    void set_draft_proposal(size_t idx, DraftProposal proposal) {
        set_draft_proposal(idx, std::make_shared<const DraftProposal>(std::move(proposal)));
    }

    const DraftProposal& get_draft_proposal(size_t idx) const {
        static const DraftProposal empty_proposal;
        if (m_draft_proposals.empty()) {
            return empty_proposal;
        }
        OPENVINO_ASSERT(idx < m_draft_proposals.size());
        const auto& proposal = m_draft_proposals[idx];
        return proposal ? *proposal : empty_proposal;
    }

    const std::vector<DraftProposalPtr>& get_draft_proposals() const {
        return m_draft_proposals;
    }

    void clear_draft_proposal(size_t idx) {
        if (m_draft_proposals.empty()) {
            return;
        }
        OPENVINO_ASSERT(idx < m_draft_proposals.size());
        m_draft_proposals[idx].reset();
    }

    void clear_draft_proposals() {
        m_draft_proposals.clear();
    }

    float get_beam_search_score(const ov::genai::GenerationConfig& sampling_params) const {
        float cumulative_log_prob = get_cumulative_log_prob(), current_length = get_generated_len();
        float score = cumulative_log_prob / std::pow(current_length, sampling_params.length_penalty);
        return score;
    }

    // Each KV block can be uniquely identified by
    void set_sequence_group_ptr(SequenceGroup* sequence_group) {
        assert(sequence_group != nullptr);
        m_sequence_group = sequence_group;
    }

    const std::vector<std::vector<float>>& get_generated_ids_embeds() const {
        OPENVINO_ASSERT(m_type == ov::genai::SequenceGroupType::EMBEDDINGS);
        return m_generated_ids_embeds;
    }

    void append_generated_ids_embeds(ov::Tensor generated_ids_embeds) {
        OPENVINO_ASSERT(m_type == SequenceGroupType::EMBEDDINGS);
        auto embeds_count = generated_ids_embeds.get_shape()[1];
        OPENVINO_ASSERT(m_hidden_size == generated_ids_embeds.get_shape()[2]);

        auto current_embeds_size = m_generated_ids_embeds.size();
        for (size_t i = current_embeds_size, idx = 0; i < current_embeds_size + embeds_count; i++, idx++) {
            m_generated_ids_embeds.emplace_back(std::vector<float>());
            m_generated_ids_embeds[i].resize(m_hidden_size);
            std::copy_n(generated_ids_embeds.data<float>() + idx * m_hidden_size, m_hidden_size, m_generated_ids_embeds[i].begin());

        }
    }
    void truncate_generated_ids_embeds(size_t num_tokens) {
        OPENVINO_ASSERT(m_type == SequenceGroupType::EMBEDDINGS);
        OPENVINO_ASSERT(num_tokens <= m_generated_ids_embeds.size());
        // remove the last num_tokens embeddings
        if (num_tokens > 0) {
            m_generated_ids_embeds.resize(m_generated_ids_embeds.size() - num_tokens);
        }
    }

    void truncate_position_ids(size_t num_tokens) {
        OPENVINO_ASSERT(m_type == ov::genai::SequenceGroupType::EMBEDDINGS);
        OPENVINO_ASSERT(num_tokens <= m_position_ids_list.size());
        // remove the last num_tokens position ids
        if (num_tokens > 0)
            m_position_ids_list.resize(m_position_ids_list.size() - num_tokens);
    }

    void append_position_ids(const ov::Tensor& position_ids) {
        size_t seq_len_shape_idx = position_ids.get_shape().size() == 3 ? 2 : 1;
        size_t position_ids_len = position_ids.get_shape()[seq_len_shape_idx];
        if (position_ids_len == 1) {
            m_position_ids_list.push_back(position_ids);
            return;
        }
        ov::Shape position_ids_elem_shape = position_ids.get_shape();
        position_ids_elem_shape[seq_len_shape_idx] = 1;

        for (size_t idx = 0; idx < position_ids_len; idx ++) {

            ov::Tensor position_ids_elem(position_ids.get_element_type(), position_ids_elem_shape);
            const auto [begin, end] = get_position_ids_elem_coordinates(position_ids_elem.get_shape(), idx, true);

            ov::Tensor src_roi(position_ids, begin, end);
            src_roi.copy_to(position_ids_elem);
            m_position_ids_list.push_back(position_ids_elem);
        }
    }

    void set_rope_delta(int64_t rope_delta) {
        m_rope_delta = rope_delta;
    }

    const std::vector<ov::Tensor>& get_position_ids_list() const {
        OPENVINO_ASSERT(m_type == ov::genai::SequenceGroupType::EMBEDDINGS);
        return m_position_ids_list;
    }

    const int64_t get_rope_delta() const {
        OPENVINO_ASSERT(m_type == ov::genai::SequenceGroupType::EMBEDDINGS);
        return m_rope_delta;
    }

    std::shared_ptr<SequenceGroup> get_sequence_group_ptr() const;

    // Each KV block can be uniquely identified by
    // the tokens within the block and the tokens in the prefix before the block.
    // hash(prefix tokens + block tokens) <--> KV Block
    size_t get_hash(size_t content_length, size_t block_size);
    size_t get_hash(size_t block_size);

    /// @return Number of leading positions get_hash() can identify. A stop-string trim can make it smaller
    /// than the number of processed tokens.
    size_t get_prefix_identity_length() const;

    void set_prefix_cache_policy(size_t publication_limit,
                                 std::function<size_t(size_t, size_t)> hash_provider = {}) {
        OPENVINO_ASSERT(m_prefix_hashes.empty(), "Prefix cache policy must be set before hashing");
        m_prefix_publication_limit = publication_limit;
        m_prefix_hash_provider = std::move(hash_provider);
    }

    size_t get_prefix_publication_limit() const {
        return m_prefix_publication_limit;
    }

    static std::pair<ov::Coordinate, ov::Coordinate> get_position_ids_elem_coordinates(const ov::Shape& position_ids_elem_shape, size_t idx, bool need_batch_dimension) {

        ov::Coordinate begin;
        ov::Coordinate end;
        if (position_ids_elem_shape.size() == 3) {
            begin = ov::Coordinate{0, 0, idx};
            end = ov::Coordinate{position_ids_elem_shape[0], 1, idx + 1};
        }
        else if (position_ids_elem_shape.size() == 2) {
            if (need_batch_dimension) {
                begin = ov::Coordinate{0, idx};
                end = ov::Coordinate{1, idx + 1};
            }
            else {
                begin = ov::Coordinate{idx};
                end = ov::Coordinate{idx + 1};
            }
        }
        else {
            OPENVINO_THROW("Unexpected rank of position ids element. Expected rank 2 or 3, got: " + std::to_string(position_ids_elem_shape.size()));
        }
        return {begin, end};
    }
};

// contains a list of Sequences in generic case (beam search or parallel sampling)
// - each sequence shares the same prompt and KV-caches for prompt
// - in case of beam search each sequence also shares specific part of generic phase
//   via reference counter mechanism on BlockManager level
class SequenceGroup  : public std::enable_shared_from_this<SequenceGroup> {
    uint64_t m_request_id;
    std::vector<Sequence::Ptr> m_sequences;
    ov::genai::GenerationConfig m_sampling_params;
    TokenIds m_prompt_ids;
    std::vector<std::vector<float>> m_input_embeds;
    // Set for a request whose prompt is another request's without its first tokens: the rows are read from that request.
    std::shared_ptr<SequenceGroup> m_input_embeds_owner;
    size_t m_input_embeds_offset = 0;
    size_t m_hidden_size = 0;
    bool m_has_deferred_embeds = false;
    bool m_is_identified_by_prompt_ids = false;
    std::optional<std::vector<int64_t>> m_token_type_ids;

    ov::Tensor m_deepstack_visual_embeds;
    std::optional<std::vector<bool>> m_visual_pos_masks;
    
    ov::Tensor m_per_layer_inputs;

    ov::Tensor m_ngram_embeddings;
    ov::Tensor m_ngram_history;

    std::vector<float> m_prompt_log_probs;
    // GenerationConfig::top_logprobs and logprob_token_ids results of the prompt tokens for echo, by prompt position.
    // Each is empty if not requested.
    std::vector<TokenLogprobs> m_prompt_top_logprobs;
    std::vector<std::vector<float>> m_prompt_token_id_logprobs;
    bool m_skip_prompt_token_logprobs_in_handle_outputs = false;
    GenerationStream::Ptr m_generation_stream;
    size_t m_num_evicted_tokens = 0;
    bool m_has_echoed = false;
    SequenceGroupType m_sequence_group_type;

    uint64_t m_next_sequence_id = 0;

    // amount of processed tokens, e.g. prompt can be processed using multiple consequence inferences
    // so, we need to track which part of the prompt we have already processed
    size_t m_num_processed_tokens = 0;
    // a number of scheduled tokens by ContinuousBatchingScheduler::schedule logic
    size_t m_num_scheduled_tokens = 0;
    // context length of longest sequence within a group
    size_t m_max_content_len = 0;
    // max validation length within a group to check generated tokens
    size_t m_num_validation_tokens = 0;
    // flag to enable/disable token generation, e.g. in speculative decoding scenario
    bool m_is_gen_paused = false;
    LogitsType m_logits_type = LogitsType::RAW;
    // output seq len at current iteration
    size_t m_output_seq_len = 0;

    size_t m_num_streamed_tokens = 0, m_stream_window_size = 0;
    bool m_terminal_notification_sent = false;
    TimePoint m_start_time = std::chrono::steady_clock::now();
    PerfMetrics m_perf_metrics;

    SequenceGroup(uint64_t request_id, const ov::genai::GenerationConfig& sampling_params)
        : m_request_id(request_id),
          m_sampling_params(sampling_params),
          m_sequence_group_type(SequenceGroupType::TOKENS),
          m_generation_stream(GenerationStream::create()) { }

    bool out_of_memory() const {
        for (size_t seq_id = 0; seq_id < m_sequences.size(); ++seq_id) {
            if (m_sequences[seq_id]->out_of_memory()) {
                return true;
            }
        }
        return false;
    }

    void stream_output() {
        deliver_notification(prepare_notification());
    }

    // Puts the top_logprobs and logprob_token_ids results of the prompt tokens [first, last) in front of the output's.
    void prepend_prompt_token_logprobs(GenerationOutput& output, size_t first, size_t last) const {
        if (m_skip_prompt_token_logprobs_in_handle_outputs) {
            return;
        }
        if (!m_prompt_top_logprobs.empty()) {
            output.top_logprobs.insert(output.top_logprobs.begin(),
                                       m_prompt_top_logprobs.begin() + first,
                                       m_prompt_top_logprobs.begin() + last);
        }
        if (!m_prompt_token_id_logprobs.empty()) {
            output.token_id_logprobs.insert(output.token_id_logprobs.begin(),
                                            m_prompt_token_id_logprobs.begin() + first,
                                            m_prompt_token_id_logprobs.begin() + last);
        }
    }

public:
    using Ptr = std::shared_ptr<SequenceGroup>;
    using CPtr = std::shared_ptr<const SequenceGroup>;

    // const_cast is safe as ov::Tensor only views the data and doesn't modify it.
    SequenceGroup(uint64_t request_id, const TokenIds& input_ids, const ov::genai::GenerationConfig& sampling_params)
        : SequenceGroup(request_id, ov::Tensor(ov::element::i64, ov::Shape{input_ids.size()}, const_cast<int64_t*>(input_ids.data())), sampling_params, std::nullopt) {
    }

    SequenceGroup(uint64_t request_id,
                  const ov::Tensor& input_ids,
                  const ov::genai::GenerationConfig& sampling_params,
                  const std::optional<std::unordered_map<std::string, ov::Tensor>>& lm_extra_inputs = std::nullopt,
                  const std::optional<ov::Tensor>& position_ids = std::nullopt,
                  const std::optional<int64_t>& rope_delta = std::nullopt,
                  const std::optional<ov::Tensor>& prompt_ids = std::nullopt,
                  // Not 0: input_ids are the token IDs of an embeddings request. Its rows start empty and are filled with
                  // set_input_embeds() right before they run, so a prefix restored from the cache is never embedded.
                  size_t deferred_hidden_size = 0)
        : SequenceGroup(request_id, sampling_params) {
        size_t prompt_len;
        size_t hidden_size = deferred_hidden_size;
        if (input_ids.get_shape().size() > 1) {
            prompt_len = input_ids.get_shape()[1];
        } else {
            prompt_len = input_ids.get_size();
        }
        OPENVINO_ASSERT(prompt_len > 0, "Prompt length cannot be 0");

        if (input_ids.get_element_type() == ov::element::i64) {
            m_prompt_ids.resize(prompt_len);
            std::copy_n(input_ids.data<const int64_t>(), prompt_len, m_prompt_ids.begin());
            if (deferred_hidden_size > 0) {
                m_has_deferred_embeds = true;
                m_is_identified_by_prompt_ids = true;
                m_input_embeds.resize(prompt_len);
                m_sequence_group_type = SequenceGroupType::EMBEDDINGS;
            } else {
                m_sequence_group_type = SequenceGroupType::TOKENS;
            }
        } else if (input_ids.get_element_type() == ov::element::f32) {
            hidden_size = input_ids.get_shape()[2];
            m_input_embeds.resize(prompt_len);
            for (size_t i = 0; i < prompt_len; i++) {
                m_input_embeds[i].resize(hidden_size);
                std::copy_n(input_ids.data<const float>() + i * hidden_size, hidden_size, m_input_embeds[i].begin());
            }
            if (prompt_ids.has_value()) {
                const ov::Tensor& tokens = prompt_ids.value();
                OPENVINO_ASSERT(tokens.get_element_type() == ov::element::i64);
                m_prompt_ids.resize(tokens.get_size());
                std::copy_n(tokens.data<const int64_t>(), tokens.get_size(), m_prompt_ids.begin());
            }

            if (lm_extra_inputs.has_value()) {
                for (const auto& [input_name, tensor] : lm_extra_inputs.value()) {
                    if (input_name == "deepstack_visual_embeds") {
                        m_deepstack_visual_embeds = ov::Tensor(tensor.get_element_type(), tensor.get_shape());
                        tensor.copy_to(m_deepstack_visual_embeds);
                    } else if (input_name == "visual_pos_masks") {
                        m_visual_pos_masks = std::vector<bool>(tensor.data<const bool>(), tensor.data<const bool>() + tensor.get_size());
                    } else if (input_name == "per_layer_inputs") {
                        OPENVINO_ASSERT(tensor.get_element_type() == ov::element::f32, "per_layer_inputs must have element type f32");
                        const auto& shape = tensor.get_shape();
                        OPENVINO_ASSERT(shape.size() == 4 && shape[0] == 1,
                            "per_layer_inputs must have shape [1, tokens, num_hidden_layers, hidden_size]");
                        m_per_layer_inputs = ov::Tensor(tensor.get_element_type(), shape);
                        tensor.copy_to(m_per_layer_inputs);
                    } else if (input_name == "token_type_ids") {
                        m_token_type_ids = std::vector<int64_t>(
                            tensor.data<const int64_t>(),
                            tensor.data<const int64_t>() + tensor.get_size()
                        );
                    } else if (input_name == "ngram_embeddings") {
                        OPENVINO_ASSERT(tensor.get_element_type() == ov::element::f32, "ngram_embeddings must have element type f32");
                        const auto& shape = tensor.get_shape();
                        OPENVINO_ASSERT(shape.size() == 4 && shape[0] == 1 && shape[1] == prompt_len,
                            "ngram_embeddings must have shape [1, tokens, num_ple_layers, ple_embed_dim], got ", shape);
                        m_ngram_embeddings = ov::Tensor(tensor.get_element_type(), shape);
                        tensor.copy_to(m_ngram_embeddings);
                    } else if (input_name == "ngram_history") {
                        m_ngram_history = ov::Tensor(tensor.get_element_type(), tensor.get_shape());
                        tensor.copy_to(m_ngram_history);
                    } else {
                        OPENVINO_THROW("Unsupported extra input for LLM: " + input_name);
                    }
                }
            }
            
            m_sequence_group_type = SequenceGroupType::EMBEDDINGS;
        }
        else {
            OPENVINO_THROW("Unknown tensor format.");
        }
        m_hidden_size = hidden_size;
        m_prompt_log_probs.reserve(prompt_len);
        if (m_sampling_params.echo) {
            // The first prompt token keeps empty results: no token precedes it.
            m_prompt_top_logprobs.resize(m_sampling_params.top_logprobs > 0 ? prompt_len : 0);
            m_prompt_token_id_logprobs.resize(m_sampling_params.logprob_token_ids.empty() ? 0 : prompt_len);
        }

        auto sequence = Sequence::create(m_next_sequence_id++, m_sequence_group_type, hidden_size);

        if (position_ids.has_value()) {
            sequence->append_position_ids(*position_ids);
        }
        if (rope_delta.has_value()) {
            sequence->set_rope_delta(*rope_delta);
        }

        // create a single sequence
        add_sequence(sequence);
    }

    void add_sequence(const Sequence::Ptr & sequence) {
        sequence->set_sequence_group_ptr(this);
        m_sequences.emplace_back(sequence);
    }

    void remove_sequence(uint64_t sequence_id) {
        auto remove_it = std::remove_if(m_sequences.begin(), m_sequences.end(), [sequence_id] (Sequence::Ptr seq) {
            return seq->get_id() == sequence_id;
        });
        OPENVINO_ASSERT(remove_it != m_sequences.end(), "Failed to remove sequence with specified ID");
        m_sequences.erase(remove_it);
    }

    size_t get_prompt_len() const {
        if (m_sequence_group_type == SequenceGroupType::EMBEDDINGS) {
            return m_has_deferred_embeds ? m_prompt_ids.size() : m_input_embeds.size();
        }
        else if (m_sequence_group_type == SequenceGroupType::TOKENS) {
            return m_prompt_ids.size();
        }
        else {
            OPENVINO_THROW("Not implemented.");
        }
    }

    void pause_generation(bool status) {
        m_is_gen_paused = status;
    }

    // a sequence group can generate new tokens if it already processed m_max_content_len before
    bool can_generate_tokens() const {
        return m_max_content_len + m_num_validation_tokens >= get_prompt_len() && !m_is_gen_paused;
    }

    Sequence::Ptr operator[] (size_t index) {
        OPENVINO_ASSERT(m_sequences.size() > index);
        return m_sequences[index];
    }

    Sequence::CPtr operator[] (size_t index) const {
        OPENVINO_ASSERT(m_sequences.size() > index);
        return m_sequences[index];
    }

    size_t num_total_seqs() const {
        return m_sequences.size();
    }

    size_t num_running_seqs() const {
        return std::count_if(m_sequences.begin(), m_sequences.end(), [] (Sequence::CPtr seq) {
            return seq->is_running();
        });
    }

    bool has_finished() const {
        return !is_running();
    }

    bool is_running() const {
        return num_running_seqs() > 0;
    }

    const std::vector<Sequence::Ptr>& get_sequences() const {
        return m_sequences;
    }

    /**
     * @param seq_id Sequence identifier
     * @return Whether this group has the sequence with this ID.
     */
    bool has_sequence_with_id(size_t seq_id) const {
        auto it = std::find_if(m_sequences.begin(), m_sequences.end(), [seq_id](const Sequence::Ptr& val) {return val->get_id() == seq_id;});
        return it != m_sequences.end();
    }

    /**
     * @param seq_id Sequence identifier
     * @return Pointer to the sequence with this ID.
     * @throw ov::Exception if the sequence with ID seq_id is not in this SequenceGroup
     */
    Sequence::Ptr get_sequence_by_id(size_t seq_id) const {
        auto it = std::find_if(m_sequences.begin(), m_sequences.end(), [seq_id](const Sequence::Ptr& val) {return val->get_id() == seq_id;});
        OPENVINO_ASSERT(it != m_sequences.end(), "sequence with id ", seq_id, " not found in sequence group with request id ", m_request_id);
        return *it;
    }

    // must be used only after sequence group generation loop has finished (either by length or OOM)
    // or stopped / cancelled via streamer / generation_stream->stop() / generation_stream->cancel()
    std::vector<Sequence::CPtr> get_finished_sequences() const {
        std::vector<Sequence::CPtr> finished_seqs;
        finished_seqs.reserve(num_total_seqs());

        for (size_t seq_id = 0; seq_id < m_sequences.size(); ++seq_id) {
            if (m_sequences[seq_id]->has_finished() || m_sequences[seq_id]->out_of_memory() || handle_stopped() || handle_cancelled()) {
                finished_seqs.push_back(m_sequences[seq_id]);
            }
        }

        OPENVINO_ASSERT(finished_seqs.size() == num_total_seqs(), "Internal error: get_finished_sequences() must be called when all sequences are "
            "either finished / ignored by OOM or dropped via GenerationStream::stop() / GenerationStream::cancel()");

        std::sort(finished_seqs.begin(), finished_seqs.end(), [this] (Sequence::CPtr s1, Sequence::CPtr s2) -> bool {
            bool is_beam_search = m_sampling_params.is_beam_search();
            const float score_1 = is_beam_search ? s1->get_beam_search_score(m_sampling_params) : s1->get_cumulative_log_prob();
            const float score_2 = is_beam_search ? s2->get_beam_search_score(m_sampling_params) : s2->get_cumulative_log_prob();
            return score_1 > score_2;
        });

        return finished_seqs;
    }

    // returns running or waiting sequences
    std::vector<Sequence::Ptr> get_not_finished_sequences() {
        std::vector<Sequence::Ptr> running_seqs;
        for (size_t seq_id = 0; seq_id < m_sequences.size(); ++seq_id) {
            if (!m_sequences[seq_id]->has_finished()) {
                running_seqs.emplace_back(m_sequences[seq_id]);
            }
        }

        return running_seqs;
    }

    std::vector<Sequence::Ptr> get_running_sequences() {
        std::vector<Sequence::Ptr> running_seqs;
        for (size_t seq_id = 0; seq_id < m_sequences.size(); ++seq_id) {
            if (m_sequences[seq_id]->is_running()) {
                running_seqs.emplace_back(m_sequences[seq_id]);
            }
        }

        return running_seqs;
    }

    std::vector<Sequence::CPtr> get_running_sequences() const {
        std::vector<Sequence::CPtr> running_seqs;
        for (size_t seq_id = 0; seq_id < m_sequences.size(); ++seq_id) {
            if (m_sequences[seq_id]->is_running()) {
                running_seqs.emplace_back(m_sequences[seq_id]);
            }
        }

        return running_seqs;
    }

    uint64_t get_request_id() const {
        return m_request_id;
    }

    size_t get_num_scheduled_tokens() const {
        return m_num_scheduled_tokens;
    }

    size_t get_num_processed_tokens() const {
        return m_num_processed_tokens;
    }

    size_t get_output_seq_len() const {
        return m_output_seq_len;
    }

    void set_output_seq_len(size_t len) {
        m_output_seq_len = len;
    }

    /**
     * Registers within the sequence group that a given amount of tokens
     * has been evicted from the underlying KV cache.
     * NB: no per-layer or per-sequence indexing is required since current invariant is that
     * there is always the same amount of KV cache blocks for each layer (i.e. eviction algo
     * always evicts the same amount of blocks for each layer in each eviction step) and for each sequence in a group
     * @param num_evicted_tokens Number of tokens evicted for this sequence at this generation step.
     */
    void register_token_eviction(size_t num_evicted_tokens) {
        m_num_evicted_tokens += num_evicted_tokens;
    }

    /**
     * Resets the eviction tracking on this sequence to the state prior to any eviction taking place.
     */
    void reset_eviction_token_count() {
        m_num_evicted_tokens = 0;
    }

    /**
     * @return Number of tokens evicted for this sequence since the start of the processing for this sequence
     */
    size_t get_num_evicted_tokens() const {
        return m_num_evicted_tokens;
    }

    void preempt_tokens(size_t num_preempt_tokens) {
        OPENVINO_ASSERT(num_preempt_tokens <= m_num_processed_tokens);
        m_num_processed_tokens -= num_preempt_tokens;
    }

    size_t get_context_len() const {
        return get_num_processed_tokens() + get_num_scheduled_tokens();
    }

    bool requires_sampling() const {
        return get_context_len() >= get_prompt_len() && get_context_len() > m_max_content_len && get_max_new_tokens() > 0;
    }

    void schedule_tokens(size_t num_tokens) {
        m_num_scheduled_tokens = num_tokens;
        // Unless otherwise specified, the sampler will process all scheduled tokens.
        m_output_seq_len = num_tokens;
    }

    void clear_scheduled_tokens() {
        unschedule_tokens();
        m_num_validation_tokens = 0;
    }

    // Unlike clear_scheduled_tokens(), keeps the candidates of a validation window to validate in a later step.
    void unschedule_tokens() {
        m_num_scheduled_tokens = 0;
        m_output_seq_len = 0;
    }

    bool is_scheduled() const {
        return m_num_scheduled_tokens > 0;
    }

    void set_num_validated_tokens(size_t k) {
        // in case of non-prompt we need to take prev tokens + token to validate
        // m_num_validation_tokens = get_num_processed_tokens() ? k + 1 : k;
        m_num_validation_tokens = k;
    }

    size_t get_num_tokens_to_validate() const {
        return m_num_validation_tokens;
    }

    void set_stream_window_size(size_t k) {
        m_stream_window_size = k;
    }

    /// @brief Number of generated tokens prepare_notification() has released to the generation stream.
    size_t get_num_streamed_tokens() const {
        return m_num_streamed_tokens;
    }

    // The pending tokens of a request, the candidates of a validation window or the tokens a draft request takes over
    // from the main model, are the last tokens of the sequence, and the forward that runs them samples after the last
    // one, so it runs to the end of the sequence. After a recompute the group counts one row less: without pending
    // tokens, the last generated token runs on its own in a later step.
    size_t get_num_available_tokens_for_batching() const {
        OPENVINO_ASSERT(!has_finished(), "Internal error: this function cannot be called on finished sequence group");
        OPENVINO_ASSERT(get_num_scheduled_tokens() == 0, "Internal error: this function cannot be called when we are already in scheduling phase");
        // if sequence group has not finished, it has at least one token to process
        const size_t num_available_tokens =
            std::max<size_t>(std::max(get_prompt_len(), m_max_content_len) - m_num_processed_tokens, 1u) +
            m_num_validation_tokens;
        if (m_num_validation_tokens == 0) {
            return num_available_tokens;
        }
        size_t sequence_len = 0;
        for (const auto& sequence : get_running_sequences()) {
            sequence_len = std::max(sequence_len, get_prompt_len() + sequence->get_generated_len());
        }
        return std::max(num_available_tokens,
                        sequence_len > m_num_processed_tokens ? sequence_len - m_num_processed_tokens : 0);
    }

    void finish_iteration() {
        finish_iteration_before_validation_window();
        m_num_validation_tokens = 0;
    }

    // A forward that ends before the validation window, in a prompt or a recompute, leaves its candidates to the
    // forward that runs the window.
    void finish_iteration_before_validation_window() {
        m_num_processed_tokens += m_num_scheduled_tokens;
        // if some processed tokens were evicted, max content len is greater than number of processed tokens
        m_max_content_len = std::max(m_max_content_len, m_num_processed_tokens);
        unschedule_tokens();
    }

    void update_processed_tokens_num(size_t processed_tokens) {
        m_num_processed_tokens = processed_tokens;
        m_max_content_len = processed_tokens;
    }

    void clear_waiting_sequences() {
        if (!is_waiting())
            return;

        for (size_t seq_id = 0; seq_id < m_sequences.size(); ++seq_id) {
            if (m_sequences[seq_id]->is_waiting()) {
                m_sequences[seq_id]->set_status(SequenceStatus::RUNNING);
            }
        }
    }

    const TokenIds& get_prompt_ids() const {
        return m_prompt_ids;
    }

    const std::vector<std::vector<float>>& get_input_embeds() const {
        OPENVINO_ASSERT(m_sequence_group_type == SequenceGroupType::EMBEDDINGS);
        return m_input_embeds;
    }

    std::optional<std::vector<int64_t>> get_token_type_ids() const {
        return m_token_type_ids;
    }

    const ov::Tensor& get_deepstack_visual_embeds() const {
        OPENVINO_ASSERT(m_sequence_group_type == ov::genai::SequenceGroupType::EMBEDDINGS);
        return m_deepstack_visual_embeds;
    }

    const std::optional<std::vector<bool>>& get_visual_pos_masks() const {
        OPENVINO_ASSERT(m_sequence_group_type == ov::genai::SequenceGroupType::EMBEDDINGS);
        return m_visual_pos_masks;
    }

    const ov::Tensor& get_per_layer_inputs() const {
        OPENVINO_ASSERT(m_sequence_group_type == ov::genai::SequenceGroupType::EMBEDDINGS);
        return m_per_layer_inputs;
    }

    const ov::Tensor& get_ngram_embeddings() const {
        OPENVINO_ASSERT(m_sequence_group_type == ov::genai::SequenceGroupType::EMBEDDINGS);
        return m_ngram_embeddings;
    }

    const ov::Tensor& get_ngram_history() const {
        OPENVINO_ASSERT(m_sequence_group_type == ov::genai::SequenceGroupType::EMBEDDINGS);
        return m_ngram_history;
    }

    size_t get_hidden_size() const {
        OPENVINO_ASSERT(m_sequence_group_type == SequenceGroupType::EMBEDDINGS);
        OPENVINO_ASSERT(get_prompt_len() > 0, "Embeddings should be set to get hidden size.");
        return m_hidden_size;
    }

    // True if the prompt was given as token IDs.
    bool has_deferred_embeds() const {
        return m_has_deferred_embeds;
    }

    // True if the prompt embeddings are the embeddings of the prompt token IDs and nothing else, so the IDs alone
    // identify the prompt in the prefix cache.
    bool is_identified_by_prompt_ids() const {
        return m_is_identified_by_prompt_ids;
    }

    void set_identified_by_prompt_ids() {
        OPENVINO_ASSERT(m_prompt_ids.size() == get_prompt_len(), "One token ID per prompt embedding is expected");
        m_is_identified_by_prompt_ids = true;
    }

    // Row i of this request is row i + offset of the owner, so a token both of them run is embedded once.
    void share_input_embeds(const std::shared_ptr<SequenceGroup>& owner, size_t offset) {
        OPENVINO_ASSERT(owner && owner.get() != this && !owner->m_input_embeds_owner, "Unexpected owner of prompt embeddings");
        OPENVINO_ASSERT(m_has_deferred_embeds && owner->m_has_deferred_embeds && m_hidden_size == owner->m_hidden_size &&
                            m_prompt_ids.size() + offset == owner->m_prompt_ids.size() &&
                            std::equal(m_prompt_ids.begin(), m_prompt_ids.end(), owner->m_prompt_ids.begin() + offset),
                        "Prompt embeddings can be shared only between requests with the same tokens");
        m_input_embeds_owner = owner;
        m_input_embeds_offset = offset;
        // The owner stores the rows. Keep only the draft's IDs and offset, even for very long prompts.
        std::vector<std::vector<float>>().swap(m_input_embeds);
    }

    const std::vector<float>& get_input_embeds_row(size_t position) const {
        return m_input_embeds_owner ? m_input_embeds_owner->m_input_embeds.at(position + m_input_embeds_offset)
                                    : m_input_embeds.at(position);
    }

    // First contiguous missing span of the scheduled prompt at or after cursor.
    // A shifted draft can fill the middle of the main request's span first.
    std::pair<size_t, size_t> get_missing_input_embeds_range(size_t cursor = 0) const {
        if (!m_has_deferred_embeds) {
            return {0, 0};
        }
        const size_t limit = std::min(get_num_processed_tokens() + get_num_scheduled_tokens(), get_prompt_len());
        size_t begin = std::min(std::max(get_num_processed_tokens(), cursor), limit);
        while (begin < limit && !get_input_embeds_row(begin).empty()) {
            ++begin;
        }
        size_t end = begin;
        while (end < limit && get_input_embeds_row(end).empty()) {
            ++end;
        }
        return {begin, end};
    }

    void set_input_embeds(size_t begin, const ov::Tensor& embeds) {
        const auto& shape = embeds.get_shape();
        OPENVINO_ASSERT(m_has_deferred_embeds && shape.size() == 3 && shape[0] == 1 && shape[2] == m_hidden_size &&
                            begin <= get_prompt_len() && shape[1] <= get_prompt_len() - begin,
                        "Unexpected prompt embeddings of shape ", shape, " for row ", begin);
        auto& rows = m_input_embeds_owner ? m_input_embeds_owner->m_input_embeds : m_input_embeds;
        const float* data = embeds.data<const float>();
        for (size_t i = 0; i < shape[1]; ++i, data += m_hidden_size) {
            rows[m_input_embeds_offset + begin + i].assign(data, data + m_hidden_size);
        }
    }

    void append_prompt_log_prob(float log_prob) {
        m_prompt_log_probs.push_back(log_prob);
    }

    void set_prompt_logprobs(size_t position, TokenLogprobs&& top_logprobs, std::vector<float>&& token_id_logprobs) {
        if (!m_prompt_top_logprobs.empty()) {
            m_prompt_top_logprobs[position] = std::move(top_logprobs);
        }
        if (!m_prompt_token_id_logprobs.empty()) {
            m_prompt_token_id_logprobs[position] = std::move(token_id_logprobs);
        }
    }

    const std::vector<TokenLogprobs>& get_prompt_top_logprobs() const {
        return m_prompt_top_logprobs;
    }

    const std::vector<std::vector<float>>& get_prompt_token_id_logprobs() const {
        return m_prompt_token_id_logprobs;
    }

    // For a caller that reads get_prompt_top_logprobs() and get_prompt_token_id_logprobs() instead of the handle.
    void skip_prompt_token_logprobs_in_handle_outputs() {
        m_skip_prompt_token_logprobs_in_handle_outputs = true;
    }

    SequenceGroupType get_sequence_group_type() const {
        return m_sequence_group_type;
    }

    /**
     * @return The number of tokens for which KV cache has been filled already (i.e. not including scheduled tokens).
     */
    size_t get_num_cached_tokens() const {
        OPENVINO_ASSERT(get_num_processed_tokens() >= get_num_evicted_tokens());
        return (get_num_processed_tokens() - get_num_evicted_tokens());
    }

    Sequence::Ptr fork_sequence(Sequence::CPtr sequence) {
        auto forked_sequence = Sequence::fork(sequence, m_next_sequence_id++);
        m_sequences.emplace_back(forked_sequence);
        return forked_sequence;
    }

    const ov::genai::GenerationConfig& get_sampling_parameters() const {
        return m_sampling_params;
    }

    LogitsType get_logits_type() const {
        return m_logits_type;
    }

    void set_logits_type(LogitsType logits_type) {
        m_logits_type = logits_type;
    }

    void set_out_of_memory() {
        for (size_t seq_id = 0; seq_id < m_sequences.size(); ++seq_id) {
            if (m_sequences[seq_id]->is_running()) {
                m_sequences[seq_id]->set_status(SequenceStatus::OUT_OF_MEMORY);
            }
        }
    }

    void set_waiting() {
        for (size_t seq_id = 0; seq_id < m_sequences.size(); ++seq_id) {
            if (m_sequences[seq_id]->is_running()) {
                m_sequences[seq_id]->set_status(SequenceStatus::WAITING);
            }
        }
    }

    bool is_waiting() const {
        for (size_t seq_id = 0; seq_id < m_sequences.size(); ++seq_id) {
            if (m_sequences[seq_id]->is_waiting()) {
                return true;
            }
        }
        return m_is_gen_paused;
    }

    GenerationStream::Ptr get_generation_stream() {
        return m_generation_stream;
    }

    void set_generation_status(GenerationStatus status) {
        m_generation_stream->set_generation_status(status);
    }

    void set_num_prefix_cache_hit_tokens(size_t num_prefix_cache_hit_tokens) {
        m_perf_metrics.num_prefix_cache_hit_tokens = num_prefix_cache_hit_tokens;
    }

    size_t get_num_prefix_cache_hit_tokens() const {
        return m_perf_metrics.num_prefix_cache_hit_tokens;
    }

    void update_perf_metrics(MicroSeconds inference_duration,
                             MicroSeconds sampling_duration,
                             size_t batch_size,
                             TimePoint step_end_time) {
        auto& raw_metrics = m_perf_metrics.raw_metrics;
        if (raw_metrics.m_inference_durations.empty()) {
            raw_metrics.m_inference_durations = {{MicroSeconds(0.0f)}};
        }
        raw_metrics.m_inference_durations[0] += inference_duration;
        if (batch_size > 0) {
            const auto per_token_inference_duration = inference_duration / batch_size;
            raw_metrics.m_token_infer_durations.insert(raw_metrics.m_token_infer_durations.end(),
                                                       batch_size,
                                                       per_token_inference_duration);
            raw_metrics.m_new_token_times.emplace_back(step_end_time);
            raw_metrics.m_batch_sizes.emplace_back(batch_size);
            raw_metrics.m_sampling_durations.emplace_back(sampling_duration);
        }
    }

    PerfMetrics get_perf_metrics() {
        auto& raw_metrics = m_perf_metrics.raw_metrics;
        if (raw_metrics.m_inference_durations.empty()) {
            raw_metrics.m_inference_durations = {{MicroSeconds(0.0f)}};
        }
        // Record total generate duration from request start to now
        if (raw_metrics.generate_durations.empty()) {
            auto now = std::chrono::steady_clock::now();
            auto total_duration = std::chrono::duration_cast<MicroSeconds>(now - m_start_time);
            raw_metrics.generate_durations.push_back(total_duration);
        }
        m_perf_metrics.num_input_tokens = get_prompt_len();
        m_perf_metrics.m_evaluated = false;
        m_perf_metrics.evaluate_statistics(m_start_time);
        return m_perf_metrics;
    }

    bool handle_stopped() const {
        return m_generation_stream->get_status() == GenerationStatus::STOP;
    }

    bool handle_cancelled() const {
        return m_generation_stream->get_status() == GenerationStatus::CANCEL;
    }

    void push_empty_outputs() {
        m_generation_stream->push({});
    }

    void fail_generation(std::exception_ptr error) {
        m_generation_stream->fail(std::move(error));
    }

    struct PendingNotification {
        GenerationOutputs outputs;
        GenerationStatus status = GenerationStatus::RUNNING;
        bool publish = false;
    };

    GenerationOutputs get_finished_hidden_states() {
        GenerationOutputs outputs;
        for (auto& sequence : m_sequences) {
            if (!sequence->has_finished()) {
                continue;
            }
            const auto& hidden_states = sequence->get_all_intermediate_hidden_states();
            if (hidden_states.empty()) {
                continue;
            }
            GenerationOutput output;
            output.score = m_sampling_params.is_beam_search() ? sequence->get_beam_search_score(m_sampling_params) : sequence->get_cumulative_log_prob();
            output.finish_reason = sequence->get_finish_reason();
            output.intermediate_hidden_states = hidden_states;
            outputs.emplace(sequence->get_grouped_id(), output);
        }
        return outputs;
    }

    GenerationOutputs get_outputs() {
        GenerationOutputs outputs;
        for (auto& sequence: m_sequences) {
            GenerationOutput output;
            output.generated_ids = sequence->get_generated_ids();
            output.generated_log_probs = sequence->get_generated_log_probs();
            output.top_logprobs = sequence->get_top_logprobs();
            output.token_id_logprobs = sequence->get_token_id_logprobs();
            if (m_sampling_params.echo) {
                output.generated_ids.insert(output.generated_ids.begin(), m_prompt_ids.begin(), m_prompt_ids.end());
                output.generated_log_probs.insert(output.generated_log_probs.begin(), m_prompt_log_probs.begin(), m_prompt_log_probs.end());
                prepend_prompt_token_logprobs(output, 0, get_prompt_len());
            }
            output.score = m_sampling_params.is_beam_search() ? sequence->get_beam_search_score(m_sampling_params) : sequence->get_cumulative_log_prob();
            output.finish_reason = sequence->get_finish_reason();
            output.intermediate_hidden_states = sequence->get_all_intermediate_hidden_states();
            outputs.emplace(sequence->get_grouped_id(), output);
        }
        return outputs;
    }

    GenerationOutputs get_partial_outputs(size_t token_cnt = 1) {
        GenerationOutputs outputs;
        for (auto& sequence : m_sequences) {
            // todo: check seq.is_finished() to generate without several </s>
            // or is it ok to use padding?
            auto output = sequence->get_last_generation_output(token_cnt, m_stream_window_size);
            if (m_sampling_params.echo && !m_has_echoed) {
                output.generated_ids.insert(output.generated_ids.begin(), m_prompt_ids.begin(), m_prompt_ids.end());
                output.generated_log_probs.insert(output.generated_log_probs.begin(), m_prompt_log_probs.begin(), m_prompt_log_probs.end());
                prepend_prompt_token_logprobs(output, 0, get_prompt_len());
            }
            // Hidden states are complete only once the sequence finishes; ride them out on the
            // terminal streaming push so the add_request() handle receives them too.
            if (sequence->has_finished())
                output.intermediate_hidden_states = sequence->get_all_intermediate_hidden_states();
            outputs.emplace(sequence->get_grouped_id(), output);
        }
        m_has_echoed = true;
        return outputs;
    }

    // Convenience dispatcher for callers that don't know the terminal state in advance (e.g. non-CB pipelines).
    void notify_handle() {
        if (out_of_memory())
            notify_handle_oom();
        else if (has_finished())
            notify_handle_final();
        else
            stream_output();
    }

    // True once a terminal notification (final push + unblocking terminator) has reached the handle,
    // however it was triggered (finished / OOM / echo-only / externally stopped / cancelled).
    bool notified_terminal() const {
        return m_terminal_notification_sent;
    }

    void notify_handle_oom() {
        if (m_terminal_notification_sent)
            return;
        stream_output();
    }

    // Push the final output for a finished group; must be called after set_perf_metrics() to close the metrics race.
    void notify_handle_final() {
        if (m_terminal_notification_sent)
            return;
        OPENVINO_ASSERT(has_finished());
        stream_output();
    }

    // Unblocks a reader stuck in read()/read_all() for a request stopped/cancelled by the user
    // outside of the sampling loop (no new tokens are produced for this transition).
    void notify_handle_stopped_or_cancelled() {
        if (m_terminal_notification_sent)
            return;
        m_terminal_notification_sent = true;
        push_empty_outputs();
    }

    PendingNotification prepare_notification() {
        PendingNotification notification;
        GenerationStatus terminal_status = GenerationStatus::RUNNING;
        if (out_of_memory()) {
            terminal_status = GenerationStatus::IGNORED;
        } else if (has_finished()) {
            terminal_status = GenerationStatus::FINISHED;
        }
        // For beam search streaming is not available, so we notify only upon finishing
        if (m_sampling_params.is_beam_search()) {
            if (terminal_status != GenerationStatus::RUNNING) {
                notification.outputs = get_outputs();
                notification.status = terminal_status;
                notification.publish = true;
            }
        } else if (m_sampling_params.is_greedy_decoding() || m_sampling_params.is_multinomial() || m_sampling_params.is_tree_search()) {
            // We can stream only when one sequence is returned and we don't use stop strings that would be excluded from the output
            // (after stop string is detected its tokens are already sent)
            if (num_total_seqs() == 1) {
                const auto generated_len = m_sequences.front()->get_generated_len();
                if (terminal_status != GenerationStatus::RUNNING) {
                    m_stream_window_size = 0;
                }
                // push empty output in case we won't stream generation res
                if (generated_len <= (m_num_streamed_tokens + m_stream_window_size)) {
                    if (terminal_status != GenerationStatus::RUNNING) {
                        // All tokens already streamed; still deliver accumulated hidden states
                        // (falls back to an empty terminator push when there are none).
                        notification.outputs = get_finished_hidden_states();
                        notification.status = terminal_status;
                        notification.publish = true;
                    }
                    return notification;
                }
                // speculative decoding draft handling
                if (generated_len < m_num_streamed_tokens) {
                    m_num_streamed_tokens = generated_len;
                }
                OPENVINO_ASSERT(generated_len >= (m_num_streamed_tokens + m_stream_window_size));
                size_t num_output_token_to_push = generated_len - m_num_streamed_tokens - m_stream_window_size;
                notification.outputs = get_partial_outputs(num_output_token_to_push);
                notification.status = terminal_status;
                notification.publish = true;
                m_num_streamed_tokens += (num_output_token_to_push);
            } else if (terminal_status != GenerationStatus::RUNNING) {
                notification.outputs = get_outputs();
                notification.status = terminal_status;
                notification.publish = true;
            }
        }
        return notification;
    }

    void deliver_notification(PendingNotification notification) {
        if (!notification.publish) {
            return;
        }
        if (m_terminal_notification_sent) {
            return;
        }
        if (notification.status == GenerationStatus::RUNNING) {
            m_generation_stream->push(std::move(notification.outputs));
        } else {
            m_generation_stream->push_and_close(std::move(notification.outputs), notification.status);
            m_terminal_notification_sent = true;
        }
    }

    // Special notification path for max_new_tokens == 0 where we don't expect to return any new tokens, but only process prompt
    void notify_handle_echo_only() {
        if (m_terminal_notification_sent)
            return;
        const size_t last_token_position = m_num_processed_tokens;
        if (last_token_position > m_num_streamed_tokens)
            notify_handle_echo_only(m_num_streamed_tokens, last_token_position);
    }

    void notify_handle_echo_only(size_t first_token_position, size_t last_token_position) {
        deliver_notification(prepare_echo_only_notification(first_token_position, last_token_position));
        m_num_streamed_tokens = last_token_position;
    }

    PendingNotification prepare_echo_only_notification(size_t first_token_position, size_t last_token_position) {
        OPENVINO_ASSERT(first_token_position <= last_token_position);
        OPENVINO_ASSERT(last_token_position <= get_prompt_len());

        GenerationOutput output;
        output.generated_ids = std::vector<int64_t>(m_prompt_ids.begin() + first_token_position, m_prompt_ids.begin() + last_token_position);
        output.generated_log_probs = std::vector<float>(m_prompt_log_probs.begin() + first_token_position, m_prompt_log_probs.begin() + last_token_position);
        prepend_prompt_token_logprobs(output, first_token_position, last_token_position);
        output.score = 0.0; // Should we accumulate prompt log probs here?
        output.finish_reason = GenerationFinishReason::NONE;

        if (last_token_position == get_prompt_len()) {
            output.finish_reason = GenerationFinishReason::LENGTH;
            m_sequences[0]->set_status(SequenceStatus::FINISHED); // for cleanup
        }
        PendingNotification notification;
        notification.outputs.emplace(0, std::move(output));
        notification.status = last_token_position == get_prompt_len() ? GenerationStatus::FINISHED
                                                                       : GenerationStatus::RUNNING;
        notification.publish = true;
        return notification;
    }

    size_t get_max_new_tokens() const {
        return m_sampling_params.get_max_new_tokens(get_prompt_len());
    }
};

inline std::shared_ptr<SequenceGroup> Sequence::get_sequence_group_ptr() const {
    assert(m_sequence_group != nullptr);
    return m_sequence_group->shared_from_this();
}

}

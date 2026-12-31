
// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <list>
#include <cassert>
#include <cstdlib>
#include <limits>
#include <map>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <optional>
#include <queue>
#include <random>
#include <set>
#include <unordered_map>
#include <unordered_set>

#include "openvino/runtime/tensor.hpp"

#include "sampling/block_row_source.hpp"
#include "sampling/logit_transformers.hpp"
#include "sampling/logit_processor.hpp"
#include "continuous_batching/scheduler.hpp"
#include "sequence_group.hpp"
#include "threadpool.hpp"
#include "sampling/structured_output/structured_output_controller.hpp"

namespace ov::genai {
class SamplingDistribution;

// Handle stop_token_ids
inline bool is_stop_token_id_hit(int64_t generated_token, const std::set<int64_t> & stop_token_ids) {
    for (auto & stop_token_id : stop_token_ids) {
        if (generated_token == stop_token_id)
            return true;
    }
    return false;
}

inline bool is_stop_token_id_hit_in_sequence_group(SequenceGroup::Ptr sequence_group, const std::set<int64_t>& stop_token_ids) {
    for (auto& sequence : sequence_group->get_running_sequences()) {
        const TokenIds& generated_tokens = sequence->get_generated_ids();
        if (!generated_tokens.empty() && is_stop_token_id_hit(generated_tokens.back(), stop_token_ids)) {
            return true;
        }
    }
    return false;
}

std::vector<Token> log_softmax(const ov::Tensor& logits, size_t batch_idx);

// GenerationConfig::top_logprobs and logprob_token_ids results for one generated token. Each is empty if not requested.
struct PositionLogprobs {
    TokenLogprobs top;
    std::vector<float> token_ids;
};

// The results for the token that logits predict. logits are the model output and log_sum_exp is their log(Σ exp(logit_i)).
PositionLogprobs get_position_logprobs(const Logits& logits, float log_sum_exp, const GenerationConfig& sampling_params);

struct SamplerOutput {
    struct AcceptanceResult {
        size_t accepted_depth = 0;
        size_t processed_tokens_after = 0;
    };
    // The candidates of a validation window and the ones the main model accepted, the fewest of any running sequence.
    // A matched stop string can remove accepted candidates from the generated tokens afterwards.
    struct ValidatedWindow {
        size_t num_candidates = 0;
        size_t num_accepted = 0;
    };

    // IDs of sequences that need to be dropped
    std::vector<uint64_t> m_dropped_sequences;
    // IDs of sequences that need to be forked (note, the same sequence can be forked multiple times)
    // it will later be used by scheduler to fork block_tables for child sequences
    std::unordered_map<uint64_t, std::list<uint64_t>> m_forked_sequences;
    // store number of generated_tokens
    size_t num_generated_tokens = 0;
    // Number of tokens actually generated for each request in this sampling step.
    // Requests in a chunked-prefill step are present with a zero count.
    std::unordered_map<uint64_t, size_t> num_generated_tokens_per_request;
    std::unordered_map<uint64_t, AcceptanceResult> acceptance_by_sequence;
    // The validation windows that this step validated, by request id.
    std::unordered_map<uint64_t, ValidatedWindow> validated_windows;
};

struct AssistingPipelineInfo {
    size_t max_removed_tokens_per_request = 0; 
    size_t min_generated_len = std::numeric_limits<size_t>::max();
    size_t updated_validation_len = 0;
};

struct SequenceGroupSamplingInfo {
    SamplerOutput sampler_output;
    AssistingPipelineInfo assisting_pipeline_info;

    AssistingPipelineInfo& get_assisting_pipeline_info() {
        return assisting_pipeline_info;
    }
};

// Tree of draft token candidates for speculative decoding.
// Stores token IDs and cumulative scores without Sequence references.
class CandidateGraph {
public:
    struct Node {
        int64_t token_id = -1;
        float score = -std::numeric_limits<float>::infinity();
        size_t tree_layer = 0;
        std::vector<std::shared_ptr<Node>> children;
        std::weak_ptr<Node> parent;
    };
    using NodePtr = std::shared_ptr<Node>;

    CandidateGraph(int64_t root_token_id, float root_score, size_t max_tokens, size_t max_depth);

    // Adds a child of parent. Returns the new node.
    // Precondition: the parent must not be at max_depth (check with can_expand first).
    NodePtr add_node(int64_t token_id, float score, const NodePtr& parent);

    // Returns true if node can accept children (its tree_layer < max_depth).
    bool can_expand(const NodePtr& node) const;

    // Returns at most (max_candidate_nodes + 1) top-scoring nodes (root always included), sorted by tree layer.
    std::vector<NodePtr> select_candidate_nodes() const;

    // From a set of nodes, returns those with no children present in the set (leaf nodes).
    std::vector<NodePtr> get_leaf_nodes(const std::vector<NodePtr>& selected) const;

    // Returns the path from root to node as a sequence of NodePtrs (root first).
    std::vector<NodePtr> get_path_to_node(const NodePtr& node) const;

    // Returns true if ancestor is an ancestor of node (self-inclusive).
    bool is_ancestor(const NodePtr& ancestor, const NodePtr& node) const;

    NodePtr get_root() const { return m_root; }

private:
    NodePtr m_root;
    size_t m_max_candidate_nodes = 0;
    size_t m_max_depth = 0;
};

class Sampler {
    class Searcher;
    class TreeSearcher;
    class GroupBeamSearcher;

    // Bundles all per-request sampler state that needs to be accessed during sampling. 
    // This is used to keep track of logit processors, RNG engines, and stop strings for each request.
    struct RequestSamplerContext {
        std::mt19937 rng_engine;
        LogitProcessor logit_processor;
        // { max_encoded_len, stop_strings }
        std::pair<size_t, std::set<std::string>> stop_strings;

        RequestSamplerContext(size_t seed, LogitProcessor&& lp)
            : rng_engine(seed), logit_processor(std::move(lp)) {}
    };

    Logits _get_logit_vector(ov::Tensor logits, size_t batch_idx, size_t token_idx);
    Token _greedy_sample(const Logits& logits, size_t top_logprobs) const;
    std::vector<int64_t> _try_finish_generation(SequenceGroup::Ptr& sequence_group,
                                                 const std::pair<size_t, std::set<std::string>>& stop_strings);

    // Draws the token of the running sequence. The first step of a request with num_return_sequences > 1 draws a
    // token per sequence and forks the other sequences off the running one, each with position_logprobs.
    Token _multinomial_sample(SequenceGroup::Ptr sequence_group,
                              const SamplingDistribution& distribution,
                              RequestSamplerContext& context,
                              SamplerOutput& sampler_output,
                              const PositionLogprobs& position_logprobs);

    // A draft or target-only step: samples the token after the last row of each running sequence. A draft records the
    // proposal of each sampled token.
    void _sample_next_tokens(SequenceGroup::Ptr sequence_group,
                             const ov::Tensor& sequence_group_logits,
                             RequestSamplerContext& context,
                             size_t num_tokens_to_process,
                             SequenceGroupSamplingInfo& sg_sampling_info);

    // A main model step over a window of candidates: verifies the candidates in order, with speculative sampling for
    // sampled drafts and by exact match for greedy decoding and prompt lookup, then samples the token after the window.
    // The first rejected candidate is replaced by a token drawn for its position, which ends the window.
    void _validate_candidates(SequenceGroup::Ptr sequence_group,
                              const ov::Tensor& sequence_group_logits,
                              RequestSamplerContext& context,
                              size_t num_tokens_to_process,
                              SequenceGroupSamplingInfo& sg_sampling_info);

    // Verify the candidate tree against target-model logits: greedily accept the longest
    // matching prefix across all tree paths, then append a bonus token.
    // Returns accepted_steps = number of accepted draft tokens + 1 (for the bonus token). num_accepted_candidates
    // also counts a stop token accepted on the path, which ends it without a bonus token.
    size_t verify_draft_tree(Sequence::Ptr& sequence,
                             const ov::Tensor& sequence_group_logits,
                             LogitProcessor& logit_processor,
                             size_t num_tokens_to_validate,
                             size_t& num_accepted_candidates);

    SequenceGroupSamplingInfo sample_from_sequence_group(SequenceGroup::Ptr sequence_group, ov::Tensor sequence_group_logits,
                                                        RequestSamplerContext& context,
                                                        bool is_validation_mode_enabled,
                                                        bool notify_handle);

    // Block sampling of one request: samples one token from each gathered row, in row order, in place of the
    // request's trailing placeholder tokens. A sampled token carries its proposal when proposals are collected.
    SequenceGroupSamplingInfo _sample_block_from_sequence_group(const SequenceGroup::Ptr& sequence_group,
                                                                const ov::Tensor& sequence_group_logits,
                                                                RequestSamplerContext& context);
    // Removes the request's placeholder tokens and returns its block, whose rows start at first_row. The block has no
    // candidates when its window gathered no rows or the request has no token left to draft.
    SampledBlock _start_block(const SequenceGroup::Ptr& sequence_group, size_t first_row);
    // Samples the next token of a block from its row with the request's logit processors and appends it. None when
    // the processors leave no token of the row, e.g. min_new_tokens over a pruned draft vocabulary of stop tokens: the
    // block ends there.
    std::optional<int64_t> _sample_block_token(const Sequence::Ptr& sequence,
                                               const ov::genai::GenerationConfig& sampling_params,
                                               Logits& logits,
                                               RequestSamplerContext& context);
    // Appends a token that a row source drew for a block.
    void _append_block_token(const Sequence::Ptr& sequence, const BlockToken& token, RequestSamplerContext& context);
    // Samples the blocks of all requests from the rows of m_block_row_source, by request or by position.
    std::vector<SequenceGroupSamplingInfo> _sample_blocks(const std::vector<SequenceGroup::Ptr>& sequence_groups,
                                                          const std::vector<size_t>& first_rows,
                                                          const ov::Tensor& logits);

    // request ID => beam search tracking information (kept separate — has its own mutex)
    std::map<uint64_t, GroupBeamSearcher> m_beam_search_info;

    // request ID => tree search tracking information
    std::map<uint64_t, std::shared_ptr<TreeSearcher>> m_tree_search_info;

    // protects m_beam_search_info and m_tree_search_info
    std::mutex m_search_info_mutex;
    std::map<uint64_t, RequestSamplerContext> m_request_contexts;
    size_t m_default_seed = std::mt19937::default_seed;  // kept for set_seed/get_seed API compat

    Tokenizer m_tokenizer;
    std::set<int64_t> m_suppressed_token_ids;

    ThreadPool m_thread_pool;
    std::shared_ptr<ov::op::v0::Constant> m_d2t_mapping;  // vocab index offset from draft to target token space (EAGLE)
    // Whether m_d2t_mapping sends the draft tokens to distinct non-negative target ids, which recording proposals
    // in target ids requires.
    bool m_d2t_mapping_is_one_to_one = false;
    bool m_collect_draft_proposals = false;
    bool m_block_sampling = false;
    // Rows from the row of the last real token (the seed) to the first gathered row: 1 when the gathered rows start
    // at the first placeholder (DFlash), 0 when they start at the seed (DeepSpec).
    size_t m_block_sampling_start_offset = 1;
    // the rows block sampling draws from instead of the gathered logits rows
    std::shared_ptr<BlockRowSource> m_block_row_source;

public:
    Sampler(const Sampler& rhs) = delete;
    Sampler(Sampler&& rhs) = delete;
    Sampler(size_t num_threads = 1): m_thread_pool(num_threads) {};
    explicit Sampler(const Tokenizer & tokenizer, size_t num_threads = 1) : m_tokenizer(tokenizer), m_thread_pool(num_threads) {};

    static bool uses_explicit_acceptance(const SequenceGroup& group) {
        const auto& params = group.get_sampling_parameters();
        return (params.is_greedy_decoding() || params.is_multinomial()) &&
               params.num_return_sequences == 1 && group.num_total_seqs() == 1;
    }

    SamplerOutput sample(const std::vector<SequenceGroup::Ptr>& sequence_groups,
                         ov::Tensor logits,
                         bool is_validation_mode_enabled = false,
                         bool notify_handles = true,
                         bool defer_sequence_group_updates = false);

    // Non-CB pipelines required API for seed. The CB path uses per-request engines from m_request_contexts.
    void set_seed(size_t new_seed) { m_default_seed = new_seed; }
    size_t get_seed() const { return m_default_seed; }

    void set_tokenizer(const Tokenizer& tokenizer) {
        m_tokenizer = tokenizer;
    }

    // Token ids that are never sampled, whatever the generation config says.
    void set_suppressed_token_ids(const std::set<int64_t>& token_ids) {
        m_suppressed_token_ids = token_ids;
    }

    void clear_request_info(uint64_t request_id);

    LogitProcessor& get_logit_processor(uint64_t request_id);
    void create_logit_processor(uint64_t request_id, const GenerationConfig& sampling_parameters, const TokenIds& prompt);

    std::map<size_t, int32_t> get_beam_idxs(SequenceGroup::CPtr sequence_group);
    // pair with map with backend name and corresponding compiler init time, and vector of compile times for each concrete grammar
    std::pair<std::map<std::string, float>, std::vector<float>> get_structured_output_times();
    void clear_structured_output_compile_times();

    void set_d2t_for_decoding(const std::shared_ptr<ov::op::v0::Constant>& d2t);

    // A draft pipeline's sampler records the distribution q(.) of each multinomially sampled token, which the main
    // pipeline needs to verify it.
    void set_collect_draft_proposals(bool collect_draft_proposals) {
        m_collect_draft_proposals = collect_draft_proposals;
    }

    // Block sampling: each gathered row of a request yields one token, in row order, and the tokens replace the
    // request's trailing placeholder tokens. Used by the DFlash draft. A row source gives the row of each token in
    // place of the gathered row, and its block ends when it has no row for the next position.
    void set_block_sampling(size_t start_offset, std::shared_ptr<BlockRowSource> row_source = nullptr) {
        m_block_sampling = true;
        m_block_sampling_start_offset = start_offset;
        m_block_row_source = std::move(row_source);
    }
};

class Sampler::Searcher {
public:
    struct Beam {
        Sequence::Ptr m_sequence;
        size_t m_global_beam_idx = 0;

        // beam is made on top of sequence
        float m_log_prob = 0.0f;
        int64_t m_token_id = -1;
        // cumulative log probabilities
        float m_score = -std::numeric_limits<float>::infinity();

        Beam(Sequence::Ptr sequence)
            : m_sequence(std::move(sequence)) { }

        size_t get_generated_len() const {
            return m_sequence->get_generated_len();
        }
    };

    static bool greater(const Beam& left, const Beam& right) {
        return left.m_score > right.m_score;
    }

protected:
    SequenceGroup::Ptr m_sequence_group;
    ov::genai::GenerationConfig m_parameters;
    Tokenizer m_tokenizer;

    explicit Searcher(SequenceGroup::Ptr sequence_group, Tokenizer tokenizer)
        : m_sequence_group(std::move(sequence_group)),
          m_parameters{m_sequence_group->get_sampling_parameters()},
          m_tokenizer(std::move(tokenizer)) {}

    explicit Searcher(SequenceGroup::Ptr sequence_group)
        : m_sequence_group(std::move(sequence_group)),
          m_parameters{m_sequence_group->get_sampling_parameters()} {}
};

class Sampler::TreeSearcher : public Sampler::Searcher {
    // A branch in the current draft frontier: tracks which sequence is executing which graph node.
    struct DraftBeam {
        CandidateGraph::NodePtr node;
        Sequence::Ptr m_sequence;
        float score = 0.0f;  // cumulative log-probability
    };

    // A newly sampled child candidate, carrying all information needed for forking.
    struct CandidateBeam {
        CandidateGraph::NodePtr node;
        Sequence::Ptr parent_sequence;
        int64_t token_id;
        float log_prob;
        float score;
    };

    enum class Phase { IDLE, DRAFTING };

    Phase m_phase = Phase::IDLE;
    std::optional<CandidateGraph> m_candidate_graph;
    std::vector<DraftBeam> m_frontier;
    size_t m_current_draft_layer = 0;
    size_t m_pre_draft_generated_len = 0;
    ov::Tensor m_d2t_tensor;  // keeps draft-to-target vocab offset tensor alive

    void tree_reset();
    auto build_top_k_frontier(const ov::Tensor& logits) -> std::vector<CandidateBeam>;
    void advance_draft_layer(const std::vector<CandidateBeam>& candidates, SamplerOutput& sampler_output);
    void finalize_tree(SamplerOutput& sampler_output, LogitProcessor& logit_processor);

public:
    explicit TreeSearcher(SequenceGroup::Ptr sequence_group, ov::Tensor d2t);

    void advance_draft_step(const ov::Tensor& logits, SamplerOutput& sampler_output, LogitProcessor& logit_processor);
};

class Sampler::GroupBeamSearcher : public Sampler::Searcher {
    using Sampler::Searcher::Beam;
    struct Group {
        std::vector<Beam> ongoing;  // Best beams in front
        std::vector<Beam> min_heap;  // The worst of the best completed beams is the first
        bool done = false;

        int64_t finish(Beam beam, const ov::genai::GenerationConfig& sampling_params);
        void is_done();
    };

    std::vector<Group> m_groups;

public:
    explicit GroupBeamSearcher(SequenceGroup::Ptr sequence_group, Tokenizer tokenizer);

    void select_next_tokens(const ov::Tensor& logits, SamplerOutput& sampler_output, const std::pair<size_t, std::set<std::string>>& stop_strings);
    void finalize(SamplerOutput& sampler_output);
    std::map<size_t, int32_t> get_beam_idxs();
};
}

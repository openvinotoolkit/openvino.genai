// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <memory>
#include <ostream>
#include <string>
#include <vector>

#include "openvino/core/except.hpp"
#include "openvino/genai/generation_handle.hpp"
#include "prompt_lookup/prompt_lookup_hook.hpp"
#include "sequence_group.hpp"
#include "utils.hpp"

using namespace ov::genai;

namespace {

// A request whose only sequence already generated `generated`.
SequenceGroup::Ptr make_request(uint64_t request_id,
                                const TokenIds& prompt,
                                const TokenIds& generated,
                                size_t max_ngram_size) {
    GenerationConfig config = utils::get_greedy_config();
    config.max_ngram_size = max_ngram_size;
    config.num_assistant_tokens = 3;
    const auto request = std::make_shared<SequenceGroup>(request_id, prompt, config);
    for (const int64_t token : generated) {
        request->get_sequences().front()->append_token(token, 0.f);
    }
    return request;
}

struct SearchCase {
    const char* name;
    TokenIds input_ids;
    size_t max_candidates;
    size_t max_ngram_size;
    TokenIds expected;
};

void PrintTo(const SearchCase& test_case, std::ostream* os) {
    *os << test_case.name;
}

}  // namespace

class TestPromptLookupHookSearch : public testing::TestWithParam<SearchCase> {};

TEST_P(TestPromptLookupHookSearch, returns_tokens_after_first_earlier_match) {
    const SearchCase& p = GetParam();
    EXPECT_EQ(find_prompt_lookup_candidates(p.input_ids, p.max_candidates, p.max_ngram_size), p.expected);
}

// The halving rows would give a different result if the n-gram were clamped to length - 1 or not lowered.
INSTANTIATE_TEST_SUITE_P(
    Cases,
    TestPromptLookupHookSearch,
    testing::Values(SearchCase{"follows_match", {1, 2, 3, 4, 1, 2}, 2, 2, {3, 4}},
                    SearchCase{"caps_by_max_candidates", {1, 2, 3, 4, 1, 2}, 3, 2, {3, 4, 1}},
                    SearchCase{"caps_by_remaining_tokens", {1, 2, 3, 1, 2}, 5, 2, {3, 1, 2}},
                    SearchCase{"prefers_longest_ngram", {2, 8, 1, 2, 9, 1, 2}, 2, 2, {9, 1}},
                    SearchCase{"takes_first_earlier_match", {1, 2, 5, 1, 2, 6, 1, 2}, 1, 2, {5}},
                    SearchCase{"no_match", {1, 2, 3, 4}, 3, 2, {}},
                    SearchCase{"zero_max_candidates", {1, 2, 3, 4, 1, 2}, 0, 2, {}},
                    SearchCase{"halves_ngram_larger_than_input", {5, 5, 5, 5, 5}, 3, 9, {5, 5, 5}},
                    SearchCase{"halves_ngram_equal_to_input", {5, 5, 5, 5}, 3, 4, {5, 5}},
                    SearchCase{"single_token", {5}, 3, 2, {}},
                    SearchCase{"empty_input", {}, 3, 2, {}}),
    [](const testing::TestParamInfo<SearchCase>& info) {
        return std::string(info.param.name);
    });

class TestPromptLookupHook : public testing::Test {
protected:
    PromptLookupHook hook;
};

TEST_F(TestPromptLookupHook, propose_candidates_searches_prompt_and_generated_tokens) {
    // The prompt alone would match {1} at 0 and give {2, 3, 4}.
    const SequenceGroup::Ptr request = make_request(0, {1, 2, 3, 4, 1}, {2}, 2);

    EXPECT_EQ(hook.propose_candidates(request, request->get_sequences().front(), 3).tokens, TokenIds({3, 4, 1}));
}

TEST_F(TestPromptLookupHook, propose_candidates_caps_by_max_candidates) {
    const SequenceGroup::Ptr request = make_request(0, {1, 2, 3, 4, 1}, {2}, 2);

    EXPECT_EQ(hook.propose_candidates(request, request->get_sequences().front(), 1).tokens, TokenIds({3}));
}

TEST_F(TestPromptLookupHook, propose_candidates_uses_request_max_ngram_size) {
    const SequenceGroup::Ptr bigram = make_request(0, {2, 8, 1, 2, 9, 1}, {2}, 2);
    const SequenceGroup::Ptr unigram = make_request(1, {2, 8, 1, 2, 9, 1}, {2}, 1);

    EXPECT_EQ(hook.propose_candidates(bigram, bigram->get_sequences().front(), 2).tokens, TokenIds({9, 1}));
    EXPECT_EQ(hook.propose_candidates(unigram, unigram->get_sequences().front(), 2).tokens, TokenIds({8, 1}));
}

TEST_F(TestPromptLookupHook, metrics_report_exact_window_acceptance_per_request) {
    const SequenceGroup::Ptr first = make_request(0, {1}, {}, 2);
    const SequenceGroup::Ptr second = make_request(1, {1}, {}, 2);

    hook.on_step_result(first, SpeculationStepResult{{3, 1}, 0, {}});
    hook.on_step_result(second, SpeculationStepResult{{4, 0}, 0, {}});
    hook.on_step_result(second, SpeculationStepResult{{4, 4}, 0, {}});
    SpeculativeDecodingMetrics metrics = hook.get_metrics();

    // Truncating partial sums to int would read 33.0 here and 44.333 for the overall average.
    EXPECT_NEAR(metrics.get_avg_acceptance_rate(0), 100.f / 3.f, 1e-4);
    EXPECT_EQ(metrics.get_draft_accepted_tokens_counter(0), 1u);
    EXPECT_EQ(metrics.get_iteration_number(0), 1u);
    EXPECT_FLOAT_EQ(metrics.get_avg_acceptance_rate(1), 50.f);
    EXPECT_EQ(metrics.get_draft_accepted_tokens_counter(1), 4u);
    EXPECT_EQ(metrics.get_iteration_number(1), 2u);
    EXPECT_NEAR(metrics.get_avg_acceptance_rate(-1), 400.f / 9.f, 1e-4);
}

TEST_F(TestPromptLookupHook, metrics_ignore_window_without_candidates) {
    const SequenceGroup::Ptr request = make_request(2, {1}, {}, 2);

    hook.on_step_result(request, SpeculationStepResult{{0, 0}, 0, {}});
    SpeculativeDecodingMetrics metrics = hook.get_metrics();

    EXPECT_TRUE(std::isnan(metrics.get_avg_acceptance_rate(2)));
    EXPECT_THROW(metrics.get_draft_accepted_tokens_counter(2), ov::Exception);
    // Last, because get_iteration_number inserts an empty entry for an unknown id.
    EXPECT_EQ(metrics.get_iteration_number(2), 0u);
}

TEST_F(TestPromptLookupHook, metrics_drop_removed_requests) {
    std::vector<SequenceGroup::Ptr> requests;
    for (uint64_t request_id = 0; request_id < 5; ++request_id) {
        requests.push_back(make_request(request_id, {1}, {}, 2));
        hook.on_request_added(requests.back());
    }

    hook.on_step_result(requests[0], SpeculationStepResult{{3, 1}, 0, {}});
    hook.on_request_removed(0, GenerationStatus::FINISHED);
    hook.on_step_result(requests[1], SpeculationStepResult{{4, 2}, 0, {}});
    hook.on_step_result(requests[2], SpeculationStepResult{{2, 2}, 0, {}});
    hook.on_step_result(requests[3], SpeculationStepResult{{4, 1}, 0, {}});
    hook.on_step_result(requests[1], SpeculationStepResult{{4, 4}, 0, {}});
    hook.on_step_result(requests[3], SpeculationStepResult{{4, 3}, 0, {}});
    hook.on_request_removed(2, GenerationStatus::CANCEL);
    hook.on_step_result(requests[4], SpeculationStepResult{{0, 0}, 0, {}});
    EXPECT_NO_THROW(hook.on_request_removed(4, GenerationStatus::FINISHED));
    SpeculativeDecodingMetrics metrics = hook.get_metrics();

    // A removed id must read as unknown in both maps.
    for (const int64_t removed_id : {0, 2, 4}) {
        EXPECT_TRUE(std::isnan(metrics.get_avg_acceptance_rate(removed_id)));
        EXPECT_THROW(metrics.get_draft_accepted_tokens_counter(removed_id), ov::Exception);
    }
    EXPECT_EQ(metrics.get_avg_acceptance_rate(1), 75.f);
    EXPECT_EQ(metrics.get_draft_accepted_tokens_counter(1), 6u);
    EXPECT_EQ(metrics.get_avg_acceptance_rate(3), 50.f);
    EXPECT_EQ(metrics.get_draft_accepted_tokens_counter(3), 4u);
    EXPECT_EQ(metrics.get_avg_acceptance_rate(-1), 62.5f);
    EXPECT_EQ(metrics.get_draft_accepted_tokens_counter(-1), 10u);
}

TEST_F(TestPromptLookupHook, pads_short_proposals) {
    EXPECT_TRUE(hook.pads_short_proposals());
}

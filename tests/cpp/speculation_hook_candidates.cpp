// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "helper.hpp"
#include "speculation_hook_fixture.hpp"

using namespace ov::genai;
using namespace speculation_hook_test;

namespace {

// Only the payloads differ per request; this override logs no events or calls.
class PerRequestSpeculationHook : public FakeSpeculationHook {
public:
    SpeculationProposal propose_candidates(const SequenceGroup::Ptr& request, const Sequence::Ptr&, size_t) override {
        return proposals.at(request->get_request_id());
    }

    std::map<uint64_t, SpeculationProposal> proposals;
};

}  // namespace

class TestSpeculationHookCandidates : public TestSpeculationHook {
protected:
    // Two windows in one forward read up to 5 rows, more than the default 3-row model has.
    const std::vector<int64_t> rows = std::vector<int64_t>(5, PREDICTED_TOKEN);
    const DraftProposalPtr sparse_proposal =
        std::make_shared<const DraftProposal>(DraftProposal{{PREDICTED_TOKEN, DRAFT_TOKEN}, {0.75f, 0.25f}});
    const DraftProposalPtr dense_proposal =
        std::make_shared<const DraftProposal>(DraftProposal{{}, {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f}});
    const DraftProposalPtr one_hot_draft_proposal =
        std::make_shared<const DraftProposal>(DraftProposal{{DRAFT_TOKEN}, {1.f}});
};

TEST_F(TestSpeculationHookCandidates, pending_window_keeps_its_candidates) {
    PipelineTestInstance pipeline(hook, rows, 4);
    hook->proposal = {DRAFT_TOKEN};
    hook->proposal_log_probs = {-0.5f};
    hook->proposal_draft_proposals = {one_hot_draft_proposal};
    pipeline.add_test_request(0, {1}, make_config(8));
    const SequenceGroup::Ptr second = pipeline.add_test_request(1, {1}, make_config(8));
    pipeline.step();
    const Sequence::Ptr sequence = second->get_sequences().front();
    const TokenIds ids = generated_ids(second);
    const LogProbs log_probs = sequence->get_generated_log_probs();
    const std::vector<DraftProposalPtr> draft_proposals = sequence->get_draft_proposals();
    ASSERT_EQ(ids, TokenIds({PREDICTED_TOKEN, DRAFT_TOKEN, PADDING}));
    ASSERT_EQ(log_probs.size(), 3);
    ASSERT_EQ(log_probs[1], -0.5f);
    ASSERT_EQ(log_probs[2], 0.f);
    ASSERT_EQ(draft_proposals, std::vector<DraftProposalPtr>({nullptr, one_hot_draft_proposal, nullptr}));

    pipeline.step();

    // A 4-token budget fits only request 0's 3-token window, so request 1's window has not run.
    EXPECT_EQ(generated_ids(second), ids);
    EXPECT_EQ(sequence->get_generated_log_probs(), log_probs);
    EXPECT_EQ(sequence->get_draft_proposals(), draft_proposals);
    EXPECT_EQ(second->get_num_tokens_to_validate(), NUM_ASSISTANT_TOKENS);
}

// The core never asks a pending window for more candidates, so the window cannot outgrow max_num_batched_tokens.
TEST_F(TestSpeculationHookCandidates, pending_window_gets_no_candidates_until_it_runs) {
    PipelineTestInstance pipeline(hook, rows, 4);
    hook->proposal = {DRAFT_TOKEN};
    pipeline.add_test_request(0, {1}, make_config(8));
    const SequenceGroup::Ptr second = pipeline.add_test_request(1, {1}, make_config(8));
    pipeline.step();
    // Request 0 opens no more windows, so request 1's pending window fits the budget in step 3.
    hook->pads = false;
    hook->proposal = {};
    hook->calls.clear();

    pipeline.step();

    EXPECT_EQ(hook->calls, Events({"prepare 0", "propose 0"}));
    hook->events.clear();

    pipeline.step();

    // The pending window runs with the 2 candidates it was opened with, and the main model rejects both.
    EXPECT_EQ(hook->events, Events({"validated 1 2/0", "propose 0 2", "propose 1 2"}));
    EXPECT_EQ(generated_ids(second), TokenIds({PREDICTED_TOKEN, PREDICTED_TOKEN}));
}

// A proposal stays with its own token until validation: cleared on accept, removed with a rejected token.
TEST_F(TestSpeculationHookCandidates, draft_proposals_follow_inserted_tokens__one_sequence) {
    PipelineTestInstance pipeline(hook, rows, 8);
    hook->proposal = {PREDICTED_TOKEN, DRAFT_TOKEN};
    hook->proposal_draft_proposals = {sparse_proposal, dense_proposal};
    const SequenceGroup::Ptr request = pipeline.add_test_request(0, {1}, make_config(8));
    pipeline.step();
    const Sequence::Ptr sequence = request->get_sequences().front();
    ASSERT_EQ(generated_ids(request), TokenIds({PREDICTED_TOKEN, PREDICTED_TOKEN, DRAFT_TOKEN}));
    ASSERT_EQ(sequence->get_draft_proposals(),
              std::vector<DraftProposalPtr>({nullptr, sparse_proposal, dense_proposal}));
    hook->proposal = {DRAFT_TOKEN};
    hook->proposal_draft_proposals = {one_hot_draft_proposal};
    hook->pads = false;

    pipeline.step();

    // The accepted candidate drops its proposal, the rejected one goes with its token, the new one brings its own.
    EXPECT_EQ(generated_ids(request), TokenIds({PREDICTED_TOKEN, PREDICTED_TOKEN, PREDICTED_TOKEN, DRAFT_TOKEN}));
    EXPECT_EQ(sequence->get_draft_proposals(),
              std::vector<DraftProposalPtr>({nullptr, nullptr, nullptr, one_hot_draft_proposal}));
    EXPECT_EQ(hook->events, Events({"propose 0 2", "validated 0 2/1", "propose 0 2"}));
}

TEST_F(TestSpeculationHookCandidates, draft_proposals_follow_inserted_tokens__two_sequences) {
    const auto per_request = std::make_shared<PerRequestSpeculationHook>();
    per_request->pads = false;
    per_request->proposals[0].tokens = {PREDICTED_TOKEN, DRAFT_TOKEN};
    per_request->proposals[0].draft_proposals = {sparse_proposal, dense_proposal};
    per_request->proposals[1].tokens = {DRAFT_TOKEN};
    per_request->proposals[1].draft_proposals = {one_hot_draft_proposal};
    PipelineTestInstance pipeline(per_request, rows, 8);
    // Assisting generation allows one sequence per request, so the two sequences live in two requests.
    const SequenceGroup::Ptr first = pipeline.add_test_request(0, {1}, make_config(8));
    const SequenceGroup::Ptr second = pipeline.add_test_request(1, {1}, make_config(8));
    pipeline.step();
    const Sequence::Ptr first_sequence = first->get_sequences().front();
    const Sequence::Ptr second_sequence = second->get_sequences().front();
    ASSERT_EQ(first_sequence->get_draft_proposals(),
              std::vector<DraftProposalPtr>({nullptr, sparse_proposal, dense_proposal}));
    ASSERT_EQ(second_sequence->get_draft_proposals(), std::vector<DraftProposalPtr>({nullptr, one_hot_draft_proposal}));
    per_request->proposals[0] = {};
    per_request->proposals[1] = {};

    pipeline.step();

    EXPECT_EQ(generated_ids(first), TokenIds({PREDICTED_TOKEN, PREDICTED_TOKEN, PREDICTED_TOKEN}));
    EXPECT_EQ(first_sequence->get_draft_proposals(), std::vector<DraftProposalPtr>({nullptr, nullptr, nullptr}));
    EXPECT_EQ(generated_ids(second), TokenIds({PREDICTED_TOKEN, PREDICTED_TOKEN}));
    EXPECT_EQ(second_sequence->get_draft_proposals(), std::vector<DraftProposalPtr>({nullptr, nullptr}));
}

TEST_F(TestSpeculationHookCandidates, rejects_invalid_draft_proposal) {
    PipelineTestInstance pipeline(hook, rows, 8);
    hook->proposal = {DRAFT_TOKEN};
    hook->proposal_draft_proposals = {std::make_shared<const DraftProposal>(DraftProposal{{1, 2}, {1.0f}})};
    pipeline.queue_request(0, {1}, make_config(8));

    expect_ov_failure_mentioning(capture_failure([&pipeline] {
                                     pipeline.step();
                                 }),
                                 "Sparse draft proposal IDs and probabilities must stay aligned");
    EXPECT_EQ(pipeline.handle(0)->get_status(), GenerationStatus::FAILED);
}

TEST_F(TestSpeculationHookCandidates, candidate_log_probs_give_way_to_main_log_probs) {
    PipelineTestInstance pipeline(hook, rows, 8);
    hook->proposal = {PREDICTED_TOKEN, DRAFT_TOKEN};
    hook->proposal_log_probs = {-0.5f, -0.25f};
    GenerationConfig config = make_config(8);
    // Without logprobs greedy_sample reports 0, the same value the core appends for a candidate without one.
    config.logprobs = 1;
    const SequenceGroup::Ptr request = pipeline.add_test_request(0, {1}, config);
    pipeline.step();
    const Sequence::Ptr sequence = request->get_sequences().front();
    ASSERT_EQ(generated_ids(request), TokenIds({PREDICTED_TOKEN, PREDICTED_TOKEN, DRAFT_TOKEN}));
    ASSERT_EQ(sequence->get_generated_log_probs().size(), 3);
    const float main_log_prob = sequence->get_generated_log_probs()[0];
    ASSERT_NE(main_log_prob, 0.f);
    ASSERT_EQ(sequence->get_generated_log_probs(), LogProbs({main_log_prob, -0.5f, -0.25f}));
    hook->proposal = {};
    hook->proposal_log_probs = {};
    hook->pads = false;

    pipeline.step();

    // Every logits row is the same one-hot row, so all three tokens carry the same main log-prob.
    EXPECT_EQ(generated_ids(request), TokenIds({PREDICTED_TOKEN, PREDICTED_TOKEN, PREDICTED_TOKEN}));
    EXPECT_EQ(sequence->get_generated_log_probs(), LogProbs({main_log_prob, main_log_prob, main_log_prob}));
    EXPECT_EQ(hook->events, Events({"propose 0 2", "validated 0 2/1", "propose 0 2"}));
}

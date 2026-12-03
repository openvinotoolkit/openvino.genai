// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "helper.hpp"
#include "speculation_hook_fixture.hpp"

using namespace ov::genai;
using namespace speculation_hook_test;

class TestSpeculationHookSampling : public TestSpeculationHook {
protected:
    // At temperature 0.1 the target gives DRAFT_TOKEN p = 1 / (e^10 + 7) ~ 4.5e-5 and PREDICTED_TOKEN p ~ 1.
    static GenerationConfig make_sampled_config() {
        GenerationConfig config = make_config(8);
        config.do_sample = true;
        config.temperature = 0.1f;
        config.rng_seed = 42;
        return config;
    }

    // q is below the target p of DRAFT_TOKEN, so rejection sampling always accepts it.
    static DraftProposalPtr make_draft_proposal() {
        return std::make_shared<const DraftProposal>(DraftProposal{{DRAFT_TOKEN}, {1e-5f}});
    }

    // Proposes {DRAFT_TOKEN, DRAFT_TOKEN} after the first token; the next step validates them.
    SequenceGroup::Ptr open_draft_window(PipelineTestInstance& pipeline,
                                         const GenerationConfig& config,
                                         std::vector<DraftProposalPtr> draft_proposals) {
        hook->proposal = {DRAFT_TOKEN, DRAFT_TOKEN};
        hook->proposal_draft_proposals = std::move(draft_proposals);
        const SequenceGroup::Ptr request = pipeline.add_test_request(0, {1}, config);
        pipeline.step();
        std::ignore = pipeline.handle(0)->read();
        hook->proposal.clear();
        hook->proposal_draft_proposals.clear();
        return request;
    }
};

TEST_F(TestSpeculationHookSampling, sampled_candidates_with_draft_proposals_use_rejection_sampling) {
    PipelineTestInstance pipeline(hook);
    const SequenceGroup::Ptr request =
        open_draft_window(pipeline, make_sampled_config(), {make_draft_proposal(), make_draft_proposal()});

    pipeline.step();

    // Exact match would reject DRAFT_TOKEN, so accepting both shows the recorded q was used.
    EXPECT_EQ(hook->events, Events({"propose 0 2", "validated 0 2/2", "propose 0 2"}));
    EXPECT_EQ(generated_ids(request),
              TokenIds({PREDICTED_TOKEN, DRAFT_TOKEN, DRAFT_TOKEN, PREDICTED_TOKEN, PADDING, PADDING}));
}

TEST_F(TestSpeculationHookSampling, greedy_candidates_with_draft_proposals_use_exact_match) {
    PipelineTestInstance pipeline(hook);
    const SequenceGroup::Ptr request =
        open_draft_window(pipeline, make_config(8), {make_draft_proposal(), make_draft_proposal()});

    pipeline.step();

    // Greedy decoding ignores the recorded q; rejection sampling would have accepted DRAFT_TOKEN.
    EXPECT_EQ(hook->events, Events({"propose 0 2", "validated 0 2/0", "propose 0 2"}));
    EXPECT_EQ(generated_ids(request), TokenIds({PREDICTED_TOKEN, PREDICTED_TOKEN, PADDING, PADDING}));
}

class TestSpeculationHookSamplingPromptLookup : public TestSpeculationHookSampling,
                                                public testing::WithParamInterface<bool> {};

// Prompt lookup records no proposal, and is checked by exact match even when one is recorded.
TEST_P(TestSpeculationHookSamplingPromptLookup, sampled_prompt_lookup_candidates_use_exact_match) {
    PipelineTestInstance pipeline(hook);
    GenerationConfig config = make_sampled_config();
    config.max_ngram_size = 3;
    std::vector<DraftProposalPtr> draft_proposals;
    if (GetParam()) {
        draft_proposals = {make_draft_proposal(), make_draft_proposal()};
    }
    const SequenceGroup::Ptr request = open_draft_window(pipeline, config, std::move(draft_proposals));

    pipeline.step();

    EXPECT_EQ(hook->events, Events({"propose 0 2", "validated 0 2/0", "propose 0 2"}));
    EXPECT_EQ(generated_ids(request), TokenIds({PREDICTED_TOKEN, PREDICTED_TOKEN, PADDING, PADDING}));
}

INSTANTIATE_TEST_SUITE_P(Proposals,
                         TestSpeculationHookSamplingPromptLookup,
                         testing::Bool(),
                         [](const testing::TestParamInfo<bool>& info) {
                             return info.param ? std::string{"recorded"} : std::string{"none_recorded"};
                         });

class TestSpeculationHookSamplingMissingProposal : public TestSpeculationHookSampling,
                                                   public testing::WithParamInterface<std::vector<bool>> {};

// A sampled draft that lost its proposal is a draft-side bug, so the step fails instead of using exact match.
TEST_P(TestSpeculationHookSamplingMissingProposal, sampled_candidate_without_proposal_fails_step) {
    PipelineTestInstance pipeline(hook);
    std::vector<DraftProposalPtr> draft_proposals;
    for (const bool recorded : GetParam()) {
        draft_proposals.push_back(recorded ? make_draft_proposal() : nullptr);
    }
    open_draft_window(pipeline, make_sampled_config(), std::move(draft_proposals));

    expect_ov_failure_mentioning(capture_failure([&pipeline] {
                                     pipeline.step();
                                 }),
                                 "require a proposal distribution");
    EXPECT_EQ(pipeline.handle(0)->get_status(), GenerationStatus::FAILED);
}

INSTANTIATE_TEST_SUITE_P(Proposals,
                         TestSpeculationHookSamplingMissingProposal,
                         testing::Values(std::vector<bool>{}, std::vector<bool>{true, false}),
                         [](const testing::TestParamInfo<std::vector<bool>>& info) {
                             return info.param.empty() ? std::string{"none_recorded"}
                                                       : std::string{"second_missing"};
                         });

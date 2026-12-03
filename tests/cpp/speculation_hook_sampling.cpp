// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <tuple>
#include <utility>
#include <vector>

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

    // Proposes {DRAFT_TOKEN, DRAFT_TOKEN} after the first token, then runs the step that validates them.
    SequenceGroup::Ptr validate_draft_window(PipelineTestInstance& pipeline,
                                             const GenerationConfig& config,
                                             std::vector<DraftProposalPtr> draft_proposals) {
        hook->proposal = {DRAFT_TOKEN, DRAFT_TOKEN};
        hook->proposal_draft_proposals = std::move(draft_proposals);
        const SequenceGroup::Ptr request = pipeline.add_test_request(0, {1}, config);
        pipeline.step();
        std::ignore = pipeline.handle(0)->read();
        hook->proposal.clear();
        hook->proposal_draft_proposals.clear();

        pipeline.step();
        return request;
    }
};

TEST_F(TestSpeculationHookSampling, sampled_candidates_with_draft_proposals_use_rejection_sampling) {
    PipelineTestInstance pipeline(hook);

    const SequenceGroup::Ptr request = validate_draft_window(pipeline,
                                                             make_sampled_config(),
                                                             {make_draft_proposal(), make_draft_proposal()});

    // Exact match would reject DRAFT_TOKEN, so accepting both shows the recorded q was used.
    EXPECT_EQ(hook->events, Events({"propose 0 2", "validated 0 2/2", "propose 0 2"}));
    EXPECT_EQ(generated_ids(request),
              TokenIds({PREDICTED_TOKEN, DRAFT_TOKEN, DRAFT_TOKEN, PREDICTED_TOKEN, PADDING, PADDING}));
}

TEST_F(TestSpeculationHookSampling, sampled_candidates_without_draft_proposals_use_exact_match) {
    PipelineTestInstance pipeline(hook);

    const SequenceGroup::Ptr request = validate_draft_window(pipeline, make_sampled_config(), {});

    // With no recorded q there is nothing to run rejection sampling against, so the target's sample decides.
    EXPECT_EQ(hook->events, Events({"propose 0 2", "validated 0 2/0", "propose 0 2"}));
    EXPECT_EQ(generated_ids(request), TokenIds({PREDICTED_TOKEN, PREDICTED_TOKEN, PADDING, PADDING}));
}

TEST_F(TestSpeculationHookSampling, greedy_candidates_with_draft_proposals_use_exact_match) {
    PipelineTestInstance pipeline(hook);

    const SequenceGroup::Ptr request = validate_draft_window(pipeline,
                                                             make_config(8),
                                                             {make_draft_proposal(), make_draft_proposal()});

    // Greedy decoding ignores the recorded q; rejection sampling would have accepted DRAFT_TOKEN.
    EXPECT_EQ(hook->events, Events({"propose 0 2", "validated 0 2/0", "propose 0 2"}));
    EXPECT_EQ(generated_ids(request), TokenIds({PREDICTED_TOKEN, PREDICTED_TOKEN, PADDING, PADDING}));
}

TEST_F(TestSpeculationHookSampling, sampled_window_mixes_rejection_sampling_and_exact_match_per_candidate) {
    PipelineTestInstance pipeline(hook);

    const SequenceGroup::Ptr request = validate_draft_window(pipeline,
                                                             make_sampled_config(),
                                                             {make_draft_proposal(), nullptr});

    // Candidate 0 has a recorded q and is accepted; candidate 1 has none, so exact match rejects it.
    EXPECT_EQ(hook->events, Events({"propose 0 2", "validated 0 2/1", "propose 0 2"}));
    EXPECT_EQ(generated_ids(request), TokenIds({PREDICTED_TOKEN, DRAFT_TOKEN, PREDICTED_TOKEN, PADDING, PADDING}));
}

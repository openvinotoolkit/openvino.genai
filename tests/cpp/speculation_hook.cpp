// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <exception>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "helper.hpp"
#include "speculation_hook_fixture.hpp"

using namespace ov::genai;
using namespace speculation_hook_test;

namespace {

struct AcceptanceCase {
    std::vector<int64_t> proposal;
    size_t num_accepted;
    TokenIds generated;
    TokenIds published;
};

void PrintTo(const AcceptanceCase& test_case, std::ostream* os) {
    *os << "accepts " << test_case.num_accepted << " of " << test_case.proposal.size() << " proposed";
}

}  // namespace

TEST_F(TestSpeculationHook, set_speculation_hook_rejects_null) {
    BareInstance pipeline(true);
    expect_ov_failure_mentioning(capture_failure([&pipeline] {
                                     pipeline.set_speculation_hook(nullptr);
                                 }),
                                 "must not be null");
}

TEST_F(TestSpeculationHook, set_speculation_hook_is_write_once) {
    BareInstance pipeline(true);
    EXPECT_NO_THROW(pipeline.set_speculation_hook(hook));
    expect_ov_failure_mentioning(capture_failure([&pipeline] {
                                     pipeline.set_speculation_hook(std::make_shared<FakeSpeculationHook>());
                                 }),
                                 "already installed");
}

TEST_F(TestSpeculationHook, set_speculation_hook_needs_validation_mode) {
    BareInstance pipeline(false);
    expect_ov_failure_mentioning(capture_failure([&pipeline, this] {
                                     pipeline.set_speculation_hook(hook);
                                 }),
                                 "validation mode");
}

TEST_F(TestSpeculationHook, hook_enables_candidate_embedding_sync_and_prefix_verification) {
    BareInstance pipeline(true);
    EXPECT_FALSE(pipeline.supports_embedding_prefix_verification());

    pipeline.set_speculation_hook(hook);

    EXPECT_TRUE(pipeline.supports_embedding_prefix_verification());
}

TEST_F(TestSpeculationHook, appends_padded_proposal_and_opens_window) {
    PipelineTestInstance pipeline(hook);
    hook->proposal = {6};
    const SequenceGroup::Ptr request = pipeline.add_test_request(0, {1}, make_config(8));

    pipeline.step();

    EXPECT_EQ(hook->events, Events({"propose 0 2"}));
    EXPECT_EQ(generated_ids(request), TokenIds({PREDICTED_TOKEN, 6, PADDING}));
    EXPECT_EQ(request->get_num_tokens_to_validate(), NUM_ASSISTANT_TOKENS);
    ASSERT_TRUE(pipeline.handle(0)->can_read());
    EXPECT_EQ(pipeline.handle(0)->read().at(0).generated_ids, TokenIds({PREDICTED_TOKEN}));
}

class TestSpeculationHookAcceptance : public TestSpeculationHook, public testing::WithParamInterface<AcceptanceCase> {};

TEST_P(TestSpeculationHookAcceptance, reports_exact_acceptance_of_next_window) {
    const AcceptanceCase& test_case = GetParam();
    PipelineTestInstance pipeline(hook);
    hook->proposal = test_case.proposal;
    const SequenceGroup::Ptr request = pipeline.add_test_request(0, {1}, make_config(8));
    pipeline.step();
    std::ignore = pipeline.handle(0)->read();
    hook->proposal.clear();

    pipeline.step();

    const Events expected_events{"propose 0 2",
                                 "validated 0 2/" + std::to_string(test_case.num_accepted),
                                 "propose 0 2"};
    EXPECT_EQ(hook->events, expected_events);
    ASSERT_EQ(hook->step_results.size(), 2u);
    EXPECT_EQ(hook->step_results.front().num_generated_tokens, 1u);
    EXPECT_EQ(hook->step_results.back().num_generated_tokens, test_case.num_accepted + 1);
    EXPECT_EQ(generated_ids(request), test_case.generated);
    ASSERT_TRUE(pipeline.handle(0)->can_read());
    EXPECT_EQ(pipeline.handle(0)->read().at(0).generated_ids, test_case.published);
}

// Only a leading PREDICTED_TOKEN in the proposal is accepted; the empty second proposal is padded.
INSTANTIATE_TEST_SUITE_P(
    Proposals,
    TestSpeculationHookAcceptance,
    testing::Values(AcceptanceCase{{6}, 0, {PREDICTED_TOKEN, PREDICTED_TOKEN, PADDING, PADDING}, {PREDICTED_TOKEN}},
                    AcceptanceCase{{PREDICTED_TOKEN},
                                   1,
                                   {PREDICTED_TOKEN, PREDICTED_TOKEN, PREDICTED_TOKEN, PADDING, PADDING},
                                   {PREDICTED_TOKEN, PREDICTED_TOKEN}},
                    AcceptanceCase{
                        {PREDICTED_TOKEN, PREDICTED_TOKEN},
                        2,
                        {PREDICTED_TOKEN, PREDICTED_TOKEN, PREDICTED_TOKEN, PREDICTED_TOKEN, PADDING, PADDING},
                        {PREDICTED_TOKEN, PREDICTED_TOKEN, PREDICTED_TOKEN}}),
    [](const testing::TestParamInfo<AcceptanceCase>& info) {
        return "accepts_" + std::to_string(info.param.num_accepted);
    });

TEST_F(TestSpeculationHook, skips_request_whose_window_has_not_run) {
    PipelineTestInstance pipeline(hook, {PREDICTED_TOKEN, PREDICTED_TOKEN, PREDICTED_TOKEN}, 4);
    hook->proposal = {6};
    const SequenceGroup::Ptr first = pipeline.add_test_request(0, {1}, make_config(8));
    const SequenceGroup::Ptr second = pipeline.add_test_request(1, {1}, make_config(8));
    pipeline.step();
    EXPECT_EQ(hook->events, Events({"propose 0 2", "propose 1 2"}));
    hook->events.clear();

    pipeline.step();

    // A 4-token budget fits request 0's 3-token window only, so request 1's window stays pending.
    EXPECT_EQ(hook->events, Events({"validated 0 2/0", "propose 0 2"}));
    EXPECT_EQ(second->get_num_tokens_to_validate(), NUM_ASSISTANT_TOKENS);
    EXPECT_EQ(generated_ids(second), TokenIds({PREDICTED_TOKEN, 6, PADDING}));
    EXPECT_EQ(generated_ids(first), TokenIds({PREDICTED_TOKEN, PREDICTED_TOKEN, 6, PADDING}));
}

TEST_F(TestSpeculationHook, caps_proposal_by_remaining_tokens) {
    struct CapCase {
        size_t max_new_tokens;
        Events events;
        TokenIds generated;
    };
    // Two tokens left cap K at 1; one token left gives K = 0, so no proposal call, yet the window is still padded.
    const std::vector<CapCase> cases{{3, {"propose 0 1"}, {PREDICTED_TOKEN, 6, PADDING}},
                                     {2, {}, {PREDICTED_TOKEN, PADDING, PADDING}}};
    hook->proposal = {6};
    for (const CapCase& test_case : cases) {
        SCOPED_TRACE(test_case.max_new_tokens);
        hook->events.clear();
        PipelineTestInstance pipeline(hook);
        const SequenceGroup::Ptr request = pipeline.add_test_request(0, {1}, make_config(test_case.max_new_tokens));

        pipeline.step();

        EXPECT_EQ(hook->events, test_case.events);
        EXPECT_EQ(generated_ids(request), test_case.generated);
        EXPECT_EQ(request->get_num_tokens_to_validate(), NUM_ASSISTANT_TOKENS);
    }
}

TEST_F(TestSpeculationHook, stop_token_cut_reports_shortened_acceptance) {
    // A 2-token prompt samples row 1 (5), so the request survives the first step.
    PipelineTestInstance pipeline(hook, {7, 5, 7});
    GenerationConfig config = make_config(8);
    config.stop_token_ids = {7};
    hook->proposal = {7, 7};
    const SequenceGroup::Ptr request = pipeline.add_test_request(0, {1, 2}, config);
    pipeline.step();
    EXPECT_EQ(generated_ids(request), TokenIds({5, 7, 7}));

    pipeline.step();

    // Row 0 accepts the stop token 7, which ends the request and rolls back the trailing candidate.
    EXPECT_EQ(hook->events, Events({"propose 0 2", "validated 0 2/1"}));
    EXPECT_EQ(generated_ids(request), TokenIds({5, 7}));
    EXPECT_TRUE(request->has_finished());
    EXPECT_EQ(request->get_sequences().front()->get_finish_reason(), GenerationFinishReason::STOP);
}

TEST_F(TestSpeculationHook, proposal_over_limit_fails_step) {
    PipelineTestInstance pipeline(hook);
    hook->proposal = {6, 6, 6};
    pipeline.add_test_request(0, {1}, make_config(8));

    expect_ov_failure_mentioning(capture_failure([&pipeline] {
                                     pipeline.step();
                                 }),
                                 "proposed 3 candidates");
    EXPECT_EQ(pipeline.handle(0)->get_status(), GenerationStatus::FAILED);
}

TEST_F(TestSpeculationHook, throwing_proposal_fails_step_without_publishing) {
    PipelineTestInstance pipeline(hook);
    hook->failure = std::make_exception_ptr(std::runtime_error("injected proposal failure"));
    pipeline.add_test_request(0, {1}, make_config(8));

    expect_same_exception(capture_failure([&pipeline] {
                              pipeline.step();
                          }),
                          hook->failure);
    EXPECT_FALSE(hook->output_visible_at_propose);
    EXPECT_EQ(pipeline.handle(0)->get_status(), GenerationStatus::FAILED);
    expect_same_exception(capture_failure([&pipeline] {
                              std::ignore = pipeline.handle(0)->read();
                          }),
                          hook->failure);
}

enum class HandleEnd { STOP, CANCEL };

void PrintTo(HandleEnd end, std::ostream* os) {
    *os << (end == HandleEnd::STOP ? "stop" : "cancel");
}

class TestSpeculationHookStoppedRequest : public TestSpeculationHook, public testing::WithParamInterface<HandleEnd> {
protected:
    // Ends a request through its handle after sampling and before both speculation callbacks of the same step.
    class StoppingInstance : public PipelineTestInstance {
    public:
        using PipelineTestInstance::PipelineTestInstance;

        void end_at_checkpoint_commit(uint64_t request_id, HandleEnd end) {
            m_request_to_end = request_id;
            m_end = end;
        }

    protected:
        void _commit_linear_attention_checkpoint_transactions(ContinuousBatchingScheduler::Output& scheduler_output,
                                                              const SamplerOutput& sampler_output) override {
            if (m_request_to_end) {
                if (m_end == HandleEnd::STOP) {
                    handle(*m_request_to_end)->stop();
                } else {
                    handle(*m_request_to_end)->cancel();
                }
                m_request_to_end.reset();
            }
            ContinuousBatchingImpl::_commit_linear_attention_checkpoint_transactions(scheduler_output, sampler_output);
        }

    private:
        std::optional<uint64_t> m_request_to_end;
        HandleEnd m_end = HandleEnd::STOP;
    };

    GenerationStatus expected_status() const {
        return GetParam() == HandleEnd::STOP ? GenerationStatus::STOP : GenerationStatus::CANCEL;
    }
};

TEST_P(TestSpeculationHookStoppedRequest, stopped_in_proposal_step_gets_no_proposal) {
    StoppingInstance pipeline(hook);
    hook->proposal = {6};
    const SequenceGroup::Ptr request = pipeline.add_test_request(0, {1}, make_config(8));
    pipeline.end_at_checkpoint_commit(0, GetParam());

    pipeline.step();

    EXPECT_TRUE(hook->events.empty());
    EXPECT_EQ(generated_ids(request), TokenIds({PREDICTED_TOKEN}));
    EXPECT_EQ(pipeline.handle(0)->get_status(), expected_status());
}

TEST_P(TestSpeculationHookStoppedRequest, stopped_in_window_step_gets_no_report_or_proposal) {
    StoppingInstance pipeline(hook);
    hook->proposal = {6};
    const SequenceGroup::Ptr request = pipeline.add_test_request(0, {1}, make_config(8));
    pipeline.step();
    ASSERT_EQ(hook->events, Events({"propose 0 2"}));
    ASSERT_EQ(generated_ids(request), TokenIds({PREDICTED_TOKEN, 6, PADDING}));
    pipeline.end_at_checkpoint_commit(0, GetParam());

    pipeline.step();

    // The sampler already rejected candidate 6 and kept its own token; nothing follows it.
    EXPECT_EQ(hook->events, Events({"propose 0 2"}));
    EXPECT_EQ(generated_ids(request), TokenIds({PREDICTED_TOKEN, PREDICTED_TOKEN}));
    EXPECT_EQ(pipeline.handle(0)->get_status(), expected_status());
}

TEST_P(TestSpeculationHookStoppedRequest, skipped_request_keeps_forward_index_of_the_next) {
    StoppingInstance pipeline(hook);
    pipeline.add_test_request(0, {1}, make_config(8));
    pipeline.add_test_request(1, {2}, make_config(8));
    pipeline.end_at_checkpoint_commit(0, GetParam());

    pipeline.step();

    // Request 0 still ran first in the forward, so request 1 keeps index 1 into block_indices_begins.
    ASSERT_EQ(hook->step_results.size(), 1);
    EXPECT_EQ(hook->step_results.front().forward_index, 1);
    const auto reports_request = [this](const std::string& prefix) {
        return std::count_if(hook->lifecycle.begin(), hook->lifecycle.end(), [&prefix](const std::string& event) {
            return event.rfind(prefix, 0) == 0;
        });
    };
    EXPECT_EQ(reports_request("step_result 0 "), 0);
    EXPECT_EQ(reports_request("step_result 1 "), 1);
}

INSTANTIATE_TEST_SUITE_P(StopOrCancel,
                         TestSpeculationHookStoppedRequest,
                         testing::Values(HandleEnd::STOP, HandleEnd::CANCEL),
                         [](const testing::TestParamInfo<HandleEnd>& info) {
                             return info.param == HandleEnd::STOP ? "stop" : "cancel";
                         });

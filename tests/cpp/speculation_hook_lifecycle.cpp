// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "continuous_batching/step_hook.hpp"
#include "speculation_hook_fixture.hpp"

using namespace ov::genai;
using namespace speculation_hook_test;
using testing::HasSubstr;
using testing::ThrowsMessage;

namespace {

class NoOpStepHook : public IStepHook {
public:
    std::unique_ptr<StepRequestState> before_add_request(StepRequestInputs&,
                                                         const std::shared_ptr<StepRequestPayload>&) override {
        return nullptr;
    }
    void after_remove_request(StepRequestState&, GenerationStatus) override {}
    std::vector<RequestOutcome> after_sampling(const std::vector<SequenceGroup::Ptr>& requests) override {
        return std::vector<RequestOutcome>(requests.size());
    }
};

std::string removed(uint64_t request_id, GenerationStatus status) {
    return "removed " + std::to_string(request_id) + " " + std::to_string(static_cast<int>(status));
}

size_t count_prefix(const Events& events, const std::string& prefix) {
    return static_cast<size_t>(std::count_if(events.begin(), events.end(), [&prefix](const std::string& event) {
        return event.rfind(prefix, 0) == 0;
    }));
}

}  // namespace

class TestSpeculationHookLifecycle : public TestSpeculationHook {};

TEST_F(TestSpeculationHookLifecycle, finished_request_is_added_and_removed_once) {
    {
        PipelineTestInstance pipeline(hook);
        pipeline.queue_request(0, {1}, make_config(1));
        EXPECT_TRUE(hook->lifecycle.empty());

        pipeline.step();
        pipeline.step();

        // The prompt step is a prefill, so its result has no window; the finished request has no running sequence.
        EXPECT_EQ(hook->lifecycle,
                  Events({"added 0 0",
                          "before_forward 0:0",
                          "step_result 0 0/0 1",
                          "prepare 0",
                          removed(0, GenerationStatus::FINISHED)}));
    }
    EXPECT_EQ(count_prefix(hook->lifecycle, "removed 0 "), 1);
}

TEST_F(TestSpeculationHookLifecycle, prefill_step_reports_zero_window_after_before_forward) {
    PipelineTestInstance pipeline(hook);
    hook->proposal = {6};
    pipeline.queue_request(0, {1}, make_config(8));

    pipeline.step();

    EXPECT_EQ(hook->lifecycle, Events({"added 0 0", "before_forward 0:0", "step_result 0 0/0 1 0", "prepare 0"}));
    EXPECT_TRUE(hook->events == Events({"propose 0 2"}));
    hook->lifecycle.clear();

    pipeline.step();

    // The window step reports its window; before_forward still sees the tokens of the previous step only.
    EXPECT_EQ(hook->lifecycle, Events({"before_forward 0:1", "step_result 0 2/0 2 0", "prepare 0"}));
}

TEST_F(TestSpeculationHookLifecycle, dropped_request_is_removed_once) {
    {
        PipelineTestInstance pipeline(hook);
        pipeline.queue_request(0, {1}, make_config(8));
        pipeline.step();

        pipeline.drop_requests();

        EXPECT_EQ(hook->lifecycle.back(), removed(0, GenerationStatus::FAILED));
    }
    // The destructor drops requests again, which must not repeat the removal.
    EXPECT_EQ(count_prefix(hook->lifecycle, "removed 0 "), 1);
}

TEST_F(TestSpeculationHookLifecycle, discarded_request_was_never_added) {
    PipelineTestInstance pipeline(hook);
    pipeline.queue_request(0, {1}, make_config(8));

    pipeline.discard_awaiting_request(0);
    pipeline.step();

    EXPECT_TRUE(hook->lifecycle.empty());
}

TEST_F(TestSpeculationHookLifecycle, failed_step_notifies_pipeline_before_removal) {
    {
        PipelineTestInstance pipeline(hook);
        hook->failure = std::make_exception_ptr(std::runtime_error("injected proposal failure"));
        pipeline.queue_request(0, {1}, make_config(8));

        EXPECT_THROW(pipeline.step(), std::runtime_error);

        EXPECT_EQ(hook->lifecycle,
                  Events({"added 0 0",
                          "before_forward 0:0",
                          "step_result 0 0/0 1 0",
                          "prepare 0",
                          "pipeline_failed",
                          removed(0, GenerationStatus::FAILED)}));
        EXPECT_EQ(pipeline.handle(0)->get_status(), GenerationStatus::FAILED);
    }
    EXPECT_EQ(count_prefix(hook->lifecycle, "removed 0 "), 1);
}

enum class HandleEnding { STOP, CANCEL };

class TestSpeculationHookLifecycleHandleEnding : public TestSpeculationHookLifecycle,
                                                 public testing::WithParamInterface<HandleEnding> {};

TEST_P(TestSpeculationHookLifecycleHandleEnding, ended_request_is_removed_once_with_its_status) {
    const GenerationStatus status = GetParam() == HandleEnding::STOP ? GenerationStatus::STOP : GenerationStatus::CANCEL;
    {
        PipelineTestInstance pipeline(hook);
        hook->proposal = {6};
        pipeline.queue_request(0, {1}, make_config(8));
        pipeline.step();
        if (GetParam() == HandleEnding::STOP) {
            pipeline.handle(0)->stop();
        } else {
            pipeline.handle(0)->cancel();
        }

        pipeline.step();

        EXPECT_EQ(hook->lifecycle.back(), removed(0, status));
        EXPECT_TRUE(pipeline.running().empty());
    }
    EXPECT_EQ(count_prefix(hook->lifecycle, "removed 0 "), 1);
}

INSTANTIATE_TEST_SUITE_P(StopOrCancel,
                         TestSpeculationHookLifecycleHandleEnding,
                         testing::Values(HandleEnding::STOP, HandleEnding::CANCEL),
                         [](const testing::TestParamInfo<HandleEnding>& info) {
                             return info.param == HandleEnding::STOP ? "stop" : "cancel";
                         });

enum class FailedRequestPath { DROP, RELEASE };

class TestSpeculationHookLifecycleFailedFree : public TestSpeculationHookLifecycle,
                                               public testing::WithParamInterface<FailedRequestPath> {};

TEST_P(TestSpeculationHookLifecycleFailedFree, failed_free_still_removes_every_request_once) {
    {
        PipelineTestInstance pipeline(hook);
        pipeline.queue_request(0, {1}, make_config(8));
        pipeline.queue_request(1, {2}, make_config(8));
        pipeline.step();
        const std::vector<SequenceGroup::Ptr> requests = pipeline.running();
        ASSERT_EQ(requests.size(), 2);
        const uint64_t leased_sequence = requests.front()->get_sequences().front()->get_id();
        pipeline.lease_scratch_block(leased_sequence);

        if (GetParam() == FailedRequestPath::DROP) {
            // drop_requests() fails the pipeline with the free error after every request is ended.
            EXPECT_NO_THROW(pipeline.drop_requests());
            EXPECT_THAT([&pipeline] { pipeline.step(); },
                        ThrowsMessage<ov::Exception>(HasSubstr("while a cache scratch lease is active")));
        } else {
            const auto release = [&pipeline, &requests] {
                pipeline._release_failed_requests(requests);
            };
            EXPECT_THAT(release,
                        ThrowsMessage<ov::Exception>(HasSubstr("while a cache scratch lease is active")));
        }

        EXPECT_EQ(count_prefix(hook->lifecycle, removed(0, GenerationStatus::FAILED)), 1);
        EXPECT_EQ(count_prefix(hook->lifecycle, removed(1, GenerationStatus::FAILED)), 1);
        EXPECT_TRUE(pipeline.running().empty());
        pipeline.release_leased_sequence(leased_sequence);
    }
    EXPECT_EQ(count_prefix(hook->lifecycle, "removed 0 "), 1);
    EXPECT_EQ(count_prefix(hook->lifecycle, "removed 1 "), 1);
}

INSTANTIATE_TEST_SUITE_P(DropOrRelease,
                         TestSpeculationHookLifecycleFailedFree,
                         testing::Values(FailedRequestPath::DROP, FailedRequestPath::RELEASE),
                         [](const testing::TestParamInfo<FailedRequestPath>& info) {
                             return info.param == FailedRequestPath::DROP ? "drop" : "release";
                         });

TEST_F(TestSpeculationHookLifecycle, added_request_rewinds_restored_prefix_to_hook_answer) {
    const std::vector<int64_t> rows(8, PREDICTED_TOKEN);
    PipelineTestInstance pipeline(hook, rows, 8, true);
    const std::vector<int64_t> prompt{1, 2, 3, 4, 5};
    pipeline.queue_request(0, prompt, make_config(1));
    pipeline.step();
    ASSERT_EQ(count_prefix(hook->lifecycle, removed(0, GenerationStatus::FINISHED)), 1);
    hook->lifecycle.clear();
    hook->added.clear();
    hook->rewind_to = 0;

    pipeline.queue_request(1, prompt, make_config(1));
    pipeline.step();

    // The first block of the prompt was restored, and the hook could match none of it.
    ASSERT_FALSE(hook->lifecycle.empty());
    EXPECT_EQ(hook->lifecycle.front(), "added 1 4");
    EXPECT_EQ(hook->lifecycle.at(1), "before_forward 1:0");
}

TEST_F(TestSpeculationHookLifecycle, added_request_cannot_rewind_forward) {
    const std::vector<int64_t> rows(8, PREDICTED_TOKEN);
    PipelineTestInstance pipeline(hook, rows, 8, true);
    hook->rewind_to = 1;
    pipeline.queue_request(0, {1, 2}, make_config(1));

    EXPECT_THAT([&pipeline] { pipeline.step(); },
                ThrowsMessage<ov::Exception>(HasSubstr("Cannot rewind awaiting request forward, request_id=0")));
    EXPECT_EQ(count_prefix(hook->lifecycle, removed(0, GenerationStatus::FAILED)), 1);
}

TEST_F(TestSpeculationHookLifecycle, hidden_states_hook_needs_a_hidden_state_output) {
    hook->hidden_states = true;

    EXPECT_THAT([this] { PipelineTestInstance pipeline(hook); },
                ThrowsMessage<ov::Exception>(HasSubstr("neither a hidden_states nor a last_hidden_state output")));
}

TEST_F(TestSpeculationHookLifecycle, hidden_states_hook_exports_window_rows_of_assisting_requests) {
    struct ExportCase {
        bool needs_hidden_states;
        size_t num_assistant_tokens;
        bool exported;
    };
    for (const ExportCase& test_case : {ExportCase{true, NUM_ASSISTANT_TOKENS, true},
                                        ExportCase{true, 0, false},
                                        ExportCase{false, NUM_ASSISTANT_TOKENS, false}}) {
        SCOPED_TRACE(testing::Message() << "needs_hidden_states=" << test_case.needs_hidden_states
                                        << " num_assistant_tokens=" << test_case.num_assistant_tokens);
        const auto export_hook = std::make_shared<FakeSpeculationHook>();
        export_hook->hidden_states = test_case.needs_hidden_states;
        PipelineTestInstance pipeline(export_hook,
                                      {PREDICTED_TOKEN, PREDICTED_TOKEN, PREDICTED_TOKEN},
                                      8,
                                      false,
                                      "last_hidden_state");
        GenerationConfig config = make_config(8);
        config.num_assistant_tokens = test_case.num_assistant_tokens;
        pipeline.queue_request(0, {1}, config);

        pipeline.step();

        ASSERT_EQ(pipeline.running().size(), 1);
        EXPECT_EQ(static_cast<bool>(pipeline.running().front()->get_sequences().front()->get_hidden_state()),
                  test_case.exported);
    }
}

TEST_F(TestSpeculationHookLifecycle, speculation_hook_rejects_installed_step_hook) {
    BareInstance pipeline(true);
    pipeline.set_step_hook_member(std::make_shared<NoOpStepHook>());

    const auto install = [&pipeline, this] {
        pipeline.set_speculation_hook(hook);
    };
    EXPECT_THAT(install,
                ThrowsMessage<ov::Exception>(
                    HasSubstr("A speculation hook cannot be installed on a pipeline with a step hook")));
}

TEST_F(TestSpeculationHookLifecycle, step_hook_rejects_installed_speculation_hook) {
    BareInstance pipeline(true);
    pipeline.set_speculation_hook(hook);

    EXPECT_THAT([&pipeline] { pipeline.install_step_hook(std::make_shared<NoOpStepHook>()); },
                ThrowsMessage<ov::Exception>(
                    HasSubstr("A step hook cannot be installed on a pipeline with a speculation hook")));
}

class TestSpeculationHookInstallOnBusyPipeline : public TestSpeculationHookLifecycle,
                                                 public testing::WithParamInterface<bool> {
protected:
    class BusyInstance : public BareInstance {
    public:
        explicit BusyInstance(bool running) : BareInstance(true) {
            ov::Tensor input_ids(ov::element::i64, ov::Shape{1});
            input_ids.data<int64_t>()[0] = 1;
            const auto request = std::make_shared<SequenceGroup>(0, input_ids, make_config(8));
            (running ? m_requests : m_awaiting_requests).push_back(request);
        }
    };
};

TEST_P(TestSpeculationHookInstallOnBusyPipeline, rejects_install) {
    BusyInstance pipeline(GetParam());

    const auto install = [&pipeline, this] {
        pipeline.set_speculation_hook(hook);
    };
    EXPECT_THAT(install,
                ThrowsMessage<ov::Exception>(
                    HasSubstr("A speculation hook can be installed only while the pipeline has no requests")));
    EXPECT_TRUE(hook->lifecycle.empty());
}

INSTANTIATE_TEST_SUITE_P(RunningOrAwaiting,
                         TestSpeculationHookInstallOnBusyPipeline,
                         testing::Bool(),
                         [](const testing::TestParamInfo<bool>& info) {
                             return info.param ? "running" : "awaiting";
                         });

TEST_F(TestSpeculationHookLifecycle, short_proposal_stays_short_without_padding) {
    PipelineTestInstance pipeline(hook);
    hook->pads = false;
    hook->proposal = {6};
    const SequenceGroup::Ptr request = pipeline.add_test_request(0, {1}, make_config(8));

    pipeline.step();

    EXPECT_EQ(generated_ids(request), TokenIds({PREDICTED_TOKEN, 6}));
    EXPECT_EQ(request->get_num_tokens_to_validate(), 1);
}

TEST_F(TestSpeculationHookLifecycle, prepare_proposals_gets_requests_without_pending_window) {
    PipelineTestInstance pipeline(hook, {PREDICTED_TOKEN, PREDICTED_TOKEN, PREDICTED_TOKEN}, 4);
    hook->proposal = {6};
    pipeline.add_test_request(0, {1}, make_config(8));
    pipeline.add_test_request(1, {1}, make_config(8));
    pipeline.step();
    hook->lifecycle.clear();

    pipeline.step();

    // A 4-token budget runs request 0's window only, so request 1 keeps its pending window and gets no proposal.
    EXPECT_EQ(hook->lifecycle, Events({"before_forward", "step_result 0 2/0 2 0", "prepare 0"}));
}

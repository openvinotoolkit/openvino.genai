// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <exception>
#include <map>
#include <memory>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "continuous_batching/cache/cache_orchestrator.hpp"
#include "continuous_batching/pipeline_impl.hpp"
#include "continuous_batching/scheduler.hpp"
#include "continuous_batching/speculation_hook.hpp"
#include "helper.hpp"
#include "openvino/genai/continuous_batching_pipeline.hpp"
#include "openvino/genai/generation_config.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/runtime/core.hpp"
#include "scheduler_test_utils.hpp"
#include "sequence_group.hpp"
#include "utils.hpp"

using namespace ov::genai;

namespace {

constexpr size_t NUM_ASSISTANT_TOKENS = 2;
// Every logits row of the default test model is one-hot on this token.
constexpr int64_t PREDICTED_TOKEN = 7;
constexpr int64_t PADDING = -1;

GenerationConfig make_config(size_t max_new_tokens) {
    auto config = utils::get_greedy_config();
    config.max_new_tokens = max_new_tokens;
    config.num_assistant_tokens = NUM_ASSISTANT_TOKENS;
    return config;
}

TokenIds generated_ids(const SequenceGroup::Ptr& request) {
    return request->get_sequences().front()->get_generated_ids();
}

// One ordered log, so a single EXPECT_EQ checks call order, arguments and the reported window together.
class FakeSpeculationHook : public ISpeculationHook {
public:
    void on_validated(const SequenceGroup::Ptr& request, const SamplerOutput::ValidatedWindow& window) override {
        events.push_back("validated " + std::to_string(request->get_request_id()) + " " +
                         std::to_string(window.num_candidates) + "/" + std::to_string(window.num_accepted));
    }

    std::vector<int64_t> propose_candidates(const SequenceGroup::Ptr& request,
                                            const Sequence::Ptr&,
                                            size_t max_candidates) override {
        output_visible_at_propose = request->get_generation_stream()->can_read();
        events.push_back("propose " + std::to_string(request->get_request_id()) + " " +
                         std::to_string(max_candidates));
        if (failure) {
            std::rethrow_exception(failure);
        }
        return proposal;
    }

    std::vector<int64_t> proposal;
    std::exception_ptr failure;
    bool output_visible_at_propose = false;
    std::vector<std::string> events;
};

using Events = std::vector<std::string>;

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

class TestSpeculationHook : public testing::Test, public ContinuousBatchingPipeline {
protected:
    // No scheduler or model runner: installing a hook must need neither.
    class BareInstance : public ContinuousBatchingPipeline::ContinuousBatchingImpl {
    public:
        explicit BareInstance(bool validation_mode) {
            m_is_validation_mode_enabled = validation_mode;
        }
    };

    class PipelineTestInstance : public ContinuousBatchingPipeline::ContinuousBatchingImpl {
    public:
        // The model ignores its inputs; a forward of n tokens reads n consecutive one-hot rows of predicted_tokens.
        explicit PipelineTestInstance(const std::shared_ptr<ISpeculationHook>& hook,
                                      const std::vector<int64_t>& predicted_tokens = {PREDICTED_TOKEN,
                                                                                      PREDICTED_TOKEN,
                                                                                      PREDICTED_TOKEN},
                                      size_t max_num_batched_tokens = 8) {
            SchedulerConfig scheduler_config;
            scheduler_config.num_kv_blocks = 8;
            scheduler_config.max_num_batched_tokens = max_num_batched_tokens;
            scheduler_config.max_num_seqs = 4;
            m_scheduler = std::make_shared<ContinuousBatchingScheduler>(init_cache_orchestrator(scheduler_config, 4, 1),
                                                                        scheduler_config);
            m_sampler = std::make_shared<Sampler>();
            m_is_validation_mode_enabled = true;
            set_speculation_hook(hook);

            ov::ParameterVector parameters;
            const auto add_input = [&parameters](const std::string& name,
                                                 const ov::element::Type& type,
                                                 const ov::PartialShape& shape) {
                auto parameter = std::make_shared<ov::op::v0::Parameter>(type, shape);
                parameter->output(0).get_tensor().set_names({name});
                parameters.push_back(parameter);
            };
            add_input("input_ids", ov::element::i64, ov::PartialShape::dynamic(1));
            add_input("position_ids", ov::element::i64, ov::PartialShape::dynamic(1));
            add_input("past_lens", ov::element::i32, ov::PartialShape::dynamic(1));
            add_input("subsequence_begins", ov::element::i32, ov::PartialShape::dynamic(1));
            add_input("block_indices", ov::element::i32, ov::PartialShape::dynamic(1));
            add_input("block_indices_begins", ov::element::i32, ov::PartialShape::dynamic(1));
            add_input("max_context_len", ov::element::i32, ov::PartialShape{});

            const size_t vocab_size = 8;
            std::vector<float> rows(predicted_tokens.size() * vocab_size, 0.0f);
            for (size_t row = 0; row < predicted_tokens.size(); ++row) {
                rows[row * vocab_size + static_cast<size_t>(predicted_tokens[row])] = 1.0f;
            }
            const auto logits = ov::op::v0::Constant::create(ov::element::f32,
                                                             ov::Shape{predicted_tokens.size(), 1, vocab_size},
                                                             rows);
            logits->output(0).get_tensor().set_names({"logits"});
            const auto model = std::make_shared<ov::Model>(ov::OutputVector{logits}, parameters);
            ov::InferRequest request = ov::Core().compile_model(model, "CPU").create_infer_request();
            m_model_runner = std::make_shared<ModelRunner>(request, 4, 1);
        }

        ~PipelineTestInstance() override {
            drop_requests();
        }

        SequenceGroup::Ptr add_test_request(uint64_t request_id,
                                            const std::vector<int64_t>& prompt,
                                            const GenerationConfig& config) {
            ov::Tensor input_ids(ov::element::i64, ov::Shape{prompt.size()});
            std::copy(prompt.begin(), prompt.end(), input_ids.data<int64_t>());
            const auto request = std::make_shared<SequenceGroup>(request_id, input_ids, config);
            m_requests.push_back(request);
            // A dropped handle stops its request, so every handle stays alive with the instance.
            m_handles.emplace(request_id,
                              std::make_shared<GenerationHandleImpl>(request->get_generation_stream(), config));
            return request;
        }

        GenerationHandle& handle(uint64_t request_id) {
            return m_handles.at(request_id);
        }

    private:
        std::map<uint64_t, GenerationHandle> m_handles;
    };

    const std::shared_ptr<FakeSpeculationHook> hook = std::make_shared<FakeSpeculationHook>();
};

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

INSTANTIATE_TEST_SUITE_P(StopOrCancel,
                         TestSpeculationHookStoppedRequest,
                         testing::Values(HandleEnd::STOP, HandleEnd::CANCEL),
                         [](const testing::TestParamInfo<HandleEnd>& info) {
                             return info.param == HandleEnd::STOP ? "stop" : "cancel";
                         });

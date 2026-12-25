// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <exception>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "continuous_batching/scheduler.hpp"
#include "helper.hpp"
#include "logger.hpp"
#include "openvino/core/except.hpp"
#include "scheduler_test_utils.hpp"
#include "sequence_group.hpp"
#include "speculative_decoding/continuous_batching/draft_pipeline_hook.hpp"
#include "utils.hpp"

using namespace ov::genai;

namespace {

const TokenIds PROMPT = {1, 2, 3};
// The main model's first token.
constexpr int64_t MAIN_TOKEN = 7;
// Log-prob of every main token.
constexpr float MAIN_LOG_PROB = -0.1f;
// The request the stand-in forward drafts DRAFT_TOKENS for.
constexpr uint64_t DRAFTED_REQUEST_ID = 0;
const TokenIds DRAFT_TOKENS = {4, 5};
const LogProbs DRAFT_LOG_PROBS = {-0.5f, -0.25f};
// The duration the stand-in forward records for one draft step.
constexpr float STEP_DURATION_US = 10.f;
// "Request 0" is DRAFTED_REQUEST_ID, the request the ended-draft tests drive.
const std::string KV_CACHE_WARNING =
    "Request 0: the draft model ran out of KV cache; continuing without speculative decoding";

GenerationConfig make_config() {
    GenerationConfig config = utils::get_greedy_config();
    config.max_new_tokens = 16;
    config.num_assistant_tokens = 2;
    return config;
}

GenerationConfig make_tree_config() {
    GenerationConfig config = make_config();
    config.tree_depth = 1;
    config.branching_factor = 2;
    return config;
}

std::shared_ptr<const TreeMetaData> make_tree() {
    TreeMetaData tree;
    tree.tree_mask = {{1, 0, 0}, {1, 1, 0}, {1, 0, 1}};
    tree.retrieve_indices = {{0, 1}, {0, 2}};
    tree.tree_position_ids = {0, 1, 1};
    return std::make_shared<const TreeMetaData>(std::move(tree));
}

std::vector<uint64_t> request_ids(const std::vector<SequenceGroup::Ptr>& requests) {
    std::vector<uint64_t> ids;
    for (const SequenceGroup::Ptr& request : requests) {
        ids.push_back(request->get_request_id());
    }
    return ids;
}

// What the stand-in forward appends to one draft request.
struct Drafted {
    TokenIds tokens;
    LogProbs log_probs;
    std::vector<DraftProposalPtr> proposals;
    std::shared_ptr<const TreeMetaData> tree;
};

struct ProposalCase {
    const char* name;
    size_t max_candidates;
    size_t count;
};

struct DraftStepCase {
    const char* name;
    bool drafts;
    std::vector<size_t> step_batch_sizes;
    std::vector<MicroSeconds> draft_durations;
};

struct EndedDraftCase {
    const char* name;
    GenerationStatus status;
    bool warns;
};

}  // namespace

class TestDraftPipelineHook : public testing::Test, public ov::genai::ContinuousBatchingPipeline {
protected:
    using DraftPipelineHook = ContinuousBatchingPipeline::DraftPipelineHook;

    // Scheduler and sampler only: finish_request() and update_request() need them; the forward is a stand-in.
    class DraftTestInstance : public ContinuousBatchingPipeline::ContinuousBatchingForSpeculativeDecodingImpl {
    public:
        DraftTestInstance() {
            // 8 blocks of 4 tokens fit the at most two short requests a test adds.
            SchedulerConfig scheduler_config;
            scheduler_config.num_kv_blocks = 8;
            scheduler_config.max_num_batched_tokens = 8;
            scheduler_config.max_num_seqs = 4;
            m_scheduler = std::make_shared<ContinuousBatchingScheduler>(init_cache_orchestrator(scheduler_config, 4, 1),
                                                                        scheduler_config);
            m_sampler = std::make_shared<Sampler>();
            // add_request() copies the default stop tokens, and the default eos -1 is not a valid one.
            m_generation_config.set_eos_token_id(0);
        }

        // Stands in for multistep(): appends to each unpaused request and records one step when it drafted any token.
        void forward(const std::map<uint64_t, Drafted>& drafted) {
            size_t num_drafted = 0;
            for (const SequenceGroup::Ptr& request : m_requests) {
                const auto found = drafted.find(request->get_request_id());
                if (request->is_waiting() || found == drafted.end()) {
                    continue;
                }
                const Drafted& draft = found->second;
                const Sequence::Ptr sequence = request->get_running_sequences().front();
                auto& logit_processor = m_sampler->get_logit_processor(request->get_request_id());
                for (size_t i = 0; i < draft.tokens.size(); ++i) {
                    sequence->append_token(draft.tokens[i], draft.log_probs[i]);
                    // A real draft sampler counts its tokens, which a later rollback takes back.
                    logit_processor.register_new_generated_token(draft.tokens[i]);
                    if (!draft.proposals.empty()) {
                        sequence->set_draft_proposal(sequence->get_generated_len() - 1, draft.proposals[i]);
                    }
                }
                if (draft.tree) {
                    sequence->set_tree_metadata(*draft.tree);
                }
                request->update_processed_tokens_num(request->get_prompt_len() + sequence->get_generated_len() - 1);
                num_drafted += draft.tokens.size();
            }
            if (num_drafted > 0) {
                // multistep() adds into the one inference duration slot the hook sizes on construction.
                OPENVINO_ASSERT(raw_perf_metrics.m_inference_durations.size() == 1,
                                "The draft inference durations have ",
                                raw_perf_metrics.m_inference_durations.size(),
                                " slots instead of 1");
                raw_perf_metrics.m_durations.emplace_back(STEP_DURATION_US);
                raw_perf_metrics.m_batch_sizes.push_back(num_drafted);
                raw_perf_metrics.m_inference_durations[0] += MicroSeconds(STEP_DURATION_US);
            }
        }

        const std::vector<SequenceGroup::Ptr>& requests() const {
            return m_requests;
        }
    };

    std::shared_ptr<DraftPipelineHook> make_hook(DraftPipelineHook::Callbacks callbacks) {
        return std::make_shared<DraftPipelineHook>(draft, std::move(callbacks), [this] {
            calls.push_back("forward");
            draft->forward(drafted);
        });
    }

    // Adds the draft copy through add_request(), registers it with hook and keeps it in handles.
    GenerationHandle add_draft(uint64_t request_id, const GenerationConfig& config = make_config()) {
        GenerationHandle handle = draft->add_request(request_id, i64_tensor(PROMPT, {PROMPT.size()}), config);
        hook->register_draft_request(request_id, handle);
        handles.insert_or_assign(request_id, handle);
        return handle;
    }

    // A main request with PROMPT and no tokens; the restored prefix is processed_tokens.
    static SequenceGroup::Ptr make_main(uint64_t request_id,
                                        size_t processed_tokens = 0,
                                        const GenerationConfig& config = make_config()) {
        const auto request = std::make_shared<SequenceGroup>(request_id, PROMPT, config);
        request->update_processed_tokens_num(processed_tokens);
        return request;
    }

    // Appends tokens as the committed output of a main step.
    static void generate(const SequenceGroup::Ptr& main, const TokenIds& tokens) {
        const Sequence::Ptr sequence = main->get_running_sequences().front();
        for (const int64_t token : tokens) {
            sequence->append_token(token, MAIN_LOG_PROB);
        }
        main->update_processed_tokens_num(main->get_prompt_len() + sequence->get_generated_len() - 1);
    }

    static SpeculationStepResult step_result(const SequenceGroup::Ptr& main,
                                             size_t candidates = 0,
                                             size_t accepted = 0) {
        SpeculationStepResult result;
        result.window = {candidates, accepted};
        result.num_processed_tokens = main->get_num_processed_tokens();
        for (const Sequence::Ptr& sequence : main->get_running_sequences()) {
            SpeculationSequenceResult sequence_result;
            sequence_result.sequence_id = sequence->get_grouped_id();
            result.sequences.push_back(sequence_result);
        }
        return result;
    }

    // The main model's first step for a request: afterwards the draft holds {MAIN_TOKEN}.
    SequenceGroup::Ptr start(uint64_t request_id, const GenerationConfig& config = make_config()) {
        add_draft(request_id, config);
        const SequenceGroup::Ptr main = make_main(request_id, 0, config);
        hook->on_request_added(main);
        generate(main, {MAIN_TOKEN});
        hook->on_step_result(main, step_result(main));
        return main;
    }

    // The main model's first step for a tree request, after which the draft has proposed DRAFT_TOKENS as a tree.
    SequenceGroup::Ptr start_tree_proposal() {
        drafted[DRAFTED_REQUEST_ID].tree = make_tree();
        drafted[DRAFTED_REQUEST_ID].proposals = {};
        const SequenceGroup::Ptr main = start(DRAFTED_REQUEST_ID, make_tree_config());
        hook->prepare_proposals({main});
        return main;
    }

    SequenceGroup::Ptr draft_request(uint64_t request_id) const {
        for (const SequenceGroup::Ptr& request : draft->requests()) {
            if (request->get_request_id() == request_id) {
                return request;
            }
        }
        OPENVINO_THROW("Request ", request_id, " is not running in the draft pipeline");
    }

    TokenIds draft_tokens(uint64_t request_id) const {
        return draft_request(request_id)->get_sequences().front()->get_generated_ids();
    }

    // Declared in this order so hook, which holds the stand-in that captures this, is destroyed first.
    std::shared_ptr<DraftTestInstance> draft = std::make_shared<DraftTestInstance>();
    // One proposal per draft token, each naming its token.
    const std::vector<DraftProposalPtr> draft_proposals = {
        std::make_shared<const DraftProposal>(DraftProposal{{DRAFT_TOKENS[0]}, {1.f}}),
        std::make_shared<const DraftProposal>(DraftProposal{{DRAFT_TOKENS[1]}, {1.f}})};
    std::map<uint64_t, Drafted> drafted = {
        {DRAFTED_REQUEST_ID, Drafted{DRAFT_TOKENS, DRAFT_LOG_PROBS, draft_proposals, nullptr}}};
    std::vector<std::string> calls;
    // The test's copies of the draft handles; the hook dropping its copy does not stop the request.
    std::map<uint64_t, GenerationHandle> handles;
    std::shared_ptr<DraftPipelineHook> hook = make_hook({});
};

TEST_F(TestDraftPipelineHook, pulls_only_the_added_draft_request_paused) {
    add_draft(0);
    add_draft(1);
    const SequenceGroup::Ptr main = make_main(0, 2);

    EXPECT_EQ(hook->on_request_added(main), 2u);

    EXPECT_EQ(request_ids(draft->requests()), std::vector<uint64_t>{0});
    EXPECT_TRUE(draft->requests()[0]->is_waiting());
    // Request 1 stays awaiting, so its own alignment can still restore it.
    EXPECT_EQ(request_ids(draft->get_awaiting_requests()), std::vector<uint64_t>{1});
}

TEST_F(TestDraftPipelineHook, request_without_draft_runs_on_main_alone) {
    DraftPipelineHook::Callbacks callbacks;
    callbacks.align_restored_prefix = [this](const SequenceGroup::Ptr&) {
        calls.push_back("align");
        return size_t{0};
    };
    hook = make_hook(std::move(callbacks));
    const SequenceGroup::Ptr main = make_main(5, 2);

    EXPECT_EQ(hook->on_request_added(main), 2u);
    generate(main, {MAIN_TOKEN});
    hook->on_step_result(main, step_result(main));
    hook->prepare_proposals({main});
    const SpeculationProposal proposal = hook->propose_candidates(main, main->get_running_sequences()[0], 2);

    EXPECT_EQ(calls, std::vector<std::string>{});
    EXPECT_EQ(proposal.tokens, TokenIds{});
    EXPECT_TRUE(draft->requests().empty());
}

TEST_F(TestDraftPipelineHook, on_request_added_without_awaiting_draft_fails) {
    const GenerationConfig config = make_config();
    const auto orphan = std::make_shared<SequenceGroup>(9, PROMPT, config);
    hook->register_draft_request(9, std::make_shared<GenerationHandleImpl>(orphan->get_generation_stream(), config));
    const SequenceGroup::Ptr main = make_main(9);

    EXPECT_THAT([&] { hook->on_request_added(main); },
                testing::ThrowsMessage<ov::Exception>(
                    testing::HasSubstr("Request 9 is not awaiting in the draft pipeline")));
}

TEST_F(TestDraftPipelineHook, register_twice_fails) {
    const GenerationHandle handle = add_draft(0);

    EXPECT_THAT([&] { hook->register_draft_request(0, handle); },
                testing::ThrowsMessage<ov::Exception>(testing::HasSubstr("Request 0 already has a draft request")));
}

TEST_F(TestDraftPipelineHook, discard_releases_draft_request) {
    add_draft(0);

    hook->discard_draft_request(0);

    EXPECT_TRUE(draft->get_awaiting_requests().empty());
    // generate() reuses request ids, so a discarded id must be free to register again.
    EXPECT_NO_THROW(add_draft(0));
}

TEST_F(TestDraftPipelineHook, step_result_syncs_draft_with_main_tokens) {
    start(DRAFTED_REQUEST_ID);

    EXPECT_EQ(draft_tokens(DRAFTED_REQUEST_ID), TokenIds{MAIN_TOKEN});
    EXPECT_FALSE(draft_request(DRAFTED_REQUEST_ID)->is_waiting());
}

TEST_F(TestDraftPipelineHook, step_result_after_window_drops_rejected_draft_tokens) {
    const SequenceGroup::Ptr main = start(DRAFTED_REQUEST_ID);
    hook->prepare_proposals({main});
    ASSERT_EQ(draft_tokens(DRAFTED_REQUEST_ID), (TokenIds{MAIN_TOKEN, DRAFT_TOKENS[0], DRAFT_TOKENS[1]}));

    // The main model accepted the first draft token, rejected the second and sampled 9 instead.
    generate(main, {DRAFT_TOKENS[0], 9});
    hook->on_step_result(main, step_result(main, 2, 1));

    EXPECT_EQ(draft_tokens(DRAFTED_REQUEST_ID), (TokenIds{MAIN_TOKEN, DRAFT_TOKENS[0], 9}));
}

class TestDraftPipelineHookProposals : public TestDraftPipelineHook,
                                       public testing::WithParamInterface<ProposalCase> {};

TEST_P(TestDraftPipelineHookProposals, serves_draft_tokens_beyond_generated_length) {
    const ProposalCase& p = GetParam();
    const SequenceGroup::Ptr main = start(DRAFTED_REQUEST_ID);
    hook->prepare_proposals({main});

    const SpeculationProposal proposal =
        hook->propose_candidates(main, main->get_running_sequences()[0], p.max_candidates);

    EXPECT_EQ(proposal.tokens, TokenIds(DRAFT_TOKENS.begin(), DRAFT_TOKENS.begin() + p.count));
    EXPECT_EQ(proposal.log_probs, LogProbs(DRAFT_LOG_PROBS.begin(), DRAFT_LOG_PROBS.begin() + p.count));
    EXPECT_EQ(proposal.draft_proposals,
              std::vector<DraftProposalPtr>(draft_proposals.begin(), draft_proposals.begin() + p.count));
    EXPECT_EQ(proposal.tree, nullptr);
    EXPECT_EQ(hook->get_metrics().get_draft_generated_len(DRAFTED_REQUEST_ID), p.count);
}

INSTANTIATE_TEST_SUITE_P(Cases,
                         TestDraftPipelineHookProposals,
                         testing::Values(ProposalCase{"fills_limit", 2, 2},
                                         ProposalCase{"cuts_to_limit", 1, 1},
                                         ProposalCase{"fewer_than_limit", 3, 2}),
                         [](const testing::TestParamInfo<ProposalCase>& info) {
                             return std::string(info.param.name);
                         });

TEST_F(TestDraftPipelineHook, proposal_empty_when_draft_not_ahead) {
    const SequenceGroup::Ptr main = start(DRAFTED_REQUEST_ID);
    drafted.clear();
    hook->prepare_proposals({main});

    const SpeculationProposal proposal = hook->propose_candidates(main, main->get_running_sequences()[0], 2);

    EXPECT_EQ(proposal.tokens, TokenIds{});
    EXPECT_EQ(proposal.log_probs, LogProbs{});
    EXPECT_TRUE(proposal.draft_proposals.empty());
    EXPECT_EQ(proposal.tree, nullptr);
}

TEST_F(TestDraftPipelineHook, tree_proposal_carries_draft_tree) {
    const SequenceGroup::Ptr main = start_tree_proposal();

    const SpeculationProposal proposal = hook->propose_candidates(main, main->get_running_sequences()[0], 2);

    EXPECT_EQ(proposal.tokens, DRAFT_TOKENS);
    EXPECT_EQ(proposal.log_probs, DRAFT_LOG_PROBS);
    ASSERT_NE(proposal.tree, nullptr);
    EXPECT_EQ(proposal.tree->tree_mask, make_tree()->tree_mask);
    EXPECT_EQ(proposal.tree->tree_position_ids, make_tree()->tree_position_ids);
    EXPECT_EQ(proposal.tree->retrieve_indices, make_tree()->retrieve_indices);
}

// Cutting a tree would leave its mask and positions wrong, so a tree beyond the limit is an error.
TEST_F(TestDraftPipelineHook, tree_proposal_beyond_limit_fails) {
    const SequenceGroup::Ptr main = start_tree_proposal();

    EXPECT_THAT([&] { hook->propose_candidates(main, main->get_running_sequences()[0], 1); },
                testing::ThrowsMessage<ov::Exception>(
                    testing::HasSubstr("of request 0 has 2 candidates, more than the limit of 1")));
}

class TestDraftPipelineHookDraftSteps : public TestDraftPipelineHook,
                                        public testing::WithParamInterface<DraftStepCase> {};

// A step counts only when the draft recorded one, and its batch size is the number of tokens served.
TEST_P(TestDraftPipelineHookDraftSteps, records_a_step_the_draft_recorded) {
    const DraftStepCase& p = GetParam();
    const SequenceGroup::Ptr main = start(DRAFTED_REQUEST_ID);
    if (!p.drafts) {
        drafted.clear();
    }

    hook->prepare_proposals({main});
    hook->propose_candidates(main, main->get_running_sequences()[0], 2);

    EXPECT_EQ(calls, std::vector<std::string>{"forward"});
    const SDPerModelsPerfMetrics metrics = hook->perf_metrics();
    EXPECT_EQ(metrics.draft_step_metrics.raw_metrics.m_batch_sizes, p.step_batch_sizes);
    EXPECT_EQ(metrics.draft_step_metrics.raw_metrics.m_durations.size(), p.step_batch_sizes.size());
    EXPECT_EQ(metrics.draft_model_metrics.raw_metrics.m_durations, p.draft_durations);
}

INSTANTIATE_TEST_SUITE_P(
    Cases,
    TestDraftPipelineHookDraftSteps,
    testing::Values(DraftStepCase{"new_step", true, {DRAFT_TOKENS.size()}, {MicroSeconds(STEP_DURATION_US)}},
                    DraftStepCase{"no_step", false, {}, {}}),
    [](const testing::TestParamInfo<DraftStepCase>& info) {
        return std::string(info.param.name);
    });

TEST_F(TestDraftPipelineHook, removal_finishes_draft_request) {
    const GenerationHandle handle = add_draft(0);
    hook->on_request_added(make_main(0));

    hook->on_request_removed(0, GenerationStatus::FINISHED);

    EXPECT_TRUE(draft->requests().empty());
    EXPECT_EQ(handle->get_status(), GenerationStatus::STOP);
    EXPECT_NO_THROW(add_draft(0));
}

TEST_F(TestDraftPipelineHook, pipeline_failure_fails_draft_pipeline) {
    const GenerationHandle running = add_draft(0);
    hook->on_request_added(make_main(0));
    const GenerationHandle awaiting = add_draft(1);

    hook->on_pipeline_failed(std::make_exception_ptr(std::runtime_error("main failed")));

    EXPECT_EQ(running->get_status(), GenerationStatus::FAILED);
    EXPECT_EQ(awaiting->get_status(), GenerationStatus::FAILED);
    EXPECT_THAT([&] { draft->has_non_finished_requests(); },
                testing::ThrowsMessage<std::runtime_error>(testing::HasSubstr("main failed")));
    EXPECT_NO_THROW(hook->register_draft_request(0, running));
}

class TestDraftPipelineHookEndedDraft : public TestDraftPipelineHook,
                                        public testing::WithParamInterface<EndedDraftCase> {
protected:
    void SetUp() override {
        Logger::get_instance().set_log_level(ov::log::Level::WARNING);
    }

    // Logger has no getter to save the old level, so restore NO as the LoggerTests fixture does.
    void TearDown() override {
        Logger::get_instance().set_log_level(ov::log::Level::NO);
    }
};

TEST_P(TestDraftPipelineHookEndedDraft, main_goes_on_without_the_draft) {
    const EndedDraftCase& p = GetParam();
    const SequenceGroup::Ptr main = start(DRAFTED_REQUEST_ID);
    draft->requests()[0]->set_generation_status(p.status);
    generate(main, {8});

    // GENAI_WARN writes warnings to stdout. EXPECT_NO_THROW keeps a throw from leaving the capture open.
    testing::internal::CaptureStdout();
    EXPECT_NO_THROW(hook->on_step_result(main, step_result(main)));
    const std::string log = testing::internal::GetCapturedStdout();
    hook->prepare_proposals({main});
    const SpeculationProposal proposal = hook->propose_candidates(main, main->get_running_sequences()[0], 2);

    EXPECT_TRUE(draft->requests().empty());
    EXPECT_EQ(calls, std::vector<std::string>{});
    EXPECT_EQ(proposal.tokens, TokenIds{});
    EXPECT_EQ(log.find(KV_CACHE_WARNING) != std::string::npos, p.warns) << log;
}

INSTANTIATE_TEST_SUITE_P(Cases,
                         TestDraftPipelineHookEndedDraft,
                         testing::Values(EndedDraftCase{"ignored", GenerationStatus::IGNORED, true},
                                         EndedDraftCase{"stop", GenerationStatus::STOP, false}),
                         [](const testing::TestParamInfo<EndedDraftCase>& info) {
                             return std::string(info.param.name);
                         });

TEST_F(TestDraftPipelineHook, main_finished_finishes_draft_request) {
    const SequenceGroup::Ptr main = start(DRAFTED_REQUEST_ID);
    main->get_sequences()[0]->set_status(SequenceStatus::FINISHED);

    hook->on_step_result(main, step_result(main));

    EXPECT_TRUE(draft->requests().empty());
    EXPECT_EQ(handles.at(DRAFTED_REQUEST_ID)->get_status(), GenerationStatus::STOP);
}

// Windows count for requests without a draft copy too; a step without a window adds no iteration.
TEST_F(TestDraftPipelineHook, window_sums_in_metrics) {
    const SequenceGroup::Ptr main_0 = make_main(0);
    const SequenceGroup::Ptr main_1 = make_main(1);

    hook->on_step_result(main_0, step_result(main_0, 2, 1));
    hook->on_step_result(main_0, step_result(main_0, 2, 2));
    hook->on_step_result(main_1, step_result(main_1, 3, 0));
    hook->on_step_result(main_1, step_result(main_1, 0, 0));

    const SDPerModelsPerfMetrics perf_metrics = hook->perf_metrics();
    EXPECT_EQ(perf_metrics.num_draft_tokens, 7u);
    EXPECT_EQ(perf_metrics.num_accepted_tokens, 3u);
    SpeculativeDecodingMetrics metrics = hook->get_metrics();
    EXPECT_EQ(metrics.get_avg_acceptance_rate(0), 75.f);
    EXPECT_EQ(metrics.get_avg_acceptance_rate(1), 0.f);
    EXPECT_EQ(metrics.get_iteration_number(1), 1u);
    EXPECT_EQ(metrics.get_draft_accepted_tokens_counter(0), 3u);
}

TEST_F(TestDraftPipelineHook, counts_only_sampler_output_across_recompute) {
    const auto main = make_main(0);
    generate(main, {MAIN_TOKEN});
    auto first = step_result(main);
    first.num_generated_tokens = 1;
    hook->on_step_result(main, first);
    EXPECT_EQ(hook->generated_tokens(), 1u);

    const auto sequence = main->get_running_sequences().front();
    for (const auto token : DRAFT_TOKENS) {
        sequence->append_token(token, MAIN_LOG_PROB);
    }
    main->set_num_validated_tokens(DRAFT_TOKENS.size());
    main->preempt_tokens(main->get_num_processed_tokens());
    main->schedule_tokens(main->get_prompt_len());
    ASSERT_FALSE(main->requires_sampling());
    main->finish_iteration_before_validation_window();

    hook->on_step_result(main, step_result(main));
    EXPECT_EQ(hook->generated_tokens(), 1u);

    sequence->remove_last_tokens(DRAFT_TOKENS.size());
    generate(main, {MAIN_TOKEN});
    auto rejected = step_result(main, DRAFT_TOKENS.size(), 0);
    rejected.num_generated_tokens = 1;
    hook->on_step_result(main, rejected);
    EXPECT_EQ(hook->generated_tokens(), 2u);
}

TEST_F(TestDraftPipelineHook, callbacks_run_at_their_points) {
    DraftPipelineHook::Callbacks callbacks;
    callbacks.align_restored_prefix = [this](const SequenceGroup::Ptr& request) {
        calls.push_back("align " + std::to_string(request->get_request_id()) + " awaiting " +
                        std::to_string(draft->get_awaiting_requests().size()));
        return size_t{1};
    };
    callbacks.after_draft_sync = [this](const SequenceGroup::Ptr& request, const SpeculationStepResult& result) {
        std::string tokens;
        for (const int64_t token : draft_tokens(request->get_request_id())) {
            tokens += (tokens.empty() ? "" : " ") + std::to_string(token);
        }
        calls.push_back("after_draft_sync " + std::to_string(request->get_request_id()) + " tokens " + tokens +
                        " window " + std::to_string(result.window.num_candidates));
    };
    callbacks.before_main_forward = [this] {
        calls.push_back("before_main_forward");
    };
    hook = make_hook(std::move(callbacks));
    add_draft(0);
    const SequenceGroup::Ptr main = make_main(0, 2);

    EXPECT_EQ(hook->on_request_added(main), 1u);
    generate(main, {MAIN_TOKEN});
    hook->on_step_result(main, step_result(main));
    hook->prepare_proposals({main});
    hook->before_forward();

    EXPECT_EQ(calls,
              (std::vector<std::string>{"align 0 awaiting 1",
                                        "after_draft_sync 0 tokens 7 window 0",
                                        "forward",
                                        "before_main_forward"}));
}

TEST_F(TestDraftPipelineHook, generated_sequences_share_the_step_rows) {
    const SequenceGroup::Ptr main = make_main(0);
    generate(main, {MAIN_TOKEN, 4});
    main->get_running_sequences().front()->set_draft_proposal(1, draft_proposals[0]);
    SpeculationStepResult result = step_result(main);
    result.sequences[0].hidden_states = ov::Tensor(ov::element::f32, ov::Shape{2, 1, 2});
    const std::vector<float> rows = {1.f, 2.f, 3.f, 4.f};
    std::copy(rows.begin(), rows.end(), result.sequences[0].hidden_states.data<float>());
    result.sequences[0].hidden_states_first_position = 3;

    const GeneratedSequences generated = detail::make_generated_sequences(main, result);

    const GeneratedSequence& sequence = generated.at(0);
    EXPECT_EQ(sequence.token_ids, (TokenIds{MAIN_TOKEN, 4}));
    EXPECT_EQ(sequence.log_probs, (LogProbs{MAIN_LOG_PROB, MAIN_LOG_PROB}));
    EXPECT_EQ(sequence.num_processed_tokens, 4u);
    // The step rows are already an owned copy, so they are shared rather than copied again.
    EXPECT_EQ(sequence.hidden_states.data(), result.sequences[0].hidden_states.data());
    EXPECT_EQ(sequence.hidden_states_first_position, 3u);
    EXPECT_EQ(sequence.tree_metadata, nullptr);
    EXPECT_EQ(sequence.draft_proposals, (std::vector<DraftProposalPtr>{nullptr, draft_proposals[0]}));
}

TEST_F(TestDraftPipelineHook, generated_sequences_for_unknown_sequence_fail) {
    const SequenceGroup::Ptr main = make_main(0);
    generate(main, {MAIN_TOKEN});
    SpeculationStepResult result = step_result(main);
    result.sequences[0].sequence_id = 99;

    EXPECT_THAT([&] { detail::make_generated_sequences(main, result); },
                testing::ThrowsMessage<ov::Exception>(testing::HasSubstr("names sequence 99, which is not running")));
}

// The draft updates take this empty tensor for a sequence without rows.
TEST_F(TestDraftPipelineHook, generated_sequences_without_rows_are_empty_f32) {
    const SequenceGroup::Ptr main = make_main(0);
    generate(main, {MAIN_TOKEN, 4});

    const GeneratedSequences generated = detail::make_generated_sequences(main, step_result(main));

    const GeneratedSequence& sequence = generated.at(0);
    EXPECT_EQ(sequence.hidden_states.get_element_type(), ov::element::f32);
    EXPECT_EQ(sequence.hidden_states.get_shape(), (ov::Shape{0, 1, 0}));
    EXPECT_EQ(sequence.hidden_states_first_position, 0u);
}

// The sequence keeps the indices of its last tree, so the snapshot must take the ones of this step.
TEST_F(TestDraftPipelineHook, tree_snapshot_takes_step_validated_indices) {
    const SequenceGroup::Ptr main = make_main(0, 0, make_tree_config());
    generate(main, {MAIN_TOKEN});
    TreeMetaData stale = *make_tree();
    stale.validated_indices = {1, 2};
    main->get_sequences()[0]->set_tree_metadata(stale);
    SpeculationStepResult result = step_result(main);
    result.sequences[0].validated_indices = {0, 2};

    const GeneratedSequences generated = detail::make_generated_sequences(main, result);

    const std::shared_ptr<const TreeMetaData>& tree = generated.at(0).tree_metadata;
    ASSERT_NE(tree, nullptr);
    EXPECT_EQ(tree->validated_indices, (std::vector<size_t>{0, 2}));
    EXPECT_EQ(tree->tree_mask, make_tree()->tree_mask);
    EXPECT_EQ(tree->tree_position_ids, make_tree()->tree_position_ids);
}

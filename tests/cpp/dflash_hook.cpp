// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <exception>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "continuous_batching/pipeline_impl.hpp"
#include "continuous_batching/scheduler.hpp"
#include "continuous_batching/speculation_hook.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/runtime/core.hpp"
#include "scheduler_test_utils.hpp"
#include "sequence_group.hpp"
#include "speculative_decoding/continuous_batching/dflash_draft_pipeline.hpp"
#include "speculative_decoding/continuous_batching/dflash_strategy.hpp"
#include "utils.hpp"

using namespace ov::genai;

namespace {

const std::vector<int64_t> PROMPT = {0, 1, 2, 3, 4, 5, 6, 7};
// Every logits row of the main model is one-hot on this token.
constexpr int64_t MAIN_TOKEN = 20;
constexpr int64_t MASK_TOKEN = 99;
constexpr size_t NUM_ASSISTANT_TOKENS = 3;
constexpr size_t HIDDEN_SIZE = 2;
constexpr size_t VOCAB_SIZE = 128;
// More rows than any test step schedules, because the runners slice the constant outputs unchecked.
constexpr size_t MODEL_ROWS = 16;
const std::vector<int64_t> CANDIDATES = {20, 21, 22};

GenerationConfig make_config(size_t num_assistant_tokens = NUM_ASSISTANT_TOKENS, size_t max_new_tokens = 100) {
    GenerationConfig config = utils::get_greedy_config();
    config.num_assistant_tokens = num_assistant_tokens;
    config.max_new_tokens = max_new_tokens;
    return config;
}

ov::Tensor prompt_tensor() {
    ov::Tensor input_ids(ov::element::i64, ov::Shape{1, PROMPT.size()});
    std::copy(PROMPT.begin(), PROMPT.end(), input_ids.data<int64_t>());
    return input_ids;
}

// Rows [rows, 1, HIDDEN_SIZE] whose values count up from first.
ov::Tensor make_hidden_rows(size_t rows, float first) {
    ov::Tensor tensor(ov::element::f32, {rows, 1, HIDDEN_SIZE});
    std::iota(tensor.data<float>(), tensor.data<float>() + tensor.get_size(), first);
    return tensor;
}

SchedulerConfig make_scheduler_config(bool prefix_caching) {
    SchedulerConfig config;
    config.num_kv_blocks = 16;
    config.max_num_batched_tokens = 64;
    config.max_num_seqs = 4;
    config.enable_prefix_caching = prefix_caching;
    return config;
}

ov::ParameterVector make_paged_inputs() {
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
    return parameters;
}

std::shared_ptr<ov::op::v0::Constant> make_one_hot_logits(const std::vector<int64_t>& tokens) {
    std::vector<float> rows(tokens.size() * VOCAB_SIZE, 0.0f);
    for (size_t row = 0; row < tokens.size(); ++row) {
        rows[row * VOCAB_SIZE + static_cast<size_t>(tokens[row])] = 1.0f;
    }
    auto logits = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{tokens.size(), 1, VOCAB_SIZE}, rows);
    logits->output(0).get_tensor().set_names({"logits"});
    return logits;
}

// The target exposes the requested layers as last_hidden_state, which the speculation hook needs.
ov::InferRequest compile_main() {
    std::vector<float> rows(MODEL_ROWS * HIDDEN_SIZE);
    std::iota(rows.begin(), rows.end(), 0.0f);
    auto hidden = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{MODEL_ROWS, 1, HIDDEN_SIZE}, rows);
    hidden->output(0).get_tensor().set_names({"last_hidden_state"});
    const auto model =
        std::make_shared<ov::Model>(ov::OutputVector{make_one_hot_logits(std::vector<int64_t>(MODEL_ROWS, MAIN_TOKEN)),
                                                     hidden},
                                    make_paged_inputs());
    return ov::Core().compile_model(model, "CPU").create_infer_request();
}

// A DFlash draft whose gathered candidate row r is one-hot on candidates[r].
ov::InferRequest compile_draft(const std::vector<int64_t>& candidates) {
    ov::ParameterVector parameters = make_paged_inputs();
    const auto add_input = [&parameters](const std::string& name,
                                         const ov::element::Type& type,
                                         const ov::PartialShape& shape) {
        auto parameter = std::make_shared<ov::op::v0::Parameter>(type, shape);
        parameter->output(0).get_tensor().set_names({name});
        parameters.push_back(parameter);
    };
    add_input("token_type_ids", ov::element::i64, ov::PartialShape{-1, 1});
    add_input("hidden_states", ov::element::f32, ov::PartialShape{-1, 1, static_cast<int64_t>(HIDDEN_SIZE)});
    add_input("sampled_tokens_indices", ov::element::i64, ov::PartialShape{-1});
    const auto model = std::make_shared<ov::Model>(ov::OutputVector{make_one_hot_logits(candidates)}, parameters);
    return ov::Core().compile_model(model, "CPU").create_infer_request();
}

}  // namespace

class TestDFlashHook : public testing::Test, public ov::genai::ContinuousBatchingPipeline {
protected:
    using DraftPipelineHook = ContinuousBatchingPipeline::DraftPipelineHook;

    // A core main in validation mode; the strategy installs the hook.
    class MainInstance : public ContinuousBatchingPipeline::ContinuousBatchingImpl {
    public:
        explicit MainInstance(bool prefix_caching) {
            const SchedulerConfig config = make_scheduler_config(prefix_caching);
            m_scheduler = std::make_shared<ContinuousBatchingScheduler>(init_cache_orchestrator(config, 4, 1), config);
            m_sampler = std::make_shared<Sampler>();
            m_is_validation_mode_enabled = true;
            // add_request() copies the default stop tokens, and the default eos -1 is not a valid one.
            m_generation_config.set_eos_token_id(0);
            m_model_runner = std::make_shared<ModelRunner>(compile_main(), 4, 1);
        }

        void fail(std::exception_ptr error) {
            _fail_pipeline(std::move(error));
        }
    };

    class DraftInstance : public ContinuousBatchingPipeline::ContinuousBatchingForDFlashDecodingImpl {
    public:
        DraftInstance(bool prefix_caching, const std::vector<int64_t>& candidates) {
            const SchedulerConfig config = make_scheduler_config(prefix_caching);
            m_scheduler = std::make_shared<ContinuousBatchingScheduler>(init_cache_orchestrator(config, 4, 1),
                                                                        config,
                                                                        true,
                                                                        1,
                                                                        false);
            m_sampler = std::make_shared<Sampler>();
            m_sampler->set_collect_draft_proposals(true);
            m_generation_config.set_eos_token_id(0);
            m_model_runner = std::make_shared<ModelRunner>(compile_draft(candidates), 4, 1);
            dflash_mode_enabled = true;
            enable_dflash_draft(MASK_TOKEN, 1, nullptr);
        }

        void step() override {
            if (skip_forward) {
                // As a step that scheduled nothing.
                m_pipeline_metrics.scheduled_requests = 0;
                return;
            }
            ContinuousBatchingForDFlashDecodingImpl::step();
        }

        // The hidden-state rows the last draft forward ran.
        std::vector<float> forwarded_rows() {
            const ov::Tensor rows = m_model_runner->get_infer_request().get_tensor("hidden_states");
            return {rows.data<const float>(), rows.data<const float>() + rows.get_size()};
        }

        SequenceGroup::Ptr running(uint64_t request_id) const {
            const auto found = std::find_if(m_requests.begin(), m_requests.end(), [&](const SequenceGroup::Ptr& r) {
                return r->get_request_id() == request_id;
            });
            return found == m_requests.end() ? nullptr : *found;
        }

        bool skip_forward = false;
    };

    class Strategy : public ContinuousBatchingPipeline::DFlashDecodingImpl {
    public:
        Strategy(std::shared_ptr<MainInstance> main,
                 std::shared_ptr<DraftInstance> draft,
                 ModelInputType input_type,
                 bool target_has_linear_attention)
            : DFlashDecodingImpl(std::move(main), std::move(draft)) {
            m_model_input_type = input_type;
            m_target_has_linear_attention = target_has_linear_attention;
        }

        DraftPipelineHook& hook() {
            return *m_draft_hook;
        }

        bool has_draft(uint64_t request_id) {
            return m_draft_hook->has_draft_request(request_id);
        }
    };

    void SetUp() override {
        build();
    }

    void build(bool prefix_caching = false,
               const std::vector<int64_t>& candidates = CANDIDATES,
               ModelInputType input_type = ModelInputType::TOKENS,
               bool target_has_linear_attention = false) {
        main = std::make_shared<MainInstance>(prefix_caching);
        draft = std::make_shared<DraftInstance>(prefix_caching, candidates);
        strategy = std::make_shared<Strategy>(main, draft, input_type, target_has_linear_attention);
    }

    GenerationHandle add(uint64_t request_id, const GenerationConfig& config = make_config()) {
        return strategy->add_request(request_id, prompt_tensor(), config);
    }

    // A main request of PROMPT built by the test; the hook is driven directly, so the strategy's main copy never steps.
    static SequenceGroup::Ptr main_request(uint64_t request_id, const GenerationConfig& config = make_config()) {
        ov::Tensor input_ids(ov::element::i64, ov::Shape{PROMPT.size()});
        std::copy(PROMPT.begin(), PROMPT.end(), input_ids.data<int64_t>());
        return std::make_shared<SequenceGroup>(request_id, input_ids, config);
    }

    static Sequence::Ptr sequence(const SequenceGroup::Ptr& request) {
        return request->get_running_sequences().front();
    }

    static SpeculationStepResult step_result(const SequenceGroup::Ptr& request,
                                             size_t num_processed_tokens,
                                             const ov::Tensor& rows,
                                             size_t first_position) {
        SpeculationStepResult result;
        result.num_processed_tokens = num_processed_tokens;
        SpeculationSequenceResult sequence_result;
        sequence_result.sequence_id = sequence(request)->get_grouped_id();
        sequence_result.hidden_states = rows;
        sequence_result.hidden_states_first_position = first_position;
        result.sequences.push_back(std::move(sequence_result));
        return result;
    }

    // Adds the request, pairs it with its draft copy and hands the prompt step to the draft: main processed the 8
    // prompt rows and sampled MAIN_TOKEN.
    SequenceGroup::Ptr start_request(uint64_t request_id = 0) {
        add(request_id);
        SequenceGroup::Ptr request = main_request(request_id);
        EXPECT_EQ(strategy->hook().on_request_added(request), 0u);
        sequence(request)->append_token(MAIN_TOKEN, 0.0f);
        {
            // The result and its rows die here; the draft must keep what it reads later.
            const SpeculationStepResult result = step_result(request, PROMPT.size(), make_hidden_rows(8, 0.0f), 0);
            strategy->hook().on_step_result(request, result);
        }
        return request;
    }

    // Drops the first draft window, then hands the draft a step whose single row no longer reaches the draft's
    // committed rows, so the draft request stops.
    void stop_draft_of(const SequenceGroup::Ptr& request) {
        draft->skip_forward = true;
        strategy->hook().prepare_proposals({request});
        EXPECT_TRUE(strategy->hook().propose_candidates(request, sequence(request), 3).tokens.empty());
        sequence(request)->append_token(17, 0.0f);
        strategy->hook().on_step_result(request, step_result(request, 9, make_hidden_rows(1, 50.0f), 8));
    }

    std::shared_ptr<MainInstance> main;
    std::shared_ptr<DraftInstance> draft;
    std::shared_ptr<Strategy> strategy;
};

TEST_F(TestDFlashHook, needs_hidden_states) {
    EXPECT_TRUE(strategy->hook().needs_hidden_states());
}

TEST_F(TestDFlashHook, added_request_moves_the_draft_copy_to_running) {
    add(0);
    ASSERT_TRUE(draft->find_awaiting_request(0));

    EXPECT_EQ(strategy->hook().on_request_added(main_request(0)), 0u);

    EXPECT_FALSE(draft->find_awaiting_request(0));
    EXPECT_TRUE(draft->running(0));
}

TEST_F(TestDFlashHook, prompt_rows_reach_the_draft_window) {
    const SequenceGroup::Ptr request = start_request();

    strategy->hook().prepare_proposals({request});

    // The window ran the 8 prompt rows, then the block.
    const std::vector<float> forwarded = draft->forwarded_rows();
    ASSERT_GE(forwarded.size(), 8 * HIDDEN_SIZE);
    std::vector<float> expected(8 * HIDDEN_SIZE);
    std::iota(expected.begin(), expected.end(), 0.0f);
    EXPECT_EQ(std::vector<float>(forwarded.begin(), forwarded.begin() + expected.size()), expected);

    EXPECT_EQ(strategy->hook().propose_candidates(request, sequence(request), 2).tokens,
              (std::vector<int64_t>{20, 21}));
    const SpeculationProposal proposal = strategy->hook().propose_candidates(request, sequence(request), 3);
    EXPECT_EQ(proposal.tokens, CANDIDATES);
    EXPECT_EQ(proposal.log_probs.size(), CANDIDATES.size());

    // Frees the draft KV blocks the window allocated.
    strategy->hook().on_request_removed(0, GenerationStatus::FINISHED);
    EXPECT_FALSE(strategy->has_draft(0));
}

TEST_F(TestDFlashHook, missed_window_gives_an_empty_proposal) {
    const SequenceGroup::Ptr request = start_request();
    stop_draft_of(request);

    // The row of the seed alone cannot rebuild the dropped prompt rows.
    ASSERT_TRUE(draft->running(0));
    EXPECT_EQ(draft->running(0)->get_generation_stream()->get_status(), GenerationStatus::STOP);
    strategy->hook().prepare_proposals({request});
    EXPECT_TRUE(strategy->hook().propose_candidates(request, sequence(request), 3).tokens.empty());
    EXPECT_TRUE(strategy->has_draft(0));
}

TEST_F(TestDFlashHook, stopped_draft_is_released_on_the_next_step_result) {
    const SequenceGroup::Ptr request = start_request();
    stop_draft_of(request);
    // Request 1 has a window, so the real draft step runs while the stopped request is in the draft batch.
    const SequenceGroup::Ptr drafting = start_request(1);
    draft->skip_forward = false;
    strategy->hook().prepare_proposals({request, drafting});
    EXPECT_TRUE(strategy->hook().propose_candidates(request, sequence(request), 3).tokens.empty());
    EXPECT_EQ(strategy->hook().propose_candidates(drafting, sequence(drafting), 3).tokens, CANDIDATES);

    sequence(request)->append_token(18, 0.0f);
    strategy->hook().on_step_result(request, step_result(request, 10, make_hidden_rows(1, 52.0f), 9));

    EXPECT_FALSE(strategy->has_draft(0));
    EXPECT_FALSE(draft->running(0));
    EXPECT_TRUE(strategy->has_draft(1));
    strategy->hook().prepare_proposals({request});
    EXPECT_TRUE(strategy->hook().propose_candidates(request, sequence(request), 3).tokens.empty());
    strategy->hook().on_request_removed(1, GenerationStatus::FINISHED);
}

struct PrefixAlignmentCase {
    const char* name;
    bool prefix_caching;
    size_t main_prefix;
    size_t expected_prefix;
    // A finished request of PROMPT has left its prompt blocks in the draft cache.
    bool warm_draft_cache = false;
};

class TestDFlashHookPrefixAlignment : public TestDFlashHook,
                                      public testing::WithParamInterface<PrefixAlignmentCase> {};

TEST_P(TestDFlashHookPrefixAlignment, main_rewinds_to_the_draft_prefix) {
    const PrefixAlignmentCase& test_case = GetParam();
    build(test_case.prefix_caching);
    if (test_case.warm_draft_cache) {
        const std::vector<EncodedGenerationResult> warmup =
            strategy->generate({prompt_tensor()}, {make_config(NUM_ASSISTANT_TOKENS, 5)}, std::monostate{});
        ASSERT_EQ(warmup.size(), 1u);
        ASSERT_EQ(warmup[0].m_status, GenerationStatus::FINISHED);
    }
    add(0);
    const SequenceGroup::Ptr request = main_request(0);
    // As the main restore of a prefix-cache hit.
    request->update_processed_tokens_num(test_case.main_prefix);
    request->set_num_prefix_cache_hit_tokens(test_case.main_prefix);

    EXPECT_EQ(strategy->hook().on_request_added(request), test_case.expected_prefix);

    EXPECT_EQ(request->get_num_prefix_cache_hit_tokens(), test_case.expected_prefix);
    ASSERT_TRUE(draft->running(0));
    EXPECT_EQ(draft->running(0)->get_num_processed_tokens(), test_case.prefix_caching ? test_case.expected_prefix : 0);
    // Frees the restored blocks of both copies.
    strategy->hook().on_request_removed(0, GenerationStatus::FINISHED);
    main->discard_awaiting_request(0);
}

INSTANTIATE_TEST_SUITE_P(PrefixAlignment,
                         TestDFlashHookPrefixAlignment,
                         testing::Values(PrefixAlignmentCase{"caching_off", false, 4, 4},
                                         // The draft cache is cold, so the main gives up its 4 restored tokens.
                                         PrefixAlignmentCase{"cold_draft_cache", true, 4, 0},
                                         // The draft holds the same prefix, so neither side gives anything up.
                                         PrefixAlignmentCase{"warm_draft_cache", true, 4, 4, true},
                                         PrefixAlignmentCase{"warm_draft_cache_cold_main", true, 0, 0, true}),
                         [](const testing::TestParamInfo<PrefixAlignmentCase>& info) {
                             return std::string(info.param.name);
                         });

TEST_F(TestDFlashHook, mixed_batch_drafts_only_drafting_requests) {
    add(0, make_config(0));
    GenerationConfig echo_only = make_config(NUM_ASSISTANT_TOKENS, 0);
    echo_only.echo = true;
    add(1, echo_only);
    add(2);
    GenerationConfig default_tokens = make_config();
    default_tokens.num_assistant_tokens.reset();
    add(3, default_tokens);

    EXPECT_FALSE(strategy->has_draft(0));
    EXPECT_FALSE(strategy->has_draft(1));
    EXPECT_TRUE(strategy->has_draft(2));
    EXPECT_TRUE(strategy->has_draft(3));
    EXPECT_FALSE(draft->find_awaiting_request(0));
    EXPECT_FALSE(draft->find_awaiting_request(1));
    const std::vector<SequenceGroup::Ptr> awaiting = main->get_awaiting_requests();
    ASSERT_EQ(awaiting.size(), 4u);
    EXPECT_EQ(awaiting[0]->get_sampling_parameters().num_assistant_tokens, 0u);
    // An unset count gets the default; an explicit 0 stays.
    EXPECT_EQ(awaiting[3]->get_sampling_parameters().num_assistant_tokens, 5u);
}

TEST_F(TestDFlashHook, duplicate_request_id_is_rejected) {
    add(0);

    EXPECT_THAT([this] { add(0); },
                testing::ThrowsMessage<ov::Exception>(testing::HasSubstr("Request 0 already has a draft request")));
    EXPECT_EQ(main->get_awaiting_requests().size(), 1u);
}

TEST_F(TestDFlashHook, failed_main_add_discards_the_draft_copy) {
    main->fail(std::make_exception_ptr(std::runtime_error("main failed")));

    EXPECT_ANY_THROW(add(0));

    EXPECT_FALSE(strategy->has_draft(0));
    EXPECT_FALSE(draft->find_awaiting_request(0));
}

TEST_F(TestDFlashHook, rejects_multinomial_on_a_linear_attention_target_with_prefix_caching) {
    build(true, CANDIDATES, ModelInputType::TOKENS, true);
    GenerationConfig config = make_config();
    config.do_sample = true;

    EXPECT_THAT([&] { add(0, config); },
                testing::ThrowsMessage<ov::Exception>(
                    testing::HasSubstr("supports greedy decoding only when prefix caching is enabled")));
    EXPECT_TRUE(main->get_awaiting_requests().empty());
    EXPECT_TRUE(draft->get_awaiting_requests().empty());

    // Without a draft copy the target samples alone.
    config.num_assistant_tokens = 0;
    EXPECT_NO_THROW(add(0, config));
}

TEST_F(TestDFlashHook, vlm_prefix_caching_requires_prompt_ids) {
    build(true, CANDIDATES, ModelInputType::EMBEDDINGS);
    ov::Tensor embeddings(ov::element::f32, ov::Shape{1, 2, HIDDEN_SIZE});
    std::fill_n(embeddings.data<float>(), embeddings.get_size(), 0.0f);

    EXPECT_THAT([&] { strategy->add_request(0, embeddings, make_config()); },
                testing::ThrowsMessage<ov::Exception>(testing::HasSubstr("requires built-in prompt preparation")));
    EXPECT_TRUE(main->get_awaiting_requests().empty());
    EXPECT_TRUE(draft->get_awaiting_requests().empty());
}

TEST_F(TestDFlashHook, generate_keeps_the_target_tokens) {
    build(false, {MAIN_TOKEN, MAIN_TOKEN, MAIN_TOKEN});
    const std::vector<ov::Tensor> input_ids{prompt_tensor()};
    const std::vector<GenerationConfig> configs{make_config(NUM_ASSISTANT_TOKENS, 5)};

    const std::vector<EncodedGenerationResult> results = strategy->generate(input_ids, configs, std::monostate{});

    ASSERT_EQ(results.size(), 1u);
    EXPECT_EQ(results[0].m_generation_ids, std::vector<std::vector<int64_t>>{std::vector<int64_t>(5, MAIN_TOKEN)});
    EXPECT_EQ(results[0].m_status, GenerationStatus::FINISHED);
    const auto metrics = std::dynamic_pointer_cast<SDPerModelsPerfMetrics>(results[0].extended_perf_metrics);
    ASSERT_TRUE(metrics);
    // One window after the first token: 3 candidates, all accepted, then the bonus token ends the request.
    EXPECT_EQ(metrics->num_draft_tokens, 3u);
    EXPECT_EQ(metrics->num_accepted_tokens, 3u);
    // The draft forward ran the 8 prompt rows and the 4 block rows, and sampled the 3 candidates.
    EXPECT_EQ(metrics->draft_model_metrics.raw_metrics.m_batch_sizes, std::vector<size_t>{12});
    EXPECT_EQ(metrics->draft_sampling_metrics.raw_metrics.m_batch_sizes, std::vector<size_t>{3});
    EXPECT_TRUE(metrics->draft_markov_head_metrics.raw_metrics.m_batch_sizes.empty());
    EXPECT_EQ(metrics->draft_step_metrics.raw_metrics.m_batch_sizes, std::vector<size_t>{3});
}

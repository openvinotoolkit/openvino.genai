// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "continuous_batching/pipeline_impl.hpp"
#include "continuous_batching/scheduler.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/runtime/core.hpp"
#include "scheduler_test_utils.hpp"
#include "sequence_group.hpp"
#include "speculative_decoding/continuous_batching/eagle3_draft_pipeline.hpp"
#include "speculative_decoding/continuous_batching/eagle3_strategy.hpp"
#include "utils.hpp"

using namespace ov::genai;

namespace {

const std::vector<int64_t> PROMPT = {1, 2, 3, 4};
// Every logits row of the main model is one-hot on this token.
constexpr int64_t MAIN_TOKEN = 7;
// A draft token the main model never accepts.
constexpr int64_t OTHER_TOKEN = 6;
constexpr size_t MAX_NEW_TOKENS = 5;
constexpr size_t NUM_ASSISTANT_TOKENS = 2;
constexpr size_t HIDDEN_SIZE = 2;
// One logits and hidden row per batched token; the sampler and the row slicing read them unchecked.
constexpr size_t NUM_ROWS = 8;
constexpr size_t VOCAB_SIZE = 8;
constexpr size_t MAX_STEPS = 50;

// (request id, num_candidates, num_accepted) of one validated window.
struct Window {
    uint64_t request_id;
    size_t num_candidates;
    size_t num_accepted;
    bool operator==(const Window& other) const {
        return request_id == other.request_id && num_candidates == other.num_candidates &&
               num_accepted == other.num_accepted;
    }
};

GenerationConfig make_config(size_t num_assistant_tokens = NUM_ASSISTANT_TOKENS,
                             size_t max_new_tokens = MAX_NEW_TOKENS) {
    GenerationConfig config = utils::get_greedy_config();
    config.num_assistant_tokens = num_assistant_tokens;
    config.max_new_tokens = max_new_tokens;
    return config;
}

ov::Tensor tokens_tensor(const std::vector<int64_t>& tokens) {
    ov::Tensor input_ids(ov::element::i64, ov::Shape{tokens.size()});
    std::copy(tokens.begin(), tokens.end(), input_ids.data<int64_t>());
    return input_ids;
}

SchedulerConfig make_scheduler_config() {
    SchedulerConfig config;
    config.num_kv_blocks = 8;
    config.max_num_batched_tokens = 8;
    config.max_num_seqs = 4;
    return config;
}

ov::ParameterVector paged_attention_inputs() {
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

std::shared_ptr<ov::Node> one_hot_logits(int64_t token) {
    std::vector<float> rows(NUM_ROWS * VOCAB_SIZE, 0.0f);
    for (size_t row = 0; row < NUM_ROWS; ++row) {
        rows[row * VOCAB_SIZE + static_cast<size_t>(token)] = 1.0f;
    }
    auto logits = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{NUM_ROWS, 1, VOCAB_SIZE}, rows);
    logits->output(0).get_tensor().set_names({"logits"});
    return logits;
}

// The main ignores its inputs. Hidden row r holds r + 1, so a row the draft imports names its window position.
ov::InferRequest compile_main_model() {
    std::vector<float> hidden(NUM_ROWS * HIDDEN_SIZE);
    for (size_t row = 0; row < NUM_ROWS; ++row) {
        std::fill_n(hidden.begin() + row * HIDDEN_SIZE, HIDDEN_SIZE, static_cast<float>(row + 1));
    }
    const auto hidden_states =
        ov::op::v0::Constant::create(ov::element::f32, ov::Shape{NUM_ROWS, 1, HIDDEN_SIZE}, hidden);
    hidden_states->output(0).get_tensor().set_names({"last_hidden_state"});
    const auto model =
        std::make_shared<ov::Model>(ov::OutputVector{one_hot_logits(MAIN_TOKEN), hidden_states}, paged_attention_inputs());
    return ov::Core().compile_model(model, "CPU").create_infer_request();
}

// The draft passes its hidden_states input through, so its own later rows keep the imported values.
ov::InferRequest compile_draft_model(int64_t token) {
    ov::ParameterVector parameters = paged_attention_inputs();
    auto hidden_input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32,
                                                                ov::PartialShape{-1, 1, static_cast<int64_t>(HIDDEN_SIZE)});
    hidden_input->output(0).get_tensor().set_names({"hidden_states"});
    parameters.push_back(hidden_input);
    const auto one = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1.0f});
    const auto hidden_output = std::make_shared<ov::op::v1::Multiply>(hidden_input, one);
    hidden_output->output(0).get_tensor().set_names({"last_hidden_state"});
    const auto model = std::make_shared<ov::Model>(ov::OutputVector{one_hot_logits(token), hidden_output}, parameters);
    return ov::Core().compile_model(model, "CPU").create_infer_request();
}

struct RowsCase {
    const char* name;
    int64_t draft_token;
    Window first_window;
    std::vector<float> rows_after_window;
};

struct PrefixCase {
    const char* name;
    size_t main_processed;
    size_t draft_processed;
    size_t aligned;
};

}  // namespace

class TestEagle3Hook : public testing::Test, public ov::genai::ContinuousBatchingPipeline {
protected:
    // A core main in validation mode; the strategy installs its hook.
    class MainInstance : public ContinuousBatchingPipeline::ContinuousBatchingImpl {
    public:
        MainInstance() {
            const SchedulerConfig config = make_scheduler_config();
            m_scheduler = std::make_shared<ContinuousBatchingScheduler>(init_cache_orchestrator(config, 4, 1), config);
            m_sampler = std::make_shared<Sampler>();
            m_is_validation_mode_enabled = true;
            // add_request() copies the default stop tokens, and the default eos -1 is not a valid one.
            m_generation_config.set_eos_token_id(0);
            m_model_runner = std::make_shared<ModelRunner>(compile_main_model(), 4, 1);
        }

        void step() override {
            ContinuousBatchingImpl::step();
            for (const auto& [request_id, window] : m_validated_windows) {
                if (window.num_candidates > 0) {
                    windows.push_back({request_id, window.num_candidates, window.num_accepted});
                }
            }
        }

        std::vector<Window> windows;
    };

    class DraftInstance : public ContinuousBatchingPipeline::ContinuousBatchingForEagle3DecodingImpl {
    public:
        explicit DraftInstance(int64_t token) {
            const SchedulerConfig config = make_scheduler_config();
            m_scheduler = std::make_shared<ContinuousBatchingScheduler>(init_cache_orchestrator(config, 4, 1),
                                                                        config,
                                                                        true,
                                                                        1,
                                                                        false);
            m_sampler = std::make_shared<Sampler>();
            m_sampler->set_collect_draft_proposals(true);
            m_generation_config.set_eos_token_id(0);
            m_model_runner = std::make_shared<ModelRunner>(compile_draft_model(token), 4, 1);
            eagle_mode_enabled = true;
        }

        // The first draft forward of a step imports the main rows; it records their first column.
        void step() override {
            ContinuousBatchingForEagle3DecodingImpl::step();
            if (!record_next_forward) {
                return;
            }
            record_next_forward = false;
            const ov::Tensor hidden_states = get_tensor_by_name("hidden_states");
            std::vector<float> rows;
            for (size_t row = 0; row < hidden_states.get_shape()[0]; ++row) {
                rows.push_back(hidden_states.data<float>()[row * HIDDEN_SIZE]);
            }
            imported_rows.push_back(std::move(rows));
        }

        bool record_next_forward = false;
        std::vector<std::vector<float>> imported_rows;
    };

    class Strategy : public ContinuousBatchingPipeline::Eagle3DecodingImpl {
    public:
        Strategy(std::shared_ptr<MainInstance> main, std::shared_ptr<DraftInstance> draft) {
            init_hook_mode(std::move(main), std::move(draft), nullptr);
        }

        bool has_draft(uint64_t request_id) {
            return m_draft_hook->has_draft_request(request_id);
        }

        // What the core does when it takes an awaiting request.
        size_t on_request_added(const SequenceGroup::Ptr& main_request) {
            return m_draft_hook->on_request_added(main_request);
        }
    };

    void SetUp() override {
        build(OTHER_TOKEN);
    }

    void build(int64_t draft_token) {
        main = std::make_shared<MainInstance>();
        draft = std::make_shared<DraftInstance>(draft_token);
        strategy = std::make_shared<Strategy>(main, draft);
    }

    GenerationHandle add(uint64_t request_id,
                         const GenerationConfig& config = make_config(),
                         const std::vector<int64_t>& prompt = PROMPT) {
        return strategy->add_request(request_id, tokens_tensor(prompt), config);
    }

    void step_recording_import() {
        draft->record_next_forward = true;
        strategy->step();
    }

    // The cap turns a pipeline that never finishes into a test failure instead of a hang.
    void run_to_end() {
        for (size_t steps = 0; strategy->has_non_finished_requests(); ++steps) {
            ASSERT_LT(steps, MAX_STEPS) << "The pipeline did not finish in " << MAX_STEPS << " steps";
            strategy->step();
        }
    }

    std::vector<EncodedGenerationResult> generate_one(const GenerationConfig& config) {
        const std::vector<ov::Tensor> input_ids{tokens_tensor(PROMPT)};
        const std::vector<GenerationConfig> configs{config};
        return strategy->generate(input_ids, configs, std::monostate{});
    }

    static std::vector<int64_t> ids(const GenerationHandle& handle) {
        return handle->read_all().at(0).generated_ids;
    }

    static std::vector<int64_t> main_output(size_t max_new_tokens = MAX_NEW_TOKENS) {
        return std::vector<int64_t>(max_new_tokens, MAIN_TOKEN);
    }

    std::shared_ptr<MainInstance> main;
    std::shared_ptr<DraftInstance> draft;
    std::shared_ptr<Strategy> strategy;
};

TEST_F(TestEagle3Hook, generate_matches_main_model) {
    const std::vector<EncodedGenerationResult> results = generate_one(make_config());

    ASSERT_EQ(results.size(), 1u);
    EXPECT_EQ(results[0].m_generation_ids, std::vector<std::vector<int64_t>>{main_output()});
    EXPECT_EQ(results[0].m_status, GenerationStatus::FINISHED);
    EXPECT_FALSE(main->windows.empty());
}

TEST_F(TestEagle3Hook, generate_fills_default_num_assistant_tokens) {
    GenerationConfig config = make_config();
    config.num_assistant_tokens.reset();

    const std::vector<EncodedGenerationResult> results = generate_one(config);

    ASSERT_EQ(results.size(), 1u);
    EXPECT_EQ(results[0].m_generation_ids, std::vector<std::vector<int64_t>>{main_output()});
    // The default 5 tokens are capped by max_new_tokens: 5 - 1 generated - 1 left for the main model.
    ASSERT_FALSE(main->windows.empty());
    EXPECT_EQ(main->windows.front(), (Window{0, 3, 0}));
}

TEST_F(TestEagle3Hook, draft_prompt_drops_first_token) {
    add(0);

    const SequenceGroup::Ptr draft_request = draft->find_awaiting_request(0);
    ASSERT_TRUE(draft_request);
    EXPECT_EQ(draft_request->get_prompt_ids(), (std::vector<int64_t>{2, 3, 4}));
    const std::vector<SequenceGroup::Ptr> main_requests = main->get_awaiting_requests();
    ASSERT_EQ(main_requests.size(), 1u);
    EXPECT_EQ(main_requests[0]->get_prompt_ids(), PROMPT);
}

class TestEagle3HookRows : public TestEagle3Hook, public testing::WithParamInterface<RowsCase> {
protected:
    void SetUp() override {
        build(GetParam().draft_token);
    }
};

TEST_P(TestEagle3HookRows, draft_imports_rows_kept_by_window) {
    // Long enough that the draft still runs after the first window.
    constexpr size_t max_new_tokens = 8;
    const GenerationHandle handle = add(0, make_config(NUM_ASSISTANT_TOKENS, max_new_tokens));

    step_recording_import();
    step_recording_import();

    ASSERT_EQ(draft->imported_rows.size(), 2u);
    // The prefill rows of all four prompt tokens: the shifted draft prompt plus the first generated token.
    EXPECT_EQ(draft->imported_rows[0], (std::vector<float>{1, 2, 3, 4}));
    ASSERT_EQ(main->windows.size(), 1u);
    EXPECT_EQ(main->windows[0], GetParam().first_window);
    EXPECT_EQ(draft->imported_rows[1], GetParam().rows_after_window);

    run_to_end();
    EXPECT_EQ(ids(handle), main_output(max_new_tokens));
}

// The window validates the base token and two candidates; the draft keeps the rows up to the last accepted one.
INSTANTIATE_TEST_SUITE_P(Windows,
                         TestEagle3HookRows,
                         testing::Values(RowsCase{"accept_all", MAIN_TOKEN, {0, 2, 2}, {1, 2, 3}},
                                         RowsCase{"reject_all", OTHER_TOKEN, {0, 2, 0}, {1}}),
                         [](const testing::TestParamInfo<RowsCase>& info) {
                             return info.param.name;
                         });

class TestEagle3HookPrefix : public TestEagle3Hook, public testing::WithParamInterface<PrefixCase> {};

TEST_P(TestEagle3HookPrefix, aligns_draft_to_common_restored_prefix) {
    add(0, make_config(), {1, 2, 3, 4, 5, 6, 7});
    const std::vector<SequenceGroup::Ptr> main_requests = main->get_awaiting_requests();
    ASSERT_EQ(main_requests.size(), 1u);
    const SequenceGroup::Ptr main_request = main_requests[0];
    const SequenceGroup::Ptr draft_request = draft->find_awaiting_request(0);
    ASSERT_TRUE(draft_request);
    // As if each pipeline had restored its own cached prefix.
    main_request->update_processed_tokens_num(GetParam().main_processed);
    draft_request->update_processed_tokens_num(GetParam().draft_processed);

    const size_t aligned = strategy->on_request_added(main_request);

    EXPECT_EQ(aligned, GetParam().aligned);
    EXPECT_EQ(draft_request->get_num_processed_tokens(), GetParam().aligned);
    // The core rewinds the main request to the returned prefix.
    EXPECT_EQ(main_request->get_num_processed_tokens(), GetParam().main_processed);
    EXPECT_EQ(main_request->get_num_prefix_cache_hit_tokens(), GetParam().aligned);
    EXPECT_EQ(draft_request->get_num_prefix_cache_hit_tokens(), GetParam().aligned);
    EXPECT_FALSE(draft->find_awaiting_request(0));
}

INSTANTIATE_TEST_SUITE_P(Restored,
                         TestEagle3HookPrefix,
                         testing::Values(PrefixCase{"main_longer", 4, 2, 2},
                                         PrefixCase{"draft_longer", 2, 4, 2},
                                         PrefixCase{"equal", 4, 4, 4},
                                         PrefixCase{"none", 0, 4, 0}),
                         [](const testing::TestParamInfo<PrefixCase>& info) {
                             return info.param.name;
                         });

TEST_F(TestEagle3Hook, request_without_assistant_tokens_runs_on_main_only) {
    const GenerationHandle drafted = add(0);
    const GenerationHandle main_only = add(1, make_config(0));

    EXPECT_TRUE(strategy->has_draft(0));
    EXPECT_FALSE(strategy->has_draft(1));
    EXPECT_FALSE(draft->find_awaiting_request(1));

    run_to_end();

    EXPECT_EQ(ids(drafted), main_output());
    EXPECT_EQ(ids(main_only), main_output());
    ASSERT_FALSE(main->windows.empty());
    for (const Window& window : main->windows) {
        EXPECT_EQ(window.request_id, 0u);
    }
}

TEST_F(TestEagle3Hook, tree_request_is_rejected) {
    GenerationConfig config = make_config();
    config.tree_depth = 2;

    EXPECT_THAT([&] { add(0, config); },
                testing::ThrowsMessage<ov::Exception>(testing::HasSubstr("tree search is not supported")));
    EXPECT_FALSE(strategy->has_draft(0));
    EXPECT_FALSE(draft->find_awaiting_request(0));
    EXPECT_TRUE(main->get_awaiting_requests().empty());
}

TEST_F(TestEagle3Hook, main_add_failure_leaves_no_draft_copy) {
    // A window of 9 tokens exceeds max_num_batched_tokens; only the validation-mode main checks it.
    EXPECT_THAT([&] { add(0, make_config(8)); },
                testing::ThrowsMessage<ov::AssertFailure>(testing::HasSubstr("max_num_batched_tokens (8) is too small")));
    EXPECT_TRUE(draft->get_awaiting_requests().empty());
    EXPECT_FALSE(strategy->has_draft(0));

    const GenerationHandle handle = add(0);
    run_to_end();
    EXPECT_EQ(ids(handle), main_output());
}

TEST_F(TestEagle3Hook, main_add_failure_keeps_main_only_request_with_same_id) {
    add(0, make_config(0));

    EXPECT_THROW(add(0, make_config(8)), ov::AssertFailure);

    EXPECT_FALSE(strategy->has_draft(0));
    EXPECT_EQ(main->get_awaiting_requests().size(), 1u);
}

TEST_F(TestEagle3Hook, duplicate_request_id_is_rejected) {
    add(0);

    EXPECT_THAT([&] { add(0); }, testing::ThrowsMessage<ov::Exception>(testing::HasSubstr("already has a draft request")));
    EXPECT_TRUE(strategy->has_draft(0));
    EXPECT_EQ(main->get_awaiting_requests().size(), 1u);
}

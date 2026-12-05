// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <string>
#include <thread>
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

// A runner-up token gets half the score, so a tree draft puts it on its second branch.
std::shared_ptr<ov::Node> one_hot_logits(int64_t token, std::optional<int64_t> runner_up = std::nullopt) {
    std::vector<float> rows(NUM_ROWS * VOCAB_SIZE, 0.0f);
    for (size_t row = 0; row < NUM_ROWS; ++row) {
        rows[row * VOCAB_SIZE + static_cast<size_t>(token)] = 1.0f;
        if (runner_up) {
            rows[row * VOCAB_SIZE + static_cast<size_t>(*runner_up)] = 0.5f;
        }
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
ov::InferRequest compile_draft_model(int64_t token, std::optional<int64_t> runner_up) {
    ov::ParameterVector parameters = paged_attention_inputs();
    auto hidden_input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32,
                                                                ov::PartialShape{-1, 1, static_cast<int64_t>(HIDDEN_SIZE)});
    hidden_input->output(0).get_tensor().set_names({"hidden_states"});
    parameters.push_back(hidden_input);
    const auto one = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1.0f});
    const auto hidden_output = std::make_shared<ov::op::v1::Multiply>(hidden_input, one);
    hidden_output->output(0).get_tensor().set_names({"last_hidden_state"});
    const auto model =
        std::make_shared<ov::Model>(ov::OutputVector{one_hot_logits(token, runner_up), hidden_output}, parameters);
    return ov::Core().compile_model(model, "CPU").create_infer_request();
}

struct RowsCase {
    const char* name;
    int64_t draft_token;
    Window first_window;
    std::vector<float> rows_after_window;
};

// The remap pairs (src, dst, ...) and the per-sequence begins of one KV reorder the strategy ran.
struct Reorder {
    std::vector<int32_t> indices;
    std::vector<int32_t> begins;
    bool operator==(const Reorder& other) const {
        return indices == other.indices && begins == other.begins;
    }
};

std::ostream& operator<<(std::ostream& os, const Reorder& reorder) {
    os << "indices {";
    for (const int32_t index : reorder.indices) {
        os << index << ",";
    }
    os << "} begins {";
    for (const int32_t begin : reorder.begins) {
        os << begin << ",";
    }
    return os << "}";
}

std::vector<int32_t> i32_values(const ov::Tensor& tensor) {
    const int32_t* data = tensor.data<const int32_t>();
    return std::vector<int32_t>(data, data + tensor.get_size());
}

GenerationConfig make_tree_config(size_t max_new_tokens = 8) {
    GenerationConfig config = make_config(NUM_ASSISTANT_TOKENS, max_new_tokens);
    // Two depth-1 branches under the base token.
    config.tree_depth = 1;
    config.branching_factor = 2;
    return config;
}

struct TreeCase {
    const char* name;
    int64_t draft_token;
    int64_t runner_up;
    std::vector<float> rows_after_window;
    std::vector<Reorder> reorders;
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
            if (before_step) {
                before_step();
            }
            ContinuousBatchingImpl::step();
        }

        // Records what the main validated, independently of the hook.
        void _commit_linear_attention_checkpoint_transactions(ContinuousBatchingScheduler::Output& scheduler_output,
                                                              const SamplerOutput& sampler_output) override {
            for (const auto& [request_id, window] : sampler_output.validated_windows) {
                if (window.num_candidates > 0) {
                    windows.push_back({request_id, window.num_candidates, window.num_accepted});
                }
            }
            ContinuousBatchingImpl::_commit_linear_attention_checkpoint_transactions(scheduler_output, sampler_output);
        }

        const std::vector<SequenceGroup::Ptr>& requests() const {
            return m_requests;
        }

        std::vector<Window> windows;
        std::function<void()> before_step;
    };

    class DraftInstance : public ContinuousBatchingPipeline::ContinuousBatchingForEagle3DecodingImpl {
    public:
        DraftInstance(int64_t token, std::optional<int64_t> runner_up) {
            const SchedulerConfig config = make_scheduler_config();
            m_scheduler = std::make_shared<ContinuousBatchingScheduler>(init_cache_orchestrator(config, 4, 1),
                                                                        config,
                                                                        true,
                                                                        1,
                                                                        false);
            m_sampler = std::make_shared<Sampler>();
            m_sampler->set_collect_draft_proposals(true);
            m_generation_config.set_eos_token_id(0);
            m_model_runner = std::make_shared<ModelRunner>(compile_draft_model(token, runner_up), 4, 1);
            eagle_mode_enabled = true;
        }

        const std::vector<SequenceGroup::Ptr>& requests() const {
            return m_requests;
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
        Strategy(std::shared_ptr<MainInstance> main,
                 std::shared_ptr<DraftInstance> draft,
                 std::function<void(const ov::Tensor&, const ov::Tensor&)> kv_reorder)
            : Eagle3DecodingImpl(std::move(main), std::move(draft), nullptr, std::move(kv_reorder)) {}

        // As the constructor sets it for a linear-attention main with prefix caching.
        void set_main_may_restore_below_aligned_prefix() {
            m_main_may_restore_below_aligned_prefix = true;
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

    void build(int64_t draft_token, std::optional<int64_t> runner_up = std::nullopt) {
        main = std::make_shared<MainInstance>();
        draft = std::make_shared<DraftInstance>(draft_token, runner_up);
        strategy = std::make_shared<Strategy>(main, draft, [this](const ov::Tensor& indices, const ov::Tensor& begins) {
            std::this_thread::sleep_for(std::chrono::milliseconds(reorder_delay_ms.load()));
            if (fail_reorder) {
                throw std::runtime_error("reorder failed");
            }
            {
                std::lock_guard<std::mutex> lock{reorders_mutex};
                reorders.push_back({i32_values(indices), i32_values(begins)});
            }
            ++finished_reorders;
        });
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

    // The first count reorders; a later one may still run on its thread.
    std::vector<Reorder> first_reorders(size_t count) {
        std::lock_guard<std::mutex> lock{reorders_mutex};
        return std::vector<Reorder>(reorders.begin(), reorders.begin() + std::min(count, reorders.size()));
    }

    // Sorted by request id, since the core keeps the windows of a step unordered.
    std::vector<Window> sorted_windows() const {
        std::vector<Window> windows = main->windows;
        std::stable_sort(windows.begin(), windows.end(), [](const Window& left, const Window& right) {
            return left.request_id < right.request_id;
        });
        return windows;
    }

    std::mutex reorders_mutex;
    std::vector<Reorder> reorders;
    std::atomic<size_t> finished_reorders{0};
    std::atomic<int64_t> reorder_delay_ms{0};
    std::atomic<bool> fail_reorder{false};
    // Declared after the reorder state, so the strategy joins its reorder before that state goes away.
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
    // A linear window writes its accepted rows in place.
    EXPECT_TRUE(first_reorders(1).empty());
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

TEST_F(TestEagle3Hook, linear_attention_main_with_prefix_caching_rejects_drafting_requests) {
    strategy->set_main_may_restore_below_aligned_prefix();

    EXPECT_THAT([&] { add(0); },
                testing::ThrowsMessage<ov::Exception>(testing::HasSubstr("Request 0: Eagle3 speculative decoding of a "
                                                                         "main model with linear-attention state does "
                                                                         "not support prefix caching")));
    EXPECT_FALSE(strategy->has_draft(0));
    EXPECT_TRUE(draft->get_awaiting_requests().empty());
    EXPECT_TRUE(main->get_awaiting_requests().empty());

    // Without a draft copy there is no prefix to align.
    const GenerationHandle main_only = add(1, make_config(0));
    run_to_end();
    EXPECT_EQ(ids(main_only), main_output());
}

class TestEagle3HookTree : public TestEagle3Hook, public testing::WithParamInterface<TreeCase> {
protected:
    void SetUp() override {
        build(GetParam().draft_token, GetParam().runner_up);
    }
};

TEST_P(TestEagle3HookTree, window_follows_accepted_path) {
    const GenerationHandle handle = add(0, make_tree_config());

    step_recording_import();

    // The core puts the draft tree on the main sequence with the candidates.
    ASSERT_EQ(main->requests().size(), 1u);
    ASSERT_EQ(draft->requests().size(), 1u);
    const TreeMetaData& main_tree = main->requests()[0]->get_sequences().front()->get_tree_metadata();
    const TreeMetaData& draft_tree = draft->requests()[0]->get_sequences().front()->get_tree_metadata();
    EXPECT_EQ(main_tree.tree_position_ids, (std::vector<int64_t>{0, 1, 1}));
    EXPECT_EQ(main_tree.tree_position_ids, draft_tree.tree_position_ids);
    EXPECT_EQ(main_tree.tree_mask, draft_tree.tree_mask);
    EXPECT_EQ(main_tree.retrieve_indices, draft_tree.retrieve_indices);

    step_recording_import();

    // The main model accepts the branch with its token, and the draft imports the base row and that branch's row.
    ASSERT_EQ(main->windows.size(), 1u);
    EXPECT_EQ(main->windows[0], (Window{0, 2, 1}));
    ASSERT_EQ(draft->imported_rows.size(), 2u);
    EXPECT_EQ(draft->imported_rows[1], GetParam().rows_after_window);
    // The next step joins the reorder before it reads the cache.
    strategy->step();
    EXPECT_EQ(first_reorders(1), GetParam().reorders);

    run_to_end();
    EXPECT_EQ(ids(handle), main_output(8));
}

// The window has the base token at position 4 and the branches at 5 and 6. Only an accepted second branch moves.
INSTANTIATE_TEST_SUITE_P(Branches,
                         TestEagle3HookTree,
                         testing::Values(TreeCase{"first_accepted", MAIN_TOKEN, OTHER_TOKEN, {1, 2}, {}},
                                         TreeCase{"second_accepted",
                                                  OTHER_TOKEN,
                                                  MAIN_TOKEN,
                                                  {1, 3},
                                                  {Reorder{{6, 5}, {0, 1}}}}),
                         [](const testing::TestParamInfo<TreeCase>& info) {
                             return info.param.name;
                         });

struct BatchCase {
    const char* name;
    size_t first_max_new_tokens;
    std::vector<Reorder> reorders;
};

class TestEagle3HookTreeBatch : public TestEagle3Hook, public testing::WithParamInterface<BatchCase> {
protected:
    void SetUp() override {
        build(OTHER_TOKEN, MAIN_TOKEN);
    }
};

TEST_P(TestEagle3HookTreeBatch, reorder_targets_forward_position) {
    const GenerationHandle first = add(0, make_tree_config(GetParam().first_max_new_tokens));
    const GenerationHandle second = add(1, make_tree_config());

    // Both prefills, then both tree windows in one forward.
    strategy->step();
    strategy->step();
    EXPECT_EQ(sorted_windows(), (std::vector<Window>{{0, 2, 1}, {1, 2, 1}}));
    // The next step joins the reorders.
    strategy->step();
    EXPECT_EQ(first_reorders(GetParam().reorders.size()), GetParam().reorders);
    run_to_end();
    EXPECT_EQ(ids(first), main_output(GetParam().first_max_new_tokens));
    EXPECT_EQ(ids(second), main_output(8));
}

// Each reorder fills only its request's slice of the two-sequence forward. A request that finished in the window needs
// no reorder, and the other one still names its own position 1.
INSTANTIATE_TEST_SUITE_P(Requests,
                         TestEagle3HookTreeBatch,
                         testing::Values(BatchCase{"both_continue",
                                                   8,
                                                   {Reorder{{6, 5}, {0, 1, 1}}, Reorder{{6, 5}, {0, 0, 1}}}},
                                         BatchCase{"first_finishes", 3, {Reorder{{6, 5}, {0, 0, 1}}}}),
                         [](const testing::TestParamInfo<BatchCase>& info) {
                             return info.param.name;
                         });

class TestEagle3HookTreeReorder : public TestEagle3Hook {
protected:
    void SetUp() override {
        build(OTHER_TOKEN, MAIN_TOKEN);
        // Long enough that a missing join lets the next step start first.
        reorder_delay_ms = 200;
    }

    // Runs the prefill and the tree window, which starts a reorder.
    GenerationHandle start_reorder() {
        GenerationHandle handle = add(0, make_tree_config());
        strategy->step();
        strategy->step();
        return handle;
    }
};

TEST_F(TestEagle3HookTreeReorder, next_main_step_starts_after_reorder) {
    std::vector<size_t> finished_at_main_step;
    main->before_step = [this, &finished_at_main_step]() {
        finished_at_main_step.push_back(finished_reorders.load());
    };

    const GenerationHandle handle = start_reorder();
    strategy->step();

    EXPECT_EQ(finished_at_main_step, (std::vector<size_t>{0, 0, 1}));
    main->before_step = {};
    reorder_delay_ms = 0;
    run_to_end();
    EXPECT_EQ(ids(handle), main_output(8));
}

TEST_F(TestEagle3HookTreeReorder, destructor_joins_reorder) {
    start_reorder();

    strategy.reset();

    EXPECT_EQ(finished_reorders.load(), 1u);
}

TEST_F(TestEagle3HookTreeReorder, failed_reorder_fails_next_step) {
    fail_reorder = true;
    const GenerationHandle handle = start_reorder();

    EXPECT_THAT([&] { strategy->step(); },
                testing::ThrowsMessage<std::runtime_error>(testing::HasSubstr("reorder failed")));
    EXPECT_EQ(handle->get_status(), GenerationStatus::FAILED);
}

TEST_F(TestEagle3Hook, tree_survivor_with_forked_id_gets_candidates) {
    build(OTHER_TOKEN, MAIN_TOKEN);
    GenerationConfig config = make_tree_config();
    // A second layer forks a branch, and the tree search keeps that fork as its survivor.
    config.tree_depth = 2;
    const GenerationHandle handle = add(0, config);

    strategy->step();

    ASSERT_EQ(main->requests().size(), 1u);
    ASSERT_EQ(draft->requests().size(), 1u);
    const auto main_sequences = main->requests()[0]->get_running_sequences();
    const auto draft_sequences = draft->requests()[0]->get_running_sequences();
    ASSERT_EQ(main_sequences.size(), 1u);
    ASSERT_EQ(draft_sequences.size(), 1u);
    EXPECT_NE(draft_sequences[0]->get_grouped_id(), main_sequences[0]->get_grouped_id());

    strategy->step();

    ASSERT_FALSE(main->windows.empty());
    EXPECT_GT(main->windows.front().num_candidates, 0u);
    run_to_end();
    EXPECT_EQ(ids(handle), main_output(8));
}

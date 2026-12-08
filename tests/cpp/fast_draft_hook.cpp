// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

#include "continuous_batching/pipeline_impl.hpp"
#include "continuous_batching/scheduler.hpp"
#include "helper.hpp"
#include "openvino/core/except.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/floor_mod.hpp"
#include "openvino/op/one_hot.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/runtime/core.hpp"
#include "scheduler_test_utils.hpp"
#include "sequence_group.hpp"
#include "speculative_decoding/continuous_batching/draft_pipeline_hook.hpp"
#include "speculative_decoding/continuous_batching/fast_draft_strategy.hpp"
#include "utils.hpp"

using namespace ov::genai;

namespace {

const std::vector<int64_t> PROMPT = {1, 2, 3};
// Every logits row of the main model is one-hot on this token.
constexpr int64_t MAIN_TOKEN = 7;
// A draft token the main model never accepts.
constexpr int64_t OTHER_TOKEN = 6;
constexpr size_t MAX_NEW_TOKENS = 5;
// Shorter than MAX_NEW_TOKENS: the delay test keeps few delayed draft steps, and the removal test finishes it first.
constexpr size_t SHORT_MAX_NEW_TOKENS = 3;
constexpr size_t NUM_ASSISTANT_TOKENS = 2;
// Long against a sub-millisecond fake main step, so the timing checks do not flake.
constexpr std::chrono::milliseconds DRAFT_DELAY{100};
const std::vector<int64_t> MAIN_OUTPUT(MAX_NEW_TOKENS, MAIN_TOKEN);
const std::string DRAFT_ERROR = "draft forward failed";
// Far more steps than any test request needs.
constexpr size_t MAX_STEPS = 50;
constexpr int64_t POSITION_VOCAB_SIZE = 8;

// (num_candidates, num_accepted) of one validated window.
using Window = std::pair<size_t, size_t>;

GenerationConfig make_config(size_t num_assistant_tokens = NUM_ASSISTANT_TOKENS,
                             size_t max_new_tokens = MAX_NEW_TOKENS) {
    GenerationConfig config = utils::get_greedy_config();
    config.num_assistant_tokens = num_assistant_tokens;
    config.max_new_tokens = max_new_tokens;
    return config;
}

ov::Tensor prompt_tensor() {
    ov::Tensor input_ids(ov::element::i64, ov::Shape{PROMPT.size()});
    std::copy(PROMPT.begin(), PROMPT.end(), input_ids.data<int64_t>());
    return input_ids;
}

SchedulerConfig make_scheduler_config() {
    SchedulerConfig config;
    config.num_kv_blocks = 8;
    config.max_num_batched_tokens = 8;
    config.max_num_seqs = 4;
    return config;
}

ov::ParameterVector make_model_inputs() {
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

// The model ignores its inputs. It has 8 rows, one per batched token, because the sampler slices rows unchecked.
ov::InferRequest compile_one_hot_model(int64_t token) {
    const ov::ParameterVector parameters = make_model_inputs();
    constexpr size_t num_rows = 8;
    constexpr size_t vocab_size = 8;
    std::vector<float> rows(num_rows * vocab_size, 0.0f);
    for (size_t row = 0; row < num_rows; ++row) {
        rows[row * vocab_size + static_cast<size_t>(token)] = 1.0f;
    }
    const auto logits = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{num_rows, 1, vocab_size}, rows);
    logits->output(0).get_tensor().set_names({"logits"});
    const auto model = std::make_shared<ov::Model>(ov::OutputVector{logits}, parameters);
    return ov::Core().compile_model(model, "CPU").create_infer_request();
}

// Row i is one-hot on (position_ids[i] + 1) % POSITION_VOCAB_SIZE, so a draft that drifts off the main positions
// proposes tokens the main rejects. At wrong_position the row is one-hot on (position + 2) % POSITION_VOCAB_SIZE.
ov::InferRequest compile_position_model(std::optional<int64_t> wrong_position = std::nullopt) {
    const ov::ParameterVector parameters = make_model_inputs();
    const auto& position_ids = parameters[1];
    const auto vocab = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {POSITION_VOCAB_SIZE});
    const auto shifted = [&](int64_t offset) {
        const auto constant = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {offset});
        const auto sum = std::make_shared<ov::op::v1::Add>(position_ids, constant);
        return std::make_shared<ov::op::v1::FloorMod>(sum, vocab);
    };
    std::shared_ptr<ov::Node> token = shifted(1);
    if (wrong_position) {
        const auto wrong = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {*wrong_position});
        token = std::make_shared<ov::op::v1::Select>(std::make_shared<ov::op::v1::Equal>(position_ids, wrong),
                                                     shifted(2),
                                                     token);
    }
    const auto on = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1.0f});
    const auto off = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {0.0f});
    const auto one_hot = std::make_shared<ov::op::v1::OneHot>(token, vocab, on, off, -1);
    const auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
    const auto logits = std::make_shared<ov::op::v0::Unsqueeze>(one_hot, axis);
    logits->output(0).get_tensor().set_names({"logits"});
    const auto model = std::make_shared<ov::Model>(ov::OutputVector{logits}, parameters);
    return ov::Core().compile_model(model, "CPU").create_infer_request();
}

struct WindowsCase {
    const char* name;
    int64_t draft_token;
    std::vector<Window> windows;
    std::vector<size_t> main_batch_sizes;
};

enum class FailedProbe { STEP, HAS_NON_FINISHED_REQUESTS, ADD_REQUEST, READ };

struct FailedCase {
    const char* name;
    FailedProbe probe;
};

size_t count_occurrences(const std::string& text, const std::string& pattern) {
    size_t count = 0;
    for (size_t position = text.find(pattern); position != std::string::npos;
         position = text.find(pattern, position + pattern.size())) {
        ++count;
    }
    return count;
}

}  // namespace

class TestFastDraftHook : public testing::Test, public ov::genai::ContinuousBatchingPipeline {
protected:
    using DraftPipelineHook = ContinuousBatchingPipeline::DraftPipelineHook;

    // A core main in validation mode; the strategy installs its hook.
    class MainInstance : public ContinuousBatchingPipeline::ContinuousBatchingImpl {
    public:
        MainInstance(ov::InferRequest request, const SchedulerConfig& config) {
            m_scheduler = std::make_shared<ContinuousBatchingScheduler>(init_cache_orchestrator(config, 4, 1), config);
            m_sampler = std::make_shared<Sampler>();
            m_is_validation_mode_enabled = true;
            // add_request() copies the default stop tokens, and the default eos -1 is not a valid one.
            m_generation_config.set_eos_token_id(0);
            m_model_runner = std::make_shared<ModelRunner>(std::move(request), 4, 1);
        }

        // Records what the main validated, independently of the hook's metrics.
        void _commit_linear_attention_checkpoint_transactions(ContinuousBatchingScheduler::Output& scheduler_output,
                                                              const SamplerOutput& sampler_output) override {
            for (const auto& [request_id, window] : sampler_output.validated_windows) {
                windows.emplace_back(window.num_candidates, window.num_accepted);
                request_windows[request_id].emplace_back(window.num_candidates, window.num_accepted);
            }
            ContinuousBatchingImpl::_commit_linear_attention_checkpoint_transactions(scheduler_output, sampler_output);
        }

        std::vector<Window> windows;
        std::map<uint64_t, std::vector<Window>> request_windows;
    };

    class DraftInstance : public ContinuousBatchingPipeline::ContinuousBatchingForSpeculativeDecodingImpl {
    public:
        DraftInstance(ov::InferRequest request, const SchedulerConfig& config) {
            m_scheduler = std::make_shared<ContinuousBatchingScheduler>(init_cache_orchestrator(config, 4, 1),
                                                                        config,
                                                                        true,
                                                                        1,
                                                                        false);
            m_sampler = std::make_shared<Sampler>();
            // As the SDPI constructor does for a draft: sampled candidates need their proposals.
            m_sampler->set_collect_draft_proposals(true);
            m_generation_config.set_eos_token_id(0);
            m_model_runner = std::make_shared<ModelRunner>(std::move(request), 4, 1);
        }

        void step() override {
            std::this_thread::sleep_for(delay);
            if (failure) {
                // The base step then rethrows the sticky failure, as a draft whose forward failed does.
                fail_pipeline(failure);
            }
            ContinuousBatchingForSpeculativeDecodingImpl::step();
        }

        std::chrono::milliseconds delay{0};
        std::exception_ptr failure;
    };

    class Strategy : public ContinuousBatchingPipeline::SpeculativeDecodingImpl {
    public:
        Strategy(std::shared_ptr<MainInstance> main, std::shared_ptr<DraftInstance> draft)
            : SpeculativeDecodingImpl({std::move(main), std::move(draft)}, {}, false) {}

        bool has_draft(uint64_t request_id) {
            return m_draft_hook->has_draft_request(request_id);
        }

        SDPerModelsPerfMetrics hook_metrics() const {
            return m_draft_hook->perf_metrics();
        }

        void discard(uint64_t request_id) {
            // Production callers (the add_request rollback in generate_requests) hold this mutex.
            std::lock_guard<std::mutex> lock{m_step_mutex};
            discard_request(request_id);
        }
    };

    void SetUp() override {
        build(OTHER_TOKEN);
    }

    void build(int64_t draft_token) {
        main = std::make_shared<MainInstance>(compile_one_hot_model(MAIN_TOKEN), make_scheduler_config());
        draft = std::make_shared<DraftInstance>(compile_one_hot_model(draft_token), make_scheduler_config());
        strategy = std::make_shared<Strategy>(main, draft);
    }

    GenerationHandle add(uint64_t request_id, const GenerationConfig& config = make_config()) {
        return strategy->add_request(request_id, prompt_tensor(), config);
    }

    // The cap turns a pipeline that never gets to done() into a test failure instead of a hang.
    void step_until(const std::function<bool()>& done) {
        for (size_t steps = 0; !done(); ++steps) {
            ASSERT_LT(steps, MAX_STEPS) << "The pipeline did not get there in " << MAX_STEPS << " steps";
            strategy->step();
        }
    }

    void run_to_end() {
        step_until([this] {
            return !strategy->has_non_finished_requests();
        });
    }

    std::vector<EncodedGenerationResult> generate_one(const GenerationConfig& config = make_config()) {
        const std::vector<ov::Tensor> input_ids{prompt_tensor()};
        const std::vector<GenerationConfig> configs{config};
        return strategy->generate(input_ids, configs, std::monostate{});
    }

    static std::vector<int64_t> ids(const GenerationHandle& handle) {
        return handle->read_all().at(0).generated_ids;
    }

    static void expect_draft_error(const std::function<void()>& action) {
        EXPECT_THAT(action, testing::ThrowsMessage<std::runtime_error>(testing::HasSubstr(DRAFT_ERROR)));
    }

    static void assert_draft_error(const std::function<void()>& action) {
        ASSERT_THAT(action, testing::ThrowsMessage<std::runtime_error>(testing::HasSubstr(DRAFT_ERROR)));
    }

    std::shared_ptr<MainInstance> main;
    std::shared_ptr<DraftInstance> draft;
    std::shared_ptr<Strategy> strategy;
};

TEST_F(TestFastDraftHook, generate_matches_main_model) {
    const std::vector<EncodedGenerationResult> results = generate_one();

    ASSERT_EQ(results.size(), 1u);
    EXPECT_EQ(results[0].m_generation_ids, std::vector<std::vector<int64_t>>{MAIN_OUTPUT});
    EXPECT_EQ(results[0].m_status, GenerationStatus::FINISHED);
    EXPECT_FALSE(strategy->has_non_finished_requests());
}

TEST_F(TestFastDraftHook, step_forwards_mixed_batch) {
    const GenerationHandle drafted = add(0);
    // No assistant tokens and no threshold: the request runs on the main alone.
    const GenerationHandle main_only = add(1, make_config(0));

    EXPECT_TRUE(strategy->has_draft(0));
    EXPECT_FALSE(strategy->has_draft(1));
    EXPECT_EQ(draft->get_awaiting_requests().size(), 1u);

    run_to_end();
    EXPECT_EQ(ids(drafted), MAIN_OUTPUT);
    EXPECT_EQ(ids(main_only), MAIN_OUTPUT);
}

TEST_F(TestFastDraftHook, main_metrics_exclude_draft_time) {
    draft->delay = DRAFT_DELAY;
    generate_one(make_config(NUM_ASSISTANT_TOKENS, SHORT_MAX_NEW_TOKENS));

    const SDPerModelsPerfMetrics& metrics = strategy->perf_metrics();
    const RawPerfMetrics& step_metrics = metrics.raw_metrics;
    const RawPerfMetrics& main_metrics = metrics.main_model_metrics.raw_metrics;
    const MicroSeconds delay(DRAFT_DELAY);
    ASSERT_FALSE(step_metrics.m_token_infer_durations.empty());
    // The first step drafted the first window, so the whole step holds the draft delay.
    EXPECT_GE(step_metrics.m_token_infer_durations.front().count(), delay.count());
    EXPECT_EQ(main_metrics.m_durations.size(), step_metrics.m_batch_sizes.size());
    for (const MicroSeconds& duration : main_metrics.m_durations) {
        EXPECT_LT(duration.count(), delay.count());
    }
}

TEST_F(TestFastDraftHook, generate_resets_metrics_per_call) {
    generate_one();
    const SDPerModelsPerfMetrics first = strategy->perf_metrics();
    ASSERT_GT(first.num_draft_tokens, 0u);

    generate_one();
    const SDPerModelsPerfMetrics& second = strategy->perf_metrics();

    // Without a reset per generate() these would double.
    EXPECT_EQ(second.num_draft_tokens, first.num_draft_tokens);
    EXPECT_EQ(second.num_accepted_tokens, first.num_accepted_tokens);
    EXPECT_EQ(second.draft_step_metrics.raw_metrics.m_durations.size(),
              first.draft_step_metrics.raw_metrics.m_durations.size());
    EXPECT_EQ(second.draft_model_metrics.raw_metrics.m_batch_sizes, first.draft_model_metrics.raw_metrics.m_batch_sizes);
    EXPECT_EQ(second.main_model_metrics.raw_metrics.m_batch_sizes, first.main_model_metrics.raw_metrics.m_batch_sizes);
}

TEST_F(TestFastDraftHook, debug_log_level_prints_metrics_summary_once_per_generate) {
    // Above WARNING, which env_setup_for_print_debug_info() takes as the debug switch.
    const ScopedLogLevel log_level("3");
    const std::string summary_line = "Generated tokens: " + std::to_string(MAX_NEW_TOKENS) + "\n";

    for (int call = 0; call < 2; ++call) {
        SCOPED_TRACE(testing::Message() << "generate call " << call);
        testing::internal::CaptureStdout();
        generate_one();
        const std::string output = testing::internal::GetCapturedStdout();

        // The summary is cleaned after printing, so the second call does not add up both runs.
        EXPECT_EQ(count_occurrences(output, "Generated tokens: "), 1u);
        EXPECT_THAT(output, testing::HasSubstr(summary_line));
        EXPECT_THAT(output, testing::HasSubstr("Main model duration, sec: "));
        EXPECT_EQ(strategy->get_speculative_decoding_metrics().m_generated_len, 0u);
    }
}

TEST_F(TestFastDraftHook, removal_drops_per_request_metrics_without_debug_output) {
    // Only the debug summary reads per-request metrics, so without it removal drops them.
    const ScopedLogLevel log_level(nullptr);
    const GenerationHandle short_request = add(0, make_config(NUM_ASSISTANT_TOKENS, SHORT_MAX_NEW_TOKENS));
    const GenerationHandle long_request = add(1);

    strategy->step();
    // The first step served the first window of both requests.
    EXPECT_EQ(strategy->get_speculative_decoding_metrics().get_requests_id(), (std::vector<int64_t>{0, 1}));
    strategy->step();
    EXPECT_FALSE(std::isnan(strategy->get_speculative_decoding_metrics().get_avg_acceptance_rate(0)));

    step_until([&] {
        return short_request->get_status() != GenerationStatus::RUNNING;
    });
    ASSERT_EQ(long_request->get_status(), GenerationStatus::RUNNING);
    SpeculativeDecodingMetrics running = strategy->get_speculative_decoding_metrics();
    EXPECT_EQ(running.get_requests_id(), std::vector<int64_t>{1});
    EXPECT_TRUE(std::isnan(running.get_avg_acceptance_rate(0)));
    EXPECT_FALSE(std::isnan(running.get_avg_acceptance_rate(1)));

    run_to_end();
    SpeculativeDecodingMetrics finished = strategy->get_speculative_decoding_metrics();
    EXPECT_TRUE(finished.get_requests_id().empty());
    EXPECT_TRUE(std::isnan(finished.get_avg_acceptance_rate(1)));
    EXPECT_EQ(finished.m_generated_len, SHORT_MAX_NEW_TOKENS + MAX_NEW_TOKENS);
    EXPECT_GT(finished.main_duration, 0.f);
}

TEST_F(TestFastDraftHook, debug_output_keeps_per_request_metrics_until_summary) {
    const ScopedLogLevel log_level("3");
    const GenerationHandle short_request = add(0, make_config(NUM_ASSISTANT_TOKENS, SHORT_MAX_NEW_TOKENS));
    const GenerationHandle long_request = add(1);

    step_until([&] {
        return short_request->get_status() != GenerationStatus::RUNNING;
    });
    ASSERT_EQ(long_request->get_status(), GenerationStatus::RUNNING);
    SpeculativeDecodingMetrics running = strategy->get_speculative_decoding_metrics();
    EXPECT_EQ(running.get_requests_id(), (std::vector<int64_t>{0, 1}));
    const float short_request_rate = running.get_avg_acceptance_rate(0);
    EXPECT_FALSE(std::isnan(short_request_rate));

    // The summary prints when the last request ends; the finished requests keep their rows through it.
    testing::internal::CaptureStdout();
    run_to_end();
    const std::string output = testing::internal::GetCapturedStdout();
    EXPECT_THAT(output, testing::HasSubstr("REQUEST_ID: 0\n"));
    EXPECT_THAT(output, testing::HasSubstr("REQUEST_ID: 1\n"));
    std::ostringstream short_request_line;
    short_request_line << "AVG acceptance rate, %: " << short_request_rate << "\n";
    EXPECT_THAT(output, testing::HasSubstr(short_request_line.str()));
    // Once printed, the rows are dropped so a step()-only loop does not grow them.
    EXPECT_TRUE(strategy->get_speculative_decoding_metrics().get_requests_id().empty());

    // A later generate() request 0 starts with no rows of the old one.
    const size_t first_request_windows = main->request_windows.at(0).size();
    testing::internal::CaptureStdout();
    generate_one(make_config(NUM_ASSISTANT_TOKENS, SHORT_MAX_NEW_TOKENS));
    const std::string next_output = testing::internal::GetCapturedStdout();
    EXPECT_THAT(next_output, testing::HasSubstr("REQUEST_ID: 0\n"));
    EXPECT_THAT(next_output, testing::Not(testing::HasSubstr("REQUEST_ID: 1\n")));
    const std::string rates_prefix = "Request_id: 0 ||| ";
    const size_t rates_begin = next_output.find(rates_prefix);
    ASSERT_NE(rates_begin, std::string::npos);
    std::istringstream rates(next_output.substr(rates_begin + rates_prefix.size(),
                                                next_output.find('\n', rates_begin) - rates_begin - rates_prefix.size()));
    const auto num_rates = std::distance(std::istream_iterator<float>(rates), std::istream_iterator<float>());
    EXPECT_EQ(static_cast<size_t>(num_rates), main->request_windows.at(0).size() - first_request_windows);
    EXPECT_TRUE(strategy->get_speculative_decoding_metrics().get_requests_id().empty());
}

TEST(SpeculativeDecodingMetricsTest, reused_request_id_restarts_kept_rows) {
    const ScopedLogLevel log_level("3");
    SpeculativeDecodingMetrics metrics;
    metrics.update_acceptance_rate(0, 50.f);
    metrics.update_draft_accepted_tokens(0, 1);
    metrics.update_draft_generated_len(0, 2);
    metrics.finish_request(0);
    EXPECT_EQ(metrics.get_requests_id(), std::vector<int64_t>{0});

    metrics.update_acceptance_rate(0, 100.f);
    metrics.update_draft_accepted_tokens(0, 3);
    metrics.update_draft_generated_len(0, 3);
    EXPECT_EQ(metrics.get_iteration_number(0), 1u);
    EXPECT_EQ(metrics.get_avg_acceptance_rate(0), 100.f);
    EXPECT_EQ(metrics.get_draft_accepted_tokens_counter(0), 3u);
    EXPECT_EQ(metrics.get_draft_generated_len(0), 3u);
    // The restarted request is running again, so dropping finished rows keeps it.
    metrics.drop_finished_requests();
    EXPECT_EQ(metrics.get_requests_id(), std::vector<int64_t>{0});
}

TEST_F(TestFastDraftHook, debug_summary_shows_acceptance_per_request) {
    build(MAIN_TOKEN);
    const ScopedLogLevel log_level("3");

    testing::internal::CaptureStdout();
    generate_one();
    const std::string output = testing::internal::GetCapturedStdout();

    // The one window {2, 2} is fully accepted.
    EXPECT_EQ(main->windows, (std::vector<Window>{{2, 2}}));
    EXPECT_EQ(count_occurrences(output, "AVG acceptance rate, %: 100\n"), 2u);
    EXPECT_THAT(output, testing::HasSubstr("REQUEST_ID: 0\nMain model iterations: 1\n"));
    EXPECT_THAT(output, testing::HasSubstr("Generated tokens by draft model: 2\nAccepted token rate, %: 100\n"));
    EXPECT_THAT(output, testing::Not(testing::HasSubstr("nan")));
}

TEST_F(TestFastDraftHook, discard_awaiting_request_releases_draft_copy) {
    const GenerationHandle discarded = add(0);

    strategy->discard(0);

    EXPECT_FALSE(strategy->has_draft(0));
    EXPECT_TRUE(draft->get_awaiting_requests().empty());
    EXPECT_TRUE(main->get_awaiting_requests().empty());
    const GenerationHandle handle = add(0);
    run_to_end();
    EXPECT_EQ(ids(handle), MAIN_OUTPUT);
}

TEST_F(TestFastDraftHook, main_only_request_counts_in_forwarder_metrics) {
    // generate() would replace num_assistant_tokens 0 with the default 5, so the request goes through add_request.
    const GenerationHandle handle = add(0, make_config(0));

    run_to_end();

    EXPECT_EQ(ids(handle), MAIN_OUTPUT);
    EXPECT_EQ(strategy->perf_metrics().main_model_metrics.raw_metrics.m_batch_sizes,
              std::vector<size_t>(MAX_NEW_TOKENS, 1));
    // The step-wise window sums live in the hook until generate() copies them.
    EXPECT_EQ(strategy->hook_metrics().num_draft_tokens, 0u);
    EXPECT_EQ(strategy->get_speculative_decoding_metrics().m_generated_len, MAX_NEW_TOKENS);
}

TEST_F(TestFastDraftHook, duplicate_request_rejected_before_draft_copy) {
    const GenerationHandle first = add(0);

    EXPECT_THAT([&] { add(0); },
                testing::ThrowsMessage<ov::AssertFailure>(testing::HasSubstr("Request 0 already has a draft request")));
    EXPECT_EQ(draft->get_awaiting_requests().size(), 1u);
    EXPECT_EQ(main->get_awaiting_requests().size(), 1u);

    run_to_end();
    EXPECT_EQ(ids(first), MAIN_OUTPUT);
}

TEST_F(TestFastDraftHook, main_add_failure_leaves_no_draft_copy) {
    // A window of 9 tokens exceeds max_num_batched_tokens; only the validation-mode main checks it.
    EXPECT_THAT([&] { add(0, make_config(8)); },
                testing::ThrowsMessage<ov::AssertFailure>(testing::HasSubstr("max_num_batched_tokens (8) is too small")));
    EXPECT_TRUE(draft->get_awaiting_requests().empty());
    EXPECT_FALSE(strategy->has_draft(0));

    const GenerationHandle handle = add(0);
    run_to_end();
    EXPECT_EQ(ids(handle), MAIN_OUTPUT);
}

TEST_F(TestFastDraftHook, draft_failure_fails_main_request) {
    draft->failure = std::make_exception_ptr(std::runtime_error(DRAFT_ERROR));
    const GenerationHandle handle = add(0);

    expect_draft_error([&] { strategy->step(); });

    EXPECT_EQ(handle->get_status(), GenerationStatus::FAILED);
    expect_draft_error([&] { handle->read(); });
    EXPECT_FALSE(strategy->has_draft(0));
    EXPECT_TRUE(draft->is_requests_empty());
}

TEST_F(TestFastDraftHook, generate_rethrows_draft_failure) {
    draft->failure = std::make_exception_ptr(std::runtime_error(DRAFT_ERROR));

    expect_draft_error([&] { generate_one(); });
    EXPECT_TRUE(draft->is_requests_empty());
    // The main stays failed, so the next generate() gets the same error.
    expect_draft_error([&] { generate_one(); });
}

TEST_F(TestFastDraftHook, sampled_draft_carries_proposals) {
    build(MAIN_TOKEN);
    GenerationConfig config = make_config();
    config.do_sample = true;
    // One-hot logits still leave mass on other tokens after softmax; top_k 1 makes sampling deterministic.
    config.top_k = 1;
    config.rng_seed = 42;

    // The main sampler fails a sampled candidate without a draft proposal, so success shows proposals arrived.
    const std::vector<EncodedGenerationResult> results = generate_one(config);

    ASSERT_EQ(results.size(), 1u);
    EXPECT_EQ(results[0].m_generation_ids, std::vector<std::vector<int64_t>>{MAIN_OUTPUT});
    EXPECT_EQ(main->windows, (std::vector<Window>{{2, 2}}));
    EXPECT_EQ(strategy->perf_metrics().num_accepted_tokens, 2u);
}

class TestFastDraftHookWindows : public TestFastDraftHook, public testing::WithParamInterface<WindowsCase> {
protected:
    void SetUp() override {
        build(GetParam().draft_token);
    }
};

TEST_P(TestFastDraftHookWindows, metrics_sum_the_validated_windows) {
    const WindowsCase& param = GetParam();

    const std::vector<EncodedGenerationResult> results = generate_one();

    ASSERT_EQ(results.size(), 1u);
    EXPECT_EQ(results[0].m_generation_ids, std::vector<std::vector<int64_t>>{MAIN_OUTPUT});
    EXPECT_EQ(main->windows, param.windows);
    size_t num_candidates = 0;
    size_t num_accepted = 0;
    for (const Window& window : param.windows) {
        num_candidates += window.first;
        num_accepted += window.second;
    }
    const SDPerModelsPerfMetrics& metrics = strategy->perf_metrics();
    EXPECT_EQ(metrics.num_draft_tokens, num_candidates);
    EXPECT_EQ(metrics.num_accepted_tokens, num_accepted);
    EXPECT_EQ(metrics.main_model_metrics.raw_metrics.m_batch_sizes, param.main_batch_sizes);
}

// accept_all: after the window the request has 4 tokens, so no candidate fits before max_new_tokens.
// reject_all: the window bound shrinks with the tokens left, 2, 2, then 1.
INSTANTIATE_TEST_SUITE_P(Cases,
                         TestFastDraftHookWindows,
                         testing::Values(WindowsCase{"accept_all", MAIN_TOKEN, {{2, 2}}, {1, 3, 1}},
                                         WindowsCase{"reject_all",
                                                     OTHER_TOKEN,
                                                     {{2, 0}, {2, 0}, {1, 0}},
                                                     {1, 1, 1, 1, 1}}),
                         [](const testing::TestParamInfo<WindowsCase>& info) {
                             return std::string(info.param.name);
                         });

class TestFastDraftHookFailed : public TestFastDraftHook, public testing::WithParamInterface<FailedCase> {
protected:
    void SetUp() override {
        TestFastDraftHook::SetUp();
        draft->failure = std::make_exception_ptr(std::runtime_error(DRAFT_ERROR));
        handle = add(0);
        // The step that hits the draft failure; each probe checks what comes after it.
        assert_draft_error([this] {
            strategy->step();
        });
    }

    GenerationHandle handle;
};

TEST_P(TestFastDraftHookFailed, keeps_rethrowing_the_draft_error) {
    expect_draft_error([&] {
        switch (GetParam().probe) {
        case FailedProbe::STEP:
            strategy->step();
            break;
        case FailedProbe::HAS_NON_FINISHED_REQUESTS:
            static_cast<void>(strategy->has_non_finished_requests());
            break;
        case FailedProbe::ADD_REQUEST:
            add(1);
            break;
        case FailedProbe::READ:
            handle->read();
            break;
        }
    });
}

INSTANTIATE_TEST_SUITE_P(Cases,
                         TestFastDraftHookFailed,
                         testing::Values(FailedCase{"step", FailedProbe::STEP},
                                         FailedCase{"has_non_finished_requests",
                                                    FailedProbe::HAS_NON_FINISHED_REQUESTS},
                                         FailedCase{"add_request", FailedProbe::ADD_REQUEST},
                                         FailedCase{"read", FailedProbe::READ}),
                         [](const testing::TestParamInfo<FailedCase>& info) {
                             return std::string(info.param.name);
                         });

class TestFastDraftHookHiddenStates : public TestFastDraftHook, public testing::WithParamInterface<bool> {};

TEST_P(TestFastDraftHookHiddenStates, reports_the_constructor_choice) {
    const DraftPipelineHook hook(draft, DraftPipelineHook::Callbacks{}, std::function<void()>{}, GetParam());

    EXPECT_EQ(hook.needs_hidden_states(), GetParam());
}

INSTANTIATE_TEST_SUITE_P(Cases,
                         TestFastDraftHookHiddenStates,
                         testing::Bool(),
                         [](const testing::TestParamInfo<bool>& info) {
                             return std::string(info.param ? "on" : "off");
                         });

class TestFastDraftHookChunkedBatch : public TestFastDraftHook {
protected:
    static constexpr size_t CHUNKED_ASSISTANT_TOKENS = 3;
    static constexpr size_t CHUNKED_MAX_NEW_TOKENS = 12;
    // Next to the short request, the main prefills this prompt over several steps of at most 8 tokens.
    static constexpr size_t LONG_PROMPT_LEN = 24;

    void SetUp() override {}

    void build_chunked(ov::InferRequest draft_model) {
        SchedulerConfig config = make_scheduler_config();
        config.num_kv_blocks = 32;
        config.dynamic_split_fuse = true;
        main = std::make_shared<MainInstance>(compile_position_model(), config);
        draft = std::make_shared<DraftInstance>(std::move(draft_model), config);
        strategy = std::make_shared<Strategy>(main, draft);
    }

    static GenerationConfig chunked_config() {
        GenerationConfig config = make_config(CHUNKED_ASSISTANT_TOKENS, CHUNKED_MAX_NEW_TOKENS);
        config.ignore_eos = true;
        return config;
    }

    GenerationHandle add_prompt(uint64_t request_id, size_t prompt_len) {
        ov::Tensor input_ids(ov::element::i64, ov::Shape{prompt_len});
        std::fill_n(input_ids.data<int64_t>(), prompt_len, 1);
        return strategy->add_request(request_id, input_ids, chunked_config());
    }

    // Token j of a request follows position prompt_len + j - 1, which predicts (prompt_len + j) % vocab.
    static std::vector<int64_t> position_output(size_t prompt_len) {
        std::vector<int64_t> output;
        for (size_t j = 0; j < CHUNKED_MAX_NEW_TOKENS; ++j) {
            output.push_back(static_cast<int64_t>((prompt_len + j) % POSITION_VOCAB_SIZE));
        }
        return output;
    }
};

// The draft prefills the long prompt over fewer steps than the main and generates first, so its first token must
// survive the main prefill steps for the later windows to line up.
TEST_F(TestFastDraftHookChunkedBatch, chunked_request_accepts_full_windows) {
    // The draft is perfect: both models predict the next token from its position.
    build_chunked(compile_position_model());
    const GenerationHandle short_request = add_prompt(0, PROMPT.size());
    const GenerationHandle long_request = add_prompt(1, LONG_PROMPT_LEN);

    run_to_end();

    EXPECT_EQ(ids(short_request), position_output(PROMPT.size()));
    EXPECT_EQ(ids(long_request), position_output(LONG_PROMPT_LEN));
    ASSERT_FALSE(main->request_windows.at(0).empty());
    for (const Window& window : main->request_windows.at(0)) {
        EXPECT_EQ(window.second, window.first);
    }
    // The first window follows the first token, and the last one is cut to the two tokens left before
    // max_new_tokens.
    EXPECT_EQ(main->request_windows.at(1), (std::vector<Window>{{3, 3}, {3, 3}, {2, 2}}));
}

class TestFastDraftHookChunkBehind : public TestFastDraftHookChunkedBatch, public testing::WithParamInterface<bool> {};

// Alone, the draft prefills in step with the main, so it is one full chunk behind when the main gets its first
// token. The rest of the prompt and that token do not fit in one draft forward, so the draft samples its own first
// token and the main runs one step without candidates.
TEST_P(TestFastDraftHookChunkBehind, accepts_full_windows) {
    const bool is_first_draft_token_wrong = GetParam();
    build_chunked(is_first_draft_token_wrong ? compile_position_model(static_cast<int64_t>(LONG_PROMPT_LEN) - 1)
                                             : compile_position_model());
    const GenerationHandle request = add_prompt(0, LONG_PROMPT_LEN);

    run_to_end();

    EXPECT_EQ(ids(request), position_output(LONG_PROMPT_LEN));
    EXPECT_EQ(main->request_windows.at(0), (std::vector<Window>{{3, 3}, {3, 3}, {1, 1}}));
}

INSTANTIATE_TEST_SUITE_P(Cases,
                         TestFastDraftHookChunkBehind,
                         testing::Bool(),
                         [](const testing::TestParamInfo<bool>& info) {
                             return std::string(info.param ? "wrong_first_draft_token" : "right_first_draft_token");
                         });

TEST_F(TestFastDraftHookChunkedBatch, wrong_first_draft_token_is_replaced) {
    // The draft's first token for the long request, predicted from the last prompt position, disagrees with the
    // main's, so the sync after the prefill replaces it and the draft must line up again.
    build_chunked(compile_position_model(static_cast<int64_t>(LONG_PROMPT_LEN) - 1));
    const GenerationHandle short_request = add_prompt(0, PROMPT.size());
    const GenerationHandle long_request = add_prompt(1, LONG_PROMPT_LEN);

    run_to_end();

    EXPECT_EQ(ids(short_request), position_output(PROMPT.size()));
    EXPECT_EQ(ids(long_request), position_output(LONG_PROMPT_LEN));
    const std::vector<Window>& windows = main->request_windows.at(1);
    ASSERT_FALSE(windows.empty());
    EXPECT_EQ(windows.front().first, CHUNKED_ASSISTANT_TOKENS);
    for (const Window& window : windows) {
        EXPECT_EQ(window.second, window.first);
    }
}

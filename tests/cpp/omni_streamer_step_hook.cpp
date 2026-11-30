// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "omni/omni_streamer_step_hook.hpp"

#include <gtest/gtest.h>

#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "continuous_batching/pipeline_impl.hpp"
#include "continuous_batching/step_hook.hpp"
#include "helper.hpp"
#include "openvino/genai/continuous_batching_pipeline.hpp"
#include "openvino/genai/generation_config.hpp"
#include "openvino/genai/omni/streamer_base.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "sequence_group.hpp"
#include "utils.hpp"

using namespace ov::genai;

namespace {

constexpr size_t HIDDEN_SIZE = 2;
const std::vector<int64_t> PROMPT{11, 12, 13};

struct RecordedWrite {
    std::vector<int64_t> tokens;
    // The first value of each hidden row, which the tests set to the row's position.
    std::vector<float> hidden_rows;
    size_t prompt_length;
};

class RecordingStreamer : public OmniStreamerBase {
public:
    StreamingStatus write(const ov::AnyMap& data) override {
        if (throw_on_write) {
            throw std::runtime_error("injected write failure");
        }
        RecordedWrite recorded;
        recorded.tokens = data.at(omni_stream::tokens.name()).as<std::vector<int64_t>>();
        for (const auto& row : data.at(omni_stream::hidden_states.name()).as<std::vector<ov::Tensor>>()) {
            recorded.hidden_rows.push_back(row.data<const float>()[0]);
        }
        recorded.prompt_length = data.at(omni_stream::prompt_length.name()).as<size_t>();
        writes.push_back(recorded);
        return writes.size() > running_writes ? status : StreamingStatus::RUNNING;
    }

    void end() override {
        ++num_ends;
    }

    void abandon() override {
        ++num_abandons;
    }

    std::vector<int64_t> all_tokens() const {
        std::vector<int64_t> tokens;
        for (const auto& recorded : writes) {
            tokens.insert(tokens.end(), recorded.tokens.begin(), recorded.tokens.end());
        }
        return tokens;
    }

    std::vector<float> all_hidden_rows() const {
        std::vector<float> rows;
        for (const auto& recorded : writes) {
            rows.insert(rows.end(), recorded.hidden_rows.begin(), recorded.hidden_rows.end());
        }
        return rows;
    }

    std::vector<RecordedWrite> writes;
    StreamingStatus status = StreamingStatus::RUNNING;
    // How many writes return RUNNING before status is returned.
    size_t running_writes = 0;
    bool throw_on_write = false;
    size_t num_ends = 0;
    size_t num_abandons = 0;
};

ov::Tensor hidden_row(size_t position) {
    ov::Tensor row(ov::element::f32, {1, 1, HIDDEN_SIZE});
    std::fill_n(row.data<float>(), HIDDEN_SIZE, static_cast<float>(position));
    return row;
}

// A hooked request on a hand-built SequenceGroup that the tests advance the way the pipeline does.
struct HookedRequest {
    std::shared_ptr<RecordingStreamer> streamer = std::make_shared<RecordingStreamer>();
    SequenceGroup::Ptr group;

    Sequence::Ptr sequence() const {
        return group->get_sequences().front();
    }

    // Prefill computes the prompt rows and samples the first token; each later step computes the row of the
    // previous token and samples one more, so the last token never has a row.
    void step(int64_t token) {
        const auto& seq = sequence();
        const size_t next_row = PROMPT.size() + seq->get_generated_len();
        for (size_t position = seq->get_all_intermediate_hidden_states().size(); position < next_row; ++position) {
            seq->set_intermediate_hidden_state(position, hidden_row(position));
        }
        seq->append_token(token, 0.0f);
    }

    void finish() {
        sequence()->set_status(SequenceStatus::FINISHED);
    }
};

class TestOmniStreamerStepHook : public ::testing::Test {
protected:
    HookedRequest add_request() {
        HookedRequest request;
        ov::Tensor embeddings(ov::element::f32, {1, PROMPT.size(), HIDDEN_SIZE});
        std::fill_n(embeddings.data<float>(), embeddings.get_size(), 0.5f);
        ov::Tensor prompt_ids(ov::element::i64, {1, PROMPT.size()});
        std::copy(PROMPT.begin(), PROMPT.end(), prompt_ids.data<int64_t>());
        StepRequestInputs inputs{embeddings, prompt_ids, {}, std::nullopt};
        auto state = hook.before_add_request(inputs, std::make_shared<OmniStreamerPayload>(request.streamer));
        EXPECT_NE(state, nullptr);
        EXPECT_FALSE(inputs.position_ids.has_value());
        EXPECT_FALSE(inputs.sampling_overrides.suppressed_token_ids.has_value());

        GenerationConfig config;
        config.max_new_tokens = 16;
        request.group = std::make_shared<SequenceGroup>(0,
                                                        embeddings,
                                                        config,
                                                        std::nullopt,
                                                        std::nullopt,
                                                        std::nullopt,
                                                        prompt_ids);
        request.group->set_step_state(std::move(state));
        return request;
    }

    std::vector<IStepHook::RequestOutcome> sample(const std::vector<SequenceGroup::Ptr>& groups) {
        return hook.after_sampling(groups);
    }

    void remove(HookedRequest& request, GenerationStatus status) {
        auto state = request.group->take_step_state();
        hook.after_remove_request(*state, status);
    }

    OmniStreamerStepHook hook;
};

TEST_F(TestOmniStreamerStepHook, first_write_carries_prompt_and_prompt_rows) {
    auto request = add_request();
    request.step(21);
    sample({request.group});

    ASSERT_EQ(request.streamer->writes.size(), 1u);
    const auto& first = request.streamer->writes.front();
    EXPECT_EQ(first.tokens, (std::vector<int64_t>{11, 12, 13, 21}));
    EXPECT_EQ(first.hidden_rows, (std::vector<float>{0, 1, 2}));
    EXPECT_EQ(first.prompt_length, PROMPT.size());
}

TEST_F(TestOmniStreamerStepHook, later_writes_carry_only_new_tokens_and_rows) {
    auto request = add_request();
    request.step(21);
    sample({request.group});
    request.step(22);
    sample({request.group});

    ASSERT_EQ(request.streamer->writes.size(), 2u);
    const auto& second = request.streamer->writes.back();
    EXPECT_EQ(second.tokens, (std::vector<int64_t>{22}));
    EXPECT_EQ(second.hidden_rows, (std::vector<float>{3}));
    EXPECT_EQ(second.prompt_length, PROMPT.size());
}

TEST_F(TestOmniStreamerStepHook, last_token_has_no_hidden_row) {
    auto request = add_request();
    request.step(21);
    sample({request.group});
    request.step(22);
    request.finish();
    sample({request.group});
    remove(request, GenerationStatus::FINISHED);

    EXPECT_EQ(request.streamer->all_tokens(), (std::vector<int64_t>{11, 12, 13, 21, 22}));
    EXPECT_EQ(request.streamer->all_hidden_rows(), (std::vector<float>{0, 1, 2, 3}));
    EXPECT_EQ(request.streamer->num_ends, 1u);
    EXPECT_EQ(request.streamer->num_abandons, 0u);
}

TEST_F(TestOmniStreamerStepHook, takes_prompt_ids_from_token_inputs) {
    auto streamer = std::make_shared<RecordingStreamer>();
    ov::Tensor tokens(ov::element::i64, {1, PROMPT.size()});
    std::copy(PROMPT.begin(), PROMPT.end(), tokens.data<int64_t>());
    StepRequestInputs inputs{tokens, std::nullopt, {}, std::nullopt};
    auto state = hook.before_add_request(inputs, std::make_shared<OmniStreamerPayload>(streamer));
    ASSERT_NE(state, nullptr);
    hook.after_remove_request(*state, GenerationStatus::STOP);

    ASSERT_EQ(streamer->writes.size(), 1u);
    EXPECT_EQ(streamer->writes.front().tokens, PROMPT);
    EXPECT_EQ(streamer->num_ends, 1u);
}

TEST_F(TestOmniStreamerStepHook, takes_only_omni_streamer_payloads) {
    ov::Tensor tokens(ov::element::i64, {1, PROMPT.size()});
    std::copy(PROMPT.begin(), PROMPT.end(), tokens.data<int64_t>());
    StepRequestInputs inputs{tokens, std::nullopt, {}, std::nullopt};
    EXPECT_EQ(hook.before_add_request(inputs, nullptr), nullptr);
    EXPECT_THROW(hook.before_add_request(inputs, std::make_shared<StepRequestPayload>()), ov::Exception);
}

// after_sampling() never sees a prefill-only chunk, so the talker's prompt rows must be kept there too.
TEST_F(TestOmniStreamerStepHook, accumulates_in_prefill_and_sampling_steps) {
    auto request = add_request();
    request.group->schedule_tokens(1);
    ASSERT_FALSE(request.group->requires_sampling());
    EXPECT_EQ(hook.hidden_state_export(*request.group), HiddenStateExport::Accumulate);

    request.group->schedule_tokens(PROMPT.size());
    ASSERT_TRUE(request.group->requires_sampling());
    EXPECT_EQ(hook.hidden_state_export(*request.group), HiddenStateExport::Accumulate);
}

class TestOmniStreamerStepHookHoldback : public TestOmniStreamerStepHook {
protected:
    // A stop string two tokens long: prepare_notification() releases a token only once two more follow it.
    HookedRequest add_request_with_window() {
        auto request = add_request();
        request.group->set_stream_window_size(2);
        return request;
    }
};

TEST_F(TestOmniStreamerStepHookHoldback, releases_tokens_one_window_late) {
    auto request = add_request_with_window();
    request.step(21);
    sample({request.group});
    EXPECT_EQ(request.streamer->all_tokens(), PROMPT);
    request.step(22);
    sample({request.group});
    EXPECT_EQ(request.streamer->all_tokens(), PROMPT);
    request.step(23);
    sample({request.group});

    EXPECT_EQ(request.streamer->all_tokens(), (std::vector<int64_t>{11, 12, 13, 21}));
    // Hidden rows are never held back.
    EXPECT_EQ(request.streamer->all_hidden_rows(), (std::vector<float>{0, 1, 2, 3, 4}));
}

TEST_F(TestOmniStreamerStepHookHoldback, releases_everything_once_finished) {
    auto request = add_request_with_window();
    request.step(21);
    sample({request.group});
    request.step(22);
    request.finish();
    sample({request.group});

    EXPECT_EQ(request.streamer->all_tokens(), (std::vector<int64_t>{11, 12, 13, 21, 22}));
    remove(request, GenerationStatus::FINISHED);
    EXPECT_EQ(request.streamer->all_tokens(), (std::vector<int64_t>{11, 12, 13, 21, 22}));
    EXPECT_EQ(request.streamer->num_ends, 1u);
}

TEST_F(TestOmniStreamerStepHookHoldback, stop_writes_held_back_tokens_at_end) {
    auto request = add_request_with_window();
    request.step(21);
    sample({request.group});
    request.step(22);
    sample({request.group});
    remove(request, GenerationStatus::STOP);

    EXPECT_EQ(request.streamer->all_tokens(), (std::vector<int64_t>{11, 12, 13, 21, 22}));
    EXPECT_EQ(request.streamer->num_ends, 1u);
    EXPECT_EQ(request.streamer->num_abandons, 0u);
}

struct StatusCase {
    StreamingStatus streamer_status;
    std::optional<IStepHook::Ending> ending;
    // Whether the bridge is abandoned when the request is then removed with the ending's status, or as FINISHED.
    bool abandons;
};

class TestOmniStreamerStepHookStatus : public TestOmniStreamerStepHook,
                                       public ::testing::WithParamInterface<StatusCase> {};

TEST_P(TestOmniStreamerStepHookStatus, maps_streamer_status_to_outcome) {
    const auto& param = GetParam();
    auto request = add_request();
    request.streamer->status = param.streamer_status;
    request.step(21);
    const auto outcomes = sample({request.group});

    ASSERT_EQ(outcomes.size(), 1u);
    const auto& outcome = outcomes.front();
    EXPECT_FALSE(outcome.next_embedding.has_value());
    EXPECT_FALSE(outcome.position_ids.has_value());
    EXPECT_EQ(outcome.error, nullptr);
    ASSERT_EQ(outcome.ending.has_value(), param.ending.has_value());
    if (param.ending) {
        EXPECT_EQ(outcome.ending->status, param.ending->status);
        EXPECT_EQ(outcome.ending->reason, param.ending->reason);
    }

    remove(request, param.ending ? param.ending->status : GenerationStatus::FINISHED);
    EXPECT_EQ(request.streamer->num_abandons, param.abandons ? 1u : 0u);
    EXPECT_EQ(request.streamer->num_ends, param.abandons ? 0u : 1u);
}

INSTANTIATE_TEST_SUITE_P(
    OmniStreamerStepHook,
    TestOmniStreamerStepHookStatus,
    ::testing::Values(StatusCase{StreamingStatus::RUNNING, std::nullopt, false},
                      StatusCase{StreamingStatus::STOP,
                                 IStepHook::Ending{GenerationStatus::STOP, GenerationFinishReason::STOP},
                                 false},
                      StatusCase{StreamingStatus::TOOL_CALL_STOP,
                                 IStepHook::Ending{GenerationStatus::STOP, GenerationFinishReason::TOOL_CALL},
                                 false},
                      StatusCase{StreamingStatus::CANCEL,
                                 IStepHook::Ending{GenerationStatus::CANCEL, GenerationFinishReason::NONE},
                                 true}));

TEST_F(TestOmniStreamerStepHook, cancel_abandons_when_the_request_finished_anyway) {
    auto request = add_request();
    request.streamer->status = StreamingStatus::CANCEL;
    request.step(21);
    request.finish();
    request.sequence()->set_finish_reason(GenerationFinishReason::LENGTH);
    const auto outcomes = sample({request.group});
    remove(request, GenerationStatus::FINISHED);

    ASSERT_TRUE(outcomes.front().ending.has_value());
    EXPECT_EQ(outcomes.front().ending->status, GenerationStatus::CANCEL);
    EXPECT_EQ(outcomes.front().ending->reason, GenerationFinishReason::LENGTH);
    EXPECT_EQ(request.streamer->num_abandons, 1u);
    EXPECT_EQ(request.streamer->num_ends, 0u);
}

TEST_F(TestOmniStreamerStepHookHoldback, throwing_final_write_abandons) {
    auto request = add_request_with_window();
    request.step(21);
    sample({request.group});
    request.streamer->throw_on_write = true;

    EXPECT_THROW(remove(request, GenerationStatus::STOP), std::runtime_error);
    EXPECT_EQ(request.streamer->num_abandons, 1u);
    EXPECT_EQ(request.streamer->num_ends, 0u);
}

class TestOmniStreamerStepHookRemoval : public TestOmniStreamerStepHook,
                                        public ::testing::WithParamInterface<std::tuple<GenerationStatus, bool>> {};

TEST_P(TestOmniStreamerStepHookRemoval, ends_or_abandons_by_status) {
    const auto [status, ends] = GetParam();
    auto request = add_request();
    request.step(21);
    sample({request.group});
    remove(request, status);

    EXPECT_EQ(request.streamer->num_ends, ends ? 1u : 0u);
    EXPECT_EQ(request.streamer->num_abandons, ends ? 0u : 1u);
}

INSTANTIATE_TEST_SUITE_P(OmniStreamerStepHook,
                         TestOmniStreamerStepHookRemoval,
                         ::testing::Values(std::make_tuple(GenerationStatus::FINISHED, true),
                                           std::make_tuple(GenerationStatus::STOP, true),
                                           std::make_tuple(GenerationStatus::CANCEL, false),
                                           std::make_tuple(GenerationStatus::IGNORED, false),
                                           std::make_tuple(GenerationStatus::FAILED, false)));

TEST_F(TestOmniStreamerStepHook, throwing_write_fails_only_its_request) {
    auto failing = add_request();
    auto healthy = add_request();
    failing.streamer->throw_on_write = true;
    failing.step(21);
    healthy.step(31);
    const auto outcomes = sample({failing.group, healthy.group});

    ASSERT_EQ(outcomes.size(), 2u);
    EXPECT_NE(outcomes[0].error, nullptr);
    EXPECT_FALSE(outcomes[0].ending.has_value());
    EXPECT_EQ(outcomes[1].error, nullptr);
    EXPECT_FALSE(outcomes[1].ending.has_value());
    EXPECT_EQ(healthy.streamer->all_tokens(), (std::vector<int64_t>{11, 12, 13, 31}));

    remove(failing, GenerationStatus::FAILED);
    EXPECT_EQ(failing.streamer->num_abandons, 1u);
    EXPECT_EQ(failing.streamer->num_ends, 0u);
}

// Greedy always picks 7; 0 is never the argmax, so only max_new_tokens or the omni streamer ends a request.
const std::vector<float> LOGITS_ROW{0, 0, 0, 0, 0, 0, 0.5f, 1};
const std::vector<int64_t> PIPELINE_PROMPT{1, 2, 3};
constexpr int64_t SAMPLED_TOKEN = 7;
constexpr size_t MAX_NEW_TOKENS = 4;

GenerationConfig make_config() {
    auto config = utils::get_greedy_config();
    config.max_new_tokens = MAX_NEW_TOKENS;
    config.eos_token_id = 0;
    config.stop_token_ids = {0};
    return config;
}

ov::Tensor prompt_tensor() {
    ov::Tensor tensor(ov::element::i64, {1, PIPELINE_PROMPT.size()});
    std::copy(PIPELINE_PROMPT.begin(), PIPELINE_PROMPT.end(), tensor.data<int64_t>());
    return tensor;
}

class PassiveStepHook : public IStepHook {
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

}  // namespace

class TestOmniStreamerStepHookPipeline : public ::testing::Test, public ContinuousBatchingPipeline {
protected:
    class PipelineTestInstance : public ContinuousBatchingPipeline::ContinuousBatchingImpl {
    public:
        explicit PipelineTestInstance(const std::shared_ptr<IStepHook>& step_hook = nullptr,
                                      size_t max_num_batched_tokens = 16,
                                      bool enable_prefix_caching = false) {
            SchedulerConfig scheduler_config;
            scheduler_config.num_kv_blocks = 16;
            scheduler_config.max_num_batched_tokens = max_num_batched_tokens;
            scheduler_config.max_num_seqs = 4;
            scheduler_config.enable_prefix_caching = enable_prefix_caching;
            // The default tokenizer is empty, so initialize_pipeline must not ask it for the eos token.
            m_generation_config.eos_token_id = 0;
            initialize_pipeline(make_model(), scheduler_config, "CPU", {});
            if (step_hook) {
                set_step_hook(step_hook);
            }
        }

        ~PipelineTestInstance() override {
            drop_requests();
        }

        GenerationHandle add(std::shared_ptr<StepRequestPayload> step_payload, uint64_t request_id = 0) {
            return _add_request(request_id, prompt_tensor(), make_config(), std::nullopt, std::nullopt,
                                std::move(step_payload));
        }

        const std::vector<SequenceGroup::Ptr>& awaiting() const {
            return m_awaiting_requests;
        }

        bool has_step_hook() const {
            return m_step_hook != nullptr;
        }

        std::shared_ptr<IStepHook> step_hook() const {
            return m_step_hook;
        }

    private:
        // Both hidden outputs carry the fed token's id, so a test can tell which rows reached the streamer.
        static std::shared_ptr<ov::Model> make_model() {
            ov::ParameterVector parameters;
            const auto add_input =
                [&parameters](const std::string& name, const ov::element::Type& type, const ov::PartialShape& shape) {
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
            // One KV cache layer, so initialize_pipeline finds a KV cache to size blocks from.
            const ov::element::Type kv_cache_type = ov::Core().get_property("CPU", ov::hint::kv_cache_precision);
            const ov::PartialShape kv_cache_shape{ov::Dimension::dynamic(), 1, 32, 2};
            add_input("key_cache.0", kv_cache_type, kv_cache_shape);
            add_input("value_cache.0", kv_cache_type, kv_cache_shape);

            const auto ids = std::make_shared<ov::op::v0::Convert>(parameters[0], ov::element::f32);
            const auto column_shape = ov::op::v0::Constant::create(ov::element::i64, {3}, {-1, 1, 1});
            const auto hidden = std::make_shared<ov::op::v1::Reshape>(ids, column_shape, false);
            hidden->output(0).get_tensor().set_names({"hidden_states"});
            const auto intermediate = std::make_shared<ov::op::v1::Reshape>(ids, column_shape, false);
            intermediate->output(0).get_tensor().set_names({"intermediate_hidden_states"});
            const auto zeros = ov::op::v0::Constant::create(ov::element::f32, {1, 1, LOGITS_ROW.size()}, {0.0f});
            const auto bias = ov::op::v0::Constant::create(ov::element::f32, {1, 1, LOGITS_ROW.size()}, LOGITS_ROW);
            const auto logits =
                std::make_shared<ov::op::v1::Add>(std::make_shared<ov::op::v1::Multiply>(hidden, zeros), bias);
            logits->output(0).get_tensor().set_names({"logits"});
            // Consumes the cache inputs, as get_dummy_model in helper.cpp does.
            const auto kv_cache =
                std::make_shared<ov::op::v0::Concat>(ov::OutputVector{parameters[7], parameters[8]}, 1);
            return std::make_shared<ov::Model>(ov::OutputVector{logits, hidden, intermediate, kv_cache}, parameters);
        }
    };

    static std::vector<int64_t> expected_tokens(size_t num_generated) {
        std::vector<int64_t> tokens = PIPELINE_PROMPT;
        tokens.insert(tokens.end(), num_generated, SAMPLED_TOKEN);
        return tokens;
    }

    // The last generated token is never fed back, so it has no row.
    static std::vector<float> expected_rows(size_t num_generated) {
        std::vector<float> rows(PIPELINE_PROMPT.begin(), PIPELINE_PROMPT.end());
        rows.insert(rows.end(), num_generated - 1, static_cast<float>(SAMPLED_TOKEN));
        return rows;
    }

    static std::vector<float> row_values(const std::vector<ov::Tensor>& rows) {
        std::vector<float> values;
        for (const auto& row : rows) {
            values.push_back(row.data<const float>()[0]);
        }
        return values;
    }

    std::vector<EncodedGenerationResult> generate(PipelineTestInstance& pipeline) {
        return pipeline.generate_with_omni_streamer({prompt_tensor()}, {make_config()}, std::monostate{}, streamer);
    }

    std::shared_ptr<RecordingStreamer> streamer = std::make_shared<RecordingStreamer>();
};

TEST_F(TestOmniStreamerStepHookPipeline, generate_streams_every_token_and_ends) {
    PipelineTestInstance pipeline;
    const auto results = generate(pipeline);

    ASSERT_EQ(results.size(), 1u);
    EXPECT_EQ(results[0].m_status, GenerationStatus::FINISHED);
    EXPECT_EQ(results[0].m_generation_ids[0], std::vector<int64_t>(MAX_NEW_TOKENS, SAMPLED_TOKEN));
    EXPECT_EQ(streamer->all_tokens(), expected_tokens(MAX_NEW_TOKENS));
    EXPECT_EQ(streamer->all_hidden_rows(), expected_rows(MAX_NEW_TOKENS));
    EXPECT_EQ(streamer->writes.front().prompt_length, PIPELINE_PROMPT.size());
    EXPECT_EQ(streamer->num_ends, 1u);
    EXPECT_EQ(streamer->num_abandons, 0u);
}

TEST_F(TestOmniStreamerStepHookPipeline, cancel_in_the_last_step_cancels_the_request) {
    streamer->status = StreamingStatus::CANCEL;
    streamer->running_writes = MAX_NEW_TOKENS - 1;
    PipelineTestInstance pipeline;
    const auto results = generate(pipeline);

    ASSERT_EQ(results.size(), 1u);
    EXPECT_EQ(results[0].m_status, GenerationStatus::CANCEL);
    EXPECT_EQ(streamer->all_tokens(), expected_tokens(MAX_NEW_TOKENS));
    EXPECT_EQ(streamer->num_abandons, 1u);
    EXPECT_EQ(streamer->num_ends, 0u);
}

TEST_F(TestOmniStreamerStepHookPipeline, generate_without_omni_streamer_installs_no_hook) {
    PipelineTestInstance pipeline;
    const auto results = pipeline.generate({prompt_tensor()}, {make_config()}, std::monostate{});

    ASSERT_EQ(results.size(), 1u);
    EXPECT_EQ(results[0].m_generation_ids[0].size(), MAX_NEW_TOKENS);
    EXPECT_FALSE(pipeline.has_step_hook());
}

TEST_F(TestOmniStreamerStepHookPipeline, rejects_other_step_work_and_abandons_the_streamer) {
    const auto installed = std::make_shared<PassiveStepHook>();
    PipelineTestInstance pipeline(installed);

    expect_ov_failure_mentioning(capture_failure([this, &pipeline] {
                                     generate(pipeline);
                                 }),
                                 "cannot be combined with this model's step work");
    EXPECT_EQ(streamer->num_abandons, 1u);
    EXPECT_EQ(streamer->num_ends, 0u);
    EXPECT_TRUE(streamer->writes.empty());
    EXPECT_EQ(pipeline.step_hook(), installed);
}

TEST_F(TestOmniStreamerStepHookPipeline, second_set_step_hook_throws_and_keeps_the_first) {
    const auto first = std::make_shared<OmniStreamerStepHook>();
    PipelineTestInstance pipeline(first);

    expect_ov_failure_mentioning(capture_failure([&pipeline] {
                                     pipeline.set_step_hook(std::make_shared<PassiveStepHook>());
                                 }),
                                 "already installed");
    EXPECT_EQ(pipeline.step_hook(), first);
}

TEST_F(TestOmniStreamerStepHookPipeline, rejects_step_payloads_and_abandons_the_streamer) {
    PipelineTestInstance pipeline;

    EXPECT_THROW(pipeline.generate_with_omni_streamer({prompt_tensor()},
                                                      {make_config()},
                                                      std::monostate{},
                                                      streamer,
                                                      std::nullopt,
                                                      std::nullopt,
                                                      std::nullopt,
                                                      {std::make_shared<StepRequestPayload>()}),
                 ov::Exception);
    EXPECT_EQ(streamer->num_abandons, 1u);
    EXPECT_FALSE(pipeline.has_step_hook());
}

TEST_F(TestOmniStreamerStepHookPipeline, rejects_a_batch_and_abandons_the_streamer) {
    PipelineTestInstance pipeline;

    EXPECT_THROW(pipeline.generate_with_omni_streamer({prompt_tensor(), prompt_tensor()},
                                                      {make_config(), make_config()},
                                                      std::monostate{},
                                                      streamer),
                 ov::Exception);
    EXPECT_EQ(streamer->num_abandons, 1u);
    EXPECT_FALSE(pipeline.has_step_hook());
}

// The position ids check does not depend on the hook, so a rejected call must not leave one installed.
TEST_F(TestOmniStreamerStepHookPipeline, rejects_position_ids_without_installing_the_hook) {
    PipelineTestInstance pipeline;
    const std::vector<std::pair<ov::Tensor, std::optional<int64_t>>> position_ids{{prompt_tensor(), std::nullopt}};

    expect_ov_failure_mentioning(capture_failure([this, &pipeline, &position_ids] {
                                     pipeline.generate_with_omni_streamer({prompt_tensor()},
                                                                          {make_config()},
                                                                          std::monostate{},
                                                                          streamer,
                                                                          position_ids);
                                 }),
                                 "without an inputs embedder");
    EXPECT_EQ(streamer->num_abandons, 1u);
    EXPECT_FALSE(pipeline.has_step_hook());
}

TEST_F(TestOmniStreamerStepHookPipeline, set_step_hook_with_a_queued_request_throws) {
    PipelineTestInstance pipeline;
    const auto handle = pipeline.add(nullptr);

    expect_ov_failure_mentioning(capture_failure([&pipeline] {
                                     pipeline.set_step_hook(std::make_shared<PassiveStepHook>());
                                 }),
                                 "no requests");
    EXPECT_FALSE(pipeline.has_step_hook());
}

TEST_F(TestOmniStreamerStepHookPipeline, chunked_prefill_keeps_every_prompt_row) {
    PipelineTestInstance pipeline(nullptr, /*max_num_batched_tokens=*/2);
    generate(pipeline);

    EXPECT_EQ(streamer->all_tokens(), expected_tokens(MAX_NEW_TOKENS));
    EXPECT_EQ(streamer->all_hidden_rows(), expected_rows(MAX_NEW_TOKENS));
    EXPECT_EQ(streamer->num_ends, 1u);
}

TEST_F(TestOmniStreamerStepHookPipeline, prefix_cache_hit_keeps_every_prompt_row) {
    PipelineTestInstance pipeline(nullptr, /*max_num_batched_tokens=*/64, /*enable_prefix_caching=*/true);
    // Longer than one 32-token CPU KV block, so the second call restores a cached block; ids stay below SAMPLED_TOKEN.
    std::vector<int64_t> prompt(40);
    for (size_t i = 0; i < prompt.size(); ++i) {
        prompt[i] = static_cast<int64_t>(1 + i % 6);
    }
    ov::Tensor prompt_ids(ov::element::i64, {1, prompt.size()});
    std::copy(prompt.begin(), prompt.end(), prompt_ids.data<int64_t>());
    pipeline.generate_with_omni_streamer({prompt_ids}, {make_config()}, std::monostate{}, streamer);
    const auto second = std::make_shared<RecordingStreamer>();
    const auto results = pipeline.generate_with_omni_streamer({prompt_ids}, {make_config()}, std::monostate{}, second);

    // Without a hit the rows come from prefill and the test would pass whatever the restore path does.
    const size_t cpu_kv_block_size = 32;
    ASSERT_EQ(results.size(), 1u);
    EXPECT_EQ(results[0].perf_metrics.num_prefix_cache_hit_tokens, cpu_kv_block_size);
    std::vector<float> rows(prompt.begin(), prompt.end());
    rows.insert(rows.end(), MAX_NEW_TOKENS - 1, static_cast<float>(SAMPLED_TOKEN));
    EXPECT_EQ(streamer->all_hidden_rows(), rows);
    EXPECT_EQ(second->all_hidden_rows(), rows);
    EXPECT_EQ(second->num_ends, 1u);
}

TEST_F(TestOmniStreamerStepHookPipeline, installed_hook_serves_later_calls) {
    PipelineTestInstance pipeline;
    generate(pipeline);
    const auto installed = pipeline.step_hook();
    ASSERT_NE(installed, nullptr);
    const auto second = std::make_shared<RecordingStreamer>();
    pipeline.generate_with_omni_streamer({prompt_tensor()}, {make_config()}, std::monostate{}, second);
    const auto plain = pipeline.generate({prompt_tensor()}, {make_config()}, std::monostate{});

    EXPECT_EQ(pipeline.step_hook(), installed);
    EXPECT_EQ(second->all_tokens(), expected_tokens(MAX_NEW_TOKENS));
    EXPECT_EQ(second->all_hidden_rows(), expected_rows(MAX_NEW_TOKENS));
    EXPECT_EQ(second->num_ends, 1u);
    EXPECT_EQ(streamer->num_ends, 1u);
    EXPECT_EQ(plain[0].m_generation_ids[0].size(), MAX_NEW_TOKENS);
}

TEST_F(TestOmniStreamerStepHookPipeline, plain_generate_after_streaming_exports_nothing) {
    PipelineTestInstance pipeline;
    generate(pipeline);
    const auto plain = pipeline.generate({prompt_tensor()}, {make_config()}, std::monostate{});

    EXPECT_EQ(streamer->all_hidden_rows(), expected_rows(MAX_NEW_TOKENS));
    ASSERT_EQ(plain.size(), 1u);
    ASSERT_EQ(plain[0].m_intermediate_hidden_states.size(), 1u);
    EXPECT_TRUE(plain[0].m_intermediate_hidden_states[0].empty());
}

TEST_F(TestOmniStreamerStepHookPipeline, omni_outputs_request_keeps_every_row_without_a_hook) {
    PipelineTestInstance pipeline;
    auto omni_config = make_config();
    omni_config.return_omni_outputs = true;
    const auto results =
        pipeline.generate({prompt_tensor(), prompt_tensor()}, {omni_config, make_config()}, std::monostate{});

    EXPECT_FALSE(pipeline.has_step_hook());
    ASSERT_EQ(results.size(), 2u);
    ASSERT_EQ(results[0].m_intermediate_hidden_states.size(), 1u);
    ASSERT_EQ(results[1].m_intermediate_hidden_states.size(), 1u);
    EXPECT_EQ(row_values(results[0].m_intermediate_hidden_states[0]), expected_rows(MAX_NEW_TOKENS));
    EXPECT_TRUE(results[1].m_intermediate_hidden_states[0].empty());
}

TEST_F(TestOmniStreamerStepHookPipeline, throwing_write_fails_the_call_and_abandons) {
    streamer->throw_on_write = true;
    PipelineTestInstance pipeline;

    EXPECT_THROW(generate(pipeline), std::exception);
    EXPECT_EQ(streamer->num_abandons, 1u);
    EXPECT_EQ(streamer->num_ends, 0u);
    EXPECT_FALSE(pipeline.has_non_finished_requests());
}

TEST_F(TestOmniStreamerStepHookPipeline, added_request_streams_through_installed_hook) {
    PipelineTestInstance pipeline(std::make_shared<OmniStreamerStepHook>());
    const auto handle = pipeline.add(std::make_shared<OmniStreamerPayload>(streamer));
    while (pipeline.has_non_finished_requests()) {
        pipeline.step();
    }

    EXPECT_EQ(handle->get_status(), GenerationStatus::FINISHED);
    EXPECT_EQ(streamer->all_tokens(), expected_tokens(MAX_NEW_TOKENS));
    EXPECT_EQ(streamer->all_hidden_rows(), expected_rows(MAX_NEW_TOKENS));
    EXPECT_EQ(streamer->num_ends, 1u);
    EXPECT_EQ(streamer->num_abandons, 0u);
}

TEST_F(TestOmniStreamerStepHookPipeline, plain_request_beside_a_streaming_one_exports_nothing) {
    PipelineTestInstance pipeline(std::make_shared<OmniStreamerStepHook>());
    const auto streaming = pipeline.add(std::make_shared<OmniStreamerPayload>(streamer));
    const auto plain_handle = pipeline.add(nullptr, /*request_id=*/1);
    const auto plain = pipeline.awaiting().back()->get_sequences().front();
    while (pipeline.has_non_finished_requests()) {
        pipeline.step();
    }

    EXPECT_EQ(streaming->get_status(), GenerationStatus::FINISHED);
    EXPECT_EQ(plain_handle->get_status(), GenerationStatus::FINISHED);
    EXPECT_EQ(streamer->all_hidden_rows(), expected_rows(MAX_NEW_TOKENS));
    EXPECT_FALSE(static_cast<bool>(plain->get_hidden_state()));
    EXPECT_TRUE(plain->get_all_intermediate_hidden_states().empty());
}

struct PipelineStatusCase {
    StreamingStatus streamer_status;
    GenerationStatus request_status;
    GenerationFinishReason finish_reason;
    bool abandons;
};

class TestOmniStreamerStepHookPipelineStatus : public TestOmniStreamerStepHookPipeline,
                                               public ::testing::WithParamInterface<PipelineStatusCase> {
protected:
    // The status comes with the second write, after two generated tokens.
    void SetUp() override {
        streamer->status = GetParam().streamer_status;
        streamer->running_writes = 1;
    }

    void expect_streamer_outcome() const {
        const auto& param = GetParam();
        EXPECT_EQ(streamer->all_tokens(), expected_tokens(2));
        EXPECT_EQ(streamer->all_hidden_rows(), expected_rows(2));
        EXPECT_EQ(streamer->num_abandons, param.abandons ? 1u : 0u);
        EXPECT_EQ(streamer->num_ends, param.abandons ? 0u : 1u);
    }
};

TEST_P(TestOmniStreamerStepHookPipelineStatus, generate_applies_streamer_status) {
    const auto& param = GetParam();
    PipelineTestInstance pipeline;
    const auto results = generate(pipeline);

    ASSERT_EQ(results.size(), 1u);
    EXPECT_EQ(results[0].m_status, param.request_status);
    if (param.request_status == GenerationStatus::STOP) {
        ASSERT_EQ(results[0].m_finish_reasons.size(), 1u);
        EXPECT_EQ(results[0].m_finish_reasons[0], param.finish_reason);
    }
    expect_streamer_outcome();
}

TEST_P(TestOmniStreamerStepHookPipelineStatus, step_applies_streamer_status) {
    PipelineTestInstance pipeline(std::make_shared<OmniStreamerStepHook>());
    const auto handle = pipeline.add(std::make_shared<OmniStreamerPayload>(streamer));
    while (pipeline.has_non_finished_requests()) {
        pipeline.step();
    }

    EXPECT_EQ(handle->get_status(), GetParam().request_status);
    expect_streamer_outcome();
}

INSTANTIATE_TEST_SUITE_P(
    OmniStreamerStepHook,
    TestOmniStreamerStepHookPipelineStatus,
    ::testing::Values(
        PipelineStatusCase{StreamingStatus::STOP, GenerationStatus::STOP, GenerationFinishReason::STOP, false},
        PipelineStatusCase{StreamingStatus::TOOL_CALL_STOP,
                           GenerationStatus::STOP,
                           GenerationFinishReason::TOOL_CALL,
                           false},
        PipelineStatusCase{StreamingStatus::CANCEL, GenerationStatus::CANCEL, GenerationFinishReason::NONE, true}));

// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "omni/omni_streamer_step_hook.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "continuous_batching/step_hook.hpp"
#include "openvino/genai/generation_config.hpp"
#include "openvino/genai/omni/streamer_base.hpp"
#include "sequence_group.hpp"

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
        return status;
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
        request.sequence()->set_accumulate_hidden_states(true);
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

}  // namespace

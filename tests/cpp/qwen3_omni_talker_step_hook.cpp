// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <functional>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "continuous_batching/step_hook.hpp"
#include "sequence_group.hpp"
#include "utils.hpp"
#include "visual_language/qwen3_omni/talker_step_hook.hpp"

using namespace ov::genai;

namespace {

constexpr size_t HIDDEN_SIZE = 4;
constexpr size_t PROMPT_LEN = 3;
constexpr int64_t CODEC_EOS = 99;
constexpr size_t OTHER_CODES = 2;

// The other codes of a frame are rng draws, so a test can tell whose rng a frame used.
class FakeFrameModel : public Qwen3OmniTalkerFrameModel {
public:
    struct Call {
        std::vector<float> hidden_row;
        int64_t first_code;
        float cp_temperature;
        size_t cp_top_k;
    };

    const std::vector<int64_t>& talker_suppress_tokens() const override {
        return suppress_tokens;
    }

    std::pair<std::vector<int64_t>, ov::Tensor> predict_codes(const ov::Tensor& talker_hidden_state,
                                                              int64_t first_code,
                                                              float cp_temperature,
                                                              size_t cp_top_k,
                                                              std::mt19937& rng) override {
        const float* hidden = talker_hidden_state.data<const float>();
        calls.push_back({std::vector<float>(hidden, hidden + HIDDEN_SIZE), first_code, cp_temperature, cp_top_k});
        std::vector<int64_t> codes;
        for (size_t i = 0; i < OTHER_CODES; ++i) {
            codes.push_back(static_cast<int64_t>(rng() % 1000));
        }
        // One buffer for every call, as in Qwen3OmniSpeechPipeline, so a kept view would change.
        for (size_t i = 0; i < HIDDEN_SIZE; ++i) {
            m_sum.data<float>()[i] = static_cast<float>(first_code) + hidden[i];
        }
        return {codes, m_sum};
    }

    std::vector<int64_t> suppress_tokens{5, 6, 98};
    std::vector<Call> calls;

private:
    ov::Tensor m_sum{ov::element::f32, {1, 1, HIDDEN_SIZE}};
};

std::vector<int64_t> expected_other_codes(std::mt19937& rng) {
    std::vector<int64_t> codes;
    for (size_t i = 0; i < OTHER_CODES; ++i) {
        codes.push_back(static_cast<int64_t>(rng() % 1000));
    }
    return codes;
}

ov::Tensor filled_row(float first_value) {
    ov::Tensor row(ov::element::f32, {1, 1, HIDDEN_SIZE});
    for (size_t i = 0; i < HIDDEN_SIZE; ++i) {
        row.data<float>()[i] = first_value + static_cast<float>(i);
    }
    return row;
}

std::vector<float> values(const ov::Tensor& tensor) {
    return std::vector<float>(tensor.data<const float>(), tensor.data<const float>() + tensor.get_size());
}

std::shared_ptr<Qwen3OmniTalkerPayload> make_payload(size_t max_frames = 8, size_t rng_seed = 42) {
    auto payload = std::make_shared<Qwen3OmniTalkerPayload>();
    payload->talker_input = ov::Tensor(ov::element::f32, {1, PROMPT_LEN, HIDDEN_SIZE});
    for (size_t i = 0; i < payload->talker_input.get_size(); ++i) {
        payload->talker_input.data<float>()[i] = static_cast<float>(i);
    }
    payload->cp_temperature = 0.5f;
    payload->cp_top_k = 3;
    payload->codec_eos_token_id = CODEC_EOS;
    payload->max_frames = max_frames;
    payload->rng_seed = rng_seed;
    return payload;
}

void expect_error_mentioning(const IStepHook::RequestOutcome& outcome, const std::string& message_part) {
    ASSERT_TRUE(outcome.error);
    EXPECT_FALSE(outcome.next_embedding);
    EXPECT_FALSE(outcome.position_ids);
    EXPECT_FALSE(outcome.ending);
    try {
        std::rethrow_exception(outcome.error);
    } catch (const ov::Exception& error) {
        EXPECT_NE(std::string{error.what()}.find(message_part), std::string::npos) << error.what();
    } catch (...) {
        FAIL() << "Expected an ov::Exception";
    }
}

}  // namespace

class TestQwen3OmniTalkerStepHook : public testing::Test {
protected:
    struct Request {
        std::shared_ptr<Qwen3OmniTalkerPayload> payload;
        SequenceGroup::Ptr group;
        StepRequestInputs inputs;
    };

    Request add(std::shared_ptr<Qwen3OmniTalkerPayload> payload) {
        StepRequestInputs inputs{ov::Tensor(ov::element::i64, {1, 1}), std::nullopt, {}, std::nullopt};
        auto state = m_hook.before_add_request(inputs, payload);
        EXPECT_NE(state, nullptr);
        auto group = std::make_shared<SequenceGroup>(m_next_request_id++, TokenIds{1}, utils::get_greedy_config());
        group->set_step_state(std::move(state));
        return {std::move(payload), std::move(group), std::move(inputs)};
    }

    // The sampler's part of a step: the first code and the hidden rows of the scheduled tokens, the last one counts.
    static void sample(const Request& request, int64_t first_code, float hidden_value) {
        const auto& sequence = request.group->get_sequences().front();
        sequence->append_token(first_code, 0.0f);
        ov::Tensor hidden(ov::element::f32, {2, HIDDEN_SIZE});
        for (size_t i = 0; i < HIDDEN_SIZE; ++i) {
            hidden.data<float>()[i] = -1.0f;
            hidden.data<float>()[HIDDEN_SIZE + i] = hidden_value + static_cast<float>(i);
        }
        sequence->update_hidden_state(hidden);
    }

    IStepHook::RequestOutcome step(const Request& request) {
        auto outcomes = m_hook.after_sampling({request.group});
        EXPECT_EQ(outcomes.size(), 1);
        return outcomes.front();
    }

    // A frame that goes on: the row handed over before the step, then the first code.
    IStepHook::RequestOutcome step_frame(const Request& request, int64_t first_code, float row_value) {
        request.payload->set_next_trailing_row(filled_row(row_value));
        sample(request, first_code, 10.0f);
        return step(request);
    }

    void remove(const Request& request, GenerationStatus status) {
        m_hook.after_remove_request(*request.group->get_step_state(), request.group, status);
    }

    FakeFrameModel m_model;
    Qwen3OmniTalkerStepHook m_hook{m_model};
    uint64_t m_next_request_id = 0;
};

TEST_F(TestQwen3OmniTalkerStepHook, prefill_takes_talker_input_positions_and_suppression) {
    const auto request = add(make_payload());

    EXPECT_EQ(request.inputs.inputs.data(), request.payload->talker_input.data());
    ASSERT_TRUE(request.inputs.position_ids);
    EXPECT_EQ(request.inputs.position_ids->get_shape(), ov::Shape({1, PROMPT_LEN}));
    const auto* positions = request.inputs.position_ids->data<const int64_t>();
    EXPECT_EQ(std::vector<int64_t>(positions, positions + PROMPT_LEN), (std::vector<int64_t>{0, 1, 2}));
    EXPECT_EQ(request.inputs.sampling_overrides.suppressed_token_ids, (std::set<int64_t>{5, 6, 98}));
}

TEST_F(TestQwen3OmniTalkerStepHook, request_without_payload_is_untouched) {
    StepRequestInputs inputs{ov::Tensor(ov::element::i64, {1, 1}), std::nullopt, {}, std::nullopt};

    EXPECT_EQ(m_hook.before_add_request(inputs, nullptr), nullptr);
    EXPECT_FALSE(inputs.position_ids);
    EXPECT_FALSE(inputs.sampling_overrides.suppressed_token_ids);
}

TEST_F(TestQwen3OmniTalkerStepHook, next_input_is_code_sum_plus_handed_over_row) {
    const auto request = add(make_payload());
    std::mt19937 rng(42);

    for (size_t frame = 0; frame < 2; ++frame) {
        const int64_t first_code = 7 + static_cast<int64_t>(frame);
        const auto outcome = step_frame(request, first_code, 100.0f * static_cast<float>(frame + 1));

        ASSERT_TRUE(outcome.next_embedding && outcome.position_ids) << frame;
        EXPECT_FALSE(outcome.ending);
        // Code sum first_code + hidden row 10 + i, row (frame + 1) * 100 + i.
        std::vector<float> expected;
        for (size_t i = 0; i < HIDDEN_SIZE; ++i) {
            expected.push_back(static_cast<float>(first_code) + 10.0f + static_cast<float>(i) +
                               100.0f * static_cast<float>(frame + 1) + static_cast<float>(i));
        }
        EXPECT_EQ(values(*outcome.next_embedding), expected) << frame;
        EXPECT_EQ(outcome.position_ids->get_shape(), ov::Shape({1, 1}));
        EXPECT_EQ(outcome.position_ids->data<const int64_t>()[0], static_cast<int64_t>(PROMPT_LEN + frame));

        std::vector<int64_t> expected_frame{first_code};
        const auto others = expected_other_codes(rng);
        expected_frame.insert(expected_frame.end(), others.begin(), others.end());
        EXPECT_EQ(request.payload->codes.at(frame), expected_frame);
    }
    ASSERT_EQ(m_model.calls.size(), 2);
    EXPECT_EQ(m_model.calls[1].hidden_row, (std::vector<float>{10, 11, 12, 13}));
    EXPECT_EQ(m_model.calls[1].first_code, 8);
    EXPECT_EQ(m_model.calls[1].cp_temperature, 0.5f);
    EXPECT_EQ(m_model.calls[1].cp_top_k, 3);
}

struct EndingCase {
    std::string name;
    size_t max_frames;
    int64_t second_code;
    GenerationFinishReason reason;
    size_t frames;
};

class TestQwen3OmniTalkerStepHookEnding : public TestQwen3OmniTalkerStepHook,
                                          public testing::WithParamInterface<EndingCase> {};

// The ending frame gets no trailing row: as in the stateful talker, it needs no next input.
TEST_P(TestQwen3OmniTalkerStepHookEnding, ends_without_next_input) {
    const auto request = add(make_payload(GetParam().max_frames));
    ASSERT_TRUE(step_frame(request, 7, 100.0f).next_embedding);

    sample(request, GetParam().second_code, 10.0f);
    const auto outcome = step(request);

    ASSERT_TRUE(outcome.ending);
    EXPECT_EQ(outcome.ending->status, GenerationStatus::FINISHED);
    EXPECT_EQ(outcome.ending->reason, GetParam().reason);
    EXPECT_FALSE(outcome.next_embedding);
    EXPECT_FALSE(outcome.error);
    EXPECT_EQ(request.payload->codes.size(), GetParam().frames);
    EXPECT_EQ(m_model.calls.size(), GetParam().frames);
}

INSTANTIATE_TEST_SUITE_P(StepHook,
                         TestQwen3OmniTalkerStepHookEnding,
                         testing::Values(EndingCase{"codec_eos", 8, CODEC_EOS, GenerationFinishReason::STOP, 1},
                                         EndingCase{"frame_cap", 2, 8, GenerationFinishReason::LENGTH, 2}),
                         [](const testing::TestParamInfo<EndingCase>& info) {
                             return info.param.name;
                         });

TEST_F(TestQwen3OmniTalkerStepHook, frame_the_sampler_finished_needs_no_next_input) {
    const auto request = add(make_payload());
    sample(request, 7, 10.0f);
    request.group->get_sequences().front()->set_status(SequenceStatus::FINISHED);

    const auto outcome = step(request);

    EXPECT_FALSE(outcome.next_embedding);
    EXPECT_FALSE(outcome.ending);
    EXPECT_FALSE(outcome.error);
    EXPECT_EQ(request.payload->codes.size(), 1);
}

TEST_F(TestQwen3OmniTalkerStepHook, missing_row_fails_only_that_request) {
    const auto with_row = add(make_payload());
    const auto without_row = add(make_payload());
    with_row.payload->set_next_trailing_row(filled_row(100.0f));
    sample(with_row, 7, 10.0f);
    sample(without_row, 7, 10.0f);

    const auto outcomes = m_hook.after_sampling({with_row.group, without_row.group});

    ASSERT_EQ(outcomes.size(), 2);
    EXPECT_TRUE(outcomes[0].next_embedding && outcomes[0].position_ids);
    EXPECT_FALSE(outcomes[0].error);
    expect_error_mentioning(outcomes[1], "has no trailing row");
}

TEST_F(TestQwen3OmniTalkerStepHook, each_row_serves_one_frame) {
    const auto request = add(make_payload());
    ASSERT_TRUE(step_frame(request, 7, 100.0f).next_embedding);

    sample(request, 8, 10.0f);
    expect_error_mentioning(step(request), "has no trailing row");
}

TEST_F(TestQwen3OmniTalkerStepHook, frame_out_of_step_with_sequence_fails) {
    const auto request = add(make_payload());
    request.payload->set_next_trailing_row(filled_row(100.0f));
    request.group->get_sequences().front()->append_token(7, 0.0f);
    sample(request, 8, 10.0f);

    expect_error_mentioning(step(request), "out of step");
}

TEST_F(TestQwen3OmniTalkerStepHook, row_waits_until_a_frame_takes_it) {
    const auto request = add(make_payload());
    request.payload->set_next_trailing_row(filled_row(100.0f));
    EXPECT_TRUE(request.payload->has_next_trailing_row());

    sample(request, 7, 10.0f);
    ASSERT_TRUE(step(request).next_embedding);

    EXPECT_FALSE(request.payload->has_next_trailing_row());
}

struct BadRequestCase {
    std::string name;
    std::function<void(Qwen3OmniTalkerPayload&, StepRequestInputs&)> spoil;
};

class TestQwen3OmniTalkerStepHookBadRequest : public TestQwen3OmniTalkerStepHook,
                                              public testing::WithParamInterface<BadRequestCase> {};

TEST_P(TestQwen3OmniTalkerStepHookBadRequest, is_rejected) {
    const auto payload = make_payload();
    StepRequestInputs inputs{ov::Tensor(ov::element::i64, {1, 1}), std::nullopt, {}, std::nullopt};
    GetParam().spoil(*payload, inputs);

    EXPECT_THROW(m_hook.before_add_request(inputs, payload), ov::Exception);
}

INSTANTIATE_TEST_SUITE_P(
    StepHook,
    TestQwen3OmniTalkerStepHookBadRequest,
    testing::Values(BadRequestCase{"no_frames",
                                   [](Qwen3OmniTalkerPayload& payload, StepRequestInputs&) {
                                       payload.max_frames = 0;
                                   }},
                    BadRequestCase{"used_payload",
                                   [](Qwen3OmniTalkerPayload& payload, StepRequestInputs&) {
                                       payload.codes.push_back({7});
                                   }},
                    BadRequestCase{"prompt_ids",
                                   [](Qwen3OmniTalkerPayload&, StepRequestInputs& inputs) {
                                       inputs.prompt_ids = ov::Tensor(ov::element::i64, {1, PROMPT_LEN});
                                   }},
                    BadRequestCase{"empty_input",
                                   [](Qwen3OmniTalkerPayload& payload, StepRequestInputs&) {
                                       payload.talker_input = ov::Tensor(ov::element::f32, {1, 0, HIDDEN_SIZE});
                                   }}),
    [](const testing::TestParamInfo<BadRequestCase>& info) {
        return info.param.name;
    });

struct BadRowCase {
    std::string name;
    std::function<void(Qwen3OmniTalkerPayload&)> hand_over;
};

class TestQwen3OmniTalkerStepHookBadRow : public TestQwen3OmniTalkerStepHook,
                                          public testing::WithParamInterface<BadRowCase> {};

TEST_P(TestQwen3OmniTalkerStepHookBadRow, is_rejected) {
    const auto payload = make_payload();

    EXPECT_THROW(GetParam().hand_over(*payload), ov::Exception);
}

INSTANTIATE_TEST_SUITE_P(
    StepHook,
    TestQwen3OmniTalkerStepHookBadRow,
    testing::Values(BadRowCase{"wrong_size",
                               [](Qwen3OmniTalkerPayload& payload) {
                                   payload.set_next_trailing_row(ov::Tensor(ov::element::f32, {1, 1, HIDDEN_SIZE + 1}));
                               }},
                    BadRowCase{"wrong_type",
                               [](Qwen3OmniTalkerPayload& payload) {
                                   payload.set_next_trailing_row(ov::Tensor(ov::element::f16, {1, 1, HIDDEN_SIZE}));
                               }},
                    BadRowCase{"row_still_waiting",
                               [](Qwen3OmniTalkerPayload& payload) {
                                   payload.set_next_trailing_row(filled_row(1.0f));
                                   payload.set_next_trailing_row(filled_row(2.0f));
                               }}),
    [](const testing::TestParamInfo<BadRowCase>& info) {
        return info.param.name;
    });

TEST_F(TestQwen3OmniTalkerStepHook, requests_keep_separate_rng_and_codes) {
    const auto first = add(make_payload(8, /*rng_seed=*/1));
    const auto second = add(make_payload(8, /*rng_seed=*/2));
    std::mt19937 first_rng(1);
    std::mt19937 second_rng(2);

    for (size_t frame = 0; frame < 3; ++frame) {
        first.payload->set_next_trailing_row(filled_row(0.0f));
        second.payload->set_next_trailing_row(filled_row(0.0f));
        sample(first, 7, 10.0f);
        sample(second, 20, 10.0f);
        const auto outcomes = m_hook.after_sampling({first.group, second.group});
        ASSERT_TRUE(outcomes[0].next_embedding && outcomes[1].next_embedding) << frame;
        // The model reuses one buffer for the code sum, so each next input must be a copy taken in its own frame.
        EXPECT_EQ(values(*outcomes[0].next_embedding), (std::vector<float>{17, 19, 21, 23})) << frame;
        EXPECT_EQ(values(*outcomes[1].next_embedding), (std::vector<float>{30, 32, 34, 36})) << frame;
    }

    ASSERT_EQ(first.payload->codes.size(), 3);
    ASSERT_EQ(second.payload->codes.size(), 3);
    for (size_t frame = 0; frame < 3; ++frame) {
        auto first_expected = expected_other_codes(first_rng);
        first_expected.insert(first_expected.begin(), 7);
        auto second_expected = expected_other_codes(second_rng);
        second_expected.insert(second_expected.begin(), 20);
        EXPECT_EQ(first.payload->codes[frame], first_expected) << frame;
        EXPECT_EQ(second.payload->codes[frame], second_expected) << frame;
    }
}

struct RemovalCase {
    GenerationStatus status;
    bool truncated;
};

class TestQwen3OmniTalkerStepHookRemoval : public TestQwen3OmniTalkerStepHook,
                                           public testing::WithParamInterface<RemovalCase> {};

TEST_P(TestQwen3OmniTalkerStepHookRemoval, marks_result_by_status) {
    const auto request = add(make_payload());
    ASSERT_TRUE(step_frame(request, 7, 100.0f).next_embedding);
    const auto calls = m_model.calls.size();

    remove(request, GetParam().status);

    ASSERT_TRUE(request.payload->truncated);
    EXPECT_EQ(*request.payload->truncated, GetParam().truncated);
    EXPECT_EQ(request.payload->codes.size(), 1);
    EXPECT_EQ(m_model.calls.size(), calls);
}

INSTANTIATE_TEST_SUITE_P(StepHook,
                         TestQwen3OmniTalkerStepHookRemoval,
                         testing::Values(RemovalCase{GenerationStatus::FINISHED, false},
                                         RemovalCase{GenerationStatus::STOP, false},
                                         RemovalCase{GenerationStatus::CANCEL, true},
                                         RemovalCase{GenerationStatus::FAILED, true},
                                         RemovalCase{GenerationStatus::IGNORED, true}));

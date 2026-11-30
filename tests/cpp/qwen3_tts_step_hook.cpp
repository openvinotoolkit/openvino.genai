// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "speech_generation/qwen3_tts/qwen3_tts_step_hook.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <random>
#include <set>
#include <tuple>
#include <vector>

#include "sequence_group.hpp"

using namespace ov::genai;

namespace {

constexpr size_t HIDDEN_SIZE = 4;
constexpr size_t PREFILL_LEN = 5;
constexpr int64_t EOS = 9;
constexpr int64_t THROWING_TOKEN = 8;

// Codes of a frame: code 0, an rng draw and the first value of past_hidden, so tests see both inputs and the rng.
class FakeFrameCodec : public Qwen3TTSFrameCodec {
public:
    int64_t codec_eos_token_id() const override {
        return EOS;
    }

    std::vector<bool> compute_suppress_tokens() const override {
        return {false, true, false, true, true, false, false, false, false, false};
    }

    std::vector<int64_t> generate_codec_groups(const ov::Tensor& past_hidden,
                                               int64_t first_codec_token,
                                               const SpeechGenerationConfig&,
                                               std::mt19937& rng) override {
        OPENVINO_ASSERT(first_codec_token != THROWING_TOKEN, "fake code predictor failure");
        EXPECT_EQ(past_hidden.get_shape(), ov::Shape({1, 1, HIDDEN_SIZE}));
        const auto draw = static_cast<int64_t>(rng() % 1000);
        return {first_codec_token, draw, static_cast<int64_t>(past_hidden.data<const float>()[0])};
    }

    ov::Tensor make_next_talker_embedding(const std::vector<int64_t>& codec_groups,
                                          size_t generation_step,
                                          const ov::Tensor& tts_pad,
                                          const ov::Tensor&,
                                          bool) override {
        ov::Tensor embedding(ov::element::f32, {1, 1, HIDDEN_SIZE});
        std::fill_n(embedding.data<float>(),
                    HIDDEN_SIZE,
                    expected_embedding_value(codec_groups[0], generation_step, tts_pad.data<const float>()[0]));
        return embedding;
    }

    std::vector<float> decode_speech_tokenizer(const std::vector<int64_t>& codes) override {
        OPENVINO_ASSERT(!decode_throws, "fake speech tokenizer failure");
        decoded.push_back(codes);
        return std::vector<float>(codes.begin(), codes.end());
    }

    std::vector<float> decode_speech_tokenizer_with_reference(const ov::Tensor& ref_codec_ids,
                                                              const std::vector<int64_t>& codes) override {
        decoded_with_reference.push_back(codes);
        std::vector<float> waveform{static_cast<float>(ref_codec_ids.get_size())};
        waveform.insert(waveform.end(), codes.begin(), codes.end());
        return waveform;
    }

    static float expected_embedding_value(int64_t code0, size_t step, float tts_pad) {
        return static_cast<float>(code0 * 100 + static_cast<int64_t>(step)) + tts_pad;
    }

    bool decode_throws = false;
    std::vector<std::vector<int64_t>> decoded;
    std::vector<std::vector<int64_t>> decoded_with_reference;
};

struct Request {
    SequenceGroup::Ptr group;
    std::shared_ptr<Qwen3TTSPayload> payload;
    StepRequestInputs inputs;
};

std::vector<int64_t> to_vector(const ov::Tensor& tensor) {
    const auto* data = tensor.data<const int64_t>();
    return std::vector<int64_t>(data, data + tensor.get_size());
}

class TestQwen3TTSStepHook : public testing::Test {
protected:
    static constexpr float TTS_PAD = 0.5f;

    Request add_request(uint64_t request_id, size_t max_new_tokens, size_t rng_seed = 42, ov::Tensor ref = {}) {
        SpeechGenerationConfig config;
        config.max_new_tokens = max_new_tokens;
        config.rng_seed = rng_seed;
        config.do_sample = false;

        Qwen3TTSCodecEngine::PrefillResult prefill;
        prefill.talker_prefill = ov::Tensor(ov::element::f32, {1, PREFILL_LEN, HIDDEN_SIZE});
        std::fill_n(prefill.talker_prefill.data<float>(), prefill.talker_prefill.get_size(), 1.0f);
        prefill.tts_pad = ov::Tensor(ov::element::f32, {1, 1, HIDDEN_SIZE});
        std::fill_n(prefill.tts_pad.data<float>(), HIDDEN_SIZE, TTS_PAD);

        Request request;
        request.payload = std::make_shared<Qwen3TTSPayload>(prefill, config, ref);
        request.inputs.inputs = ov::Tensor(ov::element::f32, {1, 1, HIDDEN_SIZE});
        auto state = m_hook.before_add_request(request.inputs, request.payload);
        EXPECT_TRUE(state);
        request.group = std::make_shared<SequenceGroup>(request_id, request.inputs.inputs, config);
        request.group->set_step_state(std::move(state));
        return request;
    }

    // Appends code 0 and the talker hidden rows of this step the way the pipeline does; the last row is the one used.
    static void sample(const Request& request, int64_t token, float hidden_value = 0.0f) {
        const auto& sequence = request.group->get_sequences().front();
        sequence->append_token(token, 0.0f);
        ov::Tensor hidden(ov::element::f32, {2, HIDDEN_SIZE});
        std::fill_n(hidden.data<float>(), HIDDEN_SIZE, -1.0f);
        std::fill_n(hidden.data<float>() + HIDDEN_SIZE, HIDDEN_SIZE, hidden_value);
        sequence->update_hidden_state(hidden);
    }

    IStepHook::RequestOutcome step(const Request& request, int64_t token, float hidden_value = 0.0f) {
        sample(request, token, hidden_value);
        auto outcomes = m_hook.after_sampling({request.group});
        EXPECT_EQ(outcomes.size(), 1);
        return outcomes.front();
    }

    // Runs frames until the hook ends the request or max_frames frames have gone on.
    size_t run_frames(const Request& request, size_t max_frames) {
        for (size_t frame = 0; frame < max_frames; ++frame) {
            const auto outcome = step(request, 2);
            if (outcome.ending) {
                EXPECT_FALSE(outcome.next_embedding);
                return frame;
            }
        }
        return max_frames;
    }

    void remove(const Request& request, GenerationStatus status) {
        m_hook.after_remove_request(*request.group->get_step_state(), status);
    }

    std::shared_ptr<FakeFrameCodec> m_codec = std::make_shared<FakeFrameCodec>();
    Qwen3TTSStepHook m_hook{m_codec};
};

TEST_F(TestQwen3TTSStepHook, prefill_replaces_inputs_and_has_mrope_positions) {
    const auto request = add_request(0, 8);
    EXPECT_EQ(request.inputs.inputs.data(), request.payload->prefill.talker_prefill.data());
    ASSERT_TRUE(request.inputs.position_ids);
    ASSERT_EQ(request.inputs.position_ids->get_shape(), ov::Shape({3, 1, PREFILL_LEN}));
    const std::vector<int64_t> row{0, 1, 2, 3, 4};
    std::vector<int64_t> expected;
    for (size_t axis = 0; axis < 3; ++axis) {
        expected.insert(expected.end(), row.begin(), row.end());
    }
    EXPECT_EQ(to_vector(*request.inputs.position_ids), expected);
}

TEST_F(TestQwen3TTSStepHook, suppression_set_equals_codec_flags) {
    const auto request = add_request(0, 8);
    ASSERT_TRUE(request.inputs.sampling_overrides.suppressed_token_ids);
    EXPECT_EQ(*request.inputs.sampling_overrides.suppressed_token_ids, (std::set<int64_t>{1, 3, 4}));
}

TEST_F(TestQwen3TTSStepHook, request_without_payload_is_not_taken) {
    StepRequestInputs inputs;
    EXPECT_FALSE(m_hook.before_add_request(inputs, nullptr));
    EXPECT_FALSE(inputs.position_ids);
}

TEST_F(TestQwen3TTSStepHook, rejects_prompt_ids) {
    SpeechGenerationConfig config;
    Qwen3TTSCodecEngine::PrefillResult prefill;
    prefill.talker_prefill = ov::Tensor(ov::element::f32, {1, PREFILL_LEN, HIDDEN_SIZE});
    StepRequestInputs inputs;
    inputs.prompt_ids = ov::Tensor(ov::element::i64, {1, PREFILL_LEN});
    EXPECT_THROW(m_hook.before_add_request(inputs, std::make_shared<Qwen3TTSPayload>(prefill, config, ov::Tensor{})),
                 ov::Exception);
}

TEST_F(TestQwen3TTSStepHook, ending_decodes_before_removal) {
    const auto request = add_request(0, 8);
    ASSERT_FALSE(step(request, 2).ending);
    ASSERT_TRUE(step(request, EOS).ending);
    EXPECT_EQ(m_codec->decoded.size(), 1);

    // A stop that lands in the step the request ended keeps that speech and records the status.
    remove(request, GenerationStatus::STOP);
    EXPECT_EQ(m_codec->decoded.size(), 1);
    ASSERT_TRUE(request.payload->result);
    EXPECT_EQ(request.payload->result->status, GenerationStatus::STOP);
    EXPECT_EQ(request.payload->result->waveform.get_shape(), ov::Shape({3}));
}

TEST_F(TestQwen3TTSStepHook, decode_error_at_end_fails_only_its_request) {
    const auto ending = add_request(0, 2);
    const auto going_on = add_request(1, 8);
    m_codec->decode_throws = true;
    sample(ending, 2);
    sample(going_on, 2);
    const auto outcomes = m_hook.after_sampling({ending.group, going_on.group});
    EXPECT_TRUE(outcomes[0].error);
    EXPECT_FALSE(outcomes[0].ending);
    EXPECT_FALSE(outcomes[1].error);
    EXPECT_TRUE(outcomes[1].next_embedding);
}

TEST_F(TestQwen3TTSStepHook, eos_ends_with_stop_and_keeps_no_frame) {
    const auto request = add_request(0, 8);
    ASSERT_FALSE(step(request, 2).ending);
    const auto outcome = step(request, EOS);
    ASSERT_TRUE(outcome.ending);
    EXPECT_EQ(outcome.ending->status, GenerationStatus::FINISHED);
    EXPECT_EQ(outcome.ending->reason, GenerationFinishReason::STOP);
    EXPECT_FALSE(outcome.next_embedding);
    EXPECT_FALSE(outcome.position_ids);

    remove(request, GenerationStatus::FINISHED);
    ASSERT_EQ(m_codec->decoded.size(), 1);
    EXPECT_EQ(m_codec->decoded.front().size(), 3);
    EXPECT_EQ(m_codec->decoded.front().front(), 2);
}

TEST_F(TestQwen3TTSStepHook, normal_step_returns_next_embedding_and_decode_positions) {
    const auto request = add_request(0, 8);
    for (size_t frame = 0; frame < 3; ++frame) {
        const int64_t token = static_cast<int64_t>(frame) + 2;
        const auto outcome = step(request, token);
        ASSERT_FALSE(outcome.ending);
        ASSERT_FALSE(outcome.error);
        ASSERT_TRUE(outcome.next_embedding);
        ASSERT_TRUE(outcome.position_ids);
        const std::vector<float> expected_embedding(HIDDEN_SIZE,
                                                    FakeFrameCodec::expected_embedding_value(token, frame, TTS_PAD));
        const float* embedding = outcome.next_embedding->data<const float>();
        EXPECT_EQ(std::vector<float>(embedding, embedding + HIDDEN_SIZE), expected_embedding);
        ASSERT_EQ(outcome.position_ids->get_shape(), ov::Shape({3, 1, 1}));
        const auto position = static_cast<int64_t>(PREFILL_LEN + frame);
        EXPECT_EQ(to_vector(*outcome.position_ids), std::vector<int64_t>(3, position));
    }
}

TEST_F(TestQwen3TTSStepHook, predictor_gets_last_hidden_row) {
    const auto request = add_request(0, 8);
    ASSERT_FALSE(step(request, 2, 7.0f).ending);
    remove(request, GenerationStatus::FINISHED);
    ASSERT_EQ(m_codec->decoded.size(), 1);
    EXPECT_EQ(m_codec->decoded.front().back(), 7);
}

TEST_F(TestQwen3TTSStepHook, sampler_end_keeps_its_reason_and_no_frame) {
    const auto request = add_request(0, 8);
    ASSERT_FALSE(step(request, 2).ending);
    sample(request, 3);
    request.group->get_sequences().front()->set_status(SequenceStatus::FINISHED);
    const auto outcome = m_hook.after_sampling({request.group}).front();
    EXPECT_FALSE(outcome.ending);
    EXPECT_FALSE(outcome.next_embedding);
    EXPECT_FALSE(outcome.error);
    remove(request, GenerationStatus::FINISHED);
    ASSERT_EQ(m_codec->decoded.size(), 1);
    EXPECT_EQ(m_codec->decoded.front().size(), 3);
}

TEST_F(TestQwen3TTSStepHook, engine_throw_fails_only_its_request) {
    const auto failing = add_request(0, 8);
    const auto healthy = add_request(1, 8);
    sample(failing, THROWING_TOKEN);
    sample(healthy, 2);
    const auto outcomes = m_hook.after_sampling({failing.group, healthy.group});
    ASSERT_EQ(outcomes.size(), 2);
    EXPECT_TRUE(outcomes[0].error);
    EXPECT_FALSE(outcomes[0].next_embedding);
    EXPECT_FALSE(outcomes[0].ending);
    EXPECT_FALSE(outcomes[1].error);
    EXPECT_TRUE(outcomes[1].next_embedding);
}

TEST_F(TestQwen3TTSStepHook, requests_keep_separate_rng_and_codes) {
    const auto first = add_request(0, 8, 1);
    const auto second = add_request(1, 8, 2);
    for (size_t frame = 0; frame < 2; ++frame) {
        sample(first, 2, 10.0f);
        sample(second, 3, 20.0f);
        const auto outcomes = m_hook.after_sampling({first.group, second.group});
        ASSERT_TRUE(outcomes[0].next_embedding);
        ASSERT_TRUE(outcomes[1].next_embedding);
    }
    remove(first, GenerationStatus::FINISHED);
    remove(second, GenerationStatus::FINISHED);

    const auto expected_codes = [](uint32_t seed, int64_t code0, int64_t hidden) {
        std::mt19937 rng(seed);
        std::vector<int64_t> codes;
        for (size_t frame = 0; frame < 2; ++frame) {
            codes.insert(codes.end(), {code0, static_cast<int64_t>(rng() % 1000), hidden});
        }
        return codes;
    };
    ASSERT_EQ(m_codec->decoded.size(), 2);
    EXPECT_EQ(m_codec->decoded[0], expected_codes(1, 2, 10));
    EXPECT_EQ(m_codec->decoded[1], expected_codes(2, 3, 20));
}

TEST_F(TestQwen3TTSStepHook, voice_clone_decodes_with_reference) {
    ov::Tensor ref(ov::element::i64, {1, 2, 3});
    const auto request = add_request(0, 8, 42, ref);
    ASSERT_FALSE(step(request, 2).ending);
    remove(request, GenerationStatus::FINISHED);
    EXPECT_TRUE(m_codec->decoded.empty());
    ASSERT_EQ(m_codec->decoded_with_reference.size(), 1);
    ASSERT_TRUE(request.payload->result);
    EXPECT_EQ(request.payload->result->waveform.data<const float>()[0], 6.0f);
}

class TestQwen3TTSStepHookCap : public TestQwen3TTSStepHook, public testing::WithParamInterface<size_t> {};

TEST_P(TestQwen3TTSStepHookCap, ends_after_max_new_tokens_minus_one_frames) {
    const size_t max_new_tokens = GetParam();
    const size_t expected_frames = max_new_tokens == SIZE_MAX ? 2047 : max_new_tokens - 1;
    const auto request = add_request(0, max_new_tokens);
    // The ending step is the frame that reaches the cap; with a zero-frame cap it is the first sampled token.
    const size_t going_on = run_frames(request, expected_frames + 1);
    EXPECT_EQ(going_on, expected_frames == 0 ? 0 : expected_frames - 1);

    remove(request, GenerationStatus::FINISHED);
    ASSERT_EQ(m_codec->decoded.size(), 1);
    EXPECT_EQ(m_codec->decoded.front().size(), expected_frames * 3);
}

TEST_P(TestQwen3TTSStepHookCap, cap_ending_has_length_reason) {
    const size_t max_new_tokens = GetParam();
    const auto request = add_request(0, max_new_tokens);
    IStepHook::RequestOutcome outcome;
    while (!outcome.ending) {
        outcome = step(request, 2);
        ASSERT_FALSE(outcome.error);
    }
    EXPECT_EQ(outcome.ending->status, GenerationStatus::FINISHED);
    EXPECT_EQ(outcome.ending->reason, GenerationFinishReason::LENGTH);
}

INSTANTIATE_TEST_SUITE_P(Qwen3TTS, TestQwen3TTSStepHookCap, testing::Values(1, 2, 3, 6, SIZE_MAX));

class TestQwen3TTSStepHookRemove : public TestQwen3TTSStepHook,
                                   public testing::WithParamInterface<std::tuple<GenerationStatus, bool>> {};

TEST_P(TestQwen3TTSStepHookRemove, decodes_or_records_drop_by_status) {
    const auto [status, decodes] = GetParam();
    const auto request = add_request(0, 8);
    ASSERT_FALSE(step(request, 2).ending);
    ASSERT_FALSE(step(request, 3).ending);
    remove(request, status);
    if (!decodes) {
        EXPECT_TRUE(m_codec->decoded.empty());
        EXPECT_FALSE(request.payload->result);
        // The pipeline reports why a request produced no speech from this field.
        ASSERT_TRUE(request.payload->dropped_status);
        EXPECT_EQ(*request.payload->dropped_status, status);
        return;
    }
    EXPECT_FALSE(request.payload->dropped_status);
    ASSERT_EQ(m_codec->decoded.size(), 1);
    EXPECT_EQ(m_codec->decoded.front().size(), 6);
    ASSERT_TRUE(request.payload->result);
    EXPECT_EQ(request.payload->result->status, status);
    EXPECT_EQ(request.payload->result->waveform.get_shape(), ov::Shape({6}));
}

INSTANTIATE_TEST_SUITE_P(Qwen3TTS,
                         TestQwen3TTSStepHookRemove,
                         testing::Values(std::make_tuple(GenerationStatus::FINISHED, true),
                                         std::make_tuple(GenerationStatus::STOP, true),
                                         std::make_tuple(GenerationStatus::CANCEL, true),
                                         std::make_tuple(GenerationStatus::FAILED, false),
                                         std::make_tuple(GenerationStatus::IGNORED, false)));

}  // namespace

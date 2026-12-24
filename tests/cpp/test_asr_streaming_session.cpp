// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <filesystem>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <vector>

#include "automatic_speech_recognition/pipeline_base.hpp"
#include "openvino/genai/automatic_speech_recognition/streaming_session.hpp"

using ov::genai::ASRDecodedResults;
using ov::genai::ASRGenerationConfig;
using ov::genai::ASRPipelineImplBase;
using ov::genai::ASRStreamingConfig;
using ov::genai::ASRStreamingSessionSlot;
using ov::genai::AudiosView;
using ov::genai::StreamerBase;
using ov::genai::Tokenizer;

namespace {

// Minimal test-only ASRPipelineImplBase. No real model is loaded (the Tokenizer-taking constructor overload
// bypasses tokenizer file loading, and a nonexistent models_path just means no generation_config.json is found),
// so these tests only exercise the default (not-supported) streaming hooks and the slot bookkeeping, never
// generate() itself.
class NullASRPipelineImpl : public ASRPipelineImplBase {
public:
    NullASRPipelineImpl() : ASRPipelineImplBase(std::filesystem::path{"__nonexistent_asr_streaming_test_model__"}, Tokenizer{}) {}

    ASRDecodedResults generate(const AudiosView&,
                               const std::optional<ASRGenerationConfig>&,
                               const std::shared_ptr<StreamerBase>) override {
        ADD_FAILURE() << "generate() should not be called by these tests.";
        return {};
    }
};

}  // namespace

TEST(ASRStreamingSessionDefaults, CreateStreamingSessionImplThrowsByDefault) {
    NullASRPipelineImpl impl;
    EXPECT_THROW(impl.create_streaming_session_impl(ASRStreamingConfig{}, ASRGenerationConfig{}), ov::Exception);
}

TEST(ASRStreamingSessionDefaults, MaxStreamingSessionsDefaultsToOne) {
    NullASRPipelineImpl impl;
    EXPECT_EQ(impl.max_streaming_sessions(), 1u);
}

TEST(ASRStreamingSessionDefaults, AcquireStreamingSessionSlotEnforcesLimit) {
    NullASRPipelineImpl impl;
    {
        ASRStreamingSessionSlot first = impl.acquire_streaming_session_slot();
        // max_streaming_sessions() defaults to 1, so a second concurrent slot must be refused.
        EXPECT_THROW(impl.acquire_streaming_session_slot(), ov::Exception);
    }
    // The first slot's destructor released the live-session count, so acquiring again now succeeds.
    ASRStreamingSessionSlot second = impl.acquire_streaming_session_slot();
}

namespace {

constexpr size_t CHUNK = 4;

// Records every decode pass the base class hands it, and can be told to throw on the next passes.
class RecordingSession : public ov::genai::ASRStreamingSessionImpl {
public:
    RecordingSession(const std::shared_ptr<ASRPipelineImplBase>& owner) : ASRStreamingSessionImpl{CHUNK} {
        attach(owner, CHUNK);
    }

    std::vector<std::vector<float>> audios;
    std::vector<bool> is_lasts;
    size_t throws_remaining = 0;

protected:
    ov::genai::ASRStreamingResult process(const std::vector<float>& audio, bool is_last) override {
        if (throws_remaining > 0) {
            --throws_remaining;
            throw std::runtime_error("injected decode failure");
        }
        audios.push_back(audio);
        is_lasts.push_back(is_last);
        return {};
    }
};

std::shared_ptr<ASRPipelineImplBase> make_owner() {
    return std::make_shared<NullASRPipelineImpl>();
}

std::vector<float> samples(size_t count, float first = 0.0f) {
    std::vector<float> audio(count);
    std::iota(audio.begin(), audio.end(), first);
    return audio;
}

}  // namespace

TEST(ASRStreamingSessionStateMachine, NoDecodeBeforeAChunkIsBuffered) {
    const auto owner = make_owner();
    RecordingSession session{owner};
    session.push(samples(CHUNK - 1));
    EXPECT_FALSE(session.read().has_value());
    EXPECT_TRUE(session.audios.empty());
    // No decode pass ran, so no concurrency slot was reserved: another session can still run one.
    RecordingSession other{owner};
    other.push(samples(CHUNK));
    EXPECT_TRUE(other.read().has_value());
}

TEST(ASRStreamingSessionStateMachine, EachReadConsumesExactlyOneChunkThenTheRemainderIsFinal) {
    RecordingSession session{make_owner()};
    session.push(samples(2 * CHUNK + 2));

    auto first = session.read();
    auto second = session.read();
    ASSERT_TRUE(first.has_value());
    ASSERT_TRUE(second.has_value());
    EXPECT_FALSE(first->is_final);
    EXPECT_FALSE(second->is_final);
    EXPECT_FALSE(session.read().has_value());  // 2 samples left: not a full chunk and end() not called.

    session.end();
    auto last = session.read();
    ASSERT_TRUE(last.has_value());
    EXPECT_TRUE(last->is_final);
    EXPECT_FALSE(session.read().has_value());  // The final result was already returned.

    ASSERT_EQ(session.audios.size(), 3u);
    EXPECT_EQ(session.audios[0], samples(CHUNK, 0.0f));
    EXPECT_EQ(session.audios[1], samples(CHUNK, static_cast<float>(CHUNK)));
    EXPECT_EQ(session.audios[2], samples(2, static_cast<float>(2 * CHUNK)));
    EXPECT_EQ(session.is_lasts, (std::vector<bool>{false, false, true}));
}

TEST(ASRStreamingSessionStateMachine, ExactlyOneChunkReadBeforeEndLeavesAnEmptyFinalPass) {
    RecordingSession session{make_owner()};
    session.push(samples(CHUNK));
    auto first = session.read();
    ASSERT_TRUE(first.has_value());
    EXPECT_FALSE(first->is_final);

    session.end();
    auto last = session.read();
    ASSERT_TRUE(last.has_value());
    EXPECT_TRUE(last->is_final);

    ASSERT_EQ(session.audios.size(), 2u);
    EXPECT_EQ(session.audios[0].size(), CHUNK);
    EXPECT_TRUE(session.audios[1].empty());
    EXPECT_EQ(session.is_lasts, (std::vector<bool>{false, true}));
}

TEST(ASRStreamingSessionStateMachine, ExactlyOneChunkWithEndBeforeReadIsASingleFinalPass) {
    RecordingSession session{make_owner()};
    session.push(samples(CHUNK));
    session.end();

    auto only = session.read();
    ASSERT_TRUE(only.has_value());
    EXPECT_TRUE(only->is_final);
    EXPECT_FALSE(session.read().has_value());

    ASSERT_EQ(session.audios.size(), 1u);
    EXPECT_EQ(session.audios[0], samples(CHUNK));
    EXPECT_EQ(session.is_lasts, (std::vector<bool>{true}));
}

TEST(ASRStreamingSessionStateMachine, EndWithoutAnyAudioStillDeliversAFinalResult) {
    RecordingSession session{make_owner()};
    session.end();
    auto only = session.read();
    ASSERT_TRUE(only.has_value());
    EXPECT_TRUE(only->is_final);
    ASSERT_EQ(session.audios.size(), 1u);
    EXPECT_TRUE(session.audios[0].empty());
    EXPECT_FALSE(session.read().has_value());
}

TEST(ASRStreamingSessionStateMachine, PushAfterEndAndSecondEndThrow) {
    RecordingSession session{make_owner()};
    session.push(samples(1));
    session.end();
    EXPECT_THROW(session.push(samples(1)), ov::Exception);
    EXPECT_THROW(session.end(), ov::Exception);
}

TEST(ASRStreamingSessionStateMachine, FailedDecodeReturnsItsAudioToTheBufferForARetry) {
    RecordingSession session{make_owner()};
    session.push(samples(CHUNK + 1));
    session.throws_remaining = 1;

    EXPECT_THROW(session.read(), std::runtime_error);
    EXPECT_TRUE(session.audios.empty());

    // The retry decodes the same chunk, not a later one, and the extra sample is still queued behind it.
    auto retried = session.read();
    ASSERT_TRUE(retried.has_value());
    ASSERT_EQ(session.audios.size(), 1u);
    EXPECT_EQ(session.audios[0], samples(CHUNK));
    session.end();
    ASSERT_TRUE(session.read().has_value());
    ASSERT_EQ(session.audios.size(), 2u);
    EXPECT_EQ(session.audios[1], samples(1, static_cast<float>(CHUNK)));
}

TEST(ASRStreamingSessionStateMachine, FailedFinalDecodeKeepsTheRemainingAudioAndTheFinalFlag) {
    RecordingSession session{make_owner()};
    session.push(samples(2));
    session.end();
    session.throws_remaining = 1;

    EXPECT_THROW(session.read(), std::runtime_error);

    auto retried = session.read();
    ASSERT_TRUE(retried.has_value());
    EXPECT_TRUE(retried->is_final);
    ASSERT_EQ(session.audios.size(), 1u);
    EXPECT_EQ(session.audios[0], samples(2));
    EXPECT_EQ(session.is_lasts, (std::vector<bool>{true}));
}

TEST(ASRStreamingSessionStateMachine, SlotIsHeldFromFirstDecodeUntilTheFinalResult) {
    const auto owner = make_owner();  // max_streaming_sessions() == 1
    RecordingSession first{owner};
    RecordingSession second{owner};
    first.push(samples(CHUNK));
    second.push(samples(CHUNK));

    ASSERT_TRUE(first.read().has_value());  // Reserves the only slot.
    EXPECT_THROW(second.read(), ov::Exception);

    first.end();
    auto last = first.read();
    ASSERT_TRUE(last.has_value());
    EXPECT_TRUE(last->is_final);

    // Released as soon as the final decode returned, though `first` is still alive.
    EXPECT_TRUE(second.read().has_value());
}

TEST(ASRStreamingSessionStateMachine, RejectedDecodeDoesNotConsumeAudio) {
    const auto owner = make_owner();
    RecordingSession holder{owner};
    RecordingSession waiting{owner};
    holder.push(samples(CHUNK));
    waiting.push(samples(CHUNK));
    ASSERT_TRUE(holder.read().has_value());

    EXPECT_THROW(waiting.read(), ov::Exception);  // No slot available.
    holder.end();
    ASSERT_TRUE(holder.read().has_value());

    auto result = waiting.read();
    ASSERT_TRUE(result.has_value());
    ASSERT_EQ(waiting.audios.size(), 1u);
    EXPECT_EQ(waiting.audios[0], samples(CHUNK));
}

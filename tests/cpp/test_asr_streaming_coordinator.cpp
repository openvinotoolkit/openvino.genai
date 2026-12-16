// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "asr_streaming_test_utils.hpp"
#include "automatic_speech_recognition/streaming_coordinator.hpp"
#include "automatic_speech_recognition/streaming_session_impl_base.hpp"
#include "fsmn_vad_test_utils.hpp"
#include "openvino/genai/automatic_speech_recognition/voice_activity_detector.hpp"

using ov::genai::ASRGenerationConfig;
using ov::genai::ASRStreamingConfig;
using ov::genai::ASRStreamingCoordinator;
using ov::genai::ASRStreamingResult;
using ov::genai::ASRStreamingSession;
using ov::genai::ASRStreamingSessionImpl;
using ov::genai::ASRStreamingSessionSlot;
using ov::genai::SpeechTimestamp;
using ov::genai::VAD;
using ov::genai::VADStreamingSession;

namespace {

constexpr size_t PROTOTYPE = std::numeric_limits<size_t>::max();
constexpr size_t VAD_BLOCK_SAMPLES = ov::genai::fsmn_vad::BLOCK_FRAMES * ov::genai::fsmn_vad::FRAME_SAMPLES;

struct Script {
    std::vector<std::vector<float>> session_audio;
    std::vector<std::string> session_text;
    std::vector<ASRGenerationConfig> session_configs;
    size_t fresh_calls = 0;
    size_t process_calls = 0;
    std::atomic<size_t> live_sessions{0};
    size_t fresh_throws = 0;
    size_t pass_throws = 0;
    size_t final_pass_throws = 0;
    bool fresh_returns_ended = false;
    std::function<void()> on_fresh;
    std::function<void()> on_process;
    std::function<std::string(size_t session, size_t pass)> text = [](size_t session, size_t pass) {
        return "s" + std::to_string(session) + "p" + std::to_string(pass);
    };
};

class ScriptedSession : public ASRStreamingSessionImpl {
public:
    ScriptedSession(std::shared_ptr<Script> script, ASRGenerationConfig config, size_t index)
        : m_script{std::move(script)},
          m_config{std::move(config)},
          m_index{index} {
        if (m_index != PROTOTYPE) {
            ++m_script->live_sessions;
        }
    }

    ~ScriptedSession() override {
        if (m_index != PROTOTYPE) {
            --m_script->live_sessions;
        }
    }

    std::unique_ptr<ASRStreamingSessionImpl> fresh() const override {
        ++m_script->fresh_calls;
        if (m_script->on_fresh) {
            m_script->on_fresh();
        }
        if (m_script->fresh_throws > 0) {
            --m_script->fresh_throws;
            throw std::runtime_error("injected fresh() failure");
        }
        const size_t index = m_script->session_audio.size();
        m_script->session_audio.emplace_back();
        m_script->session_text.emplace_back();
        m_script->session_configs.push_back(m_config);
        auto session = std::make_unique<ScriptedSession>(m_script, m_config, index);
        if (m_script->fresh_returns_ended) {
            session->end();
        }
        return session;
    }

protected:
    ASRStreamingResult process(const std::vector<float>& audio, bool is_last) override {
        EXPECT_NE(m_index, PROTOTYPE);
        ++m_script->process_calls;
        if (m_script->on_process) {
            m_script->on_process();
        }
        size_t& throws = is_last ? m_script->final_pass_throws : m_script->pass_throws;
        if (throws > 0) {
            --throws;
            throw std::runtime_error("injected decode failure");
        }
        std::vector<float>& received = m_script->session_audio[m_index];
        received.insert(received.end(), audio.begin(), audio.end());

        ASRStreamingResult result;
        result.language = "lang" + std::to_string(m_index);
        result.new_committed_text = m_script->text(m_index, m_passes++);
        m_committed += result.new_committed_text;
        m_script->session_text[m_index] = m_committed;
        result.committed_text = m_committed;
        result.partial_text = is_last ? "" : "partial" + std::to_string(m_index);
        return result;
    }

private:
    std::shared_ptr<Script> m_script;
    ASRGenerationConfig m_config;
    size_t m_index;
    size_t m_passes = 0;
    std::string m_committed;
};

class CountingPipelineImpl : public NullASRPipelineImpl {
public:
    size_t max_streaming_sessions() const override {
        ++slot_requests;
        return 1;
    }

    std::unique_ptr<ASRStreamingSessionImpl> create_streaming_session_impl(const ASRStreamingConfig&,
                                                                           const ASRGenerationConfig&) override {
        ++create_calls;
        ADD_FAILURE() << "The coordinator must not create sessions through the pipeline.";
        return nullptr;
    }

    mutable std::atomic<size_t> slot_requests{0};
    size_t create_calls = 0;
};

struct Harness {
    std::shared_ptr<Script> script = std::make_shared<Script>();
    std::shared_ptr<CountingPipelineImpl> owner = std::make_shared<CountingPipelineImpl>();
    VAD vad{energy_vad_dir(), "CPU"};

    ASRStreamingSession session(size_t chunk_samples, const ASRGenerationConfig& config = {}) {
        return ASRStreamingCoordinator::create_session(owner,
                                                       std::make_unique<ScriptedSession>(script, config, PROTOTYPE),
                                                       chunk_samples,
                                                       VADStreamingSession(vad));
    }

    std::vector<SpeechTimestamp> offline(const std::vector<float>& audio) {
        const std::vector<std::vector<SpeechTimestamp>> timestamps = vad.get_speech_timestamps(audio);
        return timestamps.at(0);
    }
};

struct Transcript {
    std::vector<ASRStreamingResult> results;
    size_t failures = 0;
};

void drain(ASRStreamingSession& session, Transcript& run, const std::function<void()>& on_failure) {
    for (size_t reads = 0; reads < 100000; ++reads) {
        std::optional<ASRStreamingResult> result;
        try {
            result = session.read();
        } catch (const std::exception& error) {
            ++run.failures;
            if (!on_failure) {
                ADD_FAILURE() << "Unexpected read() failure: " << error.what();
                return;
            }
            on_failure();
            continue;
        }
        if (!result) {
            return;
        }
        run.results.push_back(std::move(*result));
    }
    ADD_FAILURE() << "read() kept returning results.";
}

Transcript stream(ASRStreamingSession& session,
                  const std::vector<float>& audio,
                  size_t block,
                  const std::function<void()>& on_failure = {}) {
    Transcript run;
    for (size_t pushed = 0; pushed < audio.size(); pushed += block) {
        const size_t count = std::min(block, audio.size() - pushed);
        session.push(std::vector<float>(audio.begin() + pushed, audio.begin() + pushed + count));
        drain(session, run, on_failure);
    }
    session.end();
    drain(session, run, on_failure);
    return run;
}

void read_until_segment_end(ASRStreamingSession& session, Transcript& run) {
    while (true) {
        std::optional<ASRStreamingResult> result = session.read();
        ASSERT_TRUE(result.has_value());
        const bool segment_end = result->is_segment_end;
        run.results.push_back(std::move(*result));
        if (segment_end) {
            return;
        }
    }
}

std::vector<float> slice(const std::vector<float>& audio, const SpeechTimestamp& timestamp) {
    return std::vector<float>(audio.begin() + to_sample(timestamp.start_ts),
                              audio.begin() + to_sample(timestamp.end_ts));
}

std::string joined(const std::vector<std::string>& texts) {
    std::string text;
    for (const std::string& segment_text : texts) {
        if (!segment_text.empty()) {
            text += (text.empty() ? "" : " ") + segment_text;
        }
    }
    return text;
}

void expect_recording(Harness& harness,
                      const std::vector<float>& audio,
                      const Transcript& run,
                      size_t failed_creations = 0) {
    const std::vector<SpeechTimestamp> segments = harness.offline(audio);
    ASSERT_FALSE(run.results.empty());
    ASSERT_EQ(harness.script->session_audio.size(), segments.size());
    EXPECT_EQ(harness.script->fresh_calls, segments.size() + failed_creations);
    EXPECT_EQ(harness.owner->create_calls, 0u);
    EXPECT_EQ(harness.script->live_sessions, 0u);

    std::string committed;
    size_t segment = 0;
    for (size_t index = 0; index < run.results.size(); ++index) {
        const ASRStreamingResult& result = run.results[index];
        SCOPED_TRACE("result " + std::to_string(index));
        EXPECT_EQ(result.is_final, index + 1 == run.results.size());
        EXPECT_EQ(result.committed_text, committed + result.new_committed_text);
        committed = result.committed_text;
        if (result.is_final) {
            EXPECT_FALSE(result.is_segment_end);
            EXPECT_FALSE(result.segment_timestamp.has_value());
            EXPECT_TRUE(result.new_committed_text.empty());
            EXPECT_TRUE(result.partial_text.empty());
            EXPECT_EQ(result.language, segments.empty() ? "" : "lang" + std::to_string(segments.size() - 1));
            continue;
        }
        ASSERT_LT(segment, segments.size());
        EXPECT_EQ(result.language, "lang" + std::to_string(segment));
        EXPECT_EQ(result.is_segment_end, result.segment_timestamp.has_value());
        if (result.is_segment_end) {
            EXPECT_TRUE(result.partial_text.empty());
            EXPECT_EQ(result.segment_timestamp->start_ts, segments[segment].start_ts);
            EXPECT_EQ(result.segment_timestamp->end_ts, segments[segment].end_ts);
            ++segment;
        } else {
            EXPECT_EQ(result.partial_text, "partial" + std::to_string(segment));
        }
    }
    EXPECT_EQ(segment, segments.size());
    for (size_t index = 0; index < segments.size(); ++index) {
        EXPECT_EQ(harness.script->session_audio[index], slice(audio, segments[index])) << "speech segment " << index;
    }
    EXPECT_EQ(committed, joined(harness.script->session_text));
}

struct Signature {
    std::string committed;
    std::string delta;
    std::string partial;
    std::string language;
    bool is_final;
    std::optional<std::pair<double, double>> segment;
    bool operator==(const Signature&) const = default;
};

std::vector<Signature> signatures(const Transcript& run) {
    std::vector<Signature> result;
    for (const ASRStreamingResult& item : run.results) {
        std::optional<std::pair<double, double>> segment;
        if (item.segment_timestamp) {
            segment = std::make_pair(item.segment_timestamp->start_ts, item.segment_timestamp->end_ts);
        }
        result.push_back(
            {item.committed_text, item.new_committed_text, item.partial_text, item.language, item.is_final, segment});
    }
    return result;
}

class Gate {
public:
    void wait_entered() {
        ASSERT_EQ(m_entered.get_future().wait_for(std::chrono::seconds(60)), std::future_status::ready);
    }
    void block() {
        m_entered.set_value();
        m_released.wait();
    }
    void release() {
        m_release.set_value();
    }

private:
    std::promise<void> m_entered;
    std::promise<void> m_release;
    std::shared_future<void> m_released = m_release.get_future().share();
};

}  // namespace

TEST(ASRStreamingCoordinator, SpeechSegmentsMatchOfflineSegments) {
    const std::vector<float> audio = speech_recording();
    for (const auto& [chunk, block] : {std::pair<size_t, size_t>{1600, 333}, {16000, audio.size()}}) {
        SCOPED_TRACE("chunk " + std::to_string(chunk) + ", block " + std::to_string(block));
        Harness harness;
        ASRStreamingSession session = harness.session(chunk);
        const Transcript run = stream(session, audio, block);
        ASSERT_GE(harness.offline(audio).size(), 2u);
        expect_recording(harness, audio, run);
        EXPECT_FALSE(session.read().has_value());
    }
}

TEST(ASRStreamingCoordinator, SilentAndEmptyRecordingsOnlyComplete) {
    for (const std::vector<float>& audio : {std::vector<float>{}, std::vector<float>(32000, 0.0f)}) {
        Harness harness;
        ASRStreamingSession session = harness.session(1600);
        const Transcript run = stream(session, audio, 1600);
        ASSERT_EQ(run.results.size(), 1u);
        const ASRStreamingResult& completion = run.results[0];
        EXPECT_TRUE(completion.is_final);
        EXPECT_FALSE(completion.is_segment_end);
        EXPECT_FALSE(completion.segment_timestamp.has_value());
        EXPECT_EQ(completion.language, "");
        EXPECT_EQ(completion.committed_text, "");
        EXPECT_EQ(harness.script->fresh_calls, 0u);
        EXPECT_EQ(harness.script->process_calls, 0u);
        EXPECT_EQ(harness.owner->slot_requests, 0u);
        EXPECT_FALSE(session.read().has_value());
    }
}

TEST(ASRStreamingCoordinator, FailedPassesSlotsAndCreationAreRetriedWithoutChangingResults) {
    const std::vector<float> audio = speech_recording();
    Harness reference;
    ASRStreamingSession reference_session = reference.session(16000);
    const Transcript expected = stream(reference_session, audio, 1600);

    Harness harness;
    harness.script->pass_throws = 1;
    harness.script->final_pass_throws = 1;
    harness.script->fresh_throws = 1;
    std::optional<ASRStreamingSessionSlot> held{harness.owner->acquire_streaming_session_slot()};
    bool slot_rejected = false;
    ASRStreamingSession session = harness.session(16000);
    const Transcript run = stream(session, audio, 1600, [&] {
        if (held && harness.script->live_sessions > 0) {
            EXPECT_EQ(harness.script->process_calls, 0u);
            slot_rejected = true;
            held.reset();
        }
    });
    EXPECT_TRUE(slot_rejected);
    EXPECT_EQ(run.failures, 4u);
    EXPECT_EQ(harness.script->fresh_throws + harness.script->pass_throws + harness.script->final_pass_throws, 0u);
    EXPECT_EQ(signatures(run), signatures(expected));
    EXPECT_EQ(harness.script->session_audio, reference.script->session_audio);
    EXPECT_EQ(harness.script->fresh_calls, reference.script->fresh_calls + 1);
    expect_recording(harness, audio, run, 1);
}

TEST(ASRStreamingCoordinator, FailedInnerPushReusesTheCreatedSessionAndIsNotSticky) {
    Harness harness;
    harness.script->fresh_returns_ended = true;
    ASRStreamingSession session = harness.session(16000);
    session.push(speech_recording());
    EXPECT_THROW(session.read(), ov::Exception);
    EXPECT_THROW(session.read(), ov::Exception);
    EXPECT_EQ(harness.script->fresh_calls, 1u);
    EXPECT_EQ(harness.script->live_sessions, 1u);
    EXPECT_NO_THROW(session.push(std::vector<float>(1600, 0.0f)));
    EXPECT_NO_THROW(session.end());
    EXPECT_THROW(session.read(), ov::Exception);
    EXPECT_EQ(harness.script->fresh_calls, 1u);
}

TEST(ASRStreamingCoordinator, VadProcessingFailureIsStickyAndReleasesTheSegmentSession) {
    Harness harness;
    VAD failing_vad(write_energy_vad("coordinator_energy_vad_invalid_when_loud", true), "CPU");
    ASRStreamingSession session = ASRStreamingCoordinator::create_session(
        harness.owner,
        std::make_unique<ScriptedSession>(harness.script, ASRGenerationConfig{}, PROTOTYPE),
        1600,
        VADStreamingSession(failing_vad));
    const std::vector<float> audio = noise_runs({{8000, 0.0f}, {24000, QUIET}, {16000, LOUD}, {8000, 0.0f}});
    bool failed = false;
    size_t results = 0;
    size_t live_before_failure = 0;
    for (size_t pushed = 0; pushed < audio.size() && !failed; pushed += 1600) {
        session.push(std::vector<float>(audio.begin() + pushed, audio.begin() + pushed + 1600));
        live_before_failure = harness.script->live_sessions;
        try {
            while (session.read()) {
                ++results;
                live_before_failure = harness.script->live_sessions;
            }
        } catch (const ov::Exception&) {
            failed = true;
        }
    }
    ASSERT_TRUE(failed);
    ASSERT_EQ(live_before_failure, 1u);
    ASSERT_GE(harness.script->process_calls, 1u);
    EXPECT_GE(results, 1u);
    EXPECT_EQ(harness.script->live_sessions, 0u);
    EXPECT_NO_THROW(ASRStreamingSessionSlot slot = harness.owner->acquire_streaming_session_slot());
    EXPECT_THROW(session.push({0.0f}), ov::Exception);
    EXPECT_THROW(session.end(), ov::Exception);
    EXPECT_THROW(session.read(), ov::Exception);
}

TEST(ASRStreamingCoordinator, EveryReadAfterEndReturnsAResultUntilTheFinalOne) {
    Harness harness;
    const std::vector<float> audio = noise_runs({{8000, 0.0f}, {19200, QUIET}, {24000, 0.0f}, {40000, QUIET}});
    ASRStreamingSession session = harness.session(1600);
    session.push(audio);
    session.end();
    Transcript run;
    while (true) {
        std::optional<ASRStreamingResult> result = session.read();
        ASSERT_TRUE(result.has_value()) << "after " << run.results.size() << " results";
        const bool is_final = result->is_final;
        run.results.push_back(std::move(*result));
        if (is_final) {
            break;
        }
    }
    EXPECT_FALSE(session.read().has_value());
    ASSERT_EQ(harness.offline(audio).size(), 2u);
    EXPECT_GT(to_sample(harness.offline(audio).back().end_ts), audio.size() - 1600);
    expect_recording(harness, audio, run);
}

TEST(ASRStreamingCoordinator, SpeechSegmentsFreeTheSlotAndKeepTheConfigResolvedAtConstruction) {
    Harness harness;
    ASRGenerationConfig resolved;
    ASSERT_TRUE(resolved.stop_token_ids.empty());
    ASSERT_EQ(resolved.eos_token_id, -1);
    const std::vector<float> audio = speech_recording();
    ASRStreamingSession session = harness.session(16000, resolved);
    Transcript run;
    for (size_t pushed = 0; pushed < audio.size(); pushed += 1600) {
        session.push(std::vector<float>(audio.begin() + pushed, audio.begin() + std::min(pushed + 1600, audio.size())));
        while (std::optional<ASRStreamingResult> result = session.read()) {
            if (result->is_segment_end) {
                EXPECT_NO_THROW(ASRStreamingSessionSlot slot = harness.owner->acquire_streaming_session_slot());
                ASRGenerationConfig changed;
                changed.set_eos_token_id(7);
                changed.stop_token_ids = {7};
                harness.owner->set_generation_config(changed);
            }
            run.results.push_back(std::move(*result));
        }
    }
    session.end();
    drain(session, run, {});
    ASSERT_GE(harness.script->session_configs.size(), 2u);
    for (const ASRGenerationConfig& config : harness.script->session_configs) {
        EXPECT_TRUE(config.stop_token_ids.empty());
        EXPECT_EQ(config.eos_token_id, -1);
    }
    EXPECT_EQ(harness.owner->m_generation_config.eos_token_id, 7);
    expect_recording(harness, audio, run);
}

TEST(ASRStreamingCoordinator, SpeechSegmentTextsAreJoinedAcrossTheRecording) {
    const std::vector<float> audio = noise_runs(
        {{8000, 0.0f}, {16000, QUIET}, {24000, 0.0f}, {16000, QUIET}, {24000, 0.0f}, {16000, QUIET}, {24000, 0.0f}});
    struct Case {
        std::vector<std::string> texts;
        std::string committed;
        std::vector<std::string> deltas;
    };
    for (const Case& test_case : std::vector<Case>{{{"a", "b", "c"}, "a b c", {"a", " b", " c"}},
                                                   {{"a ", "b", " c"}, "a b c", {"a ", "b", " c"}},
                                                   {{"", "b", "c"}, "b c", {"", "b", " c"}},
                                                   {{"a", "", "c"}, "a c", {"a", "", " c"}},
                                                   {{"", "", ""}, "", {"", "", ""}}}) {
        SCOPED_TRACE(test_case.committed);
        Harness harness;
        ASSERT_EQ(harness.offline(audio).size(), 3u);
        harness.script->text = [&](size_t session, size_t) {
            return test_case.texts.at(session);
        };
        ASRStreamingSession session = harness.session(160000);
        const Transcript run = stream(session, audio, audio.size());
        ASSERT_EQ(run.results.size(), 4u);
        for (size_t index = 0; index < 3; ++index) {
            EXPECT_TRUE(run.results[index].is_segment_end);
            EXPECT_EQ(run.results[index].new_committed_text, test_case.deltas[index]);
            EXPECT_EQ(run.results[index].language, "lang" + std::to_string(index));
        }
        EXPECT_EQ(run.results.back().committed_text, test_case.committed);
        EXPECT_EQ(run.results.back().language, "lang2");
    }
}

TEST(ASRStreamingCoordinator, InputContractAndMoves) {
    Harness harness;
    ASRStreamingSession session = harness.session(1600);
    EXPECT_FALSE(session.read().has_value());
    EXPECT_THROW(session.push({0.0f, std::numeric_limits<float>::infinity()}), ov::Exception);
    session.push({});

    ASRStreamingSession moved = std::move(session);
    EXPECT_THROW(session.push({0.0f}), ov::Exception);
    EXPECT_THROW(session.end(), ov::Exception);
    EXPECT_THROW(session.read(), ov::Exception);

    Harness target_harness;
    ASRStreamingSession target = target_harness.session(1600);
    target.push(noise_runs({{8000, 0.0f}, {32000, QUIET}}));
    size_t target_results = 0;
    while (std::optional<ASRStreamingResult> result = target.read()) {
        ASSERT_FALSE(result->is_segment_end);
        ++target_results;
    }
    ASSERT_GE(target_results, 1u);
    ASSERT_EQ(target_harness.script->live_sessions, 1u);
    ASSERT_THROW(ASRStreamingSessionSlot slot = target_harness.owner->acquire_streaming_session_slot(), ov::Exception);

    target = std::move(moved);
    EXPECT_EQ(target_harness.script->live_sessions, 0u);
    EXPECT_NO_THROW(ASRStreamingSessionSlot slot = target_harness.owner->acquire_streaming_session_slot());
    EXPECT_THROW(moved.push({0.0f}), ov::Exception);
    EXPECT_THROW(moved.end(), ov::Exception);
    EXPECT_THROW(moved.read(), ov::Exception);

    const std::vector<float> audio = speech_recording();
    target.push(audio);
    target.end();
    EXPECT_THROW(target.push({0.0f}), ov::Exception);
    EXPECT_THROW(target.end(), ov::Exception);
    Transcript run;
    drain(target, run, {});
    expect_recording(harness, audio, run);
    EXPECT_FALSE(target.read().has_value());
}

TEST(ASRStreamingCoordinator, InputPushedDuringABlockedPassCompletesAndWaitsForTheNextRead) {
    Harness harness;
    const std::vector<float> first = noise_runs({{8000, 0.0f}, {32000, QUIET}, {24000, 0.0f}});
    const std::vector<float> rest = noise_runs({{32000, QUIET}, {24000, 0.0f}});
    Gate gate;
    bool blocked_once = false;
    harness.script->on_process = [&] {
        if (!blocked_once) {
            blocked_once = true;
            gate.block();
        }
    };
    ASRStreamingSession session = harness.session(16000);
    session.push(first);
    std::optional<ASRStreamingResult> blocked_result;
    std::thread consumer([&] {
        blocked_result = session.read();
    });
    gate.wait_entered();
    auto pushed = std::async(std::launch::async, [&] {
        session.push(rest);
        session.end();
    });
    const bool producer_finished = pushed.wait_for(std::chrono::seconds(60)) == std::future_status::ready;
    gate.release();
    consumer.join();
    pushed.get();
    ASSERT_TRUE(producer_finished);
    ASSERT_TRUE(blocked_result.has_value());
    EXPECT_EQ(blocked_result->language, "lang0");
    EXPECT_EQ(harness.script->fresh_calls, 1u);

    std::vector<float> audio = first;
    audio.insert(audio.end(), rest.begin(), rest.end());
    Transcript run;
    run.results.push_back(std::move(*blocked_result));
    drain(session, run, {});
    expect_recording(harness, audio, run);
}

TEST(ASRStreamingCoordinator, InputArrivingAfterTheSyncWaitsForTheNextRead) {
    Harness harness;
    const std::vector<float> onset = noise_runs({{8000, 0.0f}, {8000, QUIET}});
    const std::vector<float> rest = noise_runs({{32000, QUIET}, {24000, 0.0f}});
    ASRStreamingSession session = harness.session(16000);
    harness.script->on_fresh = [&] {
        session.push(rest);
    };
    session.push(onset);
    EXPECT_FALSE(session.read().has_value());
    ASSERT_EQ(harness.script->fresh_calls, 1u);
    EXPECT_EQ(harness.script->process_calls, 0u);
    harness.script->on_fresh = {};

    std::optional<ASRStreamingResult> next = session.read();
    ASSERT_TRUE(next.has_value());
    EXPECT_EQ(harness.script->process_calls, 1u);

    std::vector<float> audio = onset;
    audio.insert(audio.end(), rest.begin(), rest.end());
    session.end();
    Transcript run;
    run.results.push_back(std::move(*next));
    drain(session, run, {});
    expect_recording(harness, audio, run);
}

TEST(ASRStreamingCoordinator, StagedLeftoverIsProcessedAndInputAfterTheSyncWaitsForTheNextRead) {
    Harness harness;
    const std::vector<float> first = noise_runs({{8000, 0.0f}, {32000, QUIET}, {120000, 0.0f}, {16000, 0.0f}});
    const std::vector<float> onset = noise_runs({{8000, QUIET}});
    const std::vector<float> rest = noise_runs({{32000, QUIET}, {24000, 0.0f}});
    ASRStreamingSession session = harness.session(16000);
    session.push(first);
    Transcript run;
    read_until_segment_end(session, run);
    const size_t passes = harness.script->process_calls;
    ASSERT_EQ(harness.offline(first).size(), 1u);
    ASSERT_LT(to_sample(harness.offline(first)[0].end_ts), VAD_BLOCK_SAMPLES);
    ASSERT_GT(first.size(), VAD_BLOCK_SAMPLES);

    session.push(onset);
    harness.script->on_fresh = [&] {
        session.push(rest);
    };
    EXPECT_FALSE(session.read().has_value());
    harness.script->on_fresh = {};
    EXPECT_EQ(harness.script->fresh_calls, 2u);
    EXPECT_EQ(harness.script->process_calls, passes);

    std::optional<ASRStreamingResult> next = session.read();
    ASSERT_TRUE(next.has_value());
    EXPECT_EQ(next->language, "lang1");
    EXPECT_EQ(harness.script->process_calls, passes + 1);
    run.results.push_back(std::move(*next));
    session.end();
    drain(session, run, {});
    std::vector<float> audio = first;
    audio.insert(audio.end(), onset.begin(), onset.end());
    audio.insert(audio.end(), rest.begin(), rest.end());
    expect_recording(harness, audio, run);
}

TEST(ASRStreamingCoordinator, InputArrivingBeforeTheSyncIsAdmittedIntoTheSameRead) {
    const std::vector<float> rest = noise_runs({{32000, QUIET}, {24000, 0.0f}});
    struct Case {
        std::string name;
        std::vector<float> first;
    };
    for (const Case& test_case : std::vector<Case>{
             {"staged onset", noise_runs({{8000, 0.0f}, {32000, QUIET}, {120000, 0.0f}, {8000, QUIET}})},
             {"queued onset", noise_runs({{8000, 0.0f}, {32000, QUIET}, {24000, 0.0f}, {8000, QUIET}})}}) {
        SCOPED_TRACE(test_case.name);
        Harness harness;
        ASRStreamingSession session = harness.session(16000);
        session.push(test_case.first);
        Transcript run;
        read_until_segment_end(session, run);
        ASSERT_EQ(harness.script->fresh_calls, 1u);

        bool arrived = false;
        harness.script->on_fresh = [&] {
            session.push(rest);
            arrived = true;
        };
        std::optional<ASRStreamingResult> admitted = session.read();
        harness.script->on_fresh = {};
        ASSERT_TRUE(arrived);
        ASSERT_TRUE(admitted.has_value());
        EXPECT_EQ(admitted->language, "lang1");
        EXPECT_EQ(harness.script->fresh_calls, 2u);

        run.results.push_back(std::move(*admitted));
        session.end();
        drain(session, run, {});
        std::vector<float> audio = test_case.first;
        audio.insert(audio.end(), rest.begin(), rest.end());
        expect_recording(harness, audio, run);
    }
}

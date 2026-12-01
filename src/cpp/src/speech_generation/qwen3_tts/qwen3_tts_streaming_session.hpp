// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <chrono>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "speech_generation/qwen3_tts/qwen3_tts_continuous_batching_pipeline_impl.hpp"
#include "speech_generation/qwen3_tts/qwen3_tts_model.hpp"
#include "speech_generation/qwen3_tts/qwen3_tts_text_committer.hpp"
#include "speech_generation/text2speech_streaming_session_impl.hpp"

namespace ov {
namespace genai {

// The talker side of a streaming session: one utterance whose text arrives while it is generated. The session decides
// what the text is and when to start; a run generates the frames. Implemented for the SDPA backend (a TalkerRun) and for
// the PA (continuous-batching) backend (one scheduler request that is paused while it waits for text).
class Qwen3TTSStreamingRun {
public:
    enum class Status {
        FRAME,      // `chunk` holds audio that became ready
        NEED_TEXT,  // the next frame needs text that has not arrived
        DONE,       // the utterance is complete; finish() holds the audio not handed over yet
    };

    virtual ~Qwen3TTSStreamingRun() = default;

    // Text rows ([count, H] floats): the text term of the frames to come.
    virtual void append_text(const float* rows, size_t count) = 0;
    // No more text rows will come.
    virtual void finish_text() = 0;
    // Advances the utterance until a chunk of audio is ready, it has to wait for text, or it is complete.
    virtual Status step(std::vector<float>& chunk) = 0;
    // The audio that is decoded but not handed over yet. Valid while the run waits for text.
    virtual std::vector<float> take_decoded() = 0;
    // After DONE: the rest of the audio.
    virtual std::vector<float> finish() = 0;
    // After DONE: whether the model ended the utterance (codec EOS) rather than the step limit being reached.
    virtual bool ended_by_eos() const = 0;
};

// Makes the run for a prefill. `ref_codec_ids` is empty unless the voice is cloned from a reference.
using Qwen3TTSStreamingRunFactory = std::function<std::unique_ptr<Qwen3TTSStreamingRun>(
    const ov::Tensor& talker_prefill,
    const ov::Tensor& tts_pad,
    const ov::Tensor& ref_codec_ids,
    const SpeechGenerationConfig& generation_config)>;

// Text2SpeechStreamingSession for Qwen3-TTS: text that arrives in pieces drives one utterance in the streaming prompt
// layout.
//
//   push() / end()  buffer the text under a mutex.
//   read()          commits the text that is safe to tokenize (TextCommitter), embeds it, and as soon as there is
//                   enough (one token for CustomVoice / VoiceDesign / Base x-vector; enough rows to cover the
//                   reference for ICL) builds the prefill and starts the run. From then on every committed text
//                   token is one more row of the run's text, the text of the frames to come. The run is stepped until
//                   a chunk of audio is ready, the next frame needs text that has not arrived (the decoded audio is
//                   returned, if any), or the utterance is complete.
class Qwen3TTSStreamingSessionImpl : public Text2SpeechStreamingSessionImpl {
public:
    // `keep_alive` is the pipeline implementation the run uses, so it outlives the session.
    Qwen3TTSStreamingSessionImpl(std::shared_ptr<void> keep_alive,
                                 Text2SpeechStreamingSessionSlot slot,
                                 Qwen3TTSCodecEngine& engine,
                                 Qwen3TTSCodecEngine::VoiceSetup voice,
                                 const SpeechGenerationConfig& generation_config,
                                 const Text2SpeechStreamingConfig& streaming_config,
                                 Qwen3TTSStreamingRunFactory make_run);

    void push(const std::string& text) override;
    void end() override;
    std::optional<Text2SpeechStreamingResult> read() override;

private:
    using TimePoint = std::chrono::steady_clock::time_point;

    std::vector<int64_t> encode(const std::string& text);
    ov::Tensor rows_tensor(size_t first, size_t count) const;
    void absorb_committed_text();
    bool start_run();
    void feed_text();
    Text2SpeechStreamingResult make_result(std::vector<float> samples, bool is_final, TimePoint start);

    // The members are destroyed in reverse order: the run (which uses the pipeline) first, then the slot, then the
    // pipeline.
    std::shared_ptr<void> m_keep_alive;
    Text2SpeechStreamingSessionSlot m_slot;
    Qwen3TTSCodecEngine& m_engine;
    SpeechGenerationConfig m_config;
    Qwen3TTSCodecEngine::VoiceSetup m_voice;
    Qwen3TTSStreamingRunFactory m_make_run;
    size_t m_hidden = 0;

    // Input side: push() / end() from the producer thread.
    std::mutex m_input_mutex;
    std::string m_incoming;
    bool m_end_requested = false;

    // Consumer side: everything below is used under m_read_mutex only.
    std::mutex m_read_mutex;
    qwen3_tts::TextCommitter m_committer;
    std::vector<float> m_rows;  // embeddings of all committed target text tokens, [rows, H]
    size_t m_num_rows = 0;
    size_t m_rows_given = 0;    // rows that went into the prefill or the run's text
    std::optional<Qwen3TTSCodecEngine::PrefillHead> m_head;  // CustomVoice / VoiceDesign / Base x-vector
    std::optional<Qwen3TTSCodecEngine::IclContext> m_icl;    // Base ICL
    std::unique_ptr<Qwen3TTSStreamingRun> m_run;
    bool m_text_closed = false;  // the run's text is complete
    size_t m_samples_returned = 0;
    bool m_final_returned = false;
};

// The session of the PA backend: one scheduler request of the continuous-batching engine, paused while it waits for
// text. `owner` is the pipeline implementation that owns `pipeline`.
std::unique_ptr<Text2SpeechStreamingSessionImpl> create_qwen3_tts_cb_streaming_session(
    std::shared_ptr<Text2SpeechPipelineImpl> owner,
    std::shared_ptr<Qwen3TTSContinuousBatchingPipelineImpl> pipeline,
    uint64_t request_id,
    Text2SpeechStreamingSessionSlot slot,
    const ov::Tensor& speaker_embedding,
    const SpeechGenerationConfig& generation_config,
    const Text2SpeechStreamingConfig& streaming_config);

}  // namespace genai
}  // namespace ov

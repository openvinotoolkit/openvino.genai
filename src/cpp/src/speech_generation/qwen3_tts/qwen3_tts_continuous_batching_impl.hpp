// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <mutex>
#include <chrono>
#include <map>
#include <unordered_map>

#include "continuous_batching/pipeline_impl.hpp"
#include "openvino/genai/continuous_batching_pipeline.hpp"
#include "openvino/genai/perf_metrics.hpp"
#include "sequence_group.hpp"
#include "speech_generation/qwen3_tts/qwen3_tts_audio_streaming.hpp"
#include "speech_generation/qwen3_tts/qwen3_tts_codec_engine.hpp"
#include "speech_generation/speech_generation_stream.hpp"

namespace ov {
namespace genai {

// Continuous-batching driver for the Qwen3-TTS talker. The talker backbone runs under
// PagedAttention via the base ContinuousBatchingImpl scheduler/cache/model-runner, batching the
// talker's forward pass across multiple concurrent sessions. The code-predictor/sampling/decode
// subsystem (Qwen3TTSCodecEngine, shared with the SDPA driver Qwen3TTSImpl) runs once per frame,
// per sequence, through the step hook after sampling and before the automatic embedding lookup.
//
// Supports CustomVoice, VoiceDesign, Base x-vector, and Base ICL voice-cloning prefills. Reference
// codec IDs are retained per request so final waveform decoding can remove the reference-audio
// prefix consistently with the SDPA path.
class ContinuousBatchingPipeline::Qwen3TTSContinuousBatchingImpl : public ContinuousBatchingPipeline::ContinuousBatchingImpl {
public:
    Qwen3TTSContinuousBatchingImpl(const std::filesystem::path& models_path,
                                   const SchedulerConfig& scheduler_config,
                                   const std::string& device,
                                   const ov::AnyMap& properties,
                                   const Tokenizer& tokenizer);

    SpeechGenerationHandle add_speech_request(uint64_t request_id,
                                              const std::string& text,
                                              const ov::Tensor& speaker_embedding,
                                              const SpeechGenerationConfig& generation_config,
                                              bool stream_audio = false);
    void prepare_shared_voice_inputs(ov::Tensor& speaker_embedding,
                                    SpeechGenerationConfig& generation_config);
    void discard_awaiting_speech_request(uint64_t request_id);

    // ---- Input streaming (Text2SpeechStreamingSession). The caller builds the prefill (it holds the first text
    // token, or for voice cloning enough text to cover the reference) and feeds the rest of the text as it arrives.
    // The request streams its audio, and the talker pauses whenever the text term of its next frame has not arrived.
    // Codec EOS is held back while the text is open with the sampler's min_new_tokens (EOS is masked below that many
    // generated tokens), which finish_session_text() lowers to the number of text rows once the text has ended.
    SpeechGenerationHandle add_session_request(uint64_t request_id,
                                               const ov::Tensor& talker_prefill,
                                               const ov::Tensor& tts_pad,
                                               const SpeechGenerationConfig& generation_config,
                                               const ov::Tensor& speaker_embedding,
                                               const ov::Tensor& ref_codec_ids);
    // Appends text rows ([count, H] floats) to the request's text and wakes the talker if it waits for them.
    void append_session_text(uint64_t request_id, const float* rows, size_t count);
    // No more text rows will come.
    void finish_session_text(uint64_t request_id);
    // Whether the request is paused for the text term of its next frame. Do not step() then: with nothing to
    // schedule the scheduler reports out of memory.
    bool session_awaits_text(uint64_t request_id);
    // The audio that is decoded but not handed to the stream yet (see UtteranceFrames::take_decoded()).
    std::vector<float> take_session_decoded(uint64_t request_id);
    // Removes an unfinished request (a session that is destroyed early).
    void abort_session_request(uint64_t request_id);
    // Validates and resolves the voice of a request; serialized with the engine's other users.
    Qwen3TTSCodecEngine::VoiceSetup resolve_voice(const ov::Tensor& speaker_embedding,
                                                  const SpeechGenerationConfig& generation_config);
    Qwen3TTSCodecEngine& engine() {
        return m_engine;
    }

    ov::Shape get_speaker_embedding_shape() const;
    uint32_t get_output_sample_rate() const;
    void clear_dynamic_cache_after_batch();
    void report_perf_if_drained();
    void step() override;

private:
    class StepHook;

    // Per-request state that persists across step() calls. Qwen3-TTS has no equivalent of the
    // token-oriented GenerationStream SequenceGroup already owns, hence the separate map here.
    struct RequestState {
        SpeechGenerationConfig generation_config;
        std::chrono::steady_clock::time_point start_time;
        MicroSeconds tokenization_duration{0};
        ov::Tensor speaker_embedding;
        qwen3_tts::TrailingText trailing_text;
        ov::Tensor ref_codec_ids;
        // The request's codec frames. For audio-streaming requests it decodes finished chunks as frames arrive,
        // and they are pushed to `stream` (consumed incrementally via SpeechGenerationHandle::read()).
        std::optional<qwen3_tts::UtteranceFrames> frames;
        size_t streamed_samples = 0;
        SpeechGenerationStream::Ptr stream;
        // Input streaming: the request waits (its group is paused) for the text term of this generation step. The
        // frame's codec embedding is already in the sequence as a placeholder; the text term is added when it arrives.
        SequenceGroup::Ptr group;
        std::optional<size_t> awaiting_step;
        std::vector<float> pending_codec_embed;
    };

    SpeechGenerationHandle register_request(uint64_t request_id,
                                            const ov::Tensor& talker_prefill,
                                            const ov::Tensor& tts_pad,
                                            const ov::Tensor& trailing_text_hidden,
                                            bool incremental_text,
                                            const SpeechGenerationConfig& generation_config,
                                            const ov::Tensor& speaker_embedding,
                                            const ov::Tensor& ref_codec_ids,
                                            MicroSeconds tokenization_duration,
                                            std::chrono::steady_clock::time_point request_start_time,
                                            bool stream_audio,
                                            std::unique_lock<std::mutex>& state_lock);
    void resume_if_text_ready(RequestState& state);

    ov::Tensor get_last_hidden_state(const Sequence::Ptr& sequence) const;
    std::vector<IStepHook::RequestOutcome> after_sampling(const std::vector<SequenceGroup::Ptr>& requests);
    void finish_request(const SequenceGroup::Ptr& sequence_group, GenerationStatus status);
    void fail_request(const SequenceGroup::Ptr& sequence_group, std::exception_ptr error) noexcept;
    IStepHook::RequestOutcome process_new_frame(const SequenceGroup::Ptr& sequence_group,
                                                const Sequence::Ptr& sequence,
                                                RequestState& state,
                                                const std::vector<int64_t>* generated_groups = nullptr);
    void push_audio_chunk(RequestState& state, const std::vector<float>& samples);
    void finalize_request(const SequenceGroup::Ptr& sequence_group, RequestState& state);

    Qwen3TTSCodecEngine m_engine;
    std::mutex m_request_state_mutex;
    std::unordered_map<uint64_t, RequestState> m_request_state;
    size_t m_talker_scheduled_request_groups = 0;
    size_t m_subtalker_codec_frames = 0;
    std::map<size_t, size_t> m_subtalker_frames_per_step;
};

// Names the continuous-batching engine for the input-streaming session, which is not a friend of
// ContinuousBatchingPipeline.
struct Qwen3TTSCbEngineAccess {
    using Engine = ContinuousBatchingPipeline::Qwen3TTSContinuousBatchingImpl;
};

}  // namespace genai
}  // namespace ov

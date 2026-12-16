// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "openvino/genai/automatic_speech_recognition/generation_config.hpp"
#include "openvino/genai/automatic_speech_recognition/perf_metrics.hpp"
#include "openvino/genai/automatic_speech_recognition/voice_activity_detector.hpp"
#include "openvino/genai/visibility.hpp"

namespace ov::genai {

class ASRPipeline;
class ASRStreamingSessionImpl;
class ASRStreamingCoordinator;

/// Parameters of an ASRStreamingSession. Invalid values throw in the ASRStreamingSession constructor.
struct OPENVINO_GENAI_EXPORTS ASRStreamingConfig {
    /// Duration of new audio required before read() runs a decode pass, and the unit of the chunk counts below.
    /// Must be > 0.
    float chunk_size_sec = 2.0f;
    /// Re-decode models: maximum audio window decoded per pass, in chunks. 0 = unbounded. Must be 0 or greater than
    /// both window_rollback_chunk_num and warmup_pass_num.
    size_t window_max_chunk_num = 8;
    /// Re-decode models: chunks of already decoded audio the window is trimmed back to when it exceeds
    /// window_max_chunk_num.
    size_t window_rollback_chunk_num = 3;
    /// Re-decode models: the first warmup_pass_num decode passes never commit text; the pass right after also runs
    /// prefix-free. Must be less than window_max_chunk_num when the latter is nonzero.
    size_t warmup_pass_num = 1;
    /// Re-decode models: tokens at the tail of each pass treated as unstable and excluded from committed text.
    size_t context_rollback_token_num = 5;
};

/// Result of one decode pass of an ASRStreamingSession.
struct OPENVINO_GENAI_EXPORTS ASRStreamingResult {
    std::string language;
    /// All stable text so far. Append-only across results.
    std::string committed_text;
    /// Stable text added by this result.
    std::string new_committed_text;
    /// Unstable tail that may change in the next result. Always empty for native streaming models.
    std::string partial_text;
    /// True for the last result after end(). partial_text is empty for the final result.
    bool is_final = false;
    /// Metrics of this decode pass.
    ASRPerfMetrics perf_metrics;
    /// True when the current speech segment is complete. Without voice activity detection the whole recording is one
    /// speech segment, completed by the final result.
    bool is_segment_end = false;
    /// The completed speech segment's interval in seconds on the original input timeline; populated when
    /// is_segment_end is true.
    std::optional<SpeechTimestamp> segment_timestamp;
};

/**
 * @brief Streaming transcription of one audio stream.
 *
 * push() only buffers audio. read() returns the next result and runs the decode pass that produces it on the calling
 * thread. end() closes input; subsequent read() calls drain the remaining audio and the last result has
 * is_final == true.
 *
 * Threading: push() and end() may be called from one producer thread while read() is called from one consumer thread.
 * Sessions of one pipeline may be used from different threads. The pipeline's concurrency slot is reserved by the
 * first read() that runs a decode pass and released as soon as the last decode pass (after end()) completes.
 * read() throws if the pipeline cannot serve another concurrent session at that point. The session co-owns the
 * pipeline implementation and may outlive the ASRPipeline.
 */
class OPENVINO_GENAI_EXPORTS ASRStreamingSession {
public:
    ASRStreamingSession(ASRPipeline& pipeline,
                        const ASRStreamingConfig& streaming_config = {},
                        const std::optional<ASRGenerationConfig>& generation_config = std::nullopt);

    ~ASRStreamingSession();
    /// Move-only: a session is one live audio stream, so it can't be copied. Moving lets a session be returned from a
    /// function or kept in a container, for example one per server connection. The session slot moves with it; a
    /// moved-from session throws on use. Don't move a session while another thread is inside one of its calls.
    ASRStreamingSession(ASRStreamingSession&&) noexcept;
    ASRStreamingSession& operator=(ASRStreamingSession&&) noexcept;

    /// Append mono 16 kHz float32 PCM. Never runs inference. Throws after end().
    void push(const std::vector<float>& pcm16k);

    /// Close input. May be called once.
    void end();

    /// Return the next result, or std::nullopt if no decode pass is due (not enough buffered audio and end() not
    /// called) or the final result was already returned. Blocks while the decode pass runs. Throws if this is the
    /// first read() to need a decode pass and the pipeline cannot serve another concurrent session right now.
    std::optional<ASRStreamingResult> read();

private:
    friend class ASRStreamingCoordinator;
    explicit ASRStreamingSession(std::unique_ptr<ASRStreamingCoordinator>&& coordinator);

    std::unique_ptr<ASRStreamingSessionImpl> m_impl;
    std::unique_ptr<ASRStreamingCoordinator> m_coordinator;
};

}  // namespace ov::genai

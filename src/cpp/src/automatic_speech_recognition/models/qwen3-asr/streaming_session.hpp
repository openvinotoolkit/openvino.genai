// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <deque>
#include <memory>
#include <string>
#include <vector>

#include "automatic_speech_recognition/streaming_session_impl_base.hpp"
#include "openvino/genai/automatic_speech_recognition/pipeline.hpp"

namespace ov::genai {

class Qwen3ASRPipelineBase;

class Qwen3ASRStreamingSessionImpl final : public ASRStreamingSessionImpl {
public:
    Qwen3ASRStreamingSessionImpl(Qwen3ASRPipelineBase* pipeline,
                                 const ASRStreamingConfig& streaming_config,
                                 const ASRGenerationConfig& generation_config);

    std::unique_ptr<ASRStreamingSessionImpl> fresh() const override;

protected:
    ASRStreamingResult process(const std::vector<float>& audio, bool is_last) override;

private:
    void decode_current_accum(ASRPerfMetrics& perf_metrics);
    // Trims context_rollback_token_num off the tail of an arbitrary raw string (retrying with a
    // larger rollback on a UTF-8 boundary corruption). Operates on a plain parameter rather than
    // a persistent member so callers can apply it to any candidate string without mutating state.
    std::string trim_rollback(const std::string& raw) const;
    // Rebuilds the decoder-facing prefix fresh from m_commit_history every pass -- see the comment
    // on m_commit_history for why this is a pure function of bounded history rather than a chain.
    std::string bounded_prefix() const;
    // Tag-free concatenation of m_commit_history's deltas -- the same text bounded_prefix() wraps
    // with a language tag, exposed separately so decode_current_accum() can use its length as the
    // split point for this pass's own delta (see the delta-computation comment there).
    std::string history_text() const;

    Qwen3ASRPipelineBase* m_pipeline;  // non-owning; ASRStreamingSessionImpl co-owns the pipeline
    ASRStreamingConfig m_streaming_config;
    ASRGenerationConfig m_generation_config;

    std::vector<float> m_audio_accum;

    // Committed (parsed, tag-free) text, split into runs by the decode pass in which each run was first seen in the
    // decoder's output (see assign_first_seen_passes()). That pass's newest chunk holds the audio the words were
    // spoken in, while the pass that committed them can be later, because the last tokens of every pass are held back
    // as unstable. bounded_prefix() rebuilds the decoder's prefix by concatenating these fresh every pass -- never a
    // persistent chain that could silently erode. Entries are evicted in decode_current_accum() once
    // m_total_dropped_samples has advanced past the absolute sample range of the chunk they were first seen in, so a
    // prefix does not contain text whose audio left the window.
    struct CommitRecord {
        size_t chunk_index;
        std::string text_delta;
    };
    std::deque<CommitRecord> m_commit_history;

    size_t m_chunk_count = 0;
    size_t m_chunk_size_samples;
    // Cumulative samples ever dropped from the front of m_audio_accum by apply_sliding_window_drop().
    // Since m_audio_accum is always a contiguous suffix of the full session audio, this is exactly
    // the absolute sample offset of m_audio_accum's current front within that full stream.
    size_t m_total_dropped_samples = 0;

    std::string m_current_language;
    std::string m_current_text;
    std::string m_current_committed_text;
    std::string m_current_new_committed_text;
    std::string m_current_partial_text;

    // Consecutive decode passes whose decoded text equalled the previous pass's.
    size_t m_repeat_pass_count = 0;

    // The decode pass in which each byte of m_current_partial_text was first seen.
    std::vector<size_t> m_partial_first_seen;

    // True while the next committed text follows existing committed text but was decoded without a prefix, because
    // every history entry was evicted with its audio.
    bool m_join_pending = false;
};

}  // namespace ov::genai

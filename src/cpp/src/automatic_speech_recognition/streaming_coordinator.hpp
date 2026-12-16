// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "openvino/genai/automatic_speech_recognition/streaming_session.hpp"
#include "openvino/genai/automatic_speech_recognition/voice_activity_detector.hpp"

namespace ov::genai {

class ASRPipelineImplBase;

class ASRStreamingCoordinator {
public:
    static ASRStreamingSession create_session(const std::shared_ptr<ASRPipelineImplBase>& owner,
                                              std::unique_ptr<ASRStreamingSessionImpl>&& prototype,
                                              size_t chunk_size_samples,
                                              VADStreamingSession&& vad);

    ASRStreamingCoordinator(const std::shared_ptr<ASRPipelineImplBase>& owner,
                            std::unique_ptr<ASRStreamingSessionImpl>&& prototype,
                            size_t chunk_size_samples,
                            VADStreamingSession&& vad);
    ~ASRStreamingCoordinator();
    ASRStreamingCoordinator(const ASRStreamingCoordinator&) = delete;
    ASRStreamingCoordinator& operator=(const ASRStreamingCoordinator&) = delete;

    void push(const std::vector<float>& pcm16k);
    void end();
    std::optional<ASRStreamingResult> read();

private:
    struct Consumed;

    void forward_piece();
    std::optional<VADStreamingResult> read_vad();
    void fail();
    std::optional<ASRStreamingResult> deliver_pending();
    std::optional<ASRStreamingResult> deliver_completion();

    std::shared_ptr<ASRPipelineImplBase> m_owner;
    std::unique_ptr<ASRStreamingSessionImpl> m_prototype;
    size_t m_chunk_size_samples;

    std::mutex m_input_mutex;
    std::vector<float> m_input;
    bool m_input_ended = false;
    bool m_failed = false;

    std::mutex m_read_mutex;
    std::vector<float> m_staged;
    size_t m_staged_position = 0;
    bool m_input_closed = false;

    VADStreamingSession m_vad;
    bool m_vad_ended = false;
    bool m_vad_done = false;

    std::optional<VADStreamingResult> m_piece;
    bool m_piece_pushed = false;

    std::unique_ptr<ASRStreamingSessionImpl> m_inner;
    bool m_inner_ended = false;
    bool m_inner_needs_input = false;
    std::unique_ptr<Consumed> m_pending;

    std::string m_committed;
    std::string m_language;
    bool m_join_pending = false;
    double m_segment_start_ts = 0.0;
    double m_segment_end_ts = 0.0;
    bool m_final_returned = false;
};

}  // namespace ov::genai

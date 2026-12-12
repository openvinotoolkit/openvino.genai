// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Adapted from WindowDetector and FsmnVADStreaming in FunASR (MIT License, Copyright (c) 2025 FunASR), offline
// multiple-utterance mode with dynamic_silence=False:
// https://github.com/modelscope/FunASR/blob/904cd18681b8083de5e1039bd0ecebc4f49ede60/funasr/models/fsmn_vad_streaming/model.py#L218-L1302

#include "automatic_speech_recognition/vad/fsmn_vad_segmenter.hpp"

#include <algorithm>
#include <cmath>

#include "openvino/core/except.hpp"

namespace {

constexpr int64_t FRAME_MS = 10;
constexpr int64_t SILENCE_TO_SPEECH_FRAMES = 150 / FRAME_MS;
constexpr int64_t SPEECH_TO_SILENCE_MS = 150;
constexpr int64_t SPEECH_TO_SILENCE_FRAMES = SPEECH_TO_SILENCE_MS / FRAME_MS;
constexpr int64_t LOOKBACK_START_FRAMES = 200 / FRAME_MS;
constexpr int64_t LOOKAHEAD_END_FRAMES = 100 / FRAME_MS;
constexpr double DECIBEL_THRESHOLD = -100.0;
constexpr double SNR_THRESHOLD = -100.0;
constexpr double NOISE_FRAMES_FOR_SNR = 100.0;

static_assert(ov::genai::fsmn_vad::FRAME_SAMPLES * 1000 == static_cast<size_t>(FRAME_MS) * ov::genai::VAD_SAMPLE_RATE);

}  // namespace

namespace ov::genai::fsmn_vad {

FSMNVADSegmenter::AudioChange FSMNVADSegmenter::WindowDetector::detect_one_frame(const bool is_speech) {
    const int64_t state = is_speech ? 1 : 0;
    m_sum += state - m_window[m_position];
    m_window[m_position] = state;
    m_position = (m_position + 1) % m_window.size();
    if (!m_previous_is_speech && m_sum >= SILENCE_TO_SPEECH_FRAMES) {
        m_previous_is_speech = true;
        return AudioChange::silence_to_speech;
    }
    if (m_previous_is_speech && m_sum <= SPEECH_TO_SILENCE_FRAMES) {
        m_previous_is_speech = false;
        return AudioChange::speech_to_silence;
    }
    return m_previous_is_speech ? AudioChange::speech_to_speech : AudioChange::silence_to_silence;
}

void FSMNVADSegmenter::WindowDetector::reset() {
    m_window.fill(0);
    m_sum = 0;
    m_position = 0;
    m_previous_is_speech = false;
}

// Same end-silence threshold as upstream init_cache(): max_end_silence_time - speech_to_sil_time_thres.
FSMNVADSegmenter::FSMNVADSegmenter(const SegmentationConfig& config) {
    OPENVINO_ASSERT(config.max_end_silence_time_ms <= MAX_DURATION_MS,
                    "max_end_silence_time_ms must not exceed ",
                    MAX_DURATION_MS,
                    ", got ",
                    config.max_end_silence_time_ms);
    OPENVINO_ASSERT(config.max_single_segment_time_ms <= MAX_DURATION_MS,
                    "max_single_segment_time_ms must not exceed ",
                    MAX_DURATION_MS,
                    ", got ",
                    config.max_single_segment_time_ms);
    OPENVINO_ASSERT(std::isfinite(config.speech_noise_threshold),
                    "speech_noise_threshold must be finite, got ",
                    config.speech_noise_threshold);
    m_max_end_silence_ms = static_cast<int64_t>(config.max_end_silence_time_ms) - SPEECH_TO_SILENCE_MS;
    m_max_segment_ms = static_cast<int64_t>(config.max_single_segment_time_ms);
    m_speech_noise_threshold = config.speech_noise_threshold;
}

void FSMNVADSegmenter::push(const float silence_probability, const float decibel, const bool is_final_frame) {
    OPENVINO_ASSERT(!m_finished, "FSMN-VAD frame pushed after the final frame");
    OPENVINO_ASSERT(std::isfinite(silence_probability) && silence_probability >= 0.0f && silence_probability <= 1.0f,
                    "FSMN-VAD silence probability must be in [0, 1], got ",
                    silence_probability,
                    " at frame ",
                    m_frame);
    OPENVINO_ASSERT(std::isfinite(decibel),
                    "FSMN-VAD frame energy must be finite, got ",
                    decibel,
                    " at frame ",
                    m_frame);
    const int64_t frame = m_frame++;
    m_finished = is_final_frame;
    const bool is_speech = is_speech_frame(silence_probability, decibel);

    switch (m_window.detect_one_frame(is_speech)) {
    case AudioChange::silence_to_speech:
        m_continuous_silence_frames = 0;
        if (m_state == VadState::start_point_not_detected) {
            const int64_t start_frame =
                std::max(m_data_buf_start_frame, frame - static_cast<int64_t>(WINDOW_FRAMES) - LOOKBACK_START_FRAMES);
            on_voice_start(start_frame, false);
            m_state = VadState::in_speech_segment;
            for (int64_t pending = start_frame + 1; pending <= frame; ++pending) {
                on_voice_detected(pending);
            }
        } else if (m_state == VadState::in_speech_segment) {
            for (int64_t pending = m_latest_confirmed_speech_frame + 1; pending < frame; ++pending) {
                on_voice_detected(pending);
            }
            continue_speech(frame, is_final_frame);
        }
        break;
    case AudioChange::speech_to_silence:
    case AudioChange::speech_to_speech:
        m_continuous_silence_frames = 0;
        if (m_state == VadState::in_speech_segment) {
            continue_speech(frame, is_final_frame);
        }
        break;
    case AudioChange::silence_to_silence:
        ++m_continuous_silence_frames;
        if (m_state == VadState::start_point_not_detected) {
            const int64_t start_latency_frames = static_cast<int64_t>(WINDOW_FRAMES) + LOOKBACK_START_FRAMES;
            if (is_final_frame && m_end_points_detected == 0) {
                // Like upstream DetectOneFrame(), a recording with no detected end point is closed by
                // OnVoiceStart(0, True) and OnVoiceEnd(0, True, False), which only update the bookkeeping.
                for (int64_t pending = m_latest_confirmed_silence_frame + 1; pending < frame; ++pending) {
                    on_silence_detected(pending);
                }
                on_voice_start(0, true);
                on_voice_end(0, true);
                m_state = VadState::end_point_detected;
            } else if (frame >= start_latency_frames) {
                on_silence_detected(frame - start_latency_frames);
            }
        } else if (m_state == VadState::in_speech_segment) {
            if (FRAME_MS * m_continuous_silence_frames >= m_max_end_silence_ms) {
                const int64_t lookback_frames =
                    std::max<int64_t>(0, m_max_end_silence_ms / FRAME_MS - LOOKAHEAD_END_FRAMES - 1);
                end_speech(frame - lookback_frames);
            } else if (exceeds_max_segment(frame) || is_final_frame) {
                end_speech(frame);
            } else if (m_continuous_silence_frames <= LOOKAHEAD_END_FRAMES) {
                on_voice_detected(frame);
            }
        }
        break;
    }
    if (m_state == VadState::end_point_detected) {
        reset_detection();
    }
}

std::vector<SpeechSegment> FSMNVADSegmenter::segments() const {
    std::vector<SpeechSegment> segments;
    segments.reserve(m_segments.size());
    for (const FrameSegment& segment : m_segments) {
        segments.push_back({static_cast<size_t>(segment.start_frame) * FRAME_SAMPLES,
                            static_cast<size_t>(segment.end_frame) * FRAME_SAMPLES});
    }
    return segments;
}

bool FSMNVADSegmenter::is_last_segment_open() const {
    return !m_segments.empty() && m_state == VadState::in_speech_segment;
}

size_t FSMNVADSegmenter::pending_audio_start() const {
    return static_cast<size_t>(m_data_buf_start_frame) * FRAME_SAMPLES;
}

void FSMNVADSegmenter::discard_closed_segments(const size_t count) {
    OPENVINO_ASSERT(count == 0 || count < m_segments.size(),
                    "Cannot discard ",
                    count,
                    " of ",
                    m_segments.size(),
                    " FSMN-VAD segments; the last segment is kept");
    m_segments.erase(m_segments.begin(), m_segments.begin() + static_cast<std::ptrdiff_t>(count));
}

bool FSMNVADSegmenter::is_speech_frame(const double silence_probability, const double decibel) {
    if (decibel < DECIBEL_THRESHOLD) {
        return false;
    }
    const double snr = decibel - m_noise_average_decibel;
    const double noise_log_probability = std::log(silence_probability);
    const double speech_log_probability = std::log(1.0 - silence_probability);
    if (std::exp(speech_log_probability) >= std::exp(noise_log_probability) + m_speech_noise_threshold) {
        return snr >= SNR_THRESHOLD && decibel >= DECIBEL_THRESHOLD;
    }
    if (m_noise_average_decibel < -99.9) {
        m_noise_average_decibel = decibel;
    } else {
        m_noise_average_decibel =
            (decibel + m_noise_average_decibel * (NOISE_FRAMES_FOR_SNR - 1)) / NOISE_FRAMES_FOR_SNR;
    }
    return false;
}

void FSMNVADSegmenter::pop_data_buf_till_frame(const int64_t frame) {
    m_data_buf_start_frame = std::max(m_data_buf_start_frame, frame);
}

void FSMNVADSegmenter::pop_data_to_output_buf(const int64_t frame, const bool starts_segment) {
    pop_data_buf_till_frame(frame);
    if (m_segments.empty() || starts_segment) {
        m_segments.push_back({frame, frame});
    }
    ++m_data_buf_start_frame;
    m_segments.back().end_frame = frame + 1;
}

void FSMNVADSegmenter::on_silence_detected(const int64_t frame) {
    m_latest_confirmed_silence_frame = frame;
    if (m_state == VadState::start_point_not_detected) {
        pop_data_buf_till_frame(frame);
    }
}

void FSMNVADSegmenter::on_voice_detected(const int64_t frame) {
    m_latest_confirmed_speech_frame = frame;
    pop_data_to_output_buf(frame, false);
}

void FSMNVADSegmenter::on_voice_start(const int64_t frame, const bool fake_result) {
    if (m_confirmed_start_frame == -1) {
        m_confirmed_start_frame = frame;
    }
    if (!fake_result && m_state == VadState::start_point_not_detected) {
        pop_data_to_output_buf(m_confirmed_start_frame, true);
    }
}

void FSMNVADSegmenter::on_voice_end(const int64_t frame, const bool fake_result) {
    for (int64_t pending = m_latest_confirmed_speech_frame + 1; pending < frame; ++pending) {
        on_voice_detected(pending);
    }
    if (m_confirmed_end_frame == -1) {
        m_confirmed_end_frame = frame;
    }
    if (!fake_result) {
        pop_data_to_output_buf(m_confirmed_end_frame, false);
    }
    ++m_end_points_detected;
}

void FSMNVADSegmenter::end_speech(const int64_t frame) {
    on_voice_end(frame, false);
    m_state = VadState::end_point_detected;
}

bool FSMNVADSegmenter::exceeds_max_segment(const int64_t frame) const {
    return FRAME_MS * (frame - m_confirmed_start_frame + 1) > m_max_segment_ms;
}

void FSMNVADSegmenter::continue_speech(const int64_t frame, const bool is_final_frame) {
    if (exceeds_max_segment(frame) || is_final_frame) {
        end_speech(frame);
    } else {
        on_voice_detected(frame);
    }
}

// Mirrors upstream ResetDetection(): the noise estimate, emitted segments, end-point count and recording position
// carry over to later utterances.
void FSMNVADSegmenter::reset_detection() {
    m_continuous_silence_frames = 0;
    m_latest_confirmed_speech_frame = 0;
    m_latest_confirmed_silence_frame = -1;
    m_confirmed_start_frame = -1;
    m_confirmed_end_frame = -1;
    m_state = VadState::start_point_not_detected;
    m_window.reset();
}

}  // namespace ov::genai::fsmn_vad

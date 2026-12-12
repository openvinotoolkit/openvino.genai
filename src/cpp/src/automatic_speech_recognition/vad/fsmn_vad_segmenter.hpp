// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "automatic_speech_recognition/vad/speech_segment.hpp"

namespace ov::genai::fsmn_vad {

constexpr size_t FRAME_SAMPLES = 160;
constexpr size_t MAX_DURATION_MS = static_cast<size_t>(std::numeric_limits<int64_t>::max());

struct SegmentationConfig {
    size_t max_end_silence_time_ms = 800;
    size_t max_single_segment_time_ms = 60000;
    double speech_noise_threshold = 0.6;
};

/**
 * @brief Port of FunASR FsmnVADStreaming offline segmentation with fixed thresholds (dynamic_silence=False)
 * for 10 ms frames of 16 kHz audio.
 *
 * Frames are pushed one at a time in recording order, and the last frame of the recording must be marked final.
 * The reference raises for silence probabilities of exactly 0 and 1; here its log/exp comparison takes the IEEE
 * limits instead.
 */
class FSMNVADSegmenter {
public:
    /**
     * @throws ov::Exception if a duration exceeds MAX_DURATION_MS or the threshold is not finite.
     */
    explicit FSMNVADSegmenter(const SegmentationConfig& config);

    /**
     * @param silence_probability Model probability of class 0 (silence) for the frame.
     * @param decibel Energy of the frame's input samples in dB, as written by FSMNVADFeatureExtractor::extract.
     * @throws ov::Exception if the probability is not in [0, 1], the energy is not finite, or a frame
     * follows the final frame.
     */
    void push(float silence_probability, float decibel, bool is_final_frame);

    /**
     * Returns retained speech intervals in original-recording sample indices.
     * Segment starts are fixed; the current segment's end can only advance.
     * Pruned intervals are omitted.
     */
    std::vector<SpeechSegment> segments() const;

    /**
     * True if a segment exists and its end has not been detected.
     * A segment first detected on the final frame remains marked open.
     */
    bool is_last_segment_open() const;

    /**
     * Sample index where audio that may still be added to a speech segment begins.
     */
    size_t pending_audio_start() const;

    /**
     * Removes the first count closed-segment records without changing detection state.
     * Consume their output first; the last record is always retained.
     * @throws ov::Exception if count exceeds the record count or would remove the last record.
     */
    void discard_closed_segments(size_t count);

private:
    enum class VadState { start_point_not_detected, in_speech_segment, end_point_detected };

    enum class AudioChange { speech_to_speech, speech_to_silence, silence_to_silence, silence_to_speech };

    struct FrameSegment {
        int64_t start_frame;
        int64_t end_frame;
    };

    static constexpr size_t WINDOW_FRAMES = 20;

    class WindowDetector {
    public:
        AudioChange detect_one_frame(bool is_speech);
        void reset();

    private:
        std::array<int64_t, WINDOW_FRAMES> m_window{};
        int64_t m_sum = 0;
        size_t m_position = 0;
        bool m_previous_is_speech = false;
    };

    bool is_speech_frame(double silence_probability, double decibel);
    void pop_data_buf_till_frame(int64_t frame);
    void pop_data_to_output_buf(int64_t frame, bool starts_segment);
    void on_silence_detected(int64_t frame);
    void on_voice_detected(int64_t frame);
    void on_voice_start(int64_t frame, bool fake_result);
    void on_voice_end(int64_t frame, bool fake_result);
    void end_speech(int64_t frame);
    bool exceeds_max_segment(int64_t frame) const;
    void continue_speech(int64_t frame, bool is_final_frame);
    void reset_detection();

    int64_t m_max_end_silence_ms = 0;
    int64_t m_max_segment_ms = 0;
    double m_speech_noise_threshold = 0.0;
    WindowDetector m_window;
    VadState m_state = VadState::start_point_not_detected;
    std::vector<FrameSegment> m_segments;
    int64_t m_frame = 0;
    bool m_finished = false;
    int64_t m_data_buf_start_frame = 0;
    int64_t m_latest_confirmed_speech_frame = 0;
    int64_t m_latest_confirmed_silence_frame = -1;
    int64_t m_continuous_silence_frames = 0;
    int64_t m_confirmed_start_frame = -1;
    int64_t m_confirmed_end_frame = -1;
    int64_t m_end_points_detected = 0;
    double m_noise_average_decibel = -100.0;
};

}  // namespace ov::genai::fsmn_vad

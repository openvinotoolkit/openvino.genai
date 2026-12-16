// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <filesystem>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "openvino/core/any.hpp"
#include "openvino/genai/visibility.hpp"
#include "openvino/runtime/properties.hpp"

namespace ov::genai {

/**
 * @brief Speech interval on the input audio timeline in seconds, [start_ts, end_ts).
 */
struct SpeechTimestamp {
    double start_ts = 0.0;
    double end_ts = 0.0;
};

/**
 * @brief Nominal silence duration in milliseconds used to end a speech segment.
 *
 * A rolling 200 ms window determines the speech/silence state. Silence is counted in 10 ms frames after the
 * state switches to silence. Must not exceed 2^63 - 1. Default: 800.
 */
static constexpr ov::Property<size_t> max_end_silence_time_ms{"max_end_silence_time_ms"};

/**
 * @brief Nominal maximum speech segment duration in milliseconds.
 *
 * A segment is cut on the first 10 ms frame past the limit, but not before its start is confirmed, so segments can
 * be longer than the limit. Speech after a cut is reported only if it is detected again, so a short tail can be
 * dropped. Must not exceed 2^63 - 1. Default: 60000.
 */
static constexpr ov::Property<size_t> max_single_segment_time_ms{"max_single_segment_time_ms"};

/**
 * @brief Probability margin used to classify each frame.
 *
 * A frame passes the probability test when its speech probability is at least its silence probability plus
 * this margin. Must be finite. Default: 0.6.
 */
static constexpr ov::Property<double> speech_noise_threshold{"speech_noise_threshold"};

/**
 * @brief Standalone voice activity detector for mono 16 kHz float PCM.
 *
 * Supports the official funasr/fsmn-vad checkpoint exported with genai-cli.
 * Uses FunASR fixed-mode segmentation; each call starts with fresh model state.
 * @note Calls on the same instance must be sequential.
 */
class OPENVINO_GENAI_EXPORTS VAD {
public:
    /**
     * @brief Loads and compiles an exported FSMN-VAD model.
     * @param models_path Directory containing config.json with model_type "fsmn_vad",
     * openvino_model.xml, openvino_model.bin and am.mvn.
     * @param device OpenVINO device, e.g. "CPU".
     * @param properties OpenVINO compile properties. Inference precision defaults to f32 unless set.
     * Segmentation properties are rejected here; pass them to get_speech_timestamps().
     */
    VAD(const std::filesystem::path& models_path, const std::string& device, const ov::AnyMap& properties = {});

    template <typename... Properties,
              typename std::enable_if<ov::util::StringAny<Properties...>::value, bool>::type = true>
    VAD(const std::filesystem::path& models_path, const std::string& device, Properties&&... properties)
        : VAD(models_path, device, ov::AnyMap{std::forward<Properties>(properties)...}) {}

    ~VAD();

    /**
     * @brief Detects speech in one recording.
     * @param audio Mono 16 kHz float PCM samples.
     * @param properties Optional max_end_silence_time_ms, max_single_segment_time_ms and speech_noise_threshold.
     * Missing properties use their defaults; other properties are rejected.
     * @return One outer entry containing sorted, non-overlapping speech intervals in seconds, without rounding.
     * The entry is empty when no speech is detected, including inputs shorter than 400 samples.
     * @throws ov::Exception for non-finite audio, invalid options or model output, or inference failures.
     */
    std::vector<std::vector<SpeechTimestamp>> get_speech_timestamps(const std::vector<float>& audio,
                                                                    const ov::AnyMap& properties = {});

    template <typename... Properties>
    util::EnableIfAllStringAny<std::vector<std::vector<SpeechTimestamp>>, Properties...> get_speech_timestamps(
        const std::vector<float>& audio,
        Properties&&... properties) {
        return get_speech_timestamps(audio, ov::AnyMap{std::forward<Properties>(properties)...});
    }

private:
    class Impl;
    std::unique_ptr<Impl> m_impl;
};

}  // namespace ov::genai

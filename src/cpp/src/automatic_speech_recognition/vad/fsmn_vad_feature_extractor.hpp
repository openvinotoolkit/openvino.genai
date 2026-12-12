// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <filesystem>
#include <span>
#include <vector>

#include "audio_processing/cmvn.hpp"
#include "audio_processing/kaldi_fbank.hpp"

namespace ov::genai::fsmn_vad {

constexpr size_t LFR_WINDOW = 5;
constexpr size_t LFR_STRIDE = 1;
constexpr size_t FEATURE_SIZE = audio_processing::kaldi_fbank::MEL_BINS * LFR_WINDOW;

/**
 * Computes FSMN-VAD features (filter banks, LFR and CMVN) and per-frame energy.
 * Uses zero dither. Frame-range extraction matches the corresponding whole-recording rows.
 */
class FSMNVADFeatureExtractor {
public:
    /**
     * @throws ov::Exception if cmvn_file cannot be read as CMVN statistics of FEATURE_SIZE values. Numeric parsing
     * exceptions from std::stof are propagated.
     */
    explicit FSMNVADFeatureExtractor(const std::filesystem::path& cmvn_file);

    /**
     * Returns the number of complete 400-sample frames, spaced 160 samples apart.
     */
    static size_t frame_count(size_t sample_count);

    /**
     * Writes decibels.size() frames starting at recording frame first_frame.
     * Output row r corresponds to recording frame first_frame + r.
     * The output views must not overlap each other or audio.
     *
     * @param audio Mono 16 kHz PCM samples.
     * @param features decibels.size() rows of FEATURE_SIZE values.
     * @param decibels One value per frame: 10 * log10(sum(x^2) + 1e-6).
     * @throws ov::Exception if the frame range exceeds the audio or features has the wrong size.
     */
    void extract(std::span<const float> audio,
                 size_t first_frame,
                 std::span<float> features,
                 std::span<float> decibels) const;

private:
    audio_processing::CMVN m_cmvn;
};

/**
 * Feature rows and energies in dB, indexed from the start of the recording.
 */
struct FeatureRows {
    size_t first_frame = 0;
    std::vector<float> features;
    std::vector<float> energy_db;
};

/**
 * Extracts FSMN-VAD features as audio arrives.
 * Concatenating push() and finish() results matches extraction of the complete recording.
 * The supplied FSMNVADFeatureExtractor must outlive this object.
 */
class VADStreamingFeatureExtractor {
public:
    explicit VADStreamingFeatureExtractor(const FSMNVADFeatureExtractor& extractor);

    /**
     * Appends audio and returns rows with both future context frames available.
     * @throws ov::Exception if finish() has been called.
     */
    FeatureRows push(std::span<const float> audio);

    /**
     * Flushes remaining rows, repeating the last filter-bank frame for missing right context.
     * @throws ov::Exception if called more than once.
     */
    FeatureRows finish();

private:
    FeatureRows extract_until(size_t end_frame);

    const FSMNVADFeatureExtractor& m_extractor;
    std::vector<float> m_audio;
    size_t m_audio_first_frame = 0;
    size_t m_next_frame = 0;
    bool m_finished = false;
};

}  // namespace ov::genai::fsmn_vad

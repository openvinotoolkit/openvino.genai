// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>
#include <vector>

#include "audio_processing/cmvn.hpp"
#include "automatic_speech_recognition/models/fun-asr/feature_extractor.hpp"
#include "openvino/runtime/tensor.hpp"

namespace ov::genai {

/**
 * Extracts input features for SenseVoiceSmall.
 *
 * Reuses FunASRFeatureExtractor for Kaldi-compatible filter-bank extraction and
 * low-frame-rate (LFR) stacking, then applies the CMVN statistics loaded from
 * `am.mvn` to the resulting 560-dimensional feature vectors:
 *
 *     normalized = (feature + shift) * scale
 *
 * The output is a float32 tensor of shape [1, T, feature_size].
 */
class SenseVoiceSmallFeatureExtractor {
public:
    static constexpr size_t feature_size = FunASRFeatureExtractor::mel_bins * FunASRFeatureExtractor::lfr_window;

    SenseVoiceSmallFeatureExtractor(const std::filesystem::path& cmvn_file, float dither);

    ov::Tensor extract(const std::vector<float>& audio) const;

    /** Features of silence (zero samples) that fill exactly `frames` frames. */
    ov::Tensor extract_silence(size_t frames) const;

    /**
     * Features of `audio` followed by silence, for the audio zero padded to the number of frames of `silence`, the
     * result of extract_silence(). Only the audio and a short tail are processed, the rows that see only silence are
     * copied from `silence`.
     *
     * Without dither the result equals extract() of the zero padded audio. With dither it does not: the padding noise
     * is that of `silence`, so it is the same for every call, and the filter-bank frame shared by the two rows at the
     * boundary is extracted twice with independent noise.
     */
    ov::Tensor extract_padded(const std::vector<float>& audio, const ov::Tensor& silence) const;

private:
    FunASRFeatureExtractor m_fbank_lfr;
    audio_processing::CMVN m_cmvn;
};

}  // namespace ov::genai

// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "feature_extractor.hpp"

#include <algorithm>
#include <span>

#include "audio_processing/lfr.hpp"
#include "openvino/core/except.hpp"

namespace ov::genai {

FunASRFeatureExtractor::FunASRFeatureExtractor(float dither) : m_dither(dither) {}

ov::Tensor FunASRFeatureExtractor::extract(const std::vector<float>& audio) const {
    OPENVINO_ASSERT(audio.size() >= 2, "Fun-ASR input audio must contain at least 2 samples");
    const size_t effective_frame_length = std::min(frame_length, audio.size());
    const size_t frame_count = fbank_frames(audio.size());
    OPENVINO_ASSERT(frame_count > 0, "Fun-ASR input audio is too short to extract a frame");

    std::vector<float> fbank(frame_count * mel_bins);
    audio_processing::kaldi_fbank::compute_fbank(audio.data(),
                                                 frame_count,
                                                 effective_frame_length,
                                                 m_dither,
                                                 fbank.data());

    const size_t lfr_frame_count = output_frames(audio.size());
    ov::Tensor result(ov::element::f32, {1, lfr_frame_count, mel_bins * lfr_window});
    audio_processing::lfr::stack({.feature_size = mel_bins, .window = lfr_window, .stride = lfr_stride},
                                 frame_count,
                                 fbank,
                                 0,
                                 std::span(result.data<float>(), result.get_size()),
                                 0);
    return result;
}

}  // namespace ov::genai

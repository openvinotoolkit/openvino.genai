// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "automatic_speech_recognition/models/sensevoice/feature_extractor.hpp"

#include <algorithm>

#include "openvino/core/except.hpp"

namespace ov::genai {

SenseVoiceSmallFeatureExtractor::SenseVoiceSmallFeatureExtractor(const std::filesystem::path& cmvn_file, float dither)
    : m_fbank_lfr(dither),
      m_cmvn(cmvn_file, feature_size) {}

ov::Tensor SenseVoiceSmallFeatureExtractor::extract(const std::vector<float>& audio) const {
    ov::Tensor features = m_fbank_lfr.extract(audio);
    const ov::Shape shape = features.get_shape();
    m_cmvn.apply(features.data<float>(), shape[0] * shape[1]);
    return features;
}

ov::Tensor SenseVoiceSmallFeatureExtractor::extract_silence(size_t frames) const {
    return extract(std::vector<float>(FunASRFeatureExtractor::max_samples_for_frames(frames), 0.0f));
}

ov::Tensor SenseVoiceSmallFeatureExtractor::extract_padded(const std::vector<float>& audio,
                                                           const ov::Tensor& silence) const {
    using Fbank = FunASRFeatureExtractor;
    OPENVINO_ASSERT(audio.size() >= 2, "Fun-ASR input audio must contain at least 2 samples");
    const size_t frames = silence.get_shape()[1];
    const size_t padded_samples = Fbank::max_samples_for_frames(frames);
    OPENVINO_ASSERT(audio.size() <= padded_samples, "SenseVoiceSmall audio does not fit into ", frames, " frames.");

    // A row stacks filter-bank frames from `left_context` before to `lfr_window - left_context - 1` after its first
    // one. The first row whose frames all start after the audio ends sees only silence.
    constexpr size_t left_context = (Fbank::lfr_window - 1) / 2;
    const size_t audio_fbank_frames = (audio.size() + Fbank::frame_shift - 1) / Fbank::frame_shift;
    const size_t silent_row = (audio_fbank_frames + left_context + Fbank::lfr_stride - 1) / Fbank::lfr_stride;
    if (silent_row >= frames) {
        std::vector<float> padded(padded_samples, 0.0f);
        std::copy(audio.begin(), audio.end(), padded.begin());
        return extract(padded);
    }

    std::vector<float> head(Fbank::max_samples_for_frames(silent_row), 0.0f);
    std::copy(audio.begin(), audio.end(), head.begin());
    const ov::Tensor head_features = extract(head);

    ov::Tensor result(ov::element::f32, ov::Shape{1, frames, feature_size});
    float* output = result.data<float>();
    output = std::copy_n(head_features.data<const float>(), head_features.get_size(), output);
    std::copy(silence.data<const float>() + silent_row * feature_size,
              silence.data<const float>() + silence.get_size(),
              output);
    return result;
}

}  // namespace ov::genai

// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "automatic_speech_recognition/vad/fsmn_vad_feature_extractor.hpp"

#include <cmath>
#include <span>
#include <vector>

#include "audio_processing/lfr.hpp"
#include "openvino/core/except.hpp"

namespace {

using ov::genai::audio_processing::kaldi_fbank::FRAME_LENGTH;
using ov::genai::audio_processing::kaldi_fbank::FRAME_SHIFT;
using ov::genai::audio_processing::kaldi_fbank::MEL_BINS;

using ov::genai::fsmn_vad::LFR_STRIDE;
using ov::genai::fsmn_vad::LFR_WINDOW;

// Frame counts and energy alignment assume one LFR frame per filter-bank frame.
static_assert(LFR_STRIDE == 1);

constexpr ov::genai::audio_processing::lfr::Layout LFR_LAYOUT{.feature_size = MEL_BINS,
                                                              .window = LFR_WINDOW,
                                                              .stride = LFR_STRIDE};
constexpr double ENERGY_OFFSET = 0.000001;

float frame_decibel(const std::span<const float, FRAME_LENGTH> samples) {
    double energy = 0.0;
    for (size_t sample = 0; sample < FRAME_LENGTH; ++sample) {
        energy += static_cast<double>(samples[sample]) * samples[sample];
    }
    return static_cast<float>(10.0 * std::log10(energy + ENERGY_OFFSET));
}

}  // namespace

namespace ov::genai::fsmn_vad {

FSMNVADFeatureExtractor::FSMNVADFeatureExtractor(const std::filesystem::path& cmvn_file)
    : m_cmvn(cmvn_file, FEATURE_SIZE) {}

size_t FSMNVADFeatureExtractor::frame_count(const size_t sample_count) {
    return sample_count < FRAME_LENGTH ? 0 : 1 + (sample_count - FRAME_LENGTH) / FRAME_SHIFT;
}

void FSMNVADFeatureExtractor::extract(const std::span<const float> audio,
                                      const size_t first_frame,
                                      const std::span<float> features,
                                      const std::span<float> decibels) const {
    const size_t total_frames = frame_count(audio.size());
    const size_t count = decibels.size();
    OPENVINO_ASSERT(first_frame <= total_frames && count <= total_frames - first_frame,
                    "FSMN-VAD frames [",
                    first_frame,
                    ", ",
                    first_frame,
                    " + ",
                    count,
                    ") exceed the ",
                    total_frames,
                    " frames of the audio");
    OPENVINO_ASSERT(features.size() % FEATURE_SIZE == 0 && features.size() / FEATURE_SIZE == count,
                    "FSMN-VAD feature view of ",
                    features.size(),
                    " values does not hold ",
                    count,
                    " rows of ",
                    FEATURE_SIZE,
                    " values");
    if (count == 0) {
        return;
    }

    const audio_processing::lfr::FrameRange inputs =
        audio_processing::lfr::source_range(LFR_LAYOUT, total_frames, {first_frame, count});
    std::vector<float> fbank(inputs.count * MEL_BINS);
    audio_processing::kaldi_fbank::compute_fbank(audio.data() + inputs.first * FRAME_SHIFT,
                                                 inputs.count,
                                                 FRAME_LENGTH,
                                                 0.0f,
                                                 fbank.data());
    audio_processing::lfr::stack(LFR_LAYOUT, total_frames, fbank, inputs.first, features, first_frame);
    m_cmvn.apply(features.data(), count);

    for (size_t row = 0; row < count; ++row) {
        decibels[row] = frame_decibel(audio.subspan((first_frame + row) * FRAME_SHIFT).first<FRAME_LENGTH>());
    }
}

}  // namespace ov::genai::fsmn_vad

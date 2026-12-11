// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>

namespace ov::genai::audio_processing::kaldi_fbank {

constexpr size_t SAMPLING_RATE = 16000;
constexpr size_t FRAME_LENGTH = 400;
constexpr size_t FRAME_SHIFT = 160;
constexpr size_t MEL_BINS = 80;

/**
 * Computes Kaldi-compatible log-Mel features using the FunASR preset.
 *
 * @param samples Normalized mono audio sampled at SAMPLING_RATE.
 * Requires (frame_count - 1) * FRAME_SHIFT + frame_length samples when frame_count > 0.
 * @param frame_count Number of frames to compute.
 * @param frame_length Samples per frame, in [2, FRAME_LENGTH]; other values throw ov::Exception.
 * @param dither Gaussian noise standard deviation after PCM16 scaling.
 * Zero disables dither and allows equivalent block-wise extraction.
 * Nonzero dither is reseeded on every call.
 * @param output Caller-owned buffer of frame_count * MEL_BINS values.
 *
 * Buffer sizes are not checked.
 */
void compute_fbank(const float* samples, size_t frame_count, size_t frame_length, float dither, float* output);

}  // namespace ov::genai::audio_processing::kaldi_fbank

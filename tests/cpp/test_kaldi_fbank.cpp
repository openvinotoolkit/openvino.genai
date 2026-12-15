// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "audio_processing/kaldi_fbank.hpp"
#include "openvino/core/except.hpp"

using namespace ov::genai::audio_processing::kaldi_fbank;

namespace {

std::vector<float> pseudo_random_audio(const size_t size) {
    std::vector<float> audio(size);
    uint32_t state = 0x12345678;
    for (size_t index = 0; index < audio.size(); ++index) {
        state = state * 1664525 + 1013904223;
        audio[index] = static_cast<float>(static_cast<int>((state >> 8) & 0xffff) - 32768) / 32768.0f;
    }
    return audio;
}

}  // namespace

TEST(KaldiFbank, BlockwiseMatchesSingleCall) {
    constexpr size_t frame_count = 100;
    const std::vector<float> audio = pseudo_random_audio((frame_count - 1) * FRAME_SHIFT + FRAME_LENGTH);

    std::vector<float> single_call(frame_count * MEL_BINS, -1.0f);
    compute_fbank(audio.data(), frame_count, FRAME_LENGTH, 0.0f, single_call.data());

    std::vector<float> blockwise(frame_count * MEL_BINS, -2.0f);
    const std::vector<size_t> block_starts = {0, 1, 8, 50, frame_count};
    for (size_t block = 0; block + 1 < block_starts.size(); ++block) {
        const size_t first_frame = block_starts[block];
        compute_fbank(audio.data() + first_frame * FRAME_SHIFT,
                      block_starts[block + 1] - first_frame,
                      FRAME_LENGTH,
                      0.0f,
                      blockwise.data() + first_frame * MEL_BINS);
    }

    EXPECT_EQ(blockwise, single_call);
}

TEST(KaldiFbank, RejectsInvalidFrameLength) {
    const std::vector<float> audio = pseudo_random_audio(FRAME_LENGTH + 1);
    std::vector<float> output(MEL_BINS);

    for (const size_t frame_length : {size_t{0}, size_t{1}, FRAME_LENGTH + 1}) {
        EXPECT_THROW(compute_fbank(audio.data(), 1, frame_length, 0.0f, output.data()), ov::Exception)
            << "frame_length=" << frame_length;
    }
    for (const size_t frame_length : {size_t{2}, FRAME_LENGTH}) {
        EXPECT_NO_THROW(compute_fbank(audio.data(), 1, frame_length, 0.0f, output.data()))
            << "frame_length=" << frame_length;
    }
}

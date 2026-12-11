// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

#include "audio_processing/kaldi_fbank.hpp"
#include "audio_processing/lfr.hpp"
#include "openvino/core/except.hpp"

using namespace ov::genai::audio_processing::kaldi_fbank;
using namespace ov::genai::audio_processing::lfr;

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

namespace {

std::vector<float> indexed_rows(const size_t rows, const size_t feature_size) {
    std::vector<float> values(rows * feature_size);
    for (size_t index = 0; index < values.size(); ++index) {
        values[index] = static_cast<float>(index);
    }
    return values;
}

std::vector<float> original_stack(const std::vector<float>& source,
                                  const size_t frame_count,
                                  const size_t feature_size,
                                  const size_t window,
                                  const size_t stride) {
    const size_t lfr_frames = (frame_count + stride - 1) / stride;
    std::vector<float> result(lfr_frames * window * feature_size);
    float* output = result.data();
    const size_t left_context = (window - 1) / 2;
    for (size_t frame = 0; frame < lfr_frames; ++frame) {
        for (size_t context = 0; context < window; ++context) {
            const int64_t index = static_cast<int64_t>(frame * stride + context) - left_context;
            const size_t source_frame = static_cast<size_t>(std::clamp<int64_t>(index, 0, frame_count - 1));
            std::copy_n(source.data() + source_frame * feature_size, feature_size, output);
            output += feature_size;
        }
    }
    return result;
}

std::vector<float> stack_recording(const std::vector<float>& source, const size_t frame_count, const Layout& layout) {
    const size_t lfr_frames = output_frame_count(frame_count, layout.stride);
    std::vector<float> result(lfr_frames * layout.window * layout.feature_size, -1.0f);
    stack(layout, frame_count, source, 0, result, 0);
    return result;
}

}  // namespace

TEST(AudioProcessingLFR, MatchesOriginalIndexing) {
    const Layout fun_asr{80, 7, 6};
    const Layout fsmn_vad{80, 5, 1};
    const std::vector<std::pair<Layout, std::vector<size_t>>> cases{{fun_asr, {1, 2, 6, 7, 13}},
                                                                    {fsmn_vad, {1, 2, 5, 6}}};
    for (const auto& [layout, frame_counts] : cases) {
        for (const size_t frame_count : frame_counts) {
            const std::vector<float> source = indexed_rows(frame_count, layout.feature_size);
            EXPECT_EQ(stack_recording(source, frame_count, layout),
                      original_stack(source, frame_count, layout.feature_size, layout.window, layout.stride))
                << "window=" << layout.window << " stride=" << layout.stride << " frame_count=" << frame_count;
        }
    }
}

TEST(AudioProcessingLFR, SourceRangeCoversRequestedWindows) {
    const auto expect_range = [](const FrameRange range, const size_t first, const size_t count) {
        EXPECT_EQ(range.first, first);
        EXPECT_EQ(range.count, count);
    };

    expect_range(source_range({1, 5, 1}, 2345, {0, 1000}), 0, 1002);
    expect_range(source_range({1, 5, 1}, 2345, {1000, 1000}), 998, 1004);
    expect_range(source_range({1, 5, 1}, 2345, {2000, 345}), 1998, 347);
    expect_range(source_range({80, 7, 6}, 13, {1, 1}), 3, 7);
}

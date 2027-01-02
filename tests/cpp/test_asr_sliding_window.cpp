// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <cstddef>
#include <limits>
#include <numeric>
#include <vector>

#include "automatic_speech_recognition/sliding_window.hpp"

using ov::genai::apply_sliding_window_drop;

namespace {

constexpr size_t CHUNK = 4;

// Audio whose sample values equal their absolute index, so surviving samples identify which part of the stream they are.
std::vector<float> make_audio(size_t num_chunks) {
    std::vector<float> audio(num_chunks * CHUNK);
    std::iota(audio.begin(), audio.end(), 0.0f);
    return audio;
}

}  // namespace

TEST(ASRSlidingWindow, UnboundedWindowNeverDrops) {
    std::vector<float> audio = make_audio(100);
    EXPECT_EQ(apply_sliding_window_drop(audio, 99 * CHUNK, CHUNK, /*window_max_chunk_num=*/0, 2), 0u);
    EXPECT_EQ(audio.size(), 100 * CHUNK);
}

TEST(ASRSlidingWindow, AudioExactlyAtWindowIsKept) {
    std::vector<float> audio = make_audio(5);
    EXPECT_EQ(apply_sliding_window_drop(audio, 4 * CHUNK, CHUNK, /*window_max_chunk_num=*/5, 2), 0u);
    EXPECT_EQ(audio.size(), 5 * CHUNK);
}

TEST(ASRSlidingWindow, OneChunkOverTrimsToRollbackPlusNewestChunk) {
    constexpr size_t window_max_chunk_num = 5;
    constexpr size_t window_rollback_chunk_num = 2;
    std::vector<float> audio = make_audio(window_max_chunk_num + 1);

    const size_t dropped =
        apply_sliding_window_drop(audio, window_max_chunk_num * CHUNK, CHUNK, window_max_chunk_num, window_rollback_chunk_num);

    EXPECT_EQ(dropped, (window_max_chunk_num - window_rollback_chunk_num) * CHUNK);
    ASSERT_EQ(audio.size(), (window_rollback_chunk_num + 1) * CHUNK);
    // The newest samples survive and the oldest are the ones dropped.
    EXPECT_EQ(audio.front(), static_cast<float>(dropped));
    EXPECT_EQ(audio.back(), static_cast<float>((window_max_chunk_num + 1) * CHUNK - 1));
}

TEST(ASRSlidingWindow, NeverDropsAudioThatHasNotBeenDecoded) {
    // 10 chunks accumulated but only the first one has been decoded: the drop is capped at that one chunk.
    std::vector<float> audio = make_audio(10);
    const size_t dropped = apply_sliding_window_drop(audio, CHUNK, CHUNK, /*window_max_chunk_num=*/3, /*window_rollback_chunk_num=*/1);
    EXPECT_EQ(dropped, CHUNK);
    EXPECT_EQ(audio.size(), 9 * CHUNK);
    EXPECT_EQ(audio.front(), static_cast<float>(CHUNK));
}

TEST(ASRSlidingWindow, HugeChunkCountsSaturateInsteadOfWrapping) {
    constexpr size_t huge = std::numeric_limits<size_t>::max();
    std::vector<float> audio = make_audio(10);
    // A window too large to ever fill must not wrap around to a small value and trim aggressively.
    EXPECT_EQ(apply_sliding_window_drop(audio, 9 * CHUNK, CHUNK, huge, 2), 0u);
    EXPECT_EQ(audio.size(), 10 * CHUNK);
    // Likewise for a rollback margin too large to ever be exceeded by the audio.
    EXPECT_EQ(apply_sliding_window_drop(audio, 9 * CHUNK, CHUNK, 3, huge), 0u);
    EXPECT_EQ(audio.size(), 10 * CHUNK);
}

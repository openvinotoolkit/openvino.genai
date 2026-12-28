// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "automatic_speech_recognition/sliding_window.hpp"

#include <algorithm>
#include <limits>

namespace ov::genai {

namespace {

// Saturates instead of wrapping, so a chunk/window count large enough to overflow size_t yields a window too large
// to ever trigger trimming, rather than one that wraps to a small value and trims audio far too aggressively.
size_t saturating_mul(size_t a, size_t b) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
        return std::numeric_limits<size_t>::max();
    }
    return a * b;
}

size_t saturating_add(size_t a, size_t b) {
    return a > std::numeric_limits<size_t>::max() - b ? std::numeric_limits<size_t>::max() : a + b;
}

}  // namespace

size_t apply_sliding_window_drop(std::vector<float>& audio_accum,
                                  size_t already_inferred_samples,
                                  size_t chunk_size_samples,
                                  size_t window_max_chunk_num,
                                  size_t window_rollback_chunk_num) {
    if (window_max_chunk_num == 0) {
        return 0;
    }

    const size_t window_samples = saturating_mul(window_max_chunk_num, chunk_size_samples);
    if (audio_accum.size() <= window_samples) {
        return 0;
    }

    const size_t keep = saturating_mul(saturating_add(window_rollback_chunk_num, 1), chunk_size_samples);
    const size_t drop_by_window = audio_accum.size() > keep ? audio_accum.size() - keep : 0;
    // Never drop audio that hasn't been through a decode pass yet, regardless of burst size.
    const size_t drop = std::min(drop_by_window, already_inferred_samples);
    if (drop > 0) {
        audio_accum.erase(audio_accum.begin(), audio_accum.begin() + drop);
    }
    return drop;
}

}  // namespace ov::genai

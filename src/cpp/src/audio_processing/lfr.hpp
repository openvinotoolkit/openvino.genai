// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <span>

namespace ov::genai::audio_processing::lfr {

/**
 * Each LFR frame concatenates window source rows of feature_size values.
 * Frame i is anchored at source frame i * stride, with (window - 1) / 2 rows of left context.
 * All fields must be positive, and window * feature_size must fit in size_t.
 */
struct Layout {
    size_t feature_size;
    size_t window;
    size_t stride;
};

/**
 * Frames [first, first + count).
 */
struct FrameRange {
    size_t first;
    size_t count;
};

/**
 * Returns ceil(source_frame_count / stride), including zero for no source frames.
 * @throws ov::Exception if stride is zero.
 */
size_t output_frame_count(size_t source_frame_count, size_t stride);

/**
 * Returns the smallest contiguous source-frame range covering the requested LFR frames.
 * Context is clamped to the recording boundaries; gaps between windows may be included.
 * Validates layout first. An empty request returns {0, 0} without checking frame coordinates.
 *
 * @throws ov::Exception for invalid layout or a non-empty output range outside the recording.
 */
FrameRange source_range(const Layout& layout, size_t total_source_frames, FrameRange outputs);

/**
 * Writes output.size() / (layout.window * layout.feature_size) LFR frames.
 * Source row r is recording frame source_begin + r; output row r is LFR frame first_output + r.
 * Context outside the recording repeats its first or last frame. Clamping uses recording bounds.
 * Source and output storage must not overlap.
 *
 * Validates layout and whole output rows first. Empty output then returns without checking
 * source or frame coordinates. Otherwise, source must contain whole rows covering source_range();
 * extra source rows are allowed.
 *
 * @throws ov::Exception for invalid layout, view sizes, frame ranges or source coverage.
 */
void stack(const Layout& layout,
           size_t total_source_frames,
           std::span<const float> source,
           size_t source_begin,
           std::span<float> output,
           size_t first_output);

}  // namespace ov::genai::audio_processing::lfr

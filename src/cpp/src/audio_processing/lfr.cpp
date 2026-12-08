// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "audio_processing/lfr.hpp"

#include <algorithm>
#include <limits>

#include "openvino/core/except.hpp"

namespace {

using ov::genai::audio_processing::lfr::Layout;

size_t clamped_source_frame(const size_t start, const size_t context, const size_t left_context, const size_t last) {
    if (context < left_context) {
        const size_t before = left_context - context;
        return start >= before ? start - before : 0;
    }
    const size_t after = context - left_context;
    return after <= last - start ? start + after : last;
}

size_t output_row_width(const Layout& layout) {
    OPENVINO_ASSERT(layout.feature_size > 0, "LFR feature size must be positive");
    OPENVINO_ASSERT(layout.window > 0, "LFR window must be positive");
    OPENVINO_ASSERT(layout.stride > 0, "LFR stride must be positive");
    OPENVINO_ASSERT(layout.window <= std::numeric_limits<size_t>::max() / layout.feature_size,
                    "LFR window ",
                    layout.window,
                    " of ",
                    layout.feature_size,
                    "-value rows overflows size_t");
    return layout.window * layout.feature_size;
}

}  // namespace

namespace ov::genai::audio_processing::lfr {

size_t output_frame_count(const size_t source_frame_count, const size_t stride) {
    OPENVINO_ASSERT(stride > 0, "LFR stride must be positive");
    return source_frame_count / stride + (source_frame_count % stride != 0 ? 1 : 0);
}

FrameRange source_range(const Layout& layout, const size_t total_source_frames, const FrameRange outputs) {
    output_row_width(layout);
    if (outputs.count == 0) {
        return {0, 0};
    }
    OPENVINO_ASSERT(total_source_frames > 0, "LFR frames require at least one source frame");
    const size_t available = output_frame_count(total_source_frames, layout.stride);
    OPENVINO_ASSERT(outputs.first < available && outputs.count <= available - outputs.first,
                    "LFR frames [",
                    outputs.first,
                    ", ",
                    outputs.first,
                    " + ",
                    outputs.count,
                    ") exceed the ",
                    available,
                    " frames of ",
                    total_source_frames,
                    " source frames");

    const size_t left_context = (layout.window - 1) / 2;
    const size_t last_frame = total_source_frames - 1;
    const size_t first = clamped_source_frame(outputs.first * layout.stride, 0, left_context, last_frame);
    const size_t last = clamped_source_frame((outputs.first + outputs.count - 1) * layout.stride,
                                             layout.window - 1,
                                             left_context,
                                             last_frame);
    return {first, last - first + 1};
}

void stack(const Layout& layout,
           const size_t total_source_frames,
           const std::span<const float> source,
           const size_t source_begin,
           const std::span<float> output,
           const size_t first_output) {
    const size_t row_width = output_row_width(layout);
    OPENVINO_ASSERT(output.size() % row_width == 0,
                    "LFR output view of ",
                    output.size(),
                    " values is not a whole number of ",
                    row_width,
                    "-value rows");
    const size_t output_count = output.size() / row_width;
    if (output_count == 0) {
        return;
    }
    OPENVINO_ASSERT(source.size() % layout.feature_size == 0,
                    "LFR source view of ",
                    source.size(),
                    " values is not a whole number of ",
                    layout.feature_size,
                    "-value rows");
    const size_t source_rows = source.size() / layout.feature_size;
    const FrameRange used = source_range(layout, total_source_frames, {first_output, output_count});
    OPENVINO_ASSERT(source_begin <= used.first && used.count <= source_rows &&
                        used.first - source_begin <= source_rows - used.count,
                    "LFR source rows [",
                    source_begin,
                    ", ",
                    source_begin,
                    " + ",
                    source_rows,
                    ") do not cover source frames [",
                    used.first,
                    ", ",
                    used.first,
                    " + ",
                    used.count,
                    ")");

    const size_t left_context = (layout.window - 1) / 2;
    const size_t last_frame = total_source_frames - 1;
    float* row = output.data();
    for (size_t frame = first_output; frame < first_output + output_count; ++frame) {
        const size_t start = frame * layout.stride;
        for (size_t context = 0; context < layout.window; ++context) {
            const size_t source_frame = clamped_source_frame(start, context, left_context, last_frame);
            row = std::copy_n(source.data() + (source_frame - source_begin) * layout.feature_size,
                              layout.feature_size,
                              row);
        }
    }
}

}  // namespace ov::genai::audio_processing::lfr

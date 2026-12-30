// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include "openvino/genai/visual_language/perf_metrics.hpp"

namespace {

using ov::genai::VLMPerfMetrics;

VLMPerfMetrics make_vlm_metrics(float duration_ms, size_t slice_count) {
    const ov::genai::MicroSeconds duration{duration_ms * 1000.0f};
    VLMPerfMetrics metrics;
    metrics.raw_metrics.generate_durations = {duration};
    metrics.vlm_raw_metrics.prepare_embeddings_durations = {duration};
    metrics.vlm_raw_metrics.vision_encoding_durations = {duration};
    metrics.vlm_raw_metrics.audio_encoding_durations = {duration};
    metrics.vlm_raw_metrics.text_embedding_durations = {duration};
    metrics.vlm_raw_metrics.per_image_slice_counts = {slice_count};
    return metrics;
}

void expect_accumulated(VLMPerfMetrics& metrics) {
    // mean of 100 ms and 300 ms
    EXPECT_FLOAT_EQ(metrics.get_generate_duration().mean, 200.0f);
    EXPECT_FLOAT_EQ(metrics.get_prepare_embeddings_duration().mean, 200.0f);
    EXPECT_FLOAT_EQ(metrics.get_vision_encoding_duration().mean, 200.0f);
    EXPECT_FLOAT_EQ(metrics.get_audio_encoding_duration().mean, 200.0f);
    EXPECT_FLOAT_EQ(metrics.get_text_embedding_duration().mean, 200.0f);
    EXPECT_EQ(metrics.get_total_image_slice_count(), 5);
}

}  // namespace

TEST(VLMPerfMetricsTest, AddKeepsVLMMetricsOfBothOperands) {
    const VLMPerfMetrics first = make_vlm_metrics(100.0f, 2);
    const VLMPerfMetrics second = make_vlm_metrics(300.0f, 3);

    VLMPerfMetrics sum = first + second;

    expect_accumulated(sum);
}

TEST(VLMPerfMetricsTest, AddInPlaceKeepsVLMMetricsOfBothOperands) {
    VLMPerfMetrics metrics = make_vlm_metrics(100.0f, 2);
    // evaluate the statistics first to check that they are recalculated after the addition
    EXPECT_FLOAT_EQ(metrics.get_prepare_embeddings_duration().mean, 100.0f);

    metrics += make_vlm_metrics(300.0f, 3);

    expect_accumulated(metrics);
}

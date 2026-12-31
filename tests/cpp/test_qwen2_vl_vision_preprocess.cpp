// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Hugging Face resizes Qwen-VL images with antialiased bicubic, which bicubic_resize() implements like Pillow. The
// default preprocessing path (VISION_PREPROCESS isn't CPP) resizes inside the graph and has to give the same pixels up
// to rounding. A stand-in vision model returns its input, so the encoder output is the preprocessed pixels.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "openvino/op/parameter.hpp"
#include "openvino/runtime/properties.hpp"
#include "visual_language/clip.hpp"
#include "visual_language/qwen2vl/classes.hpp"
#include "visual_language/vlm_model_source.hpp"

namespace {

constexpr size_t PATCH_SIZE = 2;
constexpr size_t MERGE_SIZE = 2;
constexpr size_t TEMPORAL_PATCH_SIZE = 2;

// Covers the f32 normalization. Without a resize nothing else can differ.
constexpr float NORMALIZATION_TOLERANCE = 0.001f;
// bicubic_resize() also rounds to u8 between the horizontal and the vertical pass, the graph only at the end. That
// rounding is off by at most 0.5 and the vertical filter scales it by at most 1.3 (the sum of its absolute weights). A
// difference of 0.65 before the final rounding is at most one level after it.
constexpr float RESIZE_TOLERANCE = 1.0f + NORMALIZATION_TOLERANCE;

// The values stay within [64, 191], so the bicubic overshoot never leaves the u8 range. bicubic_resize() would clamp it
// after each pass, the graph only once.
ov::Tensor make_frame(size_t height, size_t width, size_t seed) {
    ov::Tensor frame(ov::element::u8, {1, height, width, 3});
    uint8_t* data = frame.data<uint8_t>();
    for (size_t i = 0; i < frame.get_size(); ++i) {
        data[i] = static_cast<uint8_t>(64 + (i * 37 + seed * 101) % 128);
    }
    return frame;
}

ov::Tensor make_expected_patches(const std::vector<ov::Tensor>& frames, size_t height, size_t width) {
    ov::Tensor pixels(ov::element::f32, {TEMPORAL_PATCH_SIZE, 3, height, width});
    float* data = pixels.data<float>();
    for (const ov::Tensor& frame : frames) {
        clip_image_u8 resized;
        bicubic_resize(frame, resized, static_cast<int>(width), static_cast<int>(height));
        for (size_t channel = 0; channel < 3; ++channel) {
            for (size_t i = 0; i < height * width; ++i) {
                *data++ = resized.buf[i * 3 + channel];
            }
        }
    }
    return ov::genai::qwen2_vl_utils::transpose_image_patches(
        ov::genai::qwen2_vl_utils::reshape_image_patches(pixels,
                                                         1,
                                                         height / PATCH_SIZE,
                                                         width / PATCH_SIZE,
                                                         3,
                                                         TEMPORAL_PATCH_SIZE,
                                                         PATCH_SIZE,
                                                         MERGE_SIZE));
}

void expect_near_pixels(const ov::Tensor& actual, const ov::Tensor& expected, float tolerance) {
    ASSERT_EQ(actual.get_size(), expected.get_size());
    for (size_t i = 0; i < expected.get_size(); ++i) {
        const float value = actual.data<const float>()[i];
        ASSERT_NEAR(value, expected.data<const float>()[i], tolerance) << "flat index " << i;
        ASSERT_NEAR(value, std::round(value), NORMALIZATION_TOLERANCE) << "not rounded, flat index " << i;
    }
}

}  // namespace

TEST(Qwen2VLVisionPreprocess, DefaultPathMatchesBicubicResize) {
    const char* vision_preprocess = std::getenv("VISION_PREPROCESS");
    ASSERT_FALSE(vision_preprocess && std::string(vision_preprocess) == "CPP") << "The default path is tested.";

    ov::genai::TemporaryDirectory config_dir;
    // image_std of 1 / 255 with a zero image_mean keeps the output in u8 levels.
    std::ofstream(config_dir.path() / "preprocessor_config.json") << R"({
        "patch_size": 2,
        "temporal_patch_size": 2,
        "merge_size": 2,
        "min_pixels": 16,
        "max_pixels": 1536,
        "image_mean": [0.0, 0.0, 0.0],
        "image_std": [0.00392156862745098, 0.00392156862745098, 0.00392156862745098]
    })";
    auto hidden_states = std::make_shared<ov::op::v0::Parameter>(
        ov::element::f32,
        ov::PartialShape{-1, 3 * TEMPORAL_PATCH_SIZE * PATCH_SIZE * PATCH_SIZE});
    auto model = std::make_shared<ov::Model>(ov::OutputVector{hidden_states}, ov::ParameterVector{hidden_states});
    ov::genai::VisionEncoderQwen2VL encoder(
        ov::genai::VLMModelPtrMapSource{{{"vision_embeddings", model}}, std::move(config_dir)},
        "CPU",
        ov::AnyMap{ov::hint::inference_precision(ov::element::f32)});

    struct ResizeCase {
        size_t height;
        size_t width;
        size_t target_height;
        size_t target_width;
    };
    const ResizeCase cases[] = {
        {32, 48, 32, 48},  // not resized
        {64, 96, 32, 48},  // shrunk to max_pixels
        {10, 14, 12, 16},  // enlarged to a multiple of patch_size * merge_size
        {32, 47, 32, 48},  // only the width changes
    };
    for (const ResizeCase& resize_case : cases) {
        SCOPED_TRACE(std::to_string(resize_case.height) + "x" + std::to_string(resize_case.width));
        const bool is_resized =
            resize_case.height != resize_case.target_height || resize_case.width != resize_case.target_width;
        const float tolerance = is_resized ? RESIZE_TOLERANCE : NORMALIZATION_TOLERANCE;
        const ov::Tensor frame_1 = make_frame(resize_case.height, resize_case.width, 1);
        const ov::Tensor frame_2 = make_frame(resize_case.height, resize_case.width, 2);

        expect_near_pixels(
            encoder.encode(frame_1, {}).resized_source,
            make_expected_patches({frame_1, frame_1}, resize_case.target_height, resize_case.target_width),
            tolerance);
        expect_near_pixels(
            encoder.encode_frames({frame_1, frame_2}).video_features,
            make_expected_patches({frame_1, frame_2}, resize_case.target_height, resize_case.target_width),
            tolerance);
    }
}

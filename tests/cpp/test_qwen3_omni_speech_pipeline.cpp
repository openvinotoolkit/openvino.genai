// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Tests for the Qwen3-Omni speech pipeline.
//
// Case 1 — GPU device detection: device.find("GPU") != std::string::npos
// Case 2 — Precision hint type:  compilation_props["INFERENCE_PRECISION_HINT"] = ov::element::f32
// Case 3 — code2wav frame buckets on GPU: bucket sizes, padding of the codes, trimming of the waveform

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <string>
#include <vector>

#include "openvino/core/any.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/runtime/tensor.hpp"
#include "visual_language/qwen3_omni/speech_pipeline.hpp"

namespace {

bool is_gpu_device(const std::string& device) {
    return device.find("GPU") != std::string::npos;
}

}  // namespace

// ── Case 1: GPU device detection ─────────────────────────────────────────────

TEST(CodePredictorGPUDetection, MatchesPlainGPU) {
    EXPECT_TRUE(is_gpu_device("GPU"));
}

TEST(CodePredictorGPUDetection, MatchesGPUWithIndex) {
    EXPECT_TRUE(is_gpu_device("GPU.0"));
    EXPECT_TRUE(is_gpu_device("GPU.1"));
}

TEST(CodePredictorGPUDetection, MatchesHeteroGPU) {
    EXPECT_TRUE(is_gpu_device("HETERO:GPU,CPU"));
}

TEST(CodePredictorGPUDetection, MatchesMultiGPU) {
    EXPECT_TRUE(is_gpu_device("MULTI:GPU,CPU"));
}

TEST(CodePredictorGPUDetection, MatchesAutoGPU) {
    EXPECT_TRUE(is_gpu_device("AUTO:GPU,CPU"));
}

TEST(CodePredictorGPUDetection, RejectsCPU) {
    EXPECT_FALSE(is_gpu_device("CPU"));
}

TEST(CodePredictorGPUDetection, RejectsNPU) {
    EXPECT_FALSE(is_gpu_device("NPU"));
}

TEST(CodePredictorGPUDetection, RejectsEmptyString) {
    EXPECT_FALSE(is_gpu_device(""));
}

// ── Case 2: precision hint stored as typed ov::element::Type ─────────────────

TEST(CodePredictorPrecisionHint, TypedElementStoredAsElementType) {
    ov::AnyMap props;
    props["INFERENCE_PRECISION_HINT"] = ov::element::f32;

    const auto& any = props.at("INFERENCE_PRECISION_HINT");
    EXPECT_TRUE(any.is<ov::element::Type>());
    EXPECT_FALSE(any.is<std::string>());
    EXPECT_EQ(any.as<ov::element::Type>(), ov::element::f32);
}

TEST(CodePredictorPrecisionHint, F32AndF16AreDistinct) {
    ov::AnyMap props;
    props["PRECISION_F32"] = ov::element::f32;
    props["PRECISION_F16"] = ov::element::f16;

    EXPECT_EQ(props.at("PRECISION_F32").as<ov::element::Type>(), ov::element::f32);
    EXPECT_EQ(props.at("PRECISION_F16").as<ov::element::Type>(), ov::element::f16);
    EXPECT_NE(props.at("PRECISION_F32").as<ov::element::Type>(),
              props.at("PRECISION_F16").as<ov::element::Type>());
}

// ── Case 3: code2wav frame buckets on GPU ────────────────────────────────────

namespace {

using Devices = std::vector<std::string>;

ov::Tensor make_codes(size_t groups, const std::vector<int64_t>& values) {
    ov::Tensor codes(ov::element::i64, {1, groups, values.size() / groups});
    std::copy(values.begin(), values.end(), codes.data<int64_t>());
    return codes;
}

std::vector<int64_t> values_of(const ov::Tensor& codes) {
    const auto* data = codes.data<const int64_t>();
    return {data, data + codes.get_size()};
}

std::vector<float> samples_of(const ov::Tensor& waveform) {
    const auto* data = waveform.data<const float>();
    return {data, data + waveform.get_size()};
}

}  // namespace

TEST(Code2WavFrameBuckets, UsedOnlyWhenCode2WavRunsOnGPU) {
    EXPECT_TRUE(ov::genai::code2wav_uses_frame_buckets(Devices{"GPU.0"}));
    EXPECT_TRUE(ov::genai::code2wav_uses_frame_buckets(Devices{"CPU", "GPU.1"}));
    EXPECT_FALSE(ov::genai::code2wav_uses_frame_buckets(Devices{"CPU"}));
    // AUTO reports its CPU startup model as "(CPU)" until it has switched to the GPU.
    EXPECT_FALSE(ov::genai::code2wav_uses_frame_buckets(Devices{"(CPU)"}));
    EXPECT_FALSE(ov::genai::code2wav_uses_frame_buckets(Devices{"NPU"}));
    EXPECT_FALSE(ov::genai::code2wav_uses_frame_buckets(Devices{}));
}

TEST(Code2WavFrameBuckets, DefaultStreamedChunksShareTheSmallestBucket) {
    // A streamed chunk is decoded with up to 25 frames of left context: at most 29 frames by default.
    for (size_t frames = 1; frames <= 32; frames++) {
        EXPECT_EQ(ov::genai::code2wav_bucket_frames(frames), size_t{32}) << frames;
    }
}

TEST(Code2WavFrameBuckets, DecodesUpTo256FramesRoundUpToPowersOfTwo) {
    EXPECT_EQ(ov::genai::code2wav_bucket_frames(33), size_t{64});
    EXPECT_EQ(ov::genai::code2wav_bucket_frames(64), size_t{64});
    EXPECT_EQ(ov::genai::code2wav_bucket_frames(65), size_t{128});
    EXPECT_EQ(ov::genai::code2wav_bucket_frames(129), size_t{256});
    EXPECT_EQ(ov::genai::code2wav_bucket_frames(256), size_t{256});
}

TEST(Code2WavFrameBuckets, LongerDecodesRoundUpToMultiplesOf64) {
    EXPECT_EQ(ov::genai::code2wav_bucket_frames(257), size_t{320});
    EXPECT_EQ(ov::genai::code2wav_bucket_frames(320), size_t{320});
    EXPECT_EQ(ov::genai::code2wav_bucket_frames(321), size_t{384});
    EXPECT_EQ(ov::genai::code2wav_bucket_frames(2049), size_t{2112});
    for (size_t frames = 257; frames <= 4096; frames++) {
        const size_t bucket = ov::genai::code2wav_bucket_frames(frames);
        EXPECT_TRUE(bucket % 64 == 0 && bucket >= frames && bucket - frames < 64) << frames << " -> " << bucket;
    }
}

TEST(Code2WavFrameBuckets, PaddingRepeatsTheLastFrameOfEveryGroup) {
    ov::Tensor padded;
    ov::genai::pad_code2wav_codes(make_codes(2, {1, 2, 3, 7, 8, 9}), 5, padded);
    EXPECT_EQ(padded.get_shape(), ov::Shape({1, 2, 5}));
    EXPECT_EQ(values_of(padded), (std::vector<int64_t>{1, 2, 3, 3, 3, 7, 8, 9, 9, 9}));
}

TEST(Code2WavFrameBuckets, PaddingReusesTheBufferForOtherShapes) {
    ov::Tensor padded;
    ov::genai::pad_code2wav_codes(make_codes(1, {4, 5}), 4, padded);
    EXPECT_EQ(values_of(padded), (std::vector<int64_t>{4, 5, 5, 5}));

    ov::genai::pad_code2wav_codes(make_codes(2, {1, 2, 3, 4, 5, 6}), 8, padded);
    EXPECT_EQ(padded.get_shape(), ov::Shape({1, 2, 8}));
    EXPECT_EQ(values_of(padded), (std::vector<int64_t>{1, 2, 3, 3, 3, 3, 3, 3, 4, 5, 6, 6, 6, 6, 6, 6}));

    ov::genai::pad_code2wav_codes(make_codes(1, {9}), 2, padded);
    EXPECT_EQ(padded.get_shape(), ov::Shape({1, 1, 2}));
    EXPECT_EQ(values_of(padded), (std::vector<int64_t>{9, 9}));
}

TEST(Code2WavFrameBuckets, PaddingRejectsBatchesAndMoreFramesThanTheBucket) {
    ov::Tensor padded;
    EXPECT_THROW(ov::genai::pad_code2wav_codes(ov::Tensor(ov::element::i64, {2, 1, 3}), 4, padded), ov::Exception);
    EXPECT_THROW(ov::genai::pad_code2wav_codes(make_codes(1, {1, 2, 3}), 2, padded), ov::Exception);
}

TEST(Code2WavFrameBuckets, TrimDropsTheSamplesOfThePaddedFrames) {
    ov::Tensor waveform(ov::element::f32, {1, 1, 6});
    std::iota(waveform.data<float>(), waveform.data<float>() + waveform.get_size(), 0.0f);

    const auto trimmed = ov::genai::trim_code2wav_waveform(waveform, 2);
    EXPECT_EQ(trimmed.get_shape(), ov::Shape({1, 1, 4}));
    EXPECT_EQ(samples_of(trimmed), (std::vector<float>{0.0f, 1.0f, 2.0f, 3.0f}));

    // Without padding the waveform is still copied, because code2wav reuses its output tensor.
    const auto copied = ov::genai::trim_code2wav_waveform(waveform, 0);
    EXPECT_EQ(copied.get_shape(), waveform.get_shape());
    EXPECT_NE(copied.data(), waveform.data());
    EXPECT_EQ(samples_of(copied), samples_of(waveform));

    EXPECT_THROW(ov::genai::trim_code2wav_waveform(waveform, 6), ov::Exception);
}

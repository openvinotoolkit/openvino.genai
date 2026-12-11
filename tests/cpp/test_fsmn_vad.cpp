// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <ostream>
#include <span>
#include <string>
#include <vector>

#include "automatic_speech_recognition/vad/fsmn_vad_feature_extractor.hpp"
#include "automatic_speech_recognition/vad/fsmn_vad_segmenter.hpp"
#include "openvino/core/except.hpp"

namespace ov::genai {

inline void PrintTo(const SpeechSegment& segment, std::ostream* os) {
    *os << "[" << segment.start_sample << ", " << segment.end_sample << ")";
}

inline bool operator==(const SpeechSegment& lhs, const SpeechSegment& rhs) {
    return lhs.start_sample == rhs.start_sample && lhs.end_sample == rhs.end_sample;
}

}  // namespace ov::genai

using ov::genai::SpeechSegment;
using ov::genai::fsmn_vad::FEATURE_SIZE;
using ov::genai::fsmn_vad::FSMNVADFeatureExtractor;
using ov::genai::fsmn_vad::FSMNVADSegmenter;
using ov::genai::fsmn_vad::SegmentationConfig;

namespace {

std::vector<float> nonstationary_audio(const size_t sample_count) {
    std::vector<float> audio(sample_count);
    uint32_t state = 0x12345678;
    for (size_t index = 0; index < audio.size(); ++index) {
        state = state * 1664525 + 1013904223;
        const float noise = static_cast<float>(static_cast<int>((state >> 8) & 0xffff) - 32768) / 32768.0f;
        audio[index] = noise * 0.25f * static_cast<float>((index / 2000) % 4);
    }
    return audio;
}

std::filesystem::path write_mvn(const std::string& name,
                                const std::vector<float>& shifts,
                                const std::vector<float>& scales) {
    const std::filesystem::path path = std::filesystem::path(testing::TempDir()) / name;
    std::ofstream out(path);
    const auto write_section = [&out](const std::string& tag, const std::vector<float>& values) {
        out << tag << " " << values.size() << " " << values.size() << "\n";
        out << "<LearnRateCoef> 0 [";
        for (const float value : values) {
            out << " " << value;
        }
        out << " ]\n";
    };
    write_section("<AddShift>", shifts);
    write_section("<Rescale>", scales);
    return path;
}

using Segments = std::vector<SpeechSegment>;

struct FrameRun {
    size_t frames;
    float silence_probability;
};

Segments segment(const std::vector<FrameRun>& runs) {
    size_t total = 0;
    for (const FrameRun& run : runs) {
        total += run.frames;
    }
    FSMNVADSegmenter segmenter({});
    size_t frame = 0;
    for (const FrameRun& run : runs) {
        for (size_t index = 0; index < run.frames; ++index) {
            segmenter.push(run.silence_probability, 0.0f, ++frame == total);
        }
    }
    return segmenter.segments();
}

}  // namespace

TEST(FSMNVADFeatureExtractor, CountsCompleteFrames) {
    EXPECT_EQ(FSMNVADFeatureExtractor::frame_count(399), 0u);
    EXPECT_EQ(FSMNVADFeatureExtractor::frame_count(400), 1u);
    EXPECT_EQ(FSMNVADFeatureExtractor::frame_count(559), 1u);
    EXPECT_EQ(FSMNVADFeatureExtractor::frame_count(560), 2u);
}

TEST(FSMNVADFeatureExtractor, BlocksMatchWholeRecording) {
    std::vector<float> shifts(FEATURE_SIZE);
    std::vector<float> scales(FEATURE_SIZE);
    for (size_t dim = 0; dim < FEATURE_SIZE; ++dim) {
        shifts[dim] = -2.0f + 0.01f * static_cast<float>(dim);
        scales[dim] = 0.5f + 1.0f / static_cast<float>(dim + 1);
    }
    const FSMNVADFeatureExtractor extractor(write_mvn("fsmn_vad.mvn", shifts, scales));
    const std::vector<float> audio = nonstationary_audio(16123);
    const size_t frames = FSMNVADFeatureExtractor::frame_count(audio.size());

    std::vector<float> whole_features(frames * FEATURE_SIZE);
    std::vector<float> whole_decibels(frames);
    extractor.extract(audio, 0, whole_features, whole_decibels);

    for (const size_t block : {size_t{1}, size_t{7}}) {
        std::vector<float> features(frames * FEATURE_SIZE);
        std::vector<float> decibels(frames);
        for (size_t first = 0; first < frames; first += block) {
            const size_t count = std::min(block, frames - first);
            extractor.extract(audio,
                              first,
                              std::span(features).subspan(first * FEATURE_SIZE, count * FEATURE_SIZE),
                              std::span(decibels).subspan(first, count));
        }
        EXPECT_EQ(features, whole_features) << "block=" << block;
        EXPECT_EQ(decibels, whole_decibels) << "block=" << block;
    }
}

TEST(FSMNVADSegmentationConfig, Defaults) {
    const SegmentationConfig config;
    EXPECT_EQ(config.max_end_silence_time_ms, 800u);
    EXPECT_EQ(config.max_single_segment_time_ms, 60000u);
    EXPECT_EQ(config.speech_noise_threshold, 0.6);
}

// Expected segments are FunASR 1.4.16 FsmnVADStreaming fixed-mode output; at exactly 0 and 1, where FunASR raises,
// they are its output just inside those limits.
TEST(FSMNVADSegmenter, SilenceProbabilityLimits) {
    EXPECT_EQ(segment({{100, 1.0f}, {100, 0.0f}, {200, 1.0f}}), (Segments{{11840, 34560}}));
}

TEST(FSMNVADSegmenter, RejectsInvalidSilenceProbability) {
    for (const float probability : {-0.1f, 1.1f, std::numeric_limits<float>::quiet_NaN()}) {
        FSMNVADSegmenter segmenter({});
        EXPECT_THROW(segmenter.push(probability, 0.0f, false), ov::Exception) << probability;
    }
}

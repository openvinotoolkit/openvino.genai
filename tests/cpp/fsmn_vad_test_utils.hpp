// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "automatic_speech_recognition/vad/fsmn_vad.hpp"
#include "automatic_speech_recognition/vad/fsmn_vad_feature_extractor.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/sigmoid.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/subtract.hpp"

using ov::genai::fsmn_vad::FEATURE_SIZE;
using ov::genai::fsmn_vad::FeatureRows;
using ov::genai::fsmn_vad::FSMNVADFeatureExtractor;

inline std::filesystem::path write_mvn(const std::string& name,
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

inline FeatureRows whole_recording_rows(const FSMNVADFeatureExtractor& extractor, const std::vector<float>& audio) {
    const size_t frames = FSMNVADFeatureExtractor::frame_count(audio.size());
    FeatureRows rows{0, std::vector<float>(frames * FEATURE_SIZE), std::vector<float>(frames)};
    extractor.extract(audio, 0, rows.features, rows.energy_db);
    return rows;
}

inline std::vector<float> noise_runs(const std::vector<std::pair<size_t, float>>& runs) {
    std::vector<float> audio;
    uint32_t state = 0x2468ace1;
    for (const auto& [count, amplitude] : runs) {
        for (size_t index = 0; index < count; ++index) {
            state = state * 1664525 + 1013904223;
            audio.push_back(amplitude * (static_cast<float>((state >> 8) & 0xffff) / 32768.0f - 1.0f));
        }
    }
    return audio;
}

inline std::pair<float, float> first_feature_range(const std::vector<float>& audio) {
    const FSMNVADFeatureExtractor extractor(write_mvn("energy_vad_identity.mvn",
                                                      std::vector<float>(FEATURE_SIZE, 0.0f),
                                                      std::vector<float>(FEATURE_SIZE, 1.0f)));
    const FeatureRows rows = whole_recording_rows(extractor, audio);
    std::pair<float, float> range{std::numeric_limits<float>::max(), std::numeric_limits<float>::lowest()};
    for (size_t row = 0; row < rows.energy_db.size(); ++row) {
        range.first = std::min(range.first, rows.features[row * FEATURE_SIZE]);
        range.second = std::max(range.second, rows.features[row * FEATURE_SIZE]);
    }
    return range;
}

inline constexpr float QUIET = 0.02f;
inline constexpr float LOUD = 1.0f;

inline std::filesystem::path write_energy_vad(const std::string& name, const bool invalid_when_loud) {
    using ov::op::v0::Constant;
    const auto silence = first_feature_range(std::vector<float>(16000, 0.0f));
    const auto quiet = first_feature_range(noise_runs({{16000, QUIET}}));
    const auto loud = first_feature_range(noise_runs({{16000, LOUD}}));
    OPENVINO_ASSERT(silence.second < quiet.first && quiet.second < loud.first, "Synthetic VAD levels overlap");

    const auto speech = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 400});
    speech->output(0).set_names({"speech"});
    const auto columns = std::make_shared<ov::op::v8::Slice>(speech,
                                                             Constant::create(ov::element::i64, {1}, {0}),
                                                             Constant::create(ov::element::i64, {1}, {248}),
                                                             Constant::create(ov::element::i64, {1}, {1}),
                                                             Constant::create(ov::element::i64, {1}, {2}));
    std::shared_ptr<ov::Node> probabilities =
        std::make_shared<ov::op::v0::Sigmoid>(std::make_shared<ov::op::v1::Multiply>(
            std::make_shared<ov::op::v1::Subtract>(
                Constant::create(ov::element::f32, {}, {(silence.second + quiet.first) / 2.0f}),
                columns),
            Constant::create(ov::element::f32, {}, {10.0f})));
    if (invalid_when_loud) {
        probabilities = std::make_shared<ov::op::v1::Add>(
            probabilities,
            std::make_shared<ov::op::v0::Relu>(std::make_shared<ov::op::v1::Subtract>(
                columns,
                Constant::create(ov::element::f32, {}, {(quiet.second + loud.first) / 2.0f}))));
    }
    probabilities->output(0).set_names({"probabilities"});
    ov::ParameterVector parameters{speech};
    ov::OutputVector outputs{probabilities};
    for (size_t cache = 0; cache < ov::genai::fsmn_vad::CACHE_COUNT; ++cache) {
        const auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 128, 19, 1});
        input->output(0).set_names({"in_cache" + std::to_string(cache)});
        parameters.push_back(input);
        const auto output = std::make_shared<ov::op::v1::Add>(input, Constant::create(ov::element::f32, {}, {1.0f}));
        output->output(0).set_names({"out_cache" + std::to_string(cache)});
        outputs.push_back(output);
    }

    const std::filesystem::path dir = std::filesystem::path(testing::TempDir()) / name;
    std::filesystem::create_directories(dir);
    ov::save_model(std::make_shared<ov::Model>(outputs, parameters), (dir / "openvino_model.xml").string(), false);
    std::ofstream(dir / "config.json") << R"({"model_type": "fsmn_vad"})";
    write_mvn(name + "/am.mvn", std::vector<float>(FEATURE_SIZE, 0.0f), std::vector<float>(FEATURE_SIZE, 1.0f));
    return dir;
}

inline const std::filesystem::path& energy_vad_dir() {
    static const std::filesystem::path dir = write_energy_vad("energy_vad", false);
    return dir;
}

inline std::vector<float> speech_recording() {
    return noise_runs({{8000, 0.0f},
                       {19200, QUIET},
                       {9600, 0.0f},
                       {56000, QUIET},
                       {16000, 0.0f},
                       {4800, QUIET},
                       {16000, 0.0f},
                       {32000, QUIET},
                       {4000, 0.0f}});
}

inline size_t to_sample(const double seconds) {
    return static_cast<size_t>(std::llround(seconds * 16000.0));
}

// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <memory>
#include <random>
#include <string>

#include "automatic_speech_recognition/models/sensevoice/npu/static_model.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/openvino.hpp"
#include "openvino/pass/serialize.hpp"

namespace {

// Stands in for SenseVoiceSmall: has its four inputs and outputs speech_lengths + language + textnorm,
// so the output shows which value the model sees as `speech_lengths`.
class SenseVoiceStaticModelTest : public ::testing::Test {
protected:
    void SetUp() override {
        // Test processes can run concurrently, so each fixture instance creates its own new directory.
        std::random_device random_device;
        do {
            m_dir = std::filesystem::temp_directory_path() /
                    ("sensevoice_static_model_test_" +
                     std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + "_" +
                     std::to_string(random_device()));
        } while (!std::filesystem::create_directory(m_dir));
        m_model_path = m_dir / "openvino_model.xml";

        auto input_features = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, 560});
        input_features->output(0).get_tensor().set_names({"input_features"});
        auto speech_lengths = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{-1});
        speech_lengths->output(0).get_tensor().set_names({"speech_lengths"});
        auto language = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{-1});
        language->output(0).get_tensor().set_names({"language"});
        auto textnorm = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{-1});
        textnorm->output(0).get_tensor().set_names({"textnorm"});

        auto sum =
            std::make_shared<ov::op::v1::Add>(std::make_shared<ov::op::v1::Add>(speech_lengths, language), textnorm);
        sum->output(0).get_tensor().set_names({"sum"});
        auto result = std::make_shared<ov::op::v0::Result>(sum);
        auto model =
            std::make_shared<ov::Model>(ov::ResultVector{result},
                                        ov::ParameterVector{input_features, speech_lengths, language, textnorm});
        ov::save_model(model, m_model_path.string());
    }

    void TearDown() override {
        std::filesystem::remove_all(m_dir);
    }

    static int64_t run(ov::CompiledModel& model, int64_t speech_lengths) {
        ov::InferRequest request = model.create_infer_request();
        const size_t frames = model.input("input_features").get_shape()[1];
        ov::Tensor features(ov::element::f32, ov::Shape{1, frames, 560});
        std::fill_n(features.data<float>(), features.get_size(), 0.0f);
        request.set_tensor("input_features", features);
        const auto set_scalar = [&](const std::string& name, int64_t value) {
            ov::Tensor tensor(ov::element::i64, ov::Shape{1});
            tensor.data<int64_t>()[0] = value;
            request.set_tensor(name, tensor);
        };
        if (model.inputs().size() == 4) {
            set_scalar("speech_lengths", speech_lengths);
        }
        set_scalar("language", 3);
        set_scalar("textnorm", 4);
        request.infer();
        return request.get_tensor("sum").data<int64_t>()[0];
    }

    std::filesystem::path m_dir;
    std::filesystem::path m_model_path;
};

TEST_F(SenseVoiceStaticModelTest, MaskedKeepsSpeechLengthsInput) {
    ov::CompiledModel model = ov::genai::compile_sensevoice_for_npu(m_model_path, "CPU", 10, true, {});
    EXPECT_EQ(model.inputs().size(), 4u);
    EXPECT_EQ(run(model, 7), 7 + 3 + 4);
}

TEST_F(SenseVoiceStaticModelTest, UnmaskedFoldsSpeechLengthsToPaddedFrames) {
    ov::CompiledModel model = ov::genai::compile_sensevoice_for_npu(m_model_path, "CPU", 10, false, {});
    EXPECT_EQ(model.inputs().size(), 3u);
    const int64_t padded_frames = static_cast<int64_t>(model.input("input_features").get_shape()[1]);
    EXPECT_EQ(run(model, 0), padded_frames + 3 + 4);
}

}  // namespace

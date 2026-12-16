// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "openvino/genai/automatic_speech_recognition/voice_activity_detector.hpp"

#include <fstream>
#include <nlohmann/json.hpp>

#include "automatic_speech_recognition/vad/fsmn_vad.hpp"
#include "openvino/core/except.hpp"

namespace {

constexpr const char* FSMN_VAD_MODEL_TYPE = "fsmn_vad";

const ov::AnyMap& compile_properties(const ov::AnyMap& properties) {
    for (const auto& [name, value] : properties) {
        OPENVINO_ASSERT(!ov::genai::fsmn_vad::is_segmentation_property(name),
                        name,
                        " is a get_speech_timestamps() property, not a VAD constructor property");
    }
    return properties;
}

const std::filesystem::path& validate_model_type(const std::filesystem::path& models_path) {
    const std::filesystem::path config_path = models_path / "config.json";
    OPENVINO_ASSERT(std::filesystem::is_regular_file(config_path),
                    "Unsupported voice activity detector model directory: ",
                    config_path,
                    " is not a file; expected config.json with model_type '",
                    FSMN_VAD_MODEL_TYPE,
                    "' (FSMN-VAD exported by genai-cli)");
    std::ifstream stream(config_path);
    OPENVINO_ASSERT(stream.is_open(), "Failed to open voice activity detector model config ", config_path);
    const nlohmann::json config = nlohmann::json::parse(stream, nullptr, false);
    OPENVINO_ASSERT(config.is_object(),
                    "Unsupported voice activity detector model config ",
                    config_path,
                    ": expected a valid JSON object");
    const auto model_type = config.find("model_type");
    OPENVINO_ASSERT(model_type != config.end() && model_type->is_string() && *model_type == FSMN_VAD_MODEL_TYPE,
                    "Unsupported voice activity detector model config ",
                    config_path,
                    ": expected model_type '",
                    FSMN_VAD_MODEL_TYPE,
                    "' (FSMN-VAD exported by genai-cli)");
    return models_path;
}

}  // namespace

namespace ov::genai {

class VAD::Impl {
public:
    Impl(const std::filesystem::path& models_path, const std::string& device, const ov::AnyMap& properties)
        : vad(validate_model_type(models_path), device, properties) {}

    fsmn_vad::FSMNVAD vad;
};

VAD::VAD(const std::filesystem::path& models_path, const std::string& device, const ov::AnyMap& properties)
    : m_impl(std::make_unique<Impl>(models_path, device, compile_properties(properties))) {}

VAD::~VAD() = default;

std::vector<std::vector<SpeechTimestamp>> VAD::get_speech_timestamps(const std::vector<float>& audio,
                                                                     const ov::AnyMap& properties) {
    const std::vector<SpeechSegment> segments = m_impl->vad.get_speech_segments(audio, properties);
    std::vector<SpeechTimestamp> timestamps;
    timestamps.reserve(segments.size());
    for (const SpeechSegment& segment : segments) {
        timestamps.push_back({static_cast<double>(segment.start_sample) / VAD_SAMPLE_RATE,
                              static_cast<double>(segment.end_sample) / VAD_SAMPLE_RATE});
    }
    std::vector<std::vector<SpeechTimestamp>> results;
    results.push_back(std::move(timestamps));
    return results;
}

}  // namespace ov::genai

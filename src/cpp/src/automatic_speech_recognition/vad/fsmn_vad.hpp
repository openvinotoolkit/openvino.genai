// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

#include "automatic_speech_recognition/vad/fsmn_vad_feature_extractor.hpp"
#include "automatic_speech_recognition/vad/fsmn_vad_segmenter.hpp"
#include "openvino/runtime/compiled_model.hpp"

namespace ov::genai::fsmn_vad {

constexpr const char* MODEL_FILE = "openvino_model.xml";
constexpr const char* CMVN_FILE = "am.mvn";
constexpr size_t BLOCK_FRAMES = 1000;

bool is_segmentation_property(const std::string& name);

/**
 * @brief Runs an exported FunASR FSMN-VAD model and segments audio.
 *
 * Inference uses a per-call request and zeroed caches.
 */
class FSMNVAD {
public:
    FSMNVAD(const std::filesystem::path& models_path, const std::string& device, const ov::AnyMap& properties);

    /**
     * @param audio Mono 16 kHz PCM samples.
     * @param properties Optional segmentation properties; other properties are rejected.
     * @return Speech intervals [start, end) in 16 kHz sample indices.
     * @throws ov::Exception for non-finite audio, unsupported or invalid properties, invalid configuration,
     * invalid model output, or inference failures.
     */
    std::vector<SpeechSegment> get_speech_segments(const std::vector<float>& audio, const ov::AnyMap& properties);

private:
    using BlockCallback = std::function<
        void(const float* silence_probabilities, const float* decibels, size_t frame_count, bool is_final_block)>;

    // Reports blocks in recording order; only the last block is marked final.
    void infer_frame_scores(const std::vector<float>& audio, const BlockCallback& on_block);

    FSMNVADFeatureExtractor m_feature_extractor;
    ov::CompiledModel m_compiled_model;
};

}  // namespace ov::genai::fsmn_vad

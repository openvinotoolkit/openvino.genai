// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <vector>

#include "automatic_speech_recognition/vad/fsmn_vad_feature_extractor.hpp"
#include "automatic_speech_recognition/vad/fsmn_vad_segmenter.hpp"
#include "openvino/runtime/compiled_model.hpp"
#include "openvino/runtime/infer_request.hpp"
#include "openvino/runtime/tensor.hpp"

namespace ov::genai::fsmn_vad {

constexpr const char* MODEL_FILE = "openvino_model.xml";
constexpr const char* CMVN_FILE = "am.mvn";
constexpr size_t BLOCK_FRAMES = 1000;
constexpr size_t CACHE_COUNT = 4;

bool is_segmentation_property(const std::string& name);

/**
 * Reads segmentation properties, using defaults for omitted values.
 * Rejects unknown property names.
 */
SegmentationConfig segmentation_config(const ov::AnyMap& properties);

/**
 * @brief Runs consecutive feature blocks with per-recording model caches.
 * A new instance starts with zeroed caches.
 * Calls on the same instance must be sequential.
 */
class VADInference {
public:
    explicit VADInference(ov::CompiledModel& compiled_model);

    VADInference(const VADInference&) = delete;
    VADInference& operator=(const VADInference&) = delete;
    VADInference(VADInference&&) = default;
    VADInference& operator=(VADInference&&) = default;

    /**
     * Runs the next feature block and writes one silence probability per row.
     * features must contain FEATURE_SIZE values for each output probability.
     * Input features need only remain valid for this call.
     */
    void infer(std::span<const float> features, std::span<float> silence_probabilities);

private:
    ov::InferRequest m_request;
    std::array<ov::Tensor, CACHE_COUNT> m_caches;
};

/**
 * @brief Runs an exported FunASR FSMN-VAD model and segments audio.
 * Each recording starts with fresh model state.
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

    const FSMNVADFeatureExtractor& feature_extractor() const {
        return m_feature_extractor;
    }

    VADInference create_inference() {
        return VADInference(m_compiled_model);
    }

private:
    using BlockCallback = std::function<
        void(const float* silence_probabilities, const float* decibels, size_t frame_count, bool is_final_block)>;

    // Reports blocks in recording order; only the last block is marked final.
    void infer_frame_scores(const std::vector<float>& audio, const BlockCallback& on_block);

    FSMNVADFeatureExtractor m_feature_extractor;
    ov::CompiledModel m_compiled_model;
};

}  // namespace ov::genai::fsmn_vad

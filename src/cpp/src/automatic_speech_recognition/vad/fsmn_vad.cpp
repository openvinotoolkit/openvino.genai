// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "automatic_speech_recognition/vad/fsmn_vad.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <span>

#include "openvino/core/except.hpp"
#include "openvino/genai/automatic_speech_recognition/voice_activity_detector.hpp"
#include "openvino/runtime/infer_request.hpp"
#include "openvino/runtime/properties.hpp"
#include "utils.hpp"

namespace {

using ov::genai::fsmn_vad::FEATURE_SIZE;

static_assert(ov::genai::fsmn_vad::FRAME_SAMPLES == ov::genai::audio_processing::kaldi_fbank::FRAME_SHIFT);
static_assert(ov::genai::VAD_SAMPLE_RATE == ov::genai::audio_processing::kaldi_fbank::SAMPLING_RATE);
static_assert(FEATURE_SIZE == 400);

using ov::genai::fsmn_vad::CACHE_COUNT;

constexpr size_t OUTPUT_SIZE = 248;
const ov::Shape CACHE_SHAPE{1, 128, 19, 1};
const std::array<std::string, CACHE_COUNT> INPUT_CACHE_NAMES{"in_cache0", "in_cache1", "in_cache2", "in_cache3"};
const std::array<std::string, CACHE_COUNT> OUTPUT_CACHE_NAMES{"out_cache0", "out_cache1", "out_cache2", "out_cache3"};

void expect_port(const ov::Output<const ov::Node>& port,
                 const ov::PartialShape& shape,
                 const std::filesystem::path& model_path) {
    OPENVINO_ASSERT(
        port.get_element_type() == ov::element::f32 && port.get_partial_shape().rank() == shape.rank() &&
            (shape.is_static() ? port.get_partial_shape() == shape : port.get_partial_shape().compatible(shape)),
        "FSMN-VAD model ",
        model_path,
        " port '",
        port.get_any_name(),
        "' is ",
        port.get_element_type(),
        port.get_partial_shape(),
        ", expected f32",
        shape);
}

void validate_io_contract(const std::shared_ptr<const ov::Model>& model, const std::filesystem::path& model_path) {
    OPENVINO_ASSERT(model->inputs().size() == CACHE_COUNT + 1 && model->outputs().size() == CACHE_COUNT + 1,
                    "FSMN-VAD model ",
                    model_path,
                    " must have ",
                    CACHE_COUNT + 1,
                    " inputs and ",
                    CACHE_COUNT + 1,
                    " outputs, got ",
                    model->inputs().size(),
                    " and ",
                    model->outputs().size());
    const ov::Dimension frames = ov::Dimension::dynamic();
    const ov::Output<const ov::Node> speech = model->input("speech");
    expect_port(speech, {1, frames, static_cast<int64_t>(FEATURE_SIZE)}, model_path);
    OPENVINO_ASSERT(speech.get_partial_shape()[1].is_dynamic(),
                    "FSMN-VAD model ",
                    model_path,
                    " must have a dynamic frame dimension on 'speech'");
    expect_port(model->output("probabilities"), {1, frames, static_cast<int64_t>(OUTPUT_SIZE)}, model_path);
    for (size_t cache = 0; cache < CACHE_COUNT; ++cache) {
        expect_port(model->input(INPUT_CACHE_NAMES[cache]), CACHE_SHAPE, model_path);
        expect_port(model->output(OUTPUT_CACHE_NAMES[cache]), CACHE_SHAPE, model_path);
    }
}

}  // namespace

namespace ov::genai::fsmn_vad {

bool is_segmentation_property(const std::string& name) {
    return name == max_end_silence_time_ms.name() || name == max_single_segment_time_ms.name() ||
           name == speech_noise_threshold.name();
}

SegmentationConfig segmentation_config(const ov::AnyMap& properties) {
    for (const auto& [name, value] : properties) {
        OPENVINO_ASSERT(is_segmentation_property(name), "Unsupported FSMN-VAD property '", name, "'");
    }
    SegmentationConfig config;
    ov::genai::utils::read_anymap_param(properties,
                                        ov::genai::max_end_silence_time_ms.name(),
                                        config.max_end_silence_time_ms);
    ov::genai::utils::read_anymap_param(properties,
                                        ov::genai::max_single_segment_time_ms.name(),
                                        config.max_single_segment_time_ms);
    ov::genai::utils::read_anymap_param(properties,
                                        ov::genai::speech_noise_threshold.name(),
                                        config.speech_noise_threshold);
    return config;
}

FSMNVAD::FSMNVAD(const std::filesystem::path& models_path, const std::string& device, const ov::AnyMap& properties)
    : m_feature_extractor(models_path / CMVN_FILE) {
    const std::filesystem::path model_path = models_path / MODEL_FILE;
    ov::Core& core = utils::singleton_core();
    const std::shared_ptr<ov::Model> model = core.read_model(model_path);
    validate_io_contract(model, model_path);

    ov::AnyMap compile_properties = properties;
    compile_properties.emplace(ov::hint::inference_precision.name(), ov::element::f32);
    m_compiled_model = core.compile_model(model, device, compile_properties);
    utils::print_compiled_model_properties(m_compiled_model, "FSMN-VAD model");
}

std::vector<SpeechSegment> FSMNVAD::get_speech_segments(const std::vector<float>& audio, const ov::AnyMap& properties) {
    FSMNVADSegmenter segmenter(segmentation_config(properties));
    infer_frame_scores(
        audio,
        [&](const float* silence_probabilities,
            const float* decibels,
            const size_t frame_count,
            const bool is_final_block) {
            for (size_t row = 0; row < frame_count; ++row) {
                segmenter.push(silence_probabilities[row], decibels[row], is_final_block && row + 1 == frame_count);
            }
        });
    return segmenter.segments();
}

void FSMNVAD::infer_frame_scores(const std::vector<float>& audio, const BlockCallback& on_block) {
    OPENVINO_ASSERT(std::all_of(audio.begin(),
                                audio.end(),
                                [](const float sample) {
                                    return std::isfinite(sample);
                                }),
                    "FSMN-VAD audio must contain only finite samples");
    const size_t total_frames = FSMNVADFeatureExtractor::frame_count(audio.size());
    if (total_frames == 0) {
        return;
    }

    const size_t buffer_frames = std::min(BLOCK_FRAMES, total_frames);
    std::vector<float> features(buffer_frames * FEATURE_SIZE);
    std::vector<float> decibels(buffer_frames);
    std::vector<float> silence_probabilities(buffer_frames);

    VADInference inference(m_compiled_model);
    for (size_t first = 0; first < total_frames; first += buffer_frames) {
        const size_t count = std::min(buffer_frames, total_frames - first);
        m_feature_extractor.extract(audio,
                                    first,
                                    std::span(features).first(count * FEATURE_SIZE),
                                    std::span(decibels).first(count));
        inference.infer(std::span(features).first(count * FEATURE_SIZE), std::span(silence_probabilities).first(count));
        on_block(silence_probabilities.data(), decibels.data(), count, first + count == total_frames);
    }
}

VADInference::VADInference(ov::CompiledModel& compiled_model) : m_request(compiled_model.create_infer_request()) {
    for (size_t cache = 0; cache < CACHE_COUNT; ++cache) {
        m_caches[cache] = ov::Tensor(ov::element::f32, CACHE_SHAPE);
        std::fill_n(m_caches[cache].data<float>(), m_caches[cache].get_size(), 0.0f);
        m_request.set_tensor(INPUT_CACHE_NAMES[cache], m_caches[cache]);
    }
}

void VADInference::infer(const std::span<const float> features, const std::span<float> silence_probabilities) {
    const size_t count = silence_probabilities.size();
    OPENVINO_ASSERT(features.size() == count * FEATURE_SIZE,
                    "FSMN-VAD inference got ",
                    features.size(),
                    " feature values for ",
                    count,
                    " rows of ",
                    FEATURE_SIZE);
    if (count == 0) {
        return;
    }
    ov::Tensor speech = m_request.get_tensor("speech");
    speech.set_shape({1, count, FEATURE_SIZE});
    std::copy(features.begin(), features.end(), speech.data<float>());
    m_request.infer();

    const ov::Tensor probabilities = m_request.get_tensor("probabilities");
    OPENVINO_ASSERT(probabilities.get_shape() == ov::Shape({1, count, OUTPUT_SIZE}),
                    "FSMN-VAD model returned probabilities of shape ",
                    probabilities.get_shape(),
                    " for ",
                    count,
                    " frames");
    // Class 0 is silence.
    const float* values = probabilities.data<const float>();
    for (size_t row = 0; row < count; ++row) {
        silence_probabilities[row] = values[row * OUTPUT_SIZE];
    }
    for (size_t cache = 0; cache < CACHE_COUNT; ++cache) {
        m_request.get_tensor(OUTPUT_CACHE_NAMES[cache]).copy_to(m_caches[cache]);
    }
}

}  // namespace ov::genai::fsmn_vad

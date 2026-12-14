// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "openvino/genai/automatic_speech_recognition/voice_activity_detector.hpp"

#include <algorithm>
#include <cmath>
#include <deque>
#include <exception>
#include <fstream>
#include <nlohmann/json.hpp>
#include <span>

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
    : m_impl(std::make_shared<Impl>(models_path, device, compile_properties(properties))) {}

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

namespace {

SpeechTimestamp to_timestamp(const size_t start_sample, const size_t end_sample) {
    return {static_cast<double>(start_sample) / VAD_SAMPLE_RATE, static_cast<double>(end_sample) / VAD_SAMPLE_RATE};
}

}  // namespace

class VADStreamingSession::Impl {
public:
    Impl(std::shared_ptr<VAD::Impl> owner, const ov::AnyMap& properties)
        : m_owner(std::move(owner)),
          m_segmenter(fsmn_vad::segmentation_config(properties)),
          m_frontend(std::in_place, m_owner->vad.feature_extractor()),
          m_inference(m_owner->vad.create_inference()) {}

    void push(const std::vector<float>& audio) {
        check_usable();
        OPENVINO_ASSERT(!m_ended, "VADStreamingSession::push() called after end()");
        OPENVINO_ASSERT(std::all_of(audio.begin(),
                                    audio.end(),
                                    [](const float sample) {
                                        return std::isfinite(sample);
                                    }),
                        "VADStreamingSession audio must contain only finite samples");
        m_audio.insert(m_audio.end(), audio.begin(), audio.end());
    }

    void end() {
        check_usable();
        OPENVINO_ASSERT(!m_ended, "VADStreamingSession::end() may only be called once");
        m_ended = true;
    }

    std::optional<VADStreamingResult> read() {
        check_usable();
        try {
            while (m_results.empty() && advance()) {
            }
        } catch (const std::exception& error) {
            fail(error.what());
            throw;
        } catch (...) {
            fail("unknown error");
            throw;
        }
        if (m_results.empty()) {
            return std::nullopt;
        }
        VADStreamingResult result = std::move(m_results.front());
        m_results.pop_front();
        return result;
    }

private:
    size_t received_samples() const {
        return m_audio_start + m_audio.size();
    }

    bool advance() {
        if (m_processed < received_samples()) {
            const size_t count =
                std::min(fsmn_vad::BLOCK_FRAMES * fsmn_vad::FRAME_SAMPLES, received_samples() - m_processed);
            const fsmn_vad::FeatureRows rows =
                m_frontend->push(std::span(m_audio).subspan(m_processed - m_audio_start, count));
            m_processed += count;
            segment(rows, false);
            emit(false);
            return true;
        }
        if (m_ended && !m_flushed) {
            segment(m_frontend->finish(), true);
            m_flushed = true;
            emit(true);
            m_results.push_back({{}, to_timestamp(received_samples(), received_samples()), false, false, true});
            release_processing();
            return true;
        }
        return false;
    }

    void segment(const fsmn_vad::FeatureRows& rows, const bool is_last) {
        const size_t count = rows.energy_db.size();
        std::vector<float> silence_probabilities(count);
        for (size_t first = 0; first < count; first += fsmn_vad::BLOCK_FRAMES) {
            const size_t block = std::min(fsmn_vad::BLOCK_FRAMES, count - first);
            m_inference->infer(
                std::span(rows.features).subspan(first * fsmn_vad::FEATURE_SIZE, block * fsmn_vad::FEATURE_SIZE),
                std::span(silence_probabilities).subspan(first, block));
        }
        for (size_t row = 0; row < count; ++row) {
            m_segmenter.push(silence_probabilities[row], rows.energy_db[row], is_last && row + 1 == count);
        }
    }

    void emit(const bool finished) {
        const std::vector<SpeechSegment> segments = m_segmenter.segments();
        const size_t held_end = m_discarded + segments.size();
        const bool last_open = !finished && m_segmenter.is_last_segment_open();
        for (size_t index = m_finished; index < held_end; ++index) {
            const SpeechSegment& segment = segments[index - m_discarded];
            const bool closed = index + 1 < held_end || !last_open;
            const size_t begin = m_started ? m_cursor : segment.start_sample;
            const size_t end = segment.end_sample;
            OPENVINO_ASSERT(end > begin || (!closed && end == begin),
                            "VADStreamingSession got an empty or reversed speech piece [",
                            begin,
                            ", ",
                            end,
                            ")");
            if (end > begin) {
                OPENVINO_ASSERT(begin >= m_audio_start && end <= received_samples(),
                                "VADStreamingSession lost audio of the speech piece [",
                                begin,
                                ", ",
                                end,
                                ")");
                m_results.push_back({std::vector<float>(m_audio.begin() + (begin - m_audio_start),
                                                        m_audio.begin() + (end - m_audio_start)),
                                     to_timestamp(begin, end),
                                     !m_started,
                                     closed,
                                     false});
                m_started = true;
                m_cursor = end;
            }
            if (closed) {
                m_finished = index + 1;
                m_started = false;
            }
        }

        size_t keep = std::min(m_segmenter.pending_audio_start(), m_processed);
        if (m_finished < held_end) {
            keep = std::min(keep, m_started ? m_cursor : segments[m_finished - m_discarded].start_sample);
        }
        if (!segments.empty()) {
            const size_t count = std::min(m_finished - m_discarded, segments.size() - 1);
            m_segmenter.discard_closed_segments(count);
            m_discarded += count;
        }
        if (keep > m_audio_start && keep - m_audio_start >= m_audio.size() / 2) {
            m_audio.erase(m_audio.begin(), m_audio.begin() + static_cast<std::ptrdiff_t>(keep - m_audio_start));
            m_audio_start = keep;
        }
    }

    void check_usable() const {
        OPENVINO_ASSERT(!m_failed,
                        "VADStreamingSession failed earlier: ",
                        m_failure.empty() ? "unknown error" : m_failure.c_str());
    }

    void fail(const char* message) noexcept {
        m_failed = true;
        m_results.clear();
        release_processing();
        try {
            m_failure = message;
        } catch (...) {
        }
    }

    void release_processing() noexcept {
        m_inference.reset();
        m_frontend.reset();
        m_audio_start = received_samples();
        std::vector<float>().swap(m_audio);
    }

    std::shared_ptr<VAD::Impl> m_owner;
    fsmn_vad::FSMNVADSegmenter m_segmenter;
    std::optional<fsmn_vad::VADStreamingFeatureExtractor> m_frontend;
    std::optional<fsmn_vad::VADInference> m_inference;

    std::vector<float> m_audio;
    size_t m_audio_start = 0;
    size_t m_processed = 0;
    bool m_ended = false;
    bool m_flushed = false;

    size_t m_discarded = 0;
    size_t m_finished = 0;
    bool m_started = false;
    size_t m_cursor = 0;

    std::deque<VADStreamingResult> m_results;
    bool m_failed = false;
    std::string m_failure;
};

VADStreamingSession::VADStreamingSession(const VAD& vad, const ov::AnyMap& properties)
    : m_impl(std::make_unique<Impl>(vad.m_impl, properties)) {}

VADStreamingSession::~VADStreamingSession() = default;

VADStreamingSession::VADStreamingSession(VADStreamingSession&&) noexcept = default;

VADStreamingSession& VADStreamingSession::operator=(VADStreamingSession&&) noexcept = default;

void VADStreamingSession::push(const std::vector<float>& audio) {
    OPENVINO_ASSERT(m_impl, "VADStreamingSession has been moved from");
    m_impl->push(audio);
}

void VADStreamingSession::end() {
    OPENVINO_ASSERT(m_impl, "VADStreamingSession has been moved from");
    m_impl->end();
}

std::optional<VADStreamingResult> VADStreamingSession::read() {
    OPENVINO_ASSERT(m_impl, "VADStreamingSession has been moved from");
    return m_impl->read();
}

}  // namespace ov::genai

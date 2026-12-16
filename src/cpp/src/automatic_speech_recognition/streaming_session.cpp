// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <limits>

#include "openvino/genai/automatic_speech_recognition/streaming_session.hpp"

#include "openvino/genai/automatic_speech_recognition/pipeline.hpp"
#include "pipeline_base.hpp"
#include "streaming_coordinator.hpp"
#include "streaming_session_impl_base.hpp"

namespace ov::genai {

namespace {

constexpr size_t SAMPLE_RATE = 16000;

void validate_streaming_config(const ASRStreamingConfig& config) {
    OPENVINO_ASSERT(config.window_max_chunk_num == 0 ||
                        config.window_max_chunk_num > config.window_rollback_chunk_num,
                    "ASRStreamingConfig: window_max_chunk_num (",
                    config.window_max_chunk_num,
                    ") must be 0 (unbounded) or greater than window_rollback_chunk_num (",
                    config.window_rollback_chunk_num,
                    ")");
}

// Validates chunk_size_sec and resolves it to a sample count.
size_t resolve_chunk_size_samples(const ASRStreamingConfig& config) {
    OPENVINO_ASSERT(std::isfinite(config.chunk_size_sec) && config.chunk_size_sec > 0.0f,
                    "ASRStreamingConfig: chunk_size_sec must be a finite value > 0, got ",
                    config.chunk_size_sec);
    const double samples = static_cast<double>(config.chunk_size_sec) * static_cast<double>(SAMPLE_RATE);
    OPENVINO_ASSERT(samples >= 1.0 && samples <= static_cast<double>(std::numeric_limits<size_t>::max()),
                    "ASRStreamingConfig: chunk_size_sec (",
                    config.chunk_size_sec,
                    ") must correspond to at least one sample and be representable at ",
                    SAMPLE_RATE,
                    " Hz");
    return static_cast<size_t>(samples);
}

}  // namespace

void check_finite_samples(const std::vector<float>& pcm16k) {
    const auto non_finite = std::find_if(pcm16k.begin(), pcm16k.end(), [](float sample) {
        return !std::isfinite(sample);
    });
    OPENVINO_ASSERT(non_finite == pcm16k.end(),
                    "ASRStreamingSession::push() received a non-finite sample (NaN or Inf) at index ",
                    non_finite - pcm16k.begin(),
                    ". The block was not buffered.");
}

std::string join_to_committed(const std::string& committed, const std::string& text) {
    const auto is_space = [](char c) {
        return std::isspace(static_cast<unsigned char>(c)) != 0;
    };
    if (committed.empty() || text.empty() || is_space(committed.back()) || is_space(text.front())) {
        return text;
    }
    return " " + text;
}

ASRStreamingSessionImpl::ASRStreamingSessionImpl(size_t chunk_size_samples) : m_chunk_size_samples{chunk_size_samples} {
    OPENVINO_ASSERT(m_chunk_size_samples > 0, "ASR streaming chunk size must be positive.");
}

void ASRStreamingSessionImpl::attach(std::shared_ptr<ASRPipelineImplBase> owner, size_t chunk_size_samples) {
    if (m_chunk_size_samples == 0) {
        m_chunk_size_samples = chunk_size_samples;
    }
    OPENVINO_ASSERT(m_chunk_size_samples > 0, "ASR streaming chunk size must be positive.");
    m_owner = std::move(owner);
}

std::optional<ASRPartialResult> ASRStreamingSessionImpl::push_chunk(const std::vector<float>&) {
    OPENVINO_THROW("ASR streaming session implements neither process() nor push_chunk().");
}

ASRPartialResult ASRStreamingSessionImpl::finish() {
    OPENVINO_THROW("ASR streaming session implements neither process() nor finish().");
}

ASRStreamingResult ASRStreamingSessionImpl::process(const std::vector<float>& audio, bool is_last) {
    const auto start_time = std::chrono::steady_clock::now();
    std::optional<ASRPartialResult> partial;
    if (!audio.empty()) {
        partial = push_chunk(audio);
    }
    std::string new_committed_text = partial ? partial->new_committed_text : std::string{};
    if (is_last) {
        ASRPartialResult final_result = finish();
        new_committed_text += final_result.new_committed_text;
        partial = std::move(final_result);
    }

    ASRStreamingResult result;
    if (partial) {
        result.language = std::move(partial->language);
        result.committed_text = std::move(partial->committed_text);
        result.partial_text = std::move(partial->partial_text);
    }
    result.new_committed_text = std::move(new_committed_text);
    PerfMetrics::emplace_duration(result.perf_metrics.raw_metrics.generate_durations, start_time);
    result.perf_metrics.evaluate_statistics(start_time);
    return result;
}

void ASRStreamingSessionImpl::push(const std::vector<float>& pcm16k) {
    // Checked before buffering: a NaN or Inf in the buffer would fail every later decode pass, and the audio would
    // stay buffered. The caller can drop a rejected block and keep using the session.
    check_finite_samples(pcm16k);

    const std::lock_guard<std::mutex> lock{m_input_mutex};
    OPENVINO_ASSERT(!m_ended, "ASRStreamingSession::push() called after end().");
    m_buffer.insert(m_buffer.end(), pcm16k.begin(), pcm16k.end());
    m_accepted_samples += pcm16k.size();
}

void ASRStreamingSessionImpl::end() {
    const std::lock_guard<std::mutex> lock{m_input_mutex};
    OPENVINO_ASSERT(!m_ended, "ASRStreamingSession::end() may only be called once.");
    m_ended = true;
}

std::optional<ASRStreamingResult> ASRStreamingSessionImpl::read() {
    const std::lock_guard<std::mutex> read_lock{m_read_mutex};
    if (m_final_returned) {
        return std::nullopt;
    }

    // Decide whether a decode pass is due without reserving the concurrency slot yet -- only a read() that will
    // actually run one needs it. push()/end() may run concurrently with the rest of this function, but never make
    // a pass that was due stop being due (end() freezes the buffer for good; push() can only grow it), so this
    // snapshot stays valid for the real extraction below.
    {
        const std::lock_guard<std::mutex> input_lock{m_input_mutex};
        const bool decode_due =
            (m_ended && m_buffer.size() <= m_chunk_size_samples) || m_buffer.size() >= m_chunk_size_samples;
        if (!decode_due) {
            return std::nullopt;
        }
    }

    // Reserve this session's concurrency slot before touching m_buffer, so a failed acquisition (pipeline at
    // capacity) never consumes buffered audio without processing it.
    if (!m_slot) {
        m_slot = m_owner->acquire_streaming_session_slot();
    }

    std::vector<float> audio;
    bool is_last = false;
    size_t accepted_samples = 0;
    {
        const std::lock_guard<std::mutex> input_lock{m_input_mutex};
        if (m_ended && m_buffer.size() <= m_chunk_size_samples) {
            audio = std::move(m_buffer);
            m_buffer.clear();
            is_last = true;
            accepted_samples = m_accepted_samples;
        } else if (m_buffer.size() >= m_chunk_size_samples) {
            audio.assign(m_buffer.begin(), m_buffer.begin() + m_chunk_size_samples);
            m_buffer.erase(m_buffer.begin(), m_buffer.begin() + m_chunk_size_samples);
        } else {
            return std::nullopt;
        }
    }

    ASRStreamingResult result;
    try {
        result = process(audio, is_last);
    } catch (...) {
        // Put the consumed audio back so a retried read() decodes it again instead of silently skipping it
        // (e.g. as an empty final chunk, were is_last set and m_buffer left empty).
        const std::lock_guard<std::mutex> input_lock{m_input_mutex};
        m_buffer.insert(m_buffer.begin(), audio.begin(), audio.end());
        throw;
    }
    if (is_last) {
        result.is_final = true;
        result.is_segment_end = true;
        result.segment_timestamp =
            SpeechTimestamp{0.0, static_cast<double>(accepted_samples) / static_cast<double>(SAMPLE_RATE)};
        m_final_returned = true;
        // Release the slot right after the last decode pass completes, before control returns to the
        // application, so a slot-constrained backend can serve the next session as soon as this one's actual
        // decode work is done.
        m_slot = ASRStreamingSessionSlot{};
    }
    return result;
}

ASRStreamingSession::ASRStreamingSession(ASRPipeline& pipeline,
                                         const ASRStreamingConfig& streaming_config,
                                         const std::optional<ASRGenerationConfig>& generation_config) {
    validate_streaming_config(streaming_config);
    const size_t chunk_size_samples = resolve_chunk_size_samples(streaming_config);
    std::shared_ptr<ASRPipelineImplBase> owner = pipeline.m_impl;
    const ASRGenerationConfig resolved = generation_config.value_or(pipeline.get_generation_config());
    m_impl = owner->create_streaming_session_impl(streaming_config, resolved);
    m_impl->attach(std::move(owner), chunk_size_samples);
}

ASRStreamingSession::ASRStreamingSession(std::unique_ptr<ASRStreamingCoordinator>&& coordinator)
    : m_coordinator{std::move(coordinator)} {}

ASRStreamingSession::~ASRStreamingSession() = default;

ASRStreamingSession::ASRStreamingSession(ASRStreamingSession&&) noexcept = default;

ASRStreamingSession& ASRStreamingSession::operator=(ASRStreamingSession&&) noexcept = default;

void ASRStreamingSession::push(const std::vector<float>& pcm16k) {
    OPENVINO_ASSERT(m_impl || m_coordinator, "ASRStreamingSession has been moved from.");
    if (m_coordinator) {
        m_coordinator->push(pcm16k);
        return;
    }
    m_impl->push(pcm16k);
}

void ASRStreamingSession::end() {
    OPENVINO_ASSERT(m_impl || m_coordinator, "ASRStreamingSession has been moved from.");
    if (m_coordinator) {
        m_coordinator->end();
        return;
    }
    m_impl->end();
}

std::optional<ASRStreamingResult> ASRStreamingSession::read() {
    OPENVINO_ASSERT(m_impl || m_coordinator, "ASRStreamingSession has been moved from.");
    if (m_coordinator) {
        return m_coordinator->read();
    }
    return m_impl->read();
}

}  // namespace ov::genai

// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "streaming_coordinator.hpp"

#include <algorithm>
#include <exception>
#include <type_traits>
#include <utility>

#include "automatic_speech_recognition/vad/fsmn_vad.hpp"
#include "openvino/core/except.hpp"
#include "pipeline_base.hpp"
#include "streaming_session_impl_base.hpp"

namespace ov::genai {

namespace {

constexpr size_t VAD_FEED_SAMPLES = fsmn_vad::BLOCK_FRAMES * fsmn_vad::FRAME_SAMPLES;

constexpr const char* FAILED_MESSAGE = "ASRStreamingSession failed earlier because voice activity detection failed.";

// Runs a noexcept action when the scope is left without an exception. A return statement initializes the caller's
// return object before it destroys locals, so the action runs only once that object exists. Declare it after the
// locals the action uses.
template <typename Action>
class OnNormalReturn {
public:
    explicit OnNormalReturn(Action action) : m_action{std::move(action)} {
        static_assert(std::is_nothrow_invocable_v<Action&>);
    }
    OnNormalReturn(const OnNormalReturn&) = delete;
    OnNormalReturn& operator=(const OnNormalReturn&) = delete;
    ~OnNormalReturn() {
        if (std::uncaught_exceptions() == m_exceptions) {
            m_action();
        }
    }

private:
    Action m_action;
    int m_exceptions = std::uncaught_exceptions();
};

}  // namespace

struct ASRStreamingCoordinator::Consumed {
    explicit Consumed(ASRStreamingSessionImpl& inner) : result(inner.read()) {}
    std::optional<ASRStreamingResult> result;
};

ASRStreamingSession ASRStreamingCoordinator::create_session(const std::shared_ptr<ASRPipelineImplBase>& owner,
                                                            std::unique_ptr<ASRStreamingSessionImpl>&& prototype,
                                                            size_t chunk_size_samples,
                                                            VADStreamingSession&& vad) {
    return ASRStreamingSession{
        std::make_unique<ASRStreamingCoordinator>(owner, std::move(prototype), chunk_size_samples, std::move(vad))};
}

ASRStreamingCoordinator::ASRStreamingCoordinator(const std::shared_ptr<ASRPipelineImplBase>& owner,
                                                 std::unique_ptr<ASRStreamingSessionImpl>&& prototype,
                                                 size_t chunk_size_samples,
                                                 VADStreamingSession&& vad)
    : m_owner{owner},
      m_prototype{std::move(prototype)},
      m_chunk_size_samples{chunk_size_samples},
      m_vad{std::move(vad)} {
    OPENVINO_ASSERT(m_owner && m_prototype, "ASR streaming coordination requires a pipeline and a prototype session.");
    OPENVINO_ASSERT(m_chunk_size_samples > 0, "ASR streaming chunk size must be positive.");
}

ASRStreamingCoordinator::~ASRStreamingCoordinator() = default;

void ASRStreamingCoordinator::push(const std::vector<float>& pcm16k) {
    check_finite_samples(pcm16k);
    const std::lock_guard<std::mutex> lock{m_input_mutex};
    OPENVINO_ASSERT(!m_failed, FAILED_MESSAGE);
    OPENVINO_ASSERT(!m_input_ended, "ASRStreamingSession::push() called after end().");
    m_input.insert(m_input.end(), pcm16k.begin(), pcm16k.end());
}

void ASRStreamingCoordinator::end() {
    const std::lock_guard<std::mutex> lock{m_input_mutex};
    OPENVINO_ASSERT(!m_failed, FAILED_MESSAGE);
    OPENVINO_ASSERT(!m_input_ended, "ASRStreamingSession::end() may only be called once.");
    m_input_ended = true;
}

std::optional<ASRStreamingResult> ASRStreamingCoordinator::read() {
    const std::lock_guard<std::mutex> read_lock{m_read_mutex};
    OPENVINO_ASSERT(!m_failed, FAILED_MESSAGE);
    if (m_final_returned) {
        return std::nullopt;
    }

    bool synced = false;
    while (true) {
        if (m_pending) {
            return deliver_pending();
        }
        if (m_piece) {
            forward_piece();
            continue;
        }
        if (m_inner && !m_inner_needs_input) {
            // Allocated before the inner read(), so nothing can fail between consuming a pass and owning its result.
            auto consumed = std::make_unique<Consumed>(*m_inner);
            if (consumed->result) {
                if (consumed->result->is_final) {
                    m_inner.reset();
                }
                m_pending = std::move(consumed);
                continue;
            }
            m_inner_needs_input = true;
        }
        if (m_vad_done) {
            if (!m_inner) {
                return deliver_completion();
            }
        } else if (std::optional<VADStreamingResult> piece = read_vad()) {
            if (piece->is_final) {
                m_vad_done = true;
            } else {
                m_piece = std::move(piece);
                m_piece_pushed = false;
            }
            continue;
        }
        if (m_staged_position < m_staged.size()) {
            const size_t count = std::min(VAD_FEED_SAMPLES, m_staged.size() - m_staged_position);
            const auto first = m_staged.begin() + static_cast<std::ptrdiff_t>(m_staged_position);
            m_vad.push(std::vector<float>(first, first + static_cast<std::ptrdiff_t>(count)));
            m_staged_position += count;
            continue;
        }
        if (!synced) {
            synced = true;
            m_staged.clear();
            m_staged_position = 0;
            const std::lock_guard<std::mutex> input_lock{m_input_mutex};
            m_staged.swap(m_input);
            m_input_closed = m_input_ended;
            continue;
        }
        if (m_input_closed && !m_vad_ended) {
            m_vad.end();
            m_vad_ended = true;
            continue;
        }
        return std::nullopt;
    }
}

void ASRStreamingCoordinator::forward_piece() {
    const VADStreamingResult& piece = *m_piece;
    if (piece.is_speech_start && !m_inner) {
        std::unique_ptr<ASRStreamingSessionImpl> inner = m_prototype->fresh();
        inner->attach(m_owner, m_chunk_size_samples);
        m_inner = std::move(inner);
        m_inner_ended = false;
        m_inner_needs_input = false;
        m_join_pending = true;
        m_segment_start_ts = piece.timestamp.start_ts;
    }
    if (!m_piece_pushed) {
        m_inner->push(piece.samples);
        m_piece_pushed = true;
        m_inner_needs_input = false;
        m_segment_end_ts = piece.timestamp.end_ts;
    }
    if (piece.is_speech_end && !m_inner_ended) {
        m_inner->end();
        m_inner_ended = true;
        m_inner_needs_input = false;
    }
    m_piece.reset();
}

std::optional<VADStreamingResult> ASRStreamingCoordinator::read_vad() {
    try {
        std::optional<VADStreamingResult> result = m_vad.read();
        if (result) {
            const bool opens_or_finishes = result->is_final || result->is_speech_start;
            const bool expected_state = opens_or_finishes ? !m_inner : (m_inner && !m_inner_ended);
            OPENVINO_ASSERT(expected_state,
                            "Voice activity detection returned a speech piece that does not match the speech segment "
                            "state.");
        }
        return result;
    } catch (...) {
        fail();
        throw;
    }
}

void ASRStreamingCoordinator::fail() {
    m_inner.reset();
    m_piece.reset();
    m_pending.reset();
    std::vector<float>().swap(m_staged);
    m_staged_position = 0;
    std::vector<float> input;
    const std::lock_guard<std::mutex> input_lock{m_input_mutex};
    m_failed = true;
    input.swap(m_input);
}

std::optional<ASRStreamingResult> ASRStreamingCoordinator::deliver_pending() {
    const ASRStreamingResult& pass = *m_pending->result;
    const bool segment_end = pass.is_final;
    const bool join = m_join_pending && !pass.new_committed_text.empty();

    std::string delta = join ? join_to_committed(m_committed, pass.new_committed_text) : pass.new_committed_text;
    std::string committed;
    committed.reserve(m_committed.size() + delta.size());
    committed += m_committed;
    committed += delta;
    std::string language = pass.language;

    std::optional<ASRStreamingResult> out{std::in_place};
    out->language = language;
    out->committed_text = committed;
    out->new_committed_text = std::move(delta);
    out->partial_text = pass.partial_text;
    out->perf_metrics = pass.perf_metrics;
    out->is_segment_end = segment_end;
    if (segment_end) {
        out->segment_timestamp = SpeechTimestamp{m_segment_start_ts, m_segment_end_ts};
    }

    const OnNormalReturn commit{[&]() noexcept {
        m_committed.swap(committed);
        m_language.swap(language);
        m_join_pending = m_join_pending && !join;
        m_pending.reset();
    }};
    return out;
}

std::optional<ASRStreamingResult> ASRStreamingCoordinator::deliver_completion() {
    std::optional<ASRStreamingResult> out{std::in_place};
    out->language = m_language;
    out->committed_text = m_committed;
    out->is_final = true;
    const OnNormalReturn commit{[&]() noexcept {
        m_final_returned = true;
        std::vector<float>().swap(m_staged);
    }};
    return out;
}

}  // namespace ov::genai

// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "openvino/genai/automatic_speech_recognition/streaming_session.hpp"

namespace ov::genai {

class ASRPipelineImplBase;

void check_finite_samples(const std::vector<float>& pcm16k);

// Text decoded without a prefix starts without the separator a continuation would carry. Joins it to the committed
// text with a single space, as the offline pipeline joins the texts of audio chunks.
std::string join_to_committed(const std::string& committed, const std::string& text);

/// Result of the push_chunk()/finish() session interface, a narrower alternative to process() for implementations
/// that split a decode pass into a per-chunk step and a final step.
struct ASRPartialResult {
    std::string language;
    std::string committed_text;
    std::string new_committed_text;
    std::string partial_text;
};

/// Occupies one of the concurrent streaming sessions allowed by an ASRPipelineImplBase.
class ASRStreamingSessionSlot {
public:
    ASRStreamingSessionSlot() = default;
    explicit ASRStreamingSessionSlot(std::atomic<size_t>* counter) : m_counter{counter} {}
    ASRStreamingSessionSlot(ASRStreamingSessionSlot&& other) noexcept : m_counter{other.m_counter} {
        other.m_counter = nullptr;
    }
    ASRStreamingSessionSlot& operator=(ASRStreamingSessionSlot&& other) noexcept {
        if (this != &other) {
            release();
            m_counter = other.m_counter;
            other.m_counter = nullptr;
        }
        return *this;
    }
    ASRStreamingSessionSlot(const ASRStreamingSessionSlot&) = delete;
    ASRStreamingSessionSlot& operator=(const ASRStreamingSessionSlot&) = delete;
    ~ASRStreamingSessionSlot() {
        release();
    }

    /// True if this slot currently holds a live reservation.
    explicit operator bool() const {
        return m_counter != nullptr;
    }

private:
    void release() {
        if (m_counter) {
            m_counter->fetch_sub(1);
            m_counter = nullptr;
        }
    }
    std::atomic<size_t>* m_counter = nullptr;
};

/**
 * @brief Implements the push()/end()/read() contract of ASRStreamingSession.
 *
 * Splits buffered audio into decode passes of exactly chunk_size samples. After end() the remaining audio forms the
 * last pass. Subclasses implement process() for one pass, or override push_chunk()/finish() instead to split a pass
 * into a per-chunk step and a final step; the default process() forwards to them.
 */
class ASRStreamingSessionImpl {
public:
    /// Chunk size left unset; attach() must supply it.
    ASRStreamingSessionImpl() = default;
    explicit ASRStreamingSessionImpl(size_t chunk_size_samples);
    virtual ~ASRStreamingSessionImpl() = default;

    /// A new session with this session's configuration and no audio or decoding state. Must not read mutable pipeline
    /// state, such as the pipeline's current generation config. The caller attaches the new session.
    virtual std::unique_ptr<ASRStreamingSessionImpl> fresh() const = 0;

    /// Decode one pushed chunk. An alternative to overriding process() directly -- see the class comment.
    virtual std::optional<ASRPartialResult> push_chunk(const std::vector<float>& pcm16k);
    /// Decode the remaining audio and commit the unstable tail. Paired with push_chunk().
    virtual ASRPartialResult finish();

    void push(const std::vector<float>& pcm16k);
    void end();
    std::optional<ASRStreamingResult> read();

    /// Keep the pipeline implementation alive for the lifetime of the session. The concurrency slot (m_slot) is
    /// reserved separately, by read() -- see its member comment below.
    void attach(std::shared_ptr<ASRPipelineImplBase> owner, size_t chunk_size_samples);

protected:
    /// Run one decode pass. audio holds chunk_size samples, or the remaining samples (possibly none) when is_last.
    virtual ASRStreamingResult process(const std::vector<float>& audio, bool is_last);

private:
    size_t m_chunk_size_samples = 0;

    std::mutex m_input_mutex;
    std::vector<float> m_buffer;
    size_t m_accepted_samples = 0;
    bool m_ended = false;

    std::mutex m_read_mutex;
    bool m_final_returned = false;

    // Declared last so that the slot is released and the owner destroyed after subclass members, and so that
    // m_slot -- destroyed before m_owner, by reverse declaration order -- never decrements through a dangling
    // pointer (its counter points into *m_owner). m_slot is reserved by read(), on the first read() that runs a
    // decode pass, and released right after the last one (after end()) completes. This means a slot-constrained
    // backend only needs a prior session's last decode pass to have completed before serving a new one, not for
    // that prior session's destructor to have run.
    std::shared_ptr<ASRPipelineImplBase> m_owner;
    ASRStreamingSessionSlot m_slot;
};

}  // namespace ov::genai

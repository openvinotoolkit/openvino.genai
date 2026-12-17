// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstring>
#include <memory>
#include <optional>
#include <vector>

#include "openvino/runtime/tensor.hpp"
#include "speech_generation/qwen3_tts/qwen3_tts_codec_engine.hpp"
#include "speech_generation/qwen3_tts/qwen3_tts_stateful_decoder.hpp"
#include "utils.hpp"

namespace ov {
namespace genai {
namespace qwen3_tts {

// Accumulates the codec frames of ONE utterance and decodes them to waveform while generation is still running.
// Shared by the SDPA and continuous-batching drivers, and by the offline decode (Qwen3TTSCodecEngine::
// decode_with_stateful_decoder), which runs the same machinery to completion.
//
// Frames are decoded with the stateful codec decoder in blocks of StatefulDecoder::BLOCK_FRAMES as soon as a block is
// complete, carrying the decoder's causal state, so nothing is re-decoded and the samples equal the offline decode
// up to float rounding. A chunk has `chunk_frames` frames, rounded up to whole blocks. There is no schedule to ramp
// the size up: nothing is re-decoded, so small chunks cost nothing extra and give the most playback slack. A chunk of
// at most one block goes out as soon as the block is decoded (minimal time to first audio).
//
// Voice-clone (ICL) reference codes are never emitted; they only prime the decoder state (frames that do not fill a
// whole block share the first block with generated frames, and their audio is discarded). All of them are used, so the
// audio equals a decode of the reference and the speech together.
class AudioChunker {
public:
    AudioChunker(Qwen3TTSCodecEngine& engine,
                 size_t chunk_frames,
                 const ov::Tensor& ref_codec_ids = {})
        : m_engine(engine),
          m_session(engine.create_stateful_session()) {
        OPENVINO_ASSERT(m_session,
                        "Audio output streaming needs the stateful codec decoder, but the model directory has no '",
                        STATEFUL_DECODER_NAME,
                        "'. Re-export the model with a recent optimum-intel.");
        OPENVINO_ASSERT(chunk_frames >= 1, "audio chunk size must be >= 1");
        const size_t groups = engine.ids().num_code_groups;
        const size_t block = StatefulDecoderSession::block_frames();
        m_target_frames = round_up(chunk_frames, block);
        m_block_codes.reserve(block * groups);
        if (ref_codec_ids) {
            const ov::Shape shape = ref_codec_ids.get_shape();
            OPENVINO_ASSERT(shape.size() == 2 || shape.size() == 3, "ref_codec_ids must have shape [T, G] or [1, T, G]");
            prime_with_reference(ref_codec_ids.data<const int64_t>(), ref_codec_ids.get_size() / groups, groups);
        }
    }

    void push_frame(const std::vector<int64_t>& groups) {
        m_block_codes.insert(m_block_codes.end(), groups.begin(), groups.end());
        if (m_block_codes.size() == StatefulDecoderSession::block_frames() * groups.size()) {
            decode_block();
        }
    }

    // Frames whose audio is ready to be taken.
    size_t pending_frames() const {
        return m_samples.size() / m_engine.decoder_samples_per_frame();
    }

    bool chunk_ready() const {
        // With a chunk of one block, the first chunk goes out as soon as the block is decoded, even when leftover
        // reference frames made that block shorter than the target.
        if (!m_first_chunk_taken && m_target_frames <= StatefulDecoderSession::block_frames() && !m_samples.empty()) {
            return true;
        }
        return pending_frames() >= m_target_frames;
    }

    // Hands over the audio decoded so far (a full chunk when chunk_ready()).
    std::vector<float> take_pending() {
        m_first_chunk_taken = true;
        auto samples = std::move(m_samples);
        m_samples.clear();
        return samples;
    }

    // End of the utterance: returns everything not yet taken, including a trailing partial block. The partial block is
    // zero-padded to a whole block and the padded output is dropped, which is exact because the decoder is causal.
    std::vector<float> flush() {
        const size_t groups = m_engine.ids().num_code_groups;
        const size_t partial_frames = m_block_codes.size() / groups;
        if (partial_frames > m_discard_frames) {  // else only reference frames are pending: nothing to emit
            m_block_codes.resize(StatefulDecoderSession::block_frames() * groups, 0);
            auto block = m_session->decode_block(m_block_codes.data());
            const size_t per_frame = m_engine.decoder_samples_per_frame();
            m_samples.insert(m_samples.end(),
                             block.begin() + m_discard_frames * per_frame,
                             block.begin() + partial_frames * per_frame);
        }
        m_block_codes.clear();
        m_discard_frames = 0;
        return take_pending();
    }

private:
    static size_t round_up(size_t value, size_t multiple) {
        return (value + multiple - 1) / multiple * multiple;
    }

    void decode_block() {
        auto block = m_session->decode_block(m_block_codes.data());
        // The first block may start with reference frames whose audio is not emitted.
        m_samples.insert(m_samples.end(), block.begin() + m_discard_frames * m_engine.decoder_samples_per_frame(), block.end());
        m_block_codes.clear();
        m_discard_frames = 0;
    }

    // Runs the reference frames through the decoder to prime its state (or restores the state cached by an earlier
    // request with the same reference); their audio is discarded. Whole blocks are decoded right away, the remaining
    // newest frames wait in the pending block and are completed by the first generated frames.
    void prime_with_reference(const int64_t* ptr, size_t frames, size_t groups) {
        const size_t block = StatefulDecoderSession::block_frames();
        const size_t whole = frames / block * block;
        if (whole > 0) {
            // The state after the whole blocks depends only on those reference codes: reuse it across requests.
            const uint64_t key = StatefulDecoderSession::primed_key(ptr, whole * groups, whole);
            if (auto cached = m_session->find_primed(key)) {
                m_session->restore(*cached);
            } else {
                for (size_t offset = 0; offset < whole; offset += block) {
                    m_session->decode_block(ptr + offset * groups);
                }
                m_session->store_primed(key, m_session->snapshot());
            }
        }
        m_block_codes.assign(ptr + whole * groups, ptr + frames * groups);
        m_discard_frames = frames - whole;
    }

    Qwen3TTSCodecEngine& m_engine;
    std::unique_ptr<StatefulDecoderSession> m_session;
    size_t m_target_frames = 0;    // frames per chunk, a whole number of blocks
    std::vector<int64_t> m_block_codes;  // frames of the block being collected
    size_t m_discard_frames = 0;   // leading reference frames of the pending block, their audio is dropped
    bool m_first_chunk_taken = false;
    std::vector<float> m_samples;  // decoded, not yet taken
};

// The codec frames of ONE utterance as a driver generates them, and the audio they turn into. A streaming utterance
// decodes the frames while they arrive (AudioChunker) and hands the audio over chunk by chunk; any other utterance
// keeps the codes and decodes them all at the end. Shared by the SDPA and the continuous-batching drivers, so both
// turn frames into audio the same way.
class UtteranceFrames {
public:
    // `ref_codec_ids` (optional, [T, G] or [1, T, G]) are the voice-clone reference frames that precede the
    // generated ones; their audio is never returned.
    UtteranceFrames(Qwen3TTSCodecEngine& engine,
                    bool stream_audio,
                    const SpeechGenerationConfig& config,
                    const ov::Tensor& ref_codec_ids = {})
        : m_engine(engine),
          m_ref_codec_ids(ref_codec_ids) {
        if (stream_audio) {
            m_chunker.emplace(engine, config.audio_chunk_frames, ref_codec_ids);
        }
    }

    bool streaming() const {
        return m_chunker.has_value();
    }

    // Room for `frames` generated frames (only a non-streaming utterance keeps them).
    void reserve(size_t frames) {
        if (!m_chunker) {
            m_codes.reserve(frames * m_engine.ids().num_code_groups);
        }
    }

    // Adds one generated frame ([num_code_groups] codes). A streaming utterance returns the audio of the chunk that
    // became ready, or nothing.
    std::vector<float> push_frame(const std::vector<int64_t>& groups) {
        if (!m_chunker) {
            m_codes.insert(m_codes.end(), groups.begin(), groups.end());
            return {};
        }
        m_chunker->push_frame(groups);
        return m_chunker->chunk_ready() ? m_chunker->take_pending() : std::vector<float>{};
    }

    // Streaming: the audio that is decoded but not handed over yet, whatever the chunk size. That is the complete
    // decoder blocks (frames of an unfinished block cannot be decoded without padding, which would corrupt the state
    // if more frames follow). Nothing for a non-streaming utterance.
    std::vector<float> take_decoded() {
        return m_chunker ? m_chunker->take_pending() : std::vector<float>{};
    }

    // End of the utterance. Streaming: the audio that has not been handed over yet. Otherwise: the waveform of all
    // the frames.
    std::vector<float> finish() {
        if (m_chunker) {
            return m_chunker->flush();
        }
        return m_ref_codec_ids ? m_engine.decode_speech_tokenizer_with_reference(m_ref_codec_ids, m_codes)
                               : m_engine.decode_speech_tokenizer(m_codes);
    }

private:
    Qwen3TTSCodecEngine& m_engine;
    ov::Tensor m_ref_codec_ids;
    std::optional<AudioChunker> m_chunker;  // set for a streaming utterance
    std::vector<int64_t> m_codes;           // frame-major; only kept when not streaming
};

inline ov::Tensor make_chunk_tensor(const std::vector<float>& samples) {
    // Same layout as the Omni speech streamer: [1, 1, N] float32 PCM.
    ov::Tensor chunk(ov::element::f32, ov::Shape{1, 1, samples.size()});
    if (!samples.empty()) {
        std::memcpy(chunk.data<float>(), samples.data(), samples.size() * sizeof(float));
    }
    return chunk;
}

}  // namespace qwen3_tts
}  // namespace genai
}  // namespace ov

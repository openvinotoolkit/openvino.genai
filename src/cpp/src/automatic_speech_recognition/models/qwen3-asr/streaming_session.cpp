// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "streaming_session.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <iterator>

#include "automatic_speech_recognition/models/qwen3-asr/first_seen_passes.hpp"
#include "automatic_speech_recognition/sliding_window.hpp"
#include "pipeline_base.hpp"

namespace ov::genai {

namespace {

// UTF-8 encoding of U+FFFD REPLACEMENT CHARACTER — signals a corrupted decode boundary.
static constexpr const char* REPLACEMENT_CHAR_UTF8 = "\xef\xbf\xbd";

// Marks the end of the "language <Lang><asr_text>" header that precedes the actual transcript in
// auto-detect mode. Rollback must never trim back into it -- see trim_rollback().
static const std::string ASR_TEXT_TAG = "<asr_text>";

// Number of consecutive decode passes that must reproduce the previous pass's text before its pending tail is
// committed -- see decode_current_accum().
static constexpr size_t REPEATED_PASS_NUM_TO_COMMIT_TAIL = 1;

// Text decoded without a prefix (see m_join_pending) starts without the separator a continuation would carry. Joins it
// to the committed text with a single space, as the offline pipeline joins the texts of audio chunks.
static std::string join_to_committed(const std::string& committed, const std::string& text) {
    const auto is_space = [](char c) {
        return std::isspace(static_cast<unsigned char>(c)) != 0;
    };
    if (committed.empty() || text.empty() || is_space(committed.back()) || is_space(text.front())) {
        return text;
    }
    return " " + text;
}

// A decode cut off by max_new_tokens can end inside a multi-byte character, which detokenizes to replacement
// characters. Drops them so the incomplete character is never shown or committed (by the stability flush or the final
// result), which bypass the rollback in trim_rollback() that avoids them.
static void strip_trailing_replacement_chars(std::string& text) {
    const std::string replacement = REPLACEMENT_CHAR_UTF8;
    while (text.size() >= replacement.size() &&
           text.compare(text.size() - replacement.size(), replacement.size(), replacement) == 0) {
        text.erase(text.size() - replacement.size());
    }
}

}  // namespace

Qwen3ASRStreamingSessionImpl::Qwen3ASRStreamingSessionImpl(Qwen3ASRPipelineBase* pipeline,
                                                           const ASRStreamingConfig& streaming_config,
                                                           const ASRGenerationConfig& generation_config)
    : ASRStreamingSessionImpl{static_cast<size_t>(streaming_config.chunk_size_sec *
                                                    pipeline->m_feature_extractor.sampling_rate)},
      m_pipeline{pipeline},
      m_streaming_config{streaming_config},
      m_generation_config{generation_config},
      m_chunk_size_samples{static_cast<size_t>(streaming_config.chunk_size_sec *
                                               pipeline->m_feature_extractor.sampling_rate)} {
    // The first warmup_pass_num decode passes never commit (see trim_rollback()), so the pass right after them is the
    // first with a chance to commit that whole warmup span -- its audio must still be fully in the window when that
    // pass runs, otherwise part of it is evicted (by apply_sliding_window_drop(), which runs before this pass's own
    // decode) before ever being committed, permanently losing it. Eviction first becomes possible at chunk count
    // window_max_chunk_num + 1 (see apply_sliding_window_drop()), so window_max_chunk_num must be strictly
    // greater than warmup_pass_num -- equal would let eviction first hit exactly the pass that needs the full span.
    OPENVINO_ASSERT(streaming_config.window_max_chunk_num == 0 ||
                        streaming_config.window_max_chunk_num > streaming_config.warmup_pass_num,
                    "ASRStreamingConfig: window_max_chunk_num (",
                    streaming_config.window_max_chunk_num,
                    ") must be 0 (unbounded) or greater than warmup_pass_num (",
                    streaming_config.warmup_pass_num,
                    ") for Qwen3-ASR streaming, so warmup audio cannot be evicted before it is ever committed.");
}

std::string Qwen3ASRStreamingSessionImpl::trim_rollback(const std::string& raw) const {
    if (m_chunk_count < m_streaming_config.warmup_pass_num || raw.empty()) {
        return "";
    }

    const TokenizedInputs encoded = m_pipeline->m_tokenizer.encode(raw);
    const ov::Tensor& ids_tensor = encoded.input_ids;
    const size_t n_tokens = ids_tensor.get_shape()[1];
    const int64_t* data = ids_tensor.data<const int64_t>();

    // In auto-detect mode, `raw` is prefixed with a "language <Lang><asr_text>" header the model
    // generated itself (rather than a fixed part of the prompt template), so it's just as much a
    // target for rollback trimming as the real transcript that follows it. If rollback ever cuts
    // into the header, parse_asr_output() can no longer find "<asr_text>" and falls back to
    // returning the (now header-fragment-containing) text unstripped, leaking literal template text
    // into the committed transcript. Find the smallest token count whose decode still reproduces
    // the header in full, and never trim below it.
    size_t min_keep_tokens = 0;
    const size_t tag_pos = raw.find(ASR_TEXT_TAG);
    if (tag_pos != std::string::npos) {
        const size_t tag_end = tag_pos + ASR_TEXT_TAG.size();
        for (size_t keep = 1; keep <= n_tokens; ++keep) {
            const std::vector<int64_t> kept_ids(data, data + keep);
            const std::string decoded = m_pipeline->m_tokenizer.decode(kept_ids);
            if (decoded.size() >= tag_end && decoded.find(ASR_TEXT_TAG) != std::string::npos) {
                min_keep_tokens = keep;
                break;
            }
        }
        if (min_keep_tokens == 0) {
            // No token count reproduced the header intact (tokenizer re-encoding drift); refuse to
            // commit anything this pass rather than risk emitting a truncated header.
            return "";
        }
    }

    size_t rollback = m_streaming_config.context_rollback_token_num;

    // Increase rollback until the decoded prefix is free of replacement characters, but never trim
    // past min_keep_tokens (the end of the "<asr_text>" header, when present).
    while (true) {
        const size_t keep = (n_tokens > rollback) ? n_tokens - rollback : 0;
        if (keep == 0 || keep < min_keep_tokens) {
            return "";
        }
        const std::vector<int64_t> kept_ids(data, data + keep);
        const std::string trimmed = m_pipeline->m_tokenizer.decode(kept_ids);
        if (trimmed.find(REPLACEMENT_CHAR_UTF8) == std::string::npos) {
            return trimmed;
        }
        ++rollback;
        if (rollback >= n_tokens) {
            return "";
        }
    }
}

std::string Qwen3ASRStreamingSessionImpl::history_text() const {
    std::string text;
    for (const auto& rec : m_commit_history) {
        text += rec.text_delta;
    }
    return text;
}

std::string Qwen3ASRStreamingSessionImpl::bounded_prefix() const {
    const std::string text = history_text();
    if (text.empty()) {
        return "";
    }

    const bool language_forced =
        m_generation_config.language.has_value() && !m_generation_config.language.value().empty();
    if (!language_forced && !m_current_language.empty()) {
        // Auto-detect mode: build_text_prompt() has no other source for the leading language tag
        // (it only injects one itself when the language is forced), so reconstruct the same tag
        // the model generated on its own first pass.
        return "language " + m_current_language + "<asr_text>" + text;
    }
    return text;
}

void Qwen3ASRStreamingSessionImpl::decode_current_accum(ASRPerfMetrics& perf_metrics) {
    // Evict commit_history entries whose grounding audio no longer exists in m_audio_accum, tied
    // directly to how far the sliding window has actually rolled (m_total_dropped_samples) rather
    // than a fixed chunk-count margin.
    //
    // Chunk `i`'s own audio spans absolute samples [i * chunk_size, (i+1) * chunk_size) in the full
    // session stream (each successful decode pass consumes exactly one new chunk in steady state).
    // Once m_total_dropped_samples has advanced past that chunk's end, its audio is entirely gone
    // from the window, and the model can no longer be expected to reconcile a prefix built from it.
    //
    // window_max_chunk_num == 0 means the audio window is itself unbounded, so nothing is ever dropped
    // (m_total_dropped_samples stays 0) and nothing is evicted here either -- matches the audio
    // window's own semantics.
    while (!m_commit_history.empty() &&
           (m_commit_history.front().chunk_index + 1) * m_chunk_size_samples <= m_total_dropped_samples) {
        m_commit_history.pop_front();
    }

    // Captured before wrapping with the language tag: the exact tag-free text this pass's prefix
    // was built from, used below as the split point for this pass's own delta. Using this (rather
    // than the full historical m_current_committed_text) is what makes delta computation immune to
    // how aggressively m_commit_history has just been evicted above -- the model was only ever
    // asked to continue from prefix_text, so anything trim_rollback() finds stable beyond it is
    // genuinely new content, regardless of how much *earlier* history no longer appears in the prompt.
    const std::string prefix_text = history_text();
    const std::string prefix = bounded_prefix();

    const std::string raw_out =
        m_pipeline->infer_streaming_chunk(m_audio_accum, prefix, m_generation_config, perf_metrics);

    // Without a prefix, an auto-detect pass generates the "language X<asr_text>" header itself. If decoding stopped
    // inside it, the output has no <asr_text> and parse_asr_output() would take the header fragment for transcript
    // text, which would be committed and then fed back in the prefix. Reject the pass before any state changes.
    const bool language_forced =
        m_generation_config.language.has_value() && !m_generation_config.language.value().empty();
    const bool header_incomplete =
        !language_forced && prefix.empty() && !raw_out.empty() && raw_out.find("<asr_text>") == std::string::npos;
    OPENVINO_ASSERT(!header_incomplete,
                    "Qwen3-ASR streaming decode stopped before the language header was complete. Increase "
                    "max_new_tokens, or set the language to skip language detection.");

    // The tail the previous pass left uncommitted, before this pass replaces it below. Taken after the decode, which
    // can throw, so a failed pass leaves it untouched.
    const std::string previous_partial_text = m_current_partial_text;

    const std::string full_raw = prefix + raw_out;
    auto [language, text] = m_pipeline->parse_asr_output(full_raw, m_generation_config.language);
    strip_trailing_replacement_chars(text);
    m_current_language = std::move(language);
    const size_t this_chunk_index = m_chunk_count;
    const bool text_repeated = this_chunk_index > 0 && text == m_current_text;
    m_repeat_pass_count = text_repeated ? m_repeat_pass_count + 1 : 0;
    m_current_text = std::move(text);

    // candidate_full_text = tokens from THIS pass stable enough to survive into the next decode
    // pass, still including the (tag-free) prefix_text this pass started from -- trim_rollback()
    // only removes trailing tokens, so candidate_full_text always begins with prefix_text verbatim.
    // trim_rollback() gates on m_chunk_count (the number of passes completed before this one), so it
    // must run before the increment below -- incrementing first would make this pass's own warmup
    // check see itself as already completed, off by one.
    const std::string next_prefix_raw = trim_rollback(full_raw);
    ++m_chunk_count;
    std::string candidate_full_text;
    if (!next_prefix_raw.empty()) {
        auto [next_lang, next_text] = m_pipeline->parse_asr_output(next_prefix_raw, m_generation_config.language);
        candidate_full_text = std::move(next_text);
    }

    // This pass's own contribution, relative to the prefix it actually saw -- not a length
    // comparison against the historical total, which broke once eviction made m_commit_history's
    // reconstructed prefix diverge from the ever-growing m_current_committed_text (a shorter,
    // differently-worded candidate_full_text could still out-length the old total and silently
    // clobber it). Appending a prefix-relative delta is safe by construction: it can only grow.
    std::string delta;
    size_t committed_len_this_pass = prefix_text.size();
    if (candidate_full_text.size() > prefix_text.size()) {
        delta = candidate_full_text.substr(prefix_text.size());
        committed_len_this_pass = candidate_full_text.size();
    }

    // Local to this pass -- independent of m_current_committed_text's (unbounded) length, which
    // can legitimately outgrow m_current_text once older commit_history entries are evicted.
    const bool partial_follows_committed = m_current_text.size() >= committed_len_this_pass;
    m_current_partial_text = partial_follows_committed ? m_current_text.substr(committed_len_this_pass) : m_current_text;

    // The pass in which each byte of this pass's text beyond the committed prefix was first seen. The tail of the
    // previous pass continues this one unless the previous pass's output was fully replaced, which a prefix-free pass
    // over text that is already committed does, so there is nothing to continue then.
    const bool tail_continues_previous = !prefix_text.empty() || m_current_committed_text.empty();
    const std::string no_tail;
    const std::vector<size_t> no_first_seen;
    const std::vector<size_t> first_seen =
        assign_first_seen_passes(tail_continues_previous ? previous_partial_text : no_tail,
                                 tail_continues_previous ? m_partial_first_seen : no_first_seen,
                                 delta + m_current_partial_text,
                                 this_chunk_index);

    // Rollback counts unstable tokens from the end of each pass's output, so once the speech stops and no new
    // tokens follow, the tail would stay pending until its audio leaves the window and the pass over silence
    // replaces it. Decoded text that repeats unchanged across passes is stable, so its pending tail is committed.
    // Its words keep the pass in which they were first seen, which is not this one.
    if (m_repeat_pass_count >= REPEATED_PASS_NUM_TO_COMMIT_TAIL &&
        this_chunk_index >= m_streaming_config.warmup_pass_num && partial_follows_committed &&
        !m_current_partial_text.empty()) {
        delta += m_current_partial_text;
        m_current_partial_text.clear();
    }
    m_partial_first_seen.assign(first_seen.begin() + static_cast<std::ptrdiff_t>(delta.size()), first_seen.end());

    // A pass whose prefix is empty decodes its audio independently of the committed text, so a commit that follows
    // existing committed text needs a separator. The separator is added to the reported text only: the history, and
    // so the decoder's prefix, holds the text exactly as the model produced it.
    if (prefix_text.empty() && !m_current_committed_text.empty()) {
        m_join_pending = true;
    }
    std::string emitted = delta;
    if (!delta.empty()) {
        // One history entry per run of text that was first seen in the same pass.
        size_t run_begin = 0;
        for (size_t i = 1; i <= delta.size(); ++i) {
            if (i == delta.size() || first_seen[i] != first_seen[run_begin]) {
                m_commit_history.push_back({first_seen[run_begin], delta.substr(run_begin, i - run_begin)});
                run_begin = i;
            }
        }
        if (m_join_pending) {
            emitted = join_to_committed(m_current_committed_text, delta);
            m_join_pending = false;
        }
        m_current_committed_text += emitted;
    }
    m_current_new_committed_text = emitted;
}

ASRStreamingResult Qwen3ASRStreamingSessionImpl::process(const std::vector<float>& audio, bool is_last) {
    const auto start_time = std::chrono::steady_clock::now();
    ASRPerfMetrics perf_metrics;
    perf_metrics.raw_metrics.m_inference_durations = {{MicroSeconds(0.0f)}};

    m_current_new_committed_text.clear();
    if (!audio.empty()) {
        // decode_current_accum() calls into infer_streaming_chunk(), which can throw (e.g. a PA backend
        // rejecting a decode that races a concurrent exclusive generate() call). Snapshot every piece of
        // state this block mutates ahead of that call and restore it on failure, so a caller that retries
        // with the same audio (see ASRStreamingSessionImpl::read()) sees exactly the pre-pass state rather
        // than this audio being accounted for twice.
        std::vector<float> saved_audio_accum = m_audio_accum;
        const size_t saved_total_dropped_samples = m_total_dropped_samples;
        std::deque<CommitRecord> saved_commit_history = m_commit_history;
        std::string saved_current_text = m_current_text;
        const size_t saved_repeat_pass_count = m_repeat_pass_count;
        try {
            // m_audio_accum has been fully decoded by every previous pass, so its size before the merge is
            // exactly how much audio is safe to drop.
            const size_t already_inferred_samples = m_audio_accum.size();
            m_audio_accum.insert(m_audio_accum.end(), audio.begin(), audio.end());
            m_total_dropped_samples += apply_sliding_window_drop(m_audio_accum,
                                                                 already_inferred_samples,
                                                                 m_chunk_size_samples,
                                                                 m_streaming_config.window_max_chunk_num,
                                                                 m_streaming_config.window_rollback_chunk_num);
            decode_current_accum(perf_metrics);
        } catch (...) {
            m_audio_accum = std::move(saved_audio_accum);
            m_total_dropped_samples = saved_total_dropped_samples;
            m_commit_history = std::move(saved_commit_history);
            m_current_text = std::move(saved_current_text);
            m_repeat_pass_count = saved_repeat_pass_count;
            throw;
        }
    }

    if (is_last) {
        // The final result commits the remaining unstable tail.
        std::string tail = std::move(m_current_partial_text);
        m_current_partial_text.clear();
        if (m_join_pending) {
            tail = join_to_committed(m_current_committed_text, tail);
            m_join_pending = false;
        }
        m_current_committed_text += tail;
        m_current_new_committed_text += tail;
    }

    PerfMetrics::emplace_duration(perf_metrics.raw_metrics.generate_durations, start_time);
    perf_metrics.evaluate_statistics(start_time);
    return {m_current_language,
            m_current_committed_text,
            m_current_new_committed_text,
            m_current_partial_text,
            is_last,
            std::move(perf_metrics)};
}

}  // namespace ov::genai

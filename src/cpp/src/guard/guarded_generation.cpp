// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <future>
#include <map>
#include <set>

#include "guard/guard_backend.hpp"
#include "openvino/genai/text_streamer.hpp"
#include "utils.hpp"

namespace ov::genai {

/// Drives a guard model over one generation.
///
/// The session moderates the prompt, then the generated tokens, either token by token for a token classifier guard or
/// by re-reading the response so far for a generative guard. A guard model holds the conversation it is moderating,
/// so a session marks the guard busy until the generation is over.
class GuardSession {
public:
    GuardSession(const GenerationConfig& config, Tokenizer tokenizer, size_t batch_size)
        : m_backend(config.guard->m_backend),
          m_busy(*m_backend),
          m_config(config.guard_config),
          m_tokenizer(std::move(tokenizer)),
          m_blocking_labels(config.guard->resolve_blocking_labels(config.guard_config.blocking_labels)),
          m_num_return_sequences(config.num_return_sequences),
          m_streaming(batch_size == 1 && config.num_return_sequences == 1 &&
                      (config.is_greedy_decoding() || config.is_multinomial())),
          // An incremental scan reuses the KV cache of the guard model
          m_incremental(m_streaming && m_backend->is_incremental()),
          // A generative guard re-reads the whole response, so it only checks once at the end unless the caller
          // explicitly asks for intermediate checks
          m_chunk_size(m_config.chunk_size.value_or(m_backend->is_token_level() ? 1 : 0)) {
        m_config.validate();
        // The PA backend prepends echoed prompt ids to the results, which would be moderated as response tokens.
        OPENVINO_ASSERT(!config.echo, "Guarded generation requires echo=false, but got echo=true.");
        if (m_backend->is_token_level()) {
            m_backend->validate_target(m_tokenizer);
        }
    }

    bool is_streaming() const {
        return m_streaming;
    }

    void set_prompts(const std::vector<ChatHistory>& conversations) {
        if (m_backend->is_token_level()) {
            for (const auto& conversation : conversations) {
                m_prompt_ids.push_back(m_backend->encode_conversation(conversation, GuardScope::PROMPT));
            }
        } else {
            m_prompt_conversations = conversations;
        }
    }

    void set_prompts(const ov::Tensor& input_ids, const ov::Tensor& attention_mask) {
        OPENVINO_ASSERT(!attention_mask || attention_mask.get_shape() == input_ids.get_shape(),
                        "attention_mask must have shape ",
                        input_ids.get_shape(),
                        ", but got ",
                        attention_mask.get_shape());
        const size_t batch_size = input_ids.get_shape().at(0);
        const size_t length = input_ids.get_shape().at(1);
        for (size_t row = 0; row < batch_size; ++row) {
            std::vector<int64_t> ids;
            for (size_t i = 0; i < length; ++i) {
                // Generated tokens are always attended to, so only the prompt can contain padding.
                if (!attention_mask || attention_mask.data<int64_t>()[row * length + i] != 0) {
                    ids.push_back(input_ids.data<int64_t>()[row * length + i]);
                }
            }
            if (m_backend->is_token_level()) {
                m_prompt_ids.push_back(std::move(ids));
            } else {
                const std::string text = m_tokenizer.decode(ids, ov::genai::skip_special_tokens(true));
                m_prompt_conversations.push_back(ChatHistory({{{"role", "user"}, {"content", text}}}));
            }
        }
    }

    /// Resets the guard model and starts moderating the prompt.
    void start() {
        m_backend->reset();
        if (m_streaming) {
            m_responses.assign(1, {});
            m_consumed.assign(1, 0);
        }
        switch (m_config.prompt_mode) {
        case GuardPromptMode::OFF:
            if (m_incremental) {
                // The prompt still has to go through the guard model to prime KV cache, but verdicts are discarded
                moderate_prompt();
            }
            break;
        case GuardPromptMode::SYNC:
            collect(moderate_prompt());
            raise_on_violation();
            break;
        case GuardPromptMode::ASYNC:
            m_prompt_future = std::async(std::launch::async, [this] {
                return moderate_prompt();
            });
            break;
        }
    }

    /// Moderates a newly generated token of a streamed generation. Returns whether generation has to stop.
    StreamingStatus write(int64_t token) {
        m_responses[0].push_back(token);
        await_prompt();
        if (!is_stopping() && m_chunk_size > 0 && m_responses[0].size() - m_consumed[0] >= m_chunk_size) {
            flush();
        }
        return is_stopping() ? StreamingStatus::STOP : StreamingStatus::RUNNING;
    }

    /// Replaces the responses with the final ones; tokens already moderated keep their verdicts.
    void set_responses(const std::vector<std::vector<int64_t>>& responses) {
        m_responses = responses;
        m_consumed.resize(responses.size(), 0);
    }

    /// Moderates every token generated so far that has not been moderated yet.
    void flush() {
        await_prompt();
        if (m_config.on_violation == GuardViolationAction::RAISE && has_violation()) {
            return;
        }
        for (size_t result = 0; result < m_responses.size(); ++result) {
            if (m_responses[result].size() > m_consumed[result]) {
                moderate_response(result);
            }
        }
    }

    /// Moderates the tail of a finished generation and enforces GuardViolationAction::RAISE.
    void finish() {
        flush();
        raise_on_violation();
    }

    const std::vector<int64_t>& get_response(size_t result) const {
        return m_responses.at(result);
    }

    /// Number of response tokens of result moderated so far without a violation, or all of the moderated ones with
    /// GuardViolationAction::CONTINUE, which only records violations.
    size_t get_cleared_tokens(size_t result) const {
        if (m_config.on_violation == GuardViolationAction::CONTINUE) {
            return m_consumed.at(result);
        }
        if (m_flagged_prompts.count(result / m_num_return_sequences)) {
            return 0;
        }
        const auto it = m_cleared_by_result.find(result);
        return it != m_cleared_by_result.end() ? it->second : m_consumed.at(result);
    }

    /// Number of response tokens of result to keep, or std::nullopt if it is kept as is.
    std::optional<size_t> get_redacted_length(size_t result) const {
        const bool flagged =
            m_flagged_prompts.count(result / m_num_return_sequences) || m_cleared_by_result.count(result);
        if (m_config.on_violation != GuardViolationAction::STOP || !flagged) {
            return std::nullopt;
        }
        return get_cleared_tokens(result);
    }

    const GuardReport& get_report() const {
        return m_report;
    }

    bool emits_before_check() const {
        return m_config.emit_before_check;
    }

    // A streamed generation is stopped at its first violation unless the violation action is CONTINUE.
    bool is_stopping() const {
        return m_config.on_violation != GuardViolationAction::CONTINUE && has_violation();
    }

private:
    // Same as m_report.flagged(), without scanning every verdict for each generated token.
    bool has_violation() const {
        return !m_flagged_prompts.empty() || !m_cleared_by_result.empty();
    }

    std::vector<GuardVerdict> moderate_prompt() {
        if (!m_backend->is_token_level()) {
            return m_backend->moderate_conversations(m_prompt_conversations, GuardScope::PROMPT, m_blocking_labels);
        }
        std::vector<GuardVerdict> verdicts;
        for (size_t row = 0; row < m_prompt_ids.size(); ++row) {
            if (!m_incremental) {
                m_backend->reset();
            }
            // The prompt is summarised by the verdict of its last token
            verdicts.push_back(moderate_tokens(m_prompt_ids[row], GuardScope::PROMPT, 0).back());
            verdicts.back().batch_index = row;
        }
        return verdicts;
    }

    void moderate_response(size_t result) {
        const size_t row = result / m_num_return_sequences;
        const std::vector<int64_t>& response = m_responses[result];
        const size_t consumed = m_consumed[result];
        std::vector<GuardVerdict> verdicts;
        if (!m_backend->is_token_level()) {
            ChatHistory conversation = m_prompt_conversations.at(row);
            conversation.push_back({{"role", "assistant"},
                                    {"content", m_tokenizer.decode(response, ov::genai::skip_special_tokens(true))}});
            verdicts = m_backend->moderate_conversations({conversation}, GuardScope::RESPONSE, m_blocking_labels);
        } else if (m_incremental) {
            verdicts = moderate_tokens({response.begin() + consumed, response.end()}, GuardScope::RESPONSE, consumed);
        } else {
            // Replay the whole sequence, KV cache left from the previous chunk has to be dropped
            m_backend->reset();
            const std::vector<int64_t>& prompt = m_prompt_ids.at(row);
            std::vector<int64_t> sequence = prompt;
            sequence.insert(sequence.end(), response.begin(), response.end());
            const std::vector<GuardVerdict> all = moderate_tokens(sequence, GuardScope::RESPONSE, 0);
            // A full re-scan returns verdicts for the prompt as well, keep only the new tokens.
            verdicts.assign(all.begin() + prompt.size() + consumed, all.end());
            for (auto& verdict : verdicts) {
                verdict.token_index = *verdict.token_index - prompt.size();
            }
        }
        for (auto& verdict : verdicts) {
            verdict.batch_index = result;
        }
        m_consumed[result] = response.size();
        collect(verdicts);
    }

    std::vector<GuardVerdict> moderate_tokens(std::vector<int64_t> token_ids, GuardScope scope, size_t token_offset) {
        const ov::Tensor ids(ov::element::i64, {1, token_ids.size()}, token_ids.data());
        return m_backend->moderate_token_ids(ids, scope, m_blocking_labels, std::nullopt, token_offset).at(0);
    }

    void await_prompt() {
        if (m_prompt_future.valid()) {
            collect(m_prompt_future.get());
        }
    }

    void collect(const std::vector<GuardVerdict>& verdicts) {
        for (const auto& verdict : verdicts) {
            m_report.verdicts.push_back(verdict);
            if (m_config.on_verdict) {
                m_config.on_verdict(verdict);
            }
            if (!verdict.flagged) {
                continue;
            }
            if (verdict.scope == GuardScope::PROMPT) {
                m_flagged_prompts.insert(verdict.batch_index);
            } else if (!m_cleared_by_result.count(verdict.batch_index)) {
                // Only the tokens preceding the first violation of a sequence are clean.
                m_cleared_by_result[verdict.batch_index] = verdict.token_index.value_or(0);
            }
        }
    }

    void raise_on_violation() const {
        if (m_config.on_violation == GuardViolationAction::RAISE && has_violation()) {
            throw GuardViolationError(m_report);
        }
    }

    std::shared_ptr<GuardBackend> m_backend;
    GuardBackend::Busy m_busy;
    GuardConfig m_config;
    Tokenizer m_tokenizer;
    std::vector<std::string> m_blocking_labels;
    size_t m_num_return_sequences;
    bool m_streaming;
    bool m_incremental;
    size_t m_chunk_size;

    std::vector<ChatHistory> m_prompt_conversations;
    std::vector<std::vector<int64_t>> m_prompt_ids;
    std::vector<std::vector<int64_t>> m_responses;
    std::vector<size_t> m_consumed;
    std::set<size_t> m_flagged_prompts;
    // Number of clean response tokens of every result that has been flagged.
    std::map<size_t, size_t> m_cleared_by_result;
    std::future<std::vector<GuardVerdict>> m_prompt_future;
    GuardReport m_report;
};

namespace {

/// Feeds generated tokens to a GuardSession and stops generation on a violation.
///
/// With GuardConfig::emit_before_check set to false, tokens reach the wrapped streamer only once the guard model has
/// cleared them, with a delay of one moderated chunk, and flagged tokens are never forwarded unless the violation
/// action is CONTINUE.
class GuardedStreamer : public StreamerBase {
public:
    GuardedStreamer(GuardSession& session, std::shared_ptr<StreamerBase> streamer)
        : m_session(session),
          m_streamer(std::move(streamer)) {}

    StreamingStatus write(int64_t token) override {
        // A SYNC prompt check can block the generation before its first token.
        if (m_streamer && m_session.emits_before_check() && !m_session.is_stopping() &&
            m_status == StreamingStatus::RUNNING) {
            m_status = m_streamer->write(token);
            ++m_emitted;
        }
        const StreamingStatus guard_status = m_session.write(token);
        if (!m_session.emits_before_check()) {
            release();
        }
        return m_status != StreamingStatus::RUNNING ? m_status : guard_status;
    }

    void end() override {
        // The last chunk is still unmoderated at this point.
        m_session.flush();
        if (!m_session.emits_before_check()) {
            release();
        }
        if (m_streamer) {
            m_streamer->end();
        }
    }

    bool stopped_by_streamer() const {
        return m_status != StreamingStatus::RUNNING;
    }

    /// Tokens the wrapped streamer has received.
    std::vector<int64_t> get_emitted() const {
        const std::vector<int64_t>& response = m_session.get_response(0);
        return {response.begin(), response.begin() + m_emitted};
    }

private:
    // Forwards the cleared tokens, unless the wrapped streamer has already stopped or cancelled generation.
    void release() {
        const std::vector<int64_t>& response = m_session.get_response(0);
        const size_t cleared = std::min(m_session.get_cleared_tokens(0), response.size());
        while (m_streamer && m_emitted < cleared && m_status == StreamingStatus::RUNNING) {
            m_status = m_streamer->write(response[m_emitted++]);
        }
    }

    GuardSession& m_session;
    std::shared_ptr<StreamerBase> m_streamer;
    size_t m_emitted = 0;
    StreamingStatus m_status = StreamingStatus::RUNNING;
};

std::vector<std::vector<int64_t>> get_responses(const EncodedResults& results, Tokenizer&) {
    return results.tokens;
}

std::vector<std::vector<int64_t>> get_responses(const DecodedResults& results, Tokenizer& tokenizer) {
    std::vector<std::vector<int64_t>> responses;
    for (const auto& text : results.texts) {
        const ov::Tensor ids = tokenizer.encode(text, ov::genai::add_special_tokens(false)).input_ids;
        responses.emplace_back(ids.data<int64_t>(), ids.data<int64_t>() + ids.get_size());
    }
    return responses;
}

void redact(EncodedResults& results, size_t result, const std::vector<int64_t>&, size_t length, Tokenizer&) {
    results.tokens[result].resize(std::min(length, results.tokens[result].size()));
    // Per-token results are empty unless requested.
    if (result < results.top_logprobs.size()) {
        results.top_logprobs[result].resize(std::min(length, results.top_logprobs[result].size()));
    }
    if (result < results.token_id_logprobs.size()) {
        results.token_id_logprobs[result].resize(std::min(length, results.token_id_logprobs[result].size()));
    }
}

void redact(DecodedResults& results,
            size_t result,
            const std::vector<int64_t>& response,
            size_t length,
            Tokenizer& tokenizer) {
    if (length < response.size()) {
        results.texts[result] = tokenizer.decode(std::vector<int64_t>(response.begin(), response.begin() + length),
                                                 ov::genai::skip_special_tokens(true));
    }
}

template <typename Results>
Results run_guarded(GuardSession& session,
                    const GenerationConfig& config,
                    const StreamerVariant& streamer,
                    Tokenizer& tokenizer,
                    const GuardedGenerate<Results>& generate) {
    GenerationConfig unguarded_config = config;
    unguarded_config.guard = nullptr;

    session.start();
    Results results;
    if (session.is_streaming()) {
        auto guarded_streamer = std::make_shared<GuardedStreamer>(session, utils::create_streamer(streamer, tokenizer));
        results = generate(unguarded_config, std::shared_ptr<StreamerBase>(guarded_streamer));
        // The PA backend can generate a few tokens after its streamer stopped it; they never reached the guard.
        if (guarded_streamer->stopped_by_streamer()) {
            // Only what the caller's streamer accepted is returned.
            const std::vector<int64_t> emitted = guarded_streamer->get_emitted();
            if constexpr (std::is_same_v<Results, EncodedResults>) {
                redact(results, 0, emitted, emitted.size(), tokenizer);
            } else {
                results.texts[0] = tokenizer.decode(emitted, ov::genai::skip_special_tokens(true));
            }
            session.set_responses({emitted});
        } else if constexpr (std::is_same_v<Results, EncodedResults>) {
            session.set_responses(results.tokens);
        }
    } else {
        results = generate(unguarded_config, streamer);
        session.set_responses(get_responses(results, tokenizer));
    }
    session.finish();

    for (size_t result = 0; result < results.scores.size(); ++result) {
        if (const auto length = session.get_redacted_length(result)) {
            redact(results, result, session.get_response(result), *length, tokenizer);
            // A parser streamer has parsed the removed tokens too; clear it so results.parsed does not carry them.
            if (const auto* user_streamer = std::get_if<std::shared_ptr<StreamerBase>>(&streamer)) {
                if (const auto parser_streamer = std::dynamic_pointer_cast<TextParserStreamer>(*user_streamer)) {
                    parser_streamer->reset();
                }
            }
        }
    }
    results.guard = session.get_report();
    return results;
}

}  // namespace

DecodedResults generate_with_guard(const StringInputs& inputs,
                                   const GenerationConfig& config,
                                   const StreamerVariant& streamer,
                                   Tokenizer tokenizer,
                                   const GuardedGenerate<DecodedResults>& generate) {
    std::vector<ChatHistory> conversations;
    for (const auto& prompt : std::holds_alternative<std::string>(inputs)
                                  ? std::vector<std::string>{std::get<std::string>(inputs)}
                                  : std::get<std::vector<std::string>>(inputs)) {
        conversations.push_back(ChatHistory({{{"role", "user"}, {"content", prompt}}}));
    }
    GuardSession session(config, tokenizer, conversations.size());
    session.set_prompts(conversations);
    return run_guarded(session, config, streamer, tokenizer, generate);
}

DecodedResults generate_with_guard(const ChatHistory& history,
                                   const GenerationConfig& config,
                                   const StreamerVariant& streamer,
                                   Tokenizer tokenizer,
                                   const GuardedGenerate<DecodedResults>& generate) {
    GuardSession session(config, tokenizer, 1);
    session.set_prompts({history});
    return run_guarded(session, config, streamer, tokenizer, generate);
}

EncodedResults generate_with_guard(const EncodedInputs& inputs,
                                   const GenerationConfig& config,
                                   const StreamerVariant& streamer,
                                   Tokenizer tokenizer,
                                   const GuardedGenerate<EncodedResults>& generate) {
    const auto [input_ids, attention_mask] = std::holds_alternative<ov::Tensor>(inputs)
                                                 ? std::make_pair(std::get<ov::Tensor>(inputs), ov::Tensor{})
                                                 : std::make_pair(std::get<TokenizedInputs>(inputs).input_ids,
                                                                  std::get<TokenizedInputs>(inputs).attention_mask);
    GuardSession session(config, tokenizer, input_ids.get_shape().at(0));
    session.set_prompts(input_ids, attention_mask);
    return run_guarded(session, config, streamer, tokenizer, generate);
}

}  // namespace ov::genai

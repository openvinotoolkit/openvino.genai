// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "openvino/genai/text_streamer.hpp"

#include <utility>

namespace {
bool is_incomplete(std::string& text) {
    // MSVC with /utf-8 fails to compile � directly with newline in string literal error.
    constexpr char replacement[] = "\xef\xbf\xbd";
    return text.size() >= 3 && text.compare(text.size() - 3, 3, replacement) == 0;
}

constexpr size_t delay_n_tokens = 3;

}  // namespace

namespace ov {
namespace genai {

class TextParserStreamer::TextParserStreamerImpl {
public:
    TextParserStreamerImpl(TextParserStreamer& streamer, std::vector<std::shared_ptr<IncrementalParser>>&& parsers)
        : m_streamer{streamer}, m_parsers{std::move(parsers)} {
        m_parsed_message["content"] = "";
    }

    std::vector<int64_t> take_tokens(size_t last) {
        const auto begin = m_streamer.m_tokens_cache.begin();
        std::vector<int64_t> tokens(begin + m_first_unprinted, begin + last);
        m_first_unprinted = last;
        return tokens;
    }

    CallbackTypeVariant operator()(std::string text) {
        const auto& lengths = m_streamer.m_decoded_lengths;
        // A subclass may also invoke the text callback without a decoded token prefix.
        if (lengths.size() < delay_n_tokens) {
            return parse(std::move(text), std::vector<int64_t>{});
        }
        size_t last = lengths.size() - delay_n_tokens + 1;
        // Keep already decoded zero-width tokens with the text they follow.
        while (last < lengths.size() && lengths[last] == lengths[last - 1]) {
            ++last;
        }
        return parse(std::move(text), take_tokens(last));
    }

    CallbackTypeVariant parse(std::string delta_text, const std::optional<std::vector<int64_t>>& delta_tokens);

    TextParserStreamer& m_streamer;
    std::vector<std::shared_ptr<IncrementalParser>> m_parsers;
    JsonContainer m_parsed_message;
    size_t m_first_unprinted = 0;
};

TextStreamer::TextStreamer(const Tokenizer& tokenizer,
                           std::function<ov::genai::CallbackTypeVariant(std::string)> callback,
                           const ov::AnyMap& detokenization_params) {
    m_tokenizer = tokenizer;
    m_subword_callback = std::move(callback);
    m_additional_detokenization_params = detokenization_params;
}

StreamingStatus TextStreamer::write(int64_t token) {
    m_tokens_cache.push_back(token);
    std::string text = m_tokenizer.decode(m_tokens_cache, m_additional_detokenization_params);
    m_decoded_lengths.push_back(text.length());

    if (!text.empty() && '\n' == text.back() && text.size() > m_printed_len) {
        return flush(text);
    }

    if (is_incomplete(text)) {
        m_decoded_lengths[m_decoded_lengths.size() - 1] = -1;
        // Don't print incomplete text
        return StreamingStatus::RUNNING;
    }

    // In some cases adding the next token can shorten the text,
    // e.g. when apostrophe removing regex had worked after adding new tokens.
    // Printing several last tokens is delayed.
    if (m_decoded_lengths.size() < delay_n_tokens) {
        return StreamingStatus::RUNNING;
    }

    compute_decoded_length_for_position(m_decoded_lengths.size() - delay_n_tokens);

    const int64_t print_until = m_decoded_lengths[m_decoded_lengths.size() - delay_n_tokens];
    if (print_until < 0 || static_cast<size_t>(print_until) <= m_printed_len ||
        static_cast<size_t>(print_until) > text.size()) {
        return StreamingStatus::RUNNING;
    }

    const size_t start = m_printed_len;
    m_printed_len = static_cast<size_t>(print_until);
    return run_callback_if_needed(text.substr(start, m_printed_len - start));
}

void TextStreamer::compute_decoded_length_for_position(size_t cache_position) {
    // decode was performed for this position, skippping
    if (m_decoded_lengths[cache_position] != -2) {
        return;
    }

    auto cache_for_position = std::vector(m_tokens_cache.begin(), m_tokens_cache.begin() + cache_position + 1);
    std::string text_for_position = m_tokenizer.decode(cache_for_position, m_additional_detokenization_params);

    if (is_incomplete(text_for_position)) {
        m_decoded_lengths[cache_position] = -1;
    } else {
        m_decoded_lengths[cache_position] = text_for_position.size();
    }
};

StreamingStatus TextStreamer::write(const std::vector<int64_t>& tokens) {
    if (tokens.empty()) {
        return StreamingStatus::RUNNING;
    }

    if (tokens.size() > 1) {
        m_tokens_cache.insert(m_tokens_cache.end(), tokens.begin(), tokens.end() - 1);
        // -2 means no decode was done for this token position
        m_decoded_lengths.resize(m_decoded_lengths.size() + tokens.size() - 1, -2);
    }

    return ov::genai::TextStreamer::write(tokens.back());
}

StreamingStatus TextStreamer::set_streaming_status(CallbackTypeVariant callback_status) {
    if (auto res = std::get_if<StreamingStatus>(&callback_status))
        return *res;
    else
        return std::get<bool>(callback_status) ? StreamingStatus::STOP : StreamingStatus::RUNNING;
}

StreamingStatus TextStreamer::run_callback_if_needed(const std::string& text) {
    if (text.empty()) {
        return StreamingStatus::RUNNING;
    } else {
        return set_streaming_status(m_subword_callback(text));
    }
}

StreamingStatus TextStreamer::flush(const std::string& text) {
    std::string tail = text.size() > m_printed_len ? text.substr(m_printed_len) : std::string{};
    // Save the unreported IDs before resetting the cache, even if they decode to no text.
    using ParserCallback = std::reference_wrapper<TextParserStreamer::TextParserStreamerImpl>;
    auto* parser = m_subword_callback.target<ParserCallback>();
    auto tokens = parser ? parser->get().take_tokens(m_tokens_cache.size()) : std::vector<int64_t>{};
    m_decoded_lengths.clear();
    m_tokens_cache.clear();
    m_printed_len = 0;

    if (!parser) {
        return run_callback_if_needed(tail);
    }
    // Any tokens retained as decoding context have already been reported.
    parser->get().m_first_unprinted = m_tokens_cache.size();
    if (tokens.empty()) {
        return StreamingStatus::RUNNING;
    }
    return set_streaming_status(parser->get().parse(std::move(tail), std::move(tokens)));
}

void TextStreamer::end() {
    flush(m_tokenizer.decode(m_tokens_cache, m_additional_detokenization_params));
}

StreamerBase::~StreamerBase() = default;

TextParserStreamer::TextParserStreamer(const Tokenizer& tokenizer, std::vector<std::shared_ptr<IncrementalParser>> parsers)
    : TextStreamer(tokenizer, {}), m_pimpl{std::make_unique<TextParserStreamerImpl>(*this, std::move(parsers))} {
    m_subword_callback = std::ref(*m_pimpl);
}

CallbackTypeVariant TextParserStreamer::write(std::string delta_text) {
    return m_pimpl->parse(std::move(delta_text), std::vector<int64_t>{});
}

CallbackTypeVariant TextParserStreamer::TextParserStreamerImpl::parse(
    std::string delta_text,
    const std::optional<std::vector<int64_t>>& delta_tokens) {
    // Every time we start to cycle through iterative parsers we create a new delta_message.
    // Parsers should neither delete fields nor rewrite existing non-string data; they may only add fields
    // to delta_message or set string fields whose values will be concatenated with the accumulated message.
    StreamingStatus parser_last_status = StreamingStatus::RUNNING;

    JsonContainer delta_message;
    // Iterate over all parsers and apply them to the message
    for (auto& parser : m_parsers) {
        delta_text = parser->parse(delta_message, delta_text, delta_tokens);
        parser_last_status = parser->get_status();
        // If there is any stop status from parser we will stop streaming and this signal
        // has priority over streaming status from write method of TextStreamer.
        if (parser_last_status != StreamingStatus::RUNNING) {
            // Reset parser status to RUNNING should be done in reset() method implementation.
            break;
        }
        // Message can be modified inside parser, if parser for example extracted tool calling from message content
    }
    delta_message["content"] = delta_text;
    
    m_parsed_message.concatenate(delta_message);
    auto stream_status = m_streamer.write(delta_message);
    if (parser_last_status != StreamingStatus::RUNNING) {
        // stopping statuses from parser have priority over status from write
        return parser_last_status;
    }
    return stream_status;
}

JsonContainer TextParserStreamer::get_parsed_message() const {
    return m_pimpl->m_parsed_message;
}

void TextParserStreamer::reset() {
    m_tokens_cache.clear();
    m_decoded_lengths.clear();
    m_printed_len = 0;
    m_pimpl->m_first_unprinted = 0;
    m_pimpl->m_parsed_message = JsonContainer();
    m_pimpl->m_parsed_message["content"] = "";
    for (auto& parser : m_pimpl->m_parsers) {
        parser->reset();
    }
}

TextParserStreamer::~TextParserStreamer() = default;

}  // namespace genai
}  // namespace ov

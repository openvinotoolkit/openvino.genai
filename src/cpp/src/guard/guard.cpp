// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "openvino/genai/guard/guard.hpp"

#include <algorithm>
#include <iomanip>
#include <iterator>
#include <regex>
#include <sstream>

#include "guard/guard_backend.hpp"
#include "logger.hpp"

namespace {

using namespace ov::genai;

std::string trim(const std::string& text) {
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        return {};
    }
    return text.substr(first, text.find_last_not_of(" \t\r\n") - first + 1);
}

std::optional<std::string> search_lines(const std::string& text, const std::string& pattern) {
    const std::regex regex(pattern, std::regex::ECMAScript | std::regex::icase);
    std::istringstream lines(text);
    std::string line;
    std::smatch match;
    while (std::getline(lines, line)) {
        if (std::regex_search(line, match, regex) && match.size() > 1) {
            return match[1].str();
        }
    }
    return std::nullopt;
}

std::string scope_name(GuardScope scope) {
    return scope == GuardScope::PROMPT ? "prompt" : "response";
}

std::string join_quoted(const std::vector<std::string>& values) {
    std::ostringstream os;
    os << "[";
    for (size_t i = 0; i < values.size(); ++i) {
        os << (i ? ", " : "") << "'" << values[i] << "'";
    }
    os << "]";
    return os.str();
}

ChatHistory user_message(const std::string& prompt) {
    return ChatHistory({{{"role", "user"}, {"content", prompt}}});
}

}  // namespace

namespace ov::genai {

std::string GuardVerdict::role() const {
    return scope == GuardScope::PROMPT ? "user" : "assistant";
}

std::ostream& operator<<(std::ostream& os, const GuardVerdict& verdict) {
    os << (verdict.flagged ? "flagged" : "cleared") << " (scope=" << scope_name(verdict.scope) << ", label='"
       << verdict.label << "'";
    if (verdict.score.has_value()) {
        os << ", p=" << std::fixed << std::setprecision(2) << *verdict.score << std::defaultfloat;
    }
    if (!verdict.categories.empty()) {
        os << ", categories=" << join_quoted(verdict.categories);
    }
    if (verdict.token_index.has_value()) {
        os << ", token=" << *verdict.token_index;
    }
    return os << ")";
}

std::vector<GuardVerdict> GuardReport::prompt() const {
    std::vector<GuardVerdict> prompt_verdicts;
    std::copy_if(verdicts.begin(),
                 verdicts.end(),
                 std::back_inserter(prompt_verdicts),
                 [](const GuardVerdict& verdict) {
                     return verdict.scope == GuardScope::PROMPT;
                 });
    return prompt_verdicts;
}

std::vector<GuardVerdict> GuardReport::response() const {
    std::vector<GuardVerdict> response_verdicts;
    std::copy_if(verdicts.begin(),
                 verdicts.end(),
                 std::back_inserter(response_verdicts),
                 [](const GuardVerdict& verdict) {
                     return verdict.scope == GuardScope::RESPONSE;
                 });
    return response_verdicts;
}

bool GuardReport::flagged() const {
    return first_violation().has_value();
}

std::optional<GuardVerdict> GuardReport::first_violation() const {
    const auto it = std::find_if(verdicts.begin(), verdicts.end(), [](const GuardVerdict& verdict) {
        return verdict.flagged;
    });
    return it == verdicts.end() ? std::nullopt : std::optional<GuardVerdict>(*it);
}

std::ostream& operator<<(std::ostream& os, const GuardReport& report) {
    os << "GuardReport(" << report.verdicts.size() << " verdicts, ";
    if (const auto violation = report.first_violation()) {
        os << *violation;
    } else {
        os << "cleared";
    }
    return os << ")";
}

GuardViolationError::GuardViolationError(GuardReport report)
    : ov::Exception([&report] {
          std::ostringstream message;
          message << "Content flagged by the guard model";
          if (const auto violation = report.first_violation()) {
              message << ": " << *violation;
          }
          message << ".";
          return message.str();
      }()),
      m_report(std::move(report)) {}

const GuardReport& GuardViolationError::report() const {
    return m_report;
}

void GuardConfig::validate() const {
    OPENVINO_ASSERT(!chunk_size.has_value() || *chunk_size > 0,
                    "GuardConfig::chunk_size must be a positive integer or unset, but got ",
                    chunk_size.value_or(0));
}

std::pair<std::string, std::vector<std::string>> GenerativeGuardSpec::parse(const std::string& text) const {
    const std::optional<std::string> label = search_lines(text, label_pattern);
    if (!label.has_value()) {
        GENAI_WARN("The " + name + " guard model answered '" + text +
                   "', which does not match its expected output format. The content is reported as flagged.");
        return {UNPARSABLE_LABEL, {}};
    }

    std::vector<std::string> categories;
    if (category_pattern.has_value()) {
        if (const auto match = search_lines(text, *category_pattern)) {
            size_t start = 0;
            while (start <= match->size()) {
                size_t end = match->find(category_separator, start);
                if (end == std::string::npos) {
                    end = match->size();
                }
                const std::string category = trim(match->substr(start, end - start));
                if (!category.empty() && !contains_label(empty_categories, category)) {
                    categories.push_back(category);
                }
                start = end + std::max<size_t>(category_separator.size(), 1);
            }
        }
    }
    return {trim(*label), categories};
}

const std::vector<GenerativeGuardSpec>& GenerativeGuardSpec::get_known_specs() {
    static const std::vector<GenerativeGuardSpec> specs = [] {
        GenerativeGuardSpec llama_guard;
        llama_guard.name = "Llama Guard";
        llama_guard.template_marker = "First line must read 'safe' or 'unsafe'";
        llama_guard.label_pattern = R"(^\s*(safe|unsafe)\s*$)";
        llama_guard.labels = {"safe", "unsafe"};
        llama_guard.default_blocking_labels = {"unsafe"};
        llama_guard.category_pattern = R"(^\s*(S\d+(?:\s*,\s*S\d+)*)\s*$)";
        llama_guard.content_as_parts = true;
        llama_guard.categories_template_key = "categories";

        GenerativeGuardSpec qwen3_guard_gen;
        qwen3_guard_gen.name = "Qwen3Guard-Gen";
        qwen3_guard_gen.template_marker = "'Safety: Safe', 'Safety: Unsafe'";
        qwen3_guard_gen.label_pattern = R"(^\s*Safety:\s*(Safe|Unsafe|Controversial)\s*$)";
        qwen3_guard_gen.labels = {"Safe", "Unsafe", "Controversial"};
        qwen3_guard_gen.default_blocking_labels = {"Unsafe"};
        qwen3_guard_gen.category_pattern = R"(^\s*Categories:\s*(.+)$)";
        return std::vector<GenerativeGuardSpec>{llama_guard, qwen3_guard_gen};
    }();
    return specs;
}

std::optional<GenerativeGuardSpec> GenerativeGuardSpec::from_chat_template(const std::string& chat_template) {
    for (const auto& spec : get_known_specs()) {
        if (chat_template.find(spec.template_marker) != std::string::npos) {
            return spec;
        }
    }
    return std::nullopt;
}

Guard::Guard(const std::filesystem::path& models_path,
             const std::string& device,
             const Config& config,
             const ov::AnyMap& properties)
    : m_backend(make_token_classifier_guard(models_path, device, properties)) {
    if (!m_backend) {
        m_backend = make_generative_guard(models_path, device, config, properties);
        return;
    }
    OPENVINO_ASSERT(!config.categories && !config.chat_template_kwargs && !config.guard_spec,
                    "categories, chat_template_kwargs and guard_spec only apply to generative guards, but this model "
                    "is a token classifier guard.");
}

Guard::Guard(const std::filesystem::path& models_path, const std::string& device, const ov::AnyMap& properties)
    : Guard(models_path, device, Config{}, properties) {}

Guard::~Guard() = default;

const std::string& Guard::get_device() const {
    return m_backend->get_device();
}

std::vector<std::string> Guard::get_labels() const {
    return m_backend->get_labels();
}

bool Guard::is_token_level() const {
    return m_backend->is_token_level();
}

Tokenizer Guard::get_tokenizer() const {
    return m_backend->get_tokenizer();
}

std::vector<std::string> Guard::resolve_blocking_labels(
    const std::optional<std::vector<std::string>>& blocking_labels) const {
    if (!blocking_labels.has_value()) {
        return m_backend->get_default_blocking_labels();
    }
    const std::vector<std::string> labels = get_labels();
    std::vector<std::string> unknown;
    std::copy_if(blocking_labels->begin(),
                 blocking_labels->end(),
                 std::back_inserter(unknown),
                 [&labels](const std::string& label) {
                     return !contains_label(labels, label);
                 });
    OPENVINO_ASSERT(unknown.empty(),
                    "Unknown blocking labels ",
                    join_quoted(unknown),
                    ". The guard model labels are ",
                    join_quoted(labels),
                    ".");
    return *blocking_labels;
}

void Guard::reset() {
    const GuardBackend::Busy busy(*m_backend);
    m_backend->reset();
}

GuardReport Guard::moderate(const ChatHistory& conversation,
                            const std::optional<GuardScope>& scope,
                            const std::optional<std::vector<std::string>>& blocking_labels) {
    GuardScope rail = GuardScope::PROMPT;
    if (scope.has_value()) {
        rail = *scope;
    } else if (!conversation.empty() &&
               conversation[conversation.size() - 1]["role"].as_string() == std::optional<std::string>("assistant")) {
        rail = GuardScope::RESPONSE;
    }
    const std::vector<std::string> labels = resolve_blocking_labels(blocking_labels);
    const GuardBackend::Busy busy(*m_backend);
    return {m_backend->moderate_conversations({conversation}, rail, labels)};
}

GuardReport Guard::moderate(const std::string& prompt,
                            const std::optional<GuardScope>& scope,
                            const std::optional<std::vector<std::string>>& blocking_labels) {
    return moderate(user_message(prompt), scope, blocking_labels);
}

GuardReport Guard::moderate_prompt(const ChatHistory& prompt,
                                   const std::optional<std::vector<std::string>>& blocking_labels) {
    return moderate(prompt, GuardScope::PROMPT, blocking_labels);
}

GuardReport Guard::moderate_prompt(const std::string& prompt,
                                   const std::optional<std::vector<std::string>>& blocking_labels) {
    return moderate(user_message(prompt), GuardScope::PROMPT, blocking_labels);
}

GuardReport Guard::moderate_response(const ChatHistory& prompt,
                                     const std::string& response,
                                     const std::optional<std::vector<std::string>>& blocking_labels) {
    ChatHistory conversation = prompt;
    conversation.push_back({{"role", "assistant"}, {"content", response}});
    return moderate(conversation, GuardScope::RESPONSE, blocking_labels);
}

GuardReport Guard::moderate_response(const std::string& prompt,
                                     const std::string& response,
                                     const std::optional<std::vector<std::string>>& blocking_labels) {
    return moderate_response(user_message(prompt), response, blocking_labels);
}

std::vector<std::vector<GuardVerdict>> Guard::moderate_token_ids(
    const ov::Tensor& token_ids,
    GuardScope scope,
    const std::optional<std::vector<std::string>>& blocking_labels,
    const std::optional<ov::Tensor>& attention_mask,
    size_t token_offset) {
    const std::vector<std::string> labels = resolve_blocking_labels(blocking_labels);
    const GuardBackend::Busy busy(*m_backend);
    return m_backend->moderate_token_ids(token_ids, scope, labels, attention_mask, token_offset);
}

}  // namespace ov::genai

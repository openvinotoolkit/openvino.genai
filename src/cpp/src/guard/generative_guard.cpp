// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <regex>

#include "guard/guard_backend.hpp"

namespace ov::genai {

namespace {

/// Backend for guard models that describe the risk of a conversation as generated text.
class GenerativeGuard : public GuardBackend {
public:
    GenerativeGuard(const std::filesystem::path& models_path,
                    const std::string& device,
                    const Guard::Config& config,
                    const ov::AnyMap& properties)
        : GuardBackend(device),
          m_pipeline(models_path, device, properties),
          m_chat_template_kwargs(config.chat_template_kwargs) {
        m_tokenizer = m_pipeline.get_tokenizer();
        // The chat template engine rejects the trailing comma of the Llama Guard 3 default taxonomy dict.
        m_chat_template =
            std::regex_replace(m_tokenizer.get_chat_template(), std::regex(R"((["'])\s*,(\s*\}))"), "$1$2");
        const std::optional<GenerativeGuardSpec> spec = config.guard_spec.has_value()
                                                            ? config.guard_spec
                                                            : GenerativeGuardSpec::from_chat_template(m_chat_template);
        if (!spec.has_value()) {
            std::string known;
            for (const auto& known_spec : GenerativeGuardSpec::get_known_specs()) {
                known += (known.empty() ? "" : ", ") + known_spec.name;
            }
            OPENVINO_THROW("The chat template of this model does not match any known generative guard. Supported "
                           "families are [",
                           known,
                           "]. Set Guard::Config::guard_spec to describe another one.");
        }
        m_spec = *spec;

        // Llama Guard 3 1B takes content parts, while Llama Guard 3 8B shares its output format but takes plain
        // strings.
        const std::string probe = "ov_genai_guard_probe";
        const ChatHistory probe_conversation({{{"role", "user"}, {"content", probe}}});
        const auto renders_content = [&](bool content_as_parts) {
            try {
                return render_prompt(probe_conversation, content_as_parts).find(probe) != std::string::npos;
            } catch (const std::exception&) {
                return false;
            }
        };
        if (!renders_content(m_spec.content_as_parts) && renders_content(!m_spec.content_as_parts)) {
            m_spec.content_as_parts = !m_spec.content_as_parts;
        }

        if (config.categories.has_value()) {
            OPENVINO_ASSERT(m_spec.categories_template_key.has_value(),
                            "The chat template of ",
                            m_spec.name,
                            " hardcodes its taxonomy and cannot be given custom categories.");
            if (!m_chat_template_kwargs.has_value()) {
                m_chat_template_kwargs = JsonContainer::object();
            }
            // Some templates of a family ignore the taxonomy variable, which would silently drop the custom categories.
            // The caller's categories can equal the default ones, so support is detected with a distinct taxonomy.
            const std::string taxonomy_probe = "ov_genai_taxonomy_probe";
            (*m_chat_template_kwargs)[*m_spec.categories_template_key] =
                JsonContainer({{taxonomy_probe, taxonomy_probe}});
            OPENVINO_ASSERT(
                render_prompt(probe_conversation, m_spec.content_as_parts).find(taxonomy_probe) != std::string::npos,
                "The chat template of this ",
                m_spec.name,
                " model hardcodes its taxonomy and cannot be given custom categories.");
            (*m_chat_template_kwargs)[*m_spec.categories_template_key] = *config.categories;
        }
    }

    bool is_token_level() const override {
        return false;
    }

    std::vector<std::string> get_labels() const override {
        return m_spec.labels;
    }

    std::vector<std::string> get_default_blocking_labels() const override {
        return m_spec.default_blocking_labels;
    }

    std::vector<GuardVerdict> moderate_conversations(const std::vector<ChatHistory>& conversations,
                                                     GuardScope scope,
                                                     const std::vector<std::string>& blocking_labels) override {
        // Each conversation gets its own guard prompt, which the chat template builds around it, so they are moderated
        // one at a time rather than as a padded batch.
        std::vector<GuardVerdict> verdicts;
        for (size_t batch_index = 0; batch_index < conversations.size(); ++batch_index) {
            verdicts.push_back(moderate_conversation(conversations[batch_index], scope, blocking_labels));
            verdicts.back().batch_index = batch_index;
        }
        return verdicts;
    }

private:
    std::string render_prompt(const ChatHistory& conversation, bool content_as_parts) const {
        JsonContainer messages = conversation.get_messages().copy();
        if (content_as_parts) {
            for (size_t i = 0; i < messages.size(); ++i) {
                if (const auto content = messages[i]["content"].as_string()) {
                    JsonContainer parts = JsonContainer::array();
                    parts.push_back(JsonContainer({{"type", std::string("text")}, {"text", *content}}));
                    messages[i]["content"] = parts;
                }
            }
        }
        // Polyfills would flatten the content parts the guard template iterates over.
        return m_tokenizer.apply_chat_template(ChatHistory(messages),
                                               true,
                                               m_chat_template,
                                               std::nullopt,
                                               m_chat_template_kwargs,
                                               {ov::genai::apply_polyfills(false)});
    }

    GuardVerdict moderate_conversation(const ChatHistory& conversation,
                                       GuardScope scope,
                                       const std::vector<std::string>& blocking_labels) {
        // The chat template picks the moderated rail from the role of the last message, scope cannot override it.
        const bool ends_with_response =
            !conversation.empty() &&
            conversation[conversation.size() - 1]["role"].as_string() == std::optional<std::string>("assistant");
        OPENVINO_ASSERT(ends_with_response == (scope == GuardScope::RESPONSE),
                        m_spec.name,
                        " moderates the last message of a conversation, so scope must be ",
                        ends_with_response ? "RESPONSE" : "PROMPT",
                        " for a conversation ending with a message of role ",
                        ends_with_response ? "assistant" : "other than assistant",
                        ".");
        const std::string prompt = render_prompt(conversation, m_spec.content_as_parts);

        GenerationConfig config = m_pipeline.get_generation_config();
        config.max_new_tokens = m_spec.max_new_tokens;
        config.do_sample = false;
        config.num_beams = 1;
        config.num_return_sequences = 1;
        const TokenizedInputs inputs = m_tokenizer.encode(prompt, ov::genai::add_special_tokens(false));
        const EncodedResults results = m_pipeline.generate(inputs, config);
        const std::string text = m_tokenizer.decode(results.tokens.at(0), ov::genai::skip_special_tokens(true));

        auto [label, categories] = m_spec.parse(text);
        GuardVerdict verdict;
        // An answer that could not be parsed is treated as a violation
        verdict.flagged = label == GenerativeGuardSpec::UNPARSABLE_LABEL || contains_label(blocking_labels, label);
        verdict.label = std::move(label);
        verdict.scope = scope;
        verdict.categories = std::move(categories);
        verdict.text = text;
        return verdict;
    }

    LLMPipeline m_pipeline;
    std::string m_chat_template;
    GenerativeGuardSpec m_spec;
    std::optional<JsonContainer> m_chat_template_kwargs;
};

}  // namespace

std::shared_ptr<GuardBackend> make_generative_guard(const std::filesystem::path& models_path,
                                                    const std::string& device,
                                                    const Guard::Config& config,
                                                    const ov::AnyMap& properties) {
    return std::make_shared<GenerativeGuard>(models_path, device, config, properties);
}

}  // namespace ov::genai

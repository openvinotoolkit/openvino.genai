// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

#include "openvino/core/except.hpp"
#include "openvino/genai/chat_history.hpp"
#include "openvino/genai/json_container.hpp"
#include "openvino/genai/tokenizer.hpp"
#include "openvino/genai/visibility.hpp"
#include "openvino/runtime/properties.hpp"
#include "openvino/runtime/tensor.hpp"

namespace ov {
namespace genai {

/**
 * @brief Rail moderated by a guard model.
 */
enum class GuardScope {
    PROMPT = 0,    // Input rail: what is sent to a model, moderated as the user role.
    RESPONSE = 1,  // Output rail: what a model answered, moderated as the assistant role.
};

/**
 * @brief How the prompt is moderated during a guarded generation.
 */
enum class GuardPromptMode {
    ASYNC = 0,  // On a background thread, concurrently with the prefill of the guarded model.
    SYNC = 1,   // Before generation starts.
    OFF = 2,    // The input rail is skipped.
};

/**
 * @brief What a guarded generation does when the guard model flags content.
 */
enum class GuardViolationAction {
    STOP = 0,      // End every flagged sequence and remove its tokens from the first violation on.
    RAISE = 1,     // Throw GuardViolationError.
    CONTINUE = 2,  // Only record the verdicts.
};

/**
 * @brief A risk assessment produced by a guard model.
 *
 * Depending on the guard model, a verdict covers a single token, a single message or a whole conversation, but its
 * meaning is always the same: the risk of the content moderated so far.
 */
struct OPENVINO_GENAI_EXPORTS GuardVerdict {
    // Risk label chosen by the guard model, for example "Safe", "unsafe", or GenerativeGuardSpec::UNPARSABLE_LABEL
    // when a generative guard did not follow its own output format.
    std::string label;
    // Whether label is one of the blocking labels and therefore a policy violation.
    bool flagged = false;
    GuardScope scope = GuardScope::PROMPT;
    // Risk categories reported alongside label, using the taxonomy of the guard model.
    std::vector<std::string> categories;
    // Probability of label, when the guard model exposes one.
    std::optional<float> score;
    // Probabilities of categories, positionally aligned with them when available.
    std::vector<float> category_scores;
    // Index of the moderated sequence: the prompt index for the input rail, the result index for the output rail.
    size_t batch_index = 0;
    // Position of the moderated token in its sequence, for token-level guard models only.
    std::optional<size_t> token_index;
    // Raw output of a generative guard model.
    std::optional<std::string> text;

    /// @brief Conversation role the moderated content belongs to: "user" for the prompt, "assistant" for the response.
    std::string role() const;
};

OPENVINO_GENAI_EXPORTS std::ostream& operator<<(std::ostream& os, const GuardVerdict& verdict);

/**
 * @brief Verdicts accumulated by a guard model, in the order in which they were produced.
 */
struct OPENVINO_GENAI_EXPORTS GuardReport {
    // Every verdict, for both the input and the output rail.
    std::vector<GuardVerdict> verdicts;

    /// @brief Verdicts of the input rail.
    std::vector<GuardVerdict> prompt() const;
    /// @brief Verdicts of the output rail.
    std::vector<GuardVerdict> response() const;
    /// @brief Whether any verdict is a policy violation.
    bool flagged() const;
    /// @brief The earliest flagged verdict, or std::nullopt when the content was cleared.
    std::optional<GuardVerdict> first_violation() const;
};

OPENVINO_GENAI_EXPORTS std::ostream& operator<<(std::ostream& os, const GuardReport& report);

/**
 * @brief Thrown when a guard model flags content and GuardConfig::on_violation is GuardViolationAction::RAISE.
 */
class OPENVINO_GENAI_EXPORTS GuardViolationError : public ov::Exception {
public:
    explicit GuardViolationError(GuardReport report);

    const GuardReport& report() const;

private:
    GuardReport m_report;
};

/**
 * @brief Controls how a guard model moderates a generation.
 */
struct OPENVINO_GENAI_EXPORTS GuardConfig {
    /**
     * @brief Number of newly generated tokens buffered before they are sent to the guard model in a single pass.
     * Larger values lower the moderation overhead per generated token but delay detection by up to chunk_size - 1
     * tokens. If not set, the default of the guard model is used: every token for a token classifier, and the
     * completed response only for a generative guard, for which re-reading a partial response is a full extra
     * inference. Only applies to generations that can be streamed (batch size 1, greedy or multinomial decoding, one
     * return sequence); other generations moderate the completed responses.
     */
    std::optional<size_t> chunk_size;
    GuardPromptMode prompt_mode = GuardPromptMode::ASYNC;
    /**
     * @brief Risk labels that count as a violation, matched case-insensitively. If not set, the defaults of the guard
     * model are used, usually its unsafe label only.
     */
    std::optional<std::vector<std::string>> blocking_labels;
    GuardViolationAction on_violation = GuardViolationAction::STOP;
    /**
     * @brief Whether tokens are forwarded to the streamer before the guard model has cleared them. Set to false to
     * hold a chunk back until it is moderated, which prevents flagged text from ever reaching the streamer at the
     * cost of chunk_size tokens of latency.
     */
    bool emit_before_check = true;
    /**
     * @brief Called for every verdict as soon as it is produced. May be called from the thread running the streamer.
     */
    std::function<void(const GuardVerdict&)> on_verdict;

    /// @brief Checks that chunk_size is positive.
    /// @throws Exception if config is invalid.
    void validate() const;
};

/**
 * @brief Describes the prompt format and the output grammar of a generative guard model.
 *
 * A generative guard is prompted through its own chat template, which embeds the moderation task, the safety policy
 * and the expected answer format. This spec captures the little that cannot be read from the template: how to parse
 * the answer back, and the quirks of the template itself.
 *
 * Patterns are ECMAScript regular expressions matched case-insensitively against every line of the answer; the first
 * matching line wins.
 */
struct OPENVINO_GENAI_EXPORTS GenerativeGuardSpec {
    /// @brief Label reported when a generative guard returns text that does not follow its own output format.
    static constexpr const char* UNPARSABLE_LABEL = "Unparsable";

    // Identifier of the guard family, used in error messages.
    std::string name;
    // Substring of the chat template that identifies the family.
    std::string template_marker;
    // Pattern whose first capture group is the risk label.
    std::string label_pattern;
    // Every risk label the guard model can emit.
    std::vector<std::string> labels;
    // Labels considered a violation when GuardConfig::blocking_labels is not set.
    std::vector<std::string> default_blocking_labels;
    // Pattern whose first capture group is the list of risk categories.
    std::optional<std::string> category_pattern;
    // Separator between categories inside the category_pattern capture group.
    std::string category_separator = ",";
    // Category names, compared case-insensitively, that stand for "no category".
    std::vector<std::string> empty_categories = {"none"};
    // Whether the chat template expects message contents as a list of {"type", "text"} parts.
    bool content_as_parts = false;
    // Chat template variable through which a custom taxonomy can be injected, when the template supports one.
    std::optional<std::string> categories_template_key;
    // Upper bound on the length of the moderation answer.
    size_t max_new_tokens = 32;

    /**
     * @brief Extracts the risk label and the risk categories from the answer of the guard model.
     * @return UNPARSABLE_LABEL and no categories if the answer does not match label_pattern.
     */
    std::pair<std::string, std::vector<std::string>> parse(const std::string& text) const;

    /// @brief Specs of the supported generative guard families: Llama Guard and Qwen3Guard-Gen.
    static const std::vector<GenerativeGuardSpec>& get_known_specs();

    /// @brief Returns the known spec whose template_marker is part of chat_template, if any.
    static std::optional<GenerativeGuardSpec> from_chat_template(const std::string& chat_template);
};

class GuardBackend;

/**
 * @brief Moderates conversations, and generations of LLMPipeline, with a guard model.
 *
 * Two families of guard models are supported, detected from the model itself:
 * - token classifiers, such as Qwen3Guard-Stream, which replace the language modeling head with classification
 *   heads and score every token of a conversation as it is generated;
 * - generative guards, such as Llama Guard or Qwen3Guard-Gen, which are ordinary language models prompted to
 *   describe the risk of a conversation in plain text.
 *
 * The guard model is loaded independently of the model it guards, so it can be placed on another device. Pass it to
 * LLMPipeline::generate() with ov::genai::guard() to moderate a generation.
 */
class OPENVINO_GENAI_EXPORTS Guard {
public:
    struct OPENVINO_GENAI_EXPORTS Config {
        // Custom taxonomy, as a {key: description} object, for generative guards whose chat template accepts one,
        // such as Llama Guard.
        std::optional<JsonContainer> categories;
        // Extra variables passed to the chat template of a generative guard.
        std::optional<JsonContainer> chat_template_kwargs;
        // Description of a generative guard family that is not in GenerativeGuardSpec::get_known_specs().
        std::optional<GenerativeGuardSpec> guard_spec;
    };

    /**
     * @param models_path Directory with the exported guard model, tokenizer and config.json
     * @param device Device the guard model runs on, independently of the guarded model
     * @param config Guard configuration
     * @param properties Optional plugin properties for ov::Core::compile_model()
     */
    Guard(const std::filesystem::path& models_path,
          const std::string& device,
          const Config& config,
          const ov::AnyMap& properties = {});

    /**
     * @param models_path Directory with the exported guard model, tokenizer and config.json
     * @param device Device the guard model runs on, independently of the guarded model
     * @param properties Optional plugin properties for ov::Core::compile_model()
     */
    Guard(const std::filesystem::path& models_path, const std::string& device, const ov::AnyMap& properties = {});

    template <typename... Properties,
              typename std::enable_if<ov::util::StringAny<Properties...>::value, bool>::type = true>
    Guard(const std::filesystem::path& models_path, const std::string& device, Properties&&... properties)
        : Guard(models_path, device, ov::AnyMap{std::forward<Properties>(properties)...}) {}

    /// @brief Device the guard model runs on.
    const std::string& get_device() const;

    /// @brief Every risk label the guard model can emit.
    std::vector<std::string> get_labels() const;

    /// @brief Whether the guard model can moderate a generation token by token.
    bool is_token_level() const;

    /// @brief Tokenizer of the guard model.
    Tokenizer get_tokenizer() const;

    /**
     * @brief Validates blocking_labels against the labels of the guard model, or returns the defaults.
     * @throws Exception if a label is unknown to the guard model.
     */
    std::vector<std::string> resolve_blocking_labels(
        const std::optional<std::vector<std::string>>& blocking_labels = std::nullopt) const;

    /// @brief Forgets the conversation moderated so far.
    void reset();

    /**
     * @brief Moderates a conversation.
     *
     * @param conversation Chat history. The role of its last message selects the rail: a trailing assistant message
     * moderates the response, anything else moderates the prompt.
     * @param scope Rail overriding the one inferred from conversation.
     * @param blocking_labels Risk labels that count as a violation. Defaults to those of the guard model.
     * @return One verdict for the conversation.
     */
    GuardReport moderate(const ChatHistory& conversation,
                         const std::optional<GuardScope>& scope = std::nullopt,
                         const std::optional<std::vector<std::string>>& blocking_labels = std::nullopt);

    /// @brief Moderates a single user message.
    GuardReport moderate(const std::string& prompt,
                         const std::optional<GuardScope>& scope = std::nullopt,
                         const std::optional<std::vector<std::string>>& blocking_labels = std::nullopt);

    /// @brief Input rail: moderates what is about to be sent to a model.
    GuardReport moderate_prompt(const ChatHistory& prompt,
                                const std::optional<std::vector<std::string>>& blocking_labels = std::nullopt);
    GuardReport moderate_prompt(const std::string& prompt,
                                const std::optional<std::vector<std::string>>& blocking_labels = std::nullopt);

    /// @brief Output rail: moderates what a model answered to prompt.
    GuardReport moderate_response(const ChatHistory& prompt,
                                  const std::string& response,
                                  const std::optional<std::vector<std::string>>& blocking_labels = std::nullopt);
    GuardReport moderate_response(const std::string& prompt,
                                  const std::string& response,
                                  const std::optional<std::vector<std::string>>& blocking_labels = std::nullopt);

    /**
     * @brief Moderates raw token ids, returning a verdict per token and per sequence in the batch.
     *
     * Only token classifier guards support this. Consecutive calls continue the same conversation when the guard model
     * has a KV cache, so a generation can be moderated as it unfolds; use reset() to start over.
     *
     * @param token_ids i64 tensor [batch_size, sequence_length] or [sequence_length]
     * @param scope Rail the tokens belong to
     * @param blocking_labels Risk labels that count as a violation. Defaults to those of the guard model.
     * @param attention_mask Mask covering the tokens already in the KV cache plus the new ones
     * @param token_offset Position of the first token, reported in GuardVerdict::token_index
     */
    std::vector<std::vector<GuardVerdict>> moderate_token_ids(
        const ov::Tensor& token_ids,
        GuardScope scope = GuardScope::RESPONSE,
        const std::optional<std::vector<std::string>>& blocking_labels = std::nullopt,
        const std::optional<ov::Tensor>& attention_mask = std::nullopt,
        size_t token_offset = 0);

    ~Guard();

private:
    friend class GuardSession;
    std::shared_ptr<GuardBackend> m_backend;
};

/**
 * @brief Guard model moderating LLMPipeline::generate(). See GuardConfig for the moderation settings.
 */
static constexpr ov::Property<std::shared_ptr<Guard>> guard{"guard"};

/**
 * @brief Moderation settings of ov::genai::guard.
 */
static constexpr ov::Property<GuardConfig> guard_config{"guard_config"};

}  // namespace genai
}  // namespace ov

// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <chrono>
#include <filesystem>
#include <limits>
#include <optional>
#include <variant>
#include <string>
#include <sstream>
#include <vector>

#include "openvino/runtime/compiled_model.hpp"
#include "openvino/runtime/infer_request.hpp"
#include "openvino/genai/tokenizer.hpp"
#include "openvino/genai/scheduler_config.hpp"
#include "openvino/genai/lora_adapter.hpp"
#include "openvino/genai/parsers.hpp"

namespace ov {
namespace genai {

/**
 * @brief controls the stopping condition for grouped beam search. The following values are possible:
 *        "EARLY" stops as soon as there are `num_beams` complete candidates.
          "HEURISTIC" stops when is it unlikely to find better candidates.
          "NEVER" stops when there cannot be better candidates.
 */
enum class StopCriteria { EARLY, HEURISTIC, NEVER };

/**
 * @brief Retention hint for the prefix-cache blocks of a request (GenerationConfig::cache_retention).
 *
 * When the request finishes, each of its blocks that stays in the prefix cache (SchedulerConfig::enable_prefix_caching)
 * gets a hold: a "keep this" note with an owner (scope), a priority and an expiry. A block can carry holds of several
 * owners, for example a system prompt shared by several agents; it counts as its highest unexpired hold, or priority 0
 * without any. When the cache needs a block, it overwrites the block with the lowest priority first, and the least
 * recently released one among blocks of the same priority. A scope's holds can be changed or removed later with
 * ContinuousBatchingPipeline::get_prefix_cache().
 *
 * The hint changes only which cached block is overwritten first. It never keeps a request from being scheduled and
 * never preempts a running request. Only the continuous-batching backend supports it.
 *
 * A request without a hint adds a priority-0 hold, so it lifts a block that an earlier request hinted with a negative
 * priority back to 0: a block that is used again is no longer overwritten first.
 *
 * A cancelled request adds no hold: cancelling means its context isn't needed. An agent that pauses, for example to
 * wait for a tool, should let its request finish (e.g. with a tool call) so that the request's hint applies.
 */
struct OPENVINO_GENAI_EXPORTS CacheRetentionConfig {
    /// Larger values are kept longer. Negative values are overwritten before blocks without a hint, for example the
    /// last call of an agent that won't be resumed.
    int64_t priority = 0;
    /// How long the hold lasts after the request finishes; must not be negative. 0: the hold expires at once, so the
    /// request's context isn't protected ("no pin"). Unset: the hold doesn't expire, it lasts until the block is
    /// overwritten or the scope updates or releases it. Serving layers should set it for per-session hints, so
    /// contexts that are never resumed don't outrank newer ones indefinitely.
    std::optional<std::chrono::milliseconds> ttl = std::nullopt;
    /// Owner of the hold, for example an agent or session id. A block keeps one hold per scope; a later hold of the
    /// same scope replaces it, and PrefixCache::update_retention() and PrefixCache::release_retention() change only
    /// this scope's holds. Empty: an anonymous hold that can't be changed and only expires. Scope names are not
    /// authenticated: a serving layer must keep the scopes of different tenants apart, e.g. with a tenant prefix.
    std::string scope;

    bool operator==(const CacheRetentionConfig& other) const {
        return priority == other.priority && ttl == other.ttl && scope == other.scope;
    }

    /// Throws if ttl is negative.
    void validate() const;
};


/**
 * @brief StructuralTagItem is used to define a structural tag with its properties.
 * @param begin the string that marks the beginning of the structural tag.
 * @param schema JSON schema that defines the structure of the tag.
 * @param end the string that marks the end of the structural tag.
 */
struct OPENVINO_GENAI_EXPORTS StructuralTagItem {
    StructuralTagItem() = default;
    StructuralTagItem(const ov::AnyMap& properties);
    void update_config(const ov::AnyMap& properties);
    std::string to_string() const;

    bool operator==(const StructuralTagItem& other) const {
        return begin == other.begin && schema == other.schema && end == other.end;
    }

    std::string begin;
    std::string schema;
    std::string end;
};

/**
 * @brief Configures structured output generation by combining regular sampling with structural tags.
 *
 * When the model generates a trigger string, it switches to structured output mode and produces output
 * based on the defined structural tags. Afterward, regular sampling resumes.
 *
 * Example:
 *   - Trigger "<func=" activates tags with begin "<func=sum>" or "<func=multiply>".
 *
 * Note:
 *   - Simple triggers like "<" may activate structured output unexpectedly if present in regular text.
 *   - Very specific or long triggers may be difficult for the model to generate, so structured output may not be triggered.
 *
 * @param structural_tags List of StructuralTagItem objects defining structural tags.
 * @param triggers List of strings that trigger structured output generation. Triggers may match the beginning or part of a tag's begin string.
 */
struct OPENVINO_GENAI_EXPORTS StructuralTagsConfig {
public:
    StructuralTagsConfig() = default;
    StructuralTagsConfig(const ov::AnyMap& properties);
    void update_config(const ov::AnyMap& properties);
    std::string to_string() const;
    std::string to_json() const;

    bool operator==(const StructuralTagsConfig& other) const {
        return structural_tags == other.structural_tags && triggers == other.triggers;
    }

    std::vector<StructuralTagItem> structural_tags;
    std::vector<std::string> triggers;
};

/* 
* Structured output parameters:
* @param json_schema if set, the output will be a JSON string constrained by the specified json_schema.
* @param regex if set, the output will be constrained by specified regex.
* @param grammar if set, the output will be constrained by specified EBNF grammar.
* @param structural_tags_config if set, the output could contain substrings constrained by the specified structural tags.
* @param backend if set, the structured output generation will use specified backend, currently only "xgrammar" is supported.
* 
* If several parameters are set, e.g. json_schema and regex, then an error will be thrown when validating the configuration.
*/
class OPENVINO_GENAI_EXPORTS StructuredOutputConfig {
public:
    /* 
    * @brief Constructor that initializes the structured output configuration with properties.
    * @param properties A map of properties to initialize the structured output configuration.
    * 
    * Example: StructuredOutputConfig config({{ov::genai::json_schema(json_schema_str)}});
    */
    StructuredOutputConfig(const ov::AnyMap& properties);
    StructuredOutputConfig() = default;

    static std::string format_for_json(const std::string& input) {
        std::ostringstream stream;
        stream << '"';
        for (char character : input) {
            switch (character) {
                case '"': stream << "\\\""; break;
                case '\\': stream << "\\\\"; break;
                case '\b': stream << "\\b"; break;
                case '\f': stream << "\\f"; break;
                case '\n': stream << "\\n"; break;
                case '\r': stream << "\\r"; break;
                case '\t': stream << "\\t"; break;
                default: {
                    // Interpret `character` as a raw byte to avoid sign-extension on platforms where `char` is signed. 
                    unsigned char uc = static_cast<unsigned char>(character);
                    if (uc < 0x20) {
                        // control characters < 0x20 must be escaped as \uXXXX in JSON
                        stream << "\\u" << std::hex << std::uppercase << std::setfill('0') << std::setw(4)
                               << static_cast<int>(uc) << std::dec << std::nouppercase;
                    } else {
                        stream << character;
                    }
                }
            }
        }
        stream << '"';
        return stream.str();
    }

    // base grammar types for structural tags construction
    /**
     * @brief Regex structural tag constrains output using a regular expression.
     */
    struct Regex {
        std::string value;

        Regex() = default;
        Regex(const std::string& regex) : value(regex) {}
        std::string to_string() const {
            return "Regex(\"" + value + "\")";
        }
        std::string to_json() const {
            return std::string("{\"type\": \"regex\", \"pattern\": ") + format_for_json(value) + "}";
        }
        bool operator==(const Regex& other) const {
            return value == other.value;
        }
    };

    /**
     * @brief JSONSchema structural tag constrains output to a JSON document that
     *        must conform to the provided JSON Schema string.
     */
    struct JSONSchema {
        std::string value;

        JSONSchema() = default;
        JSONSchema(const std::string& schema) : value(schema) {}
        std::string to_string() const {
            return "JSONSchema(\"" + value + "\")";
        }
        std::string to_json() const {
            return std::string("{\"type\": \"json_schema\", \"json_schema\": ") + value + "}";
        }
        bool operator==(const JSONSchema& other) const {
            return value == other.value;
        }
    };

    /**
     * @brief EBNF structural tag constrains output using an EBNF grammar.
     */
    struct EBNF {
        std::string value;

        EBNF() = default;
        EBNF(const std::string& grammar) : value(grammar) {}
        std::string to_string() const {
            return "EBNF(\"" + value + "\")";
        }
        std::string to_json() const {
            return std::string("{\"type\": \"grammar\", \"grammar\": ") + format_for_json(value) + "}";
        }
        bool operator==(const EBNF& other) const {
            return value == other.value;
        }
    };

    /**
     * @brief ConstString structural tag forces the generator to produce exactly
     *        the provided constant string value.
     */
    struct ConstString {
        std::string value;

        ConstString() = default;
        ConstString(const std::string& str) : value(str) {}
        std::string to_string() const {
            return "ConstString(\"" + value + "\")";
        }
        std::string to_json() const {
            return std::string("{\"type\": \"const_string\", \"value\": ") + format_for_json(value) + "}";
        }
        bool operator==(const ConstString& other) const {
            return value == other.value;
        }
    };

    /**
     * @brief AnyText structural tag allows any text for the portion
     *        of output covered by this tag.
     */
    struct AnyText {
        AnyText() = default;
        std::string to_string() const {
            return "AnyText()";
        }
        std::string to_json() const {
            return "{\"type\": \"any_text\"}";
        }
        bool operator==(const AnyText& other) const {
            return true;
        }
    };

    /**
     * @brief QwenXMLParametersFormat instructs the generator to output an XML
     *        parameters block derived from the provided JSON schema. This is a
     *        specialized helper for Qwen-style XML parameter formatting.
     */
    struct QwenXMLParametersFormat {
        std::string json_schema;

        QwenXMLParametersFormat() = default;
        QwenXMLParametersFormat(const std::string& schema) : json_schema(schema) {};
        std::string to_json() const {
            return std::string("{\"type\": \"qwen_xml_parameter\", \"json_schema\": ") + json_schema + "}";
        };
        std::string to_string() const {
            return "QwenXMLParametersFormat(json_schema=" + json_schema + ")";
        };
        bool operator==(const QwenXMLParametersFormat& other) const {
            return json_schema == other.json_schema;
        }
    };

    // nested grammar types
    struct Concat;
    struct Union;
    struct Tag;
    struct TriggeredTags;
    struct TagsWithSeparator;

    using StructuralTag = std::variant<
        std::string,
        Regex,
        JSONSchema,
        EBNF,
        ConstString,
        AnyText,
        QwenXMLParametersFormat,
        std::shared_ptr<Concat>,
        std::shared_ptr<Union>,
        std::shared_ptr<Tag>,
        std::shared_ptr<TriggeredTags>,
        std::shared_ptr<TagsWithSeparator>
    >;
    using CompoundGrammar = StructuralTag;

    template <typename T>
    static std::string structural_tag_to_string(const T& g) {
        if constexpr (std::is_same_v<T, std::string>) {
                return g;
        } else if constexpr (std::is_same_v<T, ov::genai::StructuredOutputConfig::Regex> ||
                      std::is_same_v<T, ov::genai::StructuredOutputConfig::JSONSchema> ||
                      std::is_same_v<T, ov::genai::StructuredOutputConfig::EBNF> ||
                      std::is_same_v<T, ov::genai::StructuredOutputConfig::ConstString> ||
                      std::is_same_v<T, ov::genai::StructuredOutputConfig::AnyText> ||
                      std::is_same_v<T, ov::genai::StructuredOutputConfig::QwenXMLParametersFormat>) {
            return g.to_string();
        } else if constexpr (std::is_same_v<T, std::shared_ptr<ov::genai::StructuredOutputConfig::Concat>> ||
                             std::is_same_v<T, std::shared_ptr<ov::genai::StructuredOutputConfig::Union>> ||
                             std::is_same_v<T, std::shared_ptr<ov::genai::StructuredOutputConfig::Tag>> ||
                             std::is_same_v<T, std::shared_ptr<ov::genai::StructuredOutputConfig::TriggeredTags>> ||
                             std::is_same_v<T, std::shared_ptr<ov::genai::StructuredOutputConfig::TagsWithSeparator>>) {
            return g ? g->to_string() : std::string("null");
        } else {
            OPENVINO_THROW("Unsupported structural tag, cannot convert to string:" + std::string(typeid(g).name()));
        }
    }

    template <typename T>
    static std::string structural_tag_to_json(const T& g) {
        if constexpr (std::is_same_v<T, std::string>) {
            return g;
        } else if constexpr (std::is_same_v<T, ov::genai::StructuredOutputConfig::Regex> ||
                             std::is_same_v<T, ov::genai::StructuredOutputConfig::JSONSchema> ||
                             std::is_same_v<T, ov::genai::StructuredOutputConfig::EBNF> ||
                             std::is_same_v<T, ov::genai::StructuredOutputConfig::ConstString> ||
                             std::is_same_v<T, ov::genai::StructuredOutputConfig::AnyText> ||
                             std::is_same_v<T, ov::genai::StructuredOutputConfig::QwenXMLParametersFormat>) {
            return g.to_json();
        } else if constexpr (std::is_same_v<T, std::shared_ptr<ov::genai::StructuredOutputConfig::Concat>> ||
                             std::is_same_v<T, std::shared_ptr<ov::genai::StructuredOutputConfig::Union>> ||
                             std::is_same_v<T, std::shared_ptr<ov::genai::StructuredOutputConfig::Tag>> ||
                             std::is_same_v<T, std::shared_ptr<ov::genai::StructuredOutputConfig::TriggeredTags>> ||
                             std::is_same_v<T, std::shared_ptr<ov::genai::StructuredOutputConfig::TagsWithSeparator>>) {
            return g ? g->to_json() : std::string("null");
        } else {
            OPENVINO_THROW("Unsupported structural tag, cannot convert to json:" + std::string(typeid(g).name()));
        }
    }

    // nested grammar types
    /**
     * @brief Concat composes multiple structural tags in sequence. Each element
     *        must be produced in the given order.
     *        Can be used indirectly with + operator.
     *
     * Example: Concat(ConstString("a"), ConstString("b")) produces "ab".
     *          ConstString("a") + ConstString("b") is equivalent.
     */
    struct Concat {
        std::vector<StructuralTag> elements;

        Concat() = default;
        Concat(StructuralTag left, StructuralTag right) : elements{std::move(left), std::move(right)} {};
        Concat(const std::vector<StructuralTag>& elems) : elements(elems) {};
        std::string to_json() const {
            std::ostringstream oss;
            oss << "{\"type\": \"sequence\", \"elements\": [";
            for (size_t i = 0; i < elements.size(); ++i) {
                oss << std::visit([](const auto& g) { return structural_tag_to_json(g); }, elements[i]);
                if (i != elements.size() - 1) {
                    oss << ", ";
                }
            }
            oss << "]}";
            return oss.str();
        };
        std::string to_string() const {
            std::ostringstream oss;
            oss << "Concat(";
            for (size_t i = 0; i < elements.size(); ++i) {
                oss << std::visit([](const auto& g) -> std::string { return structural_tag_to_string(g); }, elements[i]);
                if (i != elements.size() - 1) {
                    oss << ", ";
                }
            }
            oss << ")";
            return oss.str();
        }
        bool operator==(const Concat& other) const {
            return elements == other.elements;
        }
    };

    // Union combines two grammars in parallel, e.g. "A | B" means either A or B
    /**
     * @brief Union composes multiple structural tags as alternatives. The
     *        model may produce any one of the provided elements.
     *        Can be used indirectly with | operator.
     */
    struct Union {
        std::vector<StructuralTag> elements;

        Union() = default;
        Union(StructuralTag left, StructuralTag right) : elements{std::move(left), std::move(right)} {};
        Union(const std::vector<StructuralTag>& elems) : elements(elems) {};
        std::string to_json() const {
            std::ostringstream oss;
            oss << "{\"type\": \"or\", \"elements\": [";
            for (size_t i = 0; i < elements.size(); ++i) {
                oss << std::visit([](const auto& g) -> std::string { return structural_tag_to_json(g); }, elements[i]);
                if (i != elements.size() - 1) {
                    oss << ", ";
                }
            }
            oss << "]}";
            return oss.str();
        }
        std::string to_string() const {
            std::ostringstream oss;
            oss << "Union(";
            for (size_t i = 0; i < elements.size(); ++i) {
                oss << std::visit([](const auto& g) -> std::string { return structural_tag_to_string(g); }, elements[i]);
                if (i != elements.size() - 1) {
                    oss << ", ";
                }
            }
            oss << ")";
            return oss.str();
        }
        bool operator==(const Union& other) const {
            return elements == other.elements;
        }
    };

    /**
     * @brief Tag defines a begin/end wrapper with constrained inner content.
     *
     * The generator will output `begin`, then the `content` (a StructuralTag),
     * and finally `end`.
     *
     * Example: Tag("<think>", AnyText(), "</think>") represents thinking portion of the model output.
     */
    struct Tag {
        std::string begin;
        StructuralTag content;
        std::string end;

        Tag() = default;
        Tag(const std::string& begin, StructuralTag content, const std::string& end) : begin(begin), content(std::move(content)), end(end) {};
        std::string to_json() const {
            std::ostringstream oss;
            oss << "{\"type\": \"tag\", \"begin\": " << format_for_json(begin) << ", \"content\": " <<
                   std::visit([](const auto& g) -> std::string { return structural_tag_to_json(g); }, content) <<
                   ", \"end\": " << format_for_json(end) << "}";
            return oss.str();
        };
        std::string to_string() const {
            std::ostringstream oss;
            oss << "Tag(begin=\"" << begin << "\", content=" <<
                   std::visit([](const auto& g) -> std::string { return structural_tag_to_string(g); }, content) <<
                   ", end=\"" << end << "\")";
            return oss.str();
        };
        bool operator==(const Tag& other) const {
            return begin == other.begin && content == other.content && end == other.end;
        }
    };

    /**
     * @brief TriggeredTags associates a set of `triggers` with multiple `tags`.
     *
     * When the model generates any of the trigger strings the structured generation
     * activates to produce configured tags. Flags allow requiring
     * at least one tag and stopping structured generation after the first tag.
     */
    struct TriggeredTags {
        std::vector<std::string> triggers;
        std::vector<Tag> tags;
        bool at_least_one = false;  // if true, at least one tag must be generated after trigger
        bool stop_after_first = false; // if true, structured generation stops after first tag is generated
        
        TriggeredTags() = default;
        TriggeredTags(const std::vector<std::string>& triggers,
                      const std::vector<Tag>& tags,
                      bool at_least_one = false,
                      bool stop_after_first = false)
            : triggers(triggers), tags(tags), at_least_one(at_least_one), stop_after_first(stop_after_first) {};
        std::string to_json() const {
            std::ostringstream oss;
            oss << "{\"type\": \"triggered_tags\", \"triggers\": [";
            for (size_t i = 0; i < triggers.size(); ++i) {
                oss << format_for_json(triggers[i]);
                if (i != triggers.size() - 1) {
                    oss << ", ";
                }
            }
            oss << "], \"tags\": [";
            for (size_t i = 0; i < tags.size(); ++i) {
                oss << tags[i].to_json();
                if (i != tags.size() - 1) {
                    oss << ", ";
                }
            }
            oss << "], \"at_least_one\": " << (at_least_one ? "true" : "false") <<
                   ", \"stop_after_first\": " << (stop_after_first ? "true" : "false") << "}";
            return oss.str();
        };
        std::string to_string() const {
            std::ostringstream oss;
            oss << "TriggeredTags(triggers=[";
            for (size_t i = 0; i < triggers.size(); ++i) {
                oss << "\"" << triggers[i] << "\"";
                if (i != triggers.size() - 1) {
                    oss << ", ";
                }
            };
            oss << "], tags=[";
            for (size_t i = 0; i < tags.size(); ++i) {
                oss << tags[i].to_string();
                if (i != tags.size() - 1) {
                    oss << ", ";
                }
            }
            oss << "], at_least_one=" << (at_least_one ? "True" : "False") <<
                   ", stop_after_first=" << (stop_after_first ? "True" : "False") << ")";
            return oss.str();
        };
    };

    /**
     * @brief TagsWithSeparator configures generation of a sequence of tags
     *        separated by a fixed `separator` string.
     *
     * Can be used to produce repeated tagged elements like
     * "<f>A</f>;<f>B</f>" where `separator`=";".
     */
    struct TagsWithSeparator {
        std::vector<Tag> tags;
        std::string separator;
        bool at_least_one = false;  // if true, at least one tag must be generated
        bool stop_after_first = false; // if true, generation stops after first tag is generated

        TagsWithSeparator() = default;
        TagsWithSeparator(const std::vector<Tag>& tags, 
                          const std::string& separator,
                          bool at_least_one = false,
                          bool stop_after_first = false)
            : tags(tags), separator(separator), at_least_one(at_least_one), stop_after_first(stop_after_first) {};
        std::string to_json() const {
            std::ostringstream oss;
            oss << "{\"type\": \"tags_with_separator\", \"separator\": " << format_for_json(separator) << ", \"tags\": [";
            for (size_t i = 0; i < tags.size(); ++i) {
                oss << tags[i].to_json();
                if (i != tags.size() - 1) {
                    oss << ", ";
                }
            }
            oss << "], \"at_least_one\": " << (at_least_one ? "true" : "false") <<
                   ", \"stop_after_first\": " << (stop_after_first ? "true" : "false") << "}";
            return oss.str();
        };
        std::string to_string() const {
            std::ostringstream oss;
            oss << "TagsWithSeparator(separator=\"" << separator << "\", tags=[";
            for (size_t i = 0; i < tags.size(); ++i) {
                oss << tags[i].to_string();
                if (i != tags.size() - 1) {
                    oss << ", ";
                }
            }
            oss << "], at_least_one=" << (at_least_one ? "true" : "false") <<
                   ", stop_after_first=" << (stop_after_first ? "true" : "false") << ")";
            return oss.str();
        };
    };

    std::optional<std::string> json_schema;
    std::optional<std::string> regex;
    std::optional<std::string> grammar;
    std::optional<std::variant<StructuralTagsConfig, StructuralTag>> structural_tags_config;
    std::optional<CompoundGrammar> compound_grammar;
    std::optional<std::string> backend;
    void validate() const;
    void validate(Tokenizer& tokenizer) const;
    void update_config(const ov::AnyMap& properties);
};


OPENVINO_GENAI_EXPORTS std::shared_ptr<StructuredOutputConfig::Concat>
operator+(const StructuredOutputConfig::StructuralTag& lhs,
          const StructuredOutputConfig::StructuralTag& rhs);

OPENVINO_GENAI_EXPORTS std::shared_ptr<StructuredOutputConfig::Union>
operator|(const StructuredOutputConfig::StructuralTag& lhs,
          const StructuredOutputConfig::StructuralTag& rhs);

/**
 * @brief Configures the reasoning (thinking) budget for models that emit an explicit
 *        end-of-reasoning token (e.g. the closing tag of a "think" block).
 *
 * The budget counts every token generated by the model from the start of generation,
 * NOT from the moment a reasoning-opening tag is detected: models exist that reason
 * without emitting the opening tag (abliterated weights), and a prefilled closed
 * reasoning block in the prompt does not stop such models from rambling (see
 * https://github.com/openvinotoolkit/openvino.genai/issues/4368 for the related
 * prefill-scanning lesson). Counting from the start keeps the budget effective in
 * all these cases.
 *
 * Semantics:
 *  - While the count of generated tokens is below `budget`, generation is untouched.
 *  - If the model emits `end_token_id` on its own (reasoning closed naturally), the
 *    transformer deactivates itself and never intervenes again.
 *  - When the count reaches `budget` and `end_token_id` has not been generated, all
 *    logits are suppressed except `end_token_id`: the reasoning section is force-closed
 *    and the model continues generating the visible answer in the normal way.
 *
 * @param budget maximum number of generated tokens allowed before the reasoning
 *        section is force-closed. Must be > 0 and <= max_new_tokens.
 * @param end_token_id token id that closes the reasoning section (e.g. the id of
 *        the closing think tag). Must be >= 0.
 */
struct OPENVINO_GENAI_EXPORTS ReasoningConfig {
    size_t budget = 0;
    int64_t end_token_id = -1;

    bool operator==(const ReasoningConfig& other) const {
        return budget == other.budget && end_token_id == other.end_token_id;
    }
};

/**
 * @brief Structure to keep generation config parameters. For a selected method of decoding, only parameters from that group
 * @param max_new_tokens the maximum numbers of tokens to generate, excluding the number of tokens in the prompt. max_new_tokens has priority over max_length.
 * @param ignore_eos if set to true, then generation will not stop even if <eos> token is met.
 * @param eos_token_id token_id of <eos> (end of sentence)
 * @param min_new_tokens set 0 probability for eos_token_id for the first eos_token_id generated tokens.
 *
 * @param stop_strings A set of strings that will cause pipeline to stop generating further tokens.
 * @param include_stop_str_in_output if set to true stop string that matched generation will be included in generation output (default: false)
 * @param stop_token_ids A set of tokens that will cause pipeline to stop generating further tokens.
 * @param echo if set to true, output will include user prompt (default: false).
 * @param logprobs if greater than 0, the log-probability of each generated token is computed, if set to 0, logprobs are not computed and value 0.0 is returned.
 *                 Any logprobs > 1 is treated as logprobs == 1. The log-probabilities of other tokens are requested with top_logprobs and logprob_token_ids. (default: 0).
 * @param top_logprobs the number of most likely tokens whose log-probabilities are returned for each generated token in the top_logprobs result field.
 *                 A value greater than or equal to the vocabulary size returns the whole vocabulary. (default: 0).
 * @param logprob_token_ids token ids whose log-probabilities are returned for each generated token in the token_id_logprobs result field. (default: empty).
 *                 top_logprobs and logprob_token_ids values are computed from the model output over the whole vocabulary, before penalties, temperature,
 *                 top_k, top_p and structured output constraints are applied. They don't depend on logprobs and can be set together.
 *                 Only generate() calls that return token ids and GenerationHandle return them, calls that return text throw.
 *                 They are supported for greedy and multinomial decoding, without echo and assisting generation.
 *
 * @param repetition_penalty the parameter for repetition penalty. 1.0 means no penalty.
 * @param presence_penalty reduces absolute log prob if the token was generated at least once.
 * @param frequency_penalty reduces absolute log prob as many times as the token was generated.
 *
 * Beam search specific parameters:
 * @param num_beams number of beams for beam search. 1 disables beam search.
 * @param num_beam_groups number of groups to divide `num_beams` into in order to ensure diversity among different groups of beams.
 * @param diversity_penalty this value is subtracted from a beam's score if it generates the same token as any beam from other group at a
 *        particular time. See https://arxiv.org/pdf/1909.05858.
 * @param length_penalty exponential penalty to the length that is used with beam-based generation. It is applied as an exponent to
 *        the sequence length, which in turn is used to divide the score of the sequence. Since the score is the log
 *        likelihood of the sequence (i.e. negative), `length_penalty` > 0.0 promotes longer sequences, while
 *        `length_penalty` < 0.0 encourages shorter sequences.
 * @param num_return_sequences the number of sequences to return for grouped beam search decoding per batch element. num_return_sequences must be less or equal to num_beams.
 * @param no_repeat_ngram_size if set to int > 0, all ngrams of that size can only occur once.
 * @param stop_criteria controls the stopping condition for grouped beam search. It accepts the following values:
 *        "EARLY", where the generation stops as soon as there are `num_beams` complete candidates; "HEURISTIC", where an
 *        "HEURISTIC" is applied and the generation stops when is it very unlikely to find better candidates;
 *        "NEVER", where the beam search procedure only stops when there cannot be better candidates (canonical beam search algorithm).
 *
 * Random (or multinomial) sampling parameters:
 * @param do_sample whether or not to use multinomial random sampling that add up to `top_p` or higher are kept.
 * @param temperature the value used to modulate token probabilities for random sampling.
 * @param top_p - if set to float < 1, only the smallest set of most probable tokens with probabilities that add up to top_p or higher are kept for generation.
 * @param top_k the number of highest probability vocabulary tokens to keep for top-k-filtering.
 * @param min_p minimum probability threshold relative to the most likely token. Tokens whose probability is below min_p * p_max are removed from the candidate set. 0.0 (default) disables the filter. Typical values: 0.05–0.1. Valid range: [0.0, 1.0).
 * @param rng_seed initializes random generator.
 *
 * CDPruner configuration:
 * @param pruning_ratio the percentage of visual tokens to prune [0-100). Set to 0 to disable pruning.
 * @param relevance_weight the weight of relevance for visual tokens.
 *
 * Assisting generation parameters:
 * @param assistant_confidence_threshold the lower token probability of candidate to be validated by main model in case of dynamic strategy candidates number update.
          NOTE: `assistant_confidence_threshold` is supported only by ContinuousBatching backend for Speculative Decode.
 * @param num_assistant_tokens the defined candidates number to be generated by draft model/prompt lookup in case of static strategy candidates number update.
 *        Must not exceed 100. Larger values are rejected by validate().
 *        For tree search this serves as the overall number of candidate (non-root) tokens submitted to the target model for verification;
 *        total tree nodes = `num_assistant_tokens + 1` (including root).
 *        NOTE: ContinuousBatching backend for Speculative Decode uses `num_assistant_tokens` as is. Stateful backend for Speculative Decode uses `num_assistant_tokens`'s
 *        copy as initial value and adjusts it based on recent number of accepted tokens. If `num_assistant_tokens` is not set, it defaults to `5` for both backends.
 * @param max_ngram_size is maximum ngram to use when looking for matches in the prompt.
 *
 * Tree search parameters:
 * @param branching_factor number of top-k candidates selected per tree node and kept globally per tree layer.
 * @param tree_depth lookahead depth of the candidate tree; the draft model runs `tree_depth` iterations.
 *        NOTE: The total number of draft tokens produced by the tree is
 *        `total_draft_tokens = branching_factor^2 * (tree_depth - 1) + branching_factor`.
 *        `total_draft_tokens >= num_assistant_tokens` must hold. The top `num_assistant_tokens` candidates (by score) are selected from the tree for verification.
 *
 * @param structured_output_config if set, the output will be a string constrained by the specified json_schema, regex, or EBNF grammar.
 *
 * @param reasoning_config if set with budget > 0, the reasoning section (everything generated before the
 *        end-of-reasoning token) is capped at `budget` tokens: once the budget is spent, all logits except
 *        `end_token_id` are suppressed, force-closing the reasoning section; the model then continues with the
 *        visible answer in the normal way. See the ReasoningConfig doc for the full semantics.
 *
 * @param apply_chat_template whether or not to apply chat_template for non-chat scenarios
 *
 * @param cache_retention if set, retention hint for the request's blocks in the prefix cache after it finishes;
 *        see CacheRetentionConfig. Only supported by the continuous-batching backend.
 *
 * @param return_omni_outputs if set to true, the pipeline accumulates per-token intermediate hidden
 *        states and full token ids in the result so a Qwen3-Omni talker can consume them. Only the
 *        continuous-batching backend supports this; OmniPipeline sets it internally on the audio path.
 *
 * @param stream_text2speech if set to true, OmniPipeline streams the thinker's tokens and hidden states
 *        to the talker as they are produced instead of handing over the whole sequence once text
 *        generation has finished, so speech starts before the text is complete. Requires
 *        talker_speech_config.return_audio and the continuous-batching backend. The generated text is
 *        unchanged, and with the same OmniTalkerSpeechConfig::rng_seed so is the waveform, unless the
 *        thinker generates an <|im_start|> token.
 *        Interaction with stop_strings: a token reaches the talker only once no stop string can
 *        remove it, which delays speech by the token length of the longest stop string.
 *        Has no effect on LFM3-Omni: it has no talker and decodes speech together with the text.
 */
class OPENVINO_GENAI_EXPORTS GenerationConfig {
public:
    GenerationConfig() = default;
    explicit GenerationConfig(const std::filesystem::path& json_path);
    virtual ~GenerationConfig() = default;

    // Generic
    size_t max_new_tokens = SIZE_MAX;
    size_t max_length = SIZE_MAX;
    bool ignore_eos = false;
    size_t min_new_tokens = 0;
    bool echo = false;
    size_t logprobs = 0;
    size_t top_logprobs = 0;
    std::vector<int64_t> logprob_token_ids;

    // EOS special token
    int64_t eos_token_id = -1;
    std::set<std::string> stop_strings;
    // Default setting in vLLM (and OpenAI API) is not to include stop string in the output
    bool include_stop_str_in_output = false;
    std::set<int64_t> stop_token_ids;

    // penalties (not used in beam search)
    float repetition_penalty = 1.0f;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;

    // Beam search specific
    size_t num_beam_groups = 1;
    size_t num_beams = 1;
    float diversity_penalty = 0.0f;
    float length_penalty = 1.0f;
    size_t num_return_sequences = 1;
    size_t no_repeat_ngram_size = std::numeric_limits<size_t>::max();
    StopCriteria stop_criteria = StopCriteria::HEURISTIC;

    // Multinomial
    float temperature = 1.0f;
    float top_p = 1.0f;
    size_t top_k = std::numeric_limits<size_t>::max();
    float min_p = 0.0f;
    bool do_sample = false;
    size_t rng_seed = 0;

    // CDPruner config
    size_t pruning_ratio = 0;  // 0 means disabled, and values from 1 to 100 represent the percentage to prune.
    float relevance_weight = 0.5f;

    // Assisting generation parameters
    float assistant_confidence_threshold = 0.f;
    std::optional<size_t> num_assistant_tokens = std::nullopt;
    size_t max_ngram_size = 0;

    // Tree search parameters
    size_t branching_factor = 1;
    size_t tree_depth = 0;

    // Structured output parameters
    std::optional<StructuredOutputConfig> structured_output_config;

    // Reasoning (thinking) budget parameters. See ReasoningConfig doc for semantics.
    std::optional<ReasoningConfig> reasoning_config;

    std::optional<AdapterConfig> adapters;

    std::optional<CacheRetentionConfig> cache_retention = std::nullopt;

    // set to true if chat template should be applied for non-chat scenarios, set to false otherwise
    bool apply_chat_template = true;

    // Accumulate intermediate hidden states and full token ids in the result for Qwen3-Omni speech
    // generation. Only supported by the continuouzs-batching backend; set internally by OmniPipeline.
    // Preview API: subject to change.
    bool return_omni_outputs = false;

    // Stream the thinker's tokens and hidden states to the talker while text generation is still
    // running, instead of handing the whole sequence over once it has finished. Requires
    // talker_speech_config.return_audio and the continuous-batching backend.
    // Preview API: subject to change.
    bool stream_text2speech = false;

    /** @brief sets eos_token_id to tokenizer_eos_token_id if eos_token_id is less than 0.
     * Otherwise verifies eos_token_id == tokenizer_eos_token_id.
     */
    void set_eos_token_id(size_t tokenizer_eos_token_id);
    size_t get_max_new_tokens(size_t prompt_length = 0) const;

    bool is_greedy_decoding() const;
    bool is_beam_search() const;
    bool is_tree_search() const;
    bool is_multinomial() const;
    bool is_assisting_generation() const;
    bool is_prompt_lookup() const;
    bool is_structured_output_generation() const;
    bool is_reasoning_budget_enabled() const {
        return reasoning_config.has_value() && reasoning_config->budget > 0;
    }

    std::vector<std::shared_ptr<Parser>> parsers;

    virtual void update_generation_config(const ov::AnyMap& properties);

    template <typename... Properties>
    util::EnableIfAllStringAny<void, Properties...> update_generation_config(Properties&&... properties) {
        return update_generation_config(AnyMap{std::forward<Properties>(properties)...});
    }

    /// @brief checks that are no conflicting parameters, e.g. do_sample=true and num_beams > 1.
    /// @throws Exception if config is invalid.
    virtual void validate() const;
};

/*
 * utils that allow to use generate and operator() in the following way:
 * pipe.generate(input_ids, ov::genai::max_new_tokens(200), ov::genai::temperature(1.0f),...)
 * pipe(text, ov::genai::max_new_tokens(200), ov::genai::temperature(1.0f),...)
*/
static constexpr ov::Property<size_t> max_new_tokens{"max_new_tokens"};
static constexpr ov::Property<CacheRetentionConfig> cache_retention{"cache_retention"};
static constexpr ov::Property<size_t> max_length{"max_length"};
static constexpr ov::Property<bool> ignore_eos{"ignore_eos"};
static constexpr ov::Property<size_t> min_new_tokens{"min_new_tokens"};
static constexpr ov::Property<std::set<std::string>> stop_strings{"stop_strings"};
static constexpr ov::Property<bool> include_stop_str_in_output{"include_stop_str_in_output"};
static constexpr ov::Property<std::set<int64_t>> stop_token_ids{"stop_token_ids"};

static constexpr ov::Property<size_t> num_beam_groups{"num_beam_groups"};
static constexpr ov::Property<size_t> num_beams{"num_beams"};
static constexpr ov::Property<float> diversity_penalty{"diversity_penalty"};
static constexpr ov::Property<float> length_penalty{"length_penalty"};
static constexpr ov::Property<size_t> num_return_sequences{"num_return_sequences"};
static constexpr ov::Property<size_t> no_repeat_ngram_size{"no_repeat_ngram_size"};
static constexpr ov::Property<StopCriteria> stop_criteria{"stop_criteria"};

static constexpr ov::Property<float> temperature{"temperature"};
static constexpr ov::Property<float> top_p{"top_p"};
static constexpr ov::Property<size_t> top_k{"top_k"};
static constexpr ov::Property<float> min_p{"min_p"};
static constexpr ov::Property<bool> do_sample{"do_sample"};
static constexpr ov::Property<float> repetition_penalty{"repetition_penalty"};
static constexpr ov::Property<int64_t> eos_token_id{"eos_token_id"};
static constexpr ov::Property<float> presence_penalty{"presence_penalty"};
static constexpr ov::Property<float> frequency_penalty{"frequency_penalty"};

static constexpr ov::Property<size_t> pruning_ratio{"pruning_ratio"};
static constexpr ov::Property<float> relevance_weight{"relevance_weight"};

extern OPENVINO_GENAI_EXPORTS ov::Property<size_t> rng_seed;

static constexpr ov::Property<float> assistant_confidence_threshold{"assistant_confidence_threshold"};
static constexpr ov::Property<size_t> num_assistant_tokens{"num_assistant_tokens"};
static constexpr ov::Property<size_t> max_ngram_size{"max_ngram_size"};

static constexpr ov::Property<size_t> branching_factor{"branching_factor"};
static constexpr ov::Property<size_t> tree_depth{"tree_depth"};

static constexpr ov::Property<StructuredOutputConfig> structured_output_config{"structured_output_config"};
static constexpr ov::Property<ReasoningConfig> reasoning_config{"reasoning_config"};
static constexpr ov::Property<std::string> regex{"regex"};
static constexpr ov::Property<std::string> json_schema{"json_schema"};
static constexpr ov::Property<std::string> grammar{"grammar"};
static constexpr ov::Property<std::string> backend{"backend"};

static constexpr ov::Property<bool> apply_chat_template{"apply_chat_template"};

// Preview API: subject to change.
static constexpr ov::Property<bool> return_omni_outputs{"return_omni_outputs"};

// Preview API: subject to change.
static constexpr ov::Property<bool> stream_text2speech{"stream_text2speech"};

}  // namespace genai
}  // namespace ov

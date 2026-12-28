// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <cmath>
#include <fstream>
#include <limits>

#include <nlohmann/json.hpp>
#include <openvino/runtime/core.hpp>
#include "openvino/genai/generation_config.hpp"
#include "sampling/structured_output/structured_output_controller.hpp"
#include "tokenizer/tokenizer_impl.hpp"
#include "json_utils.hpp"
#include "utils.hpp"


namespace ov {
namespace genai {

ov::Property<size_t> rng_seed{"rng_seed"};

GenerationConfig::GenerationConfig(const std::filesystem::path& json_path) {
    using utils::read_json_param;

    std::ifstream f(json_path);
    OPENVINO_ASSERT(f.is_open(), "Failed to open '", json_path, "' with generation config");

    nlohmann::json data = nlohmann::json::parse(f);

    read_json_param(data, "eos_token_id", eos_token_id);
    read_json_param(data, "max_new_tokens", max_new_tokens);
    read_json_param(data, "max_length", max_length);
    // note that ignore_eos is not present in HF GenerationConfig
    read_json_param(data, "ignore_eos", ignore_eos);
    read_json_param(data, "min_new_tokens", min_new_tokens);
    // HF allows stop_strings to be a single string or a list of strings
    if (data.contains("stop_strings") && data["stop_strings"].is_string()) {
        stop_strings.insert(data["stop_strings"].get<std::string>());
    } else {
        read_json_param(data, "stop_strings", stop_strings);
    }
    // note that include_stop_str_in_output is not present in HF GenerationConfig
    read_json_param(data, "include_stop_str_in_output", include_stop_str_in_output);
    // note that stop_token_ids is not present in HF GenerationConfig, but some generation_config.json define
    // multiple eos_token_id (e.g. https://huggingface.co/OpenGVLab/InternVL2-4B/blob/main/generation_config.json)
    // so, we need to read them as 'stop_token_ids'
    std::vector<int64_t> ordered_stop_token_ids;
    read_json_param(data, "eos_token_id", ordered_stop_token_ids);

    if (!ordered_stop_token_ids.empty()) {
        for (int64_t stop_token_id : ordered_stop_token_ids)
            stop_token_ids.insert(stop_token_id);

        if (eos_token_id == -1) {
            eos_token_id = ordered_stop_token_ids[0];
        }
    }

    // note that echo is not present in HF GenerationConfig
    read_json_param(data, "echo", echo);
    // note that logprobs is not present in HF GenerationConfig
    read_json_param(data, "logprobs", logprobs);
    read_json_param(data, "top_logprobs", top_logprobs);
    read_json_param(data, "logprob_token_ids", logprob_token_ids);

    // penalties
    read_json_param(data, "repetition_penalty", repetition_penalty);
    // note that frequency_penalty is not present in HF GenerationConfig
    read_json_param(data, "frequency_penalty", frequency_penalty);
    // note that presence_penalty is not present in HF GenerationConfig
    read_json_param(data, "presence_penalty", presence_penalty);

    // beam search
    read_json_param(data, "num_beam_groups", num_beam_groups);
    read_json_param(data, "num_beams", num_beams);
    read_json_param(data, "diversity_penalty", diversity_penalty);
    read_json_param(data, "length_penalty", length_penalty);
    read_json_param(data, "num_return_sequences", num_return_sequences);
    read_json_param(data, "no_repeat_ngram_size", no_repeat_ngram_size);

    if (data.contains("early_stopping")) {
        auto field_type = data["early_stopping"].type();
        if (field_type == nlohmann::json::value_t::string && data["early_stopping"] == "never") {
            stop_criteria = StopCriteria::NEVER;
        } else if (field_type == nlohmann::json::value_t::boolean && data["early_stopping"] == true) {
            stop_criteria = StopCriteria::EARLY;
        } else if (field_type == nlohmann::json::value_t::boolean && data["early_stopping"] == false) {
            stop_criteria = StopCriteria::HEURISTIC;
        }
    }

    // multinomial
    read_json_param(data, "do_sample", do_sample);
    read_json_param(data, "temperature", temperature);
    read_json_param(data, "top_p", top_p);
    read_json_param(data, "top_k", top_k);
    read_json_param(data, "min_p", min_p);

    // assistant generation
    read_json_param(data, "assistant_confidence_threshold", assistant_confidence_threshold);
    if (data.contains("num_assistant_tokens")) {
        const auto& num_assistant_tokens_json = data["num_assistant_tokens"];
        if (num_assistant_tokens_json.is_null()) {
            num_assistant_tokens = std::nullopt;
        } else {
            OPENVINO_ASSERT(num_assistant_tokens_json.is_number_integer(),
                            "Invalid generation_config.json: num_assistant_tokens must be an integer or null, got ",
                            num_assistant_tokens_json.type_name());
            size_t num_assistant_tokens_value = 0;
            read_json_param(data, "num_assistant_tokens", num_assistant_tokens_value);
            num_assistant_tokens = num_assistant_tokens_value;
        }
    }
    read_json_param(data, "max_ngram_size", max_ngram_size);

    // tree search
    read_json_param(data, "branching_factor", branching_factor);
    read_json_param(data, "tree_depth", tree_depth);

    // append EOS to stop_token_ids
    if (eos_token_id != -1)
        set_eos_token_id(eos_token_id);
}

void GenerationConfig::set_eos_token_id(size_t tokenizer_eos_token_id) {
    eos_token_id = tokenizer_eos_token_id;
    stop_token_ids.insert(eos_token_id);
}

void GenerationConfig::update_generation_config(const ov::AnyMap& properties) {
    using utils::read_anymap_param;

    // stop conditions
    read_anymap_param(properties, "eos_token_id", eos_token_id);
    read_anymap_param(properties, "max_new_tokens", max_new_tokens);
    read_anymap_param(properties, "max_length", max_length);
    read_anymap_param(properties, "ignore_eos", ignore_eos);
    read_anymap_param(properties, "min_new_tokens", min_new_tokens);
    read_anymap_param(properties, "stop_strings", stop_strings);
    read_anymap_param(properties, "include_stop_str_in_output", include_stop_str_in_output);
    read_anymap_param(properties, "stop_token_ids", stop_token_ids);
    if (eos_token_id != -1) {
        set_eos_token_id(eos_token_id);
    }

    // generic
    read_anymap_param(properties, "echo", echo);
    read_anymap_param(properties, "logprobs", logprobs);
    read_anymap_param(properties, "top_logprobs", top_logprobs);
    read_anymap_param(properties, "logprob_token_ids", logprob_token_ids);
    read_anymap_param(properties, "num_return_sequences", num_return_sequences);
    read_anymap_param(properties, "adapters", adapters);
    read_anymap_param(properties, "apply_chat_template", apply_chat_template);
    read_anymap_param(properties, "return_omni_outputs", return_omni_outputs);
    read_anymap_param(properties, "stream_text2speech", stream_text2speech);

    // penalties
    read_anymap_param(properties, "frequency_penalty", frequency_penalty);
    read_anymap_param(properties, "presence_penalty", presence_penalty);
    read_anymap_param(properties, "repetition_penalty", repetition_penalty);

    // beam search
    read_anymap_param(properties, "num_beam_groups", num_beam_groups);
    read_anymap_param(properties, "num_beams", num_beams);
    read_anymap_param(properties, "diversity_penalty", diversity_penalty);
    read_anymap_param(properties, "length_penalty", length_penalty);
    read_anymap_param(properties, "stop_criteria", stop_criteria);
    read_anymap_param(properties, "no_repeat_ngram_size", no_repeat_ngram_size);

    // multinomial
    read_anymap_param(properties, "do_sample", do_sample);
    read_anymap_param(properties, "temperature", temperature);
    read_anymap_param(properties, "top_p", top_p);
    read_anymap_param(properties, "top_k", top_k);
    read_anymap_param(properties, "min_p", min_p);
    // TODO: add support of 'generator' property similar to Image generation
    read_anymap_param(properties, "rng_seed", rng_seed);

    // assistant generation
    read_anymap_param(properties, "assistant_confidence_threshold", assistant_confidence_threshold);
    read_anymap_param(properties, "num_assistant_tokens", num_assistant_tokens);
    read_anymap_param(properties, "max_ngram_size", max_ngram_size);

    // Structured output
    read_anymap_param(properties, "structured_output_config", structured_output_config);
    read_anymap_param(properties, "reasoning_config", reasoning_config);
    read_anymap_param(properties, "parsers", parsers);

    // Guard
    if (auto it = properties.find(ov::genai::guard.name()); it != properties.end()) {
        guard = it->second.empty() ? nullptr : it->second.as<std::shared_ptr<Guard>>();
    }
    if (auto it = properties.find(ov::genai::guard_config.name()); it != properties.end()) {
        guard_config = it->second.empty() ? GuardConfig{} : it->second.as<GuardConfig>();
    }

    // CDPruner
    read_anymap_param(properties, "pruning_ratio", pruning_ratio);
    read_anymap_param(properties, "relevance_weight", relevance_weight);

    // tree search
    read_anymap_param(properties, "branching_factor", branching_factor);
    read_anymap_param(properties, "tree_depth", tree_depth);
}


StructuralTagItem::StructuralTagItem(const ov::AnyMap& properties) {
    update_config(properties);
}

void StructuralTagItem::update_config(const ov::AnyMap& properties) {
    using utils::read_anymap_param;

    read_anymap_param(properties, "begin", begin);
    read_anymap_param(properties, "schema", schema);
    read_anymap_param(properties, "end", end);
}


std::string StructuralTagItem::to_string() const {
    return "StructuralTagItem(begin=" + begin +
           ", schema=" + schema +
           ", end=" + end + ")";
}


StructuralTagsConfig::StructuralTagsConfig(const ov::AnyMap& properties) {
    update_config(properties);
}


void StructuralTagsConfig::update_config(const ov::AnyMap& properties) {
    using utils::read_anymap_param;

    read_anymap_param(properties, "structural_tags", structural_tags);
    read_anymap_param(properties, "triggers", triggers);
}


std::string StructuralTagsConfig::to_string() const {
    std::ostringstream tags_repr;
    tags_repr << "[";
    for (auto it = structural_tags.begin(); it != structural_tags.end(); ++it) {
        if (it != structural_tags.begin()) tags_repr << ", ";
        tags_repr << it->to_string();
    }
    tags_repr << "]";

    std::ostringstream triggers_repr;
    triggers_repr << "[";
    for (auto it = triggers.begin(); it != triggers.end(); ++it) {
        if (it != triggers.begin()) triggers_repr << ", ";
        triggers_repr << *it;
    }
    triggers_repr << "]";

    return "StructuralTagsConfig(structural_tags=" + tags_repr.str() +
           ", triggers=" + triggers_repr.str() + ")";
}

std::string StructuralTagsConfig::to_json() const {
    std::vector<StructuredOutputConfig::Tag> tags;
    tags.reserve(structural_tags.size());
    for (const auto& tag : structural_tags) {
        tags.emplace_back(tag.begin, StructuredOutputConfig::JSONSchema{tag.schema}, tag.end);
    }
    return StructuredOutputConfig::TriggeredTags(triggers, tags, false, false).to_json();
}

StructuredOutputConfig::StructuredOutputConfig(const ov::AnyMap& properties) {
    update_config(properties);
    validate();
}

void StructuredOutputConfig::update_config(const ov::AnyMap& properties) {
    using utils::read_anymap_param;

    read_anymap_param(properties, "json_schema", json_schema);
    read_anymap_param(properties, "regex", regex);
    read_anymap_param(properties, "grammar", grammar);
    read_anymap_param(properties, "structural_tags_config", structural_tags_config);
    read_anymap_param(properties, "compound_grammar", compound_grammar);
    read_anymap_param(properties, "backend", backend);
}

size_t GenerationConfig::get_max_new_tokens(size_t prompt_length) const {
    // max_new_tokens has priority over max_length, only if max_new_tokens was not specified use max_length
    if (max_new_tokens != SIZE_MAX) {
        return max_new_tokens;
    } else {
        OPENVINO_ASSERT(max_length > prompt_length, "Internal error: generation_config.max_length should be bigger than number of prompt tokens");
        return max_length - prompt_length;
    }
}

bool GenerationConfig::is_greedy_decoding() const {
    return !do_sample && !is_beam_search() && !is_tree_search();
}

bool GenerationConfig::is_beam_search() const {
    return num_beams > 1;
}

bool GenerationConfig::is_tree_search() const {
    return tree_depth > 0;
}

bool GenerationConfig::is_multinomial() const {
    return do_sample;
}

bool GenerationConfig::is_assisting_generation() const {
    return assistant_confidence_threshold > 0 || (num_assistant_tokens.has_value() && num_assistant_tokens.value() > 0);
}

bool GenerationConfig::is_structured_output_generation() const {
    return structured_output_config.has_value();
}

bool GenerationConfig::is_prompt_lookup() const {
    return max_ngram_size > 0 && num_assistant_tokens.has_value() && num_assistant_tokens.value() > 0;
}

void GenerationConfig::validate() const {
    OPENVINO_ASSERT(num_return_sequences > 0, "num_return_sequences must be greater than 0");

    // LLMPipeline::generate() takes the guard off the config before the pipelines validate it.
    OPENVINO_ASSERT(!guard, "'guard' is only supported by LLMPipeline::generate()");

    // Stop conditions

    OPENVINO_ASSERT(eos_token_id == -1 || stop_token_ids.find(eos_token_id) != stop_token_ids.end(),
        "'stop_token_ids' must contain 'eos_token_id'. Please, call 'set_eos_token_id' with 'eos_token_id' value");

    auto stop_token_ids_it = std::find_if(stop_token_ids.begin(), stop_token_ids.end(), [] (int64_t stop_token_id) -> bool {
        return stop_token_id < 0;
    });
    OPENVINO_ASSERT(stop_token_ids_it == stop_token_ids.end(), "'stop_token_ids' must be non-negative, but it contains a value ", *stop_token_ids_it);

    OPENVINO_ASSERT(!ignore_eos || max_new_tokens != SIZE_MAX || max_length != SIZE_MAX,
                    "ignore_eos is true, in this case either 'max_new_tokens', or 'max_length' should be defined.");

    OPENVINO_ASSERT(eos_token_id != -1 || !stop_token_ids.empty() || !stop_strings.empty() || max_new_tokens != SIZE_MAX || max_length != SIZE_MAX,
                    "Either 'eos_token_id', or 'stop_token_ids', or 'stop_strings', or 'max_new_tokens', or 'max_length' should be defined.");

    OPENVINO_ASSERT(max_new_tokens > 0 || (max_new_tokens == 0 && echo), "'max_new_tokens' must be greater than 0, if `echo` is set, 0 is also accepted");
    OPENVINO_ASSERT(min_new_tokens <= max_new_tokens, "min_new_tokens must be less or equal max_new_tokens");

    // Sampling strategies

    OPENVINO_ASSERT(num_return_sequences == 1 || (is_multinomial() || is_beam_search()), 
        "'num_return_sequences' can be more than 1 only in case of beam search or multinomial sampling, but got ", num_return_sequences);

    if (top_logprobs > 0 || !logprob_token_ids.empty()) {
        OPENVINO_ASSERT(is_greedy_decoding() || is_multinomial(),
            "'top_logprobs' and 'logprob_token_ids' are supported for greedy and multinomial decoding only");
        OPENVINO_ASSERT(!is_assisting_generation(),
            "'top_logprobs' and 'logprob_token_ids' are not supported with assisting generation");
        OPENVINO_ASSERT(!echo, "'top_logprobs' and 'logprob_token_ids' are not supported with 'echo'");
    }

    // generic penalties, but not supported by beam search currently
    if (!is_beam_search()) {
        OPENVINO_ASSERT(frequency_penalty >= -2.0f && frequency_penalty <= 2.0f, "'frequency_penalty' penalty must be within [-2.0; 2.0], but got ", frequency_penalty);
        OPENVINO_ASSERT(presence_penalty >= -2.0f && presence_penalty <= 2.0f, "'presence_penalty' penalty must be within [-2.0; 2.0], but got ", presence_penalty);
        OPENVINO_ASSERT(repetition_penalty > 0.0f, "'repetition_penalty' must be a strictly positive float, but got ", repetition_penalty);
    } else {
        OPENVINO_ASSERT(frequency_penalty == 0.0f, "'frequency_penalty' is not currently supported by beam search and should be 0.0f, but got ", frequency_penalty);
        OPENVINO_ASSERT(presence_penalty == 0.0f, "'presence_penalty' is not currently supported by beam search and should be 0.0f, but got ", presence_penalty);
        OPENVINO_ASSERT(repetition_penalty == 1.0f, "'repetition_penalty' is not currently supported by beam search and should be 1.0f, but got ", repetition_penalty);
    }

    // beam search penalties: NaN or inf would otherwise turn beam scores into NaN
    OPENVINO_ASSERT(std::isfinite(length_penalty), "'length_penalty' must be a finite float, but got ", length_penalty);
    OPENVINO_ASSERT(std::isfinite(diversity_penalty), "'diversity_penalty' must be a finite float, but got ", diversity_penalty);

    if (is_multinomial()) {
        OPENVINO_ASSERT(top_p > 0 && top_p <= 1.0f, "When 'do_sample' is true, top_p must be a positive float > 0.0 and <= 1.0, but got ", top_p);
        OPENVINO_ASSERT(temperature > 0, "When 'do_sample' is true, temperature must be a strictly positive float, but got ", temperature);
        OPENVINO_ASSERT(min_p >= 0.0f && min_p < 1.0f, "When 'do_sample' is true, min_p must be in [0.0, 1.0), but got ", min_p);
    } else {
        // parameters requiring multinomial
        // OPENVINO_ASSERT(top_k == std::numeric_limits<size_t>::max(), "When 'do_sample' is false, top_k must be max of size_t, but got ", top_k);
        // OPENVINO_ASSERT(top_p == 1.0f, "When 'do_sample' is false, top_p must be 1.0f, but got ", top_p);
        // OPENVINO_ASSERT(temperature == 1.0f, "When 'do_sample' is false, temperature must be a 1.0f, but got ", temperature);
    }

    if (is_beam_search()) {
        OPENVINO_ASSERT(num_beam_groups > 0, "'num_beam_groups' must be greater than 0, but got ", num_beam_groups);
        OPENVINO_ASSERT(num_beams % num_beam_groups == 0, "'num_beams' (", num_beams, ") should be divisible by 'num_beam_groups' (", num_beam_groups, ")");
        OPENVINO_ASSERT(num_beams >= num_return_sequences, "'num_beams' (", num_beams, ") must be greater equal than 'num_return_sequences' (", num_return_sequences, ")");

        OPENVINO_ASSERT(!do_sample,
                        "Beam search with sampling is not supported yet. "
                        "Please either set do_sample=false to use beam search "
                        "or set num_beams=1 if you wish to use multinomial sampling.");

        OPENVINO_ASSERT(no_repeat_ngram_size > 0, "'no_repeat_ngram_size' must be positive");
        if (num_beam_groups > 1) {
            OPENVINO_ASSERT(diversity_penalty != 0.0f, "For grouped beam search 'diversity_penalty' should not be zero, otherwise it falls back to non-grouped beam search");
        } else {
            OPENVINO_ASSERT(diversity_penalty == 0.0f, "For beam search 'diversity_penalty' is applicable only when grouped beam search is used, but got 'num_beam_groups' == 1");
        }
    } else {
        // parameters requiring beam search
        // OPENVINO_ASSERT(num_beam_groups == 1, "'num_beam_groups' is supported by beam search only and should be 1 otherwise, but got ", num_beam_groups);
        // OPENVINO_ASSERT(no_repeat_ngram_size == std::numeric_limits<size_t>::max(), "'no_repeat_ngram_size' is supported only by beam search, otherwise should be set to max of size_t, but got ", no_repeat_ngram_size);
        // OPENVINO_ASSERT(diversity_penalty == 0.0f, "'diversity_penalty' is set to ", diversity_penalty, " (default is 0.0f), which is supported only by beam search sampling");
        // OPENVINO_ASSERT(length_penalty == 1.0f, "'length_penalty' is set to ", length_penalty, " (default is 1.0f), which is supported only by beam search sampling");
    }

    OPENVINO_ASSERT(!num_assistant_tokens.has_value() || num_assistant_tokens.value() <= 100,
                    "'num_assistant_tokens' must be less than or equal to 100, but got ",
                    num_assistant_tokens.value());

    // tree search (EAGLE)
    if (is_tree_search()) {
        OPENVINO_ASSERT(!do_sample,
                        "Tree search (EAGLE) is incompatible with do_sample=true; "
                        "set tree_depth=0 or do_sample=false");
        OPENVINO_ASSERT(num_beams == 1,
                        "Tree search (EAGLE) is incompatible with beam search; "
                        "set tree_depth=0 or num_beams=1");
        OPENVINO_ASSERT(branching_factor > 0,
                        "'branching_factor' must be > 0 when tree search is enabled, but got ",
                        branching_factor);
        OPENVINO_ASSERT(num_assistant_tokens.has_value(),
                        "'num_assistant_tokens' must be set when tree search is enabled.");
        OPENVINO_ASSERT(
            num_assistant_tokens.value() > 0,
            "'num_assistant_tokens' must be > 0 when tree search is enabled, but got ",
            num_assistant_tokens.value());
        OPENVINO_ASSERT(num_assistant_tokens.value() >= tree_depth,
                        "'num_assistant_tokens' (",
                        num_assistant_tokens.value(),
                        ") must be >= 'tree_depth' (",
                        tree_depth,
                        ") to allow at least one node per draft layer");
    }

    // assistant generation

    // compared against a token probability, so values outside [0, 1] (and NaN) never behave as intended
    OPENVINO_ASSERT(assistant_confidence_threshold >= 0.0f && assistant_confidence_threshold <= 1.0f,
                    "'assistant_confidence_threshold' must be within [0.0; 1.0], but got ", assistant_confidence_threshold);

    if (is_assisting_generation()) {
        OPENVINO_ASSERT(!is_beam_search() && num_return_sequences == 1, "Beam search and parallel sampling are not compatible with assistant generation");
        OPENVINO_ASSERT(assistant_confidence_threshold == 0.0f || !num_assistant_tokens.has_value() || num_assistant_tokens.value() == 0,
                        "Parameters `assistant_confidence_threshold` and `num_assistant_tokens` are mutually exclusive in `GenerationConfig`");
    }

    if (!num_assistant_tokens.has_value() || num_assistant_tokens.value() == 0) {
        OPENVINO_ASSERT(max_ngram_size == 0, "'max_ngram_size' should be set to default value 0 when prompt lookup is disabled");
    }

    if(is_structured_output_generation()) {
        (*structured_output_config).validate();
    }

    // reasoning budget
    if (is_reasoning_budget_enabled()) {
        OPENVINO_ASSERT(reasoning_config->end_token_id >= 0,
                        "'reasoning_config.end_token_id' must be a non-negative token id, but got ",
                        reasoning_config->end_token_id);
        OPENVINO_ASSERT(reasoning_config->budget <= max_new_tokens,
                        "'reasoning_config.budget' must not exceed 'max_new_tokens' (", max_new_tokens,
                        "), but got ", reasoning_config->budget);
        OPENVINO_ASSERT(!is_beam_search(), "reasoning_config is not supported by beam search");
        OPENVINO_ASSERT(!is_tree_search(), "reasoning_config is not supported by tree search (EAGLE)");
        OPENVINO_ASSERT(!is_assisting_generation(), "reasoning_config is not supported by assistant generation");
    }
}

void StructuredOutputConfig::validate() const {
    auto& registry = StructuredOutputController::get_backend_registry();
    std::string backend_name = backend.has_value() ? *backend : StructuredOutputController::get_default_backend_name();
    std::string upper_name = backend_name;
    std::transform(upper_name.begin(), upper_name.end(), upper_name.begin(), [](unsigned char c){ return std::toupper(c); });

    OPENVINO_ASSERT(registry.find(backend_name) != registry.end(),
                    "Structured output backend '", backend_name, "' is not registered. "
                    "Please recompile with -DENABLE_" + upper_name + "=ON option to enable it.");

    OPENVINO_ASSERT(
        (json_schema.has_value() + regex.has_value() + grammar.has_value() + structural_tags_config.has_value() + compound_grammar.has_value()) == 1,
        "Only one of json, regex, grammar, structural_tags_config, or compound_grammar should be set in StructuredOutputConfig, but got: ",
        (json_schema.has_value() ? "json=" + *json_schema +", " : ""),
        (regex.has_value() ? "regex=" + *regex + ", " : ""),
        (grammar.has_value() ? "grammar=" + *grammar : ""),
        (structural_tags_config.has_value() ? "structural_tags_config=" + std::visit([](const auto& config) -> std::string {
            if constexpr (std::is_same_v<std::decay_t<decltype(config)>, StructuralTagsConfig>) {
                return config.to_string();
            } else {
                return StructuredOutputConfig::structural_tag_to_string(config);
            }
        }, *structural_tags_config) : ""),
        (compound_grammar.has_value() ? "compound_grammar=" + std::visit([](const auto& g) -> std::string {
            return StructuredOutputConfig::structural_tag_to_string(g);
        }, *compound_grammar) : "")
    );
}

void StructuredOutputConfig::validate(Tokenizer& tokenizer) const {
    validate();
    OPENVINO_ASSERT(tokenizer.m_pimpl != nullptr, "Tokenizer not initialized properly");
    tokenizer.m_pimpl->get_structured_output_controller()->validate_grammar(*this);
}


std::shared_ptr<ov::genai::StructuredOutputConfig::Concat>
operator+(const ov::genai::StructuredOutputConfig::StructuralTag& lhs,
          const ov::genai::StructuredOutputConfig::StructuralTag& rhs) {
    using SOC = ov::genai::StructuredOutputConfig;
    const auto lhs_concat = std::get_if<std::shared_ptr<SOC::Concat>>(&lhs);
    const auto rhs_concat = std::get_if<std::shared_ptr<SOC::Concat>>(&rhs);

    if (lhs_concat && *lhs_concat) {
        // lhs is a Concat
        if (rhs_concat && *rhs_concat) {
            // both are Concat: combine elements
            std::vector<SOC::StructuralTag> elems = (*lhs_concat)->elements;
            elems.insert(elems.end(), (*rhs_concat)->elements.begin(), (*rhs_concat)->elements.end());
            return std::make_shared<SOC::Concat>(elems);
        } else {
            // only lhs is Concat: append rhs
            std::vector<SOC::StructuralTag> elems = (*lhs_concat)->elements;
            elems.push_back(rhs);
            return std::make_shared<SOC::Concat>(elems);
        }
    } else if (rhs_concat && *rhs_concat) {
        // only rhs is Concat: prepend lhs
        std::vector<SOC::StructuralTag> elems;
        elems.push_back(lhs);
        elems.insert(elems.end(), (*rhs_concat)->elements.begin(), (*rhs_concat)->elements.end());
        return std::make_shared<SOC::Concat>(elems);
    } else {
        // neither is Concat: create binary Concat
        return std::make_shared<SOC::Concat>(lhs, rhs);
    }
}

std::shared_ptr<ov::genai::StructuredOutputConfig::Union>
operator|(const ov::genai::StructuredOutputConfig::StructuralTag& lhs,
          const ov::genai::StructuredOutputConfig::StructuralTag& rhs) {
    using SOC = ov::genai::StructuredOutputConfig;
    const auto lhs_union = std::get_if<std::shared_ptr<SOC::Union>>(&lhs);
    const auto rhs_union = std::get_if<std::shared_ptr<SOC::Union>>(&rhs);

    if (lhs_union && *lhs_union) {
        if (rhs_union && *rhs_union) {
            // both are Union: combine elements
            std::vector<SOC::StructuralTag> elems = (*lhs_union)->elements;
            elems.insert(elems.end(), (*rhs_union)->elements.begin(), (*rhs_union)->elements.end());
            return std::make_shared<SOC::Union>(elems);
        } else {
            // only lhs is Union: append rhs
            std::vector<SOC::StructuralTag> elems = (*lhs_union)->elements;
            elems.push_back(rhs);
            return std::make_shared<SOC::Union>(elems);
        }
    } else if (rhs_union && *rhs_union) {
        // only rhs is Union: prepend lhs
        std::vector<SOC::StructuralTag> elems;
        elems.push_back(lhs);
        elems.insert(elems.end(), (*rhs_union)->elements.begin(), (*rhs_union)->elements.end());
        return std::make_shared<SOC::Union>(elems);
    } else {
        // neither is Union: create binary Union
        return std::make_shared<SOC::Union>(lhs, rhs);
    }
}

}  // namespace genai
}  // namespace ov

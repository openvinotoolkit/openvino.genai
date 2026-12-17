// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <filesystem>
#include <pybind11/pybind11.h>
#include <pybind11/chrono.h>
#include <pybind11/stl.h>
#include <pybind11/stl_bind.h>
#include <pybind11/stl/filesystem.h>
#include <pybind11/functional.h>

#include "py_utils.hpp"

namespace py = pybind11;
namespace pyutils = ov::genai::pybind::utils;

using ov::genai::StopCriteria;
using ov::genai::CacheRetentionConfig;
using ov::genai::StructuralTagItem;
using ov::genai::StructuralTagsConfig;
using ov::genai::StructuredOutputConfig;
using ov::genai::GenerationConfig;

namespace {

auto stop_criteria_docstring =  R"(
    StopCriteria controls the stopping condition for grouped beam search.

    The following values are possible:
        "openvino_genai.StopCriteria.EARLY" stops as soon as there are `num_beams` complete candidates.
        "openvino_genai.StopCriteria.HEURISTIC" stops when is it unlikely to find better candidates.
        "openvino_genai.StopCriteria.NEVER" stops when there cannot be better candidates.
)";

auto structured_output_config_docstring = R"(
    Structure to keep generation config parameters for structured output generation.
    It is used to store the configuration for structured generation, which includes
    the JSON schema and other related parameters.

    Structured output parameters:
    json_schema:           if set, the output will be a JSON string constraint by the specified json-schema.
    regex:          if set, the output will be constraint by specified regex.
    grammar:        if set, the output will be constraint by specified EBNF grammar.
    structural_tags_config: if set, the output will be constraint by specified structural tags configuration.
    compound_grammar:
        if set, the output will be constraint by specified compound grammar.
        Compound grammar is a combination of multiple grammars that can be used to generate structured outputs.
        It allows for more complex and flexible structured output generation.
        The compound grammar a Union or Concat of several grammars, where each grammar can be a JSON schema, regex, EBNF, Union or Concat.
)";

auto regex_docstring = R"(
    Regex structural tag constrains output using a regular expression.
)";

auto jsonschema_docstring = R"(
    JSONSchema structural tag constrains output to a JSON document that
    must conform to the provided JSON Schema string.
)";

auto ebnf_docstring = R"(
    EBNF structural tag constrains output using an EBNF grammar.
)";

auto conststring_docstring = R"(
    ConstString structural tag forces the generator to produce exactly
    the provided constant string value.
)";

auto anytext_docstring = R"(
    AnyText structural tag allows any text for the portion of output
    covered by this tag.
)";

auto qwenxml_docstring = R"(
    QwenXMLParametersFormat instructs the generator to output an XML
    parameters block derived from the provided JSON schema. This is a
    specialized helper for Qwen-style XML parameter formatting.
)";

auto concat_docstring = R"(
    Concat composes multiple structural tags in sequence. Each element
    must be produced in the given order. Can be used indirectly with + operator.

    Example: Concat(ConstString("a"), ConstString("b")) produces "ab".
    ConstString("a") + ConstString("b") is equivalent.
)";

auto union_docstring = R"(
    Union composes multiple structural tags as alternatives. The
    model may produce any one of the provided elements. Can be used indirectly
    with | operator.
)";

auto tag_docstring = R"(
    Tag defines a begin/end wrapper with constrained inner content.

    The generator will output `begin`, then the `content` (a StructuralTag),
    and finally `end`.

    Example: Tag("<think>", AnyText(), "</think>") represents thinking portion of the model output.
)";

auto triggered_tags_docstring = R"(
    TriggeredTags associates a set of `triggers` with multiple `tags`.

    When the model generates any of the trigger strings the structured
    generation activates to produce configured tags. Flags allow requiring
    at least one tag and stopping structured generation after the first tag.
)";

auto tags_with_separator_docstring = R"(
    TagsWithSeparator configures generation of a sequence of tags
    separated by a fixed separator string.

    Can be used to produce repeated tagged elements like "<f>A</f>;<f>B</f>"
    where `separator`=";".
)";

auto structured_tags_config_docstring = R"(
    Configures structured output generation by combining regular sampling with structural tags.

    When the model generates a trigger string, it switches to structured output mode and produces output
    based on the defined structural tags. Afterward, regular sampling resumes.

    Example:
      - Trigger "<func=" activates tags with begin "<func=sum>" or "<func=multiply>".

    Note:
      - Simple triggers like "<" may activate structured output unexpectedly if present in regular text.
      - Very specific or long triggers may be difficult for the model to generate,
      so structured output may not be triggered.

    Parameters:
    structural_tags: List of StructuralTagItem objects defining structural tags.
    triggers:        List of strings that trigger structured output generation.
                     Triggers may match the beginning or part of a tag's begin string.
)";

auto structured_tags_item_docstring = R"(
    Structure to keep generation config parameters for structural tags in structured output generation.
    It is used to store the configuration for a single structural tag item, which includes the begin string,
    schema, and end string.

    Parameters:
    begin:  the string that marks the beginning of the structural tag.
    schema: the JSON schema that defines the structure of the tag.
    end:    the string that marks the end of the structural tag.
)";

} // namespace

char generation_config_docstring[] = R"(
    Structure to keep generation config parameters. For a selected method of decoding, only parameters from that group
    and generic parameters are used. For example, if do_sample is set to true, then only generic parameters and random sampling parameters will
    be used while greedy and beam search parameters will not affect decoding at all.

    Parameters:
    max_length:    the maximum length the generated tokens can have. Corresponds to the length of the input prompt +
                   max_new_tokens. Its effect is overridden by `max_new_tokens`, if also set.
    max_new_tokens: the maximum numbers of tokens to generate, excluding the number of tokens in the prompt. max_new_tokens has priority over max_length.
    min_new_tokens: set 0 probability for eos_token_id for the first eos_token_id generated tokens.
    ignore_eos:    if set to true, then generation will not stop even if <eos> token is met.
    eos_token_id:  token_id of <eos> (end of sentence)
    stop_strings: a set of strings that will cause pipeline to stop generating further tokens.
    include_stop_str_in_output: if set to true stop string that matched generation will be included in generation output (default: false)
    stop_token_ids: a set of tokens that will cause pipeline to stop generating further tokens.
    echo:           if set to true, the model will echo the prompt in the output.
    logprobs:       if greater than 0, the log-probability of each generated token is computed, if set to 0, logprobs are not computed and value 0.0 is returned.
                    Any logprobs > 1 is treated as logprobs == 1. The log-probabilities of other tokens are requested with top_logprobs and logprob_token_ids. (default: 0).
    top_logprobs:   the number of most likely tokens whose log-probabilities are returned for each generated token in the top_logprobs result field.
                    A value greater than or equal to the vocabulary size returns the whole vocabulary. (default: 0).
    logprob_token_ids: token ids whose log-probabilities are returned for each generated token in the token_id_logprobs result field. (default: empty).
                    top_logprobs and logprob_token_ids values are computed from the model output over the whole vocabulary, before penalties, temperature,
                    top_k, top_p and structured output constraints are applied. They don't depend on logprobs and can be set together.
                    Only generate() calls that return token ids and GenerationHandle return them, calls that return text raise an error.
                    They are supported for greedy and multinomial decoding, without echo and assisting generation.
    apply_chat_template: whether to apply chat_template for non-chat scenarios
    cache_retention: retention hint for the request's blocks in the prefix cache after it finishes, see CacheRetentionConfig.
                     Only supported by the continuous-batching backend. (default: None)
    stream_text2speech: if set to true, OmniPipeline streams the thinker's tokens and hidden states to the talker as they are
                        produced instead of handing over the whole sequence once text generation has finished, so speech starts
                        before the text is complete. Requires talker_speech_config.return_audio and the continuous-batching backend.
                        The generated text is unchanged, and with the same OmniTalkerSpeechConfig.rng_seed so is the waveform,
                        unless the thinker generates an <|im_start|> token. With stop_strings, a token reaches the talker only
                        once no stop string can remove it, which delays speech by the token length of the longest stop string.
                        Has no effect on LFM3-Omni: it has no talker and decodes speech together with the text.
                        (default: false)

    repetition_penalty: the parameter for repetition penalty. 1.0 means no penalty.
    presence_penalty: reduces absolute log prob if the token was generated at least once.
    frequency_penalty: reduces absolute log prob as many times as the token was generated.

    Beam search specific parameters:
    num_beams:         number of beams for beam search. 1 disables beam search.
    num_beam_groups:   number of groups to divide `num_beams` into in order to ensure diversity among different groups of beams.
    diversity_penalty: value is subtracted from a beam's score if it generates the same token as any beam from other group at a particular time.
    length_penalty:    exponential penalty to the length that is used with beam-based generation. It is applied as an exponent to
        the sequence length, which in turn is used to divide the score of the sequence. Since the score is the log
        likelihood of the sequence (i.e. negative), length_penalty > 0.0 promotes longer sequences, while
        length_penalty < 0.0 encourages shorter sequences.
    num_return_sequences: the number of sequences to return for grouped beam search decoding.
    no_repeat_ngram_size: if set to int > 0, all ngrams of that size can only occur once.
    stop_criteria:        controls the stopping condition for grouped beam search. It accepts the following values:
        "openvino_genai.StopCriteria.EARLY", where the generation stops as soon as there are `num_beams` complete candidates;
        "openvino_genai.StopCriteria.HEURISTIC" is applied and the generation stops when is it very unlikely to find better candidates;
        "openvino_genai.StopCriteria.NEVER", where the beam search procedure only stops when there cannot be better candidates (canonical beam search algorithm).

    Random sampling parameters:
    temperature:        the value used to modulate token probabilities for random sampling.
    top_p:              if set to float < 1, only the smallest set of most probable tokens with probabilities that add up to top_p or higher are kept for generation.
    top_k:              the number of highest probability vocabulary tokens to keep for top-k-filtering.
    do_sample:          whether or not to use multinomial random sampling that add up to `top_p` or higher are kept.
    num_return_sequences: the number of sequences to generate from a single prompt.

    Tree search parameters:
    branching_factor: number of top-k candidates selected per tree node and kept globally per tree layer.
    tree_depth:       lookahead depth of the candidate tree; the draft model runs `tree_depth` iterations.
    num_assistant_tokens (tree search): overall number of candidate (non-root) tokens submitted to the target model for
                                        verification. Total tree nodes = num_assistant_tokens + 1 (including root).
                                        Must not exceed 100. Larger values are rejected by validate().
)";

char cache_retention_config_docstring[] = R"(
    Retention hint for the prefix-cache blocks of a request (GenerationConfig.cache_retention).

    When the request finishes, each of its blocks that stays in the prefix cache (SchedulerConfig.enable_prefix_caching)
    gets a hold: a "keep this" note with an owner (scope), a priority and an expiry. A block can carry holds of several
    owners, for example a system prompt shared by several agents; it counts as its highest unexpired hold, or priority
    0 without any. When the cache needs a block, it overwrites the block with the lowest priority first, and the least
    recently released one among blocks of the same priority. A scope's holds can be changed or removed later with
    ContinuousBatchingPipeline.get_prefix_cache().

    The hint changes only which cached block is overwritten first. It never keeps a request from being scheduled and
    never preempts a running request. Only the continuous-batching backend supports it.

    A request without a hint adds a priority-0 hold, so it lifts a block that an earlier request hinted with a negative
    priority back to 0: a block that is used again is no longer overwritten first.

    A cancelled request adds no hold: cancelling means its context isn't needed. An agent that pauses, for example to
    wait for a tool, should let its request finish (e.g. with a tool call) so that the request's hint applies.

    Parameters:
    priority: larger values are kept longer. Negative values are overwritten before blocks without a hint, for example
              the last call of an agent that won't be resumed. (default: 0)
    ttl:      datetime.timedelta, how long the hold lasts after the request finishes; must not be negative. 0: the hold
              expires at once, so the request's context isn't protected ("no pin"). None: the hold doesn't expire, it
              lasts until the block is overwritten or the scope updates or releases it. Serving layers should set it
              for per-session hints, so contexts that are never resumed don't outrank newer ones indefinitely.
              (default: None)
    scope:    owner of the hold, for example an agent or session id. A block keeps one hold per scope; a later hold of
              the same scope replaces it, and PrefixCache.update_retention() / release_retention() change only this
              scope's holds. Empty: an anonymous hold that can't be changed and only expires. Scope names are not
              authenticated: a serving layer must keep the scopes of different tenants apart. (default: "")
)";

template <typename PyClass>
void add_grammar_operators(PyClass& py_cls) {
    py_cls
        .def("__add__", [](py::object self, py::object other) {
            return pyutils::py_obj_to_structural_tag(self) + pyutils::py_obj_to_structural_tag(other);
        })
        .def("__or__", [](py::object self, py::object other) {
            return pyutils::py_obj_to_structural_tag(self) | pyutils::py_obj_to_structural_tag(other);
        });
};

std::vector<StructuredOutputConfig::StructuralTag> collect_structural_tags(py::iterable elements,
                                                                           const char* context) {
    std::vector<StructuredOutputConfig::StructuralTag> tags;
    for (py::handle element : elements) {
        tags.emplace_back(pyutils::py_obj_to_structural_tag(
            py::reinterpret_borrow<py::object>(element)));
    }
    if (tags.size() < 2) {
        throw py::value_error(std::string(context) + " requires at least two elements");
    }
    return tags;
};

void init_generation_config(py::module_& m) {
    // Binding for StopCriteria
    py::enum_<StopCriteria>(m, "StopCriteria", stop_criteria_docstring)
        .value("EARLY", StopCriteria::EARLY)
        .value("HEURISTIC", StopCriteria::HEURISTIC)
        .value("NEVER", StopCriteria::NEVER);


    py::class_<StructuralTagItem>(m, "StructuralTagItem", structured_tags_item_docstring)
        .def(py::init<>())
        .def(py::init([](py::kwargs kwargs) {
            return StructuralTagItem(pyutils::kwargs_to_any_map(kwargs));
        }))
        .def_readwrite("begin", &StructuralTagItem::begin, "Begin string for Structural Tag Item")
        .def_readwrite("schema", &StructuralTagItem::schema, "Json schema for Structural Tag Item")
        .def_readwrite("end", &StructuralTagItem::end, "End string for Structural Tag Item")
        .def("__repr__",
            [](const StructuralTagItem &self) {
                return "StructuralTagItem(begin=" + py::repr(py::cast(self.begin)).cast<std::string>() +
                       ", schema=" + py::repr(py::cast(self.schema)).cast<std::string>() +
                       ", end=" + py::repr(py::cast(self.end)).cast<std::string>() + ")";
            }
        );


    py::class_<StructuralTagsConfig>(m, "StructuralTagsConfig", structured_tags_config_docstring)
        .def(py::init<>())
        .def(py::init([](py::kwargs kwargs) {
            return StructuralTagsConfig(pyutils::kwargs_to_any_map(kwargs));
        }))
        .def_readwrite("structural_tags", &StructuralTagsConfig::structural_tags, "List of structural tag items for structured output generation")
        .def_readwrite("triggers", &StructuralTagsConfig::triggers, "List of strings that will trigger generation of structured output")
        .def("__repr__",
            [](const StructuralTagsConfig &self) {
                return "StructuralTagsConfig(structural_tags=" + py::repr(py::cast(self.structural_tags)).cast<std::string>() +
                       ", triggers=" + py::repr(py::cast(self.triggers)).cast<std::string>() + ")";
            }
        );

    // Declaration should go ahead of definition of exact fields, if we don't do that and define right away
    // pybind11-stubgen generates not accurate signatures and shows warning/errors
    // because Concat/Union/StructuredOutputConfig use EBNF/JSONSchema/etc. which are not defined yet.
    auto structured_output_config = py::class_<StructuredOutputConfig>(m, "StructuredOutputConfig", structured_output_config_docstring);
    auto concat = py::class_<StructuredOutputConfig::Concat, std::shared_ptr<StructuredOutputConfig::Concat>>(structured_output_config, "Concat", concat_docstring);
    auto union_ = py::class_<StructuredOutputConfig::Union, std::shared_ptr<StructuredOutputConfig::Union>>(structured_output_config, "Union", union_docstring);
    auto tag = py::class_<StructuredOutputConfig::Tag, std::shared_ptr<StructuredOutputConfig::Tag>>(structured_output_config, "Tag", tag_docstring);
    auto triggered_tags = py::class_<StructuredOutputConfig::TriggeredTags, std::shared_ptr<StructuredOutputConfig::TriggeredTags>>(structured_output_config, "TriggeredTags", triggered_tags_docstring);
    auto tags_with_separator = py::class_<StructuredOutputConfig::TagsWithSeparator, std::shared_ptr<StructuredOutputConfig::TagsWithSeparator>>(structured_output_config, "TagsWithSeparator", tags_with_separator_docstring);

    auto regex = py::class_<StructuredOutputConfig::Regex>(structured_output_config, "Regex", regex_docstring)
        .def(py::init<const std::string&>())
        .def_readwrite("value", &StructuredOutputConfig::Regex::value)
        .def("__repr__", [](const StructuredOutputConfig::Regex& self) { return self.to_string(); });
    add_grammar_operators(regex);

    auto json_schema = py::class_<StructuredOutputConfig::JSONSchema>(structured_output_config, "JSONSchema", jsonschema_docstring)
        .def(py::init<const std::string&>())
        .def_readwrite("value", &StructuredOutputConfig::JSONSchema::value)
        .def("__repr__", [](const StructuredOutputConfig::JSONSchema& self) { return self.to_string(); });
    add_grammar_operators(json_schema);

    auto ebnf = py::class_<StructuredOutputConfig::EBNF>(structured_output_config, "EBNF", ebnf_docstring)
        .def(py::init<const std::string&>())
        .def_readwrite("value", &StructuredOutputConfig::EBNF::value)
        .def("__repr__", [](const StructuredOutputConfig::EBNF& self) { return self.to_string(); });
    add_grammar_operators(ebnf);

    auto const_string = py::class_<StructuredOutputConfig::ConstString>(structured_output_config, "ConstString", conststring_docstring)
        .def(py::init<const std::string&>())
        .def_readwrite("value", &StructuredOutputConfig::ConstString::value)
        .def("__repr__", [](const StructuredOutputConfig::ConstString& self) { return self.to_string(); });
    add_grammar_operators(const_string);

    auto any_text = py::class_<StructuredOutputConfig::AnyText>(structured_output_config, "AnyText", anytext_docstring)
        .def(py::init<>())
        .def("__repr__", [](const StructuredOutputConfig::AnyText& self) { return self.to_string(); });
    add_grammar_operators(any_text);

    auto qwen_xml = py::class_<StructuredOutputConfig::QwenXMLParametersFormat>(structured_output_config, "QwenXMLParametersFormat", qwenxml_docstring)
        .def(py::init<const std::string&>())
        .def_readwrite("json_schema", &StructuredOutputConfig::QwenXMLParametersFormat::json_schema)
        .def("__repr__", [](const StructuredOutputConfig::QwenXMLParametersFormat& self) { return self.to_string(); });
    add_grammar_operators(qwen_xml);

    concat
        .def(py::init([](py::iterable elements) {
            return std::make_shared<StructuredOutputConfig::Concat>(
                collect_structural_tags(elements, "StructuredOutputConfig.Concat"));
        }), py::arg("elements"))
        .def(py::init([](py::args args) {
            return std::make_shared<StructuredOutputConfig::Concat>(
                collect_structural_tags(py::reinterpret_borrow<py::iterable>(args),
                                        "StructuredOutputConfig.Concat"));
        }))
        .def_readwrite("elements", &StructuredOutputConfig::Concat::elements)
        .def("__repr__", [](const StructuredOutputConfig::Concat& self) { return self.to_string(); });
    add_grammar_operators(concat);

    union_
        .def(py::init([](py::iterable elements) {
            return std::make_shared<StructuredOutputConfig::Union>(
                collect_structural_tags(elements, "StructuredOutputConfig.Union"));
        }), py::arg("elements"))
        .def(py::init([](py::args args) {
            return std::make_shared<StructuredOutputConfig::Union>(
                collect_structural_tags(py::reinterpret_borrow<py::iterable>(args),
                                        "StructuredOutputConfig.Union"));
        }))
        .def_readwrite("elements", &StructuredOutputConfig::Union::elements)
        .def("__repr__", [](const StructuredOutputConfig::Union& self) { return self.to_string(); });
    add_grammar_operators(union_);

    tag
        .def(py::init<const std::string&, StructuredOutputConfig::StructuralTag, const std::string&>(),
             py::arg("begin"), py::arg("content"), py::arg("end"))
        .def_readwrite("begin", &StructuredOutputConfig::Tag::begin)
        .def_readwrite("content", &StructuredOutputConfig::Tag::content)
        .def_readwrite("end", &StructuredOutputConfig::Tag::end)
        .def("__repr__", [](const StructuredOutputConfig::Tag& self) { return self.to_string(); });
    add_grammar_operators(tag);

    triggered_tags
        .def(py::init<const std::vector<std::string>&, const std::vector<StructuredOutputConfig::Tag>&, bool, bool>(),
             py::arg("triggers"), py::arg("tags"), py::arg("at_least_one") = false, py::arg("stop_after_first") = false)
        .def_readwrite("triggers", &StructuredOutputConfig::TriggeredTags::triggers)
        .def_readwrite("tags", &StructuredOutputConfig::TriggeredTags::tags)
        .def_readwrite("at_least_one", &StructuredOutputConfig::TriggeredTags::at_least_one)
        .def_readwrite("stop_after_first", &StructuredOutputConfig::TriggeredTags::stop_after_first)
        .def("__repr__", [](const StructuredOutputConfig::TriggeredTags& self) { return self.to_string(); });
    add_grammar_operators(triggered_tags);

    tags_with_separator
        .def(py::init<const std::vector<StructuredOutputConfig::Tag>&, const std::string&, bool, bool>(),
             py::arg("tags"), py::arg("separator"), py::arg("at_least_one") = false, py::arg("stop_after_first") = false)
        .def_readwrite("tags", &StructuredOutputConfig::TagsWithSeparator::tags)
        .def_readwrite("separator", &StructuredOutputConfig::TagsWithSeparator::separator)
        .def_readwrite("at_least_one", &StructuredOutputConfig::TagsWithSeparator::at_least_one)
        .def_readwrite("stop_after_first", &StructuredOutputConfig::TagsWithSeparator::stop_after_first)
        .def("__repr__", [](const StructuredOutputConfig::TagsWithSeparator& self) { return self.to_string(); });
    add_grammar_operators(tags_with_separator);

    structured_output_config
        .def(py::init<>())
        .def(py::init([](py::kwargs kwargs) {
            return StructuredOutputConfig(pyutils::kwargs_to_any_map(kwargs));
        }))
        .def_readwrite("json_schema", &StructuredOutputConfig::json_schema, "JSON schema for structured output generation")
        .def_readwrite("regex", &StructuredOutputConfig::regex, "Regular expression for structured output generation")
        .def_readwrite("grammar", &StructuredOutputConfig::grammar, "Grammar for structured output generation")
        .def_property("structural_tags_config",
            [](const StructuredOutputConfig& self) -> py::object {
                if (!self.structural_tags_config.has_value()) {
                    return py::none();
                }
                return std::visit([](const auto& config) -> py::object {
                    return py::cast(config);
                }, *self.structural_tags_config);
            },
            [](StructuredOutputConfig& self, py::object value) {
                if (value.is_none()) {
                    self.structural_tags_config = std::nullopt;
                } else if (py::isinstance<StructuralTagsConfig>(value)) {
                    self.structural_tags_config = py::cast<StructuralTagsConfig>(value);
                } else if (py::isinstance<StructuredOutputConfig::Regex>(value)
                           || py::isinstance<StructuredOutputConfig::EBNF>(value)
                           || py::isinstance<StructuredOutputConfig::JSONSchema>(value)
                           || py::isinstance<StructuredOutputConfig::ConstString>(value)
                           || py::isinstance<py::str>(value)
                           || py::isinstance<StructuredOutputConfig::AnyText>(value)
                           || py::isinstance<StructuredOutputConfig::QwenXMLParametersFormat>(value)
                           || py::isinstance<StructuredOutputConfig::Union>(value)
                           || py::isinstance<StructuredOutputConfig::Concat>(value)
                           || py::isinstance<StructuredOutputConfig::Tag>(value)
                           || py::isinstance<StructuredOutputConfig::TriggeredTags>(value)
                           || py::isinstance<StructuredOutputConfig::TagsWithSeparator>(value)) {
                    self.structural_tags_config = pyutils::py_obj_to_structural_tag(value);
                } else {
                    throw py::type_error("structural_tags_config must be either StructuralTagsConfig or a StructuralTag (Regex, JSONSchema, EBNF, ConstString, AnyText, QwenXMLParametersFormat, Union, Concat, Tag, TriggeredTags, TagsWithSeparator or plain str)");
                }
            },
            "Configuration for structural tags in structured output generation (can be StructuralTagsConfig or StructuralTag)")
        .def_readwrite("compound_grammar", &StructuredOutputConfig::compound_grammar, "Compound grammar for structured output generation")
        .def("__repr__",
            [](const StructuredOutputConfig &self) {
                return "StructuredOutputConfig(json_schema=" + py::repr(py::cast(self.json_schema)).cast<std::string>() +
                       ", regex=" + py::repr(py::cast(self.regex)).cast<std::string>() +
                       ", grammar=" + py::repr(py::cast(self.grammar)).cast<std::string>() +
                       ", structural_tags_config=" + py::repr(py::cast(self.structural_tags_config)).cast<std::string>() +
                       ", compound_grammar=" + py::repr(py::cast(self.compound_grammar)).cast<std::string>() + ")";
            }
        );


    // Binding for ReasoningConfig
    auto reasoning_config_docstring = R"(
    Structure to configure the reasoning (thinking) budget.

    The budget counts every token generated by the model from the start of generation,
    NOT from the moment a reasoning-opening tag is detected: models exist that reason
    without emitting the opening tag (abliterated weights), and a prefilled closed
    reasoning block in the prompt does not stop such models from rambling. Counting
    from the start keeps the budget effective in all these cases.

    Semantics:
     - While the count of generated tokens is below `budget`, generation is untouched.
     - If the model emits `end_token_id` on its own (reasoning closed naturally),
       the transformer deactivates itself and never intervenes again.
     - When the count reaches `budget` and `end_token_id` has not been generated,
       all logits are suppressed except `end_token_id`: the reasoning section is
       force-closed and the model continues generating the visible answer normally.

    Parameters:
    budget:        maximum number of generated tokens allowed before the reasoning
                   section is force-closed. Must be > 0 and <= max_new_tokens.
    end_token_id:  token id that closes the reasoning section (e.g. the id of the
                   closing think tag). Must be >= 0.

    Example:
        config = ov_genai.GenerationConfig(max_new_tokens=8192)
        config.reasoning_config = ov_genai.ReasoningConfig(budget=4096, end_token_id=151658)
    )";
    py::class_<ov::genai::ReasoningConfig>(m, "ReasoningConfig", reasoning_config_docstring)
        .def(py::init<>())
        .def(py::init<size_t, int64_t>(), py::arg("budget"), py::arg("end_token_id"))
        .def_readwrite("budget", &ov::genai::ReasoningConfig::budget)
        .def_readwrite("end_token_id", &ov::genai::ReasoningConfig::end_token_id)
        .def("__eq__", [](const ov::genai::ReasoningConfig& self, const ov::genai::ReasoningConfig& other) { return self == other; })
        .def("__repr__", [](const ov::genai::ReasoningConfig& self) {
            return "ReasoningConfig(budget=" + std::to_string(self.budget)
                 + ", end_token_id=" + std::to_string(self.end_token_id) + ")";
        });

    py::class_<CacheRetentionConfig>(m, "CacheRetentionConfig", cache_retention_config_docstring)
        .def(py::init([](int64_t priority, std::optional<std::chrono::milliseconds> ttl, const std::string& scope) {
                 return CacheRetentionConfig{priority, ttl, scope};
             }),
             py::arg("priority") = 0,
             py::arg("ttl") = std::nullopt,
             py::arg("scope") = "")
        .def_readwrite("priority", &CacheRetentionConfig::priority)
        .def_readwrite("ttl", &CacheRetentionConfig::ttl)
        .def_readwrite("scope", &CacheRetentionConfig::scope)
        .def("__repr__", [](const CacheRetentionConfig& self) {
            return "CacheRetentionConfig(priority=" + std::to_string(self.priority) +
                   ", ttl=" + py::repr(py::cast(self.ttl)).cast<std::string>() +
                   ", scope=" + py::repr(py::cast(self.scope)).cast<std::string>() + ")";
        });

    // Binding for GenerationConfig
    py::class_<GenerationConfig>(m, "GenerationConfig", generation_config_docstring)
        .def(py::init<std::filesystem::path>(), py::arg("json_path"), "path where generation_config.json is stored")
        .def(py::init([](py::kwargs kwargs) { return pyutils::update_config_from_kwargs(GenerationConfig(), kwargs); }))
        .def_readwrite("max_new_tokens", &GenerationConfig::max_new_tokens)
        .def_readwrite("max_length", &GenerationConfig::max_length)
        .def_readwrite("ignore_eos", &GenerationConfig::ignore_eos)
        .def_readwrite("min_new_tokens", &GenerationConfig::min_new_tokens)
        .def_readwrite("num_beam_groups", &GenerationConfig::num_beam_groups)
        .def_readwrite("num_beams", &GenerationConfig::num_beams)
        .def_readwrite("diversity_penalty", &GenerationConfig::diversity_penalty)
        .def_readwrite("length_penalty", &GenerationConfig::length_penalty)
        .def_readwrite("num_return_sequences", &GenerationConfig::num_return_sequences)
        .def_readwrite("no_repeat_ngram_size", &GenerationConfig::no_repeat_ngram_size)
        .def_readwrite("stop_criteria", &GenerationConfig::stop_criteria)
        .def_readwrite("temperature", &GenerationConfig::temperature)
        .def_readwrite("top_p", &GenerationConfig::top_p)
        .def_readwrite("top_k", &GenerationConfig::top_k)
        .def_readwrite("min_p", &GenerationConfig::min_p)
        .def_readwrite("do_sample", &GenerationConfig::do_sample)
        .def_readwrite("repetition_penalty", &GenerationConfig::repetition_penalty)
        .def_readwrite("eos_token_id", &GenerationConfig::eos_token_id)
        .def_readwrite("presence_penalty", &GenerationConfig::presence_penalty)
        .def_readwrite("frequency_penalty", &GenerationConfig::frequency_penalty)
        .def_readwrite("pruning_ratio", &GenerationConfig::pruning_ratio)
        .def_readwrite("relevance_weight", &GenerationConfig::relevance_weight)
        .def_readwrite("rng_seed", &GenerationConfig::rng_seed)
        .def_readwrite("stop_strings", &GenerationConfig::stop_strings)
        .def_readwrite("echo", &GenerationConfig::echo)
        .def_readwrite("logprobs", &GenerationConfig::logprobs)
        .def_readwrite("top_logprobs", &GenerationConfig::top_logprobs)
        .def_readwrite("logprob_token_ids", &GenerationConfig::logprob_token_ids)
        .def_readwrite("assistant_confidence_threshold", &GenerationConfig::assistant_confidence_threshold)
        .def_readwrite("num_assistant_tokens", &GenerationConfig::num_assistant_tokens)
        .def_readwrite("max_ngram_size", &GenerationConfig::max_ngram_size)
        .def_readwrite("branching_factor", &GenerationConfig::branching_factor, "Number of branches (top-k) at each level of the candidate tree")
        .def_readwrite("tree_depth", &GenerationConfig::tree_depth, "Lookahead depth of the candidate tree")
        .def_readwrite("include_stop_str_in_output", &GenerationConfig::include_stop_str_in_output)
        .def_readwrite("stop_token_ids", &GenerationConfig::stop_token_ids)
        .def_readwrite("structured_output_config", &GenerationConfig::structured_output_config)
        .def_readwrite("reasoning_config", &GenerationConfig::reasoning_config)
        .def_readwrite("parsers", &GenerationConfig::parsers)
        .def_readwrite("adapters", &GenerationConfig::adapters)
        .def_readwrite("cache_retention", &GenerationConfig::cache_retention)
        .def_readwrite("apply_chat_template", &GenerationConfig::apply_chat_template)
        .def_readwrite("return_omni_outputs", &GenerationConfig::return_omni_outputs)
        .def_readwrite("stream_text2speech", &GenerationConfig::stream_text2speech)
        .def("set_eos_token_id", &GenerationConfig::set_eos_token_id, py::arg("tokenizer_eos_token_id"))
        .def("is_beam_search", &GenerationConfig::is_beam_search)
        .def("is_greedy_decoding", &GenerationConfig::is_greedy_decoding)
        .def("is_multinomial", &GenerationConfig::is_multinomial)
        .def("is_tree_search", &GenerationConfig::is_tree_search)
        .def("is_assisting_generation", &GenerationConfig::is_assisting_generation)
        .def("is_prompt_lookup", &GenerationConfig::is_prompt_lookup)
        .def("validate", &GenerationConfig::validate)
        .def("update_generation_config", [](
            ov::genai::GenerationConfig& config,
            const py::kwargs& kwargs) {
            config.update_generation_config(pyutils::kwargs_to_any_map(kwargs));
        });
   }

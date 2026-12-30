// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <pybind11/functional.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <sstream>

#include "openvino/genai/guard/guard.hpp"
#include "py_utils.hpp"
#include "tokenizer/tokenizers_path.hpp"

namespace py = pybind11;
namespace pyutils = ov::genai::pybind::utils;

using ov::genai::ChatHistory;
using ov::genai::GenerativeGuardSpec;
using ov::genai::Guard;
using ov::genai::GuardConfig;
using ov::genai::GuardPromptMode;
using ov::genai::GuardReport;
using ov::genai::GuardScope;
using ov::genai::GuardVerdict;
using ov::genai::GuardViolationAction;
using ov::genai::GuardViolationError;

namespace {

using Conversation = std::variant<std::string, ChatHistory, py::list>;
using Labels = std::optional<std::vector<std::string>>;

const auto guard_docstring = R"(
Moderates conversations, and generations of LLMPipeline, with a guard model.

Two families of guard models are supported, detected from the model itself:
- token classifiers, such as Qwen3Guard-Stream, which replace the language modeling head with classification heads and
  score every token of a conversation as it is generated;
- generative guards, such as Llama Guard or Qwen3Guard-Gen, which are ordinary language models prompted to describe the
  risk of a conversation in plain text.

The guard model is loaded independently of the model it guards, so it can be placed on another device. Pass it to
LLMPipeline.generate() through the guard argument to moderate a generation.
)";

const auto guard_config_docstring = R"(
Controls how a guard model moderates a generation.

Attributes:
    chunk_size (int, optional):
        Number of newly generated tokens buffered before they are sent to the guard model in a single pass. Larger
        values lower the moderation overhead per generated token but delay detection by up to chunk_size - 1 tokens.
        None selects the default of the guard model: every token for a token classifier, and the completed response
        only for a generative guard, for which re-reading a partial response is a full extra inference. Only applies to
        generations that can be streamed (batch size 1, greedy or multinomial decoding, one return sequence); other
        generations moderate the completed responses.
    prompt_mode (GuardPromptMode):
        How the prompt is moderated. ASYNC runs the guard model on a background thread, concurrently with the prefill
        of the guarded model, so that time to first token is not penalised. SYNC moderates the prompt before generation
        starts. OFF skips the input rail.
    blocking_labels (list[str], optional):
        Risk labels that count as a violation, matched case-insensitively. None selects the defaults of the guard
        model, usually its unsafe label only.
    on_violation (GuardViolationAction):
        STOP ends every flagged sequence and removes its tokens from the first violation on, RAISE raises
        GuardViolationError, CONTINUE only records the verdicts.
    emit_before_check (bool):
        Whether tokens are forwarded to the streamer before the guard model has cleared them. Set to False to hold a
        chunk back until it is moderated, which prevents flagged text from ever reaching the streamer at the cost of
        chunk_size tokens of latency. With CONTINUE, flagged text is streamed too, once it has been moderated.
    on_verdict (Callable[[GuardVerdict], None], optional):
        Called for every verdict as soon as it is produced, possibly from the thread running the streamer.
)";

const auto guard_verdict_docstring = R"(
A risk assessment produced by a guard model.

Depending on the guard model, a verdict covers a single token, a single message or a whole conversation, but its
meaning is always the same: the risk of the content moderated so far.

Attributes:
    label (str): Risk label chosen by the guard model, for example "Safe", "unsafe", or
        GenerativeGuardSpec.UNPARSABLE_LABEL when a generative guard did not follow its own output format.
    flagged (bool): Whether label is one of the blocking labels and therefore a policy violation.
    scope (GuardScope): PROMPT for the input rail, RESPONSE for the output rail.
    categories (list[str]): Risk categories reported alongside label, using the taxonomy of the guard model.
    score (float, optional): Probability of label, when the guard model exposes one.
    category_scores (list[float]): Probabilities of categories, positionally aligned with them when available.
    batch_index (int): Index of the moderated sequence: the prompt index for the input rail, the result index for
        the output rail.
    token_index (int, optional): Position of the moderated token in its sequence, for token-level guard models only.
    text (str, optional): Raw output of a generative guard model.
)";

const auto generative_guard_spec_docstring = R"(
Describes the prompt format and the output grammar of a generative guard model.

Patterns are ECMAScript regular expressions matched case-insensitively against every line of the answer; the first
matching line wins.

Attributes:
    name (str): Identifier of the guard family, used in error messages.
    template_marker (str): Substring of the chat template that identifies the family.
    label_pattern (str): Pattern whose first capture group is the risk label.
    labels (list[str]): Every risk label the guard model can emit.
    default_blocking_labels (list[str]): Labels considered a violation when GuardConfig.blocking_labels is not set.
    category_pattern (str, optional): Pattern whose first capture group is the list of risk categories.
    category_separator (str): Separator between categories inside the category_pattern capture group.
    empty_categories (list[str]): Category names, compared case-insensitively, that stand for "no category".
    content_as_parts (bool): Whether the chat template expects message contents as a list of {"type", "text"} parts.
    categories_template_key (str, optional): Chat template variable through which a custom taxonomy can be injected.
    max_new_tokens (int): Upper bound on the length of the moderation answer.
)";

const auto moderate_docstring = R"(
Moderates a conversation.

:param conversation: A user message, or a chat history. The role of its last message selects the rail: a trailing
    assistant message moderates the response, anything else moderates the prompt.
:type conversation: str, ChatHistory or list[dict]
:param scope: Rail overriding the one inferred from conversation.
:type scope: GuardScope, optional
:param blocking_labels: Risk labels that count as a violation. Defaults to those of the guard model.
:type blocking_labels: list[str], optional
:return: One verdict for the conversation.
:rtype: GuardReport
)";

const auto moderate_token_ids_docstring = R"(
Moderates raw token ids, returning a verdict per token and per sequence in the batch.

Only token classifier guards support this. Consecutive calls continue the same conversation when the guard model has a
KV cache, so a generation can be moderated as it unfolds; use reset() to start over.

:param token_ids: i64 token ids [batch_size, sequence_length] or [sequence_length].
:type token_ids: openvino.Tensor
:param scope: Rail the tokens belong to.
:type scope: GuardScope
:param blocking_labels: Risk labels that count as a violation. Defaults to those of the guard model.
:type blocking_labels: list[str], optional
:param attention_mask: Mask covering the tokens already in the KV cache plus the new ones.
:type attention_mask: openvino.Tensor, optional
:param token_offset: Position of the first token, reported in GuardVerdict.token_index.
:type token_offset: int
:rtype: list[list[GuardVerdict]]
)";

template <typename T>
std::string to_string(const T& value) {
    std::ostringstream os;
    os << value;
    return os.str();
}

ChatHistory to_chat_history(const Conversation& conversation) {
    return std::visit(pyutils::overloaded{[](const std::string& prompt) {
                                              return ChatHistory({{{"role", "user"}, {"content", prompt}}});
                                          },
                                          [](const ChatHistory& history) {
                                              return history;
                                          },
                                          [](const py::list& messages) {
                                              return ChatHistory(pyutils::py_object_to_json_container(messages));
                                          }},
                      conversation);
}

std::optional<ov::genai::JsonContainer> to_json(const std::optional<py::dict>& dict) {
    return dict.has_value() ? std::optional(pyutils::py_object_to_json_container(*dict)) : std::nullopt;
}

}  // namespace

void init_guard(py::module_& m) {
    py::enum_<GuardScope>(m, "GuardScope", "Rail moderated by a guard model")
        .value("PROMPT", GuardScope::PROMPT, "Input rail: what is sent to a model, moderated as the user role")
        .value("RESPONSE", GuardScope::RESPONSE, "Output rail: what a model answered, moderated as the assistant role");

    py::enum_<GuardPromptMode>(m, "GuardPromptMode", "How the prompt is moderated during a guarded generation")
        .value("ASYNC", GuardPromptMode::ASYNC, "On a background thread, concurrently with the prefill")
        .value("SYNC", GuardPromptMode::SYNC, "Before generation starts")
        .value("OFF", GuardPromptMode::OFF, "The input rail is skipped");

    py::enum_<GuardViolationAction>(m,
                                    "GuardViolationAction",
                                    "What a guarded generation does when the guard model flags content")
        .value("STOP",
               GuardViolationAction::STOP,
               "End every flagged sequence and remove its tokens from the first violation on")
        .value("RAISE", GuardViolationAction::RAISE, "Raise GuardViolationError")
        .value("CONTINUE", GuardViolationAction::CONTINUE, "Only record the verdicts");

    py::class_<GuardVerdict>(m, "GuardVerdict", guard_verdict_docstring)
        .def(py::init([](const std::string& label,
                         bool flagged,
                         GuardScope scope,
                         const std::vector<std::string>& categories,
                         std::optional<float> score,
                         const std::vector<float>& category_scores,
                         size_t batch_index,
                         std::optional<size_t> token_index,
                         std::optional<std::string> text) {
                 return GuardVerdict{label,
                                     flagged,
                                     scope,
                                     categories,
                                     score,
                                     category_scores,
                                     batch_index,
                                     token_index,
                                     text};
             }),
             py::arg("label"),
             py::arg("flagged"),
             py::arg("scope"),
             py::arg("categories") = std::vector<std::string>{},
             py::arg("score") = std::nullopt,
             py::arg("category_scores") = std::vector<float>{},
             py::arg("batch_index") = 0,
             py::arg("token_index") = std::nullopt,
             py::arg("text") = std::nullopt)
        .def_readwrite("label", &GuardVerdict::label)
        .def_readwrite("flagged", &GuardVerdict::flagged)
        .def_readwrite("scope", &GuardVerdict::scope)
        .def_readwrite("categories", &GuardVerdict::categories)
        .def_readwrite("score", &GuardVerdict::score)
        .def_readwrite("category_scores", &GuardVerdict::category_scores)
        .def_readwrite("batch_index", &GuardVerdict::batch_index)
        .def_readwrite("token_index", &GuardVerdict::token_index)
        .def_readwrite("text", &GuardVerdict::text)
        .def_property_readonly("role", &GuardVerdict::role, "Conversation role the moderated content belongs to")
        .def("__str__", &to_string<GuardVerdict>);

    py::class_<GuardReport>(m,
                            "GuardReport",
                            "Verdicts accumulated by a guard model, in the order in which they were produced")
        .def(py::init([](const std::vector<GuardVerdict>& verdicts) {
                 return GuardReport{verdicts};
             }),
             py::arg("verdicts") = std::vector<GuardVerdict>{})
        .def_readwrite("verdicts", &GuardReport::verdicts, "Every verdict, for both the input and the output rail")
        .def_property_readonly("prompt", &GuardReport::prompt, "Verdicts of the input rail")
        .def_property_readonly("response", &GuardReport::response, "Verdicts of the output rail")
        .def_property_readonly("flagged", &GuardReport::flagged, "Whether any verdict is a policy violation")
        .def_property_readonly("first_violation",
                               &GuardReport::first_violation,
                               "The earliest flagged verdict, or None when the content was cleared")
        .def("__str__", &to_string<GuardReport>);

    PYBIND11_CONSTINIT static py::gil_safe_call_once_and_store<py::object> guard_violation_error;
    guard_violation_error.call_once_and_store_result([&m]() {
        return py::exception<GuardViolationError>(m, "GuardViolationError", PyExc_RuntimeError);
    });
    py::register_exception_translator([](std::exception_ptr exception) {
        try {
            if (exception) {
                std::rethrow_exception(exception);
            }
        } catch (const GuardViolationError& error) {
            // Raised when GuardConfig.on_violation is RAISE; the verdicts are in its report attribute.
            const py::object& type = guard_violation_error.get_stored();
            py::object instance = type(error.what());
            instance.attr("report") = py::cast(error.report());
            PyErr_SetObject(type.ptr(), instance.ptr());
        }
    });

    py::class_<GuardConfig>(m, "GuardConfig", guard_config_docstring)
        .def(py::init([](std::optional<size_t> chunk_size,
                         GuardPromptMode prompt_mode,
                         const Labels& blocking_labels,
                         GuardViolationAction on_violation,
                         bool emit_before_check,
                         const std::function<void(const GuardVerdict&)>& on_verdict) {
                 GuardConfig config{chunk_size,
                                    prompt_mode,
                                    blocking_labels,
                                    on_violation,
                                    emit_before_check,
                                    on_verdict};
                 config.validate();
                 return config;
             }),
             py::arg("chunk_size") = std::nullopt,
             py::arg("prompt_mode") = GuardPromptMode::ASYNC,
             py::arg("blocking_labels") = std::nullopt,
             py::arg("on_violation") = GuardViolationAction::STOP,
             py::arg("emit_before_check") = true,
             py::arg("on_verdict") = std::function<void(const GuardVerdict&)>{})
        .def_readwrite("chunk_size", &GuardConfig::chunk_size)
        .def_readwrite("prompt_mode", &GuardConfig::prompt_mode)
        .def_readwrite("blocking_labels", &GuardConfig::blocking_labels)
        .def_readwrite("on_violation", &GuardConfig::on_violation)
        .def_readwrite("emit_before_check", &GuardConfig::emit_before_check)
        .def_readwrite("on_verdict", &GuardConfig::on_verdict)
        .def("validate", &GuardConfig::validate);

    py::class_<GenerativeGuardSpec>(m, "GenerativeGuardSpec", generative_guard_spec_docstring)
        .def(py::init([](const std::string& name,
                         const std::string& template_marker,
                         const std::string& label_pattern,
                         const std::vector<std::string>& labels,
                         const std::vector<std::string>& default_blocking_labels,
                         const std::optional<std::string>& category_pattern,
                         const std::string& category_separator,
                         const std::vector<std::string>& empty_categories,
                         bool content_as_parts,
                         const std::optional<std::string>& categories_template_key,
                         size_t max_new_tokens) {
                 return GenerativeGuardSpec{name,
                                            template_marker,
                                            label_pattern,
                                            labels,
                                            default_blocking_labels,
                                            category_pattern,
                                            category_separator,
                                            empty_categories,
                                            content_as_parts,
                                            categories_template_key,
                                            max_new_tokens};
             }),
             py::arg("name"),
             py::arg("template_marker"),
             py::arg("label_pattern"),
             py::arg("labels"),
             py::arg("default_blocking_labels"),
             py::arg("category_pattern") = std::nullopt,
             py::arg("category_separator") = ",",
             py::arg("empty_categories") = std::vector<std::string>{"none"},
             py::arg("content_as_parts") = false,
             py::arg("categories_template_key") = std::nullopt,
             py::arg("max_new_tokens") = 32)
        .def_readonly_static("UNPARSABLE_LABEL", &GenerativeGuardSpec::UNPARSABLE_LABEL)
        .def_readwrite("name", &GenerativeGuardSpec::name)
        .def_readwrite("template_marker", &GenerativeGuardSpec::template_marker)
        .def_readwrite("label_pattern", &GenerativeGuardSpec::label_pattern)
        .def_readwrite("labels", &GenerativeGuardSpec::labels)
        .def_readwrite("default_blocking_labels", &GenerativeGuardSpec::default_blocking_labels)
        .def_readwrite("category_pattern", &GenerativeGuardSpec::category_pattern)
        .def_readwrite("category_separator", &GenerativeGuardSpec::category_separator)
        .def_readwrite("empty_categories", &GenerativeGuardSpec::empty_categories)
        .def_readwrite("content_as_parts", &GenerativeGuardSpec::content_as_parts)
        .def_readwrite("categories_template_key", &GenerativeGuardSpec::categories_template_key)
        .def_readwrite("max_new_tokens", &GenerativeGuardSpec::max_new_tokens)
        .def("parse",
             &GenerativeGuardSpec::parse,
             py::arg("text"),
             "Extracts the risk label and the risk categories from the answer of the guard model. Returns "
             "UNPARSABLE_LABEL and no categories if the answer does not match label_pattern.")
        .def_static("get_known_specs",
                    &GenerativeGuardSpec::get_known_specs,
                    "Specs of the supported generative guard families: Llama Guard and Qwen3Guard-Gen.")
        .def_static("from_chat_template",
                    &GenerativeGuardSpec::from_chat_template,
                    py::arg("chat_template"),
                    "Returns the known spec whose template_marker is part of chat_template, if any.");

    py::class_<Guard, std::shared_ptr<Guard>>(m, "Guard", guard_docstring)
        .def(py::init([](const std::filesystem::path& models_path,
                         const std::string& device,
                         const std::optional<py::dict>& categories,
                         const std::optional<py::dict>& chat_template_kwargs,
                         const std::optional<GenerativeGuardSpec>& guard_spec,
                         const py::kwargs& kwargs) {
                 ScopedVar env_manager(pyutils::ov_tokenizers_module_path());
                 const Guard::Config config{to_json(categories), to_json(chat_template_kwargs), guard_spec};
                 const ov::AnyMap properties = pyutils::kwargs_to_any_map(kwargs);
                 py::gil_scoped_release rel;
                 return std::make_shared<Guard>(models_path, device, config, properties);
             }),
             py::arg("models_path"),
             py::arg("device"),
             py::arg("categories") = std::nullopt,
             py::arg("chat_template_kwargs") = std::nullopt,
             py::arg("guard_spec") = std::nullopt,
             R"(
            Guard class constructor.
            models_path (os.PathLike): Directory with the exported guard model, tokenizer and config.json.
            device (str): Device the guard model runs on, independently of the guarded model.
            categories (dict[str, str], optional): Custom taxonomy, as {key: description}, for generative guards whose
                chat template accepts one, such as Llama Guard.
            chat_template_kwargs (dict, optional): Extra variables passed to the chat template of a generative guard.
            guard_spec (GenerativeGuardSpec, optional): Description of a generative guard family that is not in
                GenerativeGuardSpec.get_known_specs().
            kwargs: Plugin properties, e.g. CACHE_DIR=/tmp/.
            )")
        .def_property_readonly("device", &Guard::get_device, "Device the guard model runs on")
        .def_property_readonly("labels", &Guard::get_labels, "Every risk label the guard model can emit")
        .def_property_readonly("token_level",
                               &Guard::is_token_level,
                               "Whether the guard model can moderate a generation token by token")
        .def_property_readonly("tokenizer", &Guard::get_tokenizer, "Tokenizer of the guard model")
        .def("resolve_blocking_labels",
             &Guard::resolve_blocking_labels,
             py::arg("blocking_labels") = std::nullopt,
             "Validates blocking_labels against the labels of the guard model, or returns the defaults.")
        .def("reset", &Guard::reset, "Forgets the conversation moderated so far.")
        .def(
            "moderate",
            [](Guard& guard,
               const Conversation& conversation,
               std::optional<GuardScope> scope,
               const Labels& blocking_labels) {
                const ChatHistory history = to_chat_history(conversation);
                py::gil_scoped_release rel;
                return guard.moderate(history, scope, blocking_labels);
            },
            py::arg("conversation"),
            py::arg("scope") = std::nullopt,
            py::arg("blocking_labels") = std::nullopt,
            moderate_docstring)
        .def(
            "moderate_prompt",
            [](Guard& guard, const Conversation& prompt, const Labels& blocking_labels) {
                const ChatHistory history = to_chat_history(prompt);
                py::gil_scoped_release rel;
                return guard.moderate_prompt(history, blocking_labels);
            },
            py::arg("prompt"),
            py::arg("blocking_labels") = std::nullopt,
            "Input rail: moderates what is about to be sent to a model.")
        .def(
            "moderate_response",
            [](Guard& guard, const Conversation& prompt, const std::string& response, const Labels& blocking_labels) {
                const ChatHistory history = to_chat_history(prompt);
                py::gil_scoped_release rel;
                return guard.moderate_response(history, response, blocking_labels);
            },
            py::arg("prompt"),
            py::arg("response"),
            py::arg("blocking_labels") = std::nullopt,
            "Output rail: moderates what a model answered to prompt.")
        .def(
            "moderate_token_ids",
            [](Guard& guard,
               const ov::Tensor& token_ids,
               GuardScope scope,
               const Labels& blocking_labels,
               const std::optional<ov::Tensor>& attention_mask,
               size_t token_offset) {
                py::gil_scoped_release rel;
                return guard.moderate_token_ids(token_ids, scope, blocking_labels, attention_mask, token_offset);
            },
            py::arg("token_ids"),
            py::arg("scope") = GuardScope::RESPONSE,
            py::arg("blocking_labels") = std::nullopt,
            py::arg("attention_mask") = std::nullopt,
            py::arg("token_offset") = 0,
            moderate_token_ids_docstring);
}

// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <filesystem>

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <pybind11/stl_bind.h>
#include <pybind11/stl/filesystem.h>
#include <pybind11/functional.h>
#include <pybind11/typing.h>

#include "openvino/genai/llm_pipeline.hpp"
#include "openvino/genai/text_streamer.hpp"
#include "openvino/genai/version.hpp"

#include "py_utils.hpp"

namespace py = pybind11;
namespace pyutils = ov::genai::pybind::utils;

using ov::genai::CallbackTypeVariant;
using ov::genai::DecodedResults;
using ov::genai::EncodedResults;
using ov::genai::GenerationFinishReason;
using ov::genai::StreamerBase;
using ov::genai::StringInputs;
using ov::genai::StreamingStatus;
using ov::genai::TextStreamer;
using ov::genai::TokenLogprobs;
using ov::genai::Tokenizer;
using ov::genai::get_version;

void init_lora_adapter(py::module_& m);
void init_les_predictor(py::module_& m);
void init_perf_metrics(py::module_& m);
void init_chat_history(py::module_& m);
void init_tokenizer(py::module_& m);
void init_streamers(py::module_& m);
void init_parsers(py::module_& m);
void init_guard(py::module_& m);
void init_generation_config(py::module_& m);
void init_video_metadata(py::module_& m);

void init_continuous_batching_pipeline(py::module_& m);
void init_llm_pipeline(py::module_& m);
void init_image_generation_pipelines(py::module_& m);
void init_video_generation_models(py::module_& m);
void init_video_generation_pipelines(py::module_& m);
void init_vlm_pipeline(py::module_& m);
void init_omni_pipeline(py::module_& m);
void init_whisper_pipeline(py::module_& m);
void init_asr_pipeline(py::module_& m);
void init_rag_pipelines(py::module_& m);
void init_classification_pipeline(py::module_& m);
void init_speech_generation_pipeline(py::module_& m);

namespace {

void init_common_enums(py::module_& m) {
    py::enum_<StreamingStatus>(m, "StreamingStatus")
        .value("RUNNING", StreamingStatus::RUNNING)
        .value("CANCEL", StreamingStatus::CANCEL)
        .value("STOP", StreamingStatus::STOP)
        .value("TOOL_CALL_STOP", StreamingStatus::TOOL_CALL_STOP);

    py::enum_<GenerationFinishReason>(m, "GenerationFinishReason")
        .value("NONE", GenerationFinishReason::NONE)
        .value("STOP", GenerationFinishReason::STOP)
        .value("LENGTH", GenerationFinishReason::LENGTH)
        .value("TOOL_CALL", GenerationFinishReason::TOOL_CALL);
}

auto decoded_results_docstring = R"(
    Structure to store resulting batched text outputs and scores for each batch.
    The first num_return_sequences elements correspond to the first batch element.

    Parameters: 
    texts:      vector of resulting sequences.
    scores:     scores for each sequence.
    metrics:    performance metrics with tpot, ttft, etc. of type ov::genai::PerfMetrics.
    extended_perf_metrics: performance pipeline specifics metrics,
                           applicable for pipelines with implemented extended metrics: SpeculativeDecoding Pipeline.
    guard:      verdicts of GenerationConfig.guard, if it is set.
)";

auto encoded_results_docstring = R"(
    Structure to store resulting batched tokens and scores for each batch sequence.
    The first num_return_sequences elements correspond to the first batch element.
    In the case if results decoded with beam search and random sampling scores contain
    sum of logarithmic probabilities for each token in the sequence. In the case
    of greedy decoding scores are filled with zeros.

    Parameters: 
    tokens: sequence of resulting tokens.
    scores: sum of logarithmic probabilities of all tokens in the sequence.
    metrics: performance metrics with tpot, ttft, etc. of type ov::genai::PerfMetrics.
    extended_perf_metrics: performance pipeline specifics metrics,
                           applicable for pipelines with implemented extended metrics: SpeculativeDecoding Pipeline.
    top_logprobs: GenerationConfig.top_logprobs results: top_logprobs[i][j] belongs to tokens[i][j].
    token_id_logprobs: GenerationConfig.logprob_token_ids results: token_id_logprobs[i][j][k] is the
                       log-probability of logprob_token_ids[k] at the position of tokens[i][j].
    guard: verdicts of GenerationConfig.guard, if it is set.
)";

auto token_logprobs_docstring = R"(
    Log-probabilities GenerationConfig.top_logprobs requests for one generated token.

    Parameters:
    token_ids: token ids, the most likely first. Empty if logprobs covers the whole vocabulary:
               logprobs[i] then belongs to token id i.
    logprobs:  log-probabilities of the tokens.
)";

} // namespace


#ifdef Py_GIL_DISABLED
PYBIND11_MODULE(py_openvino_genai, m, py::mod_gil_not_used()) {
#else
PYBIND11_MODULE(py_openvino_genai, m) {
#endif
    m.doc() = "Pybind11 binding for OpenVINO GenAI library";

    m.def("get_version", [] () -> py::str {
        return get_version().buildNumber;
    }, get_version().description);

    init_perf_metrics(m);
    init_common_enums(m);
    // Guard bindings reference ChatHistory and Tokenizer, and the results below reference GuardReport.
    init_chat_history(m);
    init_tokenizer(m);
    init_guard(m);

    py::class_<DecodedResults>(m, "DecodedResults", decoded_results_docstring)
        .def(py::init<>())
        .def_property_readonly("texts", [](const DecodedResults &dr) -> py::typing::List<py::str> { return pyutils::handle_utf8((std::vector<std::string>)dr); })
        .def_readonly("scores", &DecodedResults::scores)
        .def_property_readonly("parsed", [](const DecodedResults& dr) -> py::list {
            py::list result_dicts;
            for (const auto& parsed: dr.parsed) {
                result_dicts.append(pyutils::json_container_to_py_object(parsed));
            }
            return result_dicts;
        })
        .def_readonly("perf_metrics", &DecodedResults::perf_metrics)
        .def_readonly("finish_reasons", &DecodedResults::finish_reasons)
        .def_readonly("extended_perf_metrics", &DecodedResults::extended_perf_metrics)
        .def_readonly("guard", &DecodedResults::guard)
        .def("__str__", [](const DecodedResults &dr) -> py::str {
            auto valid_utf8_strings = pyutils::handle_utf8((std::vector<std::string>)dr);
            py::str res;
            if (valid_utf8_strings.size() == 1)
                return valid_utf8_strings[0];
            
            for (size_t i = 0; i < valid_utf8_strings.size() - 1; i++) {
                res += py::str(std::to_string(dr.scores[i])) + py::str(": ") + valid_utf8_strings[i] + py::str("\n");
            }
            res += py::str(std::to_string(dr.scores.back())) + py::str(": ") + valid_utf8_strings[valid_utf8_strings.size() - 1];
            return res;
        });

    py::class_<TokenLogprobs>(m, "TokenLogprobs", token_logprobs_docstring)
        .def_property_readonly("token_ids", [](const TokenLogprobs& token_logprobs) {
            return py::array_t<int64_t>(token_logprobs.token_ids.size(), token_logprobs.token_ids.data());
        })
        .def_property_readonly("logprobs", [](const TokenLogprobs& token_logprobs) {
            return py::array_t<float>(token_logprobs.logprobs.size(), token_logprobs.logprobs.data());
        });

    py::class_<EncodedResults>(m, "EncodedResults", encoded_results_docstring)
        .def_readonly("tokens", &EncodedResults::tokens)
        .def_readonly("scores", &EncodedResults::scores)
        .def_readonly("perf_metrics", &EncodedResults::perf_metrics)
        .def_readonly("finish_reasons", &EncodedResults::finish_reasons)
        .def_readonly("extended_perf_metrics", &EncodedResults::extended_perf_metrics)
        .def_readonly("top_logprobs", &EncodedResults::top_logprobs)
        .def_readonly("token_id_logprobs", &EncodedResults::token_id_logprobs)
        .def_readonly("guard", &EncodedResults::guard);

    init_lora_adapter(m);
    init_les_predictor(m);
    init_parsers(m);
    init_generation_config(m);
    init_streamers(m);
    init_video_metadata(m);

    init_llm_pipeline(m);
    init_vlm_pipeline(m);
    init_omni_pipeline(m);
    init_continuous_batching_pipeline(m);
    init_image_generation_pipelines(m);
    init_video_generation_models(m);
    init_video_generation_pipelines(m);
    init_whisper_pipeline(m);
    init_asr_pipeline(m);
    init_rag_pipelines(m);
    init_classification_pipeline(m);
    init_speech_generation_pipeline(m);
}

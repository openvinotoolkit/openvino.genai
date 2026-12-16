// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <pybind11/functional.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>
#include <pybind11/stl_bind.h>

#include "bindings_utils.hpp"
#include "openvino/genai/automatic_speech_recognition/forced_aligner.hpp"
#include "openvino/genai/automatic_speech_recognition/generation_config.hpp"
#include "openvino/genai/automatic_speech_recognition/perf_metrics.hpp"
#include "openvino/genai/automatic_speech_recognition/pipeline.hpp"
#include "openvino/genai/automatic_speech_recognition/voice_activity_detector.hpp"
#include "py_utils.hpp"
#include "tokenizer/tokenizers_path.hpp"

namespace py = pybind11;
using ov::genai::ASRDecodedResultChunk;
using ov::genai::ASRDecodedResults;
using ov::genai::ASRForcedAligner;
using ov::genai::ASRGenerationConfig;
using ov::genai::ASRPerfMetrics;
using ov::genai::ASRPipeline;
using ov::genai::ASRRawPerfMetrics;
using ov::genai::ASRStreamingConfig;
using ov::genai::ASRStreamingResult;
using ov::genai::ASRStreamingSession;
using ov::genai::AudioInputs;
using ov::genai::GenerationConfig;
using ov::genai::PerfMetrics;
using ov::genai::SpeechTimestamp;
using ov::genai::StreamerBase;
using ov::genai::StreamerVariant;
using ov::genai::Tokenizer;
using ov::genai::VAD;

namespace pyutils = ov::genai::pybind::utils;
namespace common_utils = ov::genai::common_bindings::utils;

namespace {

auto asr_generate_docstring = R"(
    High level generate that receives raw speech as a single audio input or a batch of audio inputs and returns decoded output.
    The generation configuration applies to all audio inputs. Batch results are returned in input order.
    Batches must be non-empty. Models without batching support accept at most one audio input per call,
    either directly or as a batch of one.

    :param audio_inputs: a single audio input as a list of floats, or a non-empty list of such lists for a batch.
                         Each audio input is required to be normalized to near [-1, 1] range and have 16k Hz sampling rate.
    :type audio_inputs: list[float] | list[list[float]]

    :param generation_config: generation_config
    :type generation_config: ASRGenerationConfig

    :param streamer: streamer either as a callback or as a StreamerBase instance.
                     The callback receives decoded text and may return None or an integer StreamingStatus value.
                     Handling of stop statuses depends on the model. Streaming is not supported for batches larger than one.
    :type streamer: Callable[[str], int | None] | StreamerBase | None

    :param kwargs: arbitrary keyword arguments with keys corresponding to ASRGenerationConfig fields.
    :type kwargs: dict

    :return: return results in decoded form
    :rtype: ASRDecodedResults
)";

auto asr_decoded_results_docstring = R"(
    Structure to store resulting text outputs and scores.

    Parameters:
    texts:              vector of resulting sequences.
    scores:             scores for each sequence.
    languages:          language associated with each transcription. Each entry contains the detected language when
                        supported, or the requested language when generation forces one. An entry is empty when no
                        language was requested and the model does not support language identification, as with Fun-ASR.
    perf_metrics:       performance metrics with tpot, ttft, etc. of type ov::genai::ASRPerfMetrics.
    chunks:             optional chunks of resulting sequences with timestamps
    words:              optional chunks of resulting words with timestamps
    metadata:           optional model-specific metadata for each transcription.
                        Models without metadata support leave this unset (None in Python).
                        When present, metadata[i] corresponds to texts[i]. Each map holds
                        model-defined key/value metadata and may be empty when no metadata
                        is predicted.
)";

auto asr_decoded_result_chunk_docstring = R"(
    Structure to store decoded text with corresponding timestamps

    :param start_ts chunk start time in seconds
    :param end_ts   chunk end time in seconds
    :param text     chunk text
    :param token_ids token ids corresponding to the chunk text
)";

auto asr_streaming_config_docstring = R"(
    ASRStreamingConfig

    Parameters of an ASRStreamingSession.

    :param chunk_size_sec: Duration of new audio required before read() runs a decode pass, and the unit of the
                           chunk counts below. Must be > 0.
    :type chunk_size_sec: float

    :param window_max_chunk_num: Re-decode models: maximum audio window decoded per pass, in chunks.
                                 0 = unbounded. Must be 0 or greater than both window_rollback_chunk_num and
                                 warmup_pass_num.
    :type window_max_chunk_num: int

    :param window_rollback_chunk_num: Re-decode models: chunks of already decoded audio the window is trimmed back
                                      to when it exceeds window_max_chunk_num.
    :type window_rollback_chunk_num: int

    :param warmup_pass_num: Re-decode models: the first warmup_pass_num decode passes never commit text; the pass
                            right after also runs prefix-free. Must be less than window_max_chunk_num when the
                            latter is nonzero.
    :type warmup_pass_num: int

    :param context_rollback_token_num: Re-decode models: tokens at the tail of each pass treated as unstable and
                                       excluded from committed text.
    :type context_rollback_token_num: int
)";

auto asr_streaming_result_docstring = R"(
    Result of one decode pass of an ASRStreamingSession.

    :param language: Detected or forced language.
    :type language: str

    :param committed_text: All stable text so far. Append-only across results.
    :type committed_text: str

    :param new_committed_text: Stable text added by this result.
    :type new_committed_text: str

    :param partial_text: Unstable tail that may change in the next result. Always empty for native streaming models.
    :type partial_text: str

    :param is_final: True for the last result after end().
    :type is_final: bool

    :param perf_metrics: Metrics of this decode pass.
    :type perf_metrics: ASRPerfMetrics

    :param is_segment_end: True when the current speech segment is complete. Without voice activity detection the
        whole recording is one speech segment, completed by the final result.
    :type is_segment_end: bool

    :param segment_timestamp: The completed speech segment's interval in seconds on the original input timeline;
        populated when is_segment_end is True.
    :type segment_timestamp: SpeechTimestamp | None
)";

auto asr_streaming_session_docstring = R"(
    Streaming transcription of one audio stream.

    push() only buffers audio. read() returns the next result and runs the decode pass that produces it on the calling
    thread. end() closes input; subsequent read() calls drain the remaining audio and the last result has
    is_final == True. push()/end() may be called from one thread while read() is called from another.
    The pipeline's concurrency slot is reserved by the first read() that runs a decode pass and released as soon as
    the last decode pass (after end()) completes. read() raises if the pipeline cannot serve another concurrent
    session at that point.
)";

auto asr_generation_config_docstring = R"(
    ASRGenerationConfig

    Common parameters:

    :param language: Language to use for generation.
                     In the form of `en`, `<|en|>` for Whisper models. Can be set for multilingual models only.
                     In the form of English for Qwen3-ASR and Fun-ASR models.
    :type language: Optional[str]

    :param return_timestamps: Whether to return segment-level timestamps.
    :type return_timestamps: bool

    Whisper parameters:

    :param decoder_start_token_id: Corresponds to the "<|startoftranscript|>" token.
    :type decoder_start_token_id: int

    :param pad_token_id: Padding token id.
    :type pad_token_id: int

    :param translate_token_id: Translate token id.
    :type translate_token_id: int

    :param transcribe_token_id: Transcribe token id.
    :type transcribe_token_id: int

    :param prev_sot_token_id: Corresponds to the "<|startofprev|>" token.
    :type prev_sot_token_id: int

    :param no_timestamps_token_id: No timestamps token id.
    :type no_timestamps_token_id: int

    :param begin_suppress_tokens: A list containing tokens that will be suppressed at the beginning of the sampling process.
    :type begin_suppress_tokens: list[int]

    :param suppress_tokens: A list containing the non-speech tokens that will be suppressed during generation.
    :type suppress_tokens: list[int]

    :param max_initial_timestamp_index: Maximum initial timestamp index.
    :type max_initial_timestamp_index: int

    :param is_multilingual: Whether the model is multilingual.
    :type is_multilingual: bool

    :param task: Task to use for generation, either "translate" or "transcribe".
                 Can be set for multilingual models only.
    :type task: Optional[str]

    :param lang_to_id: Language token to token_id map. Initialized from the generation_config.json lang_to_id dictionary.
    :type lang_to_id: dict[str, int]

    :param word_timestamps: If `true` the pipeline will return word-level timestamps.
                            For Whisper, word_timestamps=True must also be passed to the
                            ASRPipeline constructor.
                            For Qwen3-ASR, ASRPipeline must be constructed with a
                            pre-configured ASRForcedAligner.
    :type word_timestamps: bool

    :param return_avg_logprob: If True, report Whisper's per-window average token log-probabilities in
                               metadata[i]["avg_logprobs"]. EOT is included when generated; otherwise the sum is
                               divided by the number of generated tokens plus one. Not supported for non-Whisper
                               models, beam search, stop_strings, ignore_eos, or NPU.
    :type return_avg_logprob: bool

    :param return_no_speech_prob: If True, report in metadata[audio]["no_speech_probs"][window] the probability of
                                  Whisper's no-speech token at the start-of-transcript position of each processing
                                  window, before token suppression or timestamp rules. Supported by Whisper models
                                  only, and not by the current NPU integration.
    :type return_no_speech_prob: bool

    :param alignment_heads: Encoder attention alignment heads used for word-level timestamps prediction.
                            Each pair represents (layer_index, head_index).
    :type alignment_heads: list[tuple[int, int]]

    :param initial_prompt: Initial prompt tokens passed as a previous transcription (after `<|startofprev|>` token) to the first processing
                           window. Can be used to steer the model to use particular spellings or styles.

                           Example::

                             result = pipeline.generate(raw_speech)
                             #  He has gone and gone for good answered Paul Icrom who...

                             result = pipeline.generate(raw_speech, initial_prompt="Polychrome")
                             #  He has gone and gone for good answered Polychrome who...
    :type initial_prompt: Optional[str]

    :param hotwords: Hotwords tokens passed as a previous transcription (after `<|startofprev|>` token) to all processing windows.
                     Can be used to steer the model to use particular spellings or styles.

                     Example::

                       result = pipeline.generate(raw_speech)
                       #  He has gone and gone for good answered Paul Icrom who...

                       result = pipeline.generate(raw_speech, hotwords="Polychrome")
                       #  He has gone and gone for good answered Polychrome who...
    :type hotwords: Optional[str]

    Qwen3-ASR parameters:

    :param context: System prompt context prepended to Qwen3-ASR transcription requests.
    :type context: Optional[str]

    SenseVoiceSmall parameters:

    :param use_itn: Whether to enable inverse text normalization for SenseVoiceSmall.
                    Defaults to False (`woitn`); when True, the `withitn` mode is used.
    :type use_itn: bool

    For generic generation parameters (max_length, max_new_tokens, num_beams, temperature, etc.)
    see GenerationConfig documentation.
)";

auto asr_raw_perf_metrics_docstring = R"(
    Structure with ASR specific raw performance metrics for each generation before any statistics are calculated.

    :param features_extraction_durations: Duration for each features extraction call.
    :type features_extraction_durations: list[MicroSeconds]

    :param word_level_timestamps_processing_durations: Duration for each word-level timestamps processing call.
    :type word_level_timestamps_processing_durations: list[MicroSeconds]

    :param encode_inference_durations: Duration for each encoder inference call.
    :type encode_inference_durations: list[MicroSeconds]

    :param decode_inference_durations: Duration for each decoder inference call during token generation.
    :type decode_inference_durations: list[MicroSeconds]
)";

auto asr_perf_metrics_docstring = R"(
    Structure with raw performance metrics for each generation before any statistics are calculated.

    :param get_features_extraction_duration: Returns mean and standard deviation of features extraction duration in milliseconds
    :type get_features_extraction_duration: MeanStdPair

    :param get_word_level_timestamps_processing_duration: Returns mean and standard deviation of word-level timestamps processing duration in milliseconds
    :type get_word_level_timestamps_processing_duration: MeanStdPair

    :param get_encode_inference_duration: Returns mean and standard deviation of encoder inference duration in milliseconds
    :type get_encode_inference_duration: MeanStdPair

    :param get_decode_inference_duration: Returns mean and standard deviation of decoder inference duration in milliseconds
    :type get_decode_inference_duration: MeanStdPair

    :param asr_raw_metrics: ASR specific raw metrics
    :type ASRRawPerfMetrics:
)";

std::optional<ASRGenerationConfig> update_asr_config_from_kwargs(const std::optional<ASRGenerationConfig>& config,
                                                                 const py::kwargs& kwargs) {
    if (!config.has_value() && kwargs.empty())
        return std::nullopt;

    ASRGenerationConfig res_config;
    if (config.has_value())
        res_config = *config;

    if (!kwargs.empty())
        res_config.update_generation_config(pyutils::kwargs_to_any_map(kwargs));

    return res_config;
}

py::object call_asr_common_generate(ASRPipeline& pipe,
                                    const AudioInputs& audio_inputs,
                                    const std::optional<ASRGenerationConfig>& config,
                                    const pyutils::PyBindStreamerVariant& py_streamer,
                                    const py::kwargs& kwargs) {
    // ASR config should be initialized from generation_config.json in case of only kwargs provided
    // otherwise it would be initialized with default values which is unexpected for kwargs use case
    // if full config was provided then rely on it as a base config
    std::optional<ASRGenerationConfig> base_config = config.has_value() ? config : pipe.get_generation_config();

    auto updated_config = update_asr_config_from_kwargs(base_config, kwargs);

    ov::genai::StreamerVariant streamer = pyutils::pystreamer_to_streamer(py_streamer);
    ASRDecodedResults res;
    {
        py::gil_scoped_release rel;
        res = pipe.generate(audio_inputs, updated_config, streamer);
    }
    return py::cast(res);
}

}  // namespace

void init_asr_pipeline(py::module_& m) {
    // Binding for ASRGenerationConfig
    py::class_<ASRGenerationConfig, GenerationConfig>(m, "ASRGenerationConfig", asr_generation_config_docstring)
        .def(py::init<std::filesystem::path>(), py::arg("json_path"), "path where generation_config.json is stored")
        .def(py::init([](const py::kwargs& kwargs) {
            return *update_asr_config_from_kwargs(ASRGenerationConfig(), kwargs);
        }))
        .def_readwrite("begin_suppress_tokens", &ASRGenerationConfig::begin_suppress_tokens)
        .def_readwrite("suppress_tokens", &ASRGenerationConfig::suppress_tokens)
        .def_readwrite("decoder_start_token_id", &ASRGenerationConfig::decoder_start_token_id)
        .def_readwrite("pad_token_id", &ASRGenerationConfig::pad_token_id)
        .def_readwrite("translate_token_id", &ASRGenerationConfig::translate_token_id)
        .def_readwrite("transcribe_token_id", &ASRGenerationConfig::transcribe_token_id)
        .def_readwrite("max_initial_timestamp_index", &ASRGenerationConfig::max_initial_timestamp_index)
        .def_readwrite("no_timestamps_token_id", &ASRGenerationConfig::no_timestamps_token_id)
        .def_readwrite("prev_sot_token_id", &ASRGenerationConfig::prev_sot_token_id)
        .def_readwrite("is_multilingual", &ASRGenerationConfig::is_multilingual)
        .def_readwrite("language", &ASRGenerationConfig::language)
        .def_readwrite("lang_to_id", &ASRGenerationConfig::lang_to_id)
        .def_readwrite("task", &ASRGenerationConfig::task)
        .def_readwrite("return_timestamps", &ASRGenerationConfig::return_timestamps)
        .def_readwrite("word_timestamps", &ASRGenerationConfig::word_timestamps)
        .def_readwrite("return_avg_logprob", &ASRGenerationConfig::return_avg_logprob)
        .def_readwrite("return_no_speech_prob", &ASRGenerationConfig::return_no_speech_prob)
        .def_readwrite("alignment_heads", &ASRGenerationConfig::alignment_heads)
        .def_readwrite("initial_prompt", &ASRGenerationConfig::initial_prompt)
        .def_readwrite("hotwords", &ASRGenerationConfig::hotwords)
        .def_readwrite("context", &ASRGenerationConfig::context)
        .def_readwrite("use_itn", &ASRGenerationConfig::use_itn)
        .def("update_generation_config", [](ASRGenerationConfig& config, const py::kwargs& kwargs) {
            config.update_generation_config(pyutils::kwargs_to_any_map(kwargs));
        });

    py::class_<ASRRawPerfMetrics>(m, "ASRRawPerfMetrics", asr_raw_perf_metrics_docstring)
        .def(py::init<>())
        .def_property_readonly("features_extraction_durations",
                               [](const ASRRawPerfMetrics& rw) {
                                   return common_utils::get_ms(rw, &ASRRawPerfMetrics::features_extraction_durations);
                               })
        .def_property_readonly(
            "word_level_timestamps_processing_durations",
            [](const ASRRawPerfMetrics& rw) {
                return common_utils::get_ms(rw, &ASRRawPerfMetrics::word_level_timestamps_processing_durations);
            })
        .def_property_readonly("encode_inference_durations",
                               [](const ASRRawPerfMetrics& rw) {
                                   return common_utils::get_ms(rw, &ASRRawPerfMetrics::encode_inference_durations);
                               })
        .def_property_readonly("decode_inference_durations", [](const ASRRawPerfMetrics& rw) {
            return common_utils::get_ms(rw, &ASRRawPerfMetrics::decode_inference_durations);
        });

    py::class_<ASRPerfMetrics, PerfMetrics>(m, "ASRPerfMetrics", asr_perf_metrics_docstring)
        .def(py::init<>())
        .def("get_features_extraction_duration", &ASRPerfMetrics::get_features_extraction_duration)
        .def("get_word_level_timestamps_processing_duration",
             &ASRPerfMetrics::get_word_level_timestamps_processing_duration)
        .def("get_encode_inference_duration", &ASRPerfMetrics::get_encode_inference_duration)
        .def("get_decode_inference_duration", &ASRPerfMetrics::get_decode_inference_duration)
        .def_readonly("asr_raw_metrics", &ASRPerfMetrics::asr_raw_metrics);

    py::class_<ASRDecodedResultChunk>(m, "ASRDecodedResultChunk", asr_decoded_result_chunk_docstring)
        .def(py::init<>())
        .def_readonly("start_ts", &ASRDecodedResultChunk::start_ts)
        .def_readonly("end_ts", &ASRDecodedResultChunk::end_ts)
        .def_property_readonly("text",
                               [](const ASRDecodedResultChunk& chunk) {
                                   return pyutils::handle_utf8(chunk.text);
                               })
        .def_readonly("token_ids", &ASRDecodedResultChunk::token_ids);

    py::class_<ASRDecodedResults>(m, "ASRDecodedResults", asr_decoded_results_docstring)
        .def_property_readonly("texts",
                               [](const ASRDecodedResults& dr) -> py::typing::List<py::str> {
                                   return pyutils::handle_utf8((std::vector<std::string>)dr);
                               })
        .def_readonly("scores", &ASRDecodedResults::scores)
        .def_readonly("languages", &ASRDecodedResults::languages)
        .def_readonly("chunks", &ASRDecodedResults::chunks)
        .def_readonly("words", &ASRDecodedResults::words)
        .def_property_readonly("metadata",
                               [](const ASRDecodedResults& dr)
                                   -> py::typing::Optional<py::typing::List<py::typing::Dict<py::str, py::object>>> {
                                   if (!dr.metadata.has_value()) {
                                       return py::none();
                                   }
                                   py::list metadata;
                                   for (const auto& entry : dr.metadata.value()) {
                                       metadata.append(pyutils::any_map_to_py_object(entry));
                                   }
                                   return metadata;
                               })
        .def_readonly("perf_metrics", &ASRDecodedResults::perf_metrics)
        .def("__repr__", [](const ASRDecodedResults& dr) -> py::str {
            auto valid_utf8_strings = pyutils::handle_utf8((std::vector<std::string>)dr);
            if (valid_utf8_strings.size() == 1)
                return valid_utf8_strings[0];

            py::str res;
            for (size_t i = 0; i < valid_utf8_strings.size() - 1; i++) {
                res += py::str(std::to_string(dr.scores[i])) + py::str(": ") + valid_utf8_strings[i] + py::str("\n");
            }
            res += py::str(std::to_string(dr.scores.back())) + py::str(": ") +
                   valid_utf8_strings[valid_utf8_strings.size() - 1];
            return res;
        });

    py::class_<ASRStreamingConfig>(m, "ASRStreamingConfig", asr_streaming_config_docstring)
        .def(py::init<>())
        .def_readwrite("chunk_size_sec", &ASRStreamingConfig::chunk_size_sec)
        .def_readwrite("window_max_chunk_num", &ASRStreamingConfig::window_max_chunk_num)
        .def_readwrite("window_rollback_chunk_num", &ASRStreamingConfig::window_rollback_chunk_num)
        .def_readwrite("warmup_pass_num", &ASRStreamingConfig::warmup_pass_num)
        .def_readwrite("context_rollback_token_num", &ASRStreamingConfig::context_rollback_token_num);

    py::class_<SpeechTimestamp>(m,
                                "SpeechTimestamp",
                                "Speech interval on the input audio timeline in seconds, [start_ts, end_ts).")
        .def_readonly("start_ts", &SpeechTimestamp::start_ts)
        .def_readonly("end_ts", &SpeechTimestamp::end_ts);

    py::class_<ASRStreamingResult>(m, "ASRStreamingResult", asr_streaming_result_docstring)
        .def(py::init<>())
        .def_readwrite("language", &ASRStreamingResult::language)
        .def_readwrite("committed_text", &ASRStreamingResult::committed_text)
        .def_readwrite("new_committed_text", &ASRStreamingResult::new_committed_text)
        .def_readwrite("partial_text", &ASRStreamingResult::partial_text)
        .def_readwrite("is_final", &ASRStreamingResult::is_final)
        .def_readwrite("perf_metrics", &ASRStreamingResult::perf_metrics)
        .def_readwrite("is_segment_end", &ASRStreamingResult::is_segment_end)
        .def_readwrite("segment_timestamp", &ASRStreamingResult::segment_timestamp)
        .def("__repr__", [](const ASRStreamingResult& result) {
            return py::str("ASRStreamingResult(language='" + result.language + "', committed_text='" +
                           result.committed_text + "', new_committed_text='" + result.new_committed_text +
                           "', partial_text='" + result.partial_text +
                           "', is_final=" + (result.is_final ? "True" : "False") + ")");
        });

    py::class_<ASRStreamingSession>(m, "ASRStreamingSession", asr_streaming_session_docstring)
        .def(py::init([](ASRPipeline& pipeline,
                         const std::optional<ASRStreamingConfig>& streaming_config,
                         const std::optional<ASRGenerationConfig>& generation_config) {
                 return std::make_unique<ASRStreamingSession>(pipeline,
                                                              streaming_config.value_or(ASRStreamingConfig{}),
                                                              generation_config);
             }),
             py::arg("pipeline"),
             py::arg("streaming_config") = py::none(),
             py::arg("generation_config") = py::none())
        .def("push",
             [](ASRStreamingSession& session, const std::vector<float>& pcm16k) {
                 py::gil_scoped_release release;
                 session.push(pcm16k);
             },
             py::arg("pcm16k"),
             "Append mono 16 kHz float32 audio samples. Never runs inference.")
        .def("end",
             [](ASRStreamingSession& session) {
                 py::gil_scoped_release release;
                 session.end();
             },
             "Close input. read() then drains the remaining audio.")
        .def("read",
             [](ASRStreamingSession& session) {
                 py::gil_scoped_release release;
                 return session.read();
             },
             "Return the next result, or None if no decode pass is due or the final result was already returned. "
             "Raises if this is the first read() to need a decode pass and the pipeline cannot serve another "
             "concurrent session right now.")
        .def("__repr__", [](const ASRStreamingSession&) {
            return py::str("ASRStreamingSession()");
        });

    py::class_<ASRPipeline>(m, "ASRPipeline", "Automatic speech recognition pipeline")
        .def(
            py::init([](const std::filesystem::path& models_path, const std::string& device, const py::kwargs& kwargs) {
                ScopedVar env_manager(pyutils::ov_tokenizers_module_path());
                return std::make_unique<ASRPipeline>(models_path, device, pyutils::kwargs_to_any_map(kwargs));
            }),
            py::arg("models_path"),
            "folder with openvino_model.xml and openvino_tokenizer[detokenizer].xml files",
            py::arg("device"),
            "device on which inference will be done",
            R"(
            ASRPipeline class constructor.
            models_path (os.PathLike): Path to the model file.
            device (str): Device to run the model on (e.g., CPU, GPU).

            Constructor keyword arguments include OpenVINO compile properties and:
            forced_aligner (ASRForcedAligner): Pre-constructed forced aligner instance.
                Only supported for Qwen3-ASR. Required when requesting
                generate(..., word_timestamps=True).
            chunk_length_s (int): Maximum length in seconds of an audio chunk processed by one inference.
                Longer audio is split into chunks and the results are merged. Only supported for SenseVoiceSmall.
                By default CPU and GPU do not split audio and NPU uses 30 seconds.
            mask_padding (bool): Whether the NPU model masks the padding of the audio. Defaults to True.
                Only supported for SenseVoiceSmall on NPU. Set to False to lower latency (for example, with a 5 s
                chunk the NPU inference latency is about 17% lower and the first token latency about 11% lower), but
                audio much shorter than chunk_length_s can be transcribed less accurately.
        )")

        .def(
            "generate",
            [](ASRPipeline& pipe,
               const AudioInputs& audio_inputs,
               const std::optional<ASRGenerationConfig>& generation_config,
               const pyutils::PyBindStreamerVariant& streamer,
               const py::kwargs& kwargs) -> py::typing::Union<ASRDecodedResults> {
                return call_asr_common_generate(pipe, audio_inputs, generation_config, streamer, kwargs);
            },
            py::arg("audio_inputs"),
            "List of floats representing raw speech audio, or a list of such lists for a batch. "
            "Required to be normalized to near [-1, 1] range and have 16k Hz sampling rate.",
            py::arg("generation_config") = std::nullopt,
            "generation_config",
            py::arg("streamer") = std::monostate(),
            "streamer",
            (asr_generate_docstring + std::string(" \n ") + asr_generation_config_docstring).c_str())

        .def("get_tokenizer", &ASRPipeline::get_tokenizer)
        .def("get_generation_config", &ASRPipeline::get_generation_config, py::return_value_policy::copy)
        .def("set_generation_config", &ASRPipeline::set_generation_config, py::arg("config"));

    py::class_<ASRForcedAligner, std::shared_ptr<ASRForcedAligner>>(
        m,
        "ASRForcedAligner",
        "Standalone forced aligner for word-level timestamps")
        .def(
            py::init([](const std::filesystem::path& models_path, const std::string& device, const py::kwargs& kwargs) {
                ScopedVar env_manager(pyutils::ov_tokenizers_module_path());
                return std::make_unique<ASRForcedAligner>(models_path, device, pyutils::kwargs_to_any_map(kwargs));
            }),
            py::arg("models_path"),
            "folder with the forced-aligner model, tokenizer and configuration files",
            py::arg("device"),
            "device on which inference will be done",
            R"(
            ASRForcedAligner class constructor.
            models_path (os.PathLike): Path to the forced-aligner model directory.
            device (str): Device to run the model on (e.g., CPU, GPU).

            Constructor keyword arguments are OpenVINO compile properties.
        )")

        .def(
            "align",
            [](ASRForcedAligner& aligner,
               const std::vector<float>& audio,
               const std::string& transcript,
               const std::optional<std::string>& language) {
                ov::AnyMap properties;
                if (language.has_value()) {
                    properties = ov::AnyMap{ov::genai::language(*language)};
                }
                std::vector<ASRDecodedResultChunk> words;
                {
                    py::gil_scoped_release rel;
                    words = aligner.align(audio, transcript, properties);
                }
                return words;
            },
            py::arg("audio"),
            "List of floats representing raw speech audio at the model's sampling rate.",
            py::arg("transcript"),
            "Transcript text to align to the audio.",
            py::arg("language") = std::nullopt,
            "Language of the transcript. Required by the Qwen3 backend.",
            R"(
            Aligns a transcript to audio and returns word-level timestamps relative to the audio start.
            Returns list[ASRDecodedResultChunk].
        )");

    py::class_<VAD, std::shared_ptr<VAD>>(m, "VAD", "Standalone voice activity detector for mono 16 kHz audio.")
        .def(
            py::init([](const std::filesystem::path& models_path, const std::string& device, const py::kwargs& kwargs) {
                const ov::AnyMap properties = pyutils::kwargs_to_any_map(kwargs);
                py::gil_scoped_release rel;
                return std::make_shared<VAD>(models_path, device, properties);
            }),
            py::arg("models_path"),
            py::arg("device"),
            R"(
            VAD class constructor.
            models_path (os.PathLike): Directory containing an FSMN-VAD model exported by genai-cli: config.json
            with model_type "fsmn_vad", openvino_model.xml, openvino_model.bin and am.mvn.
            device (str): Device to run the model on (e.g., CPU).

            Keyword arguments: OpenVINO compile properties. INFERENCE_PRECISION_HINT defaults to f32 unless set.
            Segmentation options are rejected here; pass them to get_speech_timestamps().

            The caller must supply mono 16 kHz audio; the detector does not resample it.

            Concurrent get_speech_timestamps() calls on the same instance are not supported; use one instance per
            thread.
        )")
        .def(
            "get_speech_timestamps",
            [](VAD& detector,
               const std::vector<float>& audio,
               const std::optional<size_t>& max_end_silence_time_ms,
               const std::optional<size_t>& max_single_segment_time_ms,
               const std::optional<double>& speech_noise_threshold) {
                ov::AnyMap properties;
                if (max_end_silence_time_ms.has_value()) {
                    properties.insert(ov::genai::max_end_silence_time_ms(*max_end_silence_time_ms));
                }
                if (max_single_segment_time_ms.has_value()) {
                    properties.insert(ov::genai::max_single_segment_time_ms(*max_single_segment_time_ms));
                }
                if (speech_noise_threshold.has_value()) {
                    properties.insert(ov::genai::speech_noise_threshold(*speech_noise_threshold));
                }
                py::gil_scoped_release rel;
                return detector.get_speech_timestamps(audio, properties);
            },
            py::arg("audio"),
            py::kw_only(),
            py::arg("max_end_silence_time_ms") = std::nullopt,
            py::arg("max_single_segment_time_ms") = std::nullopt,
            py::arg("speech_noise_threshold") = std::nullopt,
            R"(
            Returns list[list[SpeechTimestamp]] with one entry for the input recording.
            Intervals are sorted, non-overlapping and in seconds, not rounded.
            The entry is empty when no speech is detected.
            audio (list[float]): Mono 16 kHz float PCM samples.

            Segmentation follows FunASR FsmnVADStreaming offline segmentation with fixed end-silence detection
            (dynamic_silence=False), the behavior FunASR AutoModel uses when max_end_silence_time is passed.
            Omitted options use their defaults.
            max_end_silence_time_ms (int): Nominal silence duration in milliseconds used to end a speech segment.
            A rolling 200 ms window determines the speech/silence state. Silence is counted in 10 ms frames after
            the state switches to silence. Must not exceed 2^63 - 1. Default: 800.
            max_single_segment_time_ms (int): Nominal maximum speech segment duration in milliseconds. A segment is
            cut on the first 10 ms frame past the limit, but not before its start is confirmed, so segments can be
            longer than the limit. Speech after a cut is reported only if it is detected again, so a short tail can
            be dropped. Must not exceed 2^63 - 1. Default: 60000.
            speech_noise_threshold (float): Probability margin used to classify each frame. A frame passes the
            probability test when its speech probability is at least its silence probability plus this margin.
            Must be finite. Default: 0.6.

            Raises an exception for non-finite audio, invalid segmentation options, invalid model output, or
            inference failures.
        )");
}

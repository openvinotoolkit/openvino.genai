// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <pybind11/functional.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>
#include <pybind11/stl_bind.h>

#include "openvino/genai/scheduler_config.hpp"
#include "openvino/genai/speech_generation/speech_generation_config.hpp"
#include "openvino/genai/speech_generation/speech_generation_handle.hpp"
#include "openvino/genai/speech_generation/speech_generation_perf_metrics.hpp"
#include "openvino/genai/speech_generation/text2speech_continuous_batching_pipeline.hpp"
#include "openvino/genai/speech_generation/text2speech_pipeline.hpp"
#include "openvino/genai/speech_generation/text2speech_streaming_session.hpp"
#include "openvino/runtime/tensor.hpp"
#include "py_utils.hpp"
#include "tokenizer/tokenizers_path.hpp"

namespace py = pybind11;
using ov::genai::GenerationConfig;
using ov::genai::PerfMetrics;
using ov::genai::SchedulerConfig;
using ov::genai::SpeechGenerationConfig;
using ov::genai::SpeechGenerationHandle;
using ov::genai::SpeechGenerationHandleImpl;
using ov::genai::SpeechGenerationOutput;
using ov::genai::SpeechGenerationPerfMetrics;
using ov::genai::Text2SpeechContinuousBatchingPipeline;
using ov::genai::Text2SpeechDecodedResults;
using ov::genai::Text2SpeechPipeline;
using ov::genai::Text2SpeechStreamingConfig;
using ov::genai::Text2SpeechStreamingResult;
using ov::genai::Text2SpeechStreamingSession;

namespace pyutils = ov::genai::pybind::utils;

namespace {

auto speech_generation_config_docstring = R"(
    SpeechGenerationConfig

    Speech-generation specific parameters:
    :param minlenratio: minimum ratio of output length to input text length; prevents output that's too short.
    :type minlenratio: float

    :param maxlenratio: maximum ratio of output length to input text length; prevents excessively long outputs.
    :type maxlenratio: float

    :param threshold: probability threshold for stopping decoding; when output probability exceeds above this, generation will stop.
    :type threshold: float

    Shared parameters:
    :param language: language selector used by speech backends.
                     Empty string delegates to backend default handling:
                     - Kokoro uses "en-us".
                     - Qwen3-TTS resolves to "auto".
    :type language: str

    Kokoro-specific parameters:
    :param speed: speech speed multiplier.
    :type speed: float

    :param max_phoneme_length: maximum phoneme chunk length for Kokoro preprocessing.
    :type max_phoneme_length: int

    :param phonemize_fallback_model_dir: Optional OpenVINO fallback phonemizer model directory.
                                         This applies only to fallback during phonemize / G2P
                                         (graphemes to phonemes), before acoustic model inference.
                                         If set, this OpenVINO G2P fallback is used.
                                         If unset (None), espeak-ng G2P fallback is used.
                                         For kwargs-based APIs (`SpeechGenerationConfig(**kwargs)`,
                                         `update_generation_config(**kwargs)`, and pipeline kwargs),
                                         omit this key instead of passing None because kwargs-to-AnyMap
                                         conversion rejects None values.
    :type phonemize_fallback_model_dir: str | None

    Qwen3-TTS-specific parameters:
    :param speaker: predefined speaker name for Qwen3 CustomVoice variants.
    :type speaker: str

    :param instruct: optional instruction text that controls speaking style.
    :type instruct: str

    :param non_streaming_mode: Qwen3 prompt assembly mode.
                               ``True`` means non-streaming prompt assembly.
                               ``False`` means streaming-style prompt assembly.
    :type non_streaming_mode: bool

    :param subtalker_dosample: whether to sample residual code groups with Qwen3 subtalker.
    :type subtalker_dosample: bool

    :param subtalker_top_k: top-k parameter for Qwen3 subtalker sampling.
    :type subtalker_top_k: int

    :param subtalker_top_p: top-p parameter for Qwen3 subtalker sampling.
    :type subtalker_top_p: float

    :param subtalker_temperature: temperature parameter for Qwen3 subtalker sampling.
    :type subtalker_temperature: float

    Qwen3 Base voice-clone over ``generate``:
    :param ref_text: reference transcript for ICL mode.
    :type ref_text: str

    :param ref_audio: reference audio waveform tensor used to internally derive Qwen3 Base clone artifacts.
                           Expected shape: [T], [1, T], or [1, 1, T].
                           Expected dtype: float32.
                           Expected sample rate: 24000 Hz.
                           OV GenAI does not decode audio files or resample this tensor.
    :type ref_audio: openvino.Tensor

    :param ref_codec_ids: reference codec ids tensor for ICL mode, shape [T, G] or [1, T, G].
    :type ref_codec_ids: openvino.Tensor

    Qwen3-TTS audio output streaming (only used when ``speech_streamer`` is passed to ``generate``).
    If the model directory has the stateful codec decoder (``openvino_codec_decoder_stateful.xml``) it
    is used by default: nothing is re-decoded and the streamed audio equals the non-streamed decode. It decodes in
    blocks of 4 frames: every chunk then has ``audio_first_chunk_frames`` frames (rounded up to a multiple of 4,
    there is no chunk schedule), ``audio_chunk_frames`` is ignored and ``audio_chunk_left_context_frames`` only sets
    how many trailing frames of the voice-clone reference codes prime its state. The stateless decoder uses the
    chunk schedule described below. The environment variable ``OV_GENAI_QWEN_TTS_STREAM_DECODER`` (``auto`` (default), ``stateful`` or
    ``stateless``) selects the decoder when the pipeline is created.
    One codec frame is 1920 samples (80 ms at 24 kHz).
    :param audio_first_chunk_frames: size of the first streamed chunk in codec frames. It alone determines
                                     time-to-first-audio. Stateful decoder: the size of every chunk. Stateless
                                     decoder: following chunks double in size until they reach
                                     ``audio_chunk_frames``. Must be >= 1. Default 4.
    :type audio_first_chunk_frames: int

    :param audio_chunk_frames: stateless decoder only (ignored by the stateful decoder): largest streamed chunk in
                               codec frames. Set equal to ``audio_first_chunk_frames`` for fixed-size chunks.
                               Must be >= 1. Default 32.
    :type audio_chunk_frames: int

    :param audio_chunk_left_context_frames: stateless decoder: earlier codec frames decoded together with each
                                            chunk (their samples are dropped) so chunk seams match a full decode;
                                            the codec decoder has a 72-frame sliding-window attention, so values
                                            >= ~72 are needed. Stateful decoder: number of trailing voice-clone
                                            reference frames that prime the decoder state. Default 100.
    :type audio_chunk_left_context_frames: int

)";

auto speech_generation_perf_metrics_docstring = R"(
    Structure with raw performance metrics for each generation before any statistics are calculated.

    :param num_generated_samples: Returns a number of generated samples in output
    :type num_generated_samples: int
)";

auto text_to_speech_decoded_results = R"(
    Structure that stores the result from the generate method, including a list of waveform tensors
    along with output sample rate and performance metrics

    :param speeches: a list of generated waveform tensors
    :type speeches: list

    :param output_sample_rate: sample rate of generated waveform tensors
    :type output_sample_rate: int

    :param perf_metrics: performance metrics
    :type perf_metrics: SpeechGenerationPerfMetrics

    :param speaker_embedding: Qwen3-TTS Base voice-clone speaker embedding used for generation.
                              Persist and pass it back as the ``speaker_embedding`` argument to reuse a
                              cloned voice without re-encoding reference audio. Empty for other backends.
    :type speaker_embedding: openvino.Tensor

    :param ref_codec_ids: Qwen3-TTS Base reference codec ids used for ICL-mode cloning.
                                      Persist and pass it back via the ``ref_codec_ids``
                                      property to reuse the reference prompt. Empty otherwise.
    :type ref_codec_ids: openvino.Tensor
)";

auto text_to_speech_generate_docstring = R"(
    Generates speeches based on input texts

    :param text_or_texts: input text(s) for which to generate speech
    :type text_or_texts: str or list[str]

    :param speaker_embedding: speaker embedding tensor representing the target voice characteristics.
                              Behavior depends on backend/model variant:
                                - SpeechT5: optional. If omitted, a default x-vector is used.
                                - Kokoro: required.
                                - Qwen3-TTS Base: optional. Can be provided directly, or derived internally
                                    from ``ref_audio`` passed via properties.
                                - Qwen3-TTS CustomVoice: ignored and should not be provided.
                                - Qwen3-TTS VoiceDesign: ignored and should not be provided.
    :type speaker_embedding: openvino.Tensor or None

    :param generation_config: speech generation configuration override
    :type generation_config: SpeechGenerationConfig or None

    :param speech_streamer: Qwen3-TTS only. Callback or OmniSpeechStreamerBase that receives audio chunks
                            (float32 ov.Tensor of shape [1, 1, N], 24 kHz) while generation is running.
                            The callback may return StreamingStatus (or bool: True stops generation) to stop
                            or cancel early. Streaming supports a single input text per call. The full
                            waveform is still returned in the result. Chunk sizes are controlled by
                            ``audio_first_chunk_frames``, ``audio_chunk_frames`` and
                            ``audio_chunk_left_context_frames``.
    :type speech_streamer: Callable[[ov.Tensor], StreamingStatus | bool | None] | OmniSpeechStreamerBase | None

    :param kwargs: arbitrary keyword arguments with keys corresponding to SpeechGenerationConfig fields.
    :type kwargs: dict

    :returns: raw audios of the input texts spoken in the specified speaker's voice;
              sample rate is provided via Text2SpeechDecodedResults.output_sample_rate
    :rtype: Text2SpeechDecodedResults
)";

std::optional<SpeechGenerationConfig> update_speech_generation_config_from_kwargs(
    const std::optional<SpeechGenerationConfig>& config,
    const py::kwargs& kwargs) {
    if (!config.has_value() && kwargs.empty())
        return std::nullopt;

    SpeechGenerationConfig res_config;
    if (config.has_value())
        res_config = *config;

    if (!kwargs.empty())
        res_config.update_generation_config(pyutils::kwargs_to_any_map(kwargs));

    return res_config;
}

py::object call_text2speech_common_generate(Text2SpeechPipeline& pipe,
                                            const std::vector<std::string>& texts,
                                            py::object speaker_embedding,
                                            const std::optional<SpeechGenerationConfig>& generation_config,
                                            const pyutils::PyBindOmniSpeechStreamerVariant& py_speech_streamer,
                                            const py::kwargs& kwargs) {
    // TTS config should be initialized from generation_config.json in case of only kwargs provided.
    // If full config was provided then rely on it as a base config.
    const std::optional<SpeechGenerationConfig> base_config =
        generation_config.has_value() ? generation_config : pipe.get_generation_config();
    const std::optional<SpeechGenerationConfig> updated_config =
        update_speech_generation_config_from_kwargs(base_config, kwargs);
    const ov::Tensor speaker_embedding_tensor = speaker_embedding.is_none() ?
                                                ov::Tensor() :
                                                speaker_embedding.cast<ov::Tensor>();

    const auto speech_streamer = pyutils::py_speech_streamer_to_streamer(py_speech_streamer);

    ov::genai::Text2SpeechDecodedResults res;
    {
        py::gil_scoped_release rel;
        res = pipe.generate(texts, speaker_embedding_tensor, updated_config, speech_streamer);
    }
    return py::cast(res);
}
auto text2speech_streaming_config_docstring = R"(
    Text2SpeechStreamingConfig

    Parameters of a Text2SpeechStreamingSession.

    :param max_holdback_chars: Pushed text is held back until it is certain to tokenize the same as in the complete
                               text: a trailing partial word is kept until whitespace follows it, or end() is called.
                               A held-back run longer than this many characters (text without spaces, e.g. Chinese)
                               is committed anyway, and the tokens at that boundary may then differ from the
                               complete text.
    :type max_holdback_chars: int
)";

auto text2speech_streaming_result_docstring = R"(
    Text2SpeechStreamingResult

    Audio produced by one Text2SpeechStreamingSession.read().

    :param speech: float32 PCM, shape [N], at output_sample_rate. Append-only across results: the audio of all results
                   concatenated is the audio of the whole utterance.
    :type speech: openvino.Tensor

    :param output_sample_rate: sample rate of the audio.
    :type output_sample_rate: int

    :param start_sample: index of the first sample of ``speech`` in the utterance.
    :type start_sample: int

    :param is_final: True for the last result, after end(). ``speech`` may be empty.
    :type is_final: bool

    :param finish_reason: set on the final result: STOP when the model ended the utterance, LENGTH when
                          max_new_tokens was reached.
    :type finish_reason: GenerationFinishReason

    :param perf_metrics: metrics of this read().
    :type perf_metrics: SpeechGenerationPerfMetrics
)";

auto text2speech_streaming_session_docstring = R"(
    Speech synthesis of text that arrives in pieces, for example an LLM reply while it is being generated.

    push() only buffers text. read() returns the next audio that is ready and runs the inference that produces it on
    the calling thread; it never waits for text. end() closes the input; the following read() calls drain the rest,
    and the last result has is_final == True. push()/end() may be called from one thread while read() is called from
    another.

    With the same seed and the Qwen3-TTS streaming prompt layout (non_streaming_mode=False, which a session always
    uses), the audio equals what Text2SpeechPipeline.generate() produces for the complete text, however the text is
    split into push() calls, as long as the pieces end at word boundaries. This needs the stateful codec decoder (the
    default when the model has it). With sampling, generate() lets the model end the utterance at any step while a
    session does so only after the text has ended, so they can differ when the model ends early.

    Qwen3-TTS supports one live session per pipeline, on the SDPA and on the PA (default) backend, and generate()
    cannot be called while a session is alive. The constructor raises otherwise. The SDPA backend (pass
    ATTENTION_BACKEND="SDPA" to Text2SpeechPipeline) never lets the model end the utterance before the text has ended.
    The PA backend cannot hold the end of speech back, because its sampler runs inside the scheduler: if the model ends
    the utterance early, the session finishes (finish_reason STOP) and the rest of the text is not spoken.
)";

auto text2speech_streaming_session_init_docstring = R"(
            Creates a session.

            :param pipeline: the pipeline to speak with.
            :type pipeline: Text2SpeechPipeline

            :param speaker_embedding: optional speaker embedding, as for Text2SpeechPipeline.generate().
            :type speaker_embedding: openvino.Tensor or None

            :param generation_config: optional configuration; the pipeline's configuration when not given.
                                      ``non_streaming_mode`` is ignored: a session always uses the streaming layout.
            :type generation_config: SpeechGenerationConfig or None

            :param streaming_config: session parameters.
            :type streaming_config: Text2SpeechStreamingConfig or None

            :param kwargs: keyword arguments with keys corresponding to SpeechGenerationConfig fields, applied on top of
                           the configuration (for example ``speaker="serena"`` or ``rng_seed=42``).
            :type kwargs: dict
)";

auto text2speech_cb_pipeline_docstring = R"(
    Text2SpeechContinuousBatchingPipeline class.

    Low-level, multi-session counterpart to Text2SpeechPipeline, analogous to how
    ContinuousBatchingPipeline is a separate, lower-level counterpart to LLMPipeline/VLMPipeline.
    Currently only Qwen3-TTS models are supported.
)";

auto text2speech_cb_add_request_docstring = R"(
    Adds a text-to-speech generation request to the pipeline without blocking.

    :param request_id: unique id used to track the request; the caller must ensure uniqueness.
    :type request_id: int

    :param text: input text for which to generate speech.
    :type text: str

    :param speaker_embedding: vector representing the unique characteristics of a speaker's voice.
    :type speaker_embedding: openvino.Tensor or None

    :param properties: speech generation parameters specified as properties
    :type properties: dict

    :returns: a handle used to read generated audio and query/control the request's status.
    :rtype: SpeechGenerationHandle
)";

}  // namespace

void init_speech_generation_pipeline(py::module_& m) {
    // Binding for SpeechGenerationConfig
    py::class_<SpeechGenerationConfig, GenerationConfig>(m,
                                                         "SpeechGenerationConfig",
                                                         speech_generation_config_docstring)
        .def(py::init<std::filesystem::path>(), py::arg("json_path"), "path where generation_config.json is stored")
        .def(py::init([](const py::kwargs& kwargs) {
            return *update_speech_generation_config_from_kwargs(SpeechGenerationConfig(), kwargs);
        }))
        .def_readwrite("speed", &SpeechGenerationConfig::speed)
        .def_readwrite("minlenratio", &SpeechGenerationConfig::minlenratio)
        .def_readwrite("maxlenratio", &SpeechGenerationConfig::maxlenratio)
        .def_readwrite("threshold", &SpeechGenerationConfig::threshold)
        .def_readwrite("language", &SpeechGenerationConfig::language)
        .def_readwrite("max_phoneme_length", &SpeechGenerationConfig::max_phoneme_length)
        .def_readwrite("phonemize_fallback_model_dir", &SpeechGenerationConfig::phonemize_fallback_model_dir)
        .def_readwrite("speaker", &SpeechGenerationConfig::speaker)
        .def_readwrite("instruct", &SpeechGenerationConfig::instruct)
        .def_readwrite("non_streaming_mode", &SpeechGenerationConfig::non_streaming_mode)
        .def_readwrite("subtalker_dosample", &SpeechGenerationConfig::subtalker_dosample)
        .def_readwrite("subtalker_top_k", &SpeechGenerationConfig::subtalker_top_k)
        .def_readwrite("subtalker_top_p", &SpeechGenerationConfig::subtalker_top_p)
        .def_readwrite("subtalker_temperature", &SpeechGenerationConfig::subtalker_temperature)
        .def_readwrite("ref_text", &SpeechGenerationConfig::ref_text)
        .def_readwrite("ref_audio", &SpeechGenerationConfig::ref_audio)
        .def_readwrite("ref_codec_ids", &SpeechGenerationConfig::ref_codec_ids)
        .def_readwrite("audio_first_chunk_frames", &SpeechGenerationConfig::audio_first_chunk_frames)
        .def_readwrite("audio_chunk_frames", &SpeechGenerationConfig::audio_chunk_frames)
        .def_readwrite("audio_chunk_left_context_frames", &SpeechGenerationConfig::audio_chunk_left_context_frames)
        .def("update_generation_config", [](ov::genai::SpeechGenerationConfig& config, const py::kwargs& kwargs) {
            config.update_generation_config(pyutils::kwargs_to_any_map(kwargs));
        });

    py::class_<SpeechGenerationPerfMetrics, PerfMetrics>(m,
                                                         "SpeechGenerationPerfMetrics",
                                                         speech_generation_perf_metrics_docstring)
        .def(py::init<>())
        .def_readonly("num_generated_samples", &SpeechGenerationPerfMetrics::num_generated_samples)
        .def_readonly("m_evaluated", &SpeechGenerationPerfMetrics::m_evaluated)
        .def_readonly("generate_duration", &SpeechGenerationPerfMetrics::generate_duration)
        .def_readonly("throughput", &SpeechGenerationPerfMetrics::throughput);

    py::class_<Text2SpeechDecodedResults>(m, "Text2SpeechDecodedResults", text_to_speech_decoded_results)
        .def(py::init<>())
        .def_readonly("speeches", &Text2SpeechDecodedResults::speeches)
        .def_readonly("output_sample_rate", &Text2SpeechDecodedResults::output_sample_rate)
        .def_readonly("perf_metrics", &Text2SpeechDecodedResults::perf_metrics)
        .def_readonly("speaker_embedding", &Text2SpeechDecodedResults::speaker_embedding)
        .def_readonly("ref_codec_ids", &Text2SpeechDecodedResults::ref_codec_ids);

    py::class_<Text2SpeechPipeline>(m, "Text2SpeechPipeline", "Text-to-speech pipeline")
        .def(
            py::init([](const std::filesystem::path& models_path, const std::string& device, const py::kwargs& kwargs) {
                ScopedVar env_manager(pyutils::ov_tokenizers_module_path());
                return std::make_unique<Text2SpeechPipeline>(models_path, device, pyutils::kwargs_to_any_map(kwargs));
            }),
            py::arg("models_path"),
            "folder with tokenizer, encoder, decoder, postnet and vocoder .xml files",
            py::arg("device"),
            "device on which inference will be done",
            "openvino.properties map",
            R"(
            Text2SpeechPipeline class constructor.
            models_path (os.PathLike): Path to the model file.
            device (str): Device to run the model on (e.g., CPU, GPU).
        )")

        .def(
            "generate",
            [](Text2SpeechPipeline& pipe,
               const std::string& text,
               py::object speaker_embedding,
               const std::optional<SpeechGenerationConfig>& generation_config,
               const pyutils::PyBindOmniSpeechStreamerVariant& speech_streamer,
               const py::kwargs& kwargs) -> py::typing::Union<ov::genai::Text2SpeechDecodedResults> {
                return call_text2speech_common_generate(
                    pipe,
                    std::vector<std::string>{text},
                    speaker_embedding,
                    generation_config,
                    speech_streamer,
                    kwargs);
            },
            py::arg("text"),
            "input text for which to generate speech.",
            py::arg("speaker_embedding") = py::none(),
            "vector representing the unique characteristics of a speaker's voice.",
            py::arg("generation_config") = std::nullopt,
            "generation_config",
            py::arg("speech_streamer") = std::monostate(),
            "optional callback or OmniSpeechStreamerBase receiving audio chunks during generation (Qwen3-TTS only).",
            (text_to_speech_generate_docstring + std::string(" \n ") + speech_generation_config_docstring).c_str())

        .def(
            "generate",
            [](Text2SpeechPipeline& pipe,
               const std::vector<std::string>& texts,
               py::object speaker_embedding,
               const std::optional<SpeechGenerationConfig>& generation_config,
               const pyutils::PyBindOmniSpeechStreamerVariant& speech_streamer,
               const py::kwargs& kwargs) -> py::typing::Union<ov::genai::Text2SpeechDecodedResults> {
                return call_text2speech_common_generate(
                    pipe, texts, speaker_embedding, generation_config, speech_streamer, kwargs);
            },
            py::arg("texts"),
            "a list of input texts for which to generate speeches.",
            py::arg("speaker_embedding") = py::none(),
            "vector representing the unique characteristics of a speaker's voice.",
            py::arg("generation_config") = std::nullopt,
            "generation_config",
            py::arg("speech_streamer") = std::monostate(),
            "optional callback or OmniSpeechStreamerBase receiving audio chunks during generation (Qwen3-TTS only).",
            (text_to_speech_generate_docstring + std::string(" \n ") + speech_generation_config_docstring).c_str())

        .def("get_generation_config", &Text2SpeechPipeline::get_generation_config, py::return_value_policy::copy)
        .def("set_generation_config", &Text2SpeechPipeline::set_generation_config, py::arg("config"))
        .def("get_speaker_embedding_shape", &Text2SpeechPipeline::get_speaker_embedding_shape,
             "Get the expected speaker embedding shape for the loaded model. "
               "SpeechT5: Shape{1, 512}. Kokoro: Shape{510, 1, 256}. "
               "Qwen3 Base: Shape{1, 1, D}.");

    py::class_<Text2SpeechStreamingConfig>(m, "Text2SpeechStreamingConfig", text2speech_streaming_config_docstring)
        .def(py::init<>())
        .def_readwrite("max_holdback_chars", &Text2SpeechStreamingConfig::max_holdback_chars);

    py::class_<Text2SpeechStreamingResult>(m, "Text2SpeechStreamingResult", text2speech_streaming_result_docstring)
        .def(py::init<>())
        .def_readonly("speech", &Text2SpeechStreamingResult::speech)
        .def_readonly("output_sample_rate", &Text2SpeechStreamingResult::output_sample_rate)
        .def_readonly("start_sample", &Text2SpeechStreamingResult::start_sample)
        .def_readonly("is_final", &Text2SpeechStreamingResult::is_final)
        .def_readonly("finish_reason", &Text2SpeechStreamingResult::finish_reason)
        .def_readonly("perf_metrics", &Text2SpeechStreamingResult::perf_metrics);

    py::class_<Text2SpeechStreamingSession>(m, "Text2SpeechStreamingSession", text2speech_streaming_session_docstring)
        .def(py::init([](Text2SpeechPipeline& pipeline,
                         py::object speaker_embedding,
                         const std::optional<SpeechGenerationConfig>& generation_config,
                         const std::optional<Text2SpeechStreamingConfig>& streaming_config,
                         const py::kwargs& kwargs) {
                 // Like generate(): the pipeline's configuration is the base, keyword arguments are applied on top.
                 const std::optional<SpeechGenerationConfig> base_config =
                     generation_config.has_value() ? generation_config : pipeline.get_generation_config();
                 const std::optional<SpeechGenerationConfig> config =
                     update_speech_generation_config_from_kwargs(base_config, kwargs);
                 const ov::Tensor speaker_embedding_tensor =
                     speaker_embedding.is_none() ? ov::Tensor() : speaker_embedding.cast<ov::Tensor>();
                 const Text2SpeechStreamingConfig session_config = streaming_config.value_or(Text2SpeechStreamingConfig{});
                 // Resolving the voice can take a while (reference audio is encoded here).
                 py::gil_scoped_release release;
                 return std::make_unique<Text2SpeechStreamingSession>(pipeline, speaker_embedding_tensor, config,
                                                                      session_config);
             }),
             py::arg("pipeline"),
             py::arg("speaker_embedding") = py::none(),
             py::arg("generation_config") = std::nullopt,
             py::arg("streaming_config") = std::nullopt,
             text2speech_streaming_session_init_docstring)
        .def("push",
             [](Text2SpeechStreamingSession& session, const std::string& text) {
                 py::gil_scoped_release release;
                 session.push(text);
             },
             py::arg("text"),
             "Append text. Never runs inference. Raises after end().")
        .def("end",
             [](Text2SpeechStreamingSession& session) {
                 py::gil_scoped_release release;
                 session.end();
             },
             "Close the text input. May be called once. read() then drains the rest.")
        .def("read",
             [](Text2SpeechStreamingSession& session) {
                 py::gil_scoped_release release;
                 return session.read();
             },
             "Return the next audio, or None if there is nothing to return yet (more text is needed and end() has not "
             "been called) or the final result was already returned.");

    py::class_<SpeechGenerationOutput>(m,
                                       "SpeechGenerationOutput",
                                       "One incremental unit of audio produced for a single add_request() session. "
                                       "output_sample_rate gives the waveform rate in samples per second. "
                                       "The final output also carries resolved Qwen3-TTS Base voice-cloning artifacts.")
        .def(py::init<>())
        .def_readwrite("waveform", &SpeechGenerationOutput::waveform)
        .def_readonly("output_sample_rate", &SpeechGenerationOutput::output_sample_rate)
        .def_readwrite("finish_reason", &SpeechGenerationOutput::finish_reason)
        .def_readwrite("speaker_embedding", &SpeechGenerationOutput::speaker_embedding)
        .def_readwrite("ref_codec_ids", &SpeechGenerationOutput::ref_codec_ids);

    py::class_<SpeechGenerationHandleImpl, std::shared_ptr<SpeechGenerationHandleImpl>>(m, "SpeechGenerationHandle")
        .def("get_status", &SpeechGenerationHandleImpl::get_status)
        .def("can_read", &SpeechGenerationHandleImpl::can_read)
        .def("is_stopped", &SpeechGenerationHandleImpl::is_stopped)
        .def("is_cancelled", &SpeechGenerationHandleImpl::is_cancelled)
        .def("stop",
             &SpeechGenerationHandleImpl::stop,
             py::arg_v("finish_reason", ov::genai::GenerationFinishReason::STOP, "GenerationFinishReason.STOP"))
        .def("cancel", &SpeechGenerationHandleImpl::cancel)
        .def("read", &SpeechGenerationHandleImpl::read, py::call_guard<py::gil_scoped_release>())
        .def("read_all", &SpeechGenerationHandleImpl::read_all, py::call_guard<py::gil_scoped_release>())
        .def("get_perf_metrics", &SpeechGenerationHandleImpl::get_perf_metrics);

    py::class_<Text2SpeechContinuousBatchingPipeline>(m,
                                                      "Text2SpeechContinuousBatchingPipeline",
                                                      text2speech_cb_pipeline_docstring)
        .def(
            py::init([](const std::filesystem::path& models_path,
                        const SchedulerConfig& scheduler_config,
                        const std::string& device,
                        const py::kwargs& kwargs) {
                ScopedVar env_manager(pyutils::ov_tokenizers_module_path());
                const ov::AnyMap properties = pyutils::kwargs_to_any_map(kwargs);
                py::gil_scoped_release rel;
                return std::make_unique<Text2SpeechContinuousBatchingPipeline>(models_path,
                                                                                scheduler_config,
                                                                                device,
                                                                                properties);
            }),
            py::arg("models_path"),
            "folder with tokenizer, talker and code predictor .xml files",
            py::arg("scheduler_config"),
            "scheduler configuration used for PagedAttention-based scheduling of the talker backbone",
            py::arg("device"),
            "device on which inference will be done",
            R"(
            Text2SpeechContinuousBatchingPipeline class constructor.
            models_path (os.PathLike): Path to the model file.
            scheduler_config (SchedulerConfig): Scheduler configuration.
            device (str): Device to run the model on (e.g., CPU).
        )")
        .def(
            "add_request",
            [](Text2SpeechContinuousBatchingPipeline& pipe,
               uint64_t request_id,
               const std::string& text,
               py::object speaker_embedding,
               const py::kwargs& kwargs) -> SpeechGenerationHandle {
                const ov::AnyMap properties = pyutils::kwargs_to_any_map(kwargs);
                const ov::Tensor tensor = speaker_embedding.is_none() ? ov::Tensor() : speaker_embedding.cast<ov::Tensor>();
                py::gil_scoped_release rel;
                return pipe.add_request(request_id, text, tensor, properties);
            },
            py::arg("request_id"),
            py::arg("text"),
            py::arg("speaker_embedding") = py::none(),
            text2speech_cb_add_request_docstring)
        .def("step", [](Text2SpeechContinuousBatchingPipeline& pipe) {
            py::gil_scoped_release rel;
            pipe.step();
        })
        .def("has_non_finished_requests", &Text2SpeechContinuousBatchingPipeline::has_non_finished_requests)
        .def("get_speaker_embedding_shape",
             &Text2SpeechContinuousBatchingPipeline::get_speaker_embedding_shape,
             "Get the expected speaker embedding shape for the loaded model.");
}

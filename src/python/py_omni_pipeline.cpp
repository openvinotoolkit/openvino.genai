// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <filesystem>
#include <optional>
#include <variant>

#include <pybind11/functional.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>
#include <pybind11/stl_bind.h>

#include "openvino/genai/generation_config.hpp"
#include "openvino/genai/omni/pipeline.hpp"
#include "openvino/genai/omni/speech_streamer_base.hpp"
#include "openvino/genai/omni/talker.hpp"
#include "openvino/genai/omni/talker_speech_config.hpp"
#include "openvino/genai/omni/text_source_base.hpp"
#include "omni/talker_speech_config_utils.hpp"
#include "openvino/genai/visual_language/pipeline.hpp"
#include "py_utils.hpp"
#include "tokenizer/tokenizers_path.hpp"

namespace py = pybind11;
namespace pyutils = ov::genai::pybind::utils;

using ov::genai::ChatHistory;
using ov::genai::GenerationConfig;
using ov::genai::OmniDecodedResults;
using ov::genai::OmniPipeline;
using ov::genai::OmniTalkerSpeechConfig;
using ov::genai::OmniTextSourceBase;
using ov::genai::Talker;
using ov::genai::TalkerBase;
using ov::genai::VideoMetadata;
using ov::genai::VLMDecodedResults;
using ov::genai::VLMPipeline;
using ov::genai::VLMPipelineBase;

namespace {

auto omni_talker_speech_config_docstring = R"(
    OmniTalkerSpeechConfig

    Speech-side generation config of OmniPipeline. Qwen3-Omni speaks with a separate talker
    after the thinker text decode. LFM3-Omni emits text and speech frames in one stream: its
    frames are sampled by a depth decoder, which is controlled by the cp_* fields, and the
    talker_* fields and speaker are rejected. Does NOT inherit from GenerationConfig — the text decode
    is steered by a separate GenerationConfig argument to OmniPipeline.generate:

    :param return_audio: Enable speech output. Default True. Set False to short-circuit
        the talker and produce text only.
    :type return_audio: bool

    :param output_mode: Order of text and speech, for models that emit both in one stream
        (LFM3-Omni). Models with a separate talker (Qwen3-Omni) accept only the default.
    :type output_mode: SpeechOutputMode

    :param speaker: Speaker identity — either a name (str) looked up in
        `talker_config.speaker_id`, or an explicit embedding tensor
        ([1, 1, talker_hidden_size], f32). Empty string selects the model's default.
    :type speaker: str | openvino.Tensor

    :param audio_chunk_frames: Number of codec frames accumulated before streaming each
        audio chunk. Must be >= 1. For Qwen3-Omni, each frame decodes to S samples, the product of the
        checkpoint's code2wav `upsample_rates` and `upsampling_ratios`. The code2wav vocoder trims
        its convolutional warmup of W samples once per utterance, so the first chunk of N frames
        yields S*N - W samples and every later chunk yields S*N. Streamed audio has the same length
        as non-streamed audio. This holds while `audio_chunk_left_context_frames` > 0. For the
        standard Qwen3-Omni, S = 1920 (80ms at 24 kHz) and W = 555, so the default first chunk is
        about 297ms and later chunks are 320ms. Every chunk after the first is decoded
        together with up to `audio_chunk_left_context_frames` earlier frames, so the vocoder sees
        their history. That context is decoded again for each chunk, so smaller chunks lower
        time-to-first-audio but spend more vocoder time per second of audio and can fall behind
        real time. For LFM3-Omni, a frame is
        `stft_frame_stack * stft_hop_length` samples of the codec config (1920 for LFM3-Omni-2B).
        The ISTFT overlap at the end of each chunk is held back and emitted with the next chunk,
        and the last chunk flushes it. After the speech streamer returns STOP, the held-back
        samples are dropped.
    :type audio_chunk_frames: int

    :param audio_chunk_left_context_frames: Number of earlier codec frames the code2wav vocoder
        decodes together with each streamed chunk. Their samples are dropped from the output; they
        only give the chunk's first samples the history a non-streamed decode would see. The first
        chunk has no history, so the value is capped by the number of frames already streamed.
        0 decodes every chunk on its own: each chunk then loses the code2wav warmup samples, so
        streamed audio is shorter than non-streamed audio. Larger values give smoother seams
        between chunks but cost more vocoder work per chunk. Default is 25, the
        `left_context_size` of transformers `Qwen3OmniMoeCode2Wav.chunked_decode`. Must be
        <= 4096. Ignored when no speech streamer is set. For LFM3-Omni, the streamed chunks joined
        together always have the same length as the waveform decoded without a speech streamer.
        They also have the same samples when the value covers the codec decoder's receptive field
        (20 frames for LFM3-Omni-2B). Smaller values change the first samples of each chunk.
    :type audio_chunk_left_context_frames: int

    :param max_new_tokens: Cap on talker AR steps. Independent of
        `text_config.max_new_tokens` (which caps the thinker text decode). The talker
        pipeline takes the min of this value and the model's
        `talker_config.talker_max_new_tokens`. For LFM3-Omni it caps the speech frames, while
        `text_config.max_new_tokens` caps every generated slot, text tokens and speech frames together.
    :type max_new_tokens: int

    :param rng_seed: RNG seed for deterministic talker + CodePredictor sampling
        (LFM3-Omni: the depth decoder; sampled text uses `text_config.rng_seed`).
    :type rng_seed: int

    :param talker_temperature, talker_top_k, talker_repetition_penalty: Talker sampling
        overrides. None = keep the checkpoint default loaded from generation_config.json.
    :type talker_temperature: float | None
    :type talker_top_k: int | None
    :type talker_repetition_penalty: float | None

    :param cp_temperature, cp_top_k: CodePredictor sampling
        overrides. Same semantics as talker_*. LFM3-Omni: depth decoder sampling, with the
        audio_temperature and audio_top_k checkpoint defaults.
    :type cp_temperature: float | None
    :type cp_top_k: int | None

    :param cp_repetition_penalty: Depth decoder repetition penalty over the codes each codebook
        emitted in the last audio_repetition_window frames. LFM3-Omni only; None = checkpoint
        default audio_repetition_penalty.
    :type cp_repetition_penalty: float | None
)";

auto omni_pipeline_docstring = R"(
    OmniPipeline — text + speech pipeline (Qwen3-Omni, LFM3-Omni).

    For Qwen3-Omni, composes a VLM pipeline (text generation with hidden-state collection) with
    a Qwen3-Omni speech pipeline (Talker + CodePredictor + Code2Wav). LFM3-Omni has no separate
    talker: its language model emits text and speech frames in one stream, so speech is decoded
    inside the VLM, on the PA or SDPA backend, and get_talker() returns None. Each `generate` call takes two
    configs: a `GenerationConfig text_config` (thinker) and an `OmniTalkerSpeechConfig
    talker_speech_config` (talker + speech). Speech generation is gated per-call by
    `talker_speech_config.return_audio`.

    Two construction paths:

      - Path-based: OmniPipeline(models_path, device, **properties) loads VLM and speech
        models from a single directory. For LFM3-Omni it loads only the VLM, which decodes the speech
        itself.

      - DI: OmniPipeline(vlm_pipeline, talker) reuses an externally-loaded VLMPipeline
        and a TalkerBase subclass for independent device choices or custom backends.

    The DI ctor enforces that the loaded model is Qwen3-Omni capable (model_type == QWEN3_OMNI
    and enable_audio_output); the path ctor also accepts LFM3-Omni. Other models throw at
    construction time.
)";

auto omni_generate_prompt_docstring = R"(
    Generate text and (optionally) speech from a flat prompt.

    :param prompt: Input prompt
    :type prompt: str

    :param images: image tensors. Place with `<ov_genai_image_N>`; prepended if untagged
    :type images: list[ov.Tensor]

    :param videos: video tensors. Place with `<ov_genai_video_N>`; prepended if untagged
    :type videos: list[ov.Tensor]

    :param videos_metadata: metadata for each video (fps, frames_indices). Must be empty or have the same length as videos.
    :type videos_metadata: list[VideoMetadata]

    :param audios: audio tensors. Place with `<ov_genai_audio_N>` anywhere in the prompt; untagged
        audio is prepended, which is the recommended form. Outside a chat, N indexes this list. In a
        chat, N is conversation-absolute: a second turn that adds one audio uses the next global
        index, so `<ov_genai_audio_1>` rather than `<ov_genai_audio_0>`.
    :type audios: list[ov.Tensor]

    :param text_config: thinker text-decode config. None = use the VLM's default
        GenerationConfig loaded from generation_config.json.
    :type text_config: GenerationConfig | None

    :param talker_speech_config: talker + speech-output config. None = a default-
        constructed OmniTalkerSpeechConfig (return_audio=True, model-default speaker).
    :type talker_speech_config: OmniTalkerSpeechConfig | None

    :param streamer: optional streamer for text tokens.
    :type streamer: Callable[[str], bool] | StreamerBase | None

    :param speech_streamer: optional callback or OmniSpeechStreamerBase to receive audio chunks
        during speech generation. Lambda receives ov.Tensor [1, 1, N_samples] and returns
        StreamingStatus (or bool/None).
    :type speech_streamer: Callable[[ov.Tensor], StreamingStatus | bool | None] | OmniSpeechStreamerBase | None

    :return: OmniDecodedResults with `speech_result.waveforms` populated when
        `talker_speech_config.return_audio` is True.
    :rtype: OmniDecodedResults
)";

auto omni_generate_history_docstring = R"(
    Generate text and (optionally) speech from a chat history. Same parameter semantics as the
    prompt overload.

    :param history: Chat history
    :type history: ChatHistory

    :param videos_metadata: metadata for each video (fps, frames_indices). Must be empty or have the same length as videos.
    :type videos_metadata: list[VideoMetadata]
)";

// Trampoline enabling Python subclasses of TalkerBase (injected via the OmniPipeline DI ctor).
class PyTalkerBase : public TalkerBase {
public:
    using TalkerBase::TalkerBase;

    ov::genai::TalkerResults generate(const VLMDecodedResults& vlm_result,
                                      const OmniTalkerSpeechConfig& talker_speech_config,
                                      const ov::genai::OmniSpeechStreamerVariant& speech_streamer) override {
        py::gil_scoped_acquire acquire;
        PYBIND11_OVERRIDE_PURE(ov::genai::TalkerResults,
                               TalkerBase,
                               generate,
                               vlm_result,
                               talker_speech_config,
                               speech_streamer);
    }

    // Reduce the property bag the same way Talker does, then dispatch through the typed
    // override, so a Python backend answers both C++ overloads with one Python method.
    ov::genai::TalkerResults generate(const VLMDecodedResults& vlm_result, const ov::AnyMap& properties) override {
        auto resolved = ov::genai::resolve_talker_properties(get_speech_config(), properties);
        return generate(vlm_result, resolved.config, resolved.speech_streamer);
    }

    // Python has one generate(), so an override receives the OmniTextSourceBase where the batch form
    // receives a VLMDecodedResults and tells them apart by type. Not PURE: TalkerBase.generate()
    // called from that override reaches the base's NotImplemented.
    ov::genai::TalkerResults generate(const std::shared_ptr<OmniTextSourceBase>& text_source,
                                      const OmniTalkerSpeechConfig& talker_speech_config,
                                      const ov::genai::OmniSpeechStreamerVariant& speech_streamer) override {
        py::gil_scoped_acquire acquire;
        PYBIND11_OVERRIDE(ov::genai::TalkerResults,
                          TalkerBase,
                          generate,
                          text_source,
                          talker_speech_config,
                          speech_streamer);
    }

    OmniTalkerSpeechConfig get_speech_config() const override {
        py::gil_scoped_acquire acquire;
        PYBIND11_OVERRIDE_PURE(OmniTalkerSpeechConfig, TalkerBase, get_speech_config);
    }

    void set_speech_config(const OmniTalkerSpeechConfig& config) override {
        py::gil_scoped_acquire acquire;
        PYBIND11_OVERRIDE_PURE(void, TalkerBase, set_speech_config, config);
    }

    std::vector<std::string> list_speakers() const override {
        py::gil_scoped_acquire acquire;
        PYBIND11_OVERRIDE_PURE(std::vector<std::string>, TalkerBase, list_speakers);
    }

    ov::Tensor get_speaker_embedding(const std::string& name) const override {
        py::gil_scoped_acquire acquire;
        PYBIND11_OVERRIDE_PURE(ov::Tensor, TalkerBase, get_speaker_embedding, name);
    }
};

py::object call_omni_generate(OmniPipeline& pipe,
                              const std::string& prompt,
                              const std::vector<ov::Tensor>& images,
                              const std::vector<ov::Tensor>& videos,
                              const std::vector<VideoMetadata>& videos_metadata,
                              const std::vector<ov::Tensor>& audios,
                              const GenerationConfig& text_config,
                              const OmniTalkerSpeechConfig& talker_speech_config,
                              const pyutils::PyBindStreamerVariant& py_streamer,
                              const pyutils::PyBindOmniSpeechStreamerVariant& py_speech_streamer) {
    auto streamer = pyutils::pystreamer_to_streamer(py_streamer);
    auto speech_streamer = pyutils::py_speech_streamer_to_streamer(py_speech_streamer);
    OmniDecodedResults res;
    {
        py::gil_scoped_release rel;
        res = pipe.generate(prompt,
                            images,
                            videos,
                            videos_metadata,
                            audios,
                            text_config,
                            talker_speech_config,
                            streamer,
                            speech_streamer);
    }
    return py::cast(res);
}

py::object call_omni_generate_history(OmniPipeline& pipe,
                                      const ChatHistory& history,
                                      const std::vector<ov::Tensor>& images,
                                      const std::vector<ov::Tensor>& videos,
                                      const std::vector<VideoMetadata>& videos_metadata,
                                      const std::vector<ov::Tensor>& audios,
                                      const GenerationConfig& text_config,
                                      const OmniTalkerSpeechConfig& talker_speech_config,
                                      const pyutils::PyBindStreamerVariant& py_streamer,
                                      const pyutils::PyBindOmniSpeechStreamerVariant& py_speech_streamer) {
    auto streamer = pyutils::pystreamer_to_streamer(py_streamer);
    auto speech_streamer = pyutils::py_speech_streamer_to_streamer(py_speech_streamer);
    OmniDecodedResults res;
    {
        py::gil_scoped_release rel;
        res = pipe.generate(history,
                            images,
                            videos,
                            videos_metadata,
                            audios,
                            text_config,
                            talker_speech_config,
                            streamer,
                            speech_streamer);
    }
    return py::cast(res);
}

}  // namespace

void init_omni_pipeline(py::module_& m) {
    py::enum_<ov::genai::SpeechOutputMode>(m, "SpeechOutputMode",
                                           "Order of text and speech in the answer of a model that emits both in one "
                                           "token stream (LFM3-Omni).")
        .value("INTERLEAVED", ov::genai::SpeechOutputMode::INTERLEAVED,
               "Text and speech alternate in short blocks, so speech starts early.")
        .value("SPEECH_ONLY", ov::genai::SpeechOutputMode::SPEECH_ONLY,
               "The answer is speech only, for example text-to-speech.");

    // Register OmniTalkerSpeechConfig before Talker: Talker's constructor and config
    // accessors reference it, and pybind emits the raw C++ type name in their signatures
    // (which pybind11_stubgen cannot parse) unless the Python type is already registered.
    py::class_<OmniTalkerSpeechConfig>(m, "OmniTalkerSpeechConfig", omni_talker_speech_config_docstring)
        .def(py::init<>())
        .def(py::init<std::filesystem::path>(),
             py::arg("models_path"),
             "folder with config.json (talker_config) for default speaker resolution")
        .def_readwrite("return_audio", &OmniTalkerSpeechConfig::return_audio)
        .def_readwrite("output_mode", &OmniTalkerSpeechConfig::output_mode)
        .def_property(
            "speaker",
            [](const OmniTalkerSpeechConfig& self) -> py::object {
                if (std::holds_alternative<ov::Tensor>(self.speaker)) {
                    return py::cast(std::get<ov::Tensor>(self.speaker));
                }
                return py::cast(std::get<std::string>(self.speaker));
            },
            [](OmniTalkerSpeechConfig& self, py::object value) {
                if (py::isinstance<py::str>(value)) {
                    self.speaker = value.cast<std::string>();
                } else {
                    self.speaker = value.cast<ov::Tensor>();
                }
            },
            "Speaker identity: a name (str) looked up in talker_config.speaker_id, "
            "or an explicit embedding tensor ([1, 1, talker_hidden_size], f32).")
        .def_property(
            "speaker_embedding",
            [](const OmniTalkerSpeechConfig& self) -> py::object {
                if (std::holds_alternative<ov::Tensor>(self.speaker)) {
                    return py::cast(std::get<ov::Tensor>(self.speaker));
                }
                return py::none();
            },
            [](OmniTalkerSpeechConfig& self, py::object value) {
                if (value.is_none()) {
                    // Setting speaker_embedding to None reverts to the string default
                    if (!std::holds_alternative<std::string>(self.speaker)) {
                        self.speaker = std::string{};
                    }
                } else {
                    self.speaker = value.cast<ov::Tensor>();
                }
            },
            "Legacy alias. Reading returns the Tensor if speaker holds one, else None. "
            "Writing sets the Tensor alternative of the speaker variant.")
        .def_readwrite("audio_chunk_frames", &OmniTalkerSpeechConfig::audio_chunk_frames)
        .def_readwrite("audio_chunk_left_context_frames", &OmniTalkerSpeechConfig::audio_chunk_left_context_frames)
        .def_readwrite("max_new_tokens", &OmniTalkerSpeechConfig::max_new_tokens)
        .def_readwrite("rng_seed", &OmniTalkerSpeechConfig::rng_seed)
        .def_readwrite("talker_temperature", &OmniTalkerSpeechConfig::talker_temperature)
        .def_readwrite("talker_top_k", &OmniTalkerSpeechConfig::talker_top_k)
        .def_readwrite("talker_repetition_penalty", &OmniTalkerSpeechConfig::talker_repetition_penalty)
        .def_readwrite("cp_temperature", &OmniTalkerSpeechConfig::cp_temperature)
        .def_readwrite("cp_top_k", &OmniTalkerSpeechConfig::cp_top_k)
        .def_readwrite("cp_repetition_penalty", &OmniTalkerSpeechConfig::cp_repetition_penalty);

    // PyTalkerBase is the trampoline that lets a Python subclass satisfy the pure virtuals.
    auto talker_base = py::class_<TalkerBase, PyTalkerBase, std::shared_ptr<TalkerBase>>(m, "TalkerBase",
        R"(Abstract speech-output backend for OmniPipeline.

        Pure interface with no storage of its own. Subclass to plug a custom talker into
        OmniPipeline; the default implementation is Talker. Subclasses must override
        generate(), get_speech_config(), set_speech_config(), list_speakers(), and
        get_speaker_embedding().

        generate() has two forms that share one Python name: the first argument is a
        VLMDecodedResults on the batch path, and an OmniTextSourceBase when
        GenerationConfig.stream_text2speech is set. An override receives both forms and tells
        them apart by the type of that argument. To refuse the OmniTextSourceBase form, pass
        the call on to TalkerBase.generate(), which raises.)")
        .def(py::init<>())
        .def("list_speakers", &TalkerBase::list_speakers)
        .def("get_speaker_embedding", &TalkerBase::get_speaker_embedding, py::arg("name"))
        .def("get_speech_config",
             &TalkerBase::get_speech_config,
             py::return_value_policy::copy,
             "Return the backend's stored default OmniTalkerSpeechConfig.")
        .def("set_speech_config",
             &TalkerBase::set_speech_config,
             py::arg("config"),
             "Set the backend's stored default OmniTalkerSpeechConfig (validated).");

    py::class_<Talker, TalkerBase, std::shared_ptr<Talker>>(m, "Talker",
        R"(Default OmniPipeline talker for the Qwen3-Omni Talker + CodePredictor + Code2Wav stack.

        Loads the speech submodels from a directory containing
        openvino_talker_model.xml, openvino_code_predictor_model.xml,
        openvino_code2wav_model.xml, plus the talker text-embedding and projection
        submodels and config.json.)")
        .def(py::init([](const std::filesystem::path& model_dir,
                         const std::string& device,
                         const py::kwargs& kwargs) {
                 ScopedVar env_manager(pyutils::ov_tokenizers_module_path());
                 ov::AnyMap properties = pyutils::kwargs_to_any_map(kwargs);
                 py::gil_scoped_release rel;
                 return std::make_shared<Talker>(model_dir, device, properties);
             }),
             py::arg("model_dir"),
             "folder with Qwen3-Omni speech submodels + config.json",
             py::arg("device"),
             "device on which inference will be done",
             R"(
                Talker constructor.
                model_dir (os.PathLike): Folder with Qwen3-Omni speech submodels + config.json.
                device (str): Device to run inference on (e.g., CPU, GPU).
                kwargs: Device properties. ATTENTION_BACKEND="PA" or a scheduler_config runs the talker
                    model on continuous batching (PagedAttention) instead of a stateful infer request;
                    CPU only is validated.
             )")
        .def(py::init([](const ov::genai::ModelsMap& models_map,
                         const OmniTalkerSpeechConfig& config,
                         const std::filesystem::path& config_dir_path,
                         const std::map<std::string, std::string>& device_mapping,
                         const py::kwargs& kwargs) {
                 ScopedVar env_manager(pyutils::ov_tokenizers_module_path());
                 ov::AnyMap properties = pyutils::kwargs_to_any_map(kwargs);
                 py::gil_scoped_release rel;
                 return std::make_shared<Talker>(models_map, config, config_dir_path, device_mapping, properties);
             }),
             py::arg("models_map"),
             "map with decrypted Qwen3-Omni speech submodels: name -> (IR string, weights tensor)",
             py::arg("config"),
             "stored default OmniTalkerSpeechConfig",
             py::arg("config_dir_path"),
             "folder with config.json (and optional generation_config.json)",
             py::arg("device_mapping"),
             "submodel name -> device; entries absent from this map fall back to CPU, "
             "while submodels absent from models_map stay unavailable",
             R"(
                Talker constructor from in-memory model IRs (blob deployment / per-submodel device placement).
                models_map (dict[str, tuple[str, openvino.Tensor]]): Keys: text_embeddings, talker,
                    talker_text_embeddings, talker_projections, code_predictor, code2wav.
                config (OmniTalkerSpeechConfig): Stored default speech config.
                config_dir_path (os.PathLike): Folder with config.json and optional generation_config.json.
                device_mapping (dict[str, str]): Submodel name -> device; entries absent from this map
                    fall back to CPU, while submodels absent from models_map stay unavailable.
                kwargs: Device properties. ATTENTION_BACKEND="PA" or a scheduler_config runs the talker
                    model on continuous batching, as in the constructor above.
             )");

    talker_base.def("generate",
                    [](TalkerBase& self,
                       const VLMDecodedResults& vlm_result,
                       const OmniTalkerSpeechConfig& talker_speech_config,
                       const ov::genai::OmniSpeechStreamerVariant& speech_streamer) {
                        ov::genai::TalkerResults res;
                        {
                            py::gil_scoped_release rel;
                            res = self.generate(vlm_result, talker_speech_config, speech_streamer);
                        }
                        return res;
                    },
                    py::arg("vlm_result"),
                    py::arg("talker_speech_config"),
                    py::arg("speech_streamer") = std::monostate{},
                    "Run speech generation against a VLM result. Override in a subclass. Returns TalkerResults.");

    talker_base.def("generate",
                    [](TalkerBase& self,
                       const std::shared_ptr<OmniTextSourceBase>& text_source,
                       const OmniTalkerSpeechConfig& talker_speech_config,
                       const pyutils::PyBindOmniSpeechStreamerVariant& py_speech_streamer) {
                        const auto speech_streamer = pyutils::py_speech_streamer_to_streamer(py_speech_streamer);
                        ov::genai::TalkerResults res;
                        {
                            py::gil_scoped_release rel;
                            res = self.generate(text_source, talker_speech_config, speech_streamer);
                        }
                        return res;
                    },
                    py::arg("text_source"),
                    py::arg("talker_speech_config"),
                    py::arg("speech_streamer") = std::monostate{},
                    R"(
                        Run speech generation against the read end of a thinker -> talker bridge,
                        consuming the thinker's steps as they arrive so speech starts before text
                        generation finishes. Talker is prefilled as soon as the prompt and the thinker's
                        first token have arrived, then pulls one token per codec step.

                        With a fixed rng_seed the waveform matches the VLMDecodedResults form for the
                        same thinker output, as long as the thinker did not generate an <|im_start|>
                        token. Optional to override; the default raises NotImplemented.

                        :param text_source: Read end of the bridge whose write end is passed to
                            VLMPipeline.generate(..., omni_streamer=...) on another thread.
                        :type text_source: OmniTextSourceBase
                        :return: TalkerResults
                    )");

    talker_base.def("generate",
                    [](TalkerBase& self, const VLMDecodedResults& vlm_result, const py::kwargs& kwargs) {
                        const ov::AnyMap properties = pyutils::kwargs_to_any_map(kwargs);
                        ov::genai::TalkerResults res;
                        {
                            py::gil_scoped_release rel;
                            res = self.generate(vlm_result, properties);
                        }
                        return res;
                    },
                    py::arg("vlm_result"),
                    R"(
                        Run speech generation against a VLM result, configured by keyword arguments.

                        Property-bag form of generate(). Recognized kwargs are the OmniTalkerSpeechConfig
                        fields (return_audio, output_mode, speaker, speaker_embedding, audio_chunk_frames,
                        audio_chunk_left_context_frames, max_new_tokens, rng_seed, talker_temperature,
                        talker_top_k, talker_repetition_penalty, cp_temperature, cp_top_k, cp_repetition_penalty),
                        plus speech_streamer.
                        Unrecognized keys raise. Fields not given fall back to get_speech_config().

                        :return: TalkerResults
                    )");

    py::class_<OmniDecodedResults, VLMDecodedResults>(m, "OmniDecodedResults",
        R"(Result of OmniPipeline.generate.

        Parameters:
        texts:           vector of resulting sequences (inherited from DecodedResults).
        scores:          scores for each sequence (inherited from DecodedResults).
        perf_metrics:    text-side perf metrics (inherited from VLMDecodedResults).
        speech_result:   TalkerResults with waveforms and perf_metrics (inherited from VLMDecodedResults);
                         empty when speech was not requested.
        )")
        .def(py::init<>());

    py::class_<OmniPipeline>(m, "OmniPipeline", omni_pipeline_docstring)
        .def(py::init([](const std::filesystem::path& models_path,
                         const std::string& device,
                         const py::kwargs& kwargs) {
                 ScopedVar env_manager(pyutils::ov_tokenizers_module_path());
                 ov::AnyMap properties = pyutils::kwargs_to_any_map(kwargs);
                 py::gil_scoped_release rel;
                 return std::make_unique<OmniPipeline>(models_path, device, properties);
             }),
             py::arg("models_path"),
             "folder with exported Qwen3-Omni model files (VLM + speech)",
             py::arg("device"),
             "device on which inference will be done",
             R"(
                OmniPipeline path-based constructor.
                models_path (os.PathLike): Path to the folder with exported Qwen3-Omni model files.
                device (str): Device to run the model on (e.g., CPU, GPU).
                kwargs: Device properties.
             )")

        .def(py::init([](const std::shared_ptr<VLMPipelineBase>& vlm,
                         const std::shared_ptr<TalkerBase>& talker) {
                 py::gil_scoped_release rel;
                 return std::make_unique<OmniPipeline>(vlm, talker);
             }),
             py::arg("vlm"),
             py::arg("talker"),
             // The C++ shared_ptr alone does not keep a Python subclass alive; without its Python
             // object, the overrides are lost and a call reaches the pure virtual.
             py::keep_alive<1, 2>(),
             py::keep_alive<1, 3>(),
             R"(
                OmniPipeline dependency-injection constructor.
                Compose a pre-built VLM (thinker) and Talker (speech) so the two stages can use
                independent devices/properties, or so a custom TalkerBase subclass can be injected.
                vlm (VLMPipeline): Backing VLM pipeline. Must be a Qwen3-Omni-capable model loaded
                    with the continuous-batching backend (attention_backend=PA).
                talker (TalkerBase): Backing speech generator (default impl is Talker).
             )")

        .def(
            "generate",
            [](OmniPipeline& pipe,
               const std::string& prompt,
               const std::vector<ov::Tensor>& images,
               const std::vector<ov::Tensor>& videos,
               const std::vector<VideoMetadata>& videos_metadata,
               const std::vector<ov::Tensor>& audios,
               const std::optional<GenerationConfig>& text_config,
               const std::optional<OmniTalkerSpeechConfig>& talker_speech_config,
               const pyutils::PyBindStreamerVariant& streamer,
               const pyutils::PyBindOmniSpeechStreamerVariant& speech_streamer)
                -> py::typing::Union<OmniDecodedResults> {
                GenerationConfig resolved_text_config = text_config.value_or(GenerationConfig{});
                OmniTalkerSpeechConfig resolved_talker_config = talker_speech_config.value_or(OmniTalkerSpeechConfig{});
                return call_omni_generate(pipe,
                                          prompt,
                                          images,
                                          videos,
                                          videos_metadata,
                                          audios,
                                          resolved_text_config,
                                          resolved_talker_config,
                                          streamer,
                                          speech_streamer);
            },
            py::arg("prompt"),
            py::arg("images") = std::vector<ov::Tensor>{},
            py::arg("videos") = std::vector<ov::Tensor>{},
            py::arg("videos_metadata") = std::vector<VideoMetadata>{},
            py::arg("audios") = std::vector<ov::Tensor>{},
            py::arg("text_config") = py::none(),
            py::arg("talker_speech_config") = py::none(),
            py::arg("streamer") = std::monostate(),
            py::arg("speech_streamer") = std::monostate(),
            omni_generate_prompt_docstring)

        .def(
            "generate",
            [](OmniPipeline& pipe,
               const ChatHistory& history,
               const std::vector<ov::Tensor>& images,
               const std::vector<ov::Tensor>& videos,
               const std::vector<VideoMetadata>& videos_metadata,
               const std::vector<ov::Tensor>& audios,
               const std::optional<GenerationConfig>& text_config,
               const std::optional<OmniTalkerSpeechConfig>& talker_speech_config,
               const pyutils::PyBindStreamerVariant& streamer,
               const pyutils::PyBindOmniSpeechStreamerVariant& speech_streamer)
                -> py::typing::Union<OmniDecodedResults> {
                GenerationConfig resolved_text_config = text_config.value_or(GenerationConfig{});
                OmniTalkerSpeechConfig resolved_talker_config = talker_speech_config.value_or(OmniTalkerSpeechConfig{});
                return call_omni_generate_history(pipe,
                                                  history,
                                                  images,
                                                  videos,
                                                  videos_metadata,
                                                  audios,
                                                  resolved_text_config,
                                                  resolved_talker_config,
                                                  streamer,
                                                  speech_streamer);
            },
            py::arg("history"),
            py::arg("images") = std::vector<ov::Tensor>{},
            py::arg("videos") = std::vector<ov::Tensor>{},
            py::arg("videos_metadata") = std::vector<VideoMetadata>{},
            py::arg("audios") = std::vector<ov::Tensor>{},
            py::arg("text_config") = py::none(),
            py::arg("talker_speech_config") = py::none(),
            py::arg("streamer") = std::monostate(),
            py::arg("speech_streamer") = std::monostate(),
            omni_generate_history_docstring)

        .def("get_vlm",
             &OmniPipeline::get_vlm,
             R"(
                Return the underlying VLM (thinker) as a VLMPipelineBase. Useful for inspecting
                model metadata or reusing the same VLM across pipelines via the DI constructor.
             )")

        .def("get_talker",
             // std::optional makes the stub say TalkerBase | None: LFM3-Omni has no talker.
             [](const OmniPipeline& self) -> std::optional<std::shared_ptr<TalkerBase>> {
                 auto talker = self.get_talker();
                 if (!talker) {
                     return std::nullopt;
                 }
                 return talker;
             },
             R"(
                Return the underlying TalkerBase. Speaker enumeration and embedding retrieval
                live here: pipe.get_talker().list_speakers(),
                pipe.get_talker().get_speaker_embedding(name). None for LFM3-Omni, which has no
                separate talker.
             )");
}

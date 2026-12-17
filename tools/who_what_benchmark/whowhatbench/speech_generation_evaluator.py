# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any, Optional, Union

import logging
import os
import io
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import urlopen

import numpy as np
import pandas as pd
import soundfile as sf
import yaml
from importlib.resources import files
from tqdm import tqdm

from .kokoro_phonemes import default_voice, is_phoneme_language, normalize_language, phonemize
from .registry import register_evaluator, BaseEvaluator
from .utils import normalize_text, read_model_json
from .tts_similarity import (
    ScoringConfig,
    TTSSimilarityEvaluator,
    linear_distance_score,
    safe_float,
)

PROMPTS_FILE = "speech_generation_prompts.yaml"
OMNI_PROMPTS_FILE = "text_prompts.yaml"
DEFAULT_SPEAKER_EMBEDDING_REPO_ID = "Xenova/cmu-arctic-xvectors-extracted"
DEFAULT_SPEAKER_EMBEDDING_FILENAME = "cmu_us_slt_arctic-wav-arctic_a0508.bin"
SPEECHT5_SPEAKER_EMB_SHAPE = (1, 512)
KOKORO_SPEAKER_EMB_SHAPE = (510, 1, 256)
KOKORO_SAMPLE_RATE = 24000
QWEN3_OMNI_SAMPLE_RATE = 24000
QWEN3_OMNI_DEFAULT_SPEAKER = "Ethan"
QWEN3_BASE_DEFAULT_REF_AUDIO_URL = "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen3-TTS-Repo/clone.wav"
QWEN3_BASE_DEFAULT_REF_TEXT = (
    "Okay. Yeah. I resent you. I love you. I respect you. But you know what? You blew it! And thanks to you."
)
QWEN3_CUSTOM_VOICE_DEFAULT_SPEAKER = "Ryan"
QWEN3_VOICE_DESIGN_DEFAULT_INSTRUCT = (
    "Male, 17 years old, tenor range, gaining confidence - deeper breath support now, "
    "though vowels still tighten when nervous"
)
LOGGER = logging.getLogger(__name__)


def _prompt_language_key(language: str, prompt_data: dict) -> str:
    """Pick the prompt set that matches the speech language, falling back to English."""
    tag = normalize_language(language)
    if tag in prompt_data:
        return tag
    primary_subtag = tag.split("-")[0]
    if primary_subtag in prompt_data:
        return primary_subtag
    return "en"


class _Speech:
    def __init__(self, data):
        self.data = data


class _SpeechResult:
    def __init__(self, data, sample_rate: int, text: str = ""):
        self.speeches = [_Speech(data)]
        self.output_sample_rate = sample_rate
        self.text = text


SPEAKER_SCORE_COL = "speaker score"
CONTENT_SCORE_COL = "content score"
DURATION_SCORE_COL = "duration score"
ACOUSTIC_SCORE_COL = "acoustic score"
TEXT_WER_COL = "text WER"
TEXT_SIM_COL = "text similarity"
OVERALL_SCORE_COL = "overall similarity"
TEXT_COL = "generated_text"


def _qwen3_omni_speakers(source: Any) -> list[str]:
    """Return supported Qwen3-Omni speaker names from a transformers config, dict, or model dir."""
    if source is None:
        return []
    if isinstance(source, (str, Path)):
        config_path = Path(source) / "config.json"
        if not config_path.exists():
            return []
        try:
            import json

            with config_path.open("r", encoding="utf-8") as config_file:
                source = json.load(config_file)
        except Exception:
            LOGGER.debug("Failed to read %s; speaker validation disabled.", config_path, exc_info=True)
            return []

    talker = source.get("talker_config") if isinstance(source, dict) else getattr(source, "talker_config", None)
    if talker is None:
        return []
    speaker_id = talker.get("speaker_id") if isinstance(talker, dict) else getattr(talker, "speaker_id", None)
    return list(speaker_id.keys()) if isinstance(speaker_id, dict) else []


def _read_audio_file(path_or_url: str, log_label: str = "audio"):
    """Read audio from a local path or HTTP(S) URL and return (audio_data, sample_rate)."""
    normalized = path_or_url.strip()
    if normalized.lower().startswith(("http://", "https://")):
        parsed_url = urlparse(normalized)
        if parsed_url.scheme not in {"http", "https"}:
            raise ValueError(
                f"Unsupported URL scheme for {log_label}: '{parsed_url.scheme}'. Only http and https are allowed."
            )
        if not parsed_url.netloc:
            raise ValueError(f"Invalid URL for {log_label}: '{path_or_url}'.")

        LOGGER.info("Downloading %s from URL: %s", log_label, path_or_url)
        try:
            with urlopen(path_or_url, timeout=30) as response:  # nosec B310
                return sf.read(
                    io.BytesIO(response.read()),
                    dtype="float32",
                    always_2d=False,
                )
        except Exception as exc:
            raise ValueError(f"Failed to read {log_label} from '{path_or_url}': {exc}") from exc

    return sf.read(path_or_url, dtype="float32", always_2d=False)


class _Qwen3OmniSpeakerMixin:
    """Speaker resolution logic shared by Qwen3-Omni HF and GenAI wrappers."""

    model_type = "speech-generation"
    prompts_file = OMNI_PROMPTS_FILE

    def _init_speakers(self, supported_speakers: list[str], requested_default: str) -> None:
        self.supported_speakers = supported_speakers
        # Case-insensitive lookup: user-supplied "ethan" resolves to the model's "Ethan".
        self._speaker_map = {s.strip().lower(): s for s in supported_speakers if isinstance(s, str) and s.strip()}
        self.default_speaker = self._pick_default(requested_default)

    def _pick_default(self, requested: str) -> str:
        requested = requested.strip() if isinstance(requested, str) else ""
        if requested.lower() in self._speaker_map:
            return self._speaker_map[requested.lower()]
        if not self.supported_speakers:
            return requested or QWEN3_OMNI_DEFAULT_SPEAKER
        fallback = sorted(self.supported_speakers, key=str.lower)[0]
        if requested:
            LOGGER.info(
                "Qwen3-Omni speaker '%s' is unavailable for this model. Falling back to '%s'.",
                requested,
                fallback,
            )
        return fallback

    def get_speaker_embedding_shape(self) -> tuple:
        return (1, 1)

    def _resolve_speaker(self, voice: str) -> str:
        speaker = voice.strip() if isinstance(voice, str) and voice.strip() else self.default_speaker
        if not self._speaker_map:
            return speaker
        resolved = self._speaker_map.get(speaker.lower())
        if resolved is None:
            supported = ", ".join(sorted(self.supported_speakers, key=str.lower))
            raise ValueError(
                f"Unsupported Qwen3-Omni speaker '{speaker}'. Supported speakers for this model: {supported}."
            )
        return resolved

    @staticmethod
    def _reject_unsupported_inputs(speaker_embedding: Any, language: str) -> None:
        if speaker_embedding is not None:
            raise ValueError(
                "Qwen3-Omni selects the voice by a named speaker and does not accept speaker embeddings. "
                "Use --speech-voice with a supported speaker name."
            )
        if isinstance(language, str) and language.strip():
            raise ValueError(
                "Qwen3-Omni does not support language selection via --speech-language "
                "(it is currently supported only for Kokoro). Remove --speech-language."
            )


class SpeechT5Wrapper:
    """Wrapper for SpeechT5 models (HF/Optimum)."""

    def __init__(self, model, processor, vocoder):
        self.model = model
        self.processor = processor
        self.vocoder = vocoder
        self.model_type = "speech-generation"

    def __getattr__(self, attr):
        if attr in self.__dict__:
            return getattr(self, attr)
        return getattr(self.model, attr)

    def get_speaker_embedding_shape(self):
        # SpeechT5 expects a single xvector with 512 values.
        return SPEECHT5_SPEAKER_EMB_SHAPE

    @staticmethod
    def resolve_default_speaker_embedding_file() -> str:
        from huggingface_hub import hf_hub_download

        embedding_file = hf_hub_download(
            repo_id=DEFAULT_SPEAKER_EMBEDDING_REPO_ID,
            filename=DEFAULT_SPEAKER_EMBEDDING_FILENAME,
            repo_type="dataset",
        )
        LOGGER.info(
            "Using default speaker embeddings for SpeechT5: %s/%s -> %s",
            DEFAULT_SPEAKER_EMBEDDING_REPO_ID,
            DEFAULT_SPEAKER_EMBEDDING_FILENAME,
            embedding_file,
        )
        return embedding_file

    def generate(self, prompt, speaker_embedding=None, **_kwargs):
        if speaker_embedding is None:
            raise ValueError(
                "This model requires speaker embeddings but none were provided. "
                "Pass --speaker_embeddings with a .bin or .npy float32 xvector file."
            )

        import torch

        input_data = self.processor(text=[prompt], return_tensors="pt", padding=True, truncation=True)
        if hasattr(input_data, "pop"):
            input_data.pop("token_type_ids", None)

        input_tokens = (
            input_data["input_ids"] if hasattr(input_data, "keys") and "input_ids" in input_data else input_data
        )
        if isinstance(input_tokens, (list, tuple)):
            input_tokens = torch.tensor(input_tokens, dtype=torch.long)
        elif not isinstance(input_tokens, torch.Tensor):
            input_tokens = torch.as_tensor(input_tokens)
        if input_tokens.ndim == 1:
            input_tokens = input_tokens.unsqueeze(0)

        emb = torch.as_tensor(
            speaker_embedding.data if hasattr(speaker_embedding, "data") else speaker_embedding,
            dtype=torch.float32,
        )
        if emb.ndim == 1:
            emb = emb.unsqueeze(0)

        # Align HF inputs with the model; keep FP32 inputs for the Optimum OpenVINO backend.
        if isinstance(self.model, torch.nn.Module):
            input_tokens = input_tokens.to(device=self.model.device)
            emb = emb.to(device=self.model.device, dtype=self.model.dtype)

        generation_kwargs = {"speaker_embeddings": emb}
        if self.vocoder is not None:
            generation_kwargs["vocoder"] = self.vocoder

        with torch.inference_mode():
            output = self.model.generate(input_tokens, **generation_kwargs)
            if isinstance(output, tuple):
                output = output[0]
            # Convert audio to FP32 because PyTorch cannot export BF16 tensors to NumPy.
            speech = torch.as_tensor(output).detach().float().cpu().reshape(-1).numpy()

        return _SpeechResult(speech, 16000)


class KokoroModelWrapper:
    """Unified wrapper for Kokoro (HF or Optimum) via KPipeline.

    HF path uses KModel + KPipeline.
    Optimum path uses OVModelForTextToSpeechSeq2Seq preprocess_input() + generate().
    """

    def __init__(self, model_id, ov_model=None, torch_dtype=None):
        import torch

        if torch_dtype not in (None, torch.float32):
            raise ValueError(
                "Kokoro creates FP32 intermediate tensors that conflict with FP16/BF16 weights. Use --torch-dtype fp32."
            )
        if ov_model is not None and torch_dtype is not None:
            raise ValueError("--torch-dtype is not supported when ov_model is provided.")

        from kokoro import KPipeline
        from kokoro.model import KModel

        self.model_type = "speech-generation"
        self._model_id = str(model_id)
        self._lang_code = "a"
        self._ov_model = ov_model

        if ov_model is not None:
            self._kmodel = None
            self._pipeline = None
        else:
            model_dir = Path(self._model_id)
            if model_dir.is_dir():
                config_path = model_dir / "config.json"
                if not config_path.exists():
                    raise ValueError(f"Kokoro local model directory is missing config.json: {config_path}")
                self._kmodel = KModel(config=str(config_path))
            else:
                # if model_id is not a local directory, KModel will fetch config using repo_id.
                self._kmodel = KModel(repo_id=self._model_id)

            if torch_dtype is not None:
                self._kmodel.to(dtype=torch_dtype)

            self._pipeline = KPipeline(lang_code=self._lang_code, model=self._kmodel)

    @staticmethod
    def _normalize_kokoro_lang_code(language: str) -> str:
        if not isinstance(language, str) or language.strip() == "":
            return "a"

        normalized = normalize_language(language)
        lang_map = {
            "en-us": "a",
            "en-gb": "b",
            "es": "e",
            "fr-fr": "f",
            "hi": "h",
            "it": "i",
            "pt-br": "p",
            "ja": "j",
            "zh": "z",
        }
        if normalized in lang_map:
            return lang_map[normalized]
        if len(normalized) == 1:
            return normalized

        raise ValueError(
            f"Unsupported Kokoro language '{language}'. Use one of: en-us, en-gb, es, fr-fr, hi, it, pt-br, ja, zh."
        )

    def get_speaker_embedding_shape(self):
        return KOKORO_SPEAKER_EMB_SHAPE

    @staticmethod
    def default_speech_voice(language):
        return default_voice(language)

    def generate(self, prompt, speaker_embedding=None, language="", voice="", **_kwargs):
        requested_lang_code = self._normalize_kokoro_lang_code(language)
        selected_voice = voice.strip() if isinstance(voice, str) else ""
        if not selected_voice:
            selected_voice = "af_heart"

        # if optimum path
        if self._ov_model is not None:
            preprocess_kwargs = {
                "text": prompt,
                "lang_code": requested_lang_code,
            }
            if speaker_embedding is not None:
                preprocess_kwargs["speaker_embedding"] = (
                    speaker_embedding.data if hasattr(speaker_embedding, "data") else speaker_embedding
                )
            else:
                preprocess_kwargs["voice"] = selected_voice

            preprocessed = self._ov_model.preprocess_input(**preprocess_kwargs)
            output = self._ov_model.generate(**preprocessed)

            try:
                import torch

                if isinstance(output, torch.Tensor):
                    audio = output.detach().cpu().reshape(-1).numpy()
                else:
                    audio = torch.as_tensor(output).cpu().reshape(-1).numpy()
            except ImportError:
                audio = np.asarray(output, dtype=np.float32).reshape(-1)

            return _SpeechResult(audio, KOKORO_SAMPLE_RATE)

        if requested_lang_code != self._lang_code:
            self._lang_code = requested_lang_code
            from kokoro import KPipeline

            # Recreate pipeline with new language using the same underlying KModel.
            self._pipeline = KPipeline(lang_code=self._lang_code, model=self._kmodel)

        generator = self._pipeline(prompt, voice=selected_voice)
        result = next(iter(generator), None)
        if result is None:
            raise ValueError("Kokoro pipeline returned no audio output.")

        audio = result.audio

        return _SpeechResult(audio, KOKORO_SAMPLE_RATE)


def _seed_deterministic_generation():
    import torch

    torch.manual_seed(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def is_kokoro_genai_model(model) -> bool:
    """Is this a Kokoro text-to-speech model, judged from its metadata rather than from a voices/ directory?

    A Kokoro export does not have to ship voice packs, and a voices/ directory is not Kokoro-specific, so
    `voices/` alone cannot decide. The checks mirror the C++ `Text2SpeechPipeline` backend resolution, which
    accepts the Kokoro architecture name or a Kokoro-style `vocab` next to an `openvino_model.xml`.
    """
    config = getattr(model, "config", None)
    if isinstance(config, dict):
        model_type = str(config.get("model_type", ""))
        export_model_type = str(config.get("export_model_type", ""))
    elif config is not None:
        model_type = str(getattr(config, "model_type", ""))
        export_model_type = str(getattr(config, "export_model_type", ""))
    else:
        model_type = export_model_type = ""

    if model_type.strip().lower() == "kokoro" or export_model_type.strip().lower() == "kokoro":
        return True

    if not hasattr(model, "model_dir"):
        return False

    config = read_model_json(model.model_dir, "config.json")
    if not isinstance(config, dict):
        return False

    if str(config.get("model_type", "")).strip().lower() == "kokoro":
        return True
    if str(config.get("export_model_type", "")).strip().lower() == "kokoro":
        return True
    architectures = config.get("architectures") or []
    if isinstance(architectures, str):
        architectures = [architectures]
    for architecture in architectures:
        if "kokoro" in str(architecture).lower():
            return True
    # Kokoro exports carry a phoneme `vocab` in config.json plus the compiled graph next to it.
    if isinstance(config.get("vocab"), dict) and (Path(str(model.model_dir)) / "openvino_model.xml").is_file():
        return True
    return False


class GenAIKokoroSpeechWrapper:
    """Adds the caller-side G2P that OpenVINO GenAI expects for the Kokoro languages it has no text front end for.

    GenAI serves zh and ja only with `input_type="phonemes"`, so for those languages the prompt is phonemized with
    misaki and sent as phonemes. Every other language and every attribute is passed through to the wrapped model.
    """

    def __init__(self, model):
        self._model = model

    def __getattr__(self, attr):
        if attr == "_model":  # not set yet (copy/unpickle): do not recurse
            raise AttributeError(attr)
        return getattr(self._model, attr)

    @staticmethod
    def default_speech_voice(language):
        return default_voice(language)

    def generate(self, prompt, speaker_embedding=None, **generation_properties):
        language = generation_properties.get("language", "")
        if is_phoneme_language(language):
            # The tag is normalized because a regional/script alias (zh-tw, ja-jp) is not a valid Kokoro language.
            phoneme_language = normalize_language(language)
            prompt = phonemize(prompt, phoneme_language)
            generation_properties["language"] = phoneme_language
            generation_properties["input_type"] = "phonemes"
        return self._model.generate(prompt, speaker_embedding, **generation_properties)


class Qwen3OmniSpeechWrapper(_Qwen3OmniSpeakerMixin):
    """Wrapper for Qwen3-Omni HF (transformers) or Optimum models that emit speech via the talker module."""

    def __init__(self, model, processor, default_speaker=QWEN3_OMNI_DEFAULT_SPEAKER):
        self.model = model
        self.processor = processor
        self._dtypes_aligned = False
        self._init_speakers(_qwen3_omni_speakers(getattr(model, "config", None)), default_speaker)

    def __getattr__(self, attr):
        return getattr(self.model, attr)

    def _align_hf_talker_dtype_if_needed(self):
        """Reconcile talker/thinker dtypes on the underlying HF model.

        The dense Qwen3-Omni checkpoint ships the thinker and talker in different precisions,
        which breaks the CPU matmul between them. We cast the talker's text_projection to the
        thinker's dtype and monkey-patch `_get_talker_user_parts` to cast the intermediate
        hidden states, so the two modules can interoperate. Runs at most once per wrapper.
        """
        if self._dtypes_aligned:
            return
        self._dtypes_aligned = True

        try:
            import types
            import torch

            thinker_dtype = self.model.thinker.get_input_embeddings().weight.dtype
            talker = self.model.talker
            projection = talker.text_projection
            projection_params = list(projection.parameters())
            projection_dtype = projection_params[0].dtype if projection_params else thinker_dtype

            if projection_dtype != thinker_dtype:
                talker.text_projection = projection.to(dtype=thinker_dtype)
                LOGGER.info(
                    "Aligned Qwen3-Omni talker text_projection dtype from %s to %s.",
                    projection_dtype,
                    thinker_dtype,
                )

            if talker.dtype == thinker_dtype or getattr(self.model, "_wwb_talker_dtype_patch_applied", False):
                return

            def _patched_get_talker_user_parts(
                model_self, im_start_index, segment_end_index, multimodal_mask, thinker_hidden, thinker_embed
            ):
                talker = model_self.talker
                user_talker_part = torch.empty(
                    (1, segment_end_index - im_start_index, model_self.config.talker_config.text_config.hidden_size),
                    device=talker.device,
                    dtype=talker.dtype,
                )
                user_mm_mask = multimodal_mask[:, im_start_index:segment_end_index]

                if user_mm_mask.any():
                    mm_input = thinker_hidden[:, im_start_index:segment_end_index][user_mm_mask]
                    user_talker_part[user_mm_mask] = talker.hidden_projection(mm_input).to(
                        talker.device, dtype=user_talker_part.dtype
                    )

                text_input = thinker_embed[:, im_start_index:segment_end_index][~user_mm_mask]
                user_talker_part[~user_mm_mask] = talker.text_projection(text_input).to(
                    talker.device, dtype=user_talker_part.dtype
                )
                return user_talker_part

            self.model._get_talker_user_parts = types.MethodType(_patched_get_talker_user_parts, self.model)
            self.model._wwb_talker_dtype_patch_applied = True
            LOGGER.info(
                "Applied WWB Qwen3-Omni CPU dtype compatibility patch (talker=%s, thinker=%s).",
                talker.dtype,
                thinker_dtype,
            )
        except Exception:
            # Model internals differ between versions; leave the model unmodified on any mismatch.
            LOGGER.debug("Qwen3-Omni talker/thinker dtype patch skipped.", exc_info=True)

    def generate(self, prompt, speaker_embedding=None, language="", voice="", **_kwargs):
        self._reject_unsupported_inputs(speaker_embedding, language)

        import torch

        _seed_deterministic_generation()

        speaker = self._resolve_speaker(voice)
        conversation = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        inputs = self.processor.apply_chat_template(
            conversation,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )

        # Optimum OVModelForMultimodalLM keeps CPU torch tensors and has no torch device attribute;
        # HF models expose one and require inputs to live on it.
        device = getattr(self.model, "device", None)
        if isinstance(device, torch.device):
            inputs = inputs.to(device)

        with torch.inference_mode():
            self._align_hf_talker_dtype_if_needed()

            # HF rejects temperature=0 but honors do_sample=False; Optimum ignores do_sample.
            if type(self.model).__module__.startswith("transformers"):
                greedy_kwargs = {"thinker_do_sample": False, "talker_do_sample": False}
            else:
                greedy_kwargs = {"thinker_temperature": 0, "talker_temperature": 0}
            output = self.model.generate(
                **inputs,
                speaker=speaker,
                return_audio=True,
                thinker_max_new_tokens=128,
                talker_max_new_tokens=128,
                thinker_eos_token_id=151645,
                **greedy_kwargs,
            )

        if isinstance(output, (tuple, list)):
            thinker_sequences, audio = output[0], output[1]
        else:
            thinker_sequences = getattr(output, "sequences", None)
            audio = getattr(output, "audio", None)
        if audio is None:
            raise ValueError("Qwen3-Omni did not return audio. Ensure the talker module is enabled.")

        speech = torch.as_tensor(audio).detach().cpu().reshape(-1).float().numpy()

        # Decode only the newly generated tokens (drop the prompt prefix). The talker's audio is
        # conditioned step-by-step on these tokens' hidden states, so this transcript matches the
        # audio and can be compared to the reference transcript.
        text = ""
        if thinker_sequences is not None:
            input_ids = inputs.get("input_ids") if hasattr(inputs, "get") else None
            prompt_len = input_ids.shape[-1] if isinstance(input_ids, torch.Tensor) else 0
            generated_ids = thinker_sequences[0, prompt_len:] if prompt_len else thinker_sequences[0]
            text = self.processor.batch_decode(
                [generated_ids], skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]

        return _SpeechResult(speech, QWEN3_OMNI_SAMPLE_RATE, text=text)


class GenAIOmniSpeechWrapper(_Qwen3OmniSpeakerMixin):
    """Adapts openvino_genai.OmniPipeline to the speech-generation evaluator interface."""

    def __init__(self, pipe, model_dir, default_speaker=QWEN3_OMNI_DEFAULT_SPEAKER):
        self.pipe = pipe
        self.model_dir = model_dir
        self._init_speakers(_qwen3_omni_speakers(model_dir), default_speaker)

    def generate(self, prompt, speaker_embedding=None, language="", voice="", **_kwargs):
        self._reject_unsupported_inputs(speaker_embedding, language)

        import openvino_genai

        _seed_deterministic_generation()

        text_config = self.pipe.get_vlm().get_generation_config()
        text_config.do_sample = False
        text_config.max_new_tokens = 128
        text_config.eos_token_id = 151645

        talker_speech_config = openvino_genai.OmniTalkerSpeechConfig()
        talker_speech_config.return_audio = True
        talker_speech_config.speaker = self._resolve_speaker(voice)
        talker_speech_config.max_new_tokens = 128
        talker_speech_config.rng_seed = 42
        talker_speech_config.talker_top_k = 1
        talker_speech_config.cp_top_k = 1

        result = self.pipe.generate(
            prompt,
            text_config=text_config,
            talker_speech_config=talker_speech_config,
        )

        speech_outputs = getattr(result.speech_result, "waveforms", None)
        if speech_outputs is None or len(speech_outputs) == 0:
            raise ValueError("OmniPipeline did not return audio. Ensure the talker module is enabled.")

        speech = np.asarray(speech_outputs[0].data, dtype=np.float32).reshape(-1)
        texts = getattr(result, "texts", None) or []
        return _SpeechResult(speech, QWEN3_OMNI_SAMPLE_RATE, text=texts[0] if texts else "")


class Qwen3CustomVoiceWrapper:
    """Unified wrapper for Qwen3 CustomVoice models via HF or GenAI backends."""

    def __init__(self, model):
        self.model = model
        self.model_type = "speech-generation"

    def __getattr__(self, attr):
        if attr in self.__dict__:
            return getattr(self, attr)
        return getattr(self.model, attr)

    def get_speaker_embedding_shape(self):
        return None

    def generate(self, prompt, speaker_embedding=None, language="", voice="", instruct="", **kwargs):
        if speaker_embedding is not None:
            LOGGER.debug("Ignoring speaker_embedding for Qwen3 CustomVoice.")

        selected_speaker = voice.strip() if isinstance(voice, str) else ""
        if not selected_speaker:
            selected_speaker = QWEN3_CUSTOM_VOICE_DEFAULT_SPEAKER

        selected_language = language.strip() if isinstance(language, str) else ""
        resolved_language = selected_language or "Auto"
        selected_instruct = instruct.strip() if isinstance(instruct, str) else ""

        # Keep WWB speech comparisons deterministic for Qwen3 unless explicitly overridden.
        kwargs.setdefault("do_sample", False)
        kwargs.setdefault("subtalker_dosample", False)
        kwargs.setdefault("non_streaming_mode", True)
        kwargs.setdefault("repetition_penalty", 1.2)

        # HF pipeline uses 'generate_custom_voice' API
        if hasattr(self.model, "generate_custom_voice"):
            wavs, sample_rate = self.model.generate_custom_voice(
                text=prompt,
                speaker=selected_speaker,
                language=resolved_language,
                instruct=selected_instruct,
                **kwargs,
            )
            return _SpeechResult(np.array(wavs[0]).reshape(-1), sample_rate)

        # Optimum uses preprocess_input + generate
        if hasattr(self.model, "preprocess_input"):
            preprocess_kwargs = {
                "text": [prompt],
                "language": [resolved_language],
                "speaker": selected_speaker,
            }
            if selected_instruct:
                preprocess_kwargs["instruct"] = selected_instruct
            inputs = self.model.preprocess_input(**preprocess_kwargs)
            speeches = self.model.generate(**inputs, **kwargs)

            if isinstance(speeches, list):
                speech = speeches[0]
            else:
                speech = speeches

            waveform = speech.numpy() if hasattr(speech, "numpy") else np.asarray(speech)
            return _SpeechResult(np.asarray(waveform, dtype=np.float32).reshape(-1), int(self.model.sampling_rate))

        # GenAI
        generation_properties = {"speaker": selected_speaker}
        generation_properties["language"] = resolved_language
        if selected_instruct:
            generation_properties["instruct"] = selected_instruct

        generation_properties.update(kwargs)

        return self.model.generate(prompt, **generation_properties)


class Qwen3VoiceDesignWrapper:
    """Unified wrapper for Qwen3 VoiceDesign models via HF or GenAI backends."""

    def __init__(self, model):
        self.model = model
        self.model_type = "speech-generation"

    def __getattr__(self, attr):
        if attr in self.__dict__:
            return getattr(self, attr)
        return getattr(self.model, attr)

    def get_speaker_embedding_shape(self):
        return None

    def generate(self, prompt, speaker_embedding=None, language="", voice="", instruct="", **kwargs):
        if speaker_embedding is not None:
            LOGGER.debug("Ignoring speaker_embedding for Qwen3 VoiceDesign.")

        selected_language = language.strip() if isinstance(language, str) else ""
        resolved_language = selected_language or "Auto"
        selected_instruct = instruct.strip() if isinstance(instruct, str) else ""
        if not selected_instruct:
            selected_instruct = QWEN3_VOICE_DESIGN_DEFAULT_INSTRUCT

        # Keep WWB speech comparisons deterministic for Qwen3 unless explicitly overridden.
        kwargs.setdefault("do_sample", False)
        kwargs.setdefault("subtalker_dosample", False)
        kwargs.setdefault("non_streaming_mode", True)
        kwargs.setdefault("repetition_penalty", 1.2)

        # HF pipeline uses 'generate_voice_design' API
        if hasattr(self.model, "generate_voice_design"):
            wavs, sample_rate = self.model.generate_voice_design(
                text=prompt,
                language=resolved_language,
                instruct=selected_instruct,
                **kwargs,
            )
            return _SpeechResult(np.array(wavs[0]).reshape(-1), sample_rate)

        # Optimum uses preprocess_input + generate
        if hasattr(self.model, "preprocess_input"):
            preprocess_kwargs = {
                "text": [prompt],
                "language": [resolved_language],
            }
            if selected_instruct:
                preprocess_kwargs["instruct"] = selected_instruct
            inputs = self.model.preprocess_input(**preprocess_kwargs)
            speeches = self.model.generate(**inputs, **kwargs)

            if isinstance(speeches, list):
                speech = speeches[0]
            else:
                speech = speeches

            waveform = speech.numpy() if hasattr(speech, "numpy") else np.asarray(speech)
            return _SpeechResult(np.asarray(waveform, dtype=np.float32).reshape(-1), int(self.model.sampling_rate))

        # GenAI
        generation_properties = {}
        generation_properties["language"] = resolved_language
        if selected_instruct:
            generation_properties["instruct"] = selected_instruct

        generation_properties.update(kwargs)

        return self.model.generate(prompt, **generation_properties)


class Qwen3BaseWrapper:
    """Unified wrapper for Qwen3 Base models via HF or GenAI backends."""

    def __init__(self, model):
        self.model = model
        self.model_type = "speech-generation"
        self._last_ref_audio_key = None
        self._last_ref_audio_data = None
        self._last_ref_audio_sample_rate = None

    def __getattr__(self, attr):
        if attr in self.__dict__:
            return getattr(self, attr)
        return getattr(self.model, attr)

    def get_speaker_embedding_shape(self):
        return None

    def generate(
        self,
        prompt,
        speaker_embedding=None,
        language="",
        voice="",
        instruct="",
        ref_audio="",
        ref_text="",
        **kwargs,
    ):
        if speaker_embedding is not None:
            LOGGER.debug("Ignoring speaker_embedding for Qwen3 Base.")

        selected_language = language.strip() if isinstance(language, str) else ""
        resolved_language = selected_language or "Auto"
        selected_instruct = instruct.strip() if isinstance(instruct, str) else ""
        selected_ref_text = ref_text.strip() if isinstance(ref_text, str) else ""
        selected_ref_audio = ref_audio.strip() if isinstance(ref_audio, str) else ""

        if not selected_ref_audio:
            selected_ref_audio = QWEN3_BASE_DEFAULT_REF_AUDIO_URL
            # if --speech-ref-audio wasn't specified, we also set ref text.
            # This enables ICL mode by default.
            if not selected_ref_text:
                selected_ref_text = QWEN3_BASE_DEFAULT_REF_TEXT

        if selected_ref_audio == self._last_ref_audio_key and self._last_ref_audio_data is not None:
            audio_data = self._last_ref_audio_data
            sample_rate = self._last_ref_audio_sample_rate
        else:
            audio_data, sample_rate = _read_audio_file(selected_ref_audio, log_label="reference audio")
            self._last_ref_audio_key = selected_ref_audio
            self._last_ref_audio_data = audio_data
            self._last_ref_audio_sample_rate = sample_rate

        if sample_rate != 24000:
            raise ValueError(
                f"Qwen3 Base strict check failed: reference audio sample rate must be 24000 Hz, got {sample_rate} Hz "
                f"for '{selected_ref_audio}'."
            )
        ref_audio_waveform = np.asarray(audio_data, dtype=np.float32)
        if ref_audio_waveform.ndim > 1:
            ref_audio_waveform = np.mean(ref_audio_waveform, axis=-1, dtype=np.float32)
        ref_audio_tuple = (ref_audio_waveform.reshape(-1), int(sample_rate))

        # Keep WWB speech comparisons deterministic for Qwen3 unless explicitly overridden.
        kwargs.setdefault("do_sample", False)
        kwargs.setdefault("subtalker_dosample", False)
        # GenAI currently defaults non_streaming_mode to True, whereas HF seems to default
        # it to False. So, force them both to True for now...
        kwargs.setdefault("non_streaming_mode", True)
        # Qwen3 Base currently behaves better in WWB with a slightly stronger repetition penalty.
        kwargs.setdefault("repetition_penalty", 1.2)

        # HF pipeline uses 'generate_voice_clone' API
        if hasattr(self.model, "generate_voice_clone"):
            if not selected_ref_text:
                # HF Base requires x_vector_only_mode for ref-audio-only cloning.
                kwargs.setdefault("x_vector_only_mode", True)

            wavs, sample_rate = self.model.generate_voice_clone(
                text=prompt,
                language=resolved_language,
                instruct=selected_instruct,
                ref_audio=ref_audio_tuple,
                ref_text=selected_ref_text if selected_ref_text else None,
                **kwargs,
            )
            return _SpeechResult(np.array(wavs[0]).reshape(-1), sample_rate)

        # Optimum uses preprocess_input + generate
        if hasattr(self.model, "preprocess_input"):
            preprocess_kwargs = {
                "text": [prompt],
                "language": [resolved_language],
                "ref_audio": ref_audio_tuple,
            }
            if selected_ref_text:
                preprocess_kwargs["ref_text"] = selected_ref_text
            else:
                preprocess_kwargs["x_vector_only_mode"] = True

            # x_vector_only_mode is consumed by preprocess_input in Optimum, not generate.
            kwargs.pop("x_vector_only_mode", None)

            inputs = self.model.preprocess_input(**preprocess_kwargs)
            speeches = self.model.generate(**inputs, **kwargs)

            if isinstance(speeches, list):
                speech = speeches[0]
            else:
                speech = speeches

            waveform = speech.numpy() if hasattr(speech, "numpy") else np.asarray(speech)
            return _SpeechResult(np.asarray(waveform, dtype=np.float32).reshape(-1), int(self.model.sampling_rate))

        # GenAI
        generation_properties = {}
        generation_properties["language"] = resolved_language
        if selected_instruct:
            generation_properties["instruct"] = selected_instruct
        if selected_ref_text:
            generation_properties["ref_text"] = selected_ref_text

        import openvino as ov

        generation_properties["ref_audio"] = ov.Tensor(ref_audio_waveform.reshape(-1))

        generation_properties.update(kwargs)

        result = self.model.generate(prompt, **generation_properties)

        return result


def _safe_metric_mean(values):
    arr = np.array([np.nan if value is None else value for value in values], dtype=float)
    if np.isnan(arr).all():
        return np.nan
    return np.nanmean(arr)


@register_evaluator("speech-generation")
class SpeechGenerationEvaluator(BaseEvaluator):
    def __init__(
        self,
        base_model: Any = None,
        gt_data: str = None,
        test_data: Union[str, list] = None,
        num_samples: int = None,
        gen_speech_fn=None,
        speaker_embedding_file_path: str = None,
        whisper_model: Optional[str] = None,
        vocoder_path: str = None,
        speech_language: str = "",
        speech_voice: str = "",
        speech_instruct: str = "",
        speech_ref_audio: str = "",
        speech_ref_text: str = "",
        max_new_tokens: int = None,
    ) -> None:
        if base_model is None and gt_data is None:
            raise ValueError("Speech generation pipeline for evaluation or ground truth data must be defined")

        self.test_data = test_data
        self.num_samples = num_samples
        self.generation_fn = gen_speech_fn
        self.vocoder_path = vocoder_path
        self.last_cmp = None
        self.speaker_embedding_file_path = speaker_embedding_file_path
        self.speaker_embedding = None
        self.speech_language = speech_language.strip() if isinstance(speech_language, str) else ""
        self.speech_voice = speech_voice.strip() if isinstance(speech_voice, str) else ""
        self.whisper_model = whisper_model
        self.speech_instruct = speech_instruct.strip() if isinstance(speech_instruct, str) else ""
        self.speech_ref_audio = speech_ref_audio.strip() if isinstance(speech_ref_audio, str) else ""
        self.speech_ref_text = speech_ref_text.strip() if isinstance(speech_ref_text, str) else ""
        self.max_new_tokens = max_new_tokens

        if self.speaker_embedding_file_path is not None and not os.path.exists(self.speaker_embedding_file_path):
            raise ValueError(f"Speaker embedding file does not exist: {self.speaker_embedding_file_path}")
        # Speaker embedding tensor shape depends on backend (SpeechT5 vs Kokoro), so load lazily.
        self.speaker_embedding = None

        self.gt_dir = os.path.dirname(gt_data) if gt_data else os.getcwd()

        # No language here: rows may override it, so score() checks the model against the scored row languages.
        self._evaluator = TTSSimilarityEvaluator(whisper_model=self.whisper_model)

        if base_model:
            self.gt_data = self._generate_data(base_model, gen_speech_fn, os.path.join(self.gt_dir, "reference"))
        else:
            self.gt_data = pd.read_csv(gt_data, keep_default_na=False)

        self._validate_required_columns(self.gt_data, ["audio", "prompts"], "ground truth data")

    def get_generation_fn(self):
        return self.generation_fn

    def score(self, model_or_data, gen_speech_fn=None, output_dir=None, verbose=False, **kwargs):
        if verbose:
            LOGGER.setLevel(logging.DEBUG)
        audio_folder = os.path.join(output_dir if output_dir else self.gt_dir, "target")

        if isinstance(model_or_data, str) and os.path.exists(model_or_data):
            predictions = pd.read_csv(model_or_data, keep_default_na=False)
        else:
            predictions = self._generate_data(model_or_data, gen_speech_fn, audio_folder)

        self._validate_required_columns(predictions, ["audio", "prompts"], "prediction data")
        self.predictions = predictions

        has_text = TEXT_COL in self.gt_data.columns and TEXT_COL in predictions.columns
        max_samples = min(len(self.gt_data), len(predictions))

        # Per-metric list of per-prompt values, in the column order used in the returned DataFrame.
        per_prompt: dict[str, list] = {
            col: []
            for col in (
                SPEAKER_SCORE_COL,
                CONTENT_SCORE_COL,
                DURATION_SCORE_COL,
                ACOUSTIC_SCORE_COL,
                TEXT_WER_COL,
                TEXT_SIM_COL,
                OVERALL_SCORE_COL,
            )
        }

        # Choose the whisper model from all rows first, so scores do not depend on row order.
        row_languages = [
            self._row_language(self.gt_data.iloc[idx], predictions.iloc[idx], self.speech_language)
            for idx in range(max_samples)
        ]
        self._evaluator.prepare(row_languages)

        for idx in tqdm(range(max_samples), desc="TTS similarity evaluation"):
            gt_row = self.gt_data.iloc[idx]
            prediction_row = predictions.iloc[idx]

            # A dataset can mix languages row by row, and the language decides the whisper hint and WER vs CER,
            # so it is taken from the row that was generated, falling back to the evaluator-level default.
            row_language = row_languages[idx]

            scores = self._evaluator.evaluate(
                target_path=str(prediction_row["audio"]),
                reference_path=str(gt_row["audio"]),
                verbose=verbose,
                language=row_language,
            )
            per_prompt[SPEAKER_SCORE_COL].append(scores.speaker)
            per_prompt[CONTENT_SCORE_COL].append(scores.content)
            per_prompt[DURATION_SCORE_COL].append(scores.duration)
            per_prompt[ACOUSTIC_SCORE_COL].append(scores.acoustic)
            per_prompt[OVERALL_SCORE_COL].append(scores.overall)

            if has_text:
                wer, sim = self._score_text_pair(str(gt_row[TEXT_COL]), str(prediction_row[TEXT_COL]))
            else:
                wer, sim = None, None
            per_prompt[TEXT_WER_COL].append(wer)
            per_prompt[TEXT_SIM_COL].append(sim)

            if verbose and has_text:
                LOGGER.debug("--- Thinker Text ---")
                LOGGER.debug("Reference text: %s", str(gt_row[TEXT_COL]))
                LOGGER.debug("Target text:    %s", str(prediction_row[TEXT_COL]))
                LOGGER.debug("Text WER: %s", "None" if wer is None else f"{wer:.3f}")
                LOGGER.debug("Text similarity: %s", "None" if sim is None else f"{sim:.3f}")

        aggregated = {col: _safe_metric_mean(values) for col, values in per_prompt.items()}

        gt_texts = (
            self.gt_data[TEXT_COL].values[:max_samples] if TEXT_COL in self.gt_data.columns else [""] * max_samples
        )
        pred_texts = (
            predictions[TEXT_COL].values[:max_samples] if TEXT_COL in predictions.columns else [""] * max_samples
        )
        self.last_cmp = pd.DataFrame(
            {
                **per_prompt,
                "prompt": predictions["prompts"].values[:max_samples],
                "source_model": self.gt_data["audio"].values[:max_samples],
                "optimized_model": predictions["audio"].values[:max_samples],
                "reference_text": gt_texts,
                "target_text": pred_texts,
            }
        )

        return pd.DataFrame(per_prompt), pd.DataFrame([aggregated])

    @staticmethod
    def _row_language(gt_row, prediction_row, default: str = "") -> str:
        """Language a row was generated with: prediction override, then ground truth override, then default.

        CSVs saved before the per-row language existed have no `speech_language` column, so the evaluator-level
        default still applies to them.
        """
        for row in (prediction_row, gt_row):
            if "speech_language" in row.index:
                value = row["speech_language"]
                if pd.notna(value) and str(value).strip():
                    return str(value).strip()
        return default

    @staticmethod
    def _score_text_pair(reference: str, target: str):
        """Return (WER, similarity in 0..1) — reuses TTSSimilarityEvaluator's normalize + content-score curve
        so text and audio WER-based scores sit on the same scale side-by-side."""
        from jiwer import wer as jiwer_wer

        ref = normalize_text(reference or "")
        tgt = normalize_text(target or "")
        if not ref:
            return None, None
        wer = safe_float(jiwer_wer(ref, tgt))
        return wer, linear_distance_score(wer, 0.0, ScoringConfig().content_wer_bad)

    def worst_examples(self, top_k: int = 5, metric=OVERALL_SCORE_COL):
        assert self.last_cmp is not None

        res = self.last_cmp.nsmallest(top_k, metric)
        return [row for _, row in res.iterrows()]

    def _validate_required_columns(self, data: pd.DataFrame, required_columns: list[str], data_name: str) -> None:
        missing_columns = [column for column in required_columns if column not in data.columns]
        if missing_columns:
            raise ValueError(f"{data_name.capitalize()} is missing required columns: {', '.join(missing_columns)}")

    @staticmethod
    def _get_expected_speaker_embedding_shape(model):
        getter = getattr(model, "get_speaker_embedding_shape", None)
        if not callable(getter):
            return None

        shape = getter()
        if shape is None:
            return None
        return tuple(int(dim) for dim in shape)

    def _load_speaker_embedding(self, speaker_embedding_file_path: str, expected_shape=None):
        if speaker_embedding_file_path is None:
            return None

        import openvino as ov

        embedding_path = Path(speaker_embedding_file_path)
        if embedding_path.suffix.lower() == ".npy":
            speaker_embedding = np.load(embedding_path)
        else:
            speaker_embedding = np.fromfile(embedding_path, dtype=np.float32)

        speaker_embedding = np.asarray(speaker_embedding, dtype=np.float32).reshape(-1)
        if speaker_embedding.size == 0:
            raise ValueError(f"Speaker embedding file is empty: {speaker_embedding_file_path}")

        if expected_shape is None:
            expected_shape = SPEECHT5_SPEAKER_EMB_SHAPE

        expected_dims = tuple(int(dim) for dim in expected_shape)
        expected_flat_size = int(np.prod(expected_dims))
        if speaker_embedding.size != expected_flat_size:
            raise ValueError(
                f"Unexpected speaker embedding size {speaker_embedding.size} in {speaker_embedding_file_path}. "
                f"Expected flattened size {expected_flat_size} for shape {expected_dims}."
            )
        return ov.Tensor(speaker_embedding.reshape(expected_dims))

    def _ensure_default_speaker_embedding_if_needed(self, model) -> None:
        """Lazily load default speaker embedding for backends that require one.

        SpeechT5 requires explicit speaker embeddings. Kokoro handles voice/style
        selection in its own wrapper, so no default embedding is prepared here.
        """
        if self.speaker_embedding is not None or self.speaker_embedding_file_path is not None:
            return

        expected_shape = self._get_expected_speaker_embedding_shape(model)
        if expected_shape is None:
            return

        if hasattr(model, "resolve_default_speaker_embedding_file"):
            self.speaker_embedding_file_path = model.resolve_default_speaker_embedding_file()
            self.speaker_embedding = self._load_speaker_embedding(self.speaker_embedding_file_path, expected_shape)

    def _generate_data(self, model, gen_speech_fn=None, audio_dir="reference"):
        def default_gen_speech_fn(
            model,
            prompt,
            speaker_embedding=None,
            language="",
            voice="",
            instruct="",
            ref_audio="",
            ref_text="",
            max_new_tokens=None,
        ):
            generation_kwargs = {}
            effective_max_new_tokens = max_new_tokens if max_new_tokens is not None else self.max_new_tokens
            if effective_max_new_tokens is not None:
                generation_kwargs["max_new_tokens"] = effective_max_new_tokens

            result = model.generate(
                prompt,
                speaker_embedding,
                language=language,
                voice=voice,
                instruct=instruct,
                ref_audio=ref_audio,
                ref_text=ref_text,
                **generation_kwargs,
            )
            audio_data = np.array(result.speeches[0].data).reshape(-1)
            try:
                sr = int(result.output_sample_rate)
            except AttributeError:
                sr = 16000
            text = getattr(result, "text", "") or ""
            return audio_data, sr, text

        generation_fn = gen_speech_fn or default_gen_speech_fn

        if hasattr(model, "_reject_unsupported_inputs"):
            model._reject_unsupported_inputs(self.speaker_embedding_file_path, self.speech_language)

        self._ensure_default_speaker_embedding_if_needed(model)

        if self.test_data:
            if isinstance(self.test_data, str):
                data = pd.read_csv(self.test_data)
            elif isinstance(self.test_data, dict):
                data = pd.DataFrame.from_dict(dict(self.test_data))
            else:
                data = pd.DataFrame.from_dict({"prompts": list(self.test_data)})
        else:
            prompts_file = getattr(model, "prompts_file", None) or PROMPTS_FILE
            data_path = files("whowhatbench.prompts").joinpath(prompts_file)
            prompt_data = yaml.safe_load(data_path.read_text(encoding="utf-8"))
            data = pd.DataFrame.from_dict(prompt_data[_prompt_language_key(self.speech_language, prompt_data)])

        self._validate_required_columns(data, ["prompts"], "input prompt data")
        if self.num_samples is not None:
            data = data.iloc[: self.num_samples]

        if not os.path.exists(audio_dir):
            os.makedirs(audio_dir)

        audios = []
        texts = []
        languages = []
        prompt_values = data["prompts"].values
        expected_shape = self._get_expected_speaker_embedding_shape(model)

        for idx, prompt in tqdm(enumerate(prompt_values), total=len(prompt_values), desc="Evaluate pipeline"):
            speaker_embedding_file_path = self.speaker_embedding_file_path
            if "speaker_embeddings" in data.columns and pd.notna(data.iloc[idx]["speaker_embeddings"]):
                speaker_embedding_file_path = data.iloc[idx]["speaker_embeddings"]
                if isinstance(speaker_embedding_file_path, str) and speaker_embedding_file_path.strip() == "":
                    speaker_embedding_file_path = None

            if expected_shape is not None and speaker_embedding_file_path:
                speaker_embedding = self._load_speaker_embedding(speaker_embedding_file_path, expected_shape)
            else:
                speaker_embedding = self.speaker_embedding

            speech_language = self.speech_language
            if "speech_language" in data.columns and pd.notna(data.iloc[idx]["speech_language"]):
                row_language = str(data.iloc[idx]["speech_language"]).strip()
                if row_language:
                    # A blank cell is not an override: the row then uses the evaluator-level language, which is
                    # also what is saved to the CSV and what score() scores the row with.
                    speech_language = row_language

            speech_voice = self.speech_voice
            if "speech_voice" in data.columns and pd.notna(data.iloc[idx]["speech_voice"]):
                speech_voice = str(data.iloc[idx]["speech_voice"]).strip()
            if not speech_voice:
                # Kokoro wrappers know a default voice per language; other models return nothing here.
                get_default_voice = getattr(model, "default_speech_voice", None)
                speech_voice = (get_default_voice(speech_language) if callable(get_default_voice) else "") or ""

            speech_instruct = self.speech_instruct
            if "speech_instruct" in data.columns and pd.notna(data.iloc[idx]["speech_instruct"]):
                speech_instruct = str(data.iloc[idx]["speech_instruct"]).strip()

            speech_ref_audio = self.speech_ref_audio
            if "speech_ref_audio" in data.columns and pd.notna(data.iloc[idx]["speech_ref_audio"]):
                speech_ref_audio = str(data.iloc[idx]["speech_ref_audio"]).strip()

            speech_ref_text = self.speech_ref_text
            if "speech_ref_text" in data.columns and pd.notna(data.iloc[idx]["speech_ref_text"]):
                speech_ref_text = str(data.iloc[idx]["speech_ref_text"]).strip()

            result = generation_fn(
                model,
                prompt,
                speaker_embedding=speaker_embedding,
                language=speech_language,
                voice=speech_voice,
                instruct=speech_instruct,
                ref_audio=speech_ref_audio,
                ref_text=speech_ref_text,
                max_new_tokens=self.max_new_tokens,
            )
            # Custom gen_speech_fn may still return the legacy (audio, sr) tuple; accept both.
            if len(result) == 3:
                generated_audio, generated_sr, generated_text = result
            else:
                generated_audio, generated_sr = result
                generated_text = ""

            audio_path = os.path.join(audio_dir, f"{idx}.wav")
            sf.write(audio_path, generated_audio, samplerate=generated_sr)
            audios.append(audio_path)
            texts.append(generated_text or "")
            # Persist the language the row was actually generated with, so score() can pick the right whisper
            # language and WER/CER metric per row instead of relying on the evaluator-level default.
            languages.append(speech_language)

        return pd.DataFrame(
            {
                "prompts": list(prompt_values),
                "audio": audios,
                "speech_language": languages,
                TEXT_COL: texts,
            }
        )

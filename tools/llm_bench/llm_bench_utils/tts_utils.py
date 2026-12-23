# -*- coding: utf-8 -*-
# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import json
import io
import logging as log
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import urlopen

import llm_bench_utils.gen_output_data as gen_output_data
import llm_bench_utils.metrics_print as metrics_print
import numpy as np
import soundfile as sf

SPEECHT5_SPEAKER_EMB_SHAPE = (1, 512)
KOKORO_SPEAKER_EMB_SHAPE = (510, 1, 256)
DEFAULT_KOKORO_VOICE = "af_heart"
KOKORO_SAMPLE_RATE = 24000
OMNI_TTS_SAMPLE_RATE = 24000
QWEN3_TTS_SAMPLE_RATE = 24000
DEFAULT_TTS_SAMPLE_RATE = 16000
DEFAULT_OMNI_SPEAKER = "Ethan"
DEFAULT_QWEN3_CUSTOM_VOICE_SPEAKER = "Ryan"
DEFAULT_QWEN3_VOICE_DESIGN_INSTRUCT = (
    "Male, 17 years old, tenor range, gaining confidence - deeper breath support now, "
    "though vowels still tighten when nervous"
)
DEFAULT_QWEN3_BASE_REF_AUDIO_URL = "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen3-TTS-Repo/clone.wav"
DEFAULT_QWEN3_BASE_REF_TEXT = (
    "Okay. Yeah. I resent you. I love you. I respect you. But you know what? You blew it! And thanks to you."
)
QWEN3_TTS_VARIANTS = {"base", "custom_voice", "voice_design"}
_REFERENCE_AUDIO_CACHE = {}


def is_kokoro_model_id(model_id_or_path):
    model_str = str(model_id_or_path)
    # Fast path: model ID or directory name contains "kokoro".
    if "kokoro" in model_str.lower():
        return True
    # Fallback for local exports whose directory name doesn't include "kokoro":
    # require a voices/ subdirectory containing at least one canonical voice file.
    model_path = Path(model_str)
    voices_dir = model_path / "voices"
    if model_path.is_dir() and voices_dir.is_dir():
        if (
            (voices_dir / "af_heart.bin").exists()
            or (voices_dir / "af_heart.pt").exists()
            or (voices_dir / "tiny_voice.bin").exists()
            or (voices_dir / "tiny_voice.pt").exists()
        ):
            return True
    return False


def normalize_kokoro_lang_code(language):
    if not isinstance(language, str) or language.strip() == "":
        return "a"

    normalized = language.strip().lower()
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
    if normalized in lang_map.values():
        return normalized

    raise ValueError(
        f"Unsupported Kokoro language '{language}'. Use one of: en-us, en-gb, es, fr-fr, hi, it, pt-br, ja, zh."
    )


def resolve_kokoro_speaker_embedding(model_path, speech_voice="", speaker_embeddings=None, strict=False):
    if speaker_embeddings is not None:
        return speaker_embeddings

    selected_voice = speech_voice.strip() if isinstance(speech_voice, str) else ""
    if not selected_voice:
        selected_voice = DEFAULT_KOKORO_VOICE

    if model_path is None:
        if strict:
            raise RuntimeError("Kokoro model path is required to resolve speaker embedding")
        return None

    voice_file = Path(model_path) / "voices" / f"{selected_voice}.bin"
    if voice_file.exists():
        from llm_bench_utils.model_utils import get_speaker_embeddings

        return get_speaker_embeddings(str(voice_file), expected_shape=KOKORO_SPEAKER_EMB_SHAPE)

    if strict:
        raise RuntimeError(
            f"Kokoro voice file not found: {voice_file}. "
            f"Pass --speaker_embeddings directly or ensure '{selected_voice}' exists under {Path(model_path) / 'voices'}/."
        )

    return None


def get_tts_sample_rate(args):
    if args.get("is_omni_model", False):
        return OMNI_TTS_SAMPLE_RATE
    if args.get("is_qwen3_tts_model", False):
        return QWEN3_TTS_SAMPLE_RATE
    if args.get("is_kokoro_model", False):
        return KOKORO_SAMPLE_RATE
    return DEFAULT_TTS_SAMPLE_RATE


def get_qwen3_tts_variant(model_id_or_path):
    model_path = Path(str(model_id_or_path))
    if model_path.name.endswith("xml"):
        model_path = model_path.parents[2]

    config_path = model_path / "config.json"
    config = None
    if config_path.is_file():
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None
    else:
        model_id = str(model_id_or_path)
        if "/" not in model_id:
            return None
        try:
            from huggingface_hub import hf_hub_download

            remote_config_path = hf_hub_download(repo_id=model_id, filename="config.json")
            config = json.loads(Path(remote_config_path).read_text(encoding="utf-8"))
        except Exception:
            return None

    if config.get("model_type") != "qwen3_tts":
        return None

    variant = str(config.get("tts_model_type", "")).strip().lower()
    if variant in QWEN3_TTS_VARIANTS:
        return variant
    return None


def validate_reference_audio_source(ref_audio_path):
    ref_audio = str(ref_audio_path).strip()
    parsed = urlparse(ref_audio)

    if parsed.scheme in {"http", "https"}:
        if not parsed.netloc:
            raise RuntimeError(f"Invalid Qwen3 reference audio URL: '{ref_audio}'")
        return

    if parsed.scheme and not Path(ref_audio).drive:
        raise RuntimeError(
            f"Unsupported Qwen3 reference audio URL scheme: '{parsed.scheme}'. "
            "Only local paths and http/https URLs are supported."
        )

    if not Path(ref_audio).exists():
        raise RuntimeError(f"Incorrect speech reference audio path: {ref_audio}")


def load_reference_audio(ref_audio_path, expected_sample_rate=None, audio_label="reference audio"):
    ref_audio = str(ref_audio_path).strip()
    if ref_audio in _REFERENCE_AUDIO_CACHE:
        waveform, sample_rate = _REFERENCE_AUDIO_CACHE[ref_audio]
        if expected_sample_rate is not None and int(sample_rate) != int(expected_sample_rate):
            raise RuntimeError(
                f"{audio_label} strict check failed: reference audio sample rate must be {int(expected_sample_rate)} Hz, "
                f"got {int(sample_rate)} Hz for '{ref_audio}'."
            )
        return waveform, sample_rate

    validate_reference_audio_source(ref_audio)
    parsed = urlparse(ref_audio)

    if parsed.scheme in {"http", "https"}:
        log.info("Downloading %s from URL: %s", audio_label, ref_audio)
        with urlopen(ref_audio, timeout=30) as response:  # nosec B310
            audio_data, sample_rate = sf.read(io.BytesIO(response.read()), dtype="float32", always_2d=False)
    else:
        audio_data, sample_rate = sf.read(ref_audio, dtype="float32", always_2d=False)

    if expected_sample_rate is not None and int(sample_rate) != int(expected_sample_rate):
        raise RuntimeError(
            f"{audio_label} strict check failed: reference audio sample rate must be {int(expected_sample_rate)} Hz, "
            f"got {int(sample_rate)} Hz for '{ref_audio}'."
        )

    waveform = np.asarray(audio_data, dtype=np.float32)
    if waveform.ndim > 1:
        waveform = np.mean(waveform, axis=-1, dtype=np.float32)
    resolved = (waveform.reshape(-1), int(sample_rate))
    _REFERENCE_AUDIO_CACHE[ref_audio] = resolved
    return resolved


def load_qwen3_reference_audio(ref_audio_path):
    return load_reference_audio(
        ref_audio_path,
        expected_sample_rate=QWEN3_TTS_SAMPLE_RATE,
        audio_label="Qwen3 Base reference audio",
    )


def extract_audio_array(output):
    try:
        import torch

        if isinstance(output, torch.Tensor):
            return output.detach().cpu().reshape(-1).numpy()
    except ImportError:
        pass

    if hasattr(output, "data") and not isinstance(output, (list, tuple, np.ndarray)):
        try:
            return np.asarray(output.data, dtype=np.float32).reshape(-1)
        except (TypeError, ValueError) as exc:
            log.debug("Could not convert output.data to array: %s", exc)

    if hasattr(output, "numpy"):
        return output.numpy().reshape(-1)

    return np.asarray(output, dtype=np.float32).reshape(-1)


def kokoro_preprocess_once(model, input_text, args):
    speaker_embeddings = args.get("speaker_embeddings")
    speech_language = args.get("speech_language", "")
    speech_voice = args.get("speech_voice", "")

    if hasattr(model, "preprocess_input"):
        return model.preprocess_input(
            input_text,
            speaker_embeddings=speaker_embeddings,
            language=speech_language,
            voice=speech_voice,
        )
    return input_text


def _load_omni_speaker_ids(model_path):
    if model_path is None:
        return {}
    try:
        config_text = Path(model_path).joinpath("config.json").read_text(encoding="utf-8")
    except OSError:
        return {}
    try:
        config = json.loads(config_text)
    except json.JSONDecodeError:
        return {}
    talker_config = config.get("talker_config") or {}
    speaker_ids = talker_config.get("speaker_id") or {}
    return speaker_ids if isinstance(speaker_ids, dict) else {}


def resolve_omni_speaker(speech_voice, model_path):
    """Resolve the Qwen3-Omni speaker so all backends select the same voice.

    Backends fall back differently when the requested speaker isn't in the
    checkpoint: they iterate their own speaker containers and pick whichever
    entry comes first. Resolve the fallback here from the model's own
    `talker_config.speaker_id`, so we pass an exact name every backend accepts
    without falling through.
    """
    selected = (speech_voice or "").strip()
    speaker_ids = _load_omni_speaker_ids(model_path)
    if not speaker_ids:
        return selected or DEFAULT_OMNI_SPEAKER

    lowercase = {name.lower(): name for name in speaker_ids}
    if selected:
        if selected.lower() in lowercase:
            return lowercase[selected.lower()]
        raise RuntimeError(
            f"Speaker '{selected}' is not available for this Qwen3-Omni checkpoint. "
            f"Available speakers: {sorted(speaker_ids)}."
        )

    if DEFAULT_OMNI_SPEAKER.lower() in lowercase:
        return lowercase[DEFAULT_OMNI_SPEAKER.lower()]

    fallback = sorted(speaker_ids)[0]
    log.warning(
        "Default speaker '%s' is not available for this Qwen3-Omni checkpoint; "
        "selecting '%s' so all backends use the same voice. Pass --speech_voice to override.",
        DEFAULT_OMNI_SPEAKER,
        fallback,
    )
    return fallback


def resolve_omni_generation_settings(args):
    speaker = resolve_omni_speaker(args.get("speech_voice"), args.get("model_path"))
    max_new_tokens = int(args["infer_count"]) if args.get("infer_count") is not None else None
    num_beams = args.get("num_beams", 1) or 1
    seed = int(args.get("seed", 0) or 0)
    return {
        "speaker": speaker,
        "max_new_tokens": max_new_tokens,
        "num_beams": num_beams,
        "seed": seed,
    }


def kokoro_generate_from_preprocessed(model, preprocessed_input, args):
    if hasattr(model, "generate_from_preprocessed"):
        generation_result = model.generate_from_preprocessed(preprocessed_input)
        return extract_audio_array(generation_result)

    raise RuntimeError("Kokoro model wrapper must provide generate_from_preprocessed")


def _build_tts_audio_metrics(out_size, sample_rate, generation_time):
    output_duration_s = (out_size / sample_rate) if sample_rate > 0 else 0
    rtf = (generation_time / output_duration_s) if output_duration_s > 0 else -1
    return {
        "samples": int(out_size),
        "duration_s": output_duration_s,
        "sample_rate": int(sample_rate),
        "rtf": rtf,
    }


def _record_tts_iter(
    num,
    args,
    iter_data_list,
    md5_list,
    prompt_index,
    result_md5_list,
    in_size,
    out_size,
    generation_time,
    tokenization_kwargs,
    memory_metrics,
    sample_rate,
):
    iter_data = gen_output_data.gen_iterate_data(
        iter_idx=num,
        in_size=in_size,
        out_size=out_size,
        gen_time=generation_time,
        res_md5=result_md5_list,
        prompt_idx=prompt_index,
        output_repr=f"audio:{out_size}sa@{sample_rate}Hz",
        **tokenization_kwargs,
        **memory_metrics,
    )
    tts_audio_metrics = _build_tts_audio_metrics(out_size, sample_rate, generation_time)
    iter_data["tts_output_duration_s"] = tts_audio_metrics["duration_s"]
    iter_data["tts_sample_rate"] = tts_audio_metrics["sample_rate"]
    iter_data["tts_rtf"] = tts_audio_metrics["rtf"]
    iter_data_list.append(iter_data)
    metrics_print.print_metrics(
        iter_num=num,
        iter_data=iter_data,
        warm_up=(num == 0),
        **tokenization_kwargs,
        batch_size=args["batch_size"],
        prompt_idx=prompt_index,
        tts_audio=tts_audio_metrics,
    )
    md5_list[num][prompt_index] = result_md5_list
    if num > 0:
        prev_md5 = md5_list[num - 1][prompt_index]
        if result_md5_list != prev_md5:
            log.warning(
                f"[{num}] Prompt[{prompt_index}]'s md5 {result_md5_list} "
                f"is different from md5 of the {num - 1} iteration {prev_md5}"
            )

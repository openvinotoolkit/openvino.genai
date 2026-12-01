# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import logging
import os
import re
import subprocess  # nosec B404
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pytest

import openvino as ov
import openvino_genai as ov_genai
from optimum.intel import OVModelForTextToSpeechSeq2Seq

from utils.atomic_download import AtomicDownloadManager
from utils.constants import get_ov_cache_converted_models_dir
from utils.export import export_command
from utils.network import retry_request

logger = logging.getLogger(__name__)

QWEN3_TTS_BASE_TINY_MODEL_ID = "optimum-intel-internal-testing/tiny-random-qwen3-tts"
QWEN3_TTS_CUSTOMVOICE_TINY_MODEL_ID = "optimum-intel-internal-testing/tiny-random-qwen3-tts-customvoice"
QWEN3_TTS_VOICEDESIGN_TINY_MODEL_ID = "optimum-intel-internal-testing/tiny-random-qwen3-tts-voicedesign"

SAMPLE_RATE = 24000
LANGUAGES = ["English", "Chinese", "Russian"]
LANGUAGE_TEST_TEXTS = {
    "English": {
        "prompt": "Okay, let's run some tests! Is everything okay?",
        "reference_text": "This is a dummy-generated waveform for parity testing",
        "instruct": "Speak with a calm, friendly, and reassuring tone.",
        "customvoice_speaker": "serena",
    },
    "Chinese": {
        "prompt": "好了，我们来做些测试吧！一切都正常吗？",
        "reference_text": "这是一个用于奇偶校验测试的模拟生成波形。",
        "instruct": "请用平静、亲切且令人安心的语气说话。",
        "customvoice_speaker": "uncle_fu",
    },
    "Russian": {
        "prompt": "Хорошо, давайте проведем несколько тестов! Всё в порядке?",
        "reference_text": "Это сгенерированный тестовый сигнал для проверки четности.",
        "instruct": "Говорите спокойным, дружелюбным и обнадеживающим тоном.",
        "customvoice_speaker": "vivian",
    },
}
GENERATION_KWARGS = {
    "do_sample": False,
    "subtalker_dosample": False,
    "max_new_tokens": 32,
}


def _generation_kwargs(non_streaming_mode: bool) -> dict:
    return {**GENERATION_KWARGS, "non_streaming_mode": non_streaming_mode}


def _prepare_qwen3_tts_ov_model(
    model_id: str,
    cache_name: str,
) -> Path:
    models_dir = get_ov_cache_converted_models_dir()
    model_dir = models_dir / cache_name
    manager = AtomicDownloadManager(model_dir)

    if manager.is_complete() or (model_dir / "openvino_talker_model.xml").exists():
        return model_dir

    def convert_to_temp(temp_dir: Path) -> None:
        command = export_command(model_id, temp_dir, ["--trust-remote-code"])
        logger.info("Qwen3 TTS export command: %s", " ".join(command))
        retry_request(
            lambda: subprocess.run(
                command,
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
        )

    try:
        manager.execute(convert_to_temp)
    except FileNotFoundError:
        pytest.fail("optimum-cli is not available in PATH")
    except subprocess.CalledProcessError as error:
        pytest.fail(f"Failed to export {model_id}: returncode={error.returncode}, stderr={error.stderr}")

    return model_dir


def _make_ref_audio() -> np.ndarray:
    t = np.arange(SAMPLE_RATE, dtype=np.float32) / np.float32(SAMPLE_RATE)
    audio = 0.18 * np.sin(2.0 * np.pi * 220.0 * t) + 0.08 * np.sin(2.0 * np.pi * 440.0 * t + 0.3)
    return np.ascontiguousarray(audio.astype(np.float32))


def _to_waveform_array(output) -> np.ndarray:
    if isinstance(output, (list, tuple)):
        assert len(output) == 1, f"Expected single-sample output, got batch size {len(output)}"
        output = output[0]

    if hasattr(output, "detach"):
        array = output.detach().cpu().numpy()
    else:
        array = np.asarray(output)

    return np.asarray(array, dtype=np.float32).reshape(-1)


def _assert_waveform_equal(expected: np.ndarray, actual: np.ndarray, context: str) -> None:
    assert expected.shape == actual.shape, (
        f"Shape mismatch for {context}: expected={expected.shape}, actual={actual.shape}"
    )

    if not np.array_equal(expected, actual):
        diff_idx = np.flatnonzero(expected != actual)
        first = int(diff_idx[0]) if diff_idx.size else -1
        max_diff = float(np.max(np.abs(expected - actual)))
        mean_diff = float(np.mean(np.abs(expected - actual)))
        pytest.fail(
            f"Waveform mismatch for {context}: first_diff_index={first}, "
            f"expected={expected[first] if first >= 0 else 'n/a'}, "
            f"actual={actual[first] if first >= 0 else 'n/a'}, "
            f"max_abs_diff={max_diff:.7f}, mean_abs_diff={mean_diff:.7f}"
        )


@pytest.fixture(scope="module")
def tiny_qwen3_tts_base_ov_path() -> Path:
    return _prepare_qwen3_tts_ov_model(
        QWEN3_TTS_BASE_TINY_MODEL_ID,
        QWEN3_TTS_BASE_TINY_MODEL_ID.replace("/", "_"),
    )


@pytest.fixture(scope="module")
def tiny_qwen3_tts_customvoice_ov_path() -> Path:
    return _prepare_qwen3_tts_ov_model(
        QWEN3_TTS_CUSTOMVOICE_TINY_MODEL_ID,
        "optimum-intel-internal-testing_tiny-random-qwen3-tts-customvoice",
    )


@pytest.fixture(scope="module")
def tiny_qwen3_tts_voicedesign_ov_path() -> Path:
    return _prepare_qwen3_tts_ov_model(
        QWEN3_TTS_VOICEDESIGN_TINY_MODEL_ID,
        "optimum-intel-internal-testing_tiny-random-qwen3-tts-voicedesign",
    )


@pytest.fixture(scope="module")
def optimum_qwen3_tts_base_model(tiny_qwen3_tts_base_ov_path: Path):
    try:
        return retry_request(
            lambda: OVModelForTextToSpeechSeq2Seq.from_pretrained(
                str(tiny_qwen3_tts_base_ov_path),
                trust_remote_code=True,
                local_files_only=True,
                compile=False,
                device="CPU",
            )
        )
    except Exception as error:
        pytest.fail(f"Failed to load optimum Qwen3-TTS model: {error}")


@pytest.fixture
def genai_qwen3_tts_base_pipe(tiny_qwen3_tts_base_ov_path: Path):
    # Match Optimum's stateful SDPA path for waveform-parity tests.
    return ov_genai.Text2SpeechPipeline(
        str(tiny_qwen3_tts_base_ov_path),
        "CPU",
        ATTENTION_BACKEND="SDPA",
    )


@pytest.fixture(scope="module")
def optimum_qwen3_tts_customvoice_model(tiny_qwen3_tts_customvoice_ov_path: Path):
    try:
        return retry_request(
            lambda: OVModelForTextToSpeechSeq2Seq.from_pretrained(
                str(tiny_qwen3_tts_customvoice_ov_path),
                trust_remote_code=True,
                local_files_only=True,
                compile=False,
                device="CPU",
            )
        )
    except Exception as error:
        pytest.fail(f"Failed to load optimum Qwen3-TTS CustomVoice model: {error}")


@pytest.fixture
def genai_qwen3_tts_customvoice_pipe(tiny_qwen3_tts_customvoice_ov_path: Path):
    return ov_genai.Text2SpeechPipeline(
        str(tiny_qwen3_tts_customvoice_ov_path),
        "CPU",
        ATTENTION_BACKEND="SDPA",
    )


@pytest.fixture(scope="module")
def optimum_qwen3_tts_voicedesign_model(tiny_qwen3_tts_voicedesign_ov_path: Path):
    try:
        return retry_request(
            lambda: OVModelForTextToSpeechSeq2Seq.from_pretrained(
                str(tiny_qwen3_tts_voicedesign_ov_path),
                trust_remote_code=True,
                local_files_only=True,
                compile=False,
                device="CPU",
            )
        )
    except Exception as error:
        pytest.fail(f"Failed to load optimum Qwen3-TTS VoiceDesign model: {error}")


@pytest.fixture
def genai_qwen3_tts_voicedesign_pipe(tiny_qwen3_tts_voicedesign_ov_path: Path):
    return ov_genai.Text2SpeechPipeline(
        str(tiny_qwen3_tts_voicedesign_ov_path),
        "CPU",
        ATTENTION_BACKEND="SDPA",
    )


def _run_optimum_base_generate(
    model: OVModelForTextToSpeechSeq2Seq,
    prompt: str,
    language: str,
    ref_audio: np.ndarray,
    ref_text: Optional[str],
    x_vector_only_mode: bool,
    non_streaming_mode: bool,
) -> tuple[np.ndarray, int]:
    preprocess_kwargs = {
        "text": prompt,
        "language": language,
        "ref_audio": (ref_audio, SAMPLE_RATE),
        "x_vector_only_mode": x_vector_only_mode,
    }
    if ref_text is not None:
        preprocess_kwargs["ref_text"] = ref_text

    inputs = model.preprocess_input(**preprocess_kwargs)
    output = model.generate(**inputs, **_generation_kwargs(non_streaming_mode))
    sample_rate = int(getattr(model, "sampling_rate", SAMPLE_RATE))
    return _to_waveform_array(output), sample_rate


def _run_genai_base_generate(
    pipe: ov_genai.Text2SpeechPipeline,
    prompt: str,
    language: str,
    ref_audio: np.ndarray,
    **generation_kwargs,
) -> tuple[np.ndarray, int]:
    result = pipe.generate(
        prompt,
        language=language,
        ref_audio=ov.Tensor(ref_audio),
        **generation_kwargs,
    )
    speech = np.array(result.speeches[0].data, dtype=np.float32).reshape(-1)
    return speech, int(result.output_sample_rate)


@pytest.mark.speech_generation
def test_qwen3_tts_base_icl_model_properties_change_genai_output(
    tiny_qwen3_tts_base_ov_path: Path,
):
    stack_ov_config = {"KV_CACHE_PRECISION": "f32"}
    component_properties = {
        "MODEL_PROPERTIES": {
            "talker_model": stack_ov_config,
            "code_predictor_model": {**stack_ov_config, "INFERENCE_PRECISION_HINT": "f32"},
        }
    }

    genai_pipe_with_props = ov_genai.Text2SpeechPipeline(
        str(tiny_qwen3_tts_base_ov_path),
        "CPU",
        **component_properties,
    )
    genai_pipe_default = ov_genai.Text2SpeechPipeline(str(tiny_qwen3_tts_base_ov_path), "CPU")

    language = "English"
    prompt = LANGUAGE_TEST_TEXTS[language]["prompt"]
    ref_text = LANGUAGE_TEST_TEXTS[language]["reference_text"]
    ref_audio = _make_ref_audio()

    with_props_result = genai_pipe_with_props.generate(
        prompt,
        language=language,
        ref_audio=ov.Tensor(ref_audio),
        ref_text=ref_text,
        **_generation_kwargs(non_streaming_mode=True),
    )
    with_props_speech = np.array(with_props_result.speeches[0].data, dtype=np.float32).reshape(-1)

    default_result = genai_pipe_default.generate(
        prompt,
        language=language,
        ref_audio=ov.Tensor(ref_audio),
        ref_text=ref_text,
        **_generation_kwargs(non_streaming_mode=True),
    )
    default_speech = np.array(default_result.speeches[0].data, dtype=np.float32).reshape(-1)

    assert with_props_result.output_sample_rate == SAMPLE_RATE, (
        f"GenAI output sample rate mismatch for MODEL_PROPERTIES test (with props): "
        f"expected={SAMPLE_RATE}, actual={with_props_result.output_sample_rate}"
    )
    assert default_result.output_sample_rate == SAMPLE_RATE, (
        f"GenAI output sample rate mismatch for MODEL_PROPERTIES test (default): "
        f"expected={SAMPLE_RATE}, actual={default_result.output_sample_rate}"
    )

    if np.array_equal(with_props_speech, default_speech):
        pytest.fail(
            "MODEL_PROPERTIES sanity check failed: waveform with component properties "
            "matches waveform from default pipeline for the same English ICL input."
        )


@pytest.mark.speech_generation
def test_qwen3_tts_base_sampling_default_seeded_is_deterministic(
    genai_qwen3_tts_base_pipe,
):
    language = "English"
    prompt = LANGUAGE_TEST_TEXTS[language]["prompt"]
    ref_audio = _make_ref_audio()

    cases = [
        ("do_sample=false", {"max_new_tokens": 128, "rng_seed": 2025}),
        ("do_sample=true", {"max_new_tokens": 128, "rng_seed": 2026, "do_sample": True}),
    ]

    for case_name, generation_kwargs in cases:
        first_speech, first_sr = _run_genai_base_generate(
            genai_qwen3_tts_base_pipe,
            prompt,
            language,
            ref_audio,
            **generation_kwargs,
        )
        second_speech, second_sr = _run_genai_base_generate(
            genai_qwen3_tts_base_pipe,
            prompt,
            language,
            ref_audio,
            **generation_kwargs,
        )

        assert first_sr == SAMPLE_RATE, f"Expected sample rate {SAMPLE_RATE}, got {first_sr}"
        assert second_sr == SAMPLE_RATE, f"Expected sample rate {SAMPLE_RATE}, got {second_sr}"
        _assert_waveform_equal(first_speech, second_speech, f"seeded reproducibility ({case_name})")


@pytest.mark.speech_generation
def test_qwen3_tts_base_sampling_subtalker_knobs_change_output(
    genai_qwen3_tts_base_pipe,
):
    language = "English"
    prompt = LANGUAGE_TEST_TEXTS[language]["prompt"]
    ref_audio = _make_ref_audio()

    baseline_kwargs = {
        "max_new_tokens": 128,
        "rng_seed": 2027,
    }
    baseline_speech, baseline_sr = _run_genai_base_generate(
        genai_qwen3_tts_base_pipe,
        prompt,
        language,
        ref_audio,
        **baseline_kwargs,
    )
    assert baseline_sr == SAMPLE_RATE, f"Expected sample rate {SAMPLE_RATE}, got {baseline_sr}"

    variants = [
        {"subtalker_top_k": 1},
        {"subtalker_top_p": 0.2},
        {"subtalker_temperature": 0.2},
    ]

    differs = False
    for variant in variants:
        variant_speech, variant_sr = _run_genai_base_generate(
            genai_qwen3_tts_base_pipe,
            prompt,
            language,
            ref_audio,
            **baseline_kwargs,
            **variant,
        )
        assert variant_sr == SAMPLE_RATE, f"Expected sample rate {SAMPLE_RATE}, got {variant_sr}"
        if not np.array_equal(baseline_speech, variant_speech):
            differs = True
            break

    assert differs, (
        "Expected at least one subtalker sampling knob variant (top_k/top_p/temperature) "
        "to produce a different waveform from seeded baseline."
    )


@pytest.mark.speech_generation
def test_qwen3_tts_base_sampling_talker_knobs_change_output(
    genai_qwen3_tts_base_pipe,
):
    language = "English"
    prompt = LANGUAGE_TEST_TEXTS[language]["prompt"]
    ref_audio = _make_ref_audio()

    baseline_kwargs = {
        "max_new_tokens": 128,
        "rng_seed": 2029,
        "do_sample": True,
        "subtalker_dosample": False,
    }
    baseline_speech, baseline_sr = _run_genai_base_generate(
        genai_qwen3_tts_base_pipe,
        prompt,
        language,
        ref_audio,
        **baseline_kwargs,
    )
    assert baseline_sr == SAMPLE_RATE, f"Expected sample rate {SAMPLE_RATE}, got {baseline_sr}"

    variants = [
        {"top_k": 1},
        {"top_p": 0.2},
        {"temperature": 0.2},
    ]

    differs = False
    for variant in variants:
        variant_speech, variant_sr = _run_genai_base_generate(
            genai_qwen3_tts_base_pipe,
            prompt,
            language,
            ref_audio,
            **baseline_kwargs,
            **variant,
        )
        assert variant_sr == SAMPLE_RATE, f"Expected sample rate {SAMPLE_RATE}, got {variant_sr}"
        if not np.array_equal(baseline_speech, variant_speech):
            differs = True
            break

    assert differs, (
        "Expected at least one talker sampling knob variant (top_k/top_p/temperature) "
        "to produce a different waveform from seeded baseline."
    )


@pytest.mark.speech_generation
@pytest.mark.parametrize(
    "invalid_kwargs,expected_message",
    [
        ({"subtalker_top_k": 0}, "subtalker_top_k must be positive"),
        ({"subtalker_top_p": -0.1}, "subtalker_top_p must be in the range [0; 1]"),
        ({"subtalker_top_p": 1.1}, "subtalker_top_p must be in the range [0; 1]"),
        ({"subtalker_temperature": 0.0}, "subtalker_temperature must be positive"),
    ],
)
def test_qwen3_tts_base_sampling_invalid_subtalker_settings_raises(
    genai_qwen3_tts_base_pipe,
    invalid_kwargs,
    expected_message,
):
    language = "English"
    prompt = LANGUAGE_TEST_TEXTS[language]["prompt"]
    ref_audio = _make_ref_audio()

    with pytest.raises(RuntimeError, match=re.escape(expected_message)):
        genai_qwen3_tts_base_pipe.generate(
            prompt,
            language=language,
            ref_audio=ov.Tensor(ref_audio),
            max_new_tokens=128,
            rng_seed=2028,
            subtalker_dosample=True,
            **invalid_kwargs,
        )


@pytest.mark.speech_generation
@pytest.mark.parametrize(
    "invalid_kwargs,expected_message",
    [
        ({"top_p": 0.0}, "When 'do_sample' is true, top_p must be a positive float > 0.0 and <= 1.0"),
        ({"top_p": 1.1}, "When 'do_sample' is true, top_p must be a positive float > 0.0 and <= 1.0"),
        ({"temperature": 0.0}, "When 'do_sample' is true, temperature must be a strictly positive float"),
    ],
)
def test_qwen3_tts_base_sampling_invalid_talker_settings_raises(
    genai_qwen3_tts_base_pipe,
    invalid_kwargs,
    expected_message,
):
    language = "English"
    prompt = LANGUAGE_TEST_TEXTS[language]["prompt"]
    ref_audio = _make_ref_audio()

    with pytest.raises(RuntimeError, match=re.escape(expected_message)):
        genai_qwen3_tts_base_pipe.generate(
            prompt,
            language=language,
            ref_audio=ov.Tensor(ref_audio),
            max_new_tokens=128,
            rng_seed=2030,
            do_sample=True,
            subtalker_dosample=False,
            **invalid_kwargs,
        )


@pytest.mark.speech_generation
def test_qwen3_tts_base_optimum_vs_genai_without_language(
    optimum_qwen3_tts_base_model,
    genai_qwen3_tts_base_pipe,
):
    prompt = LANGUAGE_TEST_TEXTS["English"]["prompt"]
    ref_audio = _make_ref_audio()

    inputs = optimum_qwen3_tts_base_model.preprocess_input(
        text=prompt,
        ref_audio=(ref_audio, SAMPLE_RATE),
        x_vector_only_mode=True,
    )
    optimum_output = optimum_qwen3_tts_base_model.generate(
        **inputs,
        **_generation_kwargs(non_streaming_mode=True),
    )
    optimum_speech = _to_waveform_array(optimum_output)
    optimum_sr = int(getattr(optimum_qwen3_tts_base_model, "sampling_rate", SAMPLE_RATE))

    result = genai_qwen3_tts_base_pipe.generate(
        prompt,
        ref_audio=ov.Tensor(ref_audio),
        **_generation_kwargs(non_streaming_mode=True),
    )
    genai_speech = np.array(result.speeches[0].data, dtype=np.float32).reshape(-1)

    assert result.output_sample_rate == SAMPLE_RATE, (
        f"GenAI Base sample rate mismatch without language: expected={SAMPLE_RATE}, actual={result.output_sample_rate}"
    )
    assert result.output_sample_rate == optimum_sr, (
        f"Base sample rate mismatch without language: optimum={optimum_sr}, genai={result.output_sample_rate}"
    )
    _assert_waveform_equal(optimum_speech, genai_speech, "base parity without language")


@pytest.mark.speech_generation
def test_qwen3_tts_customvoice_optimum_vs_genai_without_language(
    optimum_qwen3_tts_customvoice_model,
    genai_qwen3_tts_customvoice_pipe,
):
    prompt = LANGUAGE_TEST_TEXTS["English"]["prompt"]
    instruct = LANGUAGE_TEST_TEXTS["English"]["instruct"]
    speaker = LANGUAGE_TEST_TEXTS["English"]["customvoice_speaker"]

    inputs = optimum_qwen3_tts_customvoice_model.preprocess_input(
        text=prompt,
        speaker=speaker,
        instruct=instruct,
    )
    optimum_output = optimum_qwen3_tts_customvoice_model.generate(
        **inputs,
        **_generation_kwargs(non_streaming_mode=True),
    )
    optimum_speech = _to_waveform_array(optimum_output)
    optimum_sr = int(getattr(optimum_qwen3_tts_customvoice_model, "sampling_rate", SAMPLE_RATE))

    result = genai_qwen3_tts_customvoice_pipe.generate(
        prompt,
        speaker=speaker,
        instruct=instruct,
        **_generation_kwargs(non_streaming_mode=True),
    )
    genai_speech = np.array(result.speeches[0].data, dtype=np.float32).reshape(-1)

    assert result.output_sample_rate == SAMPLE_RATE, (
        f"GenAI CustomVoice sample rate mismatch without language: "
        f"expected={SAMPLE_RATE}, actual={result.output_sample_rate}"
    )
    assert result.output_sample_rate == optimum_sr, (
        f"CustomVoice sample rate mismatch without language: optimum={optimum_sr}, genai={result.output_sample_rate}"
    )
    _assert_waveform_equal(optimum_speech, genai_speech, "customvoice parity without language")


@pytest.mark.speech_generation
def test_qwen3_tts_customvoice_invalid_language_hides_dialects_in_supported_list(
    genai_qwen3_tts_customvoice_pipe,
):
    prompt = LANGUAGE_TEST_TEXTS["English"]["prompt"]
    instruct = LANGUAGE_TEST_TEXTS["English"]["instruct"]
    speaker = LANGUAGE_TEST_TEXTS["English"]["customvoice_speaker"]

    with pytest.raises(RuntimeError) as error:
        genai_qwen3_tts_customvoice_pipe.generate(
            prompt,
            language="SomeInvalidLanguage",
            speaker=speaker,
            instruct=instruct,
            **_generation_kwargs(non_streaming_mode=True),
        )

    message = str(error.value)
    assert "'beijing_dialect'" not in message
    assert "'sichuan_dialect'" not in message
    assert "'auto'" in message
    assert "'chinese'" in message


@pytest.mark.speech_generation
@pytest.mark.parametrize(
    "language",
    ["Chinese", "Auto"],
    ids=["chinese", "auto"],
)
def test_qwen3_tts_customvoice_dialect_speaker_language_parity_optimum_vs_genai(
    optimum_qwen3_tts_customvoice_model,
    genai_qwen3_tts_customvoice_pipe,
    language: str,
):
    dialect_speaker = "eric"
    get_supported_speakers = getattr(optimum_qwen3_tts_customvoice_model, "get_supported_speakers", None)
    if callable(get_supported_speakers):
        supported_speakers = {str(s).lower() for s in get_supported_speakers()}
        if dialect_speaker not in supported_speakers:
            pytest.fail(f"Speaker '{dialect_speaker}' is not available in this model fixture")

    prompt = LANGUAGE_TEST_TEXTS["Chinese"]["prompt"]
    instruct = LANGUAGE_TEST_TEXTS["Chinese"]["instruct"]

    inputs = optimum_qwen3_tts_customvoice_model.preprocess_input(
        text=prompt,
        language=language,
        speaker=dialect_speaker,
        instruct=instruct,
    )
    optimum_output = optimum_qwen3_tts_customvoice_model.generate(
        **inputs,
        **_generation_kwargs(non_streaming_mode=True),
    )
    optimum_speech = _to_waveform_array(optimum_output)
    optimum_sr = int(getattr(optimum_qwen3_tts_customvoice_model, "sampling_rate", SAMPLE_RATE))

    result = genai_qwen3_tts_customvoice_pipe.generate(
        prompt,
        language=language,
        speaker=dialect_speaker,
        instruct=instruct,
        **_generation_kwargs(non_streaming_mode=True),
    )
    genai_speech = np.array(result.speeches[0].data, dtype=np.float32).reshape(-1)

    assert result.output_sample_rate == SAMPLE_RATE, (
        f"GenAI CustomVoice sample rate mismatch for language={language}+dialect speaker parity: "
        f"expected={SAMPLE_RATE}, actual={result.output_sample_rate}"
    )
    assert result.output_sample_rate == optimum_sr, (
        f"CustomVoice sample rate mismatch for language={language}+dialect speaker parity: "
        f"optimum={optimum_sr}, genai={result.output_sample_rate}"
    )
    _assert_waveform_equal(optimum_speech, genai_speech, f"customvoice {language}+dialect parity")


@pytest.mark.speech_generation
def test_qwen3_tts_voicedesign_optimum_vs_genai_without_language(
    optimum_qwen3_tts_voicedesign_model,
    genai_qwen3_tts_voicedesign_pipe,
):
    prompt = LANGUAGE_TEST_TEXTS["English"]["prompt"]
    instruct = LANGUAGE_TEST_TEXTS["English"]["instruct"]

    inputs = optimum_qwen3_tts_voicedesign_model.preprocess_input(
        text=prompt,
        instruct=instruct,
    )
    optimum_output = optimum_qwen3_tts_voicedesign_model.generate(
        **inputs,
        **_generation_kwargs(non_streaming_mode=True),
    )
    optimum_speech = _to_waveform_array(optimum_output)
    optimum_sr = int(getattr(optimum_qwen3_tts_voicedesign_model, "sampling_rate", SAMPLE_RATE))

    result = genai_qwen3_tts_voicedesign_pipe.generate(
        prompt,
        instruct=instruct,
        **_generation_kwargs(non_streaming_mode=True),
    )
    genai_speech = np.array(result.speeches[0].data, dtype=np.float32).reshape(-1)

    assert result.output_sample_rate == SAMPLE_RATE, (
        f"GenAI VoiceDesign sample rate mismatch without language: "
        f"expected={SAMPLE_RATE}, actual={result.output_sample_rate}"
    )
    assert result.output_sample_rate == optimum_sr, (
        f"VoiceDesign sample rate mismatch without language: optimum={optimum_sr}, genai={result.output_sample_rate}"
    )
    _assert_waveform_equal(optimum_speech, genai_speech, "voicedesign parity without language")


@pytest.mark.speech_generation
@pytest.mark.parametrize(
    "non_streaming_mode",
    [True, False],
    ids=["non-streaming", "streaming"],
)
@pytest.mark.parametrize("language", LANGUAGES)
class TestQwen3TTSPipelineBase:
    @pytest.mark.parametrize(
        "mode,use_reference_text,x_vector_only_mode",
        [
            pytest.param("xvector", False, True, id="optimum-vs-genai-xvector"),
            pytest.param("icl", True, False, id="optimum-vs-genai-icl"),
        ],
    )
    def test_qwen3_tts_base_optimum_vs_genai(
        self,
        optimum_qwen3_tts_base_model,
        genai_qwen3_tts_base_pipe,
        mode: str,
        language: str,
        use_reference_text: bool,
        x_vector_only_mode: bool,
        non_streaming_mode: bool,
    ):
        ref_audio = _make_ref_audio()
        prompt = LANGUAGE_TEST_TEXTS[language]["prompt"]
        ref_text = LANGUAGE_TEST_TEXTS[language]["reference_text"] if use_reference_text else None

        optimum_speech, optimum_sr = _run_optimum_base_generate(
            optimum_qwen3_tts_base_model,
            prompt,
            language,
            ref_audio,
            ref_text,
            x_vector_only_mode,
            non_streaming_mode,
        )

        generation_properties = {
            "language": language,
            "ref_audio": ov.Tensor(ref_audio),
            **_generation_kwargs(non_streaming_mode),
        }
        if ref_text is not None:
            generation_properties["ref_text"] = ref_text

        result = genai_qwen3_tts_base_pipe.generate(prompt, **generation_properties)
        genai_speech = np.array(result.speeches[0].data, dtype=np.float32).reshape(-1)

        assert result.perf_metrics.get_tokenization_duration().mean > 0
        assert result.output_sample_rate == SAMPLE_RATE, (
            f"GenAI output sample rate mismatch for mode={mode}, language={language}: "
            f"expected={SAMPLE_RATE}, actual={result.output_sample_rate}"
        )

        assert result.output_sample_rate == optimum_sr, (
            f"Output sample rate mismatch for mode={mode}: optimum={optimum_sr}, genai={result.output_sample_rate}"
        )

        _assert_waveform_equal(optimum_speech, genai_speech, f"mode={mode}")

    def test_qwen3_tts_base_reuse_artifacts_icl(
        self,
        genai_qwen3_tts_base_pipe,
        non_streaming_mode: bool,
        language: str,
    ):
        ref_audio = _make_ref_audio()
        prompt = LANGUAGE_TEST_TEXTS[language]["prompt"]
        ref_text = LANGUAGE_TEST_TEXTS[language]["reference_text"]
        generation_properties = {
            "language": language,
            "ref_audio": ov.Tensor(ref_audio),
            "ref_text": ref_text,
            **_generation_kwargs(non_streaming_mode),
        }

        first = genai_qwen3_tts_base_pipe.generate(prompt, **generation_properties)
        assert first.speaker_embedding, "First ICL generation did not return speaker_embedding"
        assert first.ref_codec_ids, "First ICL generation did not return ref_codec_ids"
        assert first.output_sample_rate == SAMPLE_RATE, (
            f"First ICL sample rate mismatch for language={language}: "
            f"expected={SAMPLE_RATE}, actual={first.output_sample_rate}"
        )

        second = genai_qwen3_tts_base_pipe.generate(
            prompt,
            first.speaker_embedding,
            language=language,
            ref_text=ref_text,
            ref_codec_ids=first.ref_codec_ids,
            **_generation_kwargs(non_streaming_mode),
        )
        assert second.output_sample_rate == SAMPLE_RATE, (
            f"Second ICL sample rate mismatch for language={language}: "
            f"expected={SAMPLE_RATE}, actual={second.output_sample_rate}"
        )

        first_speech = np.array(first.speeches[0].data, dtype=np.float32).reshape(-1)
        second_speech = np.array(second.speeches[0].data, dtype=np.float32).reshape(-1)

        assert first.output_sample_rate == second.output_sample_rate
        _assert_waveform_equal(first_speech, second_speech, "icl artifact reuse")

    def test_qwen3_tts_base_reuse_artifacts_xvector(
        self,
        genai_qwen3_tts_base_pipe,
        non_streaming_mode: bool,
        language: str,
    ):
        ref_audio = _make_ref_audio()
        prompt = LANGUAGE_TEST_TEXTS[language]["prompt"]
        first = genai_qwen3_tts_base_pipe.generate(
            prompt,
            language=language,
            ref_audio=ov.Tensor(ref_audio),
            **_generation_kwargs(non_streaming_mode),
        )
        assert first.speaker_embedding, "First x-vector generation did not return speaker_embedding"
        assert first.output_sample_rate == SAMPLE_RATE, (
            f"First x-vector sample rate mismatch for language={language}: "
            f"expected={SAMPLE_RATE}, actual={first.output_sample_rate}"
        )

        second = genai_qwen3_tts_base_pipe.generate(
            prompt,
            first.speaker_embedding,
            language=language,
            **_generation_kwargs(non_streaming_mode),
        )
        assert second.output_sample_rate == SAMPLE_RATE, (
            f"Second x-vector sample rate mismatch for language={language}: "
            f"expected={SAMPLE_RATE}, actual={second.output_sample_rate}"
        )

        first_speech = np.array(first.speeches[0].data, dtype=np.float32).reshape(-1)
        second_speech = np.array(second.speeches[0].data, dtype=np.float32).reshape(-1)

        assert first.output_sample_rate == second.output_sample_rate
        _assert_waveform_equal(first_speech, second_speech, "x-vector artifact reuse")


@pytest.mark.speech_generation
@pytest.mark.parametrize("non_streaming_mode", [True, False], ids=["non-streaming", "streaming"])
@pytest.mark.parametrize("use_reference_text", [False, True], ids=["x-vector", "icl"])
def test_qwen3_tts_base_continuous_batching_ref_audio(
    tiny_qwen3_tts_base_ov_path: Path,
    non_streaming_mode: bool,
    use_reference_text: bool,
):
    reference_audio = _make_ref_audio()
    language = "English"
    prompt = LANGUAGE_TEST_TEXTS[language]["prompt"]
    properties = {
        "language": language,
        "ref_audio": ov.Tensor(reference_audio),
        "do_sample": False,
        "subtalker_dosample": False,
        "max_new_tokens": 8,
        "non_streaming_mode": non_streaming_mode,
    }
    if use_reference_text:
        properties["ref_text"] = LANGUAGE_TEST_TEXTS[language]["reference_text"]

    cb_pipe = ov_genai.Text2SpeechContinuousBatchingPipeline(
        str(tiny_qwen3_tts_base_ov_path),
        ov_genai.SchedulerConfig(),
        "CPU",
    )
    handle = cb_pipe.add_request(1, prompt, **properties)
    while cb_pipe.has_non_finished_requests():
        cb_pipe.step()

    output = handle.read_all()
    assert output.speaker_embedding, "CB ref-audio generation did not return speaker_embedding"
    assert output.output_sample_rate == SAMPLE_RATE
    if use_reference_text:
        assert output.ref_codec_ids, "CB ICL generation did not return ref_codec_ids"
    waveform = np.asarray(output.waveform.data, dtype=np.float32).reshape(-1)
    assert waveform.size > 0
    assert np.isfinite(waveform).all()


@pytest.mark.speech_generation
@pytest.mark.parametrize(
    "model_fixture,variant_properties",
    [
        pytest.param(
            "tiny_qwen3_tts_customvoice_ov_path",
            {"speaker": LANGUAGE_TEST_TEXTS["English"]["customvoice_speaker"]},
            id="customvoice",
        ),
        pytest.param(
            "tiny_qwen3_tts_voicedesign_ov_path",
            {"instruct": LANGUAGE_TEST_TEXTS["English"]["instruct"]},
            id="voice-design",
        ),
    ],
)
def test_qwen3_tts_non_base_continuous_batching_concurrent_requests(
    request: pytest.FixtureRequest,
    model_fixture: str,
    variant_properties: dict,
):
    model_path = request.getfixturevalue(model_fixture)
    language = "English"
    prompt = LANGUAGE_TEST_TEXTS[language]["prompt"]
    prompts = [prompt, prompt + " Again."]
    generation_properties = {
        "language": language,
        "do_sample": False,
        "subtalker_dosample": False,
        "max_new_tokens": 8,
        **variant_properties,
    }
    cb_pipe = ov_genai.Text2SpeechContinuousBatchingPipeline(
        str(model_path),
        ov_genai.SchedulerConfig(),
        "CPU",
    )
    handles = [
        cb_pipe.add_request(request_id, text, **generation_properties)
        for request_id, text in enumerate(prompts, start=1)
    ]

    while cb_pipe.has_non_finished_requests():
        cb_pipe.step()

    for handle in handles:
        output = handle.read_all()
        assert output.output_sample_rate == SAMPLE_RATE
        waveform = np.asarray(output.waveform.data, dtype=np.float32).reshape(-1)
        assert waveform.size > 0
        assert np.isfinite(waveform).all()


@pytest.mark.speech_generation
def test_qwen3_tts_continuous_batching_rejects_prefix_cache(tiny_qwen3_tts_customvoice_ov_path: Path):
    scheduler_config = ov_genai.SchedulerConfig()
    scheduler_config.enable_prefix_caching = True
    with pytest.raises(RuntimeError, match="does not currently support prefix caching"):
        ov_genai.Text2SpeechContinuousBatchingPipeline(
            str(tiny_qwen3_tts_customvoice_ov_path),
            scheduler_config,
            "CPU",
        )


@pytest.mark.speech_generation
@pytest.mark.parametrize(
    "model_fixture,variant_properties,use_ref_audio",
    [
        pytest.param("tiny_qwen3_tts_base_ov_path", {}, True, id="base"),
        pytest.param(
            "tiny_qwen3_tts_customvoice_ov_path",
            {"speaker": LANGUAGE_TEST_TEXTS["English"]["customvoice_speaker"]},
            False,
            id="customvoice",
        ),
        pytest.param(
            "tiny_qwen3_tts_voicedesign_ov_path",
            {"instruct": LANGUAGE_TEST_TEXTS["English"]["instruct"]},
            False,
            id="voice-design",
        ),
    ],
)
@pytest.mark.parametrize(
    "stagger_second_request",
    [pytest.param(False, id="simultaneous"), pytest.param(True, id="staggered")],
)
def test_qwen3_tts_continuous_batching_predictor_batch_matches_serial(
    request: pytest.FixtureRequest,
    model_fixture: str,
    variant_properties: dict,
    use_ref_audio: bool,
    stagger_second_request: bool,
):
    model_path = request.getfixturevalue(model_fixture)
    language = "English"
    prompt = LANGUAGE_TEST_TEXTS[language]["prompt"]
    prompts = [prompt, prompt + " Again."]
    properties = {
        "language": language,
        "do_sample": False,
        "subtalker_dosample": False,
        "min_new_tokens": 8,
        "max_new_tokens": 8,
        "non_streaming_mode": True,
        **variant_properties,
    }
    if use_ref_audio:
        properties["ref_audio"] = ov.Tensor(_make_ref_audio())

    # When comparing serial (1 request at a time) with batched results, it's
    # important to set KV_CACHE_PRECISION to f32. Otherwise, it seems like there
    # can be some numerical drift from plugin running in batch > 1 mode that can cause
    # slight differences in output.
    cb_pipe = ov_genai.Text2SpeechContinuousBatchingPipeline(
        str(model_path),
        ov_genai.SchedulerConfig(),
        "CPU",
        KV_CACHE_PRECISION="f32",
    )

    if stagger_second_request:
        concurrent_handles = [cb_pipe.add_request(1, prompts[0], **properties)]
        for _ in range(2):
            cb_pipe.step()
        concurrent_handles.append(cb_pipe.add_request(2, prompts[1], **properties))
    else:
        concurrent_handles = [
            cb_pipe.add_request(request_id, prompt, **properties) for request_id, prompt in enumerate(prompts, start=1)
        ]
    while cb_pipe.has_non_finished_requests():
        cb_pipe.step()
    concurrent_outputs = [handle.read_all() for handle in concurrent_handles]

    for handle, output in zip(concurrent_handles, concurrent_outputs):
        metrics = handle.get_perf_metrics()
        assert metrics.num_generated_samples == output.waveform.get_size()
        assert metrics.generate_duration.mean > 0
        assert metrics.throughput.mean > 0

    for request_id, prompt, concurrent_output in zip(range(3, 5), prompts, concurrent_outputs):
        serial_handle = cb_pipe.add_request(request_id, prompt, **properties)
        while cb_pipe.has_non_finished_requests():
            cb_pipe.step()
        serial_output = serial_handle.read_all()
        _assert_waveform_equal(
            np.asarray(concurrent_output.waveform.data, dtype=np.float32).reshape(-1),
            np.asarray(serial_output.waveform.data, dtype=np.float32).reshape(-1),
            f"concurrent versus serial CB request {request_id - 2}",
        )


@pytest.mark.speech_generation
@pytest.mark.parametrize(
    "terminal_action,expected_status",
    [
        pytest.param("stop", ov_genai.GenerationStatus.STOP, id="stop"),
        pytest.param("cancel", ov_genai.GenerationStatus.CANCEL, id="cancel"),
    ],
)
def test_qwen3_tts_continuous_batching_handle_stop_and_cancel(
    tiny_qwen3_tts_base_ov_path: Path,
    terminal_action: str,
    expected_status,
):
    cb_pipe = ov_genai.Text2SpeechContinuousBatchingPipeline(
        str(tiny_qwen3_tts_base_ov_path),
        ov_genai.SchedulerConfig(),
        "CPU",
    )
    handle = cb_pipe.add_request(
        1,
        LANGUAGE_TEST_TEXTS["English"]["prompt"],
        language="English",
        ref_audio=ov.Tensor(_make_ref_audio()),
        min_new_tokens=64,
        max_new_tokens=64,
        do_sample=False,
    )

    cb_pipe.step()
    getattr(handle, terminal_action)()

    assert handle.get_status() == expected_status
    assert handle.is_stopped() == (terminal_action == "stop")
    assert handle.is_cancelled() == (terminal_action == "cancel")
    assert not handle.can_read()
    with pytest.raises(RuntimeError, match="SpeechGenerationHandle cannot be used after it is stopped / cancelled"):
        handle.read_all()

    while cb_pipe.has_non_finished_requests():
        cb_pipe.step()


@pytest.mark.speech_generation
@pytest.mark.parametrize(
    "model_fixture,variant",
    [
        pytest.param("tiny_qwen3_tts_base_ov_path", "base-xvector", id="base-xvector"),
        pytest.param("tiny_qwen3_tts_base_ov_path", "base-icl", id="base-icl"),
        pytest.param("tiny_qwen3_tts_customvoice_ov_path", "customvoice", id="customvoice"),
        pytest.param("tiny_qwen3_tts_voicedesign_ov_path", "voice-design", id="voice-design"),
    ],
)
def test_qwen3_tts_sync_pa_batch_variants_and_metrics(
    request: pytest.FixtureRequest,
    model_fixture: str,
    variant: str,
):
    language = "English"
    model_path = request.getfixturevalue(model_fixture)
    prompts = [
        LANGUAGE_TEST_TEXTS[language]["prompt"],
        LANGUAGE_TEST_TEXTS[language]["prompt"] + " Again.",
    ]
    properties = {
        "language": language,
        "do_sample": False,
        "subtalker_dosample": False,
        "max_new_tokens": 8,
        "non_streaming_mode": True,
    }
    if variant.startswith("base-"):
        properties["ref_audio"] = ov.Tensor(_make_ref_audio())
    if variant == "base-icl":
        properties["ref_text"] = LANGUAGE_TEST_TEXTS[language]["reference_text"]
    elif variant == "customvoice":
        properties["speaker"] = LANGUAGE_TEST_TEXTS[language]["customvoice_speaker"]
    elif variant == "voice-design":
        properties["instruct"] = LANGUAGE_TEST_TEXTS[language]["instruct"]

    pipe = ov_genai.Text2SpeechPipeline(
        str(model_path),
        "CPU",
        ATTENTION_BACKEND="PA",
    )
    result = pipe.generate(prompts, **properties)

    assert len(result.speeches) == len(prompts)
    assert result.output_sample_rate == SAMPLE_RATE
    assert result.perf_metrics.get_tokenization_duration().mean > 0
    if variant.startswith("base-"):
        assert result.speaker_embedding
    if variant == "base-icl":
        assert result.ref_codec_ids
    for speech in result.speeches:
        waveform = np.asarray(speech.data, dtype=np.float32).reshape(-1)
        assert waveform.size > 0
        assert np.isfinite(waveform).all()


@pytest.mark.speech_generation
def test_qwen3_tts_sync_cb_recovers_after_partial_request_submission(
    tiny_qwen3_tts_base_ov_path: Path,
):
    language = "English"
    prompt = LANGUAGE_TEST_TEXTS[language]["prompt"]
    properties = {
        "language": language,
        "ref_audio": ov.Tensor(_make_ref_audio()),
        "ref_text": LANGUAGE_TEST_TEXTS[language]["reference_text"],
        "do_sample": False,
        "subtalker_dosample": False,
        "max_new_tokens": 8,
        "non_streaming_mode": True,
    }
    pipe = ov_genai.Text2SpeechPipeline(
        str(tiny_qwen3_tts_base_ov_path),
        "CPU",
    )

    with pytest.raises(RuntimeError, match="target text tokenized too short"):
        pipe.generate([prompt, ""], **properties)

    result = pipe.generate(prompt, **properties)
    assert result.speeches[0].get_size() > 0
    assert np.isfinite(np.asarray(result.speeches[0].data)).all()


@pytest.mark.speech_generation
def test_qwen3_tts_base_continuous_batching_reuses_icl_artifacts(
    tiny_qwen3_tts_base_ov_path: Path,
):
    language = "English"
    prompt = LANGUAGE_TEST_TEXTS[language]["prompt"]
    ref_text = LANGUAGE_TEST_TEXTS[language]["reference_text"]
    generation_kwargs = _generation_kwargs(non_streaming_mode=True)
    generation_kwargs.update({"do_sample": False, "max_new_tokens": 8})

    sync_pipe = ov_genai.Text2SpeechPipeline(str(tiny_qwen3_tts_base_ov_path), "CPU")
    artifacts = sync_pipe.generate(
        prompt,
        language=language,
        ref_audio=ov.Tensor(_make_ref_audio()),
        ref_text=ref_text,
        **generation_kwargs,
    )
    assert artifacts.speaker_embedding
    assert artifacts.ref_codec_ids

    cb_pipe = ov_genai.Text2SpeechContinuousBatchingPipeline(
        str(tiny_qwen3_tts_base_ov_path),
        ov_genai.SchedulerConfig(),
        "CPU",
    )
    handle = cb_pipe.add_request(
        1,
        prompt,
        speaker_embedding=artifacts.speaker_embedding,
        language=language,
        ref_text=ref_text,
        ref_codec_ids=artifacts.ref_codec_ids,
        **generation_kwargs,
    )
    while cb_pipe.has_non_finished_requests():
        cb_pipe.step()

    output = handle.read_all()
    assert output.speaker_embedding
    assert output.ref_codec_ids
    np.testing.assert_array_equal(
        np.asarray(output.speaker_embedding.data),
        np.asarray(artifacts.speaker_embedding.data),
    )
    np.testing.assert_array_equal(
        np.asarray(output.ref_codec_ids.data),
        np.asarray(artifacts.ref_codec_ids.data),
    )
    waveform = np.asarray(output.waveform.data, dtype=np.float32).reshape(-1)
    assert waveform.size > 0
    assert np.isfinite(waveform).all()


@pytest.mark.speech_generation
def test_qwen3_tts_continuous_batching_max_new_tokens_one_returns_empty_audio(
    tiny_qwen3_tts_base_ov_path: Path,
):
    cb_pipe = ov_genai.Text2SpeechContinuousBatchingPipeline(
        str(tiny_qwen3_tts_base_ov_path),
        ov_genai.SchedulerConfig(),
        "CPU",
    )
    handle = cb_pipe.add_request(
        1,
        LANGUAGE_TEST_TEXTS["English"]["prompt"],
        ref_audio=ov.Tensor(_make_ref_audio()),
        max_new_tokens=1,
        do_sample=False,
    )

    assert not cb_pipe.has_non_finished_requests()
    output = handle.read_all()
    assert output.waveform.get_size() == 0
    assert output.output_sample_rate == SAMPLE_RATE
    assert output.finish_reason == ov_genai.GenerationFinishReason.LENGTH
    metrics = handle.get_perf_metrics()
    assert metrics.generate_duration.mean > 0
    assert metrics.throughput.mean == 0


@pytest.mark.speech_generation
def test_qwen3_tts_continuous_batching_equal_min_and_max_new_tokens(
    tiny_qwen3_tts_base_ov_path: Path,
):
    cb_pipe = ov_genai.Text2SpeechContinuousBatchingPipeline(
        str(tiny_qwen3_tts_base_ov_path),
        ov_genai.SchedulerConfig(),
        "CPU",
    )
    handle = cb_pipe.add_request(
        1,
        LANGUAGE_TEST_TEXTS["English"]["prompt"],
        ref_audio=ov.Tensor(_make_ref_audio()),
        min_new_tokens=8,
        max_new_tokens=8,
        do_sample=False,
    )
    while cb_pipe.has_non_finished_requests():
        cb_pipe.step()

    output = handle.read_all()
    assert output.waveform.get_size() > 0
    assert output.finish_reason == ov_genai.GenerationFinishReason.LENGTH


@pytest.mark.speech_generation
def test_qwen3_tts_continuous_batching_rejects_beam_search_with_one_return_sequence(
    tiny_qwen3_tts_base_ov_path: Path,
):
    cb_pipe = ov_genai.Text2SpeechContinuousBatchingPipeline(
        str(tiny_qwen3_tts_base_ov_path),
        ov_genai.SchedulerConfig(),
        "CPU",
    )
    with pytest.raises(RuntimeError, match="num_beams must be 1"):
        cb_pipe.add_request(
            1,
            LANGUAGE_TEST_TEXTS["English"]["prompt"],
            ref_audio=ov.Tensor(_make_ref_audio()),
            num_beams=2,
            num_return_sequences=1,
            do_sample=False,
        )


@pytest.mark.speech_generation
@pytest.mark.parametrize(
    "non_streaming_mode",
    [True, False],
    ids=["non-streaming", "streaming"],
)
@pytest.mark.parametrize("language", LANGUAGES)
class TestQwen3TTSPipelineCustomVoice:
    @pytest.mark.parametrize("use_instruct", [True, False], ids=["with-instruct", "without-instruct"])
    def test_qwen3_tts_customvoice_optimum_vs_genai(
        self,
        optimum_qwen3_tts_customvoice_model,
        genai_qwen3_tts_customvoice_pipe,
        language: str,
        non_streaming_mode: bool,
        use_instruct: bool,
    ):
        prompt = LANGUAGE_TEST_TEXTS[language]["prompt"]
        instruct = LANGUAGE_TEST_TEXTS[language]["instruct"] if use_instruct else None
        speaker = LANGUAGE_TEST_TEXTS[language]["customvoice_speaker"]

        preprocess_kwargs = dict(
            text=prompt,
            language=language,
            speaker=speaker,
        )
        if instruct is not None:
            preprocess_kwargs["instruct"] = instruct

        inputs = optimum_qwen3_tts_customvoice_model.preprocess_input(**preprocess_kwargs)
        optimum_output = optimum_qwen3_tts_customvoice_model.generate(
            **inputs,
            **_generation_kwargs(non_streaming_mode),
        )
        optimum_speech = _to_waveform_array(optimum_output)
        optimum_sr = int(getattr(optimum_qwen3_tts_customvoice_model, "sampling_rate", SAMPLE_RATE))

        generation_kwargs = {
            "text": prompt,
            "language": language,
            "speaker": speaker,
            **_generation_kwargs(non_streaming_mode),
        }
        if instruct is not None:
            generation_kwargs["instruct"] = instruct

        result = genai_qwen3_tts_customvoice_pipe.generate(**generation_kwargs)
        genai_speech = np.array(result.speeches[0].data, dtype=np.float32).reshape(-1)

        assert result.perf_metrics.get_tokenization_duration().mean > 0
        assert result.output_sample_rate == SAMPLE_RATE, (
            f"GenAI CustomVoice sample rate mismatch for language={language}: "
            f"expected={SAMPLE_RATE}, actual={result.output_sample_rate}"
        )
        assert result.output_sample_rate == optimum_sr, (
            f"CustomVoice sample rate mismatch for language={language}: "
            f"optimum={optimum_sr}, genai={result.output_sample_rate}"
        )
        _assert_waveform_equal(optimum_speech, genai_speech, "customvoice parity")


@pytest.mark.speech_generation
@pytest.mark.parametrize(
    "non_streaming_mode",
    [True, False],
    ids=["non-streaming", "streaming"],
)
@pytest.mark.parametrize("language", LANGUAGES)
class TestQwen3TTSPipelineVoiceDesign:
    def test_qwen3_tts_voicedesign_optimum_vs_genai(
        self,
        optimum_qwen3_tts_voicedesign_model,
        genai_qwen3_tts_voicedesign_pipe,
        language: str,
        non_streaming_mode: bool,
    ):
        prompt = LANGUAGE_TEST_TEXTS[language]["prompt"]
        instruct = LANGUAGE_TEST_TEXTS[language]["instruct"]

        inputs = optimum_qwen3_tts_voicedesign_model.preprocess_input(
            text=prompt,
            language=language,
            instruct=instruct,
        )
        optimum_output = optimum_qwen3_tts_voicedesign_model.generate(
            **inputs,
            **_generation_kwargs(non_streaming_mode),
        )
        optimum_speech = _to_waveform_array(optimum_output)
        optimum_sr = int(getattr(optimum_qwen3_tts_voicedesign_model, "sampling_rate", SAMPLE_RATE))

        result = genai_qwen3_tts_voicedesign_pipe.generate(
            prompt,
            language=language,
            instruct=instruct,
            **_generation_kwargs(non_streaming_mode),
        )
        genai_speech = np.array(result.speeches[0].data, dtype=np.float32).reshape(-1)

        assert result.perf_metrics.get_tokenization_duration().mean > 0
        assert result.output_sample_rate == SAMPLE_RATE, (
            f"GenAI VoiceDesign sample rate mismatch for language={language}: "
            f"expected={SAMPLE_RATE}, actual={result.output_sample_rate}"
        )
        assert result.output_sample_rate == optimum_sr, (
            f"VoiceDesign sample rate mismatch for language={language}: "
            f"optimum={optimum_sr}, genai={result.output_sample_rate}"
        )
        _assert_waveform_equal(optimum_speech, genai_speech, "voicedesign parity")


# ---------------------------------------------------------------------------------------------------------------------
# Input streaming: Text2SpeechStreamingSession (SDPA backend, stateful codec decoder)
# ---------------------------------------------------------------------------------------------------------------------

SESSION_TEXT = "Okay, let's run some tests! Is everything okay? Yes, it should be fine, thank you."
SESSION_SHORT_TEXT = "Hi there."
SESSION_GENERATION_KWARGS = {
    "do_sample": False,
    "subtalker_dosample": False,
    "max_new_tokens": 32,
    "rng_seed": 42,
}


def _skip_without_stateful_decoder():
    # The stateless decoder re-decodes left context per chunk, so its audio depends on where the chunks fall, which
    # depends on when the text arrives. Exact equality with generate() needs the stateful decoder.
    if os.environ.get("OV_GENAI_QWEN_TTS_STREAM_DECODER", "auto").lower() == "stateless":
        pytest.skip("exact equality with generate() needs the stateful codec decoder")


def _split_every(text: str, size: int) -> list[str]:
    return [text[i : i + size] for i in range(0, len(text), size)]


def _split_words(text: str) -> list[str]:
    return re.findall(r"\s*\S+|\s+$", text)


SESSION_SPLITS = {
    "whole": lambda text: [text],
    "words": _split_words,
    "7-characters": lambda text: _split_every(text, 7),
    "1-character": lambda text: _split_every(text, 1),
}


def _run_session(pipe, pieces, speaker_embedding=None, **config):
    """Pushes `pieces`, reading after every push, then ends the text. Returns (audio, results)."""
    session = ov_genai.Text2SpeechStreamingSession(pipe, speaker_embedding, **config)
    results = []

    def drain():
        while True:
            result = session.read()
            if result is None:
                return
            results.append(result)
            if result.is_final:
                return

    for piece in pieces:
        session.push(piece)
        drain()
    session.end()
    drain()
    assert session.read() is None, "read() after the final result must return None"
    samples = [np.array(r.speech.data, dtype=np.float32).reshape(-1) for r in results]
    return (np.concatenate(samples) if samples else np.zeros(0, dtype=np.float32)), results


def _assert_results_are_consistent(results):
    assert results, "the session returned no results"
    assert [r.is_final for r in results].count(True) == 1 and results[-1].is_final
    position = 0
    for result in results:
        assert result.start_sample == position
        assert result.output_sample_rate == SAMPLE_RATE
        assert len(result.speech.shape) == 1
        position += result.speech.get_size()


def _offline_streaming_layout(pipe, text, speaker_embedding=None, **config):
    result = pipe.generate(text, speaker_embedding, non_streaming_mode=False, **config)
    return np.array(result.speeches[0].data, dtype=np.float32).reshape(-1)


def _assert_session_equals_generate(pipe, text, speaker_embedding=None, **config):
    _skip_without_stateful_decoder()
    expected = _offline_streaming_layout(pipe, text, speaker_embedding, **config)
    assert expected.size > 0
    for name, split in SESSION_SPLITS.items():
        audio, results = _run_session(pipe, split(text), speaker_embedding, **config)
        _assert_results_are_consistent(results)
        assert audio.shape == expected.shape, f"{name}: {audio.size} samples, generate() has {expected.size}"
        assert np.array_equal(audio, expected), f"{name}: the audio differs from generate()"


def _random_speaker_embedding(pipe):
    rng = np.random.default_rng(11)
    return ov.Tensor(rng.normal(0.0, 0.5, list(pipe.get_speaker_embedding_shape())).astype(np.float32))


def test_qwen3_tts_streaming_session_customvoice_equals_generate(genai_qwen3_tts_customvoice_pipe):
    for text in (SESSION_TEXT, SESSION_SHORT_TEXT):
        _assert_session_equals_generate(
            genai_qwen3_tts_customvoice_pipe, text, speaker="serena", **SESSION_GENERATION_KWARGS
        )


def test_qwen3_tts_streaming_session_voicedesign_equals_generate(genai_qwen3_tts_voicedesign_pipe):
    _assert_session_equals_generate(
        genai_qwen3_tts_voicedesign_pipe,
        SESSION_TEXT,
        instruct="Speak with a calm, friendly, and reassuring tone.",
        **SESSION_GENERATION_KWARGS,
    )


def test_qwen3_tts_streaming_session_base_xvector_equals_generate(genai_qwen3_tts_base_pipe):
    _assert_session_equals_generate(
        genai_qwen3_tts_base_pipe,
        SESSION_TEXT,
        _random_speaker_embedding(genai_qwen3_tts_base_pipe),
        **SESSION_GENERATION_KWARGS,
    )


def test_qwen3_tts_streaming_session_base_voice_clone_equals_generate(genai_qwen3_tts_base_pipe):
    rng = np.random.default_rng(5)
    # The tiny-random model has 4 code groups.
    ref_codec_ids = ov.Tensor(rng.integers(0, 100, (20, 4)).astype(np.int64))
    for text in (SESSION_TEXT, SESSION_SHORT_TEXT):  # the second is too short to cover the reference
        _assert_session_equals_generate(
            genai_qwen3_tts_base_pipe,
            text,
            _random_speaker_embedding(genai_qwen3_tts_base_pipe),
            ref_text="This is a dummy-generated waveform for parity testing",
            ref_codec_ids=ref_codec_ids,
            **SESSION_GENERATION_KWARGS,
        )


def test_qwen3_tts_streaming_session_sampling_matches_generate_with_a_fixed_seed(genai_qwen3_tts_customvoice_pipe):
    _skip_without_stateful_decoder()
    config = {"speaker": "serena", "max_new_tokens": 32, "rng_seed": 42}  # the sampling defaults
    expected = _offline_streaming_layout(genai_qwen3_tts_customvoice_pipe, SESSION_TEXT, **config)
    audio, results = _run_session(genai_qwen3_tts_customvoice_pipe, _split_words(SESSION_TEXT), **config)
    _assert_results_are_consistent(results)
    # generate() lets the model end the utterance at any step, a session only after the text has ended, so they can
    # differ when the (random tiny) model draws EOS early; otherwise the draws are the same.
    if expected.size == audio.size:
        assert np.array_equal(audio, expected)
    whole, _ = _run_session(genai_qwen3_tts_customvoice_pipe, [SESSION_TEXT], **config)
    assert np.array_equal(whole, audio), "the audio of a session must not depend on how the text is split"


def test_qwen3_tts_streaming_session_returns_audio_before_the_text_ends(genai_qwen3_tts_customvoice_pipe):
    session = ov_genai.Text2SpeechStreamingSession(
        genai_qwen3_tts_customvoice_pipe, speaker="serena", **{**SESSION_GENERATION_KWARGS, "max_new_tokens": 64}
    )
    audio_before_end = 0
    for word in _split_words(SESSION_TEXT):
        session.push(word)
        while (result := session.read()) is not None:
            audio_before_end += result.speech.get_size()
            assert not result.is_final
    session.end()
    while (result := session.read()) is not None:
        if result.is_final:
            break
    assert audio_before_end > 0


def test_qwen3_tts_streaming_session_pushes_from_another_thread(genai_qwen3_tts_customvoice_pipe):
    _skip_without_stateful_decoder()
    pipe = genai_qwen3_tts_customvoice_pipe
    config = {"speaker": "serena", **SESSION_GENERATION_KWARGS}
    expected = _offline_streaming_layout(pipe, SESSION_TEXT, **config)

    session = ov_genai.Text2SpeechStreamingSession(pipe, **config)

    def produce():
        for word in _split_words(SESSION_TEXT):
            session.push(word)
            time.sleep(0.01)
        session.end()

    producer = threading.Thread(target=produce)
    producer.start()
    chunks = []
    deadline = time.time() + 60
    while time.time() < deadline:
        result = session.read()
        if result is None:
            time.sleep(0.002)
            continue
        chunks.append(np.array(result.speech.data, dtype=np.float32).reshape(-1))
        if result.is_final:
            break
    producer.join()
    assert chunks and np.array_equal(np.concatenate(chunks), expected)


def test_qwen3_tts_streaming_session_finish_reason(genai_qwen3_tts_customvoice_pipe):
    _, results = _run_session(
        genai_qwen3_tts_customvoice_pipe,
        [SESSION_TEXT],
        speaker="serena",
        **{**SESSION_GENERATION_KWARGS, "max_new_tokens": 6},
    )
    assert results[-1].finish_reason == ov_genai.GenerationFinishReason.LENGTH
    assert all(r.finish_reason == ov_genai.GenerationFinishReason.NONE for r in results[:-1])


def test_qwen3_tts_streaming_session_lifecycle(genai_qwen3_tts_customvoice_pipe):
    pipe = genai_qwen3_tts_customvoice_pipe
    config = {"speaker": "serena", **SESSION_GENERATION_KWARGS}

    session = ov_genai.Text2SpeechStreamingSession(pipe, **config)
    assert session.read() is None  # nothing pushed yet
    session.push("Hello")
    assert session.read() is None  # "Hello" may still grow into a longer word
    with pytest.raises(RuntimeError):  # one session per pipeline
        ov_genai.Text2SpeechStreamingSession(pipe, **config)
    with pytest.raises(RuntimeError):  # generate() shares the talker with the session
        pipe.generate("Hello", None, **config)
    session.end()
    with pytest.raises(RuntimeError):
        session.end()
    with pytest.raises(RuntimeError):
        session.push("more")
    finals = 0
    while (result := session.read()) is not None:
        finals += int(result.is_final)
    assert finals == 1
    del session
    pipe.generate("Hello", None, **config)  # the slot is free again

    empty = ov_genai.Text2SpeechStreamingSession(pipe, **config)
    empty.end()
    with pytest.raises(RuntimeError):  # no text to speak
        empty.read()


def test_qwen3_tts_streaming_session_streaming_config(genai_qwen3_tts_customvoice_pipe):
    streaming_config = ov_genai.Text2SpeechStreamingConfig()
    assert streaming_config.max_holdback_chars == 32
    streaming_config.max_holdback_chars = 0  # no holdback: every complete character is committed at once
    session = ov_genai.Text2SpeechStreamingSession(
        genai_qwen3_tts_customvoice_pipe,
        streaming_config=streaming_config,
        speaker="serena",
        **SESSION_GENERATION_KWARGS,
    )
    session.push(SESSION_SHORT_TEXT)
    session.end()
    results = []
    while (result := session.read()) is not None:
        results.append(result)
    _assert_results_are_consistent(results)


# ---------------------------------------------------------------------------------------------------------------------
# Input streaming on the PA (continuous batching) backend. The sampler picks the tokens inside the scheduler; codec EOS
# is held back with its per-request min_new_tokens until the text has ended. The audio is the audio of generate() on
# the PA backend with the same streaming layout (greedy decoding).
# ---------------------------------------------------------------------------------------------------------------------


def _pa_pipe(model_path):
    return ov_genai.Text2SpeechPipeline(str(model_path), "CPU", ATTENTION_BACKEND="PA")


def test_qwen3_tts_streaming_session_pa_customvoice_equals_generate(tiny_qwen3_tts_customvoice_ov_path):
    pipe = _pa_pipe(tiny_qwen3_tts_customvoice_ov_path)
    for text in (SESSION_TEXT, SESSION_SHORT_TEXT):
        _assert_session_equals_generate(pipe, text, speaker="serena", **SESSION_GENERATION_KWARGS)


def test_qwen3_tts_streaming_session_pa_voicedesign_equals_generate(tiny_qwen3_tts_voicedesign_ov_path):
    _assert_session_equals_generate(
        _pa_pipe(tiny_qwen3_tts_voicedesign_ov_path),
        SESSION_TEXT,
        instruct="Speak with a calm, friendly, and reassuring tone.",
        **SESSION_GENERATION_KWARGS,
    )


def test_qwen3_tts_streaming_session_pa_base_xvector_equals_generate(tiny_qwen3_tts_base_ov_path):
    pipe = _pa_pipe(tiny_qwen3_tts_base_ov_path)
    _assert_session_equals_generate(
        pipe, SESSION_TEXT, _random_speaker_embedding(pipe), **SESSION_GENERATION_KWARGS
    )


def test_qwen3_tts_streaming_session_pa_base_voice_clone_equals_generate(tiny_qwen3_tts_base_ov_path):
    pipe = _pa_pipe(tiny_qwen3_tts_base_ov_path)
    rng = np.random.default_rng(5)
    ref_codec_ids = ov.Tensor(rng.integers(0, 100, (20, 4)).astype(np.int64))
    for text in (SESSION_TEXT, SESSION_SHORT_TEXT):
        _assert_session_equals_generate(
            pipe,
            text,
            _random_speaker_embedding(pipe),
            ref_text="This is a dummy-generated waveform for parity testing",
            ref_codec_ids=ref_codec_ids,
            **SESSION_GENERATION_KWARGS,
        )


def test_qwen3_tts_streaming_session_pa_returns_audio_before_the_text_ends(tiny_qwen3_tts_customvoice_ov_path):
    session = ov_genai.Text2SpeechStreamingSession(
        _pa_pipe(tiny_qwen3_tts_customvoice_ov_path),
        speaker="serena",
        **{**SESSION_GENERATION_KWARGS, "max_new_tokens": 64},
    )
    audio_before_end = 0
    for word in _split_words(SESSION_TEXT):
        session.push(word)
        while (result := session.read()) is not None:
            audio_before_end += result.speech.get_size()
            assert not result.is_final
    session.end()
    while (result := session.read()) is not None:
        if result.is_final:
            break
    assert audio_before_end > 0


def test_qwen3_tts_streaming_session_pa_pushes_from_another_thread(tiny_qwen3_tts_customvoice_ov_path):
    _skip_without_stateful_decoder()
    pipe = _pa_pipe(tiny_qwen3_tts_customvoice_ov_path)
    config = {"speaker": "serena", **SESSION_GENERATION_KWARGS}
    expected = _offline_streaming_layout(pipe, SESSION_TEXT, **config)
    session = ov_genai.Text2SpeechStreamingSession(pipe, **config)

    def produce():
        for word in _split_words(SESSION_TEXT):
            session.push(word)
            time.sleep(0.01)
        session.end()

    producer = threading.Thread(target=produce)
    producer.start()
    chunks = []
    deadline = time.time() + 60
    while time.time() < deadline:
        result = session.read()
        if result is None:
            time.sleep(0.002)
            continue
        chunks.append(np.array(result.speech.data, dtype=np.float32).reshape(-1))
        if result.is_final:
            break
    producer.join()
    assert chunks and np.array_equal(np.concatenate(chunks), expected)


def test_qwen3_tts_streaming_session_pa_lifecycle(tiny_qwen3_tts_customvoice_ov_path):
    pipe = _pa_pipe(tiny_qwen3_tts_customvoice_ov_path)
    config = {"speaker": "serena", **SESSION_GENERATION_KWARGS}

    session = ov_genai.Text2SpeechStreamingSession(pipe, **config)
    assert session.read() is None  # nothing pushed yet
    session.push("Hello")
    assert session.read() is None  # "Hello" may still grow into a longer word
    with pytest.raises(RuntimeError):  # one session per pipeline
        ov_genai.Text2SpeechStreamingSession(pipe, **config)
    with pytest.raises(RuntimeError):  # generate() shares the scheduler with the session
        pipe.generate("Hello", None, **config)
    session.end()
    finals = 0
    while (result := session.read()) is not None:
        finals += int(result.is_final)
    assert finals == 1
    del session
    pipe.generate("Hello", None, **config)  # the slot is free again


def test_qwen3_tts_streaming_session_pa_destroyed_before_the_end(tiny_qwen3_tts_customvoice_ov_path):
    pipe = _pa_pipe(tiny_qwen3_tts_customvoice_ov_path)
    config = {"speaker": "serena", **SESSION_GENERATION_KWARGS}
    expected = _offline_streaming_layout(pipe, SESSION_TEXT, **config)

    # A session that is dropped while its request waits for text, and one that is dropped before it ever started.
    waiting = ov_genai.Text2SpeechStreamingSession(pipe, **config)
    waiting.push("Okay, let's run")
    while waiting.read() is not None:
        pass
    del waiting
    unstarted = ov_genai.Text2SpeechStreamingSession(pipe, **config)
    unstarted.push("Okay")
    del unstarted

    # The scheduler is clean: the next session and generate() give the expected audio.
    audio, results = _run_session(pipe, _split_words(SESSION_TEXT), **config)
    _assert_results_are_consistent(results)
    if os.environ.get("OV_GENAI_QWEN_TTS_STREAM_DECODER", "auto").lower() != "stateless":
        assert np.array_equal(audio, expected)


def test_qwen3_tts_streaming_session_pa_finish_reason(tiny_qwen3_tts_customvoice_ov_path):
    _, results = _run_session(
        _pa_pipe(tiny_qwen3_tts_customvoice_ov_path),
        [SESSION_TEXT],
        speaker="serena",
        **{**SESSION_GENERATION_KWARGS, "max_new_tokens": 6},
    )
    assert results[-1].finish_reason == ov_genai.GenerationFinishReason.LENGTH
    assert all(r.finish_reason == ov_genai.GenerationFinishReason.NONE for r in results[:-1])

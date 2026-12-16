# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pytest

import openvino as ov
import openvino_genai as ov_genai

from test_qwen3_tts_pipeline import (
    LANGUAGE_TEST_TEXTS,
    QWEN3_TTS_BASE_TINY_MODEL_ID,
    QWEN3_TTS_CUSTOMVOICE_TINY_MODEL_ID,
    QWEN3_TTS_VOICEDESIGN_TINY_MODEL_ID,
    _assert_waveform_equal,
    _make_ref_audio,
    _prepare_qwen3_tts_ov_model,
)

MAX_NEW_TOKENS = 16
ENGLISH = LANGUAGE_TEST_TEXTS["English"]
CHINESE = LANGUAGE_TEST_TEXTS["Chinese"]
# Compare the decoding paths at the same precision. Default kernels can round logits differently.
FP32_TALKER_PROPERTIES = {
    "MODEL_PROPERTIES": {"talker_model": {"INFERENCE_PRECISION_HINT": "f32", "KV_CACHE_PRECISION": "f32"}}
}


class TtsCase(NamedTuple):
    model_id: str
    voice_kwargs: dict[str, str]
    needs_ref_audio: bool = False


# Base runs x-vector mode on ref_audio alone and ICL mode when ref_text is added.
CASES = {
    "customvoice": TtsCase(QWEN3_TTS_CUSTOMVOICE_TINY_MODEL_ID, {"speaker": ENGLISH["customvoice_speaker"]}),
    "voicedesign": TtsCase(QWEN3_TTS_VOICEDESIGN_TINY_MODEL_ID, {"instruct": ENGLISH["instruct"]}),
    "base-xvector": TtsCase(QWEN3_TTS_BASE_TINY_MODEL_ID, {}, needs_ref_audio=True),
    "base-icl": TtsCase(QWEN3_TTS_BASE_TINY_MODEL_ID, {"ref_text": ENGLISH["reference_text"]}, needs_ref_audio=True),
}
PipelineFactory = Callable[[str, str], ov_genai.Text2SpeechPipeline]


def _greedy_kwargs(non_streaming_mode: bool = True, max_new_tokens: int = MAX_NEW_TOKENS) -> dict[str, bool | int]:
    return {
        "do_sample": False,
        "subtalker_dosample": False,
        "max_new_tokens": max_new_tokens,
        "non_streaming_mode": non_streaming_mode,
    }


def _request_kwargs(case: str) -> dict[str, str | ov.Tensor]:
    kwargs: dict[str, str | ov.Tensor] = dict(CASES[case].voice_kwargs)
    if CASES[case].needs_ref_audio:
        kwargs["ref_audio"] = ov.Tensor(_make_ref_audio())
    return kwargs


def _speeches(result: ov_genai.Text2SpeechDecodedResults) -> list[np.ndarray]:
    return [np.array(speech.data, dtype=np.float32).reshape(-1) for speech in result.speeches]


@pytest.fixture(scope="module")
def model_dirs() -> dict[str, Path]:
    model_ids = {case.model_id for case in CASES.values()}
    return {model_id: _prepare_qwen3_tts_ov_model(model_id, model_id.replace("/", "_")) for model_id in model_ids}


@pytest.fixture(scope="module")
def pipelines(request: pytest.FixtureRequest, model_dirs: dict[str, Path]) -> PipelineFactory:
    # One pipeline per (model, backend) for the whole module; built lazily so a filtered run builds only what it uses.
    cache: dict[tuple[str, str], ov_genai.Text2SpeechPipeline] = {}
    model_properties = getattr(request, "param", {})

    def get(case: str, backend: str) -> ov_genai.Text2SpeechPipeline:
        model_id = CASES[case].model_id
        if (model_id, backend) not in cache:
            properties = dict(model_properties)
            if backend == "PA":
                properties["ATTENTION_BACKEND"] = backend
            cache[(model_id, backend)] = ov_genai.Text2SpeechPipeline(str(model_dirs[model_id]), "CPU", **properties)
        return cache[(model_id, backend)]

    return get


@pytest.mark.speech_generation
def test_qwen3_tts_pa_rejects_empty_batch(pipelines: PipelineFactory) -> None:
    with pytest.raises(RuntimeError, match="at least one text input"):
        pipelines("customvoice", "PA").generate([], **_request_kwargs("customvoice"), **_greedy_kwargs())


@pytest.mark.speech_generation
@pytest.mark.parametrize("pipelines", [FP32_TALKER_PROPERTIES], indirect=True, ids=["fp32-talker"])
@pytest.mark.parametrize("non_streaming_mode", [True, False], ids=["non-streaming", "streaming"])
@pytest.mark.parametrize("case", list(CASES))
def test_qwen3_tts_pa_matches_sdpa(pipelines: PipelineFactory, case: str, non_streaming_mode: bool):
    kwargs = {**_request_kwargs(case), **_greedy_kwargs(non_streaming_mode)}
    sdpa = _speeches(pipelines(case, "SDPA").generate(ENGLISH["prompt"], **kwargs))
    pa = _speeches(pipelines(case, "PA").generate(ENGLISH["prompt"], **kwargs))

    assert len(sdpa) == len(pa) == 1
    _assert_waveform_equal(sdpa[0], pa[0], f"{case} PA vs SDPA, non_streaming_mode={non_streaming_mode}")


@pytest.mark.speech_generation
@pytest.mark.parametrize("case", ["customvoice", "voicedesign"])
def test_qwen3_tts_pa_batch_matches_serial(pipelines: PipelineFactory, case: str):
    pipe = pipelines(case, "PA")
    kwargs = {**_request_kwargs(case), **_greedy_kwargs()}
    texts = [ENGLISH["prompt"], CHINESE["prompt"]]

    batched = _speeches(pipe.generate(texts, **kwargs))
    serial = [_speeches(pipe.generate([text], **kwargs))[0] for text in texts]

    assert len(batched) == len(texts)
    for index, (expected, actual) in enumerate(zip(serial, batched)):
        _assert_waveform_equal(expected, actual, f"{case} PA batch vs serial, text {index}")


@pytest.mark.speech_generation
@pytest.mark.parametrize("case", ["customvoice", "base-xvector"])
def test_qwen3_tts_pa_length_cap_matches_sdpa(pipelines: PipelineFactory, case: str):
    kwargs = {**_request_kwargs(case), **_greedy_kwargs(max_new_tokens=4)}
    sdpa = _speeches(pipelines(case, "SDPA").generate(ENGLISH["prompt"], **kwargs))
    pa = _speeches(pipelines(case, "PA").generate(ENGLISH["prompt"], **kwargs))

    assert sdpa[0].size > 0
    assert sdpa[0].size == pa[0].size, f"{case}: SDPA has {sdpa[0].size} samples, PA has {pa[0].size}"

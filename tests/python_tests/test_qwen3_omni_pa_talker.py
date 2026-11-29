# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Greedy parity of the Qwen3-Omni talker on continuous batching (ATTENTION_BACKEND="PA") with the stateful talker.

Needs a real Qwen3-Omni export in $QWEN3_OMNI_OV_MODEL, so the tests are marked real_models. Use an f32 export:
with int8 weights the PA and SDPA kernels give slightly different talker hidden states, and the code predictor
picks other codes after a few frames.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import openvino as ov
import pytest

import openvino_genai as ov_genai

QWEN3_OMNI_OV_MODEL_ENV = "QWEN3_OMNI_OV_MODEL"
PROMPT = "Say hello in one short sentence."
THINKER_MAX_NEW_TOKENS = 16
TALKER_MAX_NEW_TOKENS = 12
AUDIO_CHUNK_FRAMES = 4
RNG_SEED = 42
# The stateful and the continuous batching talker pick different default KV cache and inference precisions on CPU,
# which flips greedy codes after a few frames; f32 on both makes them bit-exact.
PARITY_PROPERTIES = {"KV_CACHE_PRECISION": "f32", "INFERENCE_PRECISION_HINT": "f32"}

pytestmark = [pytest.mark.real_models, pytest.mark.vlm]


@pytest.fixture(scope="module")
def model_dir() -> Path:
    raw_path = os.environ.get(QWEN3_OMNI_OV_MODEL_ENV)
    if not raw_path:
        pytest.skip(f"Set ${QWEN3_OMNI_OV_MODEL_ENV} to a Qwen3-Omni OV export to run the PA talker tests")
    path = Path(raw_path)
    if not (path / "openvino_talker_model.xml").exists():
        pytest.skip(f"No Qwen3-Omni export with a talker at {path}")
    return path


@pytest.fixture(scope="module")
def thinker(model_dir: Path) -> ov_genai.VLMPipeline:
    return ov_genai.VLMPipeline(model_dir, "CPU", ATTENTION_BACKEND="PA")


@pytest.fixture(scope="module")
def stateful_omni(model_dir: Path, thinker: ov_genai.VLMPipeline) -> ov_genai.OmniPipeline:
    return ov_genai.OmniPipeline(thinker, ov_genai.Talker(model_dir, "CPU", **PARITY_PROPERTIES))


@pytest.fixture(scope="module")
def pa_omni(model_dir: Path, thinker: ov_genai.VLMPipeline) -> ov_genai.OmniPipeline:
    return ov_genai.OmniPipeline(
        thinker, ov_genai.Talker(model_dir, "CPU", ATTENTION_BACKEND="PA", **PARITY_PROPERTIES)
    )


def text_config(stream_text2speech: bool) -> ov_genai.GenerationConfig:
    config = ov_genai.GenerationConfig()
    config.max_new_tokens = THINKER_MAX_NEW_TOKENS
    config.stream_text2speech = stream_text2speech
    return config


def greedy_talker_config() -> ov_genai.OmniTalkerSpeechConfig:
    config = ov_genai.OmniTalkerSpeechConfig()
    config.return_audio = True
    config.talker_top_k = 1
    # The stateful sampler penalizes a code once per earlier occurrence, continuous batching once per unique code.
    config.talker_repetition_penalty = 1.0
    config.cp_top_k = 1
    config.rng_seed = RNG_SEED
    config.max_new_tokens = TALKER_MAX_NEW_TOKENS
    config.audio_chunk_frames = AUDIO_CHUNK_FRAMES
    return config


def waveform(result: ov_genai.OmniDecodedResults) -> np.ndarray:
    waveforms = result.speech_result.waveforms
    assert len(waveforms) == 1, f"expected one waveform, got {len(waveforms)}"
    return np.array(waveforms[0].data, copy=True).reshape(-1)


@pytest.mark.parametrize("stream_text2speech", [False, True], ids=["finished_thinker", "stream_text2speech"])
def test_pa_talker_matches_stateful_talker(
    stateful_omni: ov_genai.OmniPipeline, pa_omni: ov_genai.OmniPipeline, stream_text2speech: bool
) -> None:
    expected = stateful_omni.generate(
        PROMPT, text_config=text_config(stream_text2speech), talker_speech_config=greedy_talker_config()
    )
    actual = pa_omni.generate(
        PROMPT, text_config=text_config(stream_text2speech), talker_speech_config=greedy_talker_config()
    )

    assert actual.texts == expected.texts
    expected_waveform = waveform(expected)
    assert expected_waveform.size > 0, "the stateful talker produced no audio"
    np.testing.assert_array_equal(waveform(actual), expected_waveform)


@pytest.mark.parametrize("stream_text2speech", [False, True], ids=["finished_thinker", "stream_text2speech"])
def test_speech_streamer_stop_ends_both_talkers_at_same_frame(
    stateful_omni: ov_genai.OmniPipeline, pa_omni: ov_genai.OmniPipeline, stream_text2speech: bool
) -> None:
    def run(pipe: ov_genai.OmniPipeline) -> tuple[list[np.ndarray], np.ndarray]:
        chunks: list[np.ndarray] = []

        def stop_after_first_chunk(chunk: ov.Tensor) -> ov_genai.StreamingStatus:
            chunks.append(np.array(chunk.data, copy=True).reshape(-1))
            return ov_genai.StreamingStatus.STOP

        result = pipe.generate(
            PROMPT,
            text_config=text_config(stream_text2speech),
            talker_speech_config=greedy_talker_config(),
            speech_streamer=stop_after_first_chunk,
        )
        return chunks, waveform(result)

    expected_chunks, expected_waveform = run(stateful_omni)
    actual_chunks, actual_waveform = run(pa_omni)

    assert len(expected_chunks) == 1, "STOP on the first chunk must end the stateful talker"
    assert len(actual_chunks) == 1, "STOP on the first chunk must end the PA talker"
    np.testing.assert_array_equal(actual_chunks[0], expected_chunks[0])
    np.testing.assert_array_equal(actual_waveform, expected_waveform)

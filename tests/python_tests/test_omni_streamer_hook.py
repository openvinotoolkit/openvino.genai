# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""VLMPipeline.generate(..., omni_streamer=...) on the PA backend, which streams through the omni streamer step hook.

Needs a real Qwen3-Omni OV export in $QWEN3_OMNI_OV_MODEL. Use an f32 export: with int8 weights chunked prefill
moves the talker hidden states past the 1e-4 tolerance, even though the tokens stay the same.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import openvino_genai as ov_genai

QWEN3_OMNI_OV_MODEL_ENV = "QWEN3_OMNI_OV_MODEL"
PROMPT = "Name three colors of the rainbow."
MAX_NEW_TOKENS = 16
CHUNKED_MAX_NUM_BATCHED_TOKENS = 4

pytestmark = pytest.mark.real_models


class RecordingOmniStreamer(ov_genai.OmniStreamerBase):
    """Records every step the thinker writes to the talker bridge."""

    def __init__(self, status: ov_genai.StreamingStatus = ov_genai.StreamingStatus.RUNNING) -> None:
        super().__init__()
        self.steps: list[dict[str, Any]] = []
        self.hidden_rows: list[np.ndarray] = []
        self.ended = 0
        self.abandoned = 0
        self._status = status

    def write(self, step: dict[str, Any]) -> ov_genai.StreamingStatus:
        self.steps.append(step)
        self.hidden_rows.extend(np.array(state.data) for state in step.get("hidden_states", []))
        return self._status

    def end(self) -> None:
        self.ended += 1

    def abandon(self) -> None:
        self.abandoned += 1

    @property
    def tokens(self) -> list[int]:
        return [token for step in self.steps for token in step["tokens"]]

    @property
    def num_hidden_rows(self) -> int:
        return len(self.hidden_rows)

    @property
    def prompt_length(self) -> int:
        lengths = {step["prompt_length"] for step in self.steps}
        assert len(lengths) == 1, f"prompt_length changed between writes: {lengths}"
        return lengths.pop()


def make_config(stop_strings: set[str] | None = None) -> ov_genai.GenerationConfig:
    config = ov_genai.GenerationConfig()
    config.max_new_tokens = MAX_NEW_TOKENS
    config.do_sample = False
    if stop_strings:
        config.stop_strings = stop_strings
    return config


@pytest.fixture(scope="module")
def model_path() -> Path:
    raw_path = os.environ.get(QWEN3_OMNI_OV_MODEL_ENV)
    if not raw_path:
        pytest.skip(f"Set ${QWEN3_OMNI_OV_MODEL_ENV} to a Qwen3-Omni OV export")
    path = Path(raw_path).expanduser()
    if not (path / "openvino_language_model.xml").exists():
        pytest.skip(f"No Qwen3-Omni language model at {path}")
    return path


@pytest.fixture(scope="module")
def pipe(model_path: Path) -> ov_genai.VLMPipeline:
    # Prefix-cache hits restore no hidden rows, so the reference would lose prompt rows depending on test order.
    scheduler_config = ov_genai.SchedulerConfig()
    scheduler_config.max_num_batched_tokens = sys.maxsize
    scheduler_config.enable_prefix_caching = False
    return ov_genai.VLMPipeline(model_path, "CPU", ATTENTION_BACKEND="PA", scheduler_config=scheduler_config)


@pytest.fixture(scope="module")
def chunked_pipe(model_path: Path) -> ov_genai.VLMPipeline:
    # A batch smaller than the prompt splits the prefill into several steps.
    scheduler_config = ov_genai.SchedulerConfig()
    scheduler_config.max_num_batched_tokens = CHUNKED_MAX_NUM_BATCHED_TOKENS
    scheduler_config.dynamic_split_fuse = True
    scheduler_config.enable_prefix_caching = False
    return ov_genai.VLMPipeline(model_path, "CPU", ATTENTION_BACKEND="PA", scheduler_config=scheduler_config)


@pytest.fixture(scope="module")
def reference_text(pipe: ov_genai.VLMPipeline) -> str:
    return pipe.generate(PROMPT, generation_config=make_config()).texts[0]


def generated_text(pipe: ov_genai.VLMPipeline, streamer: RecordingOmniStreamer) -> str:
    return pipe.get_tokenizer().decode(streamer.tokens[streamer.prompt_length :], skip_special_tokens=True)


def stream(pipe: ov_genai.VLMPipeline) -> RecordingOmniStreamer:
    streamer = RecordingOmniStreamer()
    pipe.generate(PROMPT, generation_config=make_config(), omni_streamer=streamer)
    return streamer


def test_streams_prompt_and_generated_tokens(pipe: ov_genai.VLMPipeline, reference_text: str) -> None:
    streamer = RecordingOmniStreamer()
    result = pipe.generate(PROMPT, generation_config=make_config(), omni_streamer=streamer)

    assert result.texts[0] == reference_text
    assert streamer.prompt_length > 0
    assert generated_text(pipe, streamer) == reference_text
    # The last generated token is never fed back, so it has no hidden row.
    assert streamer.num_hidden_rows == len(streamer.tokens) - 1
    assert (streamer.ended, streamer.abandoned) == (1, 0)


def test_never_writes_a_stop_string(pipe: ov_genai.VLMPipeline, reference_text: str) -> None:
    words = reference_text.split()
    assert len(words) > 1, f"The reference output is too short to pick a stop string: {reference_text!r}"
    stop_string = words[1]
    streamer = RecordingOmniStreamer()
    result = pipe.generate(PROMPT, generation_config=make_config({stop_string}), omni_streamer=streamer)

    streamed = generated_text(pipe, streamer)
    assert stop_string not in streamed
    assert streamed == result.texts[0]
    assert (streamer.ended, streamer.abandoned) == (1, 0)


def test_cancel_abandons_and_cancels(pipe: ov_genai.VLMPipeline) -> None:
    streamer = RecordingOmniStreamer(ov_genai.StreamingStatus.CANCEL)
    pipe.generate(PROMPT, generation_config=make_config(), omni_streamer=streamer)

    # The first write returns CANCEL, so no later step writes again.
    assert len(streamer.steps) == 1
    assert (streamer.ended, streamer.abandoned) == (0, 1)


def test_chunked_prefill_streams_same_tokens(pipe: ov_genai.VLMPipeline, chunked_pipe: ov_genai.VLMPipeline) -> None:
    expected = stream(pipe)
    streamer = stream(chunked_pipe)

    # Only a precondition: the gtest chunked_prefill_keeps_every_prompt_row proves the prefill was split.
    assert streamer.prompt_length > CHUNKED_MAX_NUM_BATCHED_TOKENS
    assert streamer.tokens == expected.tokens
    assert streamer.num_hidden_rows == len(streamer.tokens) - 1
    for got, want in zip(streamer.hidden_rows, expected.hidden_rows, strict=True):
        np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-5)
    assert (streamer.ended, streamer.abandoned) == (1, 0)


def test_repeated_streaming_calls_reuse_hook(pipe: ov_genai.VLMPipeline) -> None:
    first, second = stream(pipe), stream(pipe)

    assert second.tokens == first.tokens
    for streamer in (first, second):
        assert streamer.num_hidden_rows == len(streamer.tokens) - 1
        assert (streamer.ended, streamer.abandoned) == (1, 0)


def test_plain_generate_after_streaming_matches_reference(pipe: ov_genai.VLMPipeline, reference_text: str) -> None:
    streamer = stream(pipe)
    result = pipe.generate(PROMPT, generation_config=make_config())

    assert generated_text(pipe, streamer) == reference_text
    assert result.texts[0] == reference_text
    # Rows reach the result only with return_omni_outputs; the gtest plain_generate_after_streaming_exports_nothing
    # covers export leaks.
    assert not any(result.intermediate_hidden_states), "plain generate must not return hidden states"

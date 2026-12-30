# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from whowhatbench.speech_generation_evaluator import KOKORO_SAMPLE_RATE, KokoroModelWrapper


def _kokoro_wrapper(parts):
    # Skip __init__, it loads the real Kokoro model.
    wrapper = KokoroModelWrapper.__new__(KokoroModelWrapper)
    wrapper._ov_model = None
    wrapper._lang_code = "a"
    wrapper._pipeline = lambda prompt, voice: (SimpleNamespace(audio=torch.tensor(part)) for part in parts)
    return wrapper


@pytest.mark.parametrize(
    ("parts", "expected"),
    [
        ([[1.0, 2.0]], [1.0, 2.0]),
        ([[1.0, 2.0], [3.0], [4.0, 5.0, 6.0]], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
    ],
    ids=["one_part", "several_parts"],
)
def test_kokoro_hf_reference_joins_all_parts(parts, expected):
    result = _kokoro_wrapper(parts).generate("prompt")

    np.testing.assert_array_equal(result.speeches[0].data, expected)
    assert result.output_sample_rate == KOKORO_SAMPLE_RATE


def test_kokoro_hf_reference_without_audio_raises():
    with pytest.raises(ValueError, match="no audio output"):
        _kokoro_wrapper([]).generate("")

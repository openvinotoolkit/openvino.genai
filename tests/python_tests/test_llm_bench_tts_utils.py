# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools" / "llm_bench"))

from llm_bench_utils.tts_utils import normalize_kokoro_lang_code  # noqa: E402


@pytest.mark.parametrize(
    ("language", "expected"),
    [
        ("en-us", "a"),
        ("en-gb", "b"),
        ("es", "e"),
        ("fr-fr", "f"),
        ("hi", "h"),
        ("it", "i"),
        ("pt-br", "p"),
        ("ja", "j"),
        ("zh", "z"),
        ("A", "a"),
    ],
)
def test_normalize_kokoro_lang_code(language, expected):
    assert normalize_kokoro_lang_code(language) == expected


@pytest.mark.parametrize("language", ["x", "q", "1"])
def test_reject_unsupported_single_character_kokoro_lang_code(language):
    with pytest.raises(ValueError, match="Unsupported Kokoro language"):
        normalize_kokoro_lang_code(language)
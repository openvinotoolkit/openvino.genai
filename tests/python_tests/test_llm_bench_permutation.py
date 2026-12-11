# -*- coding: utf-8 -*-
# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#
# Tests for the single-token prompt permutation guard in run_text_generation_genai.
# GitHub: openvinotoolkit/openvino.genai#5063

import importlib.abc
import importlib.machinery
import pathlib
import sys
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import openvino as ov
from openvino_genai import TokenizedInputs

_LLM_BENCH_DIR = str(pathlib.Path(__file__).parents[2] / "tools" / "llm_bench")
if _LLM_BENCH_DIR not in sys.path:
    sys.path.insert(0, _LLM_BENCH_DIR)


class _StubLoader(importlib.abc.Loader):
    def create_module(self, spec):
        stub = MagicMock()
        stub.__spec__ = spec
        stub.__path__ = []
        return stub

    def exec_module(self, module):
        pass


class _MissingOptionalFinder(importlib.abc.MetaPathFinder):
    """Fallback finder that stubs missing optional llm_bench dependencies at import time."""

    def __init__(self, prefixes: tuple[str, ...]):
        self._prefixes = prefixes
        self._loader = _StubLoader()

    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in self._prefixes:
            return importlib.machinery.ModuleSpec(fullname, self._loader, is_package=True)
        return None


def _import_text_generation():
    """Import task.text_generation without requiring heavy optional llm_bench packages."""
    optional_prefixes = (
        "librosa",
        "cv2",
        "diffusers",
        "soundfile",
        "scipy",
        "optimum",
        "matplotlib",
        "psutil",
        "PIL",
    )
    finder = _MissingOptionalFinder(optional_prefixes)
    sys.meta_path.append(finder)
    try:
        import task.text_generation as tg
    finally:
        sys.meta_path.remove(finder)
    return tg


tg = _import_text_generation()


def _make_tokenizer(bos_id: int, eos_id: int = 2) -> MagicMock:
    tok = MagicMock()
    tok.get_bos_token_id.return_value = bos_id
    tok.get_eos_token_id.return_value = eos_id
    return tok


def _make_input_data(token_sequence: list[int]) -> TokenizedInputs:
    input_ids = ov.Tensor(np.array([token_sequence], dtype=np.int64))
    attention_mask = ov.Tensor(np.ones((1, len(token_sequence)), dtype=np.int64))
    return TokenizedInputs(input_ids=input_ids, attention_mask=attention_mask)


class TestPromptPermutationGuard(unittest.TestCase):
    """Unit tests for _permute_input_data in tools/llm_bench/task/text_generation.py."""

    def test_single_token_bos_tokenizer_no_crash(self):
        """Single-token prompt with BOS tokenizer must skip permutation and warn."""
        tokenizer = _make_tokenizer(bos_id=42, eos_id=2)
        input_data = _make_input_data([42])

        with patch.object(tg.log, "warning") as mock_warning:
            result = tg._permute_input_data(input_data, tokenizer, num=0)

        self.assertEqual(result.input_ids.data[0, 0], 42)
        mock_warning.assert_called_once()

    def test_two_token_bos_tokenizer_modifies_index_1(self):
        """Two-token prompt with BOS tokenizer must overwrite index 1 with num + 1."""
        tokenizer = _make_tokenizer(bos_id=1, eos_id=2)
        input_data = _make_input_data([1, 99])

        with patch.object(tg.log, "warning") as mock_warning:
            result = tg._permute_input_data(input_data, tokenizer, num=0)

        self.assertEqual(result.input_ids.data[0, 0], 1)
        self.assertEqual(result.input_ids.data[0, 1], 1)
        mock_warning.assert_not_called()

    def test_single_token_no_bos_tokenizer_modifies_index_0(self):
        """Prompt with bos_token_id == -1 must overwrite index 0 with num + 1."""
        tokenizer = _make_tokenizer(bos_id=-1, eos_id=2)
        input_data = _make_input_data([99])

        with patch.object(tg.log, "warning") as mock_warning:
            result = tg._permute_input_data(input_data, tokenizer, num=5)

        self.assertEqual(result.input_ids.data[0, 0], 6)
        mock_warning.assert_not_called()

    def test_two_token_eos_collision_uses_num_plus_3(self):
        """When eos_token_id == num + 1, BOS permutation must use num + 3 at index 1."""
        tokenizer = _make_tokenizer(bos_id=1, eos_id=2)
        input_data = _make_input_data([1, 99])

        with patch.object(tg.log, "warning") as mock_warning:
            result = tg._permute_input_data(input_data, tokenizer, num=1)

        self.assertEqual(result.input_ids.data[0, 1], 4)
        mock_warning.assert_not_called()


if __name__ == "__main__":
    unittest.main()

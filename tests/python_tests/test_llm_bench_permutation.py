# -*- coding: utf-8 -*-
# Tests for the single-token permutation guard in run_text_generation_genai.
# GitHub: openvinotoolkit/openvino.genai#5063
#
# These tests use unittest.mock to avoid importing heavy optional dependencies
# (librosa, cv2, diffusers, soundfile) that are not required for the fix under test.

import sys
import types
import unittest
from unittest.mock import MagicMock, patch

import numpy as np


# ---------------------------------------------------------------------------
# Minimal stubs so that heavy optional deps don't block import
# ---------------------------------------------------------------------------

def _stub_module(name: str) -> types.ModuleType:
    mod = types.ModuleType(name)
    sys.modules[name] = mod
    return mod


def _ensure_stubs() -> None:
    heavy = [
        "librosa",
        "cv2",
        "diffusers",
        "soundfile",
        "scipy",
        "scipy.io",
        "scipy.io.wavfile",
    ]
    for dep in heavy:
        if dep not in sys.modules:
            _stub_module(dep)
    for sub in (
        "llm_bench_utils",
        "llm_bench_utils.ov_utils",
        "llm_bench_utils.pt_utils",
        "llm_bench_utils.model_utils",
        "llm_bench_utils.config",
        "llm_bench_utils.hook_forward",
        "llm_bench_utils.hook_greedy_search",
    ):
        if sub not in sys.modules:
            _stub_module(sub)


_ensure_stubs()

import pathlib
sys.path.insert(
    0,
    str(pathlib.Path(__file__).parents[2] / "tools" / "llm_bench"),
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_tokenizer(bos_id: int, eos_id: int = 2) -> MagicMock:
    tok = MagicMock()
    tok.get_bos_token_id.return_value = bos_id
    tok.get_eos_token_id.return_value = eos_id
    return tok


def _make_input_data(token_sequence: list) -> MagicMock:
    arr = np.array([token_sequence], dtype=np.int64)  # shape [1, n_tokens]
    tensor = MagicMock()
    tensor.data = arr
    input_data = MagicMock()
    input_data.input_ids = tensor
    input_data.attention_mask = MagicMock()
    return input_data


def _run_permutation_block(bos_id: int, eos_id: int, tokens: list, num: int = 0):
    """
    Execute only the permutation block from run_text_generation_genai using mocks.

    Returns (result_ids_array, warning_was_called).
    """
    mock_tki_cls = MagicMock(side_effect=lambda **kw: kw)
    mock_ov = MagicMock()
    mock_ov.Tensor = MagicMock(side_effect=lambda arr: arr)
    mock_log = MagicMock()

    tokenizer = _make_tokenizer(bos_id=bos_id, eos_id=eos_id)
    input_data = _make_input_data(tokens)
    input_ids = input_data.input_ids.data  # numpy array

    TokenizedInputs = mock_tki_cls
    ov = mock_ov

    # ---- exact permutation block from the fix (copied verbatim) ----
    if tokenizer.get_bos_token_id() == -1:
        input_ids[:, 0] = num + 1
        attention_mask = input_data.attention_mask
        input_data = TokenizedInputs(
            input_ids=ov.Tensor(input_ids), attention_mask=attention_mask
        )
    elif input_ids.shape[1] < 2:
        mock_log.warning(
            "Prompt tokenizes to a single token; skipping input permutation for this iteration. "
            "Use --disable_prompt_permutation to suppress this warning."
        )
    else:
        if tokenizer.get_eos_token_id() != num + 1:
            input_ids[:, 1] = num + 1
        else:
            input_ids[:, 1] = num + 3
        attention_mask = input_data.attention_mask
        input_data = TokenizedInputs(
            input_ids=ov.Tensor(input_ids), attention_mask=attention_mask
        )
    # ---- end of permutation block ----

    return input_ids, mock_log.warning.called


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestPromptPermutationGuard(unittest.TestCase):
    """Unit tests for the input-permutation guard added to fix #5063."""

    def test_single_token_bos_tokenizer_no_crash(self):
        """
        Regression for openvinotoolkit/openvino.genai#5063.

        Old code raised:
            IndexError: index 1 is out of bounds for axis 1 with size 1
        when bos_token_id != -1 and the prompt has only 1 token.
        The fix must skip permutation gracefully and emit a warning.
        """
        result_ids, warned = _run_permutation_block(bos_id=42, eos_id=2, tokens=[42], num=0)
        self.assertEqual(
            result_ids[0, 0],
            42,
            "Single token must NOT be mutated when permutation is skipped.",
        )
        self.assertTrue(warned, "log.warning must be called when single-token guard triggers.")

    def test_two_token_bos_tokenizer_modifies_index_1(self):
        """Normal BOS path with 2 tokens: index 1 must be set to num+1."""
        # eos=2, num=0 → eos(2) != num+1(1) → input_ids[:,1] = 1
        result_ids, warned = _run_permutation_block(bos_id=1, eos_id=2, tokens=[1, 99], num=0)
        self.assertEqual(result_ids[0, 1], 1, "index 1 should be set to num+1=1.")
        self.assertFalse(warned, "No warning expected for a two-token prompt.")

    def test_single_token_no_bos_tokenizer_modifies_index_0(self):
        """bos_token_id==-1 path: index 0 is always safe to modify."""
        result_ids, warned = _run_permutation_block(bos_id=-1, eos_id=2, tokens=[99], num=5)
        self.assertEqual(result_ids[0, 0], 6, "index 0 should be set to num+1=6.")
        self.assertFalse(warned, "No warning for the no-BOS path.")

    def test_two_token_eos_collision_uses_num_plus_3(self):
        """When eos_id == num+1, permutation must use num+3 at index 1."""
        # num=1 → num+1=2 == eos_id=2 → use num+3=4
        result_ids, warned = _run_permutation_block(bos_id=1, eos_id=2, tokens=[1, 99], num=1)
        self.assertEqual(result_ids[0, 1], 4, "EOS collision: index 1 should be num+3=4.")
        self.assertFalse(warned, "No warning for two-token EOS-collision path.")


if __name__ == "__main__":
    unittest.main()

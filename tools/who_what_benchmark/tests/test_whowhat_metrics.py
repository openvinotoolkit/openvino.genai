# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import warnings

import pandas as pd
import pytest
import torch
from whowhatbench.whowhat_metrics import evaluate_divergency

_VOCAB = {"zero": 0, "Yes": 9454, "No": 2753, "The": 10, "cat": 11, "sat": 12, "on": 13, "a": 14, "mat": 15}


class _WordTokenizer:
    """Maps each whitespace-separated word to a fixed id; encode() returns a (1, N) tensor like HF tokenizers."""

    def encode(self, text, add_special_tokens=True, return_tensors=None):
        return torch.tensor([[_VOCAB[w] for w in text.split()]], dtype=torch.long)


class _BosWordTokenizer(_WordTokenizer):
    """Like _WordTokenizer, but prepends a BOS token when add_special_tokens=True, as Llama-style tokenizers do."""

    BOS = 1

    def encode(self, text, add_special_tokens=True, return_tensors=None):
        ids = super().encode(text, return_tensors=return_tensors)
        if add_special_tokens:
            ids = torch.cat([torch.tensor([[self.BOS]], dtype=torch.long), ids], dim=1)
        return ids


def _divergency(gold, prediction, tokenizer=None):
    return evaluate_divergency(
        tokenizer or _WordTokenizer(), pd.DataFrame({"answers": [gold]}), pd.DataFrame({"answers": [prediction]})
    )


@pytest.mark.parametrize(
    "gold, prediction, expected_sdt",
    [
        ("Yes", "", 1),  # one-token reference, empty prediction
        ("", "Yes", 1),  # empty reference, one-token prediction
        ("Yes", "No", 1),
        ("Yes", "Yes", 0),
    ],
)
def test_divergency_handles_single_token_answers(gold, prediction, expected_sdt):
    _, per_question = _divergency(gold, prediction)
    assert list(per_question["SDT"]) == [expected_sdt]


def test_divergency_does_not_treat_token_id_zero_as_empty():
    # A single token with id 0 is a real answer, so it matches itself instead of counting as empty.
    _, per_question = _divergency("zero", "zero")
    assert list(per_question["FDT"]) == [1]
    assert list(per_question["SDT"]) == [0]


@pytest.mark.parametrize(
    "gold, prediction, expected_fdt, expected_sdt, expected_fdt_norm, expected_sdt_norm, expected_metric",
    [
        (
            ["Yes Yes Yes Yes", "No No"],
            ["Yes Yes Yes Yes", "Yes Yes"],
            [4, 0],
            [0, 2],
            [1.0, 0.0],
            [0.0, 1.0],
            {"FDT": 2.0, "SDT": 1.0, "FDT norm": 0.5, "SDT norm": 0.5},
        ),
        (
            [""],
            [""],
            [0],
            [0],
            [1.0],
            [0.0],
            {"FDT": 0.0, "SDT": 0.0, "FDT norm": 1.0, "SDT norm": 0.0},
        ),
        (
            [""],
            ["Yes"],
            [0],
            [1],
            [0.0],
            [1.0],
            {"FDT": 0.0, "SDT": 1.0, "FDT norm": 0.0, "SDT norm": 1.0},
        ),
        (
            ["", "Yes"],
            ["", "Yes"],
            [0, 1],
            [0, 0],
            [1.0, 1.0],
            [0.0, 0.0],
            {"FDT": 0.5, "SDT": 0.0, "FDT norm": 1.0, "SDT norm": 0.0},
        ),
    ],
)
def test_fdt_norm_metrics(
    gold,
    prediction,
    expected_fdt,
    expected_sdt,
    expected_fdt_norm,
    expected_sdt_norm,
    expected_metric,
):
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        metric, per_question = evaluate_divergency(
            _WordTokenizer(),
            pd.DataFrame({"answers": gold}),
            pd.DataFrame({"answers": prediction}),
        )
    assert list(per_question["FDT"]) == expected_fdt
    assert list(per_question["SDT"]) == expected_sdt
    assert list(per_question["FDT norm"]) == pytest.approx(expected_fdt_norm)
    assert list(per_question["SDT norm"]) == pytest.approx(expected_sdt_norm)
    assert metric["FDT"] == pytest.approx(expected_metric["FDT"])
    assert metric["SDT"] == pytest.approx(expected_metric["SDT"])
    assert metric["FDT norm"] == pytest.approx(expected_metric["FDT norm"])
    assert metric["SDT norm"] == pytest.approx(expected_metric["SDT norm"])


@pytest.mark.parametrize(
    "gold, prediction, expected_fdt, expected_sdt, expected_sdt_norm",
    [
        ("Yes No", "", 0, 2, 1),  # empty prediction is fully wrong, not a perfect match on BOS
        ("Yes No", "No Yes", 0, 1, 0.5),  # first token differs, so FDT is 0
        ("Yes No", "Yes No", 2, 0, 0),
    ],
)
def test_divergency_ignores_special_tokens(gold, prediction, expected_fdt, expected_sdt, expected_sdt_norm):
    _, per_question = _divergency(gold, prediction, tokenizer=_BosWordTokenizer())
    assert list(per_question["FDT"]) == [expected_fdt]
    assert list(per_question["SDT"]) == [expected_sdt]
    assert list(per_question["SDT norm"]) == [expected_sdt_norm]


@pytest.mark.parametrize(
    "gold, prediction, expected_sdt",
    [
        ("The cat sat on a mat", "The cat", 4),  # truncated answer, 4 tokens missing
        ("The cat sat on a mat", "", 6),  # empty answer, all tokens missing
        ("The cat sat on a mat", "The cat sat on a mat", 0),  # identical answer
        ("The cat sat on a mat", "The cat sat on a mat Yes", 1),  # one extra token
    ],
)
def test_divergency_sdt_counts_missing_tokens(gold, prediction, expected_sdt):
    _, per_question = _divergency(gold, prediction)
    assert list(per_question["SDT"]) == [expected_sdt]


@pytest.mark.parametrize(
    "gold, prediction, expected_fdt",
    [
        ("The cat sat Yes The cat sat on a mat", "The cat sat on a mat", 3),  # the longest match is not the prefix
        ("The cat sat on", "The cat cat sat on", 2),  # the longest match takes a part of the prefix
        ("The cat sat on a mat", "The cat", 2),  # truncated answer
        ("The cat sat", "No cat sat", 0),  # first token differs
    ],
)
def test_divergency_fdt_is_common_prefix_length(gold, prediction, expected_fdt):
    _, per_question = _divergency(gold, prediction)
    assert list(per_question["FDT"]) == [expected_fdt]

# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import pandas as pd
import pytest
import torch
from whowhatbench.whowhat_metrics import evaluate_divergency

_VOCAB = {"zero": 0, "Yes": 9454, "No": 2753}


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


def test_fdt_norm_per_row_uses_that_rows_length_and_keeps_the_aggregate():
    # Per row the shares are 4/4 and 0/2. The aggregate stays sum(FDT) / sum(reference length) = 4/6.
    # 2/3 is that aggregate, not the second row.
    metric, per_question = evaluate_divergency(
        _WordTokenizer(),
        pd.DataFrame({"answers": ["Yes Yes Yes Yes", "No No"]}),
        pd.DataFrame({"answers": ["Yes Yes Yes Yes", "Yes Yes"]}),
    )
    assert list(per_question["FDT"]) == [4, 0]
    assert list(per_question["FDT norm"]) == pytest.approx([1.0, 0.0])
    assert metric["FDT norm"] == pytest.approx(2 / 3)


def test_fdt_norm_empty_reference_does_not_warn():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        both_metric, both_empty = evaluate_divergency(
            _WordTokenizer(),
            pd.DataFrame({"answers": [""]}),
            pd.DataFrame({"answers": [""]}),
        )
        gold_metric, gold_empty = evaluate_divergency(
            _WordTokenizer(),
            pd.DataFrame({"answers": [""]}),
            pd.DataFrame({"answers": ["Yes"]}),
        )
        mixed_metric, _ = evaluate_divergency(
            _WordTokenizer(),
            pd.DataFrame({"answers": ["", "Yes"]}),
            pd.DataFrame({"answers": ["", "Yes"]}),
        )
    assert list(both_empty["FDT norm"]) == pytest.approx([1.0])
    assert both_metric["FDT norm"] == pytest.approx(1.0)
    assert list(gold_empty["FDT norm"]) == pytest.approx([0.0])
    assert gold_metric["FDT norm"] == pytest.approx(0.0)
    # An empty pair does not change a real full match: sum(FDT) / sum(reference length) = 1/1.
    assert mixed_metric["FDT norm"] == pytest.approx(1.0)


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


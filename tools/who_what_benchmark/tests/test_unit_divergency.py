# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import pandas as pd
import pytest
import torch
from whowhatbench.whowhat_metrics import evaluate_divergency

_VOCAB = {"zero": 0, "Yes": 9454, "No": 2753}
_BOS_ID = 1


class _WordTokenizer:
    """Maps each whitespace-separated word to a fixed id; encode() returns a (1, N) tensor like HF tokenizers.

    With add_bos=True it prepends a BOS id unless add_special_tokens=False, like Llama-style tokenizers.
    """

    def __init__(self, add_bos=False):
        self.add_bos = add_bos

    def encode(self, text, add_special_tokens=True, return_tensors=None):
        ids = [_VOCAB[w] for w in text.split()]
        if self.add_bos and add_special_tokens:
            ids = [_BOS_ID, *ids]
        return torch.tensor([ids], dtype=torch.long)


def _divergency(gold, prediction, add_bos=False):
    return evaluate_divergency(
        _WordTokenizer(add_bos), pd.DataFrame({"answers": [gold]}), pd.DataFrame({"answers": [prediction]})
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
    "gold, prediction, expected_fdt, expected_sdt",
    [
        ("Yes No", "No No", 0, 1),  # the very first answer token differs
        ("Yes No", "", 0, 2),  # empty prediction
        ("", "", 0, 0),
    ],
)
def test_divergency_ignores_special_tokens(gold, prediction, expected_fdt, expected_sdt):
    # A BOS token added by the tokenizer is not part of the answer and must not count as a matching token.
    _, per_question = _divergency(gold, prediction, add_bos=True)
    assert list(per_question["FDT"]) == [expected_fdt]
    assert list(per_question["SDT"]) == [expected_sdt]

# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import torch
import pytest
import warnings

import numpy as np
import pandas as pd

from whowhatbench.whowhat_metrics import RerankingSimilarity, evaluate_divergency


class _WordTokenizer:
    VOCAB = {"zero": 0, "Yes": 9454, "No": 2753, "The": 10, "cat": 11, "sat": 12, "on": 13, "a": 14, "mat": 15}
    """Maps each whitespace-separated word to a fixed id; encode() returns a (1, N) tensor like HF tokenizers."""

    def encode(self, text, add_special_tokens=True, return_tensors=None):
        return torch.tensor([[self.VOCAB[w] for w in text.split()]], dtype=torch.long)


class _BosWordTokenizer(_WordTokenizer):
    """Like _WordTokenizer, but prepends a BOS token when add_special_tokens=True, as Llama-style tokenizers do."""

    BOS = 1

    def encode(self, text, add_special_tokens=True, return_tensors=None):
        ids = super().encode(text, return_tensors=return_tensors)
        if add_special_tokens:
            ids = torch.cat([torch.tensor([[self.BOS]], dtype=torch.long), ids], dim=1)
        return ids


@pytest.mark.parametrize(
    "tokenizer, gold, prediction, expected_fdt, expected_sdt, expected_fdt_norm, expected_sdt_norm",
    [
        # single-token reference (squeeze() returns an int), empty prediction:
        # SDT is the reference length, both norms are the worst values
        (_WordTokenizer(), ["Yes"], [""], [0], [1], [0.0], [1.0]),
        # empty reference: SDT counts the prediction tokens, FDT norm is 0 without dividing by zero length
        (_WordTokenizer(), [""], ["Yes"], [0], [1], [0.0], [1.0]),
        # different single tokens (squeeze() returns an int): divergence at position 0, one token to correct
        (_WordTokenizer(), ["Yes"], ["No"], [0], [1], [0.0], [1.0]),
        # identical single tokens (squeeze() returns an int): FDT is the full length, nothing to correct
        (_WordTokenizer(), ["Yes"], ["Yes"], [1], [0], [1.0], [0.0]),
        # token id 0 is a real answer, so it matches itself instead of counting as empty
        (_WordTokenizer(), ["zero"], ["zero"], [1], [0], [1.0], [0.0]),
        # aggregated metrics are averages over answers:
        # identical answer (FDT 4, SDT 0) and fully different one (FDT 0, SDT 2)
        (
            _WordTokenizer(),
            ["Yes Yes Yes Yes", "No No"],
            ["Yes Yes Yes Yes", "Yes Yes"],
            [4, 0],
            [0, 2],
            [1.0, 0.0],
            [0.0, 1.0],
        ),
        # both answers empty: nothing diverged, FDT norm is 1 without dividing by the zero reference length
        (_WordTokenizer(), [""], [""], [0], [0], [1.0], [0.0]),
        # truncated prediction: FDT stops after 2 matched tokens, SDT counts 4 missing tokens of 6
        (_WordTokenizer(), ["The cat sat on a mat"], ["The cat"], [2], [4], [2 / 6], [4 / 6]),
        # extra token at the end: the whole reference matches (FDT norm 1),
        # SDT norm is divided by the longer prediction length 7
        (_WordTokenizer(), ["The cat sat on a mat"], ["The cat sat on a mat Yes"], [6], [1], [1.0], [1 / 7]),
        # tokenizer adding BOS: BOS isn't counted in FDT or SDT,
        # so an empty prediction doesn't match on BOS and SDT is the reference length 2
        (_BosWordTokenizer(), ["Yes No"], [""], [0], [2], [0.0], [1.0]),
        # tokenizer adding BOS: BOS isn't counted in FDT or SDT,
        # so differing first tokens give FDT 0 and not 1 for a shared BOS; 1 of 2 tokens matches
        (_BosWordTokenizer(), ["Yes No"], ["No Yes"], [0], [1], [0.0], [0.5]),
        # tokenizer adding BOS: BOS isn't counted in FDT or SDT,
        # so identical answers give FDT equal to the answer length 2 and SDT 0
        (_BosWordTokenizer(), ["Yes No"], ["Yes No"], [2], [0], [1.0], [0.0]),
    ],
)
def test_divergency(
    tokenizer,
    gold,
    prediction,
    expected_fdt,
    expected_sdt,
    expected_fdt_norm,
    expected_sdt_norm,
):
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        metric, per_question = evaluate_divergency(
            tokenizer,
            pd.DataFrame({"answers": gold}),
            pd.DataFrame({"answers": prediction}),
        )
    assert list(per_question["FDT"]) == expected_fdt
    assert list(per_question["SDT"]) == expected_sdt
    assert list(per_question["FDT norm"]) == pytest.approx(expected_fdt_norm)
    assert list(per_question["SDT norm"]) == pytest.approx(expected_sdt_norm)
    assert metric["FDT"] == pytest.approx(np.mean(expected_fdt))
    assert metric["SDT"] == pytest.approx(np.mean(expected_sdt))
    assert metric["FDT norm"] == pytest.approx(np.mean(expected_fdt_norm))
    assert metric["SDT norm"] == pytest.approx(np.mean(expected_sdt_norm))


def _reranking_create_scores_file(path, rows):
    # rows of [document index, score], like the files saved by RerankingEvaluator
    with open(path, "wb") as f:
        np.save(f, np.array(rows, dtype=np.float32))
    return str(path)


def _reranking_evaluate(tmp_path, gold_rows, prediction_rows):
    gold = pd.DataFrame({"top_n_scores_path": [_reranking_create_scores_file(tmp_path / "gold.npy", gold_rows)]})
    prediction = pd.DataFrame(
        {"top_n_scores_path": [_reranking_create_scores_file(tmp_path / "prediction.npy", prediction_rows)]}
    )
    return RerankingSimilarity().evaluate(gold, prediction)


@pytest.mark.parametrize(
    "prediction_rows, expected_diff, expected_similarity",
    [
        ([[0, 0.9], [1, 0.5], [2, 0.1]], [[0.0, 0.0, 0.0]], 1.0),
        # document 2 is not in the prediction's ranking, so it gets the max difference of 1
        ([[0, 0.9], [1, 0.5]], [[0.0, 0.0, 1.0]], 0.5),
    ],
    ids=["same_ranking", "document_missing_from_prediction"],
)
def test_reranking_similarity(tmp_path, prediction_rows, expected_diff, expected_similarity):
    metric, per_query = _reranking_evaluate(tmp_path, [[0, 0.9], [1, 0.5], [2, 0.1]], prediction_rows)

    assert per_query["per_text_scores_diff"] == expected_diff
    assert metric["similarity"] == pytest.approx(expected_similarity)

# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import pandas as pd
import numpy as np
import pytest
import torch
from whowhatbench.artifacts_manager import Metrics
from whowhatbench.visualtext_evaluator import VisualTextEvaluator
from whowhatbench.whowhat_metrics import KLDivergency, evaluate_divergency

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


def _kld_data(tmp_path, name, logits, tokens):
    logits_path = tmp_path / f"{name}_logits.npy"
    tokens_path = tmp_path / f"{name}_tokens.npy"
    np.save(logits_path, np.asarray(logits, dtype=np.float32))
    np.save(tokens_path, np.asarray(tokens, dtype=np.int64))
    return pd.DataFrame({"logits_path": [str(logits_path)], "prompt_input_ids_path": [str(tokens_path)]})


def test_kld_matches_reference_direction_and_identical_distributions(tmp_path):
    reference = _kld_data(tmp_path, "reference", [[2.0, 0.0]], [[1, 2]])
    target = _kld_data(tmp_path, "target", [[1.0, 1.0]], [[1, 2]])
    result, _ = KLDivergency().evaluate(reference, target)
    probabilities = np.exp([2.0, 0.0]) / np.exp([2.0, 0.0]).sum()
    uniform = np.full(2, 0.5)
    expected = np.sum(probabilities * np.log(probabilities / uniform))
    assert result["kl_divergency"] == pytest.approx(expected, abs=1e-7)
    assert KLDivergency().evaluate(reference, reference)[0]["kl_divergency"] == 0


@pytest.mark.parametrize("case", ["count", "empty", "tokens", "shape", "nan"])
def test_kld_rejects_invalid_artifacts(tmp_path, case):
    reference = _kld_data(tmp_path, "reference", [[2.0, 0.0]], [[1, 2]])
    target = _kld_data(tmp_path, "target", [[0.0, 2.0]], [[1, 2]])
    if case == "count":
        target = pd.concat([target, target])
    elif case == "empty":
        reference = reference.iloc[:0]
        target = target.iloc[:0]
    elif case == "tokens":
        np.save(target.iloc[0]["prompt_input_ids_path"], np.array([[2, 1]]))
    elif case == "shape":
        np.save(target.iloc[0]["logits_path"], np.array([[0.0]]))
    elif case == "nan":
        np.save(target.iloc[0]["logits_path"], np.array([[np.nan, 0.0]]))
    with pytest.raises(ValueError):
        KLDivergency().evaluate(reference, target)


@pytest.mark.parametrize("limit,expected_count", [(1, 1), (None, 5), (10, 5)])
def test_visual_kld_reference_respects_sample_limit(tmp_path, monkeypatch, limit, expected_count):
    reference = pd.concat([
        _kld_data(tmp_path, f"reference_{index}", [[2.0, 0.0]], [[1, 2]])
        for index in range(5)
    ], ignore_index=True)
    reference["prompts"] = [f"prompt {index}" for index in range(5)]
    reference_path = tmp_path / "reference.csv"
    reference.to_csv(reference_path, index=False)
    evaluator = VisualTextEvaluator(
        gt_data=str(reference_path), num_samples=limit, task_type="visual-text-only",
        metrics_list=[Metrics.KL_DIVERGENCY.value],
    )

    def generate(model, gen_answer_fn, generation_config, reference_token_ids_path, output_dir):
        assert reference_token_ids_path == reference["prompt_input_ids_path"].tolist()[:expected_count]
        return reference.iloc[:expected_count].copy()

    monkeypatch.setattr(evaluator, "_generate_data", generate)
    per_prompt, metrics = evaluator.score(object())
    assert len(per_prompt) == expected_count
    assert metrics["kl_divergency"].iloc[0] == 0


def test_visual_kld_worst_examples_are_ordered_descending(tmp_path):
    reference = pd.concat([
        _kld_data(tmp_path, f"reference_{index}", [[2.0, 0.0]], [[1, 2]])
        for index in range(3)
    ], ignore_index=True)
    reference["prompts"] = ["prompt 1", "prompt 2", "prompt 3"]
    reference_path = tmp_path / "reference.csv"
    reference.to_csv(reference_path, index=False)

    evaluator = VisualTextEvaluator(
        gt_data=str(reference_path),
        task_type="visual-text-only",
        metrics_list=[Metrics.KL_DIVERGENCY.value],
    )
    evaluator.last_cmp = pd.DataFrame({
        "prompt": ["a", "b", "c"],
        "kl_divergency": [0.1, 0.9, 0.5],
    })

    assert [row["kl_divergency"] for row in evaluator.worst_examples(top_k=3, metric="kl_divergency")] == [0.9, 0.5, 0.1]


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

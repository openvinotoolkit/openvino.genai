# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as pd
import pytest
from whowhatbench.artifacts_manager import Metrics
from whowhatbench.visualtext_evaluator import VisualTextEvaluator
from whowhatbench.whowhat_metrics import KLDivergency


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
    reference = pd.concat(
        [_kld_data(tmp_path, f"reference_{index}", [[2.0, 0.0]], [[1, 2]]) for index in range(5)], ignore_index=True
    )
    reference["prompts"] = [f"prompt {index}" for index in range(5)]
    reference_path = tmp_path / "reference.csv"
    reference.to_csv(reference_path, index=False)
    evaluator = VisualTextEvaluator(
        gt_data=str(reference_path),
        num_samples=limit,
        task_type="visual-text-only",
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
    reference = pd.concat(
        [_kld_data(tmp_path, f"reference_{index}", [[2.0, 0.0]], [[1, 2]]) for index in range(3)], ignore_index=True
    )
    reference["prompts"] = ["prompt 1", "prompt 2", "prompt 3"]
    reference_path = tmp_path / "reference.csv"
    reference.to_csv(reference_path, index=False)

    evaluator = VisualTextEvaluator(
        gt_data=str(reference_path),
        task_type="visual-text-only",
        metrics_list=[Metrics.KL_DIVERGENCY.value],
    )
    evaluator.last_cmp = pd.DataFrame(
        {
            "prompt": ["a", "b", "c"],
            "kl_divergency": [0.1, 0.9, 0.5],
        }
    )

    assert [row["kl_divergency"] for row in evaluator.worst_examples(top_k=3, metric="kl_divergency")] == [
        0.9,
        0.5,
        0.1,
    ]

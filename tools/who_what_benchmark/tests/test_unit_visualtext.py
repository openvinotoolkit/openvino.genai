# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pandas as pd
import pytest
from whowhatbench.visualtext_evaluator import VisualTextEvaluator


TASK_TYPES = ("visual-text", "visual-video-text", "visual-text-only")


class _RecordingSimilarity:
    """Records the ground-truth/prediction pairing passed to evaluate()."""

    last_gt = None
    last_predictions = None

    def __init__(self, model_id):
        pass

    def evaluate(self, gt, prediction):
        type(self).last_gt = gt.copy()
        type(self).last_predictions = prediction.copy()
        gold = list(gt["answers"].values)
        pred = list(prediction["answers"].values)
        compared = min(len(gold), len(pred))
        scores = [1.0 if gold[i] == pred[i] else 0.0 for i in range(compared)]
        mean = sum(scores) / len(scores) if scores else 0.0
        return {"similarity": mean}, {"similarity": scores}


def _write_csv(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False)
    return str(path)


def _make_evaluator(monkeypatch, gt_path, task_type="visual-text", test_data=None):
    monkeypatch.setattr("whowhatbench.text_evaluator.TextSimilarity", _RecordingSimilarity)
    _RecordingSimilarity.last_gt = None
    _RecordingSimilarity.last_predictions = None
    return VisualTextEvaluator(
        gt_data=gt_path,
        tokenizer=None,
        test_data=test_data,
        task_type=task_type,
    )


def _assert_paired(evaluator, expected_prompts, expected_gt_answers, expected_pred_answers):
    assert evaluator.last_cmp["prompt"].tolist() == expected_prompts
    assert evaluator.last_cmp["source_model"].tolist() == expected_gt_answers
    assert evaluator.last_cmp["optimized_model"].tolist() == expected_pred_answers
    assert _RecordingSimilarity.last_gt["prompts"].tolist() == expected_prompts
    assert _RecordingSimilarity.last_gt["answers"].tolist() == expected_gt_answers
    assert _RecordingSimilarity.last_predictions["prompts"].tolist() == expected_prompts
    assert _RecordingSimilarity.last_predictions["answers"].tolist() == expected_pred_answers


@pytest.mark.parametrize("task_type", TASK_TYPES)
def test_score_aligns_reordered_target_csv(monkeypatch, tmp_path, task_type):
    gt_path = _write_csv(
        tmp_path / "gt.csv",
        {
            "prompts": ["a", "b", "c"],
            "answers": ["ans_a", "ans_b", "ans_c"],
        },
    )
    pred_path = _write_csv(
        tmp_path / "pred.csv",
        {
            "prompts": ["c", "b", "a"],
            "answers": ["ans_c", "ans_b", "ans_a"],
        },
    )

    evaluator = _make_evaluator(monkeypatch, gt_path, task_type=task_type)
    _, metrics = evaluator.score(pred_path)

    _assert_paired(
        evaluator,
        ["c", "b", "a"],
        ["ans_c", "ans_b", "ans_a"],
        ["ans_c", "ans_b", "ans_a"],
    )
    assert metrics["similarity"].iloc[0] == pytest.approx(1.0)


@pytest.mark.parametrize(
    "pred_prompts, pred_answers, expected_gt_answers",
    [
        (["a", "c"], ["ans_a", "ans_c"], ["ans_a", "ans_c"]),
        (["c", "a"], ["ans_c", "ans_a"], ["ans_c", "ans_a"]),
        (["b"], ["ans_b"], ["ans_b"]),
    ],
)
@pytest.mark.parametrize("task_type", TASK_TYPES)
def test_score_aligns_skipped_prompts(
    monkeypatch, tmp_path, task_type, pred_prompts, pred_answers, expected_gt_answers
):
    gt_path = _write_csv(
        tmp_path / "gt.csv",
        {
            "prompts": ["a", "b", "c"],
            "answers": ["ans_a", "ans_b", "ans_c"],
        },
    )
    pred_path = _write_csv(
        tmp_path / "pred.csv",
        {"prompts": pred_prompts, "answers": pred_answers},
    )

    evaluator = _make_evaluator(monkeypatch, gt_path, task_type=task_type)
    _, metrics = evaluator.score(pred_path)

    _assert_paired(evaluator, pred_prompts, expected_gt_answers, pred_answers)
    assert metrics["similarity"].iloc[0] == pytest.approx(1.0)


@pytest.mark.parametrize("task_type", TASK_TYPES)
def test_score_pairs_duplicate_prompts_by_occurrence(monkeypatch, tmp_path, task_type):
    gt_path = _write_csv(
        tmp_path / "gt.csv",
        {
            "prompts": ["a", "a", "b"],
            "answers": ["ans_a1", "ans_a2", "ans_b"],
        },
    )
    pred_path = _write_csv(
        tmp_path / "pred.csv",
        {
            "prompts": ["a", "a", "b"],
            "answers": ["ans_a1", "ans_a2", "ans_b"],
        },
    )

    evaluator = _make_evaluator(monkeypatch, gt_path, task_type=task_type)
    _, metrics = evaluator.score(pred_path)

    _assert_paired(
        evaluator,
        ["a", "a", "b"],
        ["ans_a1", "ans_a2", "ans_b"],
        ["ans_a1", "ans_a2", "ans_b"],
    )
    assert metrics["similarity"].iloc[0] == pytest.approx(1.0)


@pytest.mark.parametrize("task_type", TASK_TYPES)
def test_score_pairs_duplicate_prompts_when_subset_is_skipped(monkeypatch, tmp_path, task_type):
    gt_path = _write_csv(
        tmp_path / "gt.csv",
        {
            "prompts": ["a", "a", "b"],
            "answers": ["ans_a1", "ans_a2", "ans_b"],
        },
    )
    pred_path = _write_csv(
        tmp_path / "pred.csv",
        {
            "prompts": ["a", "b"],
            "answers": ["ans_a1", "ans_b"],
        },
    )

    evaluator = _make_evaluator(monkeypatch, gt_path, task_type=task_type)
    _, metrics = evaluator.score(pred_path)

    _assert_paired(
        evaluator,
        ["a", "b"],
        ["ans_a1", "ans_b"],
        ["ans_a1", "ans_b"],
    )
    assert metrics["similarity"].iloc[0] == pytest.approx(1.0)


@pytest.mark.parametrize("task_type", TASK_TYPES)
def test_score_rejects_unmatched_prediction_prompts(monkeypatch, tmp_path, task_type):
    gt_path = _write_csv(
        tmp_path / "gt.csv",
        {
            "prompts": ["a", "b"],
            "answers": ["ans_a", "ans_b"],
        },
    )
    pred_path = _write_csv(
        tmp_path / "pred.csv",
        {
            "prompts": ["a", "missing"],
            "answers": ["ans_a", "ans_missing"],
        },
    )

    evaluator = _make_evaluator(monkeypatch, gt_path, task_type=task_type)
    with pytest.raises(ValueError, match="Could not align ground-truth data with predictions"):
        evaluator.score(pred_path)


@pytest.mark.parametrize("task_type", TASK_TYPES)
def test_score_rejects_extra_duplicate_prediction_prompts(monkeypatch, tmp_path, task_type):
    gt_path = _write_csv(
        tmp_path / "gt.csv",
        {
            "prompts": ["a", "b"],
            "answers": ["ans_a", "ans_b"],
        },
    )
    pred_path = _write_csv(
        tmp_path / "pred.csv",
        {
            "prompts": ["a", "a"],
            "answers": ["ans_a", "ans_a"],
        },
    )

    evaluator = _make_evaluator(monkeypatch, gt_path, task_type=task_type)
    with pytest.raises(ValueError, match="Could not align ground-truth data with predictions"):
        evaluator.score(pred_path)


@pytest.mark.parametrize("task_type", TASK_TYPES)
def test_repeated_score_calls_do_not_mutate_gt_data(monkeypatch, tmp_path, task_type):
    gt_path = _write_csv(
        tmp_path / "gt.csv",
        {
            "prompts": ["a", "b", "c"],
            "answers": ["ans_a", "ans_b", "ans_c"],
        },
    )
    first_pred = _write_csv(
        tmp_path / "pred_subset.csv",
        {"prompts": ["c"], "answers": ["ans_c"]},
    )
    second_pred = _write_csv(
        tmp_path / "pred_full.csv",
        {
            "prompts": ["c", "b", "a"],
            "answers": ["ans_c", "ans_b", "ans_a"],
        },
    )

    evaluator = _make_evaluator(monkeypatch, gt_path, task_type=task_type)
    original_gt = evaluator.gt_data.copy()

    evaluator.score(first_pred)
    pd.testing.assert_frame_equal(evaluator.gt_data, original_gt)

    _, metrics = evaluator.score(second_pred)
    pd.testing.assert_frame_equal(evaluator.gt_data, original_gt)
    _assert_paired(
        evaluator,
        ["c", "b", "a"],
        ["ans_c", "ans_b", "ans_a"],
        ["ans_c", "ans_b", "ans_a"],
    )
    assert metrics["similarity"].iloc[0] == pytest.approx(1.0)


def test_score_aligns_generated_subset_after_skipped_prompt(monkeypatch, tmp_path):
    gt_path = _write_csv(
        tmp_path / "gt.csv",
        {
            "prompts": ["keep-1", "skip-me", "keep-2"],
            "answers": ["ref-1", "ref-skip", "ref-2"],
        },
    )
    test_data = {
        "prompts": ["keep-2", "keep-1"],
        "images": [None, None],
        "videos": [None, None],
    }

    evaluator = _make_evaluator(
        monkeypatch,
        gt_path,
        task_type="visual-text-only",
        test_data=test_data,
    )

    def gen_answer_fn(model, prompt, image, video, processor, tokenizer, *args, **kwargs):
        return {"keep-1": "ref-1", "keep-2": "ref-2"}[prompt]

    dummy_model = SimpleNamespace(config=SimpleNamespace(model_type="dummy"))

    _, metrics = evaluator.score(dummy_model, gen_answer_fn=gen_answer_fn)

    _assert_paired(
        evaluator,
        ["keep-2", "keep-1"],
        ["ref-2", "ref-1"],
        ["ref-2", "ref-1"],
    )
    assert metrics["similarity"].iloc[0] == pytest.approx(1.0)
    assert evaluator.gt_data["prompts"].tolist() == ["keep-1", "skip-me", "keep-2"]

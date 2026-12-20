# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from whowhatbench.chat_text_evaluator import ChatTextEvaluator
from whowhatbench.chat_visualtext_evaluator import ChatVisualTextEvaluator
from whowhatbench.reranking_evaluator import RerankingEvaluator


class _DummyTextSimilarity:
    def __init__(self, *args, **kwargs):
        pass

    def evaluate(self, gt_df, pred_df):
        assert len(gt_df) == len(pred_df)
        return {"similarity": 1.0}, {"similarity": [1.0] * len(pred_df)}


def _build_chat_text_csv(base_dir, name, total_rows, existing_rows):
    rows = []
    for i in range(total_rows):
        prompt_path = base_dir / f"{name}_prompt_{i}.txt"
        answer_path = base_dir / f"{name}_answer_{i}.json"
        if i < existing_rows:
            prompt_path.write_text(f"Prompt {i}", encoding="utf-8")
            answer_path.write_text(json.dumps([f"Answer {i}"]), encoding="utf-8")
        rows.append({"prompts": str(prompt_path), "answers": str(answer_path)})
    csv_path = base_dir / f"{name}.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return csv_path


def _build_chat_vlm_csv(base_dir, name, total_rows, existing_rows):
    rows = []
    for i in range(total_rows):
        prompt_path = base_dir / f"{name}_vprompt_{i}.json"
        answer_path = base_dir / f"{name}_vanswer_{i}.json"
        if i < existing_rows:
            prompt_path.write_text(json.dumps([f"Prompt {i}"]), encoding="utf-8")
            answer_path.write_text(json.dumps([f"Answer {i}"]), encoding="utf-8")
        rows.append({"prompts": str(prompt_path), "answers": str(answer_path)})
    csv_path = base_dir / f"{name}.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return csv_path


def _build_rerank_csv(base_dir, name, total_rows, existing_rows):
    rows = []
    for i in range(total_rows):
        score_path = base_dir / f"{name}_scores_{i}.npy"
        if i < existing_rows:
            np.save(score_path, np.array([[0, 0.9], [1, 0.1]]))
        rows.append(
            {"query": f"Query {i}", "passages": json.dumps(["doc A", "doc B"]), "top_n_scores_path": str(score_path)}
        )
    csv_path = base_dir / f"{name}.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return csv_path


def _make_evaluator_case(kind, tmp_path, monkeypatch, num_samples, pred_rows):
    dummy_model = SimpleNamespace(config=SimpleNamespace(model_type="qwen2", architectures=[]))
    if kind == "text-chat":
        monkeypatch.setattr("whowhatbench.chat_text_evaluator.TextSimilarity", _DummyTextSimilarity)
        gt_csv = _build_chat_text_csv(tmp_path, "gt", total_rows=4, existing_rows=2)
        pred_csv = _build_chat_text_csv(tmp_path, "pred", total_rows=pred_rows, existing_rows=pred_rows)
        evaluator = ChatTextEvaluator(
            gt_data=str(gt_csv),
            num_samples=num_samples,
            metrics="similarity",
            test_data=[["Turn 1"] for _ in range(4)],
        )
        return evaluator, pred_csv, dummy_model, lambda *args, **kwargs: ["Generated"]

    if kind == "visual-text-chat":
        monkeypatch.setattr("whowhatbench.chat_visualtext_evaluator.TextSimilarity", _DummyTextSimilarity)
        gt_csv = _build_chat_vlm_csv(tmp_path, "gt", total_rows=4, existing_rows=2)
        pred_csv = _build_chat_vlm_csv(tmp_path, "pred", total_rows=pred_rows, existing_rows=pred_rows)
        evaluator = ChatVisualTextEvaluator(
            gt_data=str(gt_csv),
            num_samples=num_samples,
            test_data=[[{"prompt": f"Turn {i}", "images": None, "videos": None}] for i in range(4)],
        )
        return evaluator, pred_csv, dummy_model, lambda *args, **kwargs: ["Generated"]

    gt_csv = _build_rerank_csv(tmp_path, "gt", total_rows=4, existing_rows=2)
    pred_csv = _build_rerank_csv(tmp_path, "pred", total_rows=pred_rows, existing_rows=pred_rows)
    evaluator = RerankingEvaluator(
        tokenizer=None,
        gt_data=str(gt_csv),
        num_samples=num_samples,
        test_data={"query": [f"Query {i}" for i in range(4)], "passages": [["doc A", "doc B"]] * 4},
    )
    return evaluator, pred_csv, dummy_model, lambda *args, **kwargs: np.array([[0, 0.9], [1, 0.1]])


@pytest.mark.parametrize("kind", ["text-chat", "visual-text-chat", "text-reranking"])
@pytest.mark.parametrize(
    ("num_samples", "pred_rows", "expected_rows"),
    [
        (2, 2, 2),
        (2, 4, 2),
        (None, 2, 2),
    ],
    ids=["num_samples_2_pred_2", "num_samples_2_pred_4", "num_samples_none_pred_2"],
)
def test_score_csv_predictions_align_with_larger_gt_data(
    kind, num_samples, pred_rows, expected_rows, tmp_path, monkeypatch
):
    evaluator, pred_csv, _, _ = _make_evaluator_case(kind, tmp_path, monkeypatch, num_samples, pred_rows)

    per_prompt_df, summary_df = evaluator.score(str(pred_csv), output_dir=str(tmp_path / "out"))

    assert len(per_prompt_df) == expected_rows
    assert len(evaluator.last_cmp) == expected_rows
    assert len(evaluator.predictions) == expected_rows
    assert len(summary_df) == 1
    assert len(evaluator.gt_data) == 4


@pytest.mark.parametrize("kind", ["text-chat", "visual-text-chat", "text-reranking"])
def test_score_generated_predictions_align_with_larger_gt_data(kind, tmp_path, monkeypatch):
    evaluator, _, model, gen_fn = _make_evaluator_case(kind, tmp_path, monkeypatch, num_samples=2, pred_rows=2)

    per_prompt_df, summary_df = evaluator.score(model, gen_answer_fn=gen_fn, output_dir=str(tmp_path / "out"))

    assert len(per_prompt_df) == 2
    assert len(evaluator.last_cmp) == 2
    assert len(evaluator.predictions) == 2
    assert len(summary_df) == 1
    assert len(evaluator.gt_data) == 4

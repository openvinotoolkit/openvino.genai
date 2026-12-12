# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from whowhatbench.visualtext_evaluator import VisualTextEvaluator


def _make_evaluator(monkeypatch, tmp_path, **kwargs):
    monkeypatch.setattr("whowhatbench.text_evaluator.TextSimilarity", lambda _: None)
    gt_path = tmp_path / "gt.csv"
    gt_path.write_text("prompts,answers\n1,a\n")
    return VisualTextEvaluator(gt_data=str(gt_path), **kwargs)


def test_visualtext_evaluator_accepts_list_test_data_for_text_only(monkeypatch, tmp_path):
    evaluator = _make_evaluator(monkeypatch, tmp_path, test_data=["first", "second"], task_type="visual-text-only")
    model = SimpleNamespace(config=SimpleNamespace(model_type="dummy"))
    seen = []

    def gen_answer_fn(model, prompt, image, video, *args, **kwargs):
        seen.append((prompt, image, video))
        return f"answer {prompt}"

    predictions = evaluator._generate_data(model, gen_answer_fn)

    assert seen == [("first", None, None), ("second", None, None)]
    assert predictions["answers"].tolist() == ["answer first", "answer second"]


def test_visualtext_evaluator_rejects_list_test_data_with_images(monkeypatch, tmp_path):
    evaluator = _make_evaluator(monkeypatch, tmp_path, test_data=["first"])
    model = SimpleNamespace(config=SimpleNamespace(model_type="dummy"))

    with pytest.raises(ValueError, match="test_data must be"):
        evaluator._generate_data(model, lambda *a, **k: "answer")

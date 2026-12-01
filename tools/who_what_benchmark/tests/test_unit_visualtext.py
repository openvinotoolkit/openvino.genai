# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

from whowhatbench.visualtext_evaluator import VisualTextEvaluator


def test_visualtext_evaluator_respects_num_samples_with_test_data(monkeypatch, tmp_path):
    monkeypatch.setattr("whowhatbench.text_evaluator.TextSimilarity", lambda _: None)
    gt_path = tmp_path / "gt.csv"
    gt_path.write_text("prompts,answers\n1,a\n2,b\n")

    model = SimpleNamespace(config=SimpleNamespace(model_type="dummy"))
    asked = []

    def gen_answer_fn(model, prompt, image, video, *args, **kwargs):
        asked.append(prompt)
        return f"answer {prompt}"

    prompts = ["1", "2", "3", "4"]
    evaluator = VisualTextEvaluator(
        gt_data=str(gt_path),
        test_data={"prompts": prompts, "images": [None] * 4, "videos": [None] * 4},
        num_samples=2,
    )
    predictions = evaluator._generate_data(model, gen_answer_fn)

    assert asked == ["1", "2"]
    assert predictions["prompts"].tolist() == ["1", "2"]
    assert predictions["answers"].tolist() == ["answer 1", "answer 2"]

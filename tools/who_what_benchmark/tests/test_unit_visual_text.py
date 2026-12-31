# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import pandas as pd

from whowhatbench.visualtext_evaluator import VisualTextEvaluator


class RecordingSimilarity:
    def evaluate(self, gt, prediction):
        self.gt_answers = gt["answers"].tolist()
        self.pred_answers = prediction["answers"].tolist()
        return {"similarity": [1.0]}, {"similarity": [1.0] * len(gt)}


def test_score_subset_of_reference_with_repeated_prompts(monkeypatch, tmp_path):
    similarity = RecordingSimilarity()
    monkeypatch.setattr("whowhatbench.text_evaluator.TextSimilarity", lambda _: similarity)

    gt_file = tmp_path / "gt.csv"
    pd.DataFrame(
        {
            "prompts": ["A", "A", "B", "A", "B", "C"],
            "answers": ["gt0", "gt1", "gt2", "gt3", "gt4", "gt5"],
        }
    ).to_csv(gt_file, index=False)
    target_file = tmp_path / "target.csv"
    pd.DataFrame({"prompts": ["A", "A", "B"], "answers": ["t0", "t1", "t2"]}).to_csv(target_file, index=False)

    evaluator = VisualTextEvaluator(gt_data=gt_file, task_type="visual-ocr", num_samples=3)
    evaluator.score(str(target_file))

    assert similarity.gt_answers == ["gt0", "gt1", "gt2"]
    assert similarity.pred_answers == ["t0", "t1", "t2"]

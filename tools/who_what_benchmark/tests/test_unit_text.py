# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest
import torch

from whowhatbench.text_evaluator import TextEvaluator
from whowhatbench.whowhat_metrics import TextSimilarity


@pytest.fixture
def csv_evaluator(tmp_path, monkeypatch):
    class DummyEncoder:
        def encode(self, texts, **kwargs):
            vectors = {"apple": [1.0, 0.0], "train": [0.0, 1.0]}
            return torch.tensor([vectors[text] for text in texts])

    def init_similarity(self, model_id):
        self.model = DummyEncoder()

    monkeypatch.setattr(TextSimilarity, "__init__", init_similarity)

    def create(reference_rows, target_rows, **kwargs):
        gt_path = tmp_path / "gt.csv"
        target_path = tmp_path / "target.csv"
        pd.DataFrame(reference_rows, columns=["prompts", "answers"]).to_csv(gt_path, index=False)
        pd.DataFrame(target_rows, columns=["prompts", "answers"]).to_csv(target_path, index=False)
        return TextEvaluator(gt_data=str(gt_path), **kwargs), str(target_path)

    return create


@pytest.mark.parametrize(
    ("reference_rows", "target_rows"),
    [
        (
            [("Name a fruit", "apple"), ("Name a vehicle", "train")],
            [("Name a fruit", "apple"), ("Name a vehicle", "train")],
        ),
        ([("Name a fruit", "apple"), ("Name a vehicle", "train")], [("Name a fruit", "apple")]),
        ([("Name a fruit", "apple")], [("Name a fruit", "apple"), ("Name a vehicle", "train")]),
        ([("Repeat", "apple"), ("Repeat", "train")], [("Repeat", "apple"), ("Repeat", "train")]),
        ([("NA", "apple"), ("", "train")], [("NA", "apple"), ("", "train")]),
        ([(1, "apple"), (2, "train")], [(1.0, "apple")]),
    ],
    ids=["ordered", "shorter-target", "longer-target", "duplicates", "empty-and-na", "numeric-dtypes"],
)
def test_text_evaluator_csv_aligned(csv_evaluator, reference_rows, target_rows):
    evaluator, target_path = csv_evaluator(reference_rows, target_rows)

    per_prompt, metrics = evaluator.score(target_path)

    compared_rows = min(len(reference_rows), len(target_rows))
    assert metrics["similarity"].iloc[0] == pytest.approx(1.0)
    assert per_prompt["similarity"].tolist() == pytest.approx([1.0] * compared_rows)
    assert evaluator.last_cmp["prompt"].tolist() == evaluator.predictions["prompts"].tolist()[:compared_rows]
    assert evaluator.last_cmp["source_model"].tolist() == [row[1] for row in reference_rows[:compared_rows]]
    assert evaluator.last_cmp["optimized_model"].tolist() == [row[1] for row in target_rows[:compared_rows]]


@pytest.mark.parametrize(
    ("target_rows", "mismatch_row"),
    [
        ([("Name a vehicle", "train"), ("Name a fruit", "apple")], 1),
        ([("Name a fruit", "apple"), ("Different prompt", "train")], 2),
    ],
    ids=["reversed", "later-mismatch"],
)
def test_text_evaluator_csv_prompt_mismatch(csv_evaluator, monkeypatch, target_rows, mismatch_row):
    evaluator, target_path = csv_evaluator([("Name a fruit", "apple"), ("Name a vehicle", "train")], target_rows)
    evaluate = Mock(wraps=evaluator.similarity.evaluate)
    monkeypatch.setattr(evaluator.similarity, "evaluate", evaluate)

    with pytest.raises(
        ValueError, match=rf"data row {mismatch_row}: reference and target prompts must match in the same order"
    ):
        evaluator.score(target_path)

    evaluate.assert_not_called()


@pytest.mark.parametrize("metric", ["divergency", "kl_divergency"])
def test_text_evaluator_csv_prompt_mismatch_before_other_metrics(csv_evaluator, monkeypatch, metric):
    evaluator, target_path = csv_evaluator(
        [("Name a fruit", "apple")], [("Name a vehicle", "train")], metrics=metric, tokenizer=Mock()
    )
    evaluate = Mock(side_effect=AssertionError("Metric evaluation ran before prompt validation"))
    monkeypatch.setattr(getattr(evaluator, metric), "evaluate", evaluate)

    with pytest.raises(ValueError, match="data row 1: reference and target prompts must match in the same order"):
        evaluator.score(target_path)

    evaluate.assert_not_called()


def test_text_evaluator_batch_generation_path(monkeypatch):
    monkeypatch.setattr("whowhatbench.text_evaluator.TextSimilarity", lambda _: None)

    class DummyGenerationConfig:
        pass

    class DummyModel:
        def __init__(self):
            self.calls = []

        def generate(self, batch, configs):
            self.calls.append((list(batch), list(configs)))
            return [
                SimpleNamespace(m_generation_ids=["answer1"]),
                SimpleNamespace(m_generation_ids=["answer2"]),
            ]

    prompts = ["1", "2", "3", "4"]
    config = DummyGenerationConfig()
    model = DummyModel()

    evaluator = TextEvaluator(
        base_model=model,
        tokenizer=None,
        test_data=prompts,
        metrics="similarity",
        generation_config=config,
        seqs_per_request=2,
        long_prompt=False,
    )

    assert len(model.calls) == 2
    assert model.calls[0][0] == prompts[:2] and model.calls[1][0] == prompts[2:]
    assert evaluator.gt_data["prompts"].tolist() == prompts
    assert model.calls[0][1] == [config, config]
    assert evaluator.gt_data["answers"].tolist() == ["answer1", "answer2", "answer1", "answer2"]

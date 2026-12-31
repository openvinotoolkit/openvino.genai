# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import logging
from types import SimpleNamespace

import pandas as pd
import pytest
import torch
from whowhatbench.text_evaluator import TextEvaluator
from whowhatbench.wwb import print_text_results_metrics_list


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


class _CharTokenizer:
    """Maps each character to its code point, so no tokenizer has to be downloaded."""

    def encode(self, text, add_special_tokens=True, return_tensors=None):
        return torch.tensor([[ord(char) for char in text]])


@pytest.fixture
def scored_evaluator(tmp_path):
    def create(metric):
        gt_path = tmp_path / "gt.csv"
        target_path = tmp_path / "target.csv"
        prompts = ["best", "worst", "middle"]
        pd.DataFrame({"prompts": prompts, "answers": ["abcd"] * 3}).to_csv(gt_path)
        pd.DataFrame({"prompts": prompts, "answers": ["abcd", "wxyz", "abyz"]}).to_csv(target_path)

        evaluator = TextEvaluator(gt_data=str(gt_path), tokenizer=_CharTokenizer(), metrics_list=[metric])
        evaluator.score(str(target_path))
        return evaluator

    return create


def test_verbose_divergency_prints_worst_examples_first(scored_evaluator, caplog):
    evaluator = scored_evaluator("divergency")

    with caplog.at_level(logging.INFO, logger="whowhatbench.wwb"):
        print_text_results_metrics_list(evaluator, "divergency")

    messages = [record.getMessage() for record in caplog.records]
    assert [m.split("\n")[1] for m in messages if m.startswith("## Prompt")] == ["worst", "middle", "best"]
    assert [m.strip() for m in messages if " value:" in m] == [
        "## SDT norm value:1.0000",
        "## SDT norm value:0.5000",
        "## SDT norm value:0.0000",
    ]


def test_verbose_token_similarity_prints_nothing(scored_evaluator, caplog):
    evaluator = scored_evaluator("token_similarity")

    with caplog.at_level(logging.INFO, logger="whowhatbench.wwb"):
        print_text_results_metrics_list(evaluator, "token_similarity")

    assert not caplog.records

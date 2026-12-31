# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from whowhatbench import wwb
from whowhatbench.text_evaluator import TextEvaluator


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


@pytest.mark.parametrize("cli_flags, expect_adapters", [([], False), (["--empty_adapters"], True)])
def test_cli_empty_adapters_reaches_text_generation(monkeypatch, tmp_path, cli_flags, expect_adapters):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys, "argv", ["wwb", "--base-model", "model", "--genai", "--short-prompt", "--num-samples", "1", *cli_flags]
    )
    monkeypatch.setattr(wwb, "load_tokenizer", lambda args: SimpleNamespace(chat_template=None))
    monkeypatch.setattr("whowhatbench.text_evaluator.TextSimilarity", Mock())
    model = Mock()
    model.generate.return_value = SimpleNamespace(texts=["answer"])
    args = wwb.parse_args()
    args.generation_config_extra = {}

    wwb.create_evaluator(model, args)

    assert ("adapters" in model.generate.call_args.kwargs) is expect_adapters

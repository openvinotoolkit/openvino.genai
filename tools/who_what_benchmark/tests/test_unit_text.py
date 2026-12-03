# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from whowhatbench.text_evaluator import TextEvaluator


@pytest.mark.parametrize("batch_size_arg", ["batch_size", "seqs_per_request"])
def test_text_evaluator_batch_generation_path(monkeypatch, batch_size_arg):
    monkeypatch.setattr("whowhatbench.text_evaluator.TextSimilarity", lambda _: None)

    class DummyGenerationConfig:
        pass

    class DummyModel:
        def __init__(self):
            self.calls = []

        def generate(self, batch, configs):
            self.calls.append((list(batch), list(configs)))
            return [SimpleNamespace(m_generation_ids=[f"answer{prompt}"]) for prompt in batch]

    prompts = ["1", "2", "3", "4"]
    config = DummyGenerationConfig()
    model = DummyModel()

    evaluator = TextEvaluator(
        base_model=model,
        tokenizer=None,
        test_data=prompts,
        metrics="similarity",
        generation_config=config,
        num_samples=3,
        long_prompt=False,
        **{batch_size_arg: 2},
    )

    assert model.calls == [(prompts[:2], [config, config]), (prompts[2:3], [config])]
    assert evaluator.gt_data["prompts"].tolist() == prompts[:3]
    assert evaluator.gt_data["answers"].tolist() == ["answer1", "answer2", "answer3"]

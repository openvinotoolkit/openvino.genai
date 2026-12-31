# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import shutil
from types import SimpleNamespace

import pandas as pd
from whowhatbench import GenerationResults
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


def _fake_answer(*args, **kwargs):
    return GenerationResults("answer")


def _score_with_prompts(gt_prompts, target_prompts, gt_long=True, target_long=True, output_dir="target"):
    reference = TextEvaluator(
        base_model=object(), test_data=gt_prompts, gen_answer_fn=_fake_answer, long_prompt=gt_long
    )
    reference.gt_data.to_csv("gt.csv")

    evaluator = TextEvaluator(gt_data="gt.csv", test_data=target_prompts, long_prompt=target_long)
    evaluator.score(object(), _fake_answer, output_dir=output_dir)


def test_score_warns_when_prompts_differ(tmp_path, monkeypatch, caplog):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("whowhatbench.text_evaluator.TextSimilarity", lambda _: None)

    _score_with_prompts(
        gt_prompts=["What is Python?"],
        target_prompts=["What is Java?"],
    )

    assert "prompts differ" in caplog.text


def test_score_does_not_warn_when_prompts_match(tmp_path, monkeypatch, caplog):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("whowhatbench.text_evaluator.TextSimilarity", lambda _: None)

    _score_with_prompts(
        gt_prompts=["What is Python?"],
        target_prompts=["What is Python?"],
    )

    assert "prompts differ" not in caplog.text


def test_score_does_not_warn_when_prompt_storage_differs(tmp_path, monkeypatch, caplog):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("whowhatbench.text_evaluator.TextSimilarity", lambda _: None)

    # The reference keeps the prompt text in the CSV, the target keeps a path to a text file
    _score_with_prompts(
        gt_prompts=["What is\r\nPython?"],
        target_prompts=["What is\r\nPython?"],
        gt_long=False,
        target_long=True,
    )

    assert "prompts differ" not in caplog.text


def test_score_warns_when_target_overwrites_reference_prompts(tmp_path, monkeypatch, caplog):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("whowhatbench.text_evaluator.TextSimilarity", lambda _: None)

    _score_with_prompts(
        gt_prompts=["What is Python?"],
        target_prompts=["What is Java?"],
        output_dir="reference",
    )

    assert "prompts differ" in caplog.text


def test_score_skips_missing_prompt_files(tmp_path, monkeypatch, caplog):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("whowhatbench.text_evaluator.TextSimilarity", lambda _: None)
    _score_with_prompts(gt_prompts=["What is Python?"], target_prompts=["What is Python?"])
    shutil.rmtree("reference")

    TextEvaluator(gt_data="gt.csv", test_data=["What is Java?"]).score(object(), _fake_answer, output_dir="target")

    assert "prompts differ" not in caplog.text


def test_score_works_without_reference_prompts(tmp_path, monkeypatch, caplog):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("whowhatbench.text_evaluator.TextSimilarity", lambda _: None)
    pd.DataFrame({"answers": ["answer"]}).to_csv("gt.csv")
    pd.DataFrame({"prompts": ["What is Python?"], "answers": ["answer"]}).to_csv("target.csv")

    TextEvaluator(gt_data="gt.csv").score("target.csv")

    assert "prompts differ" not in caplog.text

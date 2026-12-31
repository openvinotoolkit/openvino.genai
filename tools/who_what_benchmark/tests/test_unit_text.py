# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from whowhatbench.artifacts_manager import ArtifactsSchema, GenerationResults, Metrics
from whowhatbench.text_evaluator import TextEvaluator, split_into_token_blocks, split_into_token_blocks_with_ids


class _CharTokenizer:
    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": [ord(char) for char in text]}

    def decode(self, token_ids, clean_up_tokenization_spaces=False):
        return "".join(chr(token_id) for token_id in token_ids)


def test_split_into_token_blocks_skips_empty_texts_and_incomplete_tail():
    assert split_into_token_blocks(_CharTokenizer(), ["efg"], block_size=4) == ["efg"]


def test_split_into_token_blocks_honors_chunk_and_sample_limits():
    _, token_ids = split_into_token_blocks_with_ids(
        _CharTokenizer(),
        ["abcdefghijklmnop"],
        block_size=4,
        num_samples=1,
        kld_chunk=1,
    )[0]
    assert token_ids.shape == (1, 4)

    blocks = split_into_token_blocks(
        _CharTokenizer(),
        ["abcdefghijklmnop", "qrstuvwxyz"],
        block_size=4,
        num_samples=2,
        kld_chunk=2,
    )
    assert blocks == ["abcdefgh", "ijklmnop"]


def test_text_evaluator_replay_respects_num_samples(tmp_path):
    reference_token_paths = []
    for index in range(10):
        path = tmp_path / f"reference_{index}.npy"
        np.save(path, np.array([[index, index + 1]], dtype=np.int64))
        reference_token_paths.append(str(path))

    evaluator = TextEvaluator.__new__(TextEvaluator)
    evaluator.test_data = [f"dataset prompt {index}" for index in range(10)]
    evaluator.gt_data = pd.DataFrame(
        {
            "prompts": [f"reference prompt {index}" for index in range(10)],
            "prompt_input_ids_path": reference_token_paths,
        }
    )
    evaluator.metrics_list = [Metrics.TOKEN_SIMILARITY.value]
    evaluator.requisted_artifacts = ArtifactsSchema(evaluator.metrics_list, long_prompts=False)
    evaluator.num_samples = 1
    evaluator.tokenizer = None
    evaluator.max_new_tokens = 8
    evaluator._crop_question = True
    evaluator.use_chat_template = False
    evaluator.empty_adapters = False
    evaluator.num_assistant_tokens = 0
    evaluator.assistant_confidence_threshold = 0.0
    evaluator.generation_config_extra = {}
    evaluator.generation_config = None
    evaluator.long_prompt = False
    evaluator.language = "en"

    generated = []

    def generate(*args, context=None, **kwargs):
        generated.append((args[2], context.reference_tokens.copy()))
        return GenerationResults(
            answer_text="",
            prompt_input_ids=torch.from_numpy(context.reference_tokens.copy()),
            generated_token_ids=torch.tensor([[42]], dtype=torch.long),
        )

    predictions = evaluator._generate_data(
        object(),
        gen_answer_fn=generate,
        reference_token_ids_path=reference_token_paths,
        output_dir=tmp_path / "target",
    )

    assert len(generated) == 1
    assert generated[0][0] == "reference prompt 0"
    np.testing.assert_array_equal(generated[0][1], np.array([[0, 1]], dtype=np.int64))
    assert len(predictions) == 1


def test_text_evaluator_rejects_mixed_metrics_for_file_backed_kld_prompts(tmp_path):
    prompt_file = tmp_path / "reference_prompt.txt"
    prompt_file.write_text("Stored reference prompt", encoding="utf-8")
    reference = tmp_path / "reference.csv"
    pd.DataFrame({"prompts": [str(prompt_file)]}).to_csv(reference, index=False)

    try:
        TextEvaluator(
            gt_data=str(reference),
            metrics_list=[Metrics.KL_DIVERGENCY.value, Metrics.TOKEN_SIMILARITY.value],
        )
    except ValueError as error:
        assert "must be used by itself" in str(error)
    else:
        raise AssertionError("Mixed KLD metrics must reject file-backed prompts")


def test_text_evaluator_allows_kld_only_for_file_backed_prompts(tmp_path):
    prompt_file = tmp_path / "reference_prompt.txt"
    prompt_file.write_text("Stored reference prompt", encoding="utf-8")
    reference = tmp_path / "reference.csv"
    pd.DataFrame({"prompts": [str(prompt_file)]}).to_csv(reference, index=False)

    evaluator = TextEvaluator(
        gt_data=str(reference),
        metrics_list=[Metrics.KL_DIVERGENCY.value],
    )

    assert evaluator.gt_data["prompts"].tolist() == [str(prompt_file)]


def test_text_evaluator_allows_mixed_metrics_for_inline_kld_prompts(tmp_path):
    reference = tmp_path / "reference.csv"
    pd.DataFrame({"prompts": ["Inline reference prompt"]}).to_csv(reference, index=False)

    evaluator = TextEvaluator(
        gt_data=str(reference),
        metrics_list=[Metrics.KL_DIVERGENCY.value, Metrics.TOKEN_SIMILARITY.value],
    )

    assert len(evaluator.gt_data) == 1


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

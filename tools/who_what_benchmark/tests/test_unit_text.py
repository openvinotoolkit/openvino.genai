# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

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

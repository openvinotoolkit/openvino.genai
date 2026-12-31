# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

LLM_BENCH_ROOT = Path(__file__).resolve().parents[1]
if str(LLM_BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(LLM_BENCH_ROOT))

from task import embedding  # noqa: E402


class FakeModel:
    def __call__(self, **kwargs):
        pass

    def embed(self, prompts, **kwargs):
        pass


class FakeMemConsumption:
    def start(self, num):
        pass

    def iter_stop_and_collect_data(self, num):
        return {}


def fake_tokenizer(texts, **kwargs):
    return {"input_ids": torch.ones((len(texts), 5), dtype=torch.long)}


@pytest.mark.parametrize("run_fn", [embedding.run_text_embeddings_optimum, embedding.run_text_embeddings_genai])
def test_embedding_latency_is_in_milliseconds(monkeypatch, run_fn):
    # tokenization start/end, inference start/end: the inference takes 0.25 s
    timestamps = iter([0.0, 0.5, 1.0, 1.25])
    monkeypatch.setattr(embedding, "time", SimpleNamespace(perf_counter=lambda: next(timestamps)))

    iter_data_list = []
    run_fn(
        entry={"prompt": "What is OpenVINO?"},
        num=1,
        model=FakeModel(),
        tokenizer=fake_tokenizer,
        args={"batch_size": 1, "infer_count": None},
        iter_data_list=iter_data_list,
        prompt_index=0,
        bench_hook=None,
        proc_id=0,
        mem_consumption=FakeMemConsumption(),
    )

    assert iter_data_list[0]["latency"] == pytest.approx(250)

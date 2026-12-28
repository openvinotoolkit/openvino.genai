# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch

# Make the llm_bench modules importable when running this file directly
LLM_BENCH_ROOT = Path(__file__).resolve().parents[1]
if str(LLM_BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(LLM_BENCH_ROOT))

from task.visual_language_generation import run_visual_language_generation_optimum  # noqa: E402


def make_model():
    model = MagicMock()
    model.preprocess_inputs.return_value = {"input_ids": torch.tensor([[1, 2]])}
    # generate() returns the prompt too, so only 3 and 4 are new tokens
    model.generate.return_value = torch.tensor([[1, 2, 3, 4]])
    return model


def make_bench_hook(mm_embeddings_times):
    hook = MagicMock()
    hook.get_time_list.return_value = [0.2, 0.1]
    hook.get_time_infer_list.return_value = [0.2, 0.1]
    hook.get_mm_embeddings_time_list.return_value = mm_embeddings_times
    return hook


def test_optimum_mm_embeddings_time_is_reported_in_ms():
    tokenizer = MagicMock()
    tokenizer.batch_decode.return_value = ["a cat"]

    mem_consumption = MagicMock()
    mem_consumption.iter_stop_and_collect_data.return_value = {}

    args = {
        "seed": 42,
        "batch_size": 1,
        "video_frames": None,
        "infer_count": None,
        "end_token_stopping": False,
        "num_beams": 1,
        "output_dir": None,
    }

    results = []
    run_visual_language_generation_optimum(
        inputs={"prompt": "What is in the image?"},
        num=0,
        model=make_model(),
        processor={"tokenizer": tokenizer},
        args=args,
        iter_data_list=results,
        md5_list={0: {}},
        prompt_index=0,
        bench_hook=make_bench_hook(mm_embeddings_times=[0.04, 0.06]),
        model_precision="FP16",
        proc_id=0,
        mem_consumption=mem_consumption,
    )

    # The hook records seconds, the report uses ms: mean(0.04, 0.06) s = 50 ms
    assert results[0]["mm_embeddings_preparation_time"] == pytest.approx(50)

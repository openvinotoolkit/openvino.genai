# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

LLM_BENCH_ROOT = Path(__file__).resolve().parents[1]
if str(LLM_BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(LLM_BENCH_ROOT))

import llm_bench_utils.output_file  # noqa: E402, F401
import llm_bench_utils.ov_utils  # noqa: E402, F401
import llm_bench_utils.pt_utils  # noqa: E402, F401
from task import image_generation  # noqa: E402


class FakePipeline:
    """Follows the diffusers contract: every prompt produces num_images_per_prompt images."""

    def __init__(self):
        self.processor = SimpleNamespace(tokenizer=self.tokenizer)
        self.generated_images = 0

    @staticmethod
    def tokenizer(text, return_tensors):
        return {"input_ids": torch.ones((1, 4), dtype=torch.int64)}

    def __call__(self, prompt, num_images_per_prompt=1, negative_prompt=None, **kwargs):
        prompts = [prompt] if isinstance(prompt, str) else prompt
        if isinstance(negative_prompt, list) and len(negative_prompt) != len(prompts):
            raise ValueError("negative_prompt and prompt must have the same batch size")
        self.generated_images = len(prompts) * num_images_per_prompt
        return SimpleNamespace(images=[Image.new("RGB", (8, 8))] * self.generated_images)


class FakeMemoryMonitor:
    def start(self, iter_num):
        pass

    def iter_stop_and_collect_data(self, iter_num):
        return {}


@pytest.mark.parametrize("model_type", ["StableDiffusion", "QwenImage21"])
@pytest.mark.parametrize("batch_size", [1, 3])
def test_optimum_generates_batch_size_images(tmp_path, monkeypatch, model_type, batch_size):
    # The hook collects metrics from a real pipeline only.
    monkeypatch.setattr(image_generation.metrics_print, "print_metrics", lambda *args, **kwargs: None)
    pipe = FakePipeline()
    args = {
        "seed": 42,
        "model_name": "fake-model",
        "model_type": model_type,
        "num_steps": 1,
        "batch_size": batch_size,
        "output_dir": str(tmp_path),
    }
    iter_data_list = []

    image_generation.run_image_generation(
        {"prompt": "a cat", "guidance_scale": 4.0}, 0, 0, pipe, args, iter_data_list, 0, FakeMemoryMonitor()
    )

    assert pipe.generated_images == batch_size
    assert len(iter_data_list[0]["result_md5"]) == batch_size

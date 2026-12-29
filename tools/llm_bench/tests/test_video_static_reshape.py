# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

# task.image_generation reads these submodules as attributes of the llm_bench_utils package
import llm_bench_utils.ov_utils  # noqa: F401
import llm_bench_utils.pt_utils  # noqa: F401
from task import video_generation


class ModelCreated(Exception):
    pass


@pytest.mark.parametrize(
    "cli_sizes, prompt_sizes, expected",
    [
        ({}, {}, (704, 480, 9)),
        ({"num_frames": 5}, {}, (704, 480, 5)),
        ({"width": 256, "height": 128}, {"width": 512}, (512, 128, 9)),
    ],
)
def test_static_reshape_gets_default_sizes(monkeypatch, cli_sizes, prompt_sizes, expected):
    created_with = {}

    def create_video_gen_model(model_path, device, mem_consumption, **kwargs):
        created_with.update(kwargs)
        raise ModelCreated

    prompter = SimpleNamespace(active_indices=[0], active_items=[{"prompt": "a cat", **prompt_sizes}])
    monkeypatch.setattr(video_generation, "BenchPrompter", lambda args: prompter)
    monkeypatch.setitem(video_generation.FW_UTILS, "ov", SimpleNamespace(create_video_gen_model=create_video_gen_model))

    # analyze_args() stores None for every size which is not set in the command line
    args = dict.fromkeys(["width", "height", "num_steps", "num_frames", "frame_rate"])
    args.update(cli_sizes, static_reshape=True)
    with pytest.raises(ModelCreated):
        video_generation.run_video_generation_benchmark(Path("ltx-video"), "ov", "CPU", args, 0, MagicMock())

    assert (created_with["width"], created_with["height"], created_with["num_frames"]) == expected

# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

LLM_BENCH_ROOT = Path(__file__).resolve().parents[1]
if str(LLM_BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(LLM_BENCH_ROOT))

# the task modules expect these to be imported already, as benchmark.py does
from llm_bench_utils import output_file, ov_utils, pt_utils  # noqa: F401
from llm_bench_utils.parse_json_data import parse_video_json_data
from task import video_generation


@pytest.mark.parametrize(("value", "expected"), [(25, 25), ("25", 25), (23.976, 23.976), ("23.976", 23.976)])
def test_prompt_file_frame_rate_is_not_truncated(value, expected):
    assert parse_video_json_data([{"prompt": "a cat", "frame_rate": value}])[0]["frame_rate"] == expected


@pytest.mark.parametrize(
    ("pipeline_class", "generated"),
    [
        (video_generation.TextToVideoOptimum, ([[]], 1.0)),
        (video_generation.TextToVideoGenAI, MagicMock(video=MagicMock(data=[[]]))),
    ],
)
def test_video_is_saved_with_prompt_file_frame_rate(pipeline_class, generated, monkeypatch):
    pipeline = pipeline_class.__new__(pipeline_class)
    for name, value in {
        "genai": False,
        "seed": 42,
        "rng": MagicMock(),
        "batch_size": 1,
        "width": 64,
        "height": 64,
        "num_steps": 1,
        "num_frames": 9,
        "frame_rate": 25,
        "model_name": "model",
        "output_dir": None,
        "time_collection_hook": MagicMock(),
        "mem_consumption_meter": MagicMock(),
    }.items():
        setattr(pipeline, name, value)
    pipeline.mem_consumption_meter.iter_stop_and_collect_data.return_value = ("", "", "", "")
    monkeypatch.setattr(pipeline, "get_input_tokens_num", lambda prompt: 1)
    monkeypatch.setattr(pipeline, "generate", lambda *args, **kwargs: generated)
    monkeypatch.setattr(video_generation.metrics_print, "print_metrics", MagicMock())
    save_video = MagicMock()
    monkeypatch.setattr(output_file, "output_gen_video", save_video)

    pipeline.run({"prompt": "a cat", "frame_rate": 10.5}, 1, 0, 0, None)
    pipeline.run({"prompt": "a dog"}, 1, 1, 0, None)

    # the second prompt has no frame_rate, so it falls back to the command line one
    assert [call.kwargs["fps"] for call in save_video.call_args_list] == [10.5, 25]

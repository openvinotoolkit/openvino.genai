# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

LLM_BENCH_ROOT = Path(__file__).resolve().parents[1]
if str(LLM_BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(LLM_BENCH_ROOT))

from benchmark import bench_video  # noqa: E402


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("pipeline_class", [bench_video.TextToVideoOptimum, bench_video.TextToVideoGenAI])
def test_video_generation_requests_the_benchmark_batch(monkeypatch, batch_size, pipeline_class):
    monkeypatch.setattr("task.video_generation.set_seed", lambda _: None)
    args = {
        "model_name": "test",
        "batch_size": batch_size,
        "output_dir": None,
        "infer_count": None,
        "seed": 42,
        "num_beams": 1,
    }
    meter = Mock()
    meter.iter_stop_and_collect_data.return_value = (0, 0, 0, 0)
    constructor_args = (Mock(device="cpu"), Mock(), args, Path("test"), meter)
    if pipeline_class is bench_video.TextToVideoOptimum:
        pipeline = pipeline_class(*constructor_args, Mock())
        generation_result = (object(), 0.01)
    else:
        pipeline = pipeline_class(*constructor_args)
        generation_result = object()

    pipeline.get_input_tokens_num = Mock(return_value=1)
    pipeline.generate = Mock(return_value=generation_result)
    pipeline.postprocess_output_info = Mock(return_value=({}, []))

    pipeline.run({"prompt": "A cat"}, 0, 0, 1, None)

    assert pipeline.generate.call_args.args == ("A cat",)
    assert pipeline.generate.call_args.kwargs["num_videos_per_prompt"] == batch_size

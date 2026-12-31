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
@pytest.mark.parametrize("num_videos_per_prompt", [1, 2])
def test_optimum_video_generation_honors_batch_and_num_videos(monkeypatch, batch_size, num_videos_per_prompt):
    # batch_size replicates the prompt (one video per prompt); num_videos_per_prompt
    # asks the pipeline for several videos per prompt. The two are independent.
    monkeypatch.setattr("task.video_generation.set_seed", lambda _: None)
    args = {
        "model_name": "test",
        "batch_size": batch_size,
        "num_videos_per_prompt": num_videos_per_prompt,
        "output_dir": None,
        "infer_count": None,
        "seed": 42,
        "num_beams": 1,
    }
    meter = Mock()
    meter.iter_stop_and_collect_data.return_value = (0, 0, 0, 0)
    pipeline = bench_video.TextToVideoOptimum(Mock(device="cpu"), Mock(), args, Path("test"), meter, Mock())

    pipeline.get_input_tokens_num = Mock(return_value=1)
    pipeline.generate = Mock(return_value=(object(), 0.01))
    pipeline.postprocess_output_info = Mock(return_value=({}, []))

    pipeline.run({"prompt": "A cat"}, 0, 0, 1, None)

    assert pipeline.generate.call_args.args == (["A cat"] * batch_size,)
    assert pipeline.generate.call_args.kwargs["num_videos_per_prompt"] == num_videos_per_prompt

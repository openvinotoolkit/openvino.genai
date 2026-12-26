# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import json
import sys
from pathlib import Path

import pytest

LLM_BENCH_ROOT = Path(__file__).resolve().parents[1]
if str(LLM_BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(LLM_BENCH_ROOT))

from llm_bench_utils.get_use_case import get_use_case  # noqa: E402
from llm_bench_utils.model_utils import MODEL_TYPE_ON_TASK_MAPPING  # noqa: E402

IMAGE_TASKS = ("text-to-image", "image-to-image", "inpainting")
VIDEO_TASKS = ("text-to-video", "image-to-video")


@pytest.mark.parametrize("task", IMAGE_TASKS)
def test_get_use_case_image_tasks(task):
    use_case, model_type, model_name = get_use_case(Path("/models/stable-diffusion-xl"), task=task)
    assert use_case is not None
    assert use_case.task == "image_gen"
    assert model_type == "stable-diffusion-"
    assert model_name == "stable-diffusion-xl"


@pytest.mark.parametrize("task", VIDEO_TASKS)
def test_get_use_case_video_tasks(task):
    use_case, model_type, model_name = get_use_case(Path("/models/ltx-video"), task=task)
    assert use_case is not None
    assert use_case.task == "video_gen"
    assert model_type == "ltx"
    assert model_name == "ltx-video"


@pytest.mark.parametrize(
    "cfg_model_type, cli_model_type, expected_use_case",
    [
        ("sdxl", "text-to-image", "image_gen"),
        ("sdxl", "image-to-image", "image_gen"),
        ("sdxl", "image-inpainting", "image_gen"),
        ("ltx", "text-to-video", "video_gen"),
        ("ltx", "image-to-video", "video_gen"),
    ],
)
def test_get_use_case_from_config_json(tmp_path, cfg_model_type, cli_model_type, expected_use_case):
    mapped_task = MODEL_TYPE_ON_TASK_MAPPING.get(cli_model_type, cli_model_type)
    model_dir = tmp_path / f"local_{cfg_model_type}_model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({"model_type": cfg_model_type}), encoding="utf-8")

    use_case, model_type, model_name = get_use_case(model_dir, task=mapped_task)
    assert use_case.task == expected_use_case
    assert model_type == cfg_model_type
    assert model_name == model_dir.name


@pytest.mark.parametrize(
    "class_name, task_arg, expected_use_case, expected_model_type",
    [
        ("LTXPipeline", "image-to-video", "video_gen", "LTX"),
        ("StableDiffusionPipeline", "text-to-image", "image_gen", "StableDiffusion"),
    ],
)
def test_get_use_case_from_model_index_json(tmp_path, class_name, task_arg, expected_use_case, expected_model_type):
    model_dir = tmp_path / f"diffusers_{expected_model_type.lower()}"
    model_dir.mkdir()
    (model_dir / "model_index.json").write_text(json.dumps({"_class_name": class_name}), encoding="utf-8")

    use_case, model_type, model_name = get_use_case(model_dir, task=task_arg)
    assert use_case.task == expected_use_case
    assert model_type == expected_model_type
    assert model_name == model_dir.name


@pytest.mark.parametrize(
    "dir_name, task_arg, expected_use_case, expected_model_type",
    [
        ("stable-diffusion-xl", "text-to-image", "image_gen", "stable-diffusion-"),
        ("ltx-video", "image-to-video", "video_gen", "ltx"),
    ],
)
def test_get_use_case_folder_name_fallback_without_config(
    tmp_path, dir_name, task_arg, expected_use_case, expected_model_type
):
    model_dir = tmp_path / dir_name
    model_dir.mkdir()

    use_case, model_type, model_name = get_use_case(model_dir, task=task_arg)
    assert use_case.task == expected_use_case
    assert model_type == expected_model_type
    assert model_name == dir_name

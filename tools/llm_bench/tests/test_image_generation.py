# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import pytest

import llm_bench_utils.pt_utils
import llm_bench_utils.ov_utils
from task.image_generation import collects_input_args


@pytest.mark.parametrize(
    "model_name, num_steps",
    [
        ("lcm-dreamshaper", 4),  # LCM name in small letters
        ("LCM-Dreamshaper", 4),  # LCM name with capitals
        ("stable-diffusion", 20),  # non-LCM model
    ],
)
def test_num_inference_steps(model_name, num_steps):
    result = collects_input_args({}, model_name)
    assert result["num_inference_steps"] == num_steps


@pytest.mark.parametrize(
    "model_name, guidance_scale",
    [
        ("sdxl-turbo", 0.0),  # turbo name in small letters
        ("SDXL-Turbo", 0.0),  # turbo name with capitals
        ("stable-diffusion", None),  # name without turbo (no guidance_scale)
    ],
)
def test_guidance_scale(model_name, guidance_scale):
    result = collects_input_args({}, model_name)
    assert result.get("guidance_scale") == guidance_scale

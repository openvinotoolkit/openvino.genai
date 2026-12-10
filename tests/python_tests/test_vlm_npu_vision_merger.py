# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""NPUW_VISION_MERGER of the Qwen2-VL vision embeddings merger."""

import openvino
import pytest
from openvino_genai import VLMPipeline

from test_vlm_pipeline import (
    PROMPTS,
    _get_ov_model,
    _setup_generation_config,
    cat_image,
)
from utils.ov_genai_pipelines import should_skip_npuw_tests

VISION_MERGER_MODEL_ID = "optimum-intel-internal-testing/tiny-random-qwen2vl"
VISION_MERGER_MAX_NEW_TOKENS = 8


def _vision_merger_properties(max_len: int) -> dict:
    npuw_cpu = {"NPUW_DEVICES": "CPU", "NPUW_ONLINE_PIPELINE": "NONE"}
    return {
        # The decoder options in DEVICE_PROPERTIES must not reach the merger.
        "DEVICE_PROPERTIES": {"NPU": {**npuw_cpu, "MAX_PROMPT_LEN": 4096}},
        "MODEL_PROPERTIES": {
            "vision_embeddings_merger": {**npuw_cpu, "NPUW_VISION_MERGER": "YES", "NPUW_VISION_MERGER_MAX_LEN": max_len}
        },
    }


def _generate_greedy(ov_pipe: VLMPipeline, image: openvino.Tensor) -> str:
    generation_config = _setup_generation_config(ov_pipe, max_new_tokens=VISION_MERGER_MAX_NEW_TOKENS, do_sample=False)
    return ov_pipe.generate(PROMPTS[0], images=[image], generation_config=generation_config).texts[0]


@pytest.mark.skipif(**should_skip_npuw_tests())
def test_vlm_npu_vision_merger(cat_image):
    models_path = _get_ov_model(VISION_MERGER_MODEL_ID)
    ov_pipe = VLMPipeline(models_path, "NPU", config=_vision_merger_properties(max_len=1024))
    ref_pipe = VLMPipeline(models_path, "CPU")

    # Different image sizes give different token counts, all handled by the one statically compiled merger.
    for size in (336, 224):
        image = openvino.Tensor(cat_image.resize((size, size)))
        assert _generate_greedy(ov_pipe, image) == _generate_greedy(ref_pipe, image), f"{size}x{size} image"


@pytest.mark.skipif(**should_skip_npuw_tests())
def test_vlm_npu_vision_merger_max_len_is_enforced(cat_image):
    # Only the merger wrapper knows NPUW_VISION_MERGER_MAX_LEN, so the error shows that the merger is routed through it.
    ov_pipe = VLMPipeline(_get_ov_model(VISION_MERGER_MODEL_ID), "NPU", config=_vision_merger_properties(max_len=64))

    with pytest.raises(RuntimeError, match="NPUW_VISION_MERGER_MAX_LEN"):
        _generate_greedy(ov_pipe, openvino.Tensor(cat_image.resize((336, 336))))


def test_vlm_vision_merger_disabled(cat_image):
    models_path = _get_ov_model(VISION_MERGER_MODEL_ID)
    # The NPUW keys of a disabled merger must not reach the CPU plugin.
    properties = {
        "MODEL_PROPERTIES": {
            "vision_embeddings_merger": {"NPUW_VISION_MERGER": "NO", "NPUW_VISION_MERGER_MAX_LEN": 1024}
        }
    }
    ov_pipe = VLMPipeline(models_path, "CPU", config=properties)
    ref_pipe = VLMPipeline(models_path, "CPU")

    image = openvino.Tensor(cat_image)
    assert _generate_greedy(ov_pipe, image) == _generate_greedy(ref_pipe, image)

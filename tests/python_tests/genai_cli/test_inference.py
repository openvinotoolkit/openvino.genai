# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Compares the inference of the models exported by genai-cli with the Hugging Face transformers reference."""

import json
import os
import platform
import subprocess  # nosec B404
import sys
from pathlib import Path

import numpy as np
import openvino as ov
import pytest
from openvino_genai import GenerationConfig, StreamerBase, StreamingStatus
from openvino_genai._cli import uv_env
from openvino_genai._cli.exporters import get_native_exporter
from PIL import Image

from genai_cli.utils import EXPORTS, TASK_PIPELINES, download, export

PROMPT = "What is shown in this image?"
MAX_NEW_TOKENS = 20
IMAGE_HEIGHT, IMAGE_WIDTH = 308, 392
# Tolerance of the sum of the log-probabilities of the generated tokens.
LOG_PROB_ATOL = 1e-2
# Like F32_CONFIG of optimum-intel tests, keeps the CPU plugin from lowering the precision of the computations.
F32_CONFIG = {"INFERENCE_PRECISION_HINT": "f32", "KV_CACHE_PRECISION": "f32"}

# Scripts computing the transformers reference per task, run in a subprocess with the transformers version the model is
# exported with.
REFERENCES = {
    "image-text-to-text": Path(__file__).parent / "references" / "image_text_to_text.py",
}


class _TokenCollector(StreamerBase):
    def __init__(self):
        super().__init__()
        self.tokens = []

    def write(self, token: int | list[int]) -> StreamingStatus:
        self.tokens += token if isinstance(token, list) else [token]
        return StreamingStatus.RUNNING

    def end(self):
        pass


def _python_with_transformers(version: str) -> tuple[list[str], dict[str, str]]:
    """The command running Python with ``transformers==version`` and its environment. As genai-cli does for the export
    (uv_env.reexec_with), uv layers the transformers version on top of the current environment when it differs."""
    requirement = f"transformers=={version}"
    env = dict(os.environ)
    if uv_env.is_satisfied(requirement):
        return [sys.executable], env
    command = [uv_env.find_uv(), "run", "--no-project", "--with", requirement]
    if sys.prefix != sys.base_prefix:
        env["VIRTUAL_ENV"] = sys.prefix
        command.append("--active")
    else:
        command += ["--python", sys.executable]
    return [*command, "python"], env


def test_every_task_has_reference():
    assert {task for _, task in EXPORTS} <= set(REFERENCES)


@pytest.fixture(scope="module", params=EXPORTS, ids=[f"{model_type}-{task}" for model_type, task in EXPORTS])
def compared_export(request, tmp_path_factory) -> tuple[str, Path, Path, dict]:
    """Exports the model and runs the transformers reference; returns the task, the image, the export directory and
    the reference results."""
    model_type, task = request.param
    tmp_path = tmp_path_factory.mktemp(f"{model_type}-{task}")
    model_dir = download(model_type)
    output = tmp_path / "model"
    export(model_dir, output, model_type, ["--task", task])

    image = tmp_path / "image.png"
    # The sides are multiples of 28 (patch size 14 * merge size 2), so the Qwen2-VL preprocessing keeps the image size:
    # the bicubic resizes of the GenAI pipeline and of transformers differ, which changes the tokens of tiny models.
    Image.fromarray(np.random.default_rng(0).integers(0, 256, (IMAGE_HEIGHT, IMAGE_WIDTH, 3), dtype=np.uint8)).save(
        image
    )

    # The reference runs with the transformers version the model is exported with.
    python, env = _python_with_transformers(get_native_exporter(model_type, None).TRANSFORMERS_VERSION)
    reference = tmp_path / "reference.json"
    subprocess.run(
        [*python, REFERENCES[task], str(model_dir), str(image), PROMPT, str(MAX_NEW_TOKENS), str(reference)],
        check=True,
        env=env,
    )
    return task, image, output, json.loads(reference.read_text(encoding="utf-8"))


@pytest.mark.parametrize("attention_backend", ["PA", "SDPA"])
@pytest.mark.parametrize("inputs", ["text", "image"])
def test_compare_to_transformers(compared_export, attention_backend, inputs):
    if attention_backend == "PA" and sys.platform == "darwin" and platform.machine().lower() in {"arm64", "aarch64"}:
        pytest.skip("CVS-194249: CPU PagedAttention requires SVE, unavailable on Apple Silicon")

    task, image, output, reference = compared_export
    pipe = TASK_PIPELINES[task](output, "CPU", ATTENTION_BACKEND=attention_backend, **F32_CONFIG)
    images = [ov.Tensor(np.array(Image.open(image).convert("RGB")))] if inputs == "image" else []
    # logprobs makes the result score the sum of the log-probabilities of the generated tokens.
    config = GenerationConfig(max_new_tokens=MAX_NEW_TOKENS, do_sample=False, ignore_eos=True, logprobs=1)
    streamer = _TokenCollector()
    result = pipe.generate(PROMPT, images=images, generation_config=config, streamer=streamer)

    assert streamer.tokens == reference[inputs]["tokens"]
    assert result.scores[0] == pytest.approx(reference[inputs]["log_prob"], abs=LOG_PROB_ATOL)

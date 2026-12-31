# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import itertools
import json
import sys
import pytest
import logging
import pandas as pd
from PIL import Image

from conftest import (
    CAT_IMAGE,
    INPAINTING_IMAGE,
    INPAINTING_MASK,
    convert_model,
    get_similarity,
    run_wwb,
    write_jsonl_dataset,
    wwb_default_datasets,
)
from wwb_local_datasets import IMAGE_GENERATION_PROMPT

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

local_datasets = wwb_default_datasets(CAT_IMAGE, INPAINTING_IMAGE, INPAINTING_MASK)

OV_IMAGE_MODELS = [
    "optimum-intel-internal-testing/tiny-random-stable-diffusion-xl",
    "optimum-intel-internal-testing/stable-diffusion-3-tiny-random",
    "optimum-intel-internal-testing/tiny-random-flux",
    "optimum-intel-internal-testing/tiny-random-flux-fill",
]
TINY_SD = "hf-internal-testing/tiny-stable-diffusion-torch"
TINY_SDXL = "hf-internal-testing/tiny-stable-diffusion-xl-pipe"


@pytest.mark.parametrize(
    ("model_id", "model_type", "backend", "custom_dataset"),
    [
        (TINY_SD, "image-to-image", "hf", False),
        (TINY_SDXL, "image-to-image", "hf", False),
        (TINY_SD, "text-to-image", "hf", False),
        (TINY_SD, "text-to-image", "hf", True),
        (TINY_SD, "text-to-image", "openvino", False),
        (TINY_SDXL, "text-to-image", "hf", False),
        (TINY_SD, "image-inpainting", "hf", False),
        (TINY_SDXL, "image-inpainting", "hf", False),
    ],
)
def test_image_model_types(model_id, model_type, backend, custom_dataset, tmp_path):
    if model_id == TINY_SD and sys.platform == "darwin":
        pytest.xfail("Ticket 173169")

    gt_file = tmp_path / "test_sd.csv"
    wwb_args = [
        "--base-model",
        model_id,
        "--num-samples",
        "1",
        "--gt-data",
        gt_file,
        "--device",
        "CPU",
        "--model-type",
        model_type,
        "--num-inference-steps",
        "2",
    ]
    if custom_dataset:
        dataset_dir = write_jsonl_dataset(tmp_path / "dataset", "caption", [IMAGE_GENERATION_PROMPT])
        wwb_args += ["--dataset", dataset_dir, "--dataset-field", "caption", "--split", "train"]
    if backend == "hf":
        # The HF pipelines only generate the ground truth: the target is evaluated by the OpenVINO cases
        run_wwb([*wwb_args, "--hf"])
        gt_data = pd.read_csv(gt_file)
        assert len(gt_data) == 1
        if custom_dataset:
            assert gt_data["prompts"].tolist() == [IMAGE_GENERATION_PROMPT]
        assert (tmp_path / "reference").exists()
        return

    output = run_wwb([*wwb_args, "--target-model", model_id])
    assert "Metrics for model" in output
    similarity = get_similarity(output)
    assert similarity >= 0.98


@pytest.mark.parametrize(
    ("model_id", "model_type"),
    list(itertools.product(OV_IMAGE_MODELS,
                           ["image-to-image",
                            "text-to-image",
                            "image-inpainting"
                            ])),
)
def test_image_model_genai(model_id, model_type, tmp_path):
    if ("flux-fill" in model_id) and (model_type != "image-inpainting"):
        pytest.skip(reason="FLUX-Fill is supported as inpainting only")
    if model_id == "optimum-intel-internal-testing/tiny-random-flux" and model_type == "image-to-image":
        pytest.xfail("Randomly wwb died with <Signals.SIGABRT: 6>. Ticket 170878")

    mac_arm64_skip = any(substring in model_id for substring in ('stable-diffusion-xl',
                                                                 'tiny-random-stable-diffusion',
                                                                 'stable-diffusion-3',
                                                                 'tiny-random-flux'))

    if mac_arm64_skip and sys.platform == 'darwin':
        pytest.xfail("Ticket 173169")

    GT_FILE = tmp_path / "gt.csv"
    MODEL_PATH = convert_model(model_id)

    run_wwb([
        "--base-model",
        model_id,
        "--num-samples",
        "1",
        "--gt-data",
        GT_FILE,
        "--device",
        "CPU",
        "--model-type",
        model_type,
        "--num-inference-steps",
        "2",
    ])
    assert GT_FILE.exists()
    assert (tmp_path / "reference").exists()

    output = run_wwb(
        [
            "--target-model",
            MODEL_PATH,
            "--num-samples",
            "1",
            "--gt-data",
            GT_FILE,
            "--device",
            "CPU",
            "--model-type",
            model_type,
            "--genai",
            "--num-inference-steps",
            "2",
            "--taylorseer-config",
            '{"disable_cache_after_step": 0}',
            "--output",
            tmp_path,
        ]
    )

    assert "Metrics for model" in output
    similarity = get_similarity(output)
    assert similarity >= 0.97751  # Ticket 166496
    assert (tmp_path / "target").exists()
    assert (tmp_path / "target.csv").exists()

    # test w/o models
    output = run_wwb(
        [
            "--target-data",
            tmp_path / "target.csv",
            "--num-samples",
            "1",
            "--gt-data",
            GT_FILE,
            "--device",
            "CPU",
            "--model-type",
            model_type,
            "--num-inference-steps",
            "2",
        ]
    )
    assert get_similarity(output) == similarity


def test_image_model_genai_with_taylorseer(tmp_path):
    if sys.platform == "darwin":
        pytest.xfail("Ticket 173169")

    model_id = "optimum-intel-internal-testing/stable-diffusion-3-tiny-random"
    model_type = "text-to-image"

    GT_FILE = tmp_path / "gt.csv"
    MODEL_PATH = convert_model(model_id)

    run_wwb(
        [
            "--base-model",
            model_id,
            "--num-samples",
            "1",
            "--gt-data",
            GT_FILE,
            "--device",
            "CPU",
            "--model-type",
            model_type,
            "--num-inference-steps",
            "4",
        ]
    )
    assert GT_FILE.exists()
    assert (tmp_path / "reference").exists()

    # Test with TaylorSeer partial config
    output = run_wwb(
        [
            "--target-model",
            MODEL_PATH,
            "--num-samples",
            "1",
            "--gt-data",
            GT_FILE,
            "--device",
            "CPU",
            "--model-type",
            model_type,
            "--genai",
            "--num-inference-steps",
            "4",
            "--taylorseer-config",
            '{"cache_interval": 5, "disable_cache_before_step": 2, "disable_cache_after_step": 4}',
        ]
    )

    assert "Metrics for model" in output
    assert "TaylorSeer config:" in output
    similarity = get_similarity(output)
    assert similarity >= 0.98


def test_multi_image_to_image_genai_with_local_manifest(tmp_path):
    first_image = tmp_path / "first.png"
    second_image = tmp_path / "second.png"
    Image.new("RGB", (64, 64), "red").save(first_image)
    Image.new("RGB", (64, 64), "blue").save(second_image)

    manifest = tmp_path / "multi_image.json"
    manifest.write_text(
        json.dumps(
            [
                {
                    "prompts": "Place the object from Picture 1 into the scene from Picture 2.",
                    "images": [first_image.name, second_image.name],
                }
            ]
        ),
        encoding="utf-8",
    )

    model_id = "optimum-intel-internal-testing/tiny-random-qwen-image-2.1"
    model_path = convert_model(model_id)
    gt_file = tmp_path / "gt.csv"

    run_wwb(
        [
            "--base-model",
            model_path,
            "--gt-data",
            gt_file,
            "--model-type",
            "multi-image-to-image",
            "--dataset",
            manifest,
            "--image-dir",
            tmp_path,
            "--num-samples",
            "1",
            "--image-size",
            "256",
            "--num-inference-steps",
            "2",
            "--device",
            "CPU",
            "--genai",
        ]
    )

    assert gt_file.exists()
    with Image.open(tmp_path / "reference" / "0.png") as image:
        assert image.size == (256, 256)

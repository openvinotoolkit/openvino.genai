#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Print the image generation modes that a diffusers pipeline supports."""

import argparse
import inspect
import json
from pathlib import Path

import diffusers
from diffusers.pipelines.auto_pipeline import (
    AUTO_IMAGE2IMAGE_PIPELINES_MAPPING,
    AUTO_TEXT2IMAGE_PIPELINES_MAPPING,
    _get_task_class,
)
from huggingface_hub import hf_hub_download


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_id", help="HuggingFace model id or local model directory")
    args = parser.parse_args()

    model_path = Path(args.model_id)
    if model_path.is_dir():
        model_index = model_path / "model_index.json"
    else:
        model_index = Path(hf_hub_download(args.model_id, "model_index.json"))
    with model_index.open() as file:
        class_name = json.load(file)["_class_name"]
    call = inspect.signature(getattr(diffusers, class_name).__call__).parameters
    modes = []
    if _get_task_class(AUTO_TEXT2IMAGE_PIPELINES_MAPPING, class_name, False):
        modes.append("text-to-image")
    if _get_task_class(AUTO_IMAGE2IMAGE_PIPELINES_MAPPING, class_name, False) or "image" in call:
        modes.append("image-to-image")
    print(json.dumps({"class_name": class_name, "modes": modes or ["text-to-image"]}))


if __name__ == "__main__":
    main()

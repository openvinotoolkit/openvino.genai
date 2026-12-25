#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Detect whether a model is an LLM, an image-only VLM or a VLM with video input from its config files.

Works before export: the config files of a Hugging Face checkpoint are enough.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

LLM = "llm"
VLM_IMAGE = "vlm-image"
VLM_VIDEO = "vlm-video"

EXPORT_TASK_BY_KIND = {
    LLM: "text-generation-with-past",
    VLM_IMAGE: "image-text-to-text",
    VLM_VIDEO: "image-text-to-text",
}

CONFIG_FILE = "config.json"
PREPROCESSOR_CONFIG_FILE = "preprocessor_config.json"
PROCESSOR_CONFIG_FILE = "processor_config.json"
VIDEO_PREPROCESSOR_CONFIG_FILE = "video_preprocessor_config.json"
CONFIG_FILES = [CONFIG_FILE, PREPROCESSOR_CONFIG_FILE, PROCESSOR_CONFIG_FILE, VIDEO_PREPROCESSOR_CONFIG_FILE]

VISION_CONFIG_KEYS = ("vision_config", "mm_vision_tower", "image_token_id", "image_token_index")
VIDEO_CONFIG_KEYS = ("video_token_id", "video_token_index")


@dataclass
class ModelKind:
    kind: str
    evidence: list[str]

    @property
    def export_task(self) -> str:
        return EXPORT_TASK_BY_KIND[self.kind]


def _read_json_if_exists(path: Path) -> dict:
    if not path.is_file():
        return {}
    with open(path, encoding="utf-8") as config_file:
        return json.load(config_file)


def _collect_vision_evidence(config: dict, preprocessor_config: dict, processor_config: dict) -> list[str]:
    evidence = [f"{CONFIG_FILE} has {key}" for key in VISION_CONFIG_KEYS if key in config]
    if "image_processor_type" in preprocessor_config:
        evidence.append(f"{PREPROCESSOR_CONFIG_FILE} has image_processor_type")
    if "image_processor" in processor_config:
        evidence.append(f"{PROCESSOR_CONFIG_FILE} has an image_processor section")
    return evidence


def _collect_video_evidence(config_dir: Path, config: dict, processor_config: dict) -> list[str]:
    evidence = [f"{CONFIG_FILE} has {key}" for key in VIDEO_CONFIG_KEYS if key in config]
    if (config_dir / VIDEO_PREPROCESSOR_CONFIG_FILE).is_file():
        evidence.append(f"{VIDEO_PREPROCESSOR_CONFIG_FILE} exists")
    if "video_processor" in processor_config:
        evidence.append(f"{PROCESSOR_CONFIG_FILE} has a video_processor section")
    return evidence


def fetch_config_files(model_id: str) -> Path:
    """Download only the config files of a Hugging Face model and return the directory holding them."""
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model_id, allow_patterns=CONFIG_FILES))


def detect_model_kind(config_dir: Path) -> ModelKind:
    """Classify a model from the config files in a Hugging Face checkpoint or an exported OpenVINO IR directory."""
    if not (config_dir / CONFIG_FILE).is_file():
        raise ValueError(f"Cannot detect model kind: '{config_dir}' has no {CONFIG_FILE}.")
    config = _read_json_if_exists(config_dir / CONFIG_FILE)
    preprocessor_config = _read_json_if_exists(config_dir / PREPROCESSOR_CONFIG_FILE)
    processor_config = _read_json_if_exists(config_dir / PROCESSOR_CONFIG_FILE)

    vision_evidence = _collect_vision_evidence(config, preprocessor_config, processor_config)
    video_evidence = _collect_video_evidence(config_dir, config, processor_config)
    if video_evidence:
        return ModelKind(VLM_VIDEO, vision_evidence + video_evidence)
    if vision_evidence:
        return ModelKind(VLM_IMAGE, [*vision_evidence, "no video processor config or video token in config files"])
    return ModelKind(LLM, ["no vision or video config, processor or token in config files"])


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Detect the kind of a model from its config files, before export:\n"
            f"  {LLM}        - no vision input\n"
            f"  {VLM_IMAGE}  - VLM with image input only\n"
            f"  {VLM_VIDEO}  - VLM with image and video input\n\n"
            f"Only {', '.join(CONFIG_FILES)} are read; weights are not downloaded.\n"
            f"A model without vision input is reported as {LLM}; the config files checked here do not tell\n"
            "text generation from embedding, reranking or speech models."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "model",
        help="Hugging Face model ID (org/model), or path to a local Hugging Face checkpoint or exported "
        "OpenVINO IR directory. An existing directory is used as a local path",
    )
    args = parser.parse_args()

    config_dir = Path(args.model) if Path(args.model).is_dir() else fetch_config_files(args.model)
    model_kind = detect_model_kind(config_dir)
    print(f"kind: {model_kind.kind}")
    print(f"export task: {model_kind.export_task}")
    print("evidence:")
    for item in model_kind.evidence:
        print(f"  - {item}")


if __name__ == "__main__":
    main()

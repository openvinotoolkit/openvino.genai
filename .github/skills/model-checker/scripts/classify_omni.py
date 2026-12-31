#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Classify a checkpoint as omni and its speech path (talker, in-stream or separate-tts) from its raw config.json, without running model code."""

import argparse
import json
import re
from pathlib import Path

SPEECH_OUT_KEYS = ("talker_config", "tts_config", "audio_out_token_id")


def classify(config: dict) -> str:
    model_type = config["model_type"]
    if not re.fullmatch(r"[a-z0-9_-]+", model_type):
        raise ValueError(f"unexpected model_type {model_type!r}")
    speech_out = any(key in config for key in SPEECH_OUT_KEYS) or True in (
        config.get("enable_audio_output"),
        config.get("init_tts"),
    )
    # Standalone TTS checkpoints such as Qwen3-TTS also carry talker_config, but take no image or audio input.
    omni = (speech_out or "omni" in model_type) and "tts_model_type" not in config
    if not omni:
        speech = "-"
    elif "talker_config" in config:
        speech = "talker"
    elif "tts_config" in config:
        speech = "separate-tts"
    else:
        speech = "in-stream"
    return f"model_type={model_type} omni={omni} speech={speech} auto_map={'auto_map' in config}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path, help="Directory with config.json (HF snapshot or OpenVINO IR)")
    args = parser.parse_args()

    config_path = args.model_dir / "config.json"
    if not config_path.is_file():
        # Diffusion checkpoints ship model_index.json and no top-level config.json; they are never omni.
        print("model_type=- omni=False speech=- auto_map=False")
        return
    config = json.loads(config_path.read_text())
    line = classify(config)
    out_dir = Path(".model_enabler") / config["model_type"] / "omni_check"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "step0_config.log").write_text(line + "\n")
    print(line)


if __name__ == "__main__":
    main()

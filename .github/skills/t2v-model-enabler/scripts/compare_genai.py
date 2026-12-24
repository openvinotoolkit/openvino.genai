#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Run GenAI Text2VideoPipeline with the settings of a make_reference.py output and compare video and audio with it.

Runs on CPU at f32 with ``TorchGenerator(seed)``, which reproduces ``torch.Generator().manual_seed(seed)``: both sides
start from the same noise if they draw the same shapes in the same order. Exits with a non-zero code on a mismatch.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import openvino_genai as ov_genai


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path, help="Exported OpenVINO model directory")
    parser.add_argument("--reference", required=True, type=Path, help="make_reference.py output .npz")
    parser.add_argument("--video-tolerance", type=float, default=1.0, help="Max abs diff out of 255 (rounding: 1)")
    parser.add_argument("--audio-tolerance", type=float, default=1e-4)
    parser.add_argument("--save", type=Path, help="Save the GenAI video and audio to this .npz, e.g. to look at them")
    args = parser.parse_args()

    reference = np.load(args.reference)
    settings = json.loads(str(reference["settings"]))
    seed = settings.pop("seed")
    prompt = settings.pop("prompt")

    pipe = ov_genai.Text2VideoPipeline(args.model_dir, "CPU", INFERENCE_PRECISION_HINT="f32")
    result = pipe.generate(prompt, generator=ov_genai.TorchGenerator(seed), **settings)
    video = result.video.data.astype(np.float32)
    ref_video = reference["video"].astype(np.float32)

    match = True
    if video.shape != ref_video.shape:
        print(f"[MISMATCH] video shape GenAI={list(video.shape)} reference={list(ref_video.shape)}")
        match = False
    else:
        diff = np.abs(video - ref_video)
        per_frame = diff.transpose(1, 0, 2, 3, 4).reshape(diff.shape[1], -1).max(1)
        video_ok = diff.max() <= args.video_tolerance
        match &= bool(video_ok)
        print(f"[{'MATCH' if video_ok else 'MISMATCH'}] video max {diff.max():.0f} mean {diff.mean():.4f}")
        print(f"  per-frame max {per_frame.astype(int).tolist()}")

    if "audio" in reference:
        ref_audio = reference["audio"]
        audio = np.asarray(result.audio.data)
        if audio.shape != ref_audio.shape:
            print(f"[MISMATCH] audio shape GenAI={list(audio.shape)} reference={list(ref_audio.shape)}")
            match = False
        else:
            audio_diff = float(np.abs(audio - ref_audio).max())
            audio_ok = audio_diff <= args.audio_tolerance
            match &= audio_ok
            print(f"[{'MATCH' if audio_ok else 'MISMATCH'}] audio max {audio_diff:.2e}")

    if args.save:
        np.savez(args.save, video=result.video.data, audio=np.asarray(result.audio.data))
    print(f"\nAll match: {match}")
    sys.exit(0 if match else 1)


if __name__ == "__main__":
    main()

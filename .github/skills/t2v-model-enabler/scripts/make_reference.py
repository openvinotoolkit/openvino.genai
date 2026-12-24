#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Generate the reference video (and audio) of a text-to-video model with a fixed seed, for compare_genai.py.

The reference is either the diffusers pipeline run on the original checkpoint (``--reference diffusers``, the only
choice for a genai-cli export) or optimum-intel's OpenVINO pipeline run on the export (``--reference optimum-intel``,
for an optimum-intel export: both sides then run the same IRs). Run it in the reference environment: for a genai-cli
export, with the exporter's pinned transformers and diffusers versions.

The output .npz holds ``video`` as uint8 [batch, frames, height, width, 3] (the GenAI layout), ``audio`` when the
pipeline produces audio, and ``settings``: the call settings, which compare_genai.py passes to GenAI unchanged.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def load_pipeline(reference: str, model: str):
    if reference == "diffusers":
        from diffusers import DiffusionPipeline

        return DiffusionPipeline.from_pretrained(model, torch_dtype=torch.float32)
    from optimum.intel import OVPipelineForText2Video

    return OVPipelineForText2Video.from_pretrained(model, ov_config={"INFERENCE_PRECISION_HINT": "f32"})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", required=True, choices=["diffusers", "optimum-intel"])
    parser.add_argument(
        "--model", required=True, help="diffusers: Hub id or checkpoint directory; optimum-intel: the export directory"
    )
    parser.add_argument("--out", required=True, type=Path, help="Output .npz")
    parser.add_argument("--prompt", default="", help="Tiny fixtures with an <unk>-only vocabulary need ''")
    parser.add_argument("--negative-prompt")
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--num-frames", type=int, default=9)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--guidance-scale", type=float)
    parser.add_argument("--frame-rate", type=float, help="Only for pipelines that take it (LTX)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--extra", default="{}", help="Other call kwargs as JSON, passed to GenAI as well")
    args = parser.parse_args()

    # Every setting is passed explicitly: the defaults of the reference and of GenAI may differ.
    settings = {
        "prompt": args.prompt,
        "height": args.height,
        "width": args.width,
        "num_frames": args.num_frames,
        "num_inference_steps": args.steps,
        **json.loads(args.extra),
    }
    for name, value in (
        ("negative_prompt", args.negative_prompt),
        ("guidance_scale", args.guidance_scale),
        ("frame_rate", args.frame_rate),
    ):
        if value is not None:
            settings[name] = value

    pipe = load_pipeline(args.reference, args.model)
    with torch.no_grad():
        output = pipe(**settings, generator=torch.Generator().manual_seed(args.seed), output_type="np")
    video = np.round(np.asarray(output.frames) * 255.0).astype(np.uint8)  # "np" frames are floats in [0, 1]
    arrays = {"video": video}
    audio = getattr(output, "audio", None)
    if audio is not None:
        arrays["audio"] = audio.float().numpy() if isinstance(audio, torch.Tensor) else np.asarray(audio, np.float32)

    settings["seed"] = args.seed
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, settings=json.dumps(settings), **arrays)
    print(f"{args.reference} reference: video {list(video.shape)}", end="")
    print(f", audio {list(arrays['audio'].shape)}" if "audio" in arrays else "", end="")
    print(f" -> {args.out}")


if __name__ == "__main__":
    main()

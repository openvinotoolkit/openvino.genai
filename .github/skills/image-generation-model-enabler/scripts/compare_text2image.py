#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Compare GenAI Text2ImagePipeline with optimum-intel on several prompts with a fixed seed."""

import argparse
import inspect
import sys
from pathlib import Path

import numpy as np
import openvino_genai
import torch
from optimum.intel import OVPipelineForText2Image

PROMPTS = ["a photo of a cat sitting on a sofa", "a red car on a mountain road", "a bowl of fruit on a table"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path, help="Exported OpenVINO IR model directory")
    parser.add_argument("--out-dir", required=True, type=Path, help="Directory for the generated images")
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--guidance-scale", type=float, help="Pass to both pipelines when their defaults differ")
    parser.add_argument(
        "--negative-prompt", help="Required by pipelines that enable true CFG only with a negative prompt"
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    extra = {"width": args.width, "height": args.height, "num_inference_steps": args.steps}
    if args.negative_prompt is not None:
        extra["negative_prompt"] = args.negative_prompt

    ov_pipe = OVPipelineForText2Image.from_pretrained(args.model_dir, device="CPU")
    pipe = openvino_genai.Text2ImagePipeline(args.model_dir, "CPU")

    genai_extra, oi_extra = dict(extra), dict(extra)
    if args.guidance_scale is not None:
        genai_extra["guidance_scale"] = args.guidance_scale
        # GenAI guidance_scale is true_cfg_scale for references without guidance_scale (Qwen-Image 2.1).
        reference_args = inspect.signature(ov_pipe.auto_model_class.__call__).parameters
        oi_extra["guidance_scale" if "guidance_scale" in reference_args else "true_cfg_scale"] = args.guidance_scale

    all_match = True
    for index, prompt in enumerate(PROMPTS):
        oi_image = ov_pipe(prompt, generator=torch.Generator("cpu").manual_seed(args.seed), **oi_extra).images[0]
        oi = np.asarray(oi_image.convert("RGB"), dtype=np.float32)

        result = pipe.generate(prompt, generator=openvino_genai.TorchGenerator(args.seed), **genai_extra)
        genai = result.data[0].astype(np.float32)

        finite = np.isfinite(genai).all()
        not_constant = genai.std() > 1.0
        mean_abs_diff = np.abs(oi - genai).mean() if oi.shape == genai.shape else float("inf")
        match = finite and not_constant and mean_abs_diff < 2.0
        all_match = all_match and match

        oi_image.save(args.out_dir / f"t2i_{index}_optimum.png")
        np.save(args.out_dir / f"t2i_{index}_genai.npy", result.data[0])
        print(f"[{'MATCH' if match else 'MISMATCH'}] {prompt[:50]}")
        print(f"  shape OI={oi.shape} GenAI={genai.shape} mean_abs_diff={mean_abs_diff:.3f} std={genai.std():.2f}")

    print(f"\nAll match: {all_match}")
    sys.exit(0 if all_match else 1)


if __name__ == "__main__":
    main()

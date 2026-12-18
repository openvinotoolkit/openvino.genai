#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Compare GenAI Image2ImagePipeline with optimum-intel on several prompts with a fixed seed."""

import argparse
import inspect
import sys
from pathlib import Path

import numpy as np
import openvino_genai
import requests
import torch
from openvino import Tensor
from optimum.intel.openvino import OVPipelineForImage2Image
from PIL import Image

# The first image is the one used by tools/llm_bench/prompts/stable-diffusion-i2i.jsonl.
IMAGE_URLS = [
    "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/diffusers/cat.png",
    "http://images.cocodataset.org/val2017/000000152740.jpg",
]
PROMPTS = ["a cat wearing a wizard hat", "a cat in the style of a watercolor painting", "a robot cat"]


def load(url: str) -> Image.Image:
    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()
    return Image.open(response.raw).convert("RGB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path, help="Exported OpenVINO IR model directory")
    parser.add_argument("--out-dir", required=True, type=Path, help="Directory for the generated images")
    parser.add_argument("--multi-image", action="store_true", help="Also compare one prompt with two input images")
    parser.add_argument("--strength", type=float, default=0.8)
    parser.add_argument(
        "--no-strength", action="store_true", help="For pipelines whose __call__ has no strength argument"
    )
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
    sources = [load(url) for url in (IMAGE_URLS if args.multi_image else IMAGE_URLS[:1])]
    cases = [("single", sources[:1])] + ([("multi", sources)] if args.multi_image else [])
    extra = {"width": args.width, "height": args.height, "num_inference_steps": args.steps}
    if not args.no_strength:
        extra["strength"] = args.strength
    if args.negative_prompt is not None:
        extra["negative_prompt"] = args.negative_prompt

    ov_pipe = OVPipelineForImage2Image.from_pretrained(args.model_dir, device="CPU")
    pipe = openvino_genai.Image2ImagePipeline(args.model_dir, "CPU")
    reference_args = inspect.signature(ov_pipe.auto_model_class.__call__).parameters
    # Pipelines without width/height (SD 1.x/2.x, SDXL, LCM img2img) take the output size from the input image.
    size_from_input = "width" not in reference_args

    genai_extra, oi_extra = dict(extra), dict(extra)
    if args.guidance_scale is not None:
        genai_extra["guidance_scale"] = args.guidance_scale
        # GenAI guidance_scale is true_cfg_scale for references without guidance_scale (Qwen-Image 2.1).
        oi_extra["guidance_scale" if "guidance_scale" in reference_args else "true_cfg_scale"] = args.guidance_scale

    all_match = True
    single_results = {}
    for case, images in cases:
        if size_from_input:
            images = [image.resize((args.width, args.height)) for image in images]
        tensors = [Tensor(np.asarray(image, dtype=np.uint8)[None]) for image in images]
        for index, prompt in enumerate(PROMPTS):
            oi_image = ov_pipe(
                prompt,
                image=images if len(images) > 1 else images[0],
                generator=torch.Generator("cpu").manual_seed(args.seed),
                **oi_extra,
            ).images[0]
            oi = np.asarray(oi_image.convert("RGB"), dtype=np.float32)

            result = pipe.generate(
                prompt,
                tensors if len(tensors) > 1 else tensors[0],
                generator=openvino_genai.TorchGenerator(args.seed),
                **genai_extra,
            )
            genai = result.data[0].astype(np.float32)

            one_output = result.data.shape[0] == 1
            finite = np.isfinite(genai).all()
            not_constant = genai.std() > 1.0
            mean_abs_diff = np.abs(oi - genai).mean() if oi.shape == genai.shape else float("inf")
            if case == "single":
                single_results[index] = genai
                differs = True
            else:
                # Several reference images must change the result, not only the first one.
                differs = np.abs(genai - single_results[index]).mean() > 1.0
            match = one_output and finite and not_constant and differs and mean_abs_diff < 2.0
            all_match = all_match and match

            oi_image.save(args.out_dir / f"i2i_{case}_{index}_optimum.png")
            Image.fromarray(result.data[0]).save(args.out_dir / f"i2i_{case}_{index}_genai.png")
            print(f"[{'MATCH' if match else 'MISMATCH'}] {case}: {prompt[:50]}")
            print(f"  mean_abs_diff={mean_abs_diff:.3f} std={genai.std():.2f} differs_from_single={differs}")

    print(f"\nAll match: {all_match}")
    sys.exit(0 if all_match else 1)


if __name__ == "__main__":
    main()

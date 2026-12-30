# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Diffusers reference for genai_cli/test_inference.py, run in a subprocess with the transformers and diffusers versions
the model is exported with.

Runs the text-to-video pipeline of the checkpoint in fp32 with a seeded torch.Generator, which
openvino_genai.TorchGenerator reproduces, and saves the video as uint8 [batch, frames, height, width, 3], the layout of
the GenAI pipeline output.

Usage: python text_to_video.py <model_dir> <prompt> <negative_prompt> <seed> <generate kwargs as JSON> <output.npy>
"""

import json
import sys

import numpy as np
import torch
from diffusers import DiffusionPipeline


def main(model_dir: str, prompt: str, negative_prompt: str, seed: str, kwargs: str, output: str) -> None:
    pipe = DiffusionPipeline.from_pretrained(model_dir, torch_dtype=torch.float32)
    with torch.no_grad():
        frames = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            generator=torch.Generator().manual_seed(int(seed)),
            output_type="np",
            **json.loads(kwargs),
        ).frames
    np.save(output, np.round(np.asarray(frames) * 255.0).astype(np.uint8))


if __name__ == "__main__":
    main(*sys.argv[1:])

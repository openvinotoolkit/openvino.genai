# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Runs wwb with its default Hugging Face datasets replaced by small local datasets.

The default datasets of wwb are streamed from the Hugging Face Hub, which makes the tests slow and
dependent on the Hub. conftest.run_wwb starts this script instead of the wwb entry point when the
WWB_TEST_DATA_DIR environment variable is set. The variable points to the media files downloaded by the
fixtures that conftest.wwb_default_datasets creates. Each replacement function reads its media only when wwb
calls it. The prompts and media are the ones of the llm_bench sample tests.
"""

import os
import sys
from pathlib import Path

WWB_TEST_DATA_DIR = "WWB_TEST_DATA_DIR"

CAT_IMAGE = "cat.png"
INPAINTING_IMAGE = "overture-creations.png"
INPAINTING_MASK = "overture-creations-mask.png"
VIDEO = "video0.mp4"
AUDIO = "how_are_you_doing_today.wav"

TEXT_QUESTIONS = [
    "Why is the Sun yellow?",
    "What is OpenVINO?",
    "Tell me the plot of Mulan.",
]
IMAGE_GENERATION_PROMPT = (
    "side profile centered painted portrait, Gandhi rolling a blunt, Gloomhaven, matte painting concept art, "
    "art nouveau, 8K HD Resolution, beautifully background"
)
IMAGE_TO_IMAGE_PROMPT = "cat wizard, gandalf, lord of the rings, detailed, fantasy, cute, adorable, Pixar, Disney, 8k"
IMAGE_TO_VIDEO_PROMPT = "The cat stretches, blinks, and slowly turns its head toward the camera while its tail sways."
VIDEO_NEGATIVE_PROMPT = "worst quality, inconsistent motion, blurry, jittery, distorted"
VLM_IMAGE_PROMPT = "What animal is this?"
VLM_VIDEO_PROMPT = "What is presented in the video?"
IMAGE_EMBEDDING_PROMPT = "Represent this image"
VIDEO_EMBEDDING_PROMPT = "Represent this video"


def _take(rows, num_samples):
    return rows if num_samples is None else rows[:num_samples]


def _load_image(path: Path):
    from PIL import Image

    with Image.open(path) as image:
        return image.convert("RGB")


def _load_video(path: Path, num_frames: int):
    import numpy as np
    from transformers.video_utils import load_video

    # Same frame sampling as whowhatbench.utils.prepare_default_data_video
    def sample_indices_fn(metadata, **kwargs):
        total_num_frames = metadata.total_num_frames
        if num_frames < total_num_frames:
            return np.arange(0, total_num_frames, total_num_frames / num_frames, dtype=int)
        return np.arange(0, total_num_frames, dtype=int)

    return load_video(str(path), backend="opencv", sample_indices_fn=sample_indices_fn)[0]


def install(data_dir: Path) -> None:
    """Replaces the functions of whowhatbench that stream default datasets from the Hugging Face Hub."""
    from whowhatbench import (
        embeddings_evaluator,
        im2im_evaluator,
        inpaint_evaluator,
        reranking_evaluator,
        visualtext_evaluator,
        wwb,
    )
    from whowhatbench.image2video_evaluator import Image2VideoEvaluator
    from whowhatbench.utils import to_mono_16k

    def text_embedding_data(num_samples=None):
        return _take([{"passages": TEXT_QUESTIONS}], num_samples)

    def image_embedding_data(num_samples=None):
        rows = [{"images": [_load_image(data_dir / CAT_IMAGE)], "passages": [IMAGE_EMBEDDING_PROMPT]}]
        return _take(rows, num_samples)

    def video_embedding_data(num_samples=None, num_frames=10):
        video = _load_video(data_dir / VIDEO, num_frames)
        return _take([{"passages": [VIDEO_EMBEDDING_PROMPT], "videos": [video]}], num_samples)

    def reranking_data(num_samples=None):
        return _take([{"query": query, "passages": TEXT_QUESTIONS} for query in TEXT_QUESTIONS], num_samples)

    def visual_text_image_data(num_samples=None):
        rows = [{"prompts": VLM_IMAGE_PROMPT, "images": _load_image(data_dir / CAT_IMAGE), "videos": None}]
        return _take(rows, num_samples)

    def visual_text_video_data(num_samples=None, num_frames=10):
        rows = [{"prompts": VLM_VIDEO_PROMPT, "images": None, "videos": _load_video(data_dir / VIDEO, num_frames)}]
        return _take(rows, num_samples)

    def image_to_image_data(num_samples=None):
        return _take([{"prompts": IMAGE_TO_IMAGE_PROMPT, "images": _load_image(data_dir / CAT_IMAGE)}], num_samples)

    def inpainting_data(num_samples=None):
        rows = [
            {
                "prompts": IMAGE_GENERATION_PROMPT,
                "images": _load_image(data_dir / INPAINTING_IMAGE),
                "masks": _load_image(data_dir / INPAINTING_MASK),
            }
        ]
        return _take(rows, num_samples)

    def image_to_video_data(self):
        return {
            "prompt": [IMAGE_TO_VIDEO_PROMPT],
            "negative_prompt": [VIDEO_NEGATIVE_PROMPT],
            "width": [256],
            "height": [256],
            "guidance_scale": [3.0],
            "images": [_load_image(data_dir / CAT_IMAGE)],
        }

    load_audio_dataset = wwb.load_audio_dataset

    def audio_data(args):
        if args.dataset:
            return load_audio_dataset(args)
        import soundfile as sf

        audio, sampling_rate = sf.read(data_dir / AUDIO, dtype="float32")
        return {"prompts": [AUDIO], "audio": [to_mono_16k(audio, sampling_rate)]}

    embeddings_evaluator.prepare_default_text_data = text_embedding_data
    embeddings_evaluator.prepare_default_image_data = image_embedding_data
    embeddings_evaluator.prepare_default_data_video = video_embedding_data
    reranking_evaluator.prepare_default_data = reranking_data
    visualtext_evaluator.prepare_default_data_image = visual_text_image_data
    visualtext_evaluator.prepare_default_data_video = visual_text_video_data
    im2im_evaluator.prepare_default_data = image_to_image_data
    inpaint_evaluator.prepare_default_data = inpainting_data
    Image2VideoEvaluator.collect_default_data = image_to_video_data
    wwb.load_audio_dataset = audio_data


if __name__ == "__main__":
    from whowhatbench import wwb

    if os.environ.get(WWB_TEST_DATA_DIR):
        install(Path(os.environ[WWB_TEST_DATA_DIR]))
    sys.exit(wwb.main())

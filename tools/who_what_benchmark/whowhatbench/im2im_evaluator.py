# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import os
from typing import Any, Union

import datasets
import pandas as pd
from PIL import Image
from tqdm import tqdm
from transformers import set_seed
import torch

from .utils import genai_generator, is_bagel_model_dir, parquet_generate_tables, patched_parquet
from .registry import register_evaluator
from .text2image_evaluator import Text2ImageEvaluator

from .whowhat_metrics import ImageSimilarity


def preprocess_fn(example):
    return {
        "prompts": example["Instruction_VLM-LLM"],
        "images": example["source_img"],
    }


def prepare_default_data(num_samples=None):
    DATASET_NAME = "paint-by-inpaint/PIPE"
    NUM_SAMPLES = 10 if num_samples is None else num_samples
    set_seed(42)
    default_dataset = datasets.load_dataset(
        DATASET_NAME, split="test", streaming=True
    ).filter(lambda example: example["Instruction_VLM-LLM"] != "").take(NUM_SAMPLES)
    return default_dataset.map(
        lambda x: preprocess_fn(x), remove_columns=default_dataset.column_names
    )


@register_evaluator("image-to-image")
class Image2ImageEvaluator(Text2ImageEvaluator):
    DEFAULT_IMAGE_SIZE = None

    def __init__(
        self,
        base_model: Any = None,
        gt_data: str = None,
        test_data: Union[str, list] = None,
        metrics="similarity",
        similarity_model_id: str = "openai/clip-vit-large-patch14",
        num_inference_steps=None,
        crop_prompts=True,
        num_samples=None,
        gen_image_fn=None,
        seed=42,
        is_genai=False,
        image_dir=None,
        resolution=None,
    ) -> None:
        assert (
            base_model is not None or gt_data is not None
        ), "Text generation pipeline for evaluation or ground trush data must be defined"

        self.test_data = test_data
        self.metrics = metrics
        self.crop_prompt = crop_prompts
        self.num_samples = num_samples
        self.num_inference_steps = num_inference_steps or self.DEFAULT_NUM_INFERENCE_STEPS
        self.seed = seed
        self.similarity = None
        self.similarity = ImageSimilarity(similarity_model_id)
        self.last_cmp = None
        self.gt_dir = os.path.dirname(gt_data or "")
        self.generation_fn = gen_image_fn
        self.is_genai = is_genai
        self.resolution = resolution
        self.image_dir = image_dir

        if base_model:
            self.gt_data = self._generate_data(
                base_model, gen_image_fn, os.path.join(self.gt_dir, "reference")
            )
        else:
            self.gt_data = pd.read_csv(gt_data, keep_default_na=False)

    def _generate_data(self, model, gen_image_fn=None, image_dir="reference"):
        def default_gen_image_fn(model, prompt, image, num_inference_steps, generator=None, **generation_kwargs):
            kwargs = {
                "prompt": prompt,
                "image": image,
                "num_inference_steps": num_inference_steps,
                "output_type": "pil",
                "strength": 0.8,
                "generator": generator,
                **generation_kwargs,
            }
            if model.__class__.__name__ in ("QwenImage21Pipeline", "OVQwenImage21Img2ImgPipeline"):
                # Qwen Image 2.1 conditions on image tokens and does not support the img2img strength argument.
                kwargs.pop("strength")
                if "guidance_scale" in kwargs:
                    kwargs["true_cfg_scale"] = kwargs.pop("guidance_scale")
            with torch.no_grad():
                output = model(**kwargs)
            return output.images[0]

        generation_fn = gen_image_fn or default_gen_image_fn

        if self.test_data:
            if isinstance(self.test_data, str):
                data = pd.read_csv(self.test_data)
            else:
                if isinstance(self.test_data, dict):
                    assert "prompts" in self.test_data
                    assert "images" in self.test_data
                    data = dict(self.test_data)
                data = pd.DataFrame.from_dict(data)
        else:
            with patched_parquet(parquet_generate_tables):
                data = pd.DataFrame.from_dict(self._prepare_default_data())

        if self.num_samples is not None:
            data = data.iloc[: self.num_samples]
        output_images = []
        rng = torch.Generator(device="cpu")
        is_bagel = self.is_genai and is_bagel_model_dir(getattr(model, "model_dir", None) or ".")

        if not os.path.exists(image_dir):
            os.makedirs(image_dir)

        for i, row in tqdm(enumerate(data.to_dict("records")), total=len(data), desc="Evaluate pipeline"):
            set_seed(self.seed)
            rng = rng.manual_seed(self.seed)
            generation_kwargs = {
                key: row[key]
                for key in ("negative_prompt", "guidance_scale", "width", "height")
                if key in row and pd.notna(row[key])
            }
            if is_bagel:
                # BAGEL keeps the size of the input images. Sizes asked for by the caller are an error, the
                # sizes and negative prompts of the built-in dataset are settings for other models.
                requested = ["--image-size"] if self.resolution is not None else []
                if self.test_data:
                    requested += [key for key in ("width", "height", "negative_prompt") if key in generation_kwargs]
                if requested:
                    raise ValueError(
                        "BAGEL edits take the size of the input images and no negative prompt, these can't be "
                        f"used: {', '.join(requested)}"
                    )
                for key in ("width", "height", "negative_prompt"):
                    generation_kwargs.pop(key, None)
            else:
                if self.resolution is not None:
                    generation_kwargs["height"], generation_kwargs["width"] = self.resolution
                for key in ("width", "height"):
                    size = generation_kwargs.get(key, self.DEFAULT_IMAGE_SIZE)
                    if size is not None:
                        if isinstance(size, float) and not size.is_integer():
                            raise ValueError(f"'{key}' must be an integer, got {size}")
                        generation_kwargs[key] = int(size)
            output = generation_fn(
                model,
                row["prompts"],
                image=self._resolve_conditioning_images(row["images"]),
                num_inference_steps=self.num_inference_steps,
                generator=genai_generator(model, self.seed) if self.is_genai else rng,
                **generation_kwargs,
            )
            image_path = os.path.join(image_dir, f"{i}.png")
            output.save(image_path)
            output_images.append(image_path)

        res_data = {"prompts": list(data["prompts"]), "images": output_images}
        df = pd.DataFrame(res_data)

        return df

    def _prepare_default_data(self):
        return prepare_default_data(self.num_samples)

    def _resolve_conditioning_images(self, image):
        if isinstance(image, str):
            if not os.path.isabs(image) and self.image_dir:
                image = os.path.join(self.image_dir, image)
            return Image.open(image).convert("RGB")
        return image

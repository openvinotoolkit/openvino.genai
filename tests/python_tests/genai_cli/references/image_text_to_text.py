# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Transformers reference for genai_cli/test_inference.py, run in a subprocess with the transformers version the model
is exported with.

Runs the image-text-to-text model on the prompt, without and with the image, and saves the greedily generated tokens
and the sum of their log-probabilities. The end of sequence token is disabled, so that max_new_tokens tokens are
compared.

Usage: python image_text_to_text.py <model_dir> <image> <prompt> <max_new_tokens> <output.json>
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer, GenerationConfig

MESSAGES = (
    ("text", lambda image, prompt: [{"type": "text", "text": prompt}]),
    ("image", lambda image, prompt: [{"type": "image", "image": image}, {"type": "text", "text": prompt}]),
)


def _internvl_chat_tiles(image: Image.Image, image_size: int, max_num: int = 12) -> torch.Tensor:
    """The dynamic tiling of the InternVL model cards (dynamic_preprocess with a thumbnail, bicubic resize)."""
    width, height = image.size
    ratios = sorted(
        {(i, j) for n in range(1, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1) if i * j <= max_num},
        key=lambda ratio: ratio[0] * ratio[1],
    )
    best_diff, best = float("inf"), (1, 1)
    for ratio in ratios:
        diff = abs(width / height - ratio[0] / ratio[1])
        if diff < best_diff:
            best_diff, best = diff, ratio
        elif diff == best_diff and width * height > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
            best = ratio
    resized = image.resize((image_size * best[0], image_size * best[1]), Image.Resampling.BICUBIC)
    tiles = [
        resized.crop(((i % best[0]) * image_size, (i // best[0]) * image_size, (i % best[0] + 1) * image_size,
                      (i // best[0] + 1) * image_size))
        for i in range(best[0] * best[1])
    ]
    if len(tiles) != 1:
        tiles.append(image.resize((image_size, image_size), Image.Resampling.BICUBIC))
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    pixels = np.stack([(np.asarray(tile, dtype=np.float32) / 255.0 - mean) / std for tile in tiles])
    return torch.from_numpy(pixels.transpose(0, 3, 1, 2).astype(np.float32))


def internvl_chat(model_dir: str, image_path: str, prompt: str, max_new_tokens: str) -> dict:
    """InternVL checkpoints in the internvl_chat format: remote code without a processor class. The image is tiled
    as in the model cards, and the prompt is laid out as ov::genai::InputsEmbedderInternVLChat does."""
    model = AutoModel.from_pretrained(model_dir, trust_remote_code=True, torch_dtype=torch.float32).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model.img_context_token_id = tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
    # generate() takes the values left at their defaults in the passed config from the model generation config.
    model.language_model.generation_config.eos_token_id = None
    config = GenerationConfig(max_new_tokens=int(max_new_tokens), do_sample=False)
    image = Image.open(image_path).convert("RGB")
    results = {}
    for name, content in MESSAGES:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": content(image, prompt)}], tokenize=False, add_generation_prompt=True
        )
        pixel_values = None
        if name == "image":
            pixel_values = _internvl_chat_tiles(image, model.config.force_image_size)
            image_tokens = "<IMG_CONTEXT>" * (model.num_image_token * pixel_values.shape[0])
            text = text.replace("<image>", f"<img>{image_tokens}</img>", 1)
        inputs = tokenizer(text, return_tensors="pt")
        outputs = model.generate(
            pixel_values=pixel_values,
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            generation_config=config,
            output_logits=True,
            return_dict_in_generate=True,
        )
        # Generation from inputs_embeds returns the new tokens only.
        tokens = outputs.sequences[0]
        log_prob = sum(torch.log_softmax(logits[0], -1)[token].item() for logits, token in zip(outputs.logits, tokens))
        results[name] = {"tokens": tokens.tolist(), "log_prob": log_prob}
    return results


def image_text_to_text(model_dir: str, image_path: str, prompt: str, max_new_tokens: str) -> dict:
    model = AutoModelForImageTextToText.from_pretrained(model_dir, trust_remote_code=True, dtype=torch.float32).eval()
    processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
    # generate() takes the values left at their defaults in the passed config from the model generation config.
    model.generation_config.eos_token_id = None
    config = GenerationConfig(max_new_tokens=int(max_new_tokens), do_sample=False)
    results = {}
    for name, content in MESSAGES:
        inputs = processor.apply_chat_template(
            [{"role": "user", "content": content(Image.open(image_path), prompt)}],
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
        with torch.no_grad():
            outputs = model.generate(
                **inputs, generation_config=config, output_logits=True, return_dict_in_generate=True
            )
        tokens = outputs.sequences[0, inputs["input_ids"].shape[1] :]
        log_prob = sum(torch.log_softmax(logits[0], -1)[token].item() for logits, token in zip(outputs.logits, tokens))
        results[name] = {"tokens": tokens.tolist(), "log_prob": log_prob}
    return results


def main(model_dir: str, image_path: str, prompt: str, max_new_tokens: str, output: str) -> None:
    model_type = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8")).get("model_type")
    if model_type == "internvl_chat":
        results = internvl_chat(model_dir, image_path, prompt, max_new_tokens)
    else:
        results = image_text_to_text(model_dir, image_path, prompt, max_new_tokens)
    with open(output, "w", encoding="utf-8") as file:
        json.dump(results, file)


if __name__ == "__main__":
    main(*sys.argv[1:])

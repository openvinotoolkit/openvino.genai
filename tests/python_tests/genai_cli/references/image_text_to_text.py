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

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, GenerationConfig


# InternVL (internvl_chat) remote code: tile size, image tokens and tags of InternVLChatModel.chat.
_INTERNVL_IMAGE_TOKENS_PER_TILE = 256
_INTERNVL_MAX_TILES = 12


def _internvl_tiles(image: Image.Image, image_size: int) -> list[Image.Image]:
    """dynamic_preprocess of the InternVL model cards (ov::genai::VisionEncoderInternVLChat does the same)."""
    width, height = image.size
    aspect_ratio = width / height
    target_ratios = sorted(
        {
            (i, j)
            for n in range(1, _INTERNVL_MAX_TILES + 1)
            for i in range(1, n + 1)
            for j in range(1, n + 1)
            if i * j <= _INTERNVL_MAX_TILES
        },
        key=lambda ratio: ratio[0] * ratio[1],
    )
    best_ratio, best_diff = (1, 1), float("inf")
    for ratio in target_ratios:
        diff = abs(aspect_ratio - ratio[0] / ratio[1])
        if diff < best_diff:
            best_ratio, best_diff = ratio, diff
        elif diff == best_diff and width * height > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
            best_ratio = ratio
    columns, rows = best_ratio
    resized = image.resize((image_size * columns, image_size * rows), Image.BICUBIC)
    tiles = [
        resized.crop(((i % columns) * image_size, (i // columns) * image_size, (i % columns + 1) * image_size,
                      (i // columns + 1) * image_size))
        for i in range(columns * rows)
    ]
    if len(tiles) != 1:
        tiles.append(image.resize((image_size, image_size), Image.BICUBIC))
    return tiles


def _internvl_chat(model_dir: str, image_path: str, prompt: str, config: GenerationConfig) -> dict:
    """Reference of internvl_chat checkpoints, whose remote code has no processor and no AutoModelForImageTextToText."""
    import numpy as np
    from transformers import AutoModel, AutoTokenizer

    model = AutoModel.from_pretrained(
        model_dir, trust_remote_code=True, dtype=torch.float32, use_flash_attn=False
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    with open(f"{model_dir}/chat_template.jinja", encoding="utf-8") as file:
        chat_template = file.read()
    with open(f"{model_dir}/preprocessor_config.json", encoding="utf-8") as file:
        preprocessor_config = json.load(file)
    mean = np.array(preprocessor_config["image_mean"], dtype=np.float32)
    std = np.array(preprocessor_config["image_std"], dtype=np.float32)
    image_size = model.config.force_image_size or model.config.vision_config.image_size
    model.language_model.generation_config.eos_token_id = None

    results = {}
    for name in ("text", "image"):
        content = prompt
        pixel_values = None
        if name == "image":
            tiles = _internvl_tiles(Image.open(image_path).convert("RGB"), image_size)
            pixels = np.stack([(np.asarray(tile, dtype=np.float32) / 255 - mean) / std for tile in tiles])
            pixel_values = torch.from_numpy(pixels).permute(0, 3, 1, 2)
            content = "<image>\n" + prompt
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            chat_template=chat_template,
            tokenize=False,
            add_generation_prompt=True,
        )
        if pixel_values is not None:
            image_tokens = "<IMG_CONTEXT>" * (_INTERNVL_IMAGE_TOKENS_PER_TILE * pixel_values.shape[0])
            text = text.replace("<image>", f"<img>{image_tokens}</img>", 1)
        input_ids = tokenizer(text, return_tensors="pt").input_ids
        with torch.no_grad():
            inputs_embeds = model.language_model.get_input_embeddings()(input_ids)
            if pixel_values is not None:
                image_embeds = model.extract_feature(pixel_values).reshape(-1, inputs_embeds.shape[-1])
                selected = input_ids[0] == tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
                inputs_embeds[0, selected] = image_embeds
            outputs = model.language_model.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=torch.ones_like(input_ids),
                generation_config=config,
                output_logits=True,
                return_dict_in_generate=True,
            )
        # With inputs_embeds only, the generated sequences hold the new tokens only.
        tokens = outputs.sequences[0, -len(outputs.logits) :]
        log_prob = sum(torch.log_softmax(logits[0], -1)[token].item() for logits, token in zip(outputs.logits, tokens))
        results[name] = {"tokens": tokens.tolist(), "log_prob": log_prob}
    return results


def main(model_dir: str, image_path: str, prompt: str, max_new_tokens: str, output: str) -> None:
    with open(f"{model_dir}/config.json", encoding="utf-8") as file:
        model_type = json.load(file).get("model_type")
    if model_type == "internvl_chat":
        config = GenerationConfig(max_new_tokens=int(max_new_tokens), do_sample=False)
        with open(output, "w", encoding="utf-8") as file:
            json.dump(_internvl_chat(model_dir, image_path, prompt, config), file)
        return
    model = AutoModelForImageTextToText.from_pretrained(model_dir, trust_remote_code=True, dtype=torch.float32).eval()
    processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
    # generate() takes the values left at their defaults in the passed config from the model generation config.
    model.generation_config.eos_token_id = None
    config = GenerationConfig(max_new_tokens=int(max_new_tokens), do_sample=False)
    results = {}
    for name, content in (
        ("text", [{"type": "text", "text": prompt}]),
        ("image", [{"type": "image", "image": Image.open(image_path)}, {"type": "text", "text": prompt}]),
    ):
        inputs = processor.apply_chat_template(
            [{"role": "user", "content": content}],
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
    with open(output, "w", encoding="utf-8") as file:
        json.dump(results, file)


if __name__ == "__main__":
    main(*sys.argv[1:])

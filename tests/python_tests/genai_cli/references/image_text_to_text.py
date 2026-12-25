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
from transformers import AutoConfig, AutoModel, AutoModelForImageTextToText, AutoProcessor, GenerationConfig


def _minicpmv_generate(model_dir: str, image_path: str, prompt: str, config: GenerationConfig) -> dict:
    """MiniCPM-V remote code has no chat template processor and its generate() always stops at the end of sequence
    tokens: the prompt is laid out as MiniCPMV.chat does, and the language model generates from the input embeddings."""
    model = AutoModel.from_pretrained(model_dir, trust_remote_code=True, torch_dtype=torch.float32).eval()
    processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
    # generate() takes the values left at their defaults in the passed config from the model generation config.
    model.llm.generation_config.eos_token_id = None
    results = {}
    for name, images in (("text", []), ("image", [Image.open(image_path).convert("RGB")])):
        # The parentheses are required here, unlike in the "<image>./</image>" tag of the GenAI MiniCPM-V pipeline
        # (src/cpp/src/visual_language/minicpm/classes.cpp): MiniCPMVProcessor counts the images with the regular
        # expression "(<image>./</image>)", where the parentheses are a group, but splits the prompt with the same
        # string taken literally, so only "(<image>./</image>)" in the prompt is replaced with the image tokens.
        content = "\n".join(["(<image>./</image>)"] * len(images) + [prompt])
        text = processor.tokenizer.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
        )
        inputs = processor([text], [images], return_tensors="pt")
        with torch.no_grad():
            inputs_embeds, _ = model.get_vllm_embedding(inputs)
            outputs = model.llm.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=inputs["attention_mask"],
                generation_config=config,
                output_logits=True,
                return_dict_in_generate=True,
            )
        # generate() from inputs_embeds returns the new tokens only.
        tokens = outputs.sequences[0]
        log_prob = sum(torch.log_softmax(logits[0], -1)[token].item() for logits, token in zip(outputs.logits, tokens))
        results[name] = {"tokens": tokens.tolist(), "log_prob": log_prob}
    return results


def main(model_dir: str, image_path: str, prompt: str, max_new_tokens: str, output: str) -> None:
    if AutoConfig.from_pretrained(model_dir, trust_remote_code=True).model_type == "minicpmv":
        config = GenerationConfig(max_new_tokens=int(max_new_tokens), do_sample=False)
        results = _minicpmv_generate(model_dir, image_path, prompt, config)
        with open(output, "w", encoding="utf-8") as file:
            json.dump(results, file)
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

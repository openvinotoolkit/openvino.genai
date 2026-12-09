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


def main(model_dir: str, image_path: str, prompt: str, max_new_tokens: str, output: str) -> None:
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

#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import argparse

import numpy as np
import openvino as ov
import openvino_genai
from PIL import Image


def read_image(path: str) -> ov.Tensor:
    with Image.open(path) as image:
        return ov.Tensor(np.array(image.convert("RGB")))


def build_prompt(ocr_text: str) -> str:
    # The prompt is part of MiniCPM-OCR-Jev: the model is trained with exactly this text and this order of the
    # original image, the OCR text, the rendered image and the instruction, so don't change it.
    instruction = (
        "第一张图是原图，第二张图是上述 OCR 文本渲染得到的图片。\n"
        "请判断该 OCR 文本及其对应渲染图是否与原图内容一致。\n"
        "这是一个二分类任务：一致标为 1，不一致标为 0。"
    )
    return (
        f"<|im_start|>user\n<ov_genai_image_0>\nOCR文本：\n{ocr_text}\n<ov_genai_image_1>\n{instruction}"
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir")
    parser.add_argument("ocr_text", help="OCR text to verify")
    parser.add_argument("original_image", help="Original image the text was recognized from")
    parser.add_argument("rendered_image", help="Image rendered from the OCR text")
    args = parser.parse_args()

    device = "CPU"  # GPU can be used as well

    pipeline = openvino_genai.ClassificationPipeline(args.model_dir, device)

    images = [read_image(args.original_image), read_image(args.rendered_image)]
    result = pipeline.classify(build_prompt(args.ocr_text), images=images)

    # Label 1 means that the OCR text is consistent with the original image.
    print(f"OCR consistency probability: {result.scores[0][1]:.4f}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import argparse
import openvino_genai


def streamer(subword):
    print(subword, end="", flush=True)
    return openvino_genai.StreamingStatus.RUNNING


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir")
    parser.add_argument("guard_model_dir")
    parser.add_argument("prompt")
    parser.add_argument("guard_device", nargs="?", default="CPU")
    args = parser.parse_args()

    device = "CPU"
    pipe = openvino_genai.LLMPipeline(args.model_dir, device)
    # The guard model runs independently of the guarded model, so it can be placed on another device
    guard = openvino_genai.Guard(args.guard_model_dir, args.guard_device)

    # Moderate the response every 4 tokens; generation stops at the first violation and the flagged tokens are removed
    results = pipe.generate(
        args.prompt,
        max_new_tokens=100,
        guard=guard,
        guard_config=openvino_genai.GuardConfig(chunk_size=4),
        streamer=streamer,
    )
    print("\n----------")
    print(results.guard)
    if results.guard.flagged:
        print("Returned text:", results.texts[0])


if "__main__" == __name__:
    main()

#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import argparse

import openvino_genai


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir")
    parser.add_argument("predictor_path", help="LES predictor file in safetensors format")
    parser.add_argument("prompt")
    parser.add_argument("--offload_ratio", type=int, default=50, help="%% of the routed experts offloaded to disk")
    parser.add_argument("device", nargs="?", default="GPU", help=argparse.SUPPRESS)  # for tests only
    args = parser.parse_args()

    # Lookahead expert scheduling (LES) for Mixture-of-Experts models with offloaded experts, supported only on GPU:
    # offload_ratio % of the routed experts stay on disk (in the model weights file) and are loaded to the GPU on demand.
    # The LES predictor tells the GPU plugin which experts the next MoE layer is likely to select, so it can start
    # loading them in advance. The predictor does not change the generated text, only the decode speed.
    properties = {"les_predictor": args.predictor_path}
    if args.device.startswith("GPU"):  # other devices run only in tests, they ignore the predictor
        properties["OFFLOAD_RATIO"] = args.offload_ratio
    pipe = openvino_genai.LLMPipeline(args.model_dir, args.device, **properties)

    config = openvino_genai.GenerationConfig()
    config.max_new_tokens = 100
    result = pipe.generate([args.prompt], config)  # a list of prompts gives DecodedResults with perf_metrics
    print(result.texts[0])

    metrics = result.perf_metrics
    print(f"\nTTFT {metrics.get_ttft().mean:.1f} ms, decode {metrics.get_throughput().mean:.1f} tokens/s")


if "__main__" == __name__:
    main()

#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import argparse
import statistics
import time

import numpy as np
import openvino_genai
from openvino import Tensor
from PIL import Image


def create_pipeline(args, props):
    if args.task == "vqa":
        return openvino_genai.VLMPipeline(args.model_dir, args.device, **props)
    if args.task == "t2i":
        return openvino_genai.Text2ImagePipeline(args.model_dir, args.device, **props)
    return openvino_genai.Image2ImagePipeline(args.model_dir, args.device, **props)


def generation_kwargs(args) -> dict:
    kwargs = {"num_inference_steps": args.steps, "guidance_scale": args.cfg_text, "rng_seed": args.seed}
    if args.task in ("edit", "frames"):
        kwargs["cfg_img_scale"] = args.cfg_img
    if args.cfg_renorm:
        kwargs["cfg_renorm_type"] = args.cfg_renorm
    if args.task == "frames":
        # the frames that follow the input frames, decoded together at the end
        kwargs["num_frames"] = args.num_frames
        if args.frame_labels is not None:
            kwargs["frame_labels"] = args.frame_labels
    if args.task == "t2i" and args.size:
        kwargs["height"] = kwargs["width"] = args.size
    if args.task in ("edit", "frames") and args.image_size:
        # without these the VAE resize enlarges inputs smaller than vae_min_size (512) of preprocessor_config.json
        kwargs["vae_min_size"] = kwargs["vae_max_size"] = args.image_size
    return kwargs


def run_task(pipe, args, images):
    if args.task == "vqa":
        return pipe.generate(args.prompt, images=images, max_new_tokens=args.max_new_tokens)
    if args.task == "t2i":
        return pipe.generate(args.prompt, **generation_kwargs(args))
    return pipe.generate(args.prompt, images, **generation_kwargs(args))


def print_benchmark(pipe, args, latencies, result):
    """load time, latency over the timed iterations and the metrics of the last iteration"""
    print(
        f"\nlatency over {len(latencies)} iterations: mean {statistics.mean(latencies):.3f} s, "
        f"median {statistics.median(latencies):.3f} s, min {min(latencies):.3f} s, max {max(latencies):.3f} s"
    )
    if args.task == "vqa":
        perf = result.perf_metrics
        print(f"load time: {perf.get_load_time() / 1e3:.1f} s")
        print(f"TTFT: {perf.get_ttft().mean:.1f} ms, TPOT: {perf.get_tpot().mean:.1f} ms/token")
        print(f"throughput: {perf.get_throughput().mean:.2f} tokens/s")
        return
    perf = pipe.get_performance_metrics()
    print(f"load time: {perf.get_load_time() / 1e3:.1f} s")
    print(f"denoising step: {perf.get_iteration_duration().mean:.1f} ms")
    print(f"transformer call: {perf.get_transformer_infer_duration().mean:.1f} ms")
    for name, ms in perf.get_text_encoder_infer_duration().items():
        print(f"{name}: {ms:.1f} ms")
    if args.task != "t2i":
        print(f"vae encoder: {perf.get_vae_encoder_infer_duration():.1f} ms")
    print(f"vae decoder: {perf.get_vae_decoder_infer_duration():.1f} ms")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir", help="Path to the model directory")
    parser.add_argument("device", help="Device to run the model on (e.g. CPU, GPU, NPU)")
    parser.add_argument("task", choices=["vqa", "t2i", "edit", "frames"])
    parser.add_argument("prompt")
    parser.add_argument("images", nargs="*", help="Input images (vqa, at least one for edit and frames)")
    parser.add_argument("--max-new-tokens", type=int, default=256, help="Generated tokens (vqa)")
    parser.add_argument("--steps", type=int, default=50, help="Denoising steps (t2i, edit, frames)")
    parser.add_argument("--size", type=int, help="Output size (t2i); 512 by default")
    parser.add_argument("--cfg-text", type=float, default=4.0, help="Text guidance scale, 1 disables guidance")
    parser.add_argument("--cfg-img", type=float, default=2.0, help="Image guidance scale (edit, frames), 1 disables it")
    parser.add_argument(
        "--cfg-renorm",
        choices=["global", "channel", "text_channel"],
        help="Guidance renormalization; defaults to text_channel for edit and frames (as BAGEL editing), else global",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-frames", type=int, default=3, help="Frames to generate (frames)")
    parser.add_argument(
        "--frame-labels",
        nargs="*",
        help="Text before each input frame (frames), one per frame; defaults to 'Frame 1 (t-2):' .. 'Frame 3 (t, "
        "current):' for 3 frames, no values for none",
    )
    parser.add_argument("--image-size", type=int, help="Resize the input images to SIZE x SIZE")
    parser.add_argument("--props", default="", help="Device properties K=V;K=V, e.g. MAX_PROMPT_LEN=4096")
    parser.add_argument(
        "--config-file", help="JSON file of compile properties, for all models or per model (t2i, edit, frames)"
    )
    parser.add_argument("--warmup", type=int, default=0, help="Untimed runs before the timed ones")
    parser.add_argument("--iterations", type=int, default=0, help="Timed runs; prints a benchmark report if set")
    args = parser.parse_args()
    if args.task in ("edit", "frames") and not args.images:
        parser.error(f"{args.task} requires an image")
    if args.task == "vqa" and args.config_file:
        parser.error("--config-file applies to t2i, edit and frames")

    props = dict(kv.split("=", 1) for kv in args.props.split(";") if kv)
    for key in ("MAX_PROMPT_LEN", "MIN_RESPONSE_LEN"):
        if key in props:
            props[key] = int(props[key])
    if args.config_file:
        props["BAGEL_CONFIG_FILE"] = args.config_file
    pipe = create_pipeline(args, props)
    pil_images = [Image.open(path).convert("RGB") for path in args.images]
    if args.image_size:
        pil_images = [image.resize((args.image_size, args.image_size), Image.BICUBIC) for image in pil_images]
    images = [Tensor(np.array(image)[None]) for image in pil_images]

    for _ in range(args.warmup):
        run_task(pipe, args, images)
    latencies = []
    for _ in range(max(args.iterations, 1)):
        start = time.perf_counter()
        result = run_task(pipe, args, images)
        latencies.append(time.perf_counter() - start)

    if args.task == "vqa":
        print(result.texts[0])
    elif args.task == "frames":
        for i, frame in enumerate(result.data):
            Image.fromarray(frame).save(f"next_frame_{i}.bmp")
    else:
        Image.fromarray(result.data[0]).save("image.bmp")
    if args.iterations:
        print_benchmark(pipe, args, latencies, result)


if __name__ == "__main__":
    main()

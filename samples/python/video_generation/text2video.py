#!/usr/bin/env python3
# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import argparse
import openvino_genai
from video_utils import save_audio, save_video


def main():
    parser = argparse.ArgumentParser(description="Generate video from text prompt using OpenVINO GenAI")
    parser.add_argument("model_dir", help="Path to the model directory")
    parser.add_argument("prompt", help="Text prompt for video generation")
    parser.add_argument("num_frames", type=int, nargs="?", help="Number of frames to generate")
    args = parser.parse_args()

    pipe = openvino_genai.Text2VideoPipeline(args.model_dir, "CPU")  # GPU can be used as well

    frame_rate = 25
    recipe = dict(
        negative_prompt="worst quality, inconsistent motion, blurry, jittery, distorted",
        num_frames=args.num_frames or 161,
        num_inference_steps=25,
        frame_rate=frame_rate,
        guidance_scale=3,
    )
    default_config = pipe.get_generation_config()
    if default_config.num_frames == 0:
        # LTX-2.5, whose duration head picks the frame count from the prompt: keep its own recipe, e.g. the distilled
        # transformer's 8 fixed steps with guidance off, which the settings above would replace
        frame_rate = default_config.frame_rate
        recipe = {} if args.num_frames is None else dict(num_frames=args.num_frames)

    def callback(step, num_steps, latent):
        print(f"Generation step {step + 1} / {num_steps}")
        return False

    output = pipe.generate(
        args.prompt,
        height=480,
        width=704,
        num_videos_per_prompt=1,
        callback=callback,
        # LTX-2.5 can rewrite a short prompt into the detailed description it was trained on, with the prompt
        # enhancer it ships (off by default). To opt in:
        # enable_prompt_enhancement=True,
        **recipe,
    )

    save_video("genai_video.avi", output.video, frame_rate)
    # TODO: Combine audio and video into one file inside GenAI for LTX-2, so users don't need ffmpeg.
    # Models that generate audio (LTX-2) return it as a separate track. To combine both into one file:
    #   ffmpeg -i genai_video.avi -i genai_audio.wav genai_video.mp4
    if output.audio_sample_rate:
        save_audio("genai_audio.wav", output.audio, output.audio_sample_rate)

    print(f"\nPerformance metrics:")
    print(f"  Load time: {output.perf_metrics.get_load_time():.2f} ms")
    print(f"  Generate duration: {output.perf_metrics.get_generate_duration():.2f} ms")
    print(f"  Transformer duration: {output.perf_metrics.get_transformer_infer_duration().mean:.2f} ms")
    print(f"  VAE decoder duration: {output.perf_metrics.get_vae_decoder_infer_duration():.2f} ms")


if __name__ == "__main__":
    main()

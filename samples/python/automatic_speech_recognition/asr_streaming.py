#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import argparse
import time

import librosa
import openvino_genai

SAMPLE_RATE = 16000
BLOCK_SEC = 0.5


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir", help="Path to the Qwen3-ASR model directory")
    parser.add_argument("wav_file_path", help="Path to the WAV file")
    parser.add_argument("device", nargs="?", default="CPU", help="Device to run the model on (default: CPU)")
    args = parser.parse_args()

    pipe = openvino_genai.ASRPipeline(args.model_dir, args.device)

    # Each decode pass is capped, so a pass cannot run for long if the model repeats itself.
    generation_config = pipe.get_generation_config()
    generation_config.max_new_tokens = 32

    session = openvino_genai.ASRStreamingSession(pipe, generation_config=generation_config)

    # Pipeline expects normalized audio sampled at 16 kHz.
    audio, _ = librosa.load(args.wav_file_path, sr=SAMPLE_RATE)
    block_size = int(BLOCK_SEC * SAMPLE_RATE)

    for start in range(0, len(audio), block_size):
        # push() only buffers audio. The sleep simulates live capture.
        session.push(audio[start : start + block_size].tolist())
        time.sleep(BLOCK_SEC)

        # read() runs a decode pass once a full chunk is buffered, and returns None until the next one.
        while (result := session.read()) is not None:
            print(result.new_committed_text, end="", flush=True)

    session.end()
    while (result := session.read()) is not None:
        print(result.new_committed_text, end="", flush=True)
    print()


if "__main__" == __name__:
    main()

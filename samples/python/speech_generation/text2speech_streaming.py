#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Speaks text while it arrives with Text2SpeechStreamingSession (Qwen3-TTS).

A producer thread pushes the text word by word, the way an LLM reply arrives. The main thread reads the audio as soon
as it is ready and prints a timeline with the latency of every result. Then the same text is generated in one go with
Text2SpeechPipeline.generate() as a baseline.
"""

import argparse
import re
import threading
import time

import numpy as np
import openvino as ov
import openvino_genai
import soundfile as sf

SAMPLE_RATE = 24000


class StreamReport:
    """Prints one timeline line per result and collects the timing of the stream."""

    def __init__(self, num_words: int):
        self.num_words = num_words
        self.words_pushed = 0
        self.text_start = None  # Time the first word was pushed.
        self.last_word_time = None  # Time the last word was pushed.
        self.first_audio_time = None
        self.final_audio_time = None
        self.setup_ms = 0.0  # Time to construct the session, which prepares the voice and the start of the prompt.
        self.compute_ms = 0.0  # Total time spent in read(), i.e. the inference cost of the whole stream.
        self.late_ms = []  # By how much each chunk arrived after the playback position that needs it.
        self.chunks = []

    def add(self, result: openvino_genai.Text2SpeechStreamingResult, read_ms: float, now: float) -> None:
        # read_ms: time spent in Text2SpeechStreamingSession.read() since the previous result.
        samples = np.array(result.speech.data, dtype=np.float32).reshape(-1)
        self.chunks.append(samples)
        self.compute_ms += read_ms
        start_sec = result.start_sample / result.output_sample_rate
        end_sec = (result.start_sample + samples.size) / result.output_sample_rate
        if samples.size > 0:
            if self.first_audio_time is None:
                self.first_audio_time = now
            # Playback starts with the first audio and then runs in real time: the audio starting at start_sec is
            # needed at first_audio_time + start_sec. Arriving later than that is a stall.
            self.late_ms.append(max(0.0, (now - self.first_audio_time - start_sec) * 1000))
        if result.is_final:
            self.final_audio_time = now
        kind = "final" if result.is_final else "partial"
        print(
            f"{kind:<7} audio {start_sec:5.2f}-{end_sec:5.2f} s | read {read_ms:6.0f} ms | "
            f"at {now - self.text_start:6.2f} s | words pushed {self.words_pushed}/{self.num_words}"
        )


def split_words(text: str):
    """Pieces like an LLM streams them: a word with the whitespace in front of it."""
    return re.findall(r"\s*\S+|\s+$", text)


def speak(pipe, text, speaker_embedding, generation_config_args, streaming_config, words_per_second) -> StreamReport:
    words = split_words(text)
    report = StreamReport(len(words))

    # 1. Open a session on the pipeline. The voice is configured exactly as for generate().
    setup_start = time.perf_counter()
    session = openvino_genai.Text2SpeechStreamingSession(
        pipe, streaming_config, speaker_embedding=speaker_embedding, **generation_config_args
    )
    report.setup_ms = (time.perf_counter() - setup_start) * 1000

    def produce():
        start = time.perf_counter()
        report.text_start = start
        for index, word in enumerate(words):
            if words_per_second > 0:
                # Simulate a live source: the word arrives at its time.
                time.sleep(max(0.0, start + index / words_per_second - time.perf_counter()))
            # 2. Feed text. push() only buffers it.
            session.push(word)
            report.words_pushed = index + 1
            report.last_word_time = time.perf_counter()
        # 4. Close the text. The following read() calls speak the rest; the last result has is_final == True.
        session.end()

    producer = threading.Thread(target=produce)
    producer.start()
    while report.text_start is None:
        time.sleep(0.001)

    read_ms = 0.0  # Time in read() calls since the last result, including calls that returned None.
    while True:
        # 3. Read audio. read() runs inference until a chunk is ready, and returns None when it has to wait for text.
        # A call that returns None may still have generated frames, whose audio is decoded with a later call.
        read_start = time.perf_counter()
        result = session.read()
        now = time.perf_counter()
        read_ms += (now - read_start) * 1000
        if result is None:
            time.sleep(0.002)
            continue
        report.add(result, read_ms, now)
        read_ms = 0.0
        if result.is_final:
            break
    producer.join()
    return report


def print_summary(report: StreamReport, audio_sec: float, offline_ms: float) -> None:
    # Latency: offline generate() starts only after the last word has arrived, so all of its time is latency.
    # Streaming runs most inference while the text arrives; only the last chunks remain after the last word.
    print("\n=== Latency ===")
    print(f"time to first audio, from the first word: {(report.first_audio_time - report.text_start) * 1000:6.0f} ms")
    print(
        f"time from the last word to the final audio: streaming "
        f"{(report.final_audio_time - report.last_word_time) * 1000:6.0f} ms | offline generate() {offline_ms:6.0f} ms"
    )
    # Stalls: playback starts with the first audio and runs in real time. A chunk that arrives after the position
    # where it is needed is a gap in playback.
    stalls = [late for late in report.late_ms if late > 0]
    print(f"playback stalls: {len(stalls)} of {len(report.late_ms)} chunks" + (f" | max {max(stalls):.0f} ms" if stalls else ""))

    # Compute: total inference time of the whole audio. Above 1.0 s per 1 s of audio, streaming can't keep up with
    # playback, and the audio will stall.
    print("\n=== Compute: total inference time ===")
    print(f"streaming, session setup: {report.setup_ms:6.0f} ms")
    print(
        f"streaming, sum of read(): {report.compute_ms:6.0f} ms | "
        f"{report.compute_ms / 1000 / audio_sec:4.2f} s per 1 s of audio"
    )
    print(f"offline generate()      : {offline_ms:6.0f} ms | {offline_ms / 1000 / audio_sec:4.2f} s per 1 s of audio")


def load_speaker_embedding(file_path, shape):
    data = np.fromfile(file_path, dtype="<f4")
    if data.size == 0:
        raise RuntimeError(f"Speaker embedding file is empty: {file_path}")
    return ov.Tensor(data.reshape(shape))


def load_ref_audio(file_path):
    audio, sample_rate = sf.read(file_path, dtype="float32", always_2d=False)
    if int(sample_rate) != SAMPLE_RATE:
        raise RuntimeError(
            f"Reference audio sample rate is {int(sample_rate)} Hz, but {SAMPLE_RATE} Hz is required. "
            "OV GenAI does not resample reference audio."
        )
    if audio.ndim == 2:
        audio = audio.mean(axis=1).astype(np.float32)
    return ov.Tensor(np.ascontiguousarray(audio, dtype=np.float32))


def main():
    defaults = openvino_genai.Text2SpeechStreamingConfig()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model_dir", help="Path to a Qwen3-TTS model directory (Base, CustomVoice or VoiceDesign)")
    parser.add_argument("text", help="Text to speak. It is pushed word by word")
    parser.add_argument("--speaker", default="", help="CustomVoice: built-in speaker name (for example: ryan)")
    parser.add_argument(
        "--instruct", default="", help="VoiceDesign: voice description. CustomVoice: optional style instruction"
    )
    parser.add_argument("--language", default="", help="Optional language (for example: english). Omit for auto.")
    parser.add_argument("--speaker_embedding_file_path", default=None, help="Base: speaker embedding (.bin)")
    parser.add_argument("--ref_audio_wav_path", default=None, help="Base: reference audio WAV (24000 Hz)")
    parser.add_argument("--ref_text", default="", help="Base: reference transcript. Enables ICL voice cloning")
    parser.add_argument("--device", default="CPU", help="Device to run the model on (default: %(default)s)")
    parser.add_argument(
        "--words_per_second",
        type=float,
        default=10.0,
        help="How fast the text arrives, in words per second. 0 pushes all of it at once (default: %(default)s)",
    )
    parser.add_argument(
        "--max_holdback_chars",
        type=int,
        default=defaults.max_holdback_chars,
        help="A held-back run of text longer than this many characters is committed anyway (default: %(default)s)",
    )
    parser.add_argument("--max_new_tokens", type=int, default=None, help="Optional cap for generated codec frames")
    parser.add_argument("--seed", type=int, default=None, help="Optional RNG seed for deterministic generation")
    parser.add_argument("--warmup", action="store_true", help="Run one short untimed generate() first")
    parser.add_argument(
        "--output_wav_path", default="output_audio_streaming.wav", help="Output WAV path of the streamed audio"
    )
    parser.add_argument(
        "--offline_output_wav_path",
        default="output_audio_offline.wav",
        help="Output WAV path of the audio of the baseline generate() call",
    )
    args = parser.parse_args()

    properties = {}
    if "NPU" in args.device.upper() or "GPU" in args.device.upper():
        properties["CACHE_DIR"] = "qwen3_tts_cache_dir"
    pipe = openvino_genai.Text2SpeechPipeline(args.model_dir, args.device, **properties)

    generation_config_args = {}
    for name, value in (("speaker", args.speaker), ("instruct", args.instruct), ("language", args.language)):
        if value:
            generation_config_args[name] = value
    if args.ref_text.strip():
        generation_config_args["ref_text"] = args.ref_text
    if args.ref_audio_wav_path:
        generation_config_args["ref_audio"] = load_ref_audio(args.ref_audio_wav_path)
    if args.max_new_tokens is not None:
        generation_config_args["max_new_tokens"] = args.max_new_tokens
    if args.seed is not None:
        generation_config_args["rng_seed"] = args.seed
    # A session always uses the streaming prompt layout, so the baseline does as well. With the same seed it then
    # generates the same audio.
    generation_config_args["non_streaming_mode"] = False
    speaker_embedding = None
    if args.speaker_embedding_file_path:
        speaker_embedding = load_speaker_embedding(args.speaker_embedding_file_path, pipe.get_speaker_embedding_shape())

    streaming_config = openvino_genai.Text2SpeechStreamingConfig()
    streaming_config.max_holdback_chars = args.max_holdback_chars

    if args.warmup:
        # The first inference of a pipeline pays one-time costs, which would show up in the time to first audio.
        warmup_start = time.perf_counter()
        pipe.generate(args.text, speaker_embedding, **{**generation_config_args, "max_new_tokens": 16})
        print(f"[Info] Warmup generate() took {(time.perf_counter() - warmup_start) * 1000:.1f} ms.")

    report = speak(pipe, args.text, speaker_embedding, generation_config_args, streaming_config, args.words_per_second)

    # The audio of the stream, written once at the end.
    audio = np.concatenate(report.chunks)
    sf.write(args.output_wav_path, audio, samplerate=SAMPLE_RATE, subtype="FLOAT")
    print(f'[Info] Streamed audio written to "{args.output_wav_path}".')

    # Offline baseline: the whole text in one generate() call, which can only start once the last word has arrived.
    offline_start = time.perf_counter()
    offline = pipe.generate(args.text, speaker_embedding, **generation_config_args)
    offline_ms = (time.perf_counter() - offline_start) * 1000
    sf.write(
        args.offline_output_wav_path,
        np.array(offline.speeches[0].data, dtype=np.float32).reshape(-1),
        samplerate=offline.output_sample_rate,
        subtype="FLOAT",
    )
    print(f'[Info] Offline audio written to "{args.offline_output_wav_path}".')

    print_summary(report, audio.size / SAMPLE_RATE, offline_ms)


if __name__ == "__main__":
    main()

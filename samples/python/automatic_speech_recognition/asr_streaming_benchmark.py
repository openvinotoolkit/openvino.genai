#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import argparse
import queue
import threading
import time

import librosa
import numpy as np
import openvino_genai

SAMPLE_RATE = 16000


class StreamReport:
    """Prints one timeline line per result and collects latencies of the stream."""

    def __init__(self, chunk_sec: float, audio_start: float):
        self.chunk_sec = chunk_sec
        self.audio_start = audio_start
        self.audio_sec = 0.0  # Audio pushed so far.
        self.latencies_ms = []
        self.compute_ms = 0.0  # Total time spent in read(), i.e. the inference cost of the whole stream.
        self.text = ""

    def add(self, result: openvino_genai.ASRStreamingResult, read_ms: float) -> None:
        # read_ms: time spent in ASRStreamingSession.read().
        # Latency: time from the moment the last sample of the chunk was spoken until read() returned its result.
        begin_sec = min(self.chunk_sec * len(self.latencies_ms), self.audio_sec)
        end_sec = self.audio_sec if result.is_final else min(begin_sec + self.chunk_sec, self.audio_sec)
        latency_ms = (time.perf_counter() - self.audio_start - end_sec) * 1000
        self.latencies_ms.append(latency_ms)
        self.compute_ms += read_ms
        if result.is_final:
            self.text = result.committed_text
        kind = "final" if result.is_final else "partial"
        print(
            f"{kind:<7} audio {begin_sec:5.1f}-{end_sec:5.1f} s | read {read_ms:6.0f} ms | "
            f'latency {latency_ms:6.0f} ms | +"{result.new_committed_text}" [{result.partial_text}]'
        )


def transcribe(
    pipe, config, generation_config, blocks, realtime: bool, capture_start: list | None = None
) -> StreamReport:
    audio_start = time.perf_counter()
    report = StreamReport(config.chunk_size_sec, audio_start)

    def read_available(session):
        """Reads all results that are due and adds them to the report."""
        while True:
            read_start = time.perf_counter()
            result = session.read()
            if result is None:
                break
            report.add(result, (time.perf_counter() - read_start) * 1000)

    # 1. Open a streaming session on the pipeline.
    session = openvino_genai.ASRStreamingSession(pipe, config, generation_config)

    for block in blocks:
        if capture_start:
            # Microphone: the speech clock starts when the device went live, not when transcribe() was called,
            # so PyAudio startup is not counted as latency.
            report.audio_start = capture_start[0]
        report.audio_sec += len(block) / SAMPLE_RATE
        if realtime:
            # Simulate a live source: the block is delivered once it has been spoken.
            time.sleep(max(0.0, audio_start + report.audio_sec - time.perf_counter()))

        # 2. Feed audio. push() only buffers it.
        session.push(block)
        # 3. Read results. read() runs inference once a full chunk of audio is buffered, else returns None.
        read_available(session)

    # 4. Close input. The next read() calls transcribe the remaining audio; the last result has is_final == True.
    session.end()
    read_available(session)
    return report


def word_differences(text: str, reference: str) -> int:
    """Word-level edit distance: substituted, inserted and deleted words.

    Words are whitespace-separated tokens compared exactly, so punctuation and capitalization count as differences.
    """
    words, ref = text.split(), reference.split()
    row = list(range(len(ref) + 1))
    for i in range(1, len(words) + 1):
        diagonal, row[0] = row[0], i
        for j in range(1, len(ref) + 1):
            diagonal, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, diagonal + (words[i - 1] != ref[j - 1]))
    return row[len(ref)]


def print_summary(report: StreamReport, audio_sec: float, offline_ms: float, offline_text: str) -> None:
    latencies = sorted(report.latencies_ms)

    def percentile(p: float) -> float:
        return latencies[min(len(latencies) - 1, int(p * len(latencies)))]

    # Latency: offline generate() starts only after the speech has ended, so all of its time is latency.
    # Streaming runs most inference while the speech goes on; only the last chunks remain after it ends.
    print("\n=== Latency: time from end of speech to text ===")
    print(
        f"streaming, every result: p50 {percentile(0.5):6.0f} ms | p95 {percentile(0.95):6.0f} ms | "
        f"max {latencies[-1]:6.0f} ms"
    )
    print(f"streaming, final result: {report.latencies_ms[-1]:6.0f} ms")
    print(f"offline generate()     : {offline_ms:6.0f} ms")

    # Compute: total inference time of the whole audio. Above 1.0 s per 1 s of audio, streaming can't keep up
    # with a live source and its latency grows with every chunk.
    print("\n=== Compute: total inference time ===")
    print(
        f"streaming, sum of read(): {report.compute_ms:6.0f} ms | "
        f"{report.compute_ms / 1000 / audio_sec:4.2f} s per 1 s of audio"
    )
    print(f"offline generate()      : {offline_ms:6.0f} ms | {offline_ms / 1000 / audio_sec:4.2f} s per 1 s of audio")

    print("\n=== Text ===")
    differences = word_differences(report.text, offline_text)
    print(f"[streaming]\n{report.text}")
    print(f"\n[offline]\n{offline_text}")
    print(f"\n{differences} of {len(offline_text.split())} words differ from offline.")


def blocks_of(audio: np.ndarray, block_size: int):
    for start in range(0, len(audio), block_size):
        yield audio[start : start + block_size]


def microphone_blocks(duration_sec: float, block_size: int, captured: list, capture_start: list):
    """Yields microphone blocks. A producer thread captures continuously, so audio is not lost while the consumer is
    blocked in a decode pass. Blocks wait in a queue until the consumer takes them. capture_start receives the time
    at which the device went live."""
    import pyaudio

    blocks = queue.Queue()
    stop = threading.Event()

    def capture():
        p = None
        stream = None
        try:
            p = pyaudio.PyAudio()
            stream = p.open(
                format=pyaudio.paInt16, channels=1, rate=SAMPLE_RATE, input=True, frames_per_buffer=block_size
            )
            capture_start.append(time.perf_counter())
            print("Microphone is live. Start speaking now.")
            for _ in range(int(duration_sec * SAMPLE_RATE) // block_size):
                if stop.is_set():
                    break
                data = stream.read(block_size)  # Raises on input overflow instead of silently dropping audio.
                blocks.put(np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0)
            blocks.put(None)  # End of capture.
        except Exception as error:
            blocks.put(error)
        finally:
            if stream is not None:
                stream.stop_stream()
                stream.close()
            if p is not None:
                p.terminate()

    thread = threading.Thread(target=capture, daemon=True)
    thread.start()
    try:
        while True:
            block = blocks.get()
            if block is None:
                break
            if isinstance(block, Exception):
                raise block
            captured.append(block)
            yield block
    finally:
        stop.set()
        thread.join()


def main():
    defaults = openvino_genai.ASRStreamingConfig()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model_dir", help="Path to the model directory")
    parser.add_argument("--device", default="CPU")
    parser.add_argument("--attention-backend", choices=["PA", "SDPA"], help="Attention backend of the pipeline")
    parser.add_argument(
        "--chunk-size-sec",
        type=float,
        default=defaults.chunk_size_sec,
        help="Duration of new audio required before read() runs a decode pass, and the unit of the chunk counts "
        "below. Must be > 0 (default: %(default)s)",
    )
    parser.add_argument(
        "--window-max-chunk-num",
        type=int,
        default=defaults.window_max_chunk_num,
        help="Maximum audio window decoded per pass, in chunks. 0 = unbounded. Must be 0 or greater than both "
        "--window-rollback-chunk-num and --warmup-pass-num (default: %(default)s)",
    )
    parser.add_argument(
        "--window-rollback-chunk-num",
        type=int,
        default=defaults.window_rollback_chunk_num,
        help="Chunks of already decoded audio the window is trimmed back to when it exceeds --window-max-chunk-num "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--warmup-pass-num",
        type=int,
        default=defaults.warmup_pass_num,
        help="The first decode passes never commit text; the pass right after also runs prefix-free. Must be less "
        "than --window-max-chunk-num when the latter is nonzero (default: %(default)s)",
    )
    parser.add_argument(
        "--context-rollback-token-num",
        type=int,
        default=defaults.context_rollback_token_num,
        help="Tokens at the tail of each pass treated as unstable and excluded from committed text "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--streaming-max-new-tokens",
        type=int,
        default=32,
        help="Maximum number of new tokens per streaming decode pass (default: %(default)s)",
    )
    parser.add_argument("--wav", help="WAV file. If omitted, microphone input is used")
    parser.add_argument("--duration", type=float, default=10.0, help="Microphone capture duration in seconds")
    parser.add_argument("--block-ms", type=int, default=500, help="Size of pushed audio blocks in milliseconds")
    args = parser.parse_args()

    properties = {"ATTENTION_BACKEND": args.attention_backend} if args.attention_backend else {}
    pipe = openvino_genai.ASRPipeline(args.model_dir, args.device, **properties)

    config = openvino_genai.ASRStreamingConfig()
    config.chunk_size_sec = args.chunk_size_sec
    config.window_max_chunk_num = args.window_max_chunk_num
    config.window_rollback_chunk_num = args.window_rollback_chunk_num
    config.warmup_pass_num = args.warmup_pass_num
    config.context_rollback_token_num = args.context_rollback_token_num

    # Each streaming pass transcribes a window of audio, so its output is much shorter than a whole-file transcript.
    generation_config = pipe.get_generation_config()
    generation_config.max_new_tokens = args.streaming_max_new_tokens

    block_size = max(1, args.block_ms * SAMPLE_RATE // 1000)
    if args.wav is None:
        captured = []
        capture_start = []
        blocks = microphone_blocks(args.duration, block_size, captured, capture_start)
        report = transcribe(pipe, config, generation_config, blocks, False, capture_start)
        audio = np.concatenate(captured)
    else:
        audio = librosa.load(args.wav, sr=SAMPLE_RATE, mono=True)[0].astype(np.float32)
        report = transcribe(pipe, config, generation_config, blocks_of(audio, block_size), True)

    # Offline baseline: the whole audio in one generate() call, which can only start once the speech has ended.
    offline_start = time.perf_counter()
    offline = pipe.generate(audio.tolist())
    offline_ms = (time.perf_counter() - offline_start) * 1000

    print_summary(report, len(audio) / SAMPLE_RATE, offline_ms, offline.texts[0])


if __name__ == "__main__":
    main()

# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import json
import multiprocessing
import os
import queue
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm_bench_utils.memory_monitor import MemoryMarkerHandler, MemoryMarkerMonitor  # noqa: E402


class MemoryWorkerTests(unittest.TestCase):
    def run_worker(self, path, interval, expect_ready):
        context = multiprocessing.get_context("spawn")
        markers = context.Queue()
        ready = context.Event()
        process = context.Process(
            target=MemoryMarkerHandler.background_worker,
            args=(markers, os.getpid(), interval, str(path), 4, None, ready),
        )
        process.start()
        try:
            if expect_ready:
                self.assertTrue(ready.wait(60), "memory worker did not become ready")
                markers.put(("stop", 0))
            process.join(60)
            self.assertFalse(process.is_alive(), "memory worker did not exit")
            return process.exitcode, ready.is_set()
        finally:
            if process.is_alive():
                process.kill()
                process.join(10)
            process.close()
            markers.close()
            markers.join_thread()

    def test_initialization_failure_does_not_signal_ready(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            blocked = root / "not-a-directory"
            blocked.write_text("file", encoding="utf-8")
            for path, interval in ((blocked, 0.01), (root / "output", "invalid")):
                with self.subTest(path=path, interval=interval):
                    exitcode, ready = self.run_worker(path, interval, False)
                    self.assertFalse(ready, "failed worker advertised readiness")
                    self.assertNotEqual(exitcode, 0, "failed worker exited successfully")
                    self.assertFalse(list(root.rglob("*_summary.json")))

    def test_ready_worker_collects_memory_and_writes_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            exitcode, ready = self.run_worker(root, 0.01, True)
            self.assertTrue(ready)
            self.assertEqual(exitcode, 0)
            report = json.loads((root / f"{os.getpid()}_summary.json").read_text(encoding="utf-8"))
            self.assertGreater(sum(marker["samples"] for marker in report["markers"].values()), 0)
            self.assertTrue(list(root.glob("*.txt")))


class CountingMonitor(MemoryMarkerMonitor):
    def __init__(self, samples, watermark, flush_all=False):
        list.__init__(self, samples)
        self.watermark_ts = watermark
        self.flush_all = flush_all
        self.shifted_references = 0

    def pop(self, index=-1):
        normalized_index = index if index >= 0 else len(self) + index
        self.shifted_references += len(self) - normalized_index - 1
        return super().pop(index)

    def __delitem__(self, key):
        if isinstance(key, slice):
            start, stop, step = key.indices(len(self))
            if step == 1 and stop > start:
                self.shifted_references += len(self) - stop
        else:
            normalized_index = key if key >= 0 else len(self) + key
            self.shifted_references += len(self) - normalized_index - 1
        super().__delitem__(key)


class MemoryMonitorFinalizationTest(unittest.TestCase):
    def test_finalized_prefix_preserves_boundary_and_order(self):
        samples = [(10, 1), (20, 2), (20, 3), (30, 4)]
        for watermark, count in ((0, 0), (10, 0), (20, 1), (21, 3), (31, 4)):
            with self.subTest(watermark=watermark):
                monitor = CountingMonitor(samples, watermark)
                self.assertEqual(monitor._pop_finalized(), samples[:count])
                self.assertEqual(monitor, samples[count:])
                self.assertEqual(monitor._pop_finalized(), [])
                monitor.flush_all = True
                self.assertEqual(monitor._pop_finalized(), samples[count:])
                self.assertEqual(monitor, [])

    def test_empty_buffer(self):
        for flush_all in (False, True):
            with self.subTest(flush_all=flush_all):
                monitor = CountingMonitor([], 20, flush_all)
                self.assertEqual(monitor._pop_finalized(), [])
                self.assertEqual(monitor, [])

    def test_large_buffer_does_not_shift_references_quadratically(self):
        samples = [(ts, ts * 2) for ts in range(100_000)]
        for flush_all in (False, True):
            with self.subTest(flush_all=flush_all):
                count = len(samples) if flush_all else len(samples) // 2
                monitor = CountingMonitor(samples, count, flush_all)
                self.assertEqual(monitor._pop_finalized(), samples[:count])
                self.assertEqual(monitor, samples[count:])
                self.assertLessEqual(monitor.shifted_references, len(samples))

    def test_chunk_writing_preserves_markers_across_partial_and_final_flush(self):
        with tempfile.TemporaryDirectory() as directory:
            monitor = MemoryMarkerMonitor(queue.Queue(), os.getpid(), 0.01, directory)
            start = monitor.start_time_ns
            raw_values = monitor.sampler.read_raw()
            samples = [(start + offset, *raw_values) for offset in (10, 20, 20, 30)]
            monitor.clear()
            monitor.extend(samples)
            monitor._record_marker("generate", start + 20)

            monitor.write_chunk()
            self.assertEqual(monitor, samples[1:])
            monitor.flush_all = True
            monitor.write_final_results({})
            self.assertEqual(monitor, [])

            recorded = []
            for chunk in sorted(Path(directory).glob("*.txt")):
                for line in chunk.read_text(encoding="utf-8").splitlines():
                    if line and not line.startswith("#"):
                        timestamp, marker, *_ = line.split()
                        recorded.append((int(timestamp), marker))
            self.assertEqual(
                recorded,
                [(samples[0][0], "start")] + [(sample[0], "generate") for sample in samples[1:]],
            )
            self.assertTrue((Path(directory) / f"{os.getpid()}_summary.json").is_file())


if __name__ == "__main__":
    unittest.main()

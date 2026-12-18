# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import json
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm_bench_utils.memory_monitor import MemoryMarkerHandler  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()

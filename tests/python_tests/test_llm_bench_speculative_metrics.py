# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import importlib
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch


def _import_text_generation():
    llm_bench_dir = str(Path(__file__).resolve().parents[2] / "tools" / "llm_bench")
    if llm_bench_dir not in sys.path:
        sys.path.insert(0, llm_bench_dir)

    stub_names = [
        "numpy",
        "torch",
        "transformers",
        "llm_bench_utils",
        "llm_bench_utils.ov_utils",
        "llm_bench_utils.pt_utils",
        "llm_bench_utils.model_utils",
        "llm_bench_utils.metrics_print",
        "llm_bench_utils.output_file",
        "llm_bench_utils.gen_output_data",
        "llm_bench_utils.prompt_utils",
        "llm_bench_utils.metrics_collection_utils",
    ]
    stubs = {}
    for name in stub_names:
        if name not in sys.modules:
            mod = types.ModuleType(name)
            if name == "transformers":
                mod.set_seed = lambda *a, **kw: None
            elif name == "llm_bench_utils.ov_utils":
                mod.get_genai_chunk_streamer = lambda *a, **kw: None
                mod.OptimumChunkStreamer = object
            elif name == "llm_bench_utils.prompt_utils":
                mod.get_text_prompt = lambda *a, **kw: None
            elif name == "llm_bench_utils.metrics_collection_utils":
                mod.get_sd_metrics = lambda *a, **kw: None
            stubs[name] = mod

    if "llm_bench_utils" in stubs:
        pkg = stubs["llm_bench_utils"]
        for name, mod in stubs.items():
            if name.startswith("llm_bench_utils."):
                setattr(pkg, name.split(".", 1)[1], mod)

    with patch.dict(sys.modules, stubs):
        if "task.text_generation" in sys.modules:
            return sys.modules["task.text_generation"]
        return importlib.import_module("task.text_generation")


text_generation = _import_text_generation()


class TestSpeculativeDecodingMissRate(unittest.TestCase):
    def test_miss_rate_logged_with_draft_model_and_num_assistant_tokens(self):
        # 5 inferences (1 prefill + 4 decode steps), 3 draft tokens/step -> 12 draft tokens generated.
        # 11 output tokens -> 11 - 5 = 6 accepted draft tokens -> 6 rejected -> 50.0% miss rate.
        args = {"draft_model": "/path/to/draft", "num_assistant_tokens": 3}
        with self.assertLogs(level="INFO") as cm:
            text_generation.log_speculative_decoding_miss_rate(
                prefix="[0][P0]",
                num_tokens=11,
                batch_size=1,
                inference_durations=[0.1, 0.05, 0.05, 0.05, 0.05],
                args=args,
            )

        output = "\n".join(cm.output)
        self.assertIn("[0][P0] Draft Model Performance:", output)
        self.assertIn("[0][P0]   Draft tokens generated: 12", output)
        self.assertIn("[0][P0]   Draft tokens rejected (misses): 6", output)
        self.assertIn("[0][P0]   Miss rate: 50.0%", output)

    def test_miss_rate_uses_gen_config_when_sd_generation_config_used(self):
        gen_config = types.SimpleNamespace(num_assistant_tokens=4)
        args = {"draft_model": "/path/to/draft", "num_assistant_tokens": None}
        with self.assertLogs(level="INFO") as cm:
            text_generation.log_speculative_decoding_miss_rate(
                prefix="[1][P0]",
                num_tokens=10,
                batch_size=2,
                inference_durations=[0.1, 0.05, 0.05],
                args=args,
                gen_config=gen_config,
            )

        output = "\n".join(cm.output)
        # total_output_tokens = 10 // 2 = 5, total_inferences = 3 -> draft_generated = 2 * 4 = 8,
        # accepted = 5 - 3 = 2, rejected = 6 -> 75.0%
        self.assertIn("Draft tokens generated: 8", output)
        self.assertIn("Draft tokens rejected (misses): 6", output)
        self.assertIn("Miss rate: 75.0%", output)

    def test_no_log_without_draft_model(self):
        args = {"draft_model": "", "num_assistant_tokens": 3}
        with self.assertLogs(level="INFO") as cm:
            # Emit a sentinel so assertLogs does not fail when nothing is logged
            import logging

            logging.info("sentinel")
            text_generation.log_speculative_decoding_miss_rate(
                prefix="[0][P0]",
                num_tokens=10,
                batch_size=1,
                inference_durations=[0.1, 0.05],
                args=args,
            )

        output = "\n".join(cm.output)
        self.assertNotIn("Draft Model Performance:", output)

    def test_no_log_when_num_assistant_tokens_zero_or_missing(self):
        args = {"draft_model": "/path/to/draft", "num_assistant_tokens": 0}
        with self.assertLogs(level="INFO") as cm:
            import logging

            logging.info("sentinel")
            text_generation.log_speculative_decoding_miss_rate(
                prefix="[0][P0]",
                num_tokens=10,
                batch_size=1,
                inference_durations=[0.1, 0.05],
                args=args,
            )

        output = "\n".join(cm.output)
        self.assertNotIn("Draft Model Performance:", output)

    def test_single_or_empty_inference_handles_zero_draft_tokens(self):
        args = {"draft_model": "/path/to/draft", "num_assistant_tokens": 3}
        with self.assertLogs(level="INFO") as cm:
            text_generation.log_speculative_decoding_miss_rate(
                prefix="[0][P0]",
                num_tokens=1,
                batch_size=1,
                inference_durations=[0.1],
                args=args,
            )

        output = "\n".join(cm.output)
        self.assertIn("Draft tokens generated: 0", output)
        self.assertIn("Draft tokens rejected (misses): 0", output)
        self.assertIn("Miss rate: 0.0%", output)


if __name__ == "__main__":
    unittest.main()

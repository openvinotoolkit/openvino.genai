# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import csv
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm_bench_utils import output_csv, output_json
from llm_bench_utils.gen_output_data import gen_iterate_data, get_end_to_end_token_throughput


class DummyMemoryCollector:
    mth = None

    def get_initial_mem_data(self, print_unit=None):
        return {}

    def get_compilation_mem_data(self, print_unit=None):
        return {}


class OutputReportsTests(unittest.TestCase):
    def test_json_results_averaged_omits_unmeasured_negative_latencies(self):
        iter0 = gen_iterate_data(
            iter_idx=0, in_size=10, infer_count=5, out_size=5, gen_time=1.0, latency=200.0, res_md5=["a"], prompt_idx=0
        )
        iter1 = gen_iterate_data(
            iter_idx=1, in_size=10, infer_count=5, out_size=5, gen_time=0.5, latency=100.0, res_md5=["b"], prompt_idx=0
        )
        iter2 = gen_iterate_data(
            iter_idx=2, in_size=10, infer_count=5, out_size=5, gen_time=0.5, latency=100.0, res_md5=["c"], prompt_idx=0
        )

        with tempfile.TemporaryDirectory() as directory:
            report_path = Path(directory) / "report.json"
            output_json.write_result(
                report_path,
                model="test-model",
                framework="ov",
                device="CPU",
                model_args={"num_beams": 1, "batch_size": 1},
                iter_data_list=[iter0, iter1, iter2],
                pretrain_time=0.1,
                model_precision="FP16",
                iter_timestamp={},
                memory_data_collector=DummyMemoryCollector(),
            )
            report = json.loads(report_path.read_text(encoding="utf-8"))

        averaged = report["perfdata"]["results_averaged"]
        for key in ("first_latency", "second_avg_latency", "first_infer_latency", "second_infer_avg_latency"):
            self.assertNotIn(key, averaged)

    def test_none_e2e_throughput_does_not_crash_json_csv_or_helper(self):
        iter0 = gen_iterate_data(
            iter_idx=0, in_size=10, infer_count=5, out_size=5, gen_time=1.0, latency=200.0, res_md5=["a"], prompt_idx=0
        )
        iter1 = gen_iterate_data(
            iter_idx=1, in_size=10, infer_count=5, out_size=5, gen_time=0.0, latency=0.0, res_md5=["b"], prompt_idx=0
        )
        iter1["throughput_token_count"] = 5
        iter1["end_to_end_token_throughput"] = None

        iter2 = gen_iterate_data(
            iter_idx=2, in_size=10, infer_count=5, out_size=5, gen_time=0.5, latency=100.0, res_md5=["c"], prompt_idx=0
        )
        iter2["throughput_token_count"] = 5
        iter2["end_to_end_token_throughput"] = 10.0

        self.assertAlmostEqual(get_end_to_end_token_throughput([iter0, iter1, iter2]), 10.0)
        self.assertIsNone(get_end_to_end_token_throughput([iter0, iter1]))

        with tempfile.TemporaryDirectory() as directory:
            json_path = Path(directory) / "report.json"
            csv_path = Path(directory) / "report.csv"
            model_args = {"num_beams": 1, "batch_size": 1, "use_case": types.SimpleNamespace(task="text_gen")}

            output_json.write_result(
                json_path,
                model="test-model",
                framework="ov",
                device="CPU",
                model_args=model_args,
                iter_data_list=[iter0, iter1, iter2],
                pretrain_time=0.1,
                model_precision="FP16",
                iter_timestamp={},
                memory_data_collector=DummyMemoryCollector(),
            )
            report = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertNotIn("end_to_end_token_throughput", report["perfdata"]["results"][1])
            self.assertAlmostEqual(report["perfdata"]["results"][2]["end_to_end_token_throughput"], 10.0)

            output_csv.write_result(
                csv_path,
                model="test-model",
                framework="ov",
                device="CPU",
                model_args=model_args,
                iter_data_list=[iter0, iter1, iter2],
                pretrain_time=0.1,
                model_precision="FP16",
                iter_timestamp={},
                memory_data_collector=DummyMemoryCollector(),
            )
            with open(csv_path, newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            avg_rows = [r for r in rows if r["iteration"] in ("avg", "mini", "median")]
            self.assertEqual(len(avg_rows), 3)
            self.assertEqual(avg_rows[0]["end_to_end_token_throughput(tokens/s)"], "10.0")

    def test_csv_avg_min_median_ignores_none_metric_values(self):
        iter1 = gen_iterate_data(
            iter_idx=1, in_size=10, infer_count=5, out_size=5, gen_time=0.5, latency=100.0, res_md5=["a"], prompt_idx=0
        )
        iter1["tokenization_time"] = None
        iter2 = gen_iterate_data(
            iter_idx=2, in_size=10, infer_count=5, out_size=5, gen_time=1.0, latency=200.0, res_md5=["b"], prompt_idx=0
        )
        iter2["tokenization_time"] = 2.0

        res = output_csv.output_avg_min_median([iter1, iter2])
        self.assertEqual(res[("", 0)][0]["tokenization_time"], 2.0)


if __name__ == "__main__":
    unittest.main()

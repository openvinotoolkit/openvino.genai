# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

LLM_BENCH_ROOT = Path(__file__).resolve().parents[1]
if str(LLM_BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(LLM_BENCH_ROOT))

from llm_bench_utils import output_csv, output_json  # noqa: E402
from llm_bench_utils.gen_output_data import gen_iterate_data  # noqa: E402


def _empty_mem_data(print_unit=None):
    return {}


def _make_sample_inputs():
    model_args = {
        "use_case": SimpleNamespace(task="text_gen"),
        "num_beams": 1,
        "batch_size": 1,
    }
    memory_collector = SimpleNamespace(
        mth=None,
        get_initial_mem_data=_empty_mem_data,
        get_compilation_mem_data=_empty_mem_data,
    )
    iter_data_list = [
        gen_iterate_data(
            iter_idx=0,
            in_size=10,
            infer_count=5,
            out_size=5,
            gen_time=0.5,
            latency=100.0,
            res_md5=["abc123"],
            prompt_idx=0,
        ),
        gen_iterate_data(
            iter_idx=1,
            in_size=10,
            infer_count=5,
            out_size=5,
            gen_time=0.4,
            latency=80.0,
            res_md5=["def456"],
            prompt_idx=0,
        ),
    ]
    return model_args, iter_data_list, memory_collector


def test_write_csv_creates_missing_parent_directories(tmp_path):
    model_args, iter_data_list, mem_collector = _make_sample_inputs()
    report_path = tmp_path / "nested" / "dir" / "report.csv"

    output_csv.write_result(
        report_path,
        "test-model",
        "ov",
        "CPU",
        model_args,
        iter_data_list,
        1.25,
        "FP16",
        {},
        mem_collector,
    )

    assert report_path.is_file()
    with open(report_path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["model"] == "test-model"
    assert rows[0]["device"] == "CPU"


def test_write_json_creates_missing_parent_directories(tmp_path):
    model_args, iter_data_list, mem_collector = _make_sample_inputs()
    report_path = tmp_path / "nested" / "dir" / "report.json"

    output_json.write_result(
        report_path,
        "test-model",
        "ov",
        "CPU",
        model_args,
        iter_data_list,
        1.25,
        "FP16",
        {},
        mem_collector,
    )

    assert report_path.is_file()
    data = json.loads(report_path.read_text(encoding="utf-8"))
    assert data["metadata"]["model"] == "test-model"
    assert len(data["perfdata"]["results"]) == 2


def test_write_csv_supports_non_ascii_model_name(tmp_path):
    model_args, iter_data_list, mem_collector = _make_sample_inputs()
    report_path = tmp_path / "report_utf8.csv"
    model_name = "model-日本語-v1"

    output_csv.write_result(
        report_path,
        model_name,
        "ov",
        "CPU",
        model_args,
        iter_data_list,
        1.25,
        "FP16",
        {},
        mem_collector,
    )

    with open(report_path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["model"] == model_name


def test_write_json_supports_non_ascii_model_name(tmp_path):
    model_args, iter_data_list, mem_collector = _make_sample_inputs()
    report_path = tmp_path / "report_utf8.json"
    model_name = "model-日本語-v1"

    output_json.write_result(
        report_path,
        model_name,
        "ov",
        "CPU",
        model_args,
        iter_data_list,
        1.25,
        "FP16",
        {},
        mem_collector,
    )

    data = json.loads(report_path.read_text(encoding="utf-8"))
    assert data["metadata"]["model"] == model_name

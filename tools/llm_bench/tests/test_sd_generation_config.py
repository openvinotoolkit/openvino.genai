# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import json
import logging
import sys
from pathlib import Path
from unittest.mock import Mock
from types import SimpleNamespace

import csv
import openvino_genai
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark  # noqa: E402
from llm_bench_utils.metrics_collection_utils import get_sd_metrics, get_sd_per_model_metrics  # noqa: E402
from llm_bench_utils.gen_output_data import gen_iterate_data  # noqa: E402
from llm_bench_utils.model_utils import analyze_args  # noqa: E402
from llm_bench_utils.ov_utils import setup_draft_model_for_sd  # noqa: E402
from task.text_generation import apply_sd_generation_config  # noqa: E402
import llm_bench_utils.output_csv as output_csv  # noqa: E402
import llm_bench_utils.output_json as output_json  # noqa: E402
from llm_bench_utils.metrics_print import print_average  # noqa: E402


def submodel(processed=40, durations=(), batches=(), ttft=-1, ttst=-1, tpot=-1):
    return SimpleNamespace(
        raw_metrics=SimpleNamespace(
            m_durations=list(durations), m_batch_sizes=list(batches), token_infer_durations=[2000, 1000]
        ),
        get_num_generated_tokens=lambda: processed,
        get_ttft=lambda: SimpleNamespace(mean=ttft),
        get_ttst=lambda: SimpleNamespace(mean=ttst),
        get_tpot=lambda: SimpleNamespace(mean=tpot),
    )


def metrics(processed=40, candidates=32, accepted=24):
    return SimpleNamespace(
        draft_model_metrics=submodel(processed),
        main_model_metrics=submodel(),
        get_num_accepted_tokens=lambda: accepted,
        get_num_draft_tokens=lambda: candidates,
        get_num_rejected_tokens=lambda: candidates - accepted if candidates else 0,
        get_draft_acceptance_rate=lambda: accepted / candidates if candidates else float("nan"),
    )


class NoMemoryCollector:
    mth = None

    def get_initial_mem_data(self, print_unit=None):
        return {}

    def get_compilation_mem_data(self, print_unit=None):
        return {}


def write_reports(tmp_path, iter_data_list):
    model_args = {"use_case": SimpleNamespace(task="text_gen"), "num_beams": 1, "batch_size": 1}
    report_args = ("model", "ov", "CPU", model_args, iter_data_list, 1.0, "INT4", {}, NoMemoryCollector())
    output_csv.write_result(tmp_path / "report.csv", *report_args)
    output_json.write_result(tmp_path / "report.json", *report_args)
    with open(tmp_path / "report.csv") as f:
        csv_rows = list(csv.DictReader(f))
    with open(tmp_path / "report.json") as f:
        json_report = json.load(f)
    return csv_rows, json_report


def sd_iter_data(iteration, draft_ttft=10, draft_tpot=4, candidates=32, accepted=24, main_ttft=20, main_tpot=8):
    extended = metrics(40, candidates, accepted)
    extended.draft_model_metrics = submodel(40, ttft=draft_ttft, tpot=draft_tpot)
    extended.main_model_metrics = submodel(0, ttft=main_ttft, tpot=main_tpot)
    return gen_iterate_data(iter_idx=iteration, prompt_idx=0, sd_metric=get_sd_metrics(extended))


@pytest.mark.parametrize(
    "ttft,ttst,tpot,durations,batches",
    [
        (100, 20, 5, [100000, 20000, 10000], [1, 1, 2]),
        (95, 20, 5, [100000, 20000, 10000, 10000, 90000, 20000, 10000], [1, 1, 2, 2, 1, 1, 2]),
        (100, -1, -1, [100000], [1]),
        (100, 20, -1, [100000, 20000], [1, 1]),
        (-1, -1, -1, [], []),
    ],
)
def test_per_model_timings_use_native_means_in_milliseconds(ttft, ttst, tpot, durations, batches):
    result = get_sd_per_model_metrics(submodel(durations=durations, batches=batches, ttft=ttft, ttst=ttst, tpot=tpot))
    assert result["ttft"] == ttft
    assert result["ttst"] == ttst
    assert result["tpot"] == tpot
    assert result["throughput"] == (1000 / tpot if tpot > 0 else -1)
    assert result["generate_duration"] == sum(durations) / 1000
    assert result["first_infer_latency"] == 2
    assert result["other_infers_avg_latency"] == 1


def test_raw_inference_duration_fallback_uses_microseconds():
    model = submodel(durations=[100000, 20000, 10000], batches=[1, 1, 2], tpot=5)
    model.raw_metrics.token_infer_durations = []
    result = get_sd_per_model_metrics(model)
    assert result["first_infer_latency"] == 100
    assert result["other_infers_avg_latency"] == 15


def test_reports_include_sd_metrics_and_exclude_warm_up_from_average(tmp_path):
    iter_data_list = [
        sd_iter_data(0, draft_ttft=1000, draft_tpot=100, accepted=0, main_ttft=2000, main_tpot=200),
        sd_iter_data(1, draft_tpot=4, accepted=24, main_tpot=8),
        sd_iter_data(2, draft_tpot=6, accepted=16, main_tpot=12),
    ]
    csv_rows, json_report = write_reports(tmp_path, iter_data_list)

    avg_row = next(row for row in csv_rows if row["iteration"] == "avg")
    assert float(avg_row["sd_acceptance_rate(%)"]) == pytest.approx(62.5)
    assert float(avg_row["sd_miss_rate(%)"]) == pytest.approx(37.5)
    assert float(avg_row["sd_draft_1st_latency(ms)"]) == pytest.approx(10)
    assert float(avg_row["sd_draft_2nd_avg_latency(ms)"]) == pytest.approx(5)
    assert float(avg_row["sd_draft_2nd_token_throughput(tokens/s)"]) == pytest.approx(200)
    assert float(avg_row["sd_main_1st_latency(ms)"]) == pytest.approx(20)
    assert float(avg_row["sd_main_2nd_avg_latency(ms)"]) == pytest.approx(10)
    assert float(avg_row["sd_main_2nd_token_throughput(tokens/s)"]) == pytest.approx(100)

    results = json_report["perfdata"]["results"]
    assert results[1]["sd_draft_second_token_throughput"] == pytest.approx(250)
    assert results[1]["sd_main_second_token_throughput"] == pytest.approx(125)
    averaged = json_report["perfdata"]["results_averaged"]
    assert averaged["sd_acceptance_rate"] == pytest.approx(62.5)
    assert averaged["sd_miss_rate"] == pytest.approx(37.5)
    assert averaged["sd_draft_first_token_latency"] == pytest.approx(10)
    assert averaged["sd_draft_other_tokens_avg_latency"] == pytest.approx(5)
    assert averaged["sd_draft_second_token_throughput"] == pytest.approx(200)
    assert averaged["sd_main_first_token_latency"] == pytest.approx(20)
    assert averaged["sd_main_other_tokens_avg_latency"] == pytest.approx(10)
    assert averaged["sd_main_second_token_throughput"] == pytest.approx(100)


def test_reports_have_no_sd_metrics_without_sd(tmp_path):
    iter_data_list = [gen_iterate_data(iter_idx=i, prompt_idx=0) for i in range(2)]
    csv_rows, json_report = write_reports(tmp_path, iter_data_list)
    assert not any(column.startswith("sd_") for column in csv_rows[0])
    assert not any(key.startswith("sd_") for key in json_report["perfdata"]["results"][1])


def test_print_average_reports_sd_metrics(caplog):
    iter_data_list = [
        sd_iter_data(0, draft_tpot=100, accepted=0, main_tpot=200),
        sd_iter_data(1, draft_tpot=4, accepted=24, main_tpot=8),
        sd_iter_data(2, draft_tpot=6, accepted=16, main_tpot=12),
    ]
    with caplog.at_level(logging.INFO):
        print_average(iter_data_list, [0], 1, True)
    assert "Speculative decoding: acceptance rate: 62.50%, miss rate: 37.50%\n" in caplog.text
    assert (
        "Speculative decoding main model: 1st token latency: 20.00 ms, 2nd token latency: 10.00 ms/token, "
        "2nd tokens throughput: 100.00 tokens/s\n"
    ) in caplog.text
    assert (
        "Speculative decoding draft model: 1st token latency: 10.00 ms, 2nd token latency: 5.00 ms/token, "
        "2nd tokens throughput: 200.00 tokens/s"
    ) in caplog.text

    with caplog.at_level(logging.INFO):
        caplog.clear()
        print_average([gen_iterate_data(iter_idx=i, prompt_idx=0) for i in range(2)], [0], 1, True)
    assert "Speculative decoding" not in caplog.text


@pytest.fixture
def model_dirs(tmp_path):
    main_model = tmp_path / "main_model"
    draft_model = tmp_path / "draft_model"
    for model_dir in (main_model, draft_model):
        model_dir.mkdir()
        (model_dir / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    return main_model, draft_model


@pytest.mark.parametrize(
    "sd_config, as_file",
    [
        pytest.param({"num_assistant_tokens": 5}, True, id="file"),
        pytest.param({"num_assistant_tokens": 10, "branching_factor": 4, "tree_depth": 3}, True, id="file_top_k"),
        pytest.param({"num_assistant_tokens": 6, "branching_factor": 2, "tree_depth": 3}, False, id="json_string"),
    ],
)
def test_sd_generation_config(sd_config, as_file, model_dirs, tmp_path, monkeypatch, caplog):
    main_model, draft_model = model_dirs
    if as_file:
        config_path = tmp_path / "sd_config.json"
        config_path.write_text(json.dumps(sd_config))
        sd_generation_config = str(config_path)
    else:
        sd_generation_config = json.dumps(sd_config)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark.py",
            "-m",
            str(main_model),
            "--draft_model",
            str(draft_model),
            "-t",
            "text_gen",
            "-d",
            "cpu",
            "--draft_device",
            "cpu",
            "--sd_generation_config",
            sd_generation_config,
        ],
    )
    _, _, model_args = analyze_args(benchmark.get_argparser())
    assert model_args["sd_generation_config"] == sd_config

    # Replace draft model loading to check that speculative decoding is activated without loading a real model
    draft_model_mock = Mock(return_value="draft_model")
    monkeypatch.setattr(openvino_genai, "draft_model", draft_model_mock)
    caplog.set_level(logging.INFO)
    draft_config = setup_draft_model_for_sd(model_args, "cpu", model_args["draft_ov_config"])
    assert "Speculative Decoding is activated" in caplog.text
    assert draft_config == {"draft_model": "draft_model"}
    draft_model_mock.assert_called_once_with(str(draft_model), "CPU", **model_args["draft_ov_config"])

    gen_config = openvino_genai.GenerationConfig()
    apply_sd_generation_config(model_args, gen_config)
    for key, value in sd_config.items():
        assert getattr(gen_config, key) == value
    expected_log = "Speculative decoding config: " + " ".join(f"{key} {value}" for key, value in sd_config.items())
    assert expected_log in caplog.text

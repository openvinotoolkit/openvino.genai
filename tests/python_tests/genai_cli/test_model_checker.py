# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from importlib import import_module
from pathlib import Path
from subprocess import CompletedProcess  # nosec B404

import pytest


@pytest.fixture
def check_model(monkeypatch):
    repo_root = Path(__file__).resolve().parents[3]
    scripts_dir = repo_root / ".github" / "skills" / "model-checker" / "scripts"
    monkeypatch.syspath_prepend(str(scripts_dir))
    return import_module("check_model")


@pytest.mark.parametrize(
    "stdout, expected",
    [
        pytest.param([], None, id="empty-output"),
        pytest.param(["completed"], None, id="one-field"),
        pytest.param(["0 unavailable"], None, id="non-numeric-score"),
        pytest.param(["similarity", "0    0.957204"], 0.957204, id="valid-score"),
    ],
)
def test_parse_wwb_metrics_value(check_model, stdout, expected):
    assert check_model.parse_wwb_metrics_value(stdout) == expected


@pytest.mark.parametrize(
    "tool_class_name",
    [
        pytest.param("OptimumWWBTargetEvaluationTool", id="optimum"),
        pytest.param("GenAIWWBTargetEvaluationTool", id="genai"),
    ],
)
@pytest.mark.parametrize(
    "stdout",
    [
        pytest.param([], id="empty-output"),
        pytest.param(["completed"], id="one-field"),
        pytest.param(["0 unavailable"], id="non-numeric-score"),
    ],
)
def test_wwb_hook_reports_metric_parse_failure(check_model, tmp_path, tool_class_name, stdout):
    tool_class = getattr(check_model, tool_class_name)
    tool = tool_class(
        model_dir=tmp_path / "model",
        task="text",
        work_dir=tmp_path,
        num_samples=1,
        device="CPU",
    )
    result = CompletedProcess(args=["wwb"], returncode=0, stdout=stdout)

    outcome = tool._post_run_hook(result)

    assert outcome.name == tool.name
    assert outcome.success is False
    assert outcome.err_msg == f"{tool.logger_prefix}: Failed to parse WWB metrics value from output."

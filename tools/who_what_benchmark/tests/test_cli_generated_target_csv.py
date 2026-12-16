# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import sys
from functools import partial
from pathlib import Path
from unittest.mock import Mock, sentinel

import pandas as pd
import pytest

from whowhatbench import wwb
from whowhatbench.registry import BaseEvaluator


@pytest.mark.parametrize(
    ("cached", "with_output"),
    [(False, False), (False, True), (True, False)],
    ids=["generate", "generate-with-reports", "reuse"],
)
def test_cli_target_data(tmp_path, monkeypatch, cached, with_output):
    monkeypatch.chdir(tmp_path)
    reference = tmp_path / "reference.csv"
    reference.write_text(
        "prompts,answers\nWhat is OpenVINO?,Reference answer\n", encoding="utf-8"
    )
    target_data = tmp_path / "predictions" / "requested.csv"
    predictions = pd.DataFrame(
        {"prompts": ["What is OpenVINO?"], "answers": ["Target answer"]}
    )
    if cached:
        target_data.parent.mkdir()
        predictions.to_csv(target_data)

    load_model = Mock(return_value=sentinel.target_model)
    evaluator = Mock(spec=BaseEvaluator)
    evaluator.predictions = predictions
    metrics = pd.DataFrame({"similarity": [1.0]})
    evaluator.score.return_value = metrics, metrics
    evaluator.dump_predictions.side_effect = partial(
        BaseEvaluator.dump_predictions, evaluator
    )
    monkeypatch.setattr(wwb, "load_model", load_model)
    monkeypatch.setattr(wwb, "create_evaluator", Mock(return_value=evaluator))

    argv = [
        "wwb",
        "--gt-data",
        str(reference),
        "--target-model",
        "target-model",
        "--target-data",
        str(target_data),
    ]
    output = tmp_path / ("reports" if with_output else "wwb_output")
    if with_output:
        argv.extend(["--output", str(output)])
    monkeypatch.setattr(sys, "argv", argv)
    wwb.main()

    if cached:
        load_model.assert_not_called()
        evaluator.dump_predictions.assert_called_once_with(
            str(Path("wwb_output") / "target.csv")
        )
        assert evaluator.score.call_args.args[0] == str(target_data)
    else:
        load_model.assert_called_once()
        assert evaluator.score.call_args.args[0] is sentinel.target_model
    pd.testing.assert_frame_equal(pd.read_csv(target_data, index_col=0), predictions)

    assert (output / "metrics.csv").is_file()
    assert (output / "metrics_per_question.csv").is_file()
    pd.testing.assert_frame_equal(
        pd.read_csv(output / "target.csv", index_col=0), predictions
    )

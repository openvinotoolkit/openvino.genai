# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import re
import sys

import pytest
from whowhatbench import wwb


def _check_args(monkeypatch, *cli_args):
    monkeypatch.setattr(sys, "argv", ["wwb", "--gt-data", "gt.csv", *map(str, cli_args)])
    wwb.check_args(wwb.parse_args())


def test_missing_target_data_without_target_model_is_rejected(tmp_path, monkeypatch):
    missing_csv = tmp_path / "missing.csv"
    with pytest.raises(ValueError, match=re.escape(f"Target data file does not exist: {missing_csv}")):
        _check_args(monkeypatch, "--target-data", missing_csv)


def test_missing_target_data_with_target_model_is_accepted(tmp_path, monkeypatch):
    _check_args(monkeypatch, "--target-data", tmp_path / "missing.csv", "--target-model", "model")


def test_existing_target_data_without_target_model_is_accepted(tmp_path, monkeypatch):
    target_csv = tmp_path / "target.csv"
    target_csv.touch()
    _check_args(monkeypatch, "--target-data", target_csv)

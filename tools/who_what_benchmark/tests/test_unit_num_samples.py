# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import sys

import pytest
from whowhatbench import wwb


def test_parse_args_num_samples_default_is_none(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["wwb", "--base-model", "dummy-model"])
    args = wwb.parse_args()
    assert args.num_samples is None


@pytest.mark.parametrize(("raw_value", "expected"), [("1", 1), ("4", 4), ("10", 10)])
def test_parse_args_num_samples_accepts_positive_integers(monkeypatch, raw_value, expected):
    monkeypatch.setattr(sys, "argv", ["wwb", "--base-model", "dummy-model", "--num-samples", raw_value])
    args = wwb.parse_args()
    assert args.num_samples == expected
    assert type(args.num_samples) is int


@pytest.mark.parametrize("raw_value", ["0", "-1", "-10"])
def test_parse_args_num_samples_rejects_non_positive_integers(monkeypatch, capsys, raw_value):
    monkeypatch.setattr(sys, "argv", ["wwb", "--base-model", "dummy-model", "--num-samples", raw_value])
    with pytest.raises(SystemExit) as exc_info:
        wwb.parse_args()

    assert exc_info.value.code == 2
    assert "Minimum input value is 1" in capsys.readouterr().err


@pytest.mark.parametrize("raw_value", ["abc", "1.5", ""])
def test_parse_args_num_samples_rejects_non_integers(monkeypatch, capsys, raw_value):
    monkeypatch.setattr(sys, "argv", ["wwb", "--base-model", "dummy-model", "--num-samples", raw_value])
    with pytest.raises(SystemExit) as exc_info:
        wwb.parse_args()

    assert exc_info.value.code == 2
    assert "invalid positive_integer value" in capsys.readouterr().err

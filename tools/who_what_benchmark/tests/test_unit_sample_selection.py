# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import argparse

import pandas as pd
import pytest

from whowhatbench.registry import BaseEvaluator
from whowhatbench.sample_selection import (
    DATASET_COLUMN,
    SAMPLE_ID_COLUMN,
    add_sample_columns,
    align_samples,
    parse_slice,
    required_samples,
    select_indices,
)


@pytest.mark.parametrize(
    "value, expected",
    [
        ("4:100:4", slice(4, 100, 4)),
        ("4::", slice(4, None, None)),
        ("4:", slice(4, None, None)),
        (":10", slice(None, 10, None)),
        ("::2", slice(None, None, 2)),
    ],
)
def test_parse_slice(value, expected):
    assert parse_slice(value) == expected


@pytest.mark.parametrize("value", ["4", "a:b", "1:2:3:4", "-1:5", "0:5:0", "0:5:-1"])
def test_parse_slice_rejects_invalid(value):
    with pytest.raises(argparse.ArgumentTypeError):
        parse_slice(value)


@pytest.mark.parametrize(
    "num_samples, sample_slice, expected",
    [
        (None, None, None),
        (5, None, 5),
        (None, slice(4, None), None),
        (None, slice(4, 100, 4), 100),
        (5, slice(4, 100, 4), 21),
        (50, slice(4, 100, 4), 100),
    ],
)
def test_required_samples(num_samples, sample_slice, expected):
    assert required_samples(num_samples, sample_slice) == expected


def test_select_indices():
    assert select_indices(10, None, None) == list(range(10))
    assert select_indices(10, 3, None) == [0, 1, 2]
    assert select_indices(30, 3, slice(4, None)) == [4, 5, 6]
    assert select_indices(30, None, slice(4, 20, 4)) == [4, 8, 12, 16]
    assert select_indices(5, None, slice(10, None)) == []


def _frame(ids=None, dataset=None):
    df = pd.DataFrame({"prompts": [f"p{i}" for i in (ids if ids is not None else range(3))]})
    if ids is not None:
        df[SAMPLE_ID_COLUMN] = ids
    if dataset is not None:
        df[DATASET_COLUMN] = dataset
    return df


def test_add_sample_columns_uses_default_dataset_name():
    df = add_sample_columns(pd.DataFrame({"prompts": ["a", "b"]}), [4, 8], None)
    assert df[SAMPLE_ID_COLUMN].tolist() == [4, 8]
    assert df[DATASET_COLUMN].tolist() == ["default", "default"]


def test_align_without_columns_compares_from_start(caplog):
    gt, pred = align_samples(_frame(), _frame()[:2])
    assert pred["prompts"].tolist() == ["p0", "p1"]
    assert gt["prompts"].tolist() == ["p0", "p1"]
    assert "common samples" in caplog.text


def test_align_missing_column_on_one_side_uses_range():
    gt, pred = align_samples(_frame([0, 1, 2]), _frame())
    assert gt["prompts"].tolist() == pred["prompts"].tolist() == ["p0", "p1", "p2"]


def test_align_different_ids_warns_and_uses_intersection(caplog):
    gt, pred = align_samples(_frame([4, 5, 6, 7]), _frame([6, 7, 8]))
    assert gt["prompts"].tolist() == ["p6", "p7"]
    assert pred["prompts"].tolist() == ["p6", "p7"]
    assert "common samples" in caplog.text


def test_align_equal_ids_does_not_warn(caplog):
    align_samples(_frame([4, 8]), _frame([4, 8]))
    assert not caplog.text


def test_align_takes_dataset_into_account():
    gt = _frame([0, 1], ["a", "b"])
    pred = _frame([1, 0], ["b", "b"])
    aligned_gt, aligned_pred = align_samples(gt, pred)
    assert aligned_gt["prompts"].tolist() == ["p1"]
    assert aligned_pred["prompts"].tolist() == ["p1"]


def test_align_without_common_samples_raises():
    with pytest.raises(ValueError, match="no common samples"):
        align_samples(_frame([0, 1]), _frame([2, 3]))


def test_align_duplicate_ids_raise():
    with pytest.raises(ValueError, match="unique"):
        align_samples(_frame([0, 0]), _frame([0, 1]))


class _Evaluator(BaseEvaluator):
    def get_generation_fn(self):
        return None

    def score(self, *args, **kwargs):
        return None

    def worst_examples(self, *args, **kwargs):
        return None


def test_base_evaluator_selects_and_tags_samples():
    evaluator = _Evaluator()
    evaluator._init_sampling(2, slice(1, None, 2), "my_dataset")
    assert evaluator._samples_to_load() == 4

    data, ids = evaluator._select_samples(pd.DataFrame({"prompts": list("abcdefg")}))
    assert ids == [1, 3]
    assert data["prompts"].tolist() == ["b", "d"]

    tagged = evaluator._tag_samples(data.reset_index(drop=True), ids)
    assert tagged[SAMPLE_ID_COLUMN].tolist() == [1, 3]
    assert tagged[DATASET_COLUMN].tolist() == ["my_dataset", "my_dataset"]

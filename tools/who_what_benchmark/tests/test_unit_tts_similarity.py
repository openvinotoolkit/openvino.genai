# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from whowhatbench.tts_similarity import dtw_mean_distance


@pytest.mark.parametrize(
    "reference, prediction, expected",
    [
        ([0.0, 2.0, 4.0], [1.0, 3.0, 5.0], 1.0),
        ([0.0, 2.0], [1.0, 1.0, 3.0], 1.0),
        ([2.0], [5.0], 3.0),
        ([0.0, 2.0], [0.0, 2.0], 0.0),
    ],
)
def test_dtw_mean_distance_normalizes_by_warping_path(reference, prediction, expected):
    reference = np.array([reference])
    prediction = np.array([prediction])

    assert dtw_mean_distance(reference, prediction) == pytest.approx(expected)


@pytest.mark.parametrize("reference, prediction", [([], [1.0]), ([1.0], []), ([], [])])
def test_dtw_mean_distance_empty_input(reference, prediction):
    assert dtw_mean_distance(np.array([reference]), np.array([prediction])) is None

# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as pd
import pytest
from whowhatbench.whowhat_metrics import RerankingSimilarity


def _scores_file(path, rows):
    # rows of [document index, score], like the files saved by RerankingEvaluator
    with open(path, "wb") as f:
        np.save(f, np.array(rows, dtype=np.float32))
    return str(path)


def _evaluate(tmp_path, gold_rows, prediction_rows):
    gold = pd.DataFrame({"top_n_scores_path": [_scores_file(tmp_path / "gold.npy", gold_rows)]})
    prediction = pd.DataFrame({"top_n_scores_path": [_scores_file(tmp_path / "prediction.npy", prediction_rows)]})
    return RerankingSimilarity().evaluate(gold, prediction)


def test_same_ranking(tmp_path):
    rows = [[0, 0.9], [1, 0.5], [2, 0.1]]
    metric, per_query = _evaluate(tmp_path, rows, rows)

    assert metric["similarity"] == pytest.approx(1.0)
    assert per_query["per_text_scores_diff"] == [[0.0, 0.0, 0.0]]


def test_document_missing_from_prediction(tmp_path):
    # document 2 is not in the prediction's ranking, so it gets the max difference of 1
    metric, per_query = _evaluate(tmp_path, [[0, 0.9], [1, 0.5], [2, 0.1]], [[0, 0.9], [1, 0.5]])

    assert per_query["per_text_scores_diff"] == [[0.0, 0.0, 1.0]]
    assert metric["similarity"] == pytest.approx(0.5)

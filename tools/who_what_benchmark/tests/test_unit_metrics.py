# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
import pandas as pd
import pytest
from whowhatbench.whowhat_metrics import RerankingSimilarity, ToolCallMatch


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


FLIGHT = {"origin": "MAD", "destination": "LHR", "passengers": 1, "direct": True}


def _call(arguments, name="search_flights", **dumps_kwargs):
    call = json.dumps({"name": name, "arguments": arguments}, **dumps_kwargs)
    return f"<tool_call>\n{call}\n</tool_call>"


def _tool_call_scores(reference, answer):
    metric, per_prompt = ToolCallMatch().evaluate(
        pd.DataFrame({"answers": [reference]}), pd.DataFrame({"answers": [answer]})
    )
    assert metric["tool_call"] == pytest.approx(per_prompt["tool_call"][0], nan_ok=True)
    return per_prompt["tool_call"][0], metric["tool_call_invalid"]


@pytest.mark.parametrize(
    ("answer", "expected_score", "expected_invalid"),
    [
        pytest.param(_call(FLIGHT), 1, 0, id="same"),
        pytest.param(_call(dict(reversed(FLIGHT.items())), indent=2), 1, 0, id="key_order_and_layout"),
        pytest.param("I will search.\n" + _call(FLIGHT), 1, 0, id="text_around"),
        pytest.param(_call(FLIGHT).removesuffix("</tool_call>"), 1, 0, id="no_closing_tag"),
        pytest.param(_call({**FLIGHT, "passengers": 1.0}), 1, 0, id="same_number"),
        pytest.param(_call({**FLIGHT, "origin": "LHR", "destination": "MAD"}), 0, 0, id="swapped_values"),
        pytest.param(_call({**FLIGHT, "passengers": True}), 0, 0, id="bool_is_not_number"),
        pytest.param(_call({**FLIGHT, "passengers": "1"}), 0, 0, id="string_is_not_number"),
        pytest.param(_call(FLIGHT, name="book_flight"), 0, 0, id="other_function"),
        pytest.param("There are no flights.", 0, 0, id="no_call"),
        pytest.param(_call(FLIGHT) * 2, 0.5, 0, id="repeated_call"),
        pytest.param(_call(FLIGHT).replace("}", ""), 0, 1, id="invalid_json"),
        pytest.param('<tool_call>{"name": "search_flights"}</tool_call>', 0, 1, id="no_arguments"),
        pytest.param('<tool_call>{"name": "f", "arguments": ' + "[" * 100000, 0, 1, id="too_deep_json"),
    ],
)
def test_tool_call(answer, expected_score, expected_invalid):
    assert _tool_call_scores(_call(FLIGHT), answer) == (expected_score, expected_invalid)


def test_tool_call_ignores_order_of_parallel_calls():
    first, second = _call({"city": "Paris"}), _call({"city": "Rome"})

    assert _tool_call_scores(first + second, second + first) == (1, 0)
    assert _tool_call_scores(first + second, second) == (0.5, 0)


def test_tool_call_not_expected():
    assert _tool_call_scores("Hello!", _call(FLIGHT)) == (0, 0)


XML_CALL = "<tool_call>\n<function=search_flights>\n</function>\n</tool_call>"


@pytest.mark.parametrize(
    ("answer", "expected_invalid"),
    [("Hello!", 0), (XML_CALL, np.nan)],
    ids=["no_calls", "reference_is_not_json"],
)
def test_tool_call_skips_prompt(answer, expected_invalid, caplog):
    gt = pd.DataFrame({"answers": [answer, _call(FLIGHT)]})
    prediction = pd.DataFrame({"answers": [answer, _call(FLIGHT).replace("}", "")]})

    metric, per_prompt = ToolCallMatch().evaluate(gt, prediction)

    np.testing.assert_equal(per_prompt["tool_call"], [np.nan, 0])
    np.testing.assert_equal(per_prompt["tool_call_invalid"], [expected_invalid, 1])
    assert metric == {"tool_call": 0, "tool_call_invalid": 1}
    assert "not computed for 1 of 2 prompts" in caplog.text


def test_tool_call_is_empty_when_no_reference_is_readable():
    score, num_invalid = _tool_call_scores(XML_CALL, XML_CALL)

    assert np.isnan(score)
    assert np.isnan(num_invalid)

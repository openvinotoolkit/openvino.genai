# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import sys
import pytest
import ast
import json
import pandas as pd
import logging
from argparse import Namespace
from conftest import assert_output_artifacts, convert_model, get_similarity, run_wwb, wwb_default_datasets
from whowhatbench.wwb import load_prompts_reranking


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

local_datasets = wwb_default_datasets()


@pytest.mark.parametrize(
    ("model_id", "threshold"),
    [
        ("cross-encoder/ms-marco-TinyBERT-L2-v2", 0.99),
        ("Qwen/Qwen3-Reranker-0.6B", 0.99),
        ("tomaarsen/Qwen3-Reranker-0.6B-seq-cls", 0.99),
    ],
)
@pytest.mark.xfail(sys.platform == "darwin", reason="Hangs. Ticket 175534", run=False)
def test_reranking_optimum(model_id, threshold, tmp_path):
    gt_file = tmp_path / "gt.csv"
    model_path = convert_model(model_id)
    common_args = ["--num-samples", "1", "--gt-data", gt_file, "--device", "CPU", "--model-type", "text-reranking"]

    # Collect reference with HF model
    run_wwb(["--base-model", model_id, *common_args, "--hf"])
    assert gt_file.exists()
    assert (tmp_path / "reference").exists()

    for backend_args in ([], ["--genai"]):
        outputs_path = tmp_path / ("genai" if backend_args else "optimum")
        outputs = run_wwb(["--target-model", model_path, *common_args, *backend_args, "--output", outputs_path])
        assert "Metrics for model" in outputs
        assert_output_artifacts(outputs_path)
        assert (outputs_path / "target").exists()
        similarity = get_similarity(outputs)
        assert similarity >= threshold

    # test w/o models
    outputs = run_wwb(["--target-data", outputs_path / "target.csv", *common_args, "--genai"])
    assert get_similarity(outputs) == similarity


RERANKING_MODEL_ID = "cross-encoder/ms-marco-TinyBERT-L2-v2"


def write_reranking_csv(path, rows):
    pd.DataFrame(
        {
            "query": [query for query, _ in rows],
            "passages": [json.dumps(passages) for _, passages in rows],
        }
    ).to_csv(path, index=False)


def test_reranking_custom_dataset(tmp_path):
    rows = [
        ("How do I bake sourdough bread?", ["Mix flour, water and starter.", "Bake at 230 C for 40 minutes."]),
        ("What is the boiling point of water?", ["Water boils at 100 C at sea level.", "Ice melts at 0 C."]),
    ]
    dataset_file = tmp_path / "reranking.csv"
    write_reranking_csv(dataset_file, rows)
    gt_file = tmp_path / "gt.csv"

    run_wwb(
        [
            "--base-model",
            RERANKING_MODEL_ID,
            "--num-samples",
            "2",
            "--gt-data",
            gt_file,
            "--device",
            "CPU",
            "--model-type",
            "text-reranking",
            "--hf",
            "--dataset",
            dataset_file,
        ]
    )

    gt_data = pd.read_csv(gt_file, keep_default_na=False)
    assert list(gt_data["query"]) == [query for query, _ in rows]
    assert [ast.literal_eval(passages) for passages in gt_data["passages"]] == [passages for _, passages in rows]


def test_reranking_custom_dataset_invalid_passages(tmp_path):
    dataset_file = tmp_path / "reranking.csv"
    pd.DataFrame({"query": ["How do I bake sourdough bread?"], "passages": ["not json"]}).to_csv(
        dataset_file, index=False
    )

    with pytest.raises(ValueError, match="'passages' must be a JSON list of strings"):
        load_prompts_reranking(Namespace(dataset=str(dataset_file)))


def test_reranking_non_csv_dataset_not_supported():
    with pytest.raises(ValueError, match="is not supported for --model-type text-reranking for now"):
        load_prompts_reranking(Namespace(dataset="wikitext,wikitext-2-v1"))

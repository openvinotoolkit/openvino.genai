# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import sys

import datasets
import pandas as pd
import pytest
from whowhatbench import wwb


def load(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["wwb", "--base-model", "model", "--model-type", "text-reranking", *args])
    parsed_args = wwb.parse_args()
    wwb.check_args(parsed_args)
    return wwb.load_prompts_reranking(parsed_args)


def write_dataset(path, splits=("train",), num_rows=30):
    # datasets.load_dataset loads a local folder with parquet files like a Hugging Face dataset
    path.mkdir()
    for split in splits:
        pd.DataFrame(
            {
                "query": [f"{split} query {i}" for i in range(num_rows)],
                "passages": [[f"passage {i}"] for i in range(num_rows)],
                "nested": [{"text": [f"nested passage {i}"]} for i in range(num_rows)],
            }
        ).to_parquet(path / f"{split}.parquet")
    return str(path)


def test_samples_are_shuffled_with_seed(tmp_path, monkeypatch):
    dataset = write_dataset(tmp_path / "data")

    default = load(monkeypatch, "--dataset", dataset)

    assert len(default["query"]) == len(default["passages"]) == 24
    assert default["query"] != [f"train query {i}" for i in range(24)]
    # Queries keep their own passages
    assert [query.split()[-1] for query in default["query"]] == [docs[0].split()[-1] for docs in default["passages"]]
    assert load(monkeypatch, "--dataset", dataset, "--dataset-seed", "42") == default
    assert load(monkeypatch, "--dataset", dataset, "--dataset-seed", "1") != default
    assert load(monkeypatch, "--dataset", dataset, "--num-samples", "5")["query"] == default["query"][:5]
    assert len(load(monkeypatch, "--dataset", dataset, "--num-samples", "100")["query"]) == 30


def test_split_is_required_only_for_several_splits(tmp_path, monkeypatch):
    dataset = write_dataset(tmp_path / "data", splits=("train", "test"))

    with pytest.raises(ValueError, match="several splits, select one with --split"):
        load(monkeypatch, "--dataset", dataset)
    prompts = load(monkeypatch, "--dataset", dataset, "--split", "test")
    assert all(query.startswith("test") for query in prompts["query"])


def test_subset_is_passed_to_load_dataset(monkeypatch):
    calls = []

    def load_dataset(**kwargs):
        calls.append(kwargs)
        return datasets.Dataset.from_dict({"query": ["q"], "passages": [["p"]]})

    monkeypatch.setattr(datasets, "load_dataset", load_dataset)

    load(monkeypatch, "--dataset", "org/data", "--dataset-subset", "v2.1", "--split", "validation")

    assert calls == [{"path": "org/data", "name": "v2.1", "split": "validation"}]


def test_dataset_field(tmp_path, monkeypatch):
    dataset = write_dataset(tmp_path / "data")

    prompts = load(monkeypatch, "--dataset", dataset, "--dataset-field", "query", "nested,text")
    assert all(docs[0].startswith("nested passage") for docs in prompts["passages"])

    with pytest.raises(ValueError, match="must hold a non-empty list of strings"):
        load(monkeypatch, "--dataset", dataset, "--dataset-field", "query", "nested")
    with pytest.raises(ValueError, match=r"has no columns \['question'\]"):
        load(monkeypatch, "--dataset", dataset, "--dataset-field", "question", "passages")
    with pytest.raises(ValueError, match="requires two values"):
        load(monkeypatch, "--dataset", dataset, "--dataset-field", "query")


def test_dataset_options_of_other_model_types(monkeypatch):
    def check(*args):
        monkeypatch.setattr(sys, "argv", ["wwb", "--base-model", "model", "--model-type", "text", *args])
        parsed_args = wwb.parse_args()
        wwb.check_args(parsed_args)
        return parsed_args.dataset_field

    assert check() == "text"
    assert check("--dataset-field", "question") == "question"
    with pytest.raises(ValueError, match="requires one value"):
        check("--dataset-field", "question", "context")
    with pytest.raises(ValueError, match="only with --model-type text-reranking"):
        check("--dataset-subset", "v2.1")

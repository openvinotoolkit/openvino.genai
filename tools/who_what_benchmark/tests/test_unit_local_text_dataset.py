import json
from argparse import Namespace

import pytest
from whowhatbench.wwb import load_prompts


def make_args(dataset, model_type="text", dataset_field=None, split=None):
    # Mirrors check_args(): --dataset-field defaults to "text" and we remember whether it was passed.
    return Namespace(
        dataset=str(dataset),
        model_type=model_type,
        dataset_field=dataset_field if dataset_field is not None else "text",
        dataset_field_is_default=dataset_field is None,
        split=split,
    )


@pytest.mark.parametrize("model_type", ["text", "text-to-image"])
def test_local_csv_falls_back_to_prompts_column(tmp_path, model_type):
    dataset = tmp_path / "prompts.csv"
    dataset.write_text("prompts,text\nfirst prompt,ignored\nsecond prompt,ignored\n", encoding="utf-8")

    assert load_prompts(make_args(dataset, model_type)) == {"prompts": ["first prompt", "second prompt"]}


@pytest.mark.parametrize("model_type", ["text", "text-to-image"])
def test_local_csv_uses_explicit_dataset_field(tmp_path, model_type):
    dataset = tmp_path / "prompts.csv"
    dataset.write_text("question,prompts\nWhat is OpenVINO?,unused\nWhy?,unused\n", encoding="utf-8")

    args = make_args(dataset, model_type, dataset_field="question")

    assert load_prompts(args) == {"prompts": ["What is OpenVINO?", "Why?"]}


def test_local_csv_with_missing_column_raises(tmp_path):
    dataset = tmp_path / "prompts.csv"
    dataset.write_text("question\nWhat is OpenVINO?\n", encoding="utf-8")

    with pytest.raises(ValueError, match="must contain a 'prompts' column"):
        load_prompts(make_args(dataset))


@pytest.mark.parametrize("model_type", ["text", "text-to-image"])
def test_local_jsonl_uses_dataset_field(tmp_path, model_type):
    dataset = tmp_path / "prompts.jsonl"
    rows = [{"instruction": "Describe a cat", "id": 1}, {"instruction": "Describe a dog", "id": 2}]
    dataset.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

    args = make_args(dataset, model_type, dataset_field="instruction")

    assert load_prompts(args) == {"prompts": ["Describe a cat", "Describe a dog"]}


def test_local_json_defaults_to_text_field(tmp_path):
    dataset = tmp_path / "prompts.json"
    dataset.write_text(json.dumps([{"text": "hello"}, {"text": "world"}]), encoding="utf-8")

    assert load_prompts(make_args(dataset)) == {"prompts": ["hello", "world"]}


def test_local_json_with_missing_field_raises(tmp_path):
    dataset = tmp_path / "prompts.jsonl"
    dataset.write_text('{"text": "hello"}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="must contain a 'question' field"):
        load_prompts(make_args(dataset, dataset_field="question"))


def test_local_json_still_rejected_for_other_model_types(tmp_path):
    dataset = tmp_path / "prompts.jsonl"
    dataset.write_text('{"text": "hello"}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="supported only for --model-type text-agent"):
        load_prompts(make_args(dataset, model_type="text-embedding"))

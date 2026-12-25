# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import json
from argparse import Namespace
from unittest.mock import Mock

import pytest

from whowhatbench import wwb


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "describe_image",
            "description": "Describe an image.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
        },
    }
]


def _visual_args(**overrides):
    values = {
        "dataset": "org/visual-agent-dataset",
        "split": None,
        "dataset_field": None,
        "short_prompt": False,
        "model_type": "visual-text-agent",
    }
    values.update(overrides)
    return Namespace(**values)


def _hub_record(**overrides):
    record = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is in this image?"},
                    {"type": "image", "image": "images/sample.png"},
                ],
            }
        ],
        "tools": TOOLS,
        "images": ["images/sample.png"],
        "image": "images/sample.png",
        "media": {"image": "images/sample.png"},
    }
    record.update(overrides)
    return record


@pytest.mark.parametrize(
    ("dataset", "expected_path", "expected_name", "split", "expected_split"),
    [
        ("org/visual-agent-dataset", "org/visual-agent-dataset", None, None, "validation"),
        ("org/visual-agent-dataset", "org/visual-agent-dataset", None, "test", "test"),
        (
            "org/visual-agent-dataset,default",
            "org/visual-agent-dataset",
            "default",
            None,
            "validation",
        ),
    ],
)
def test_load_visual_text_agent_hub_dataset(monkeypatch, dataset, expected_path, expected_name, split, expected_split):
    records = [_hub_record()]
    load_dataset = Mock(return_value=records)
    monkeypatch.setattr(wwb, "load_dataset", load_dataset)

    result = wwb.load_agent_dataset(_visual_args(dataset=dataset, split=split))

    assert result == records
    assert result[0]["messages"][0]["content"][1]["image"] == "images/sample.png"
    assert result[0]["tools"] == TOOLS
    assert result[0]["images"] == ["images/sample.png"]
    assert result[0]["image"] == "images/sample.png"
    assert result[0]["media"] == {"image": "images/sample.png"}
    load_dataset.assert_called_once_with(
        path=expected_path,
        name=expected_name,
        split=expected_split,
    )


def test_load_visual_text_agent_hub_dataset_parses_json_strings(monkeypatch):
    record = {
        "messages": json.dumps([{"role": "user", "content": "Describe the scene."}]),
        "tools": json.dumps(TOOLS),
        "images": json.dumps(["images/scene.png"]),
    }
    monkeypatch.setattr(wwb, "load_dataset", Mock(return_value=[record]))

    result = wwb.load_agent_dataset(_visual_args())

    assert result[0]["messages"] == [{"role": "user", "content": "Describe the scene."}]
    assert result[0]["tools"] == TOOLS
    assert result[0]["images"] == ["images/scene.png"]


def test_load_visual_text_agent_hub_dataset_uses_dataset_field(monkeypatch):
    records = [
        {
            "conversation": [{"role": "user", "content": "Look at the picture."}],
            "images": ["images/picture.png"],
        }
    ]
    monkeypatch.setattr(wwb, "load_dataset", Mock(return_value=records))

    result = wwb.load_agent_dataset(_visual_args(dataset_field="conversation"))

    assert result[0]["messages"] == [{"role": "user", "content": "Look at the picture."}]
    assert result[0]["images"] == ["images/picture.png"]


def test_text_agent_does_not_load_hub_dataset(monkeypatch):
    load_dataset = Mock()
    monkeypatch.setattr(wwb, "load_dataset", load_dataset)

    args = Namespace(
        dataset="org/agent-dataset",
        split=None,
        short_prompt=False,
        model_type="text-agent",
    )

    with pytest.raises(ValueError, match="must be a .json or .jsonl file"):
        wwb.load_agent_dataset(args)

    load_dataset.assert_not_called()


@pytest.mark.parametrize("as_jsonl", [False, True])
def test_visual_text_agent_preserves_local_json_loading(tmp_path, monkeypatch, as_jsonl):
    load_dataset = Mock()
    monkeypatch.setattr(wwb, "load_dataset", load_dataset)

    record = {
        "messages": [{"role": "user", "content": "Say hello in one word."}],
        "tools": TOOLS,
        "images": ["images/local.png"],
    }
    dataset_path = tmp_path / ("messages.jsonl" if as_jsonl else "messages.json")
    if as_jsonl:
        dataset_path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    else:
        dataset_path.write_text(json.dumps([record]), encoding="utf-8")

    result = wwb.load_agent_dataset(_visual_args(dataset=str(dataset_path)))

    assert result == [record]
    load_dataset.assert_not_called()


def test_visual_text_agent_default_dataset_still_loads_builtin_jsonl(monkeypatch):
    load_dataset = Mock()
    monkeypatch.setattr(wwb, "load_dataset", load_dataset)

    result = wwb.load_agent_dataset(_visual_args(dataset=None, short_prompt=True))

    assert isinstance(result, list)
    assert result
    assert "messages" in result[0]
    load_dataset.assert_not_called()


def test_visual_text_agent_hub_dataset_rejects_empty_split(monkeypatch):
    monkeypatch.setattr(wwb, "load_dataset", Mock(return_value=[]))

    with pytest.raises(ValueError, match="is empty for split 'validation'"):
        wwb.load_agent_dataset(_visual_args())


@pytest.mark.parametrize(
    ("record", "match"),
    [
        ({"tools": TOOLS}, "missing 'messages'"),
        ({"messages": "not-a-list"}, "must contain a 'messages' list"),
        ({"messages": []}, "non-empty 'messages' list"),
        (
            {"messages": [{"role": "user", "content": "Hi"}], "tools": {"name": "bad"}},
            "invalid 'tools'",
        ),
        ("not-a-record", "must be a mapping"),
    ],
)
def test_visual_text_agent_hub_dataset_rejects_invalid_records(monkeypatch, record, match):
    monkeypatch.setattr(wwb, "load_dataset", Mock(return_value=[record]))

    with pytest.raises(ValueError, match=match):
        wwb.load_agent_dataset(_visual_args())

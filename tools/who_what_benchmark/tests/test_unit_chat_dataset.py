# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import json
import sys
from argparse import Namespace
from pathlib import Path
from unittest.mock import Mock

import pytest
from PIL import Image
from whowhatbench import wwb


def _write_png(path: Path, color=(12, 34, 56)) -> Path:
    img = Image.new("RGB", (8, 8), color=color)
    img.save(path)
    return path


def test_text_chat_local_json_preserves_turn_order(tmp_path):
    dataset_path = tmp_path / "chats.json"
    dataset_path.write_text(
        json.dumps([["First turn", "Second turn", "Third turn"], ["Another chat"]]),
        encoding="utf-8",
    )

    args = Namespace(model_type="text-chat", dataset=str(dataset_path), split=None, dataset_field="text")
    assert wwb.load_prompts(args) == {
        "prompts": [
            ["First turn", "Second turn", "Third turn"],
            ["Another chat"],
        ]
    }


def test_text_chat_local_jsonl_messages_extracts_user_turns_in_order(tmp_path):
    dataset_path = tmp_path / "chats.jsonl"
    records = [
        {
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "Zebra question"},
                {"role": "assistant", "content": "Ignored gold reply"},
                {"role": "user", "content": "Apple follow-up"},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "Second convo turn 1"},
            ]
        },
    ]
    dataset_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    args = Namespace(
        model_type="text-chat",
        dataset=str(dataset_path),
        split=None,
        dataset_field="messages",
    )
    assert wwb.load_prompts(args) == {
        "prompts": [
            ["Zebra question", "Apple follow-up"],
            ["Second convo turn 1"],
        ]
    }


def test_text_chat_csv_grouped_and_json_cells_preserve_order(tmp_path):
    grouped_csv = tmp_path / "grouped.csv"
    grouped_csv.write_text(
        'conversation_id,prompts\nconv_b,"Turn B1"\nconv_a,"Turn A1"\nconv_b,"Turn B2"\nconv_a,"Turn A2"\n',
        encoding="utf-8",
    )
    args = Namespace(model_type="text-chat", dataset=str(grouped_csv), split=None, dataset_field="text")
    assert wwb.load_prompts(args) == {
        "prompts": [
            ["Turn B1", "Turn B2"],
            ["Turn A1", "Turn A2"],
        ]
    }

    json_csv = tmp_path / "json_cells.csv"
    json_csv.write_text(
        'prompts\n"[""One"", ""Two"", ""Three""]"\n"Single turn"\n',
        encoding="utf-8",
    )
    args_cells = Namespace(model_type="text-chat", dataset=str(json_csv), split=None, dataset_field="text")
    assert wwb.load_prompts(args_cells) == {
        "prompts": [
            ["One", "Two", "Three"],
            ["Single turn"],
        ]
    }


def test_text_chat_hf_dataset_and_num_samples(monkeypatch):
    hf_rows = {
        "conversation": [
            [
                {"from": "human", "value": "Hi"},
                {"from": "gpt", "value": "Hello"},
                {"from": "human", "value": "Explain OpenVINO"},
            ],
            [
                {"from": "human", "value": "Unused second sample"},
            ],
        ]
    }
    load_dataset = Mock(return_value=hf_rows)
    monkeypatch.setattr(wwb, "load_dataset", load_dataset)

    args = Namespace(
        model_type="text-chat",
        dataset="org/chat-ds",
        split="test",
        dataset_field="text",
        num_samples=1,
    )
    assert wwb.load_prompts(args) == {"prompts": [["Hi", "Explain OpenVINO"]]}
    load_dataset.assert_called_once_with(path="org/chat-ds", name=None, split="test")


def test_visual_text_chat_local_json_resolves_relative_images(tmp_path):
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    img1 = _write_png(img_dir / "cat.png", color=(200, 10, 10))
    img2 = _write_png(img_dir / "dog.png", color=(10, 200, 10))

    dataset_path = tmp_path / "vlm_chats.json"
    dataset_path.write_text(
        json.dumps(
            [
                [
                    {"text": "What animal?", "images": ["imgs/cat.png"]},
                    {"text": "What color?", "images": []},
                    {"text": "Compare both", "images": ["imgs/dog.png"]},
                ],
                [
                    {"text": "Second conversation", "images": ["imgs/cat.png"]},
                ],
            ]
        ),
        encoding="utf-8",
    )

    args = Namespace(
        model_type="visual-text-chat",
        dataset=str(dataset_path),
        split=None,
        dataset_field="text",
        num_samples=1,
    )
    loaded = wwb.load_prompts(args)

    assert len(loaded) == 1
    assert len(loaded[0]) == 3
    assert [t["prompt"] for t in loaded[0]] == ["What animal?", "What color?", "Compare both"]
    assert all(t["videos"] is None for t in loaded[0])
    assert len(loaded[0][0]["images"]) == 1
    assert isinstance(loaded[0][0]["images"][0], Image.Image)
    assert loaded[0][0]["images"][0].getpixel((0, 0))[:3] == Image.open(img1).getpixel((0, 0))[:3]
    assert loaded[0][1]["images"] is None
    assert len(loaded[0][2]["images"]) == 1
    assert loaded[0][2]["images"][0].getpixel((0, 0))[:3] == Image.open(img2).getpixel((0, 0))[:3]


def test_visual_text_chat_hf_dataset_passes_conversation_images(monkeypatch, tmp_path):
    img_a = _write_png(tmp_path / "a.png", color=(5, 6, 7))
    pil_a = Image.open(img_a).convert("RGB")
    hf_rows = {
        "messages": [
            [
                {"role": "user", "content": "Describe picture"},
                {"role": "assistant", "content": "It is a square."},
                {"role": "user", "content": "What color is it?"},
            ]
        ],
        "images": [[pil_a]],
    }
    monkeypatch.setattr(wwb, "load_dataset", Mock(return_value=hf_rows))

    args = Namespace(
        model_type="visual-text-chat",
        dataset="org/vlm-chat",
        split=None,
        dataset_field="text",
    )
    loaded = wwb.load_prompts(args)

    assert len(loaded) == 1
    assert [t["prompt"] for t in loaded[0]] == ["Describe picture", "What color is it?"]
    assert loaded[0][0]["images"] == [pil_a]
    assert loaded[0][1]["images"] is None


def test_visual_text_chat_csv_grouped_by_conversation_id(tmp_path):
    _write_png(tmp_path / "turn1.png", color=(40, 50, 60))
    _write_png(tmp_path / "turn2.png", color=(70, 80, 90))
    csv_path = tmp_path / "vlm_chat.csv"
    csv_path.write_text(
        "conversation_id,prompts,images\n"
        '1,"Turn 1","turn1.png"\n'
        '1,"Turn 2 (no image)",\n'
        '2,"Other chat","[""turn1.png"", ""turn2.png""]"\n',
        encoding="utf-8",
    )

    args = Namespace(
        model_type="visual-text-chat",
        dataset=str(csv_path),
        split=None,
        dataset_field="text",
    )
    loaded = wwb.load_prompts(args)

    assert len(loaded) == 2
    assert [t["prompt"] for t in loaded[0]] == ["Turn 1", "Turn 2 (no image)"]
    assert len(loaded[0][0]["images"]) == 1
    assert loaded[0][1]["images"] is None
    assert [t["prompt"] for t in loaded[1]] == ["Other chat"]
    assert len(loaded[1][0]["images"]) == 2


def test_visual_text_chat_explicit_missing_dataset_field_raises(tmp_path):
    dataset_path = tmp_path / "chats.jsonl"
    dataset_path.write_text(json.dumps({"messages": [{"role": "user", "content": "Hi"}]}) + "\n", encoding="utf-8")

    args = Namespace(
        model_type="visual-text-chat",
        dataset=str(dataset_path),
        split=None,
        dataset_field="nonexistent",
    )
    with pytest.raises(ValueError, match="nonexistent"):
        wwb.load_prompts(args)


def test_create_evaluator_passes_test_data_for_visual_text_chat(monkeypatch, tmp_path):
    _write_png(tmp_path / "pic.png")
    dataset_path = tmp_path / "vlm_chat.json"
    dataset_path.write_text(
        json.dumps([[{"text": "What is here?", "images": ["pic.png"]}]]),
        encoding="utf-8",
    )

    captured_kwargs = {}

    class _DummyVisualChatEvaluator:
        def __init__(self, **kwargs):
            captured_kwargs.update(kwargs)

    monkeypatch.setitem(wwb.EVALUATOR_REGISTRY, "visual-text-chat", _DummyVisualChatEvaluator)
    monkeypatch.setattr(
        wwb,
        "load_processor",
        lambda _args: (Namespace(chat_template="template", tokenizer=Namespace(chat_template="template")), None),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "wwb",
            "--base-model",
            "dummy-vlm",
            "--model-type",
            "visual-text-chat",
            "--dataset",
            str(dataset_path),
            "--hf",
        ],
    )
    args = wwb.parse_args()
    wwb.check_args(args)
    args.generation_config_extra = None

    wwb.create_evaluator(Mock(), args)

    assert isinstance(captured_kwargs["test_data"], list)
    assert len(captured_kwargs["test_data"]) == 1
    assert captured_kwargs["test_data"][0][0]["prompt"] == "What is here?"
    assert len(captured_kwargs["test_data"][0][0]["images"]) == 1


def test_create_evaluator_without_dataset_passes_none_for_visual_text_chat(monkeypatch):
    captured_kwargs = {}

    class _DummyVisualChatEvaluator:
        def __init__(self, **kwargs):
            captured_kwargs.update(kwargs)

    monkeypatch.setitem(wwb.EVALUATOR_REGISTRY, "visual-text-chat", _DummyVisualChatEvaluator)
    monkeypatch.setattr(
        wwb,
        "load_processor",
        lambda _args: (Namespace(chat_template="template", tokenizer=Namespace(chat_template="template")), None),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["wwb", "--base-model", "dummy-vlm", "--model-type", "visual-text-chat", "--hf"],
    )
    args = wwb.parse_args()
    wwb.check_args(args)
    args.generation_config_extra = None

    wwb.create_evaluator(Mock(), args)

    assert captured_kwargs["test_data"] is None


def test_text_chat_missing_explicit_dataset_field_raises(monkeypatch):
    monkeypatch.setattr(wwb, "load_dataset", Mock(return_value={"messages": [["Hi"]]}))
    args = Namespace(
        model_type="text-chat",
        dataset="org/chat-ds",
        split=None,
        dataset_field="missing_col",
    )
    with pytest.raises(ValueError, match="missing_col"):
        wwb.load_prompts(args)


def test_visual_text_chat_multimodal_content_and_image_dir(tmp_path):
    img_root = tmp_path / "external_imgs"
    img_root.mkdir()
    img_path = _write_png(img_root / "photo.png", color=(99, 88, 77))

    dataset_dir = tmp_path / "data"
    dataset_dir.mkdir()
    dataset_path = dataset_dir / "multimodal_chat.jsonl"
    record = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": "photo.png"},
                    {"type": "text", "text": "What is shown?"},
                ],
            },
            {"role": "assistant", "content": [{"type": "text", "text": "A square."}]},
            {"role": "user", "content": [{"type": "text", "text": "And now?"}]},
        ]
    }
    dataset_path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    args = Namespace(
        model_type="visual-text-chat",
        dataset=str(dataset_path),
        split=None,
        dataset_field="text",
        image_dir=str(img_root),
    )
    loaded = wwb.load_prompts(args)

    assert len(loaded) == 1
    assert [t["prompt"] for t in loaded[0]] == ["What is shown?", "And now?"]
    assert loaded[0][0]["images"][0].getpixel((0, 0))[:3] == Image.open(img_path).getpixel((0, 0))[:3]
    assert loaded[0][1]["images"] is None


def test_visual_text_chat_empty_turn_images_falls_back_to_row_images(tmp_path):
    img_path = _write_png(tmp_path / "fallback.png", color=(15, 25, 35))
    pil_img = Image.open(img_path).convert("RGB")
    dataset_path = tmp_path / "chats.jsonl"
    record = {
        "conversation": [
            {"text": "First question", "images": []},
            {"text": "Follow up", "images": []},
        ],
        "images": [pil_img],
    }
    loaded = wwb._prepare_chat_prompts(
        [record],
        Namespace(model_type="visual-text-chat", dataset=str(dataset_path), split=None, dataset_field="text"),
    )

    assert loaded[0][0]["images"] == [pil_img]
    assert loaded[0][1]["images"] is None


def test_chat_plain_prompt_starting_with_bracket_is_not_rejected(tmp_path):
    csv_path = tmp_path / "brackets.csv"
    csv_path.write_text('prompts\n"[1] Explain OpenVINO runtime"\n"[INST] Summarize this"\n', encoding="utf-8")

    args = Namespace(model_type="text-chat", dataset=str(csv_path), split=None, dataset_field="text")
    assert wwb.load_prompts(args) == {
        "prompts": [
            ["[1] Explain OpenVINO runtime"],
            ["[INST] Summarize this"],
        ]
    }


def test_chat_empty_dataset_raises(tmp_path):
    empty_json = tmp_path / "empty.json"
    empty_json.write_text("[]", encoding="utf-8")

    args = Namespace(model_type="text-chat", dataset=str(empty_json), split=None, dataset_field="text")
    with pytest.raises(ValueError, match="no conversations"):
        wwb.load_prompts(args)


def test_real_chat_evaluators_consume_loaded_dataset(monkeypatch, tmp_path):
    from whowhatbench import chat_text_evaluator, chat_visualtext_evaluator

    monkeypatch.setattr(chat_text_evaluator, "TextSimilarity", lambda *_args, **_kwargs: Mock())
    monkeypatch.setattr(chat_visualtext_evaluator, "TextSimilarity", lambda *_args, **_kwargs: Mock())

    text_csv = tmp_path / "text_chat.csv"
    text_csv.write_text(
        'conversation_id,prompts\n"001","First text turn"\n"001","Second text turn"\n',
        encoding="utf-8",
    )
    text_args = Namespace(model_type="text-chat", dataset=str(text_csv), split=None, dataset_field="text")
    recorded_text_turns = []

    evaluator_text = chat_text_evaluator.ChatTextEvaluator(
        base_model=Mock(),
        tokenizer=Namespace(chat_template="tpl"),
        gt_data=str(tmp_path / "text_gt.csv"),
        test_data=wwb.load_prompts(text_args),
        gen_answer_fn=lambda _m, _t, prompts, *_a, **_kw: recorded_text_turns.append(list(prompts)) or ["a1", "a2"],
    )
    assert recorded_text_turns == [["First text turn", "Second text turn"]]
    assert (tmp_path / "reference" / "prompts" / "chat_prompts_0.txt").read_text(encoding="utf-8") == (
        "First text turn\n\nSecond text turn"
    )
    assert evaluator_text.gt_data is not None

    _write_png(tmp_path / "turn.png", color=(77, 66, 55))
    vlm_json = tmp_path / "vlm_chat.json"
    vlm_json.write_text(
        json.dumps([[{"text": "See image", "images": ["turn.png"]}, {"text": "Follow up", "images": []}]]),
        encoding="utf-8",
    )
    vlm_args = Namespace(model_type="visual-text-chat", dataset=str(vlm_json), split=None, dataset_field="text")
    recorded_vlm_turns = []

    evaluator_vlm = chat_visualtext_evaluator.ChatVisualTextEvaluator(
        base_model=Mock(),
        tokenizer=Mock(chat_template="tpl"),
        processor=Mock(chat_template="tpl"),
        gt_data=str(tmp_path / "vlm_gt.csv"),
        test_data=wwb.load_prompts(vlm_args),
        gen_answer_fn=lambda _m, inputs, *_a, **_kw: recorded_vlm_turns.append(inputs) or ["v1", "v2"],
    )
    assert [t["prompt"] for t in recorded_vlm_turns[0]] == ["See image", "Follow up"]
    assert len(recorded_vlm_turns[0][0]["images"]) == 1
    assert recorded_vlm_turns[0][1]["images"] is None
    assert evaluator_vlm.gt_data is not None

# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from whowhatbench import wwb
from whowhatbench.inputs_preprocessors import MiniCPMOInputsPreprocessor


@pytest.mark.parametrize("split", [None, "test"])
def test_load_prompts_default_split(monkeypatch, split):
    load_dataset = Mock(return_value={"text": ["question"]})
    monkeypatch.setattr(wwb, "load_dataset", load_dataset)
    args = Namespace(dataset="org/dataset", split=split, dataset_field="text")

    assert wwb.load_prompts(args) == {"prompts": ["question"]}
    load_dataset.assert_called_once_with(path="org/dataset", name=None, split=split or "validation")


@pytest.mark.parametrize(
    "model_type,automatic_crop",
    [("minicpmv", True), ("minicpmo", True), ("minicpmv4_6", False), ("minicpm_ocr", False)],
)
def test_minicpm_automatic_crop(model_type, automatic_crop):
    assert wwb.is_model_with_automatic_crop(SimpleNamespace(model_type=model_type)) is automatic_crop


class _RecordingMiniCPMOProcessor:
    def __init__(self):
        self.prompts = []
        self.tokenizer = SimpleNamespace(apply_chat_template=self._apply_chat_template)

    @staticmethod
    def _apply_chat_template(messages, tokenize, add_generation_prompt):
        return messages[-1]["content"]

    def __call__(self, prompt, images, return_tensors):
        self.prompts.append(prompt)
        return {"input_ids": prompt}


@pytest.mark.parametrize(
    "version,expected_prompt",
    [
        (2.6, "(<image>./</image>)\nDescribe"),
        ("4.5", "<image>./</image>\nDescribe"),
        (None, "(<image>./</image>)\nDescribe"),
    ],
)
def test_minicpmo_image_tag_follows_model_version(version, expected_prompt):
    processor = _RecordingMiniCPMOProcessor()
    config = SimpleNamespace(model_type="minicpmo") if version is None else SimpleNamespace(version=version)

    MiniCPMOInputsPreprocessor().preprocess_inputs("Describe", image=object(), processor=processor, config=config)

    assert processor.prompts == [expected_prompt]

# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import json

import openvino_genai
import pytest

from whowhatbench.model_loaders import load_embedding_model


@pytest.mark.parametrize(
    ("model_type", "padding_side", "expected"),
    [
        ("bert", "left", "left"),
        ("bert", "right", "right"),
        ("bert", None, None),  # keeps the default, which is the padding side of the tokenizer
        ("qwen3_vl", "left", None),  # the multimodal pipeline always pads on the right
    ],
)
def test_genai_embedding_pipeline_gets_padding_side(monkeypatch, tmp_path, model_type, padding_side, expected):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type}))
    configs = []
    monkeypatch.setattr(
        openvino_genai,
        "EmbeddingPipeline",
        lambda model_dir, device, text_embedding_config, **ov_config: configs.append(text_embedding_config),
    )

    load_embedding_model(str(tmp_path), ov_config={}, use_genai=True, embeds_padding_side=padding_side)

    assert [config.padding_side for config in configs] == [expected]

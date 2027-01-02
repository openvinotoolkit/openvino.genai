# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import json
import logging
import sys
from types import SimpleNamespace

import pytest

from whowhatbench.utils import get_peft_lora_scale


def write_adapter(folder, **config):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "adapter_config.json").write_text(json.dumps(config))
    adapter_file = folder / "adapter_model.safetensors"
    adapter_file.touch()
    return adapter_file


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ({"r": 8, "lora_alpha": 8}, 1.0),
        ({"r": 8, "lora_alpha": 16}, 2.0),
        ({"r": 8, "lora_alpha": 32}, 4.0),
        ({"r": 16, "lora_alpha": 8, "use_rslora": True}, 2.0),
    ],
)
def test_get_peft_lora_scale(tmp_path, config, expected):
    adapter_file = write_adapter(tmp_path / "adapter", **config)
    assert get_peft_lora_scale(adapter_file) == pytest.approx(expected)
    assert get_peft_lora_scale(adapter_file.parent) == pytest.approx(expected)


@pytest.mark.parametrize(
    "config",
    [
        {"r": 0, "lora_alpha": 16},
        {"lora_alpha": 16},
        {"r": 8, "lora_alpha": 16, "rank_pattern": {"q_proj": 4}},
    ],
)
def test_get_peft_lora_scale_unknown(tmp_path, config):
    adapter_file = write_adapter(tmp_path / "adapter", **config)
    assert get_peft_lora_scale(adapter_file) is None


def test_get_peft_lora_scale_missing_or_broken_config(tmp_path):
    assert get_peft_lora_scale(tmp_path / "lora.safetensors") is None
    (tmp_path / "adapter_config.json").write_text("{not json")
    assert get_peft_lora_scale(tmp_path / "lora.safetensors") is None


class FakeAdapterConfig:
    def __init__(self):
        self.added = []

    def add(self, adapter, alpha):
        self.added.append((adapter, alpha))


@pytest.mark.parametrize(
    ("config", "expect_warning"),
    [
        ({"r": 8, "lora_alpha": 32}, True),
        ({"r": 8, "lora_alpha": 8}, False),
    ],
)
def test_genai_adapter_config_warns_on_peft_scale(tmp_path, monkeypatch, caplog, config, expect_warning):
    from whowhatbench import model_loaders

    fake_genai = SimpleNamespace(AdapterConfig=FakeAdapterConfig, Adapter=lambda path: path)
    monkeypatch.setitem(sys.modules, "openvino_genai", fake_genai)
    adapter_file = str(write_adapter(tmp_path / "adapter", **config))

    with caplog.at_level(logging.WARNING, logger="whowhatbench.model_loaders"):
        adapter_config = model_loaders._create_genai_adapter_config([adapter_file], [1.0])

    assert adapter_config.added == [(adapter_file, 1.0)]
    assert ("lora_alpha/r" in caplog.text) == expect_warning

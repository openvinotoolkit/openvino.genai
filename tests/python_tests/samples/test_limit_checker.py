# Copyright (C) 2027 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
LIMIT_CHECKER = REPO_ROOT / "samples/python/text_generation/limit_checker.py"

# The functions under test don't use these packages, so the tests replace them with mocks.
MODEL_DEPENDENCIES = (
    "huggingface_hub.utils",
    "openvino",
    "openvino.properties",
    "openvino.properties.hint",
    "openvino_genai",
    "openvino_tokenizers",
    "optimum.intel.openvino",
    "psutil",
    "requests.exceptions",
    "tqdm",
    "transformers",
)


def open_with_cp1252_locale(file, mode="r", encoding=None, **kwargs):
    """open() on a system where the default encoding is cp1252, as on many Windows systems."""
    if encoding is None and "b" not in mode:
        encoding = "cp1252"
    return open(file, mode, encoding=encoding, **kwargs)


@pytest.fixture
def limit_checker(monkeypatch):
    for name in MODEL_DEPENDENCIES:
        monkeypatch.setitem(sys.modules, name, MagicMock())
    spec = importlib.util.spec_from_file_location("limit_checker", LIMIT_CHECKER)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    module.open = open_with_cp1252_locale
    return module


@pytest.mark.llm
@pytest.mark.samples
def test_limit_checker_reads_prompts_file_as_utf8(limit_checker, monkeypatch):
    monkeypatch.chdir(REPO_ROOT)  # the sample looks for tests/python_tests/data in the working directory
    prompts = limit_checker.load_prompts_dataset("long_prompts.txt")["prompts"]
    expected = (REPO_ROOT / "tests/python_tests/data/long_prompts.txt").read_text(encoding="utf-8")
    assert "".join(prompts) == expected


@pytest.mark.llm
@pytest.mark.samples
def test_limit_checker_reads_jsonl_dataset_as_utf8(limit_checker, tmp_path):
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text('{"prompt": "café"}\n', encoding="utf-8")
    assert limit_checker.load_samsum_dataset(str(dataset))["prompts"] == ["café"]

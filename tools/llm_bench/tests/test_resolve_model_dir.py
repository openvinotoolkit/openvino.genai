# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import json
import sys
from pathlib import Path

LLM_BENCH_ROOT = Path(__file__).resolve().parents[1]
if str(LLM_BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(LLM_BENCH_ROOT))

from llm_bench_utils.model_utils import resolve_model_dir  # noqa: E402


def test_xml_path_resolves_to_the_directory_that_holds_it(tmp_path):
    model_dir = tmp_path / "models" / "llama-2-7b-chat"
    model_dir.mkdir(parents=True)
    (model_dir / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    xml_path = model_dir / "openvino_model.xml"
    xml_path.write_text("<net/>", encoding="utf-8")

    resolved = resolve_model_dir(xml_path)

    assert resolved == model_dir
    assert (resolved / "config.json").is_file()


def test_shallow_xml_path_does_not_raise(tmp_path):
    model_dir = tmp_path / "tiny"
    model_dir.mkdir()
    xml_path = model_dir / "openvino_model.xml"
    xml_path.write_text("<net/>", encoding="utf-8")

    assert resolve_model_dir(xml_path) == model_dir


def test_relative_xml_path_with_one_directory_does_not_raise(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model_dir = Path("tiny")
    model_dir.mkdir()
    xml_path = model_dir / "openvino_model.xml"
    xml_path.write_text("<net/>", encoding="utf-8")

    assert resolve_model_dir(xml_path) == model_dir


def test_model_directory_is_unchanged(tmp_path):
    model_dir = tmp_path / "llama-2-7b-chat"
    model_dir.mkdir()

    assert resolve_model_dir(model_dir) == model_dir

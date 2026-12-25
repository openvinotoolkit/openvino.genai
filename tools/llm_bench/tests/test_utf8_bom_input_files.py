# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import sys
from pathlib import Path

import pytest

LLM_BENCH_ROOT = Path(__file__).resolve().parents[1]
if str(LLM_BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(LLM_BENCH_ROOT))

from llm_bench_utils.model_utils import get_config, get_param_from_file  # noqa: E402
from task.text_reranker import get_texts_from_file  # noqa: E402

# "utf-8-sig" writes a byte order mark (BOM), as Out-File -Encoding utf8 does in Windows PowerShell 5.1
ENCODINGS = ("utf-8", "utf-8-sig")


@pytest.mark.parametrize("encoding", ENCODINGS)
def test_prompt_file(tmp_path, encoding):
    prompt_file = tmp_path / "prompts.jsonl"
    prompt_file.write_text('{"prompt": "é"}\n{"prompt": "b"}\n', encoding=encoding)

    prompts, _, _ = get_param_from_file({"prompt_file": [str(prompt_file)]}, "prompt")

    assert prompts == [{"prompt": "é"}, {"prompt": "b"}]


@pytest.mark.parametrize("encoding", ENCODINGS)
def test_load_config(tmp_path, encoding):
    config_file = tmp_path / "config.json"
    config_file.write_text('{"CACHE_DIR": "é"}', encoding=encoding)

    assert get_config(str(config_file)) == {"CACHE_DIR": "é"}


@pytest.mark.parametrize("encoding", ENCODINGS)
def test_rerank_texts_file(tmp_path, encoding):
    texts_file = tmp_path / "texts.jsonl"
    texts_file.write_text('{"text": "é"}\n{"text": "b"}\n', encoding=encoding)

    texts = get_texts_from_file({"rerank_texts": None, "rerank_texts_file": [str(texts_file)]})

    assert texts == ["é", "b"]

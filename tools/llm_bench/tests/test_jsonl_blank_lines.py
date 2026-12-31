# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import sys
from pathlib import Path

import pytest

LLM_BENCH_ROOT = Path(__file__).resolve().parents[1]
if str(LLM_BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(LLM_BENCH_ROOT))

from llm_bench_utils.model_utils import get_param_from_file  # noqa: E402
from task.text_reranker import get_texts_from_file  # noqa: E402


@pytest.mark.parametrize("blank", ["\n", "  \t\n"])
def test_prompt_file_skips_blank_lines(tmp_path, blank):
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"
    first.write_text(f'{{"prompt": "a"}}\n{blank}{{"prompt": "b"}}\n{blank}', encoding="utf-8")
    second.write_text(f'{blank}{{"prompt": "c"}}\n', encoding="utf-8")

    prompts, is_json_data, sources = get_param_from_file({"prompt_file": [str(first), str(second)]}, "prompt")

    assert prompts == [{"prompt": "a"}, {"prompt": "b"}, {"prompt": "c"}]
    assert is_json_data is True
    assert sources == [str(first), str(first), str(second)]


@pytest.mark.parametrize("blank", ["\n", "  \t\n"])
def test_rerank_texts_file_skips_blank_lines(tmp_path, blank):
    texts_file = tmp_path / "texts.jsonl"
    texts_file.write_text(f'{{"text": "a"}}\n{blank}{{"text": "b"}}\n{blank}', encoding="utf-8")

    texts = get_texts_from_file({"rerank_texts": None, "rerank_texts_file": [str(texts_file)]})

    assert texts == ["a", "b"]

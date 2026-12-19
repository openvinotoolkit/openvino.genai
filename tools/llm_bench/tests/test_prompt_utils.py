# SPDX-License-Identifier: Apache-2.0

import json
import sys
from pathlib import Path

import pytest

LLM_BENCH_ROOT = Path(__file__).resolve().parents[1]
if str(LLM_BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(LLM_BENCH_ROOT))

from llm_bench_utils.prompt_utils import get_text_embed_prompt, get_vlm_prompt  # noqa: E402


@pytest.mark.parametrize("parser", [get_text_embed_prompt, get_vlm_prompt])
@pytest.mark.parametrize("key, first, second", [("media", "cat.png", "dog.png"), ("video", "one.mp4", "two.mp4")])
@pytest.mark.parametrize("as_list", [False, True])
def test_jsonl_paths_relative_to_each_prompt_file(tmp_path, parser, key, first, second, as_list):
    files = []
    expected = []
    for folder in ("left", "right"):
        directory = tmp_path / folder
        directory.mkdir()
        source = directory / "inputs.jsonl"
        value = [first, second] if as_list else first
        source.write_text(json.dumps({"prompt": "Describe", key: value}) + "\n", encoding="utf-8")
        files.append(str(source))
        paths = [str(directory / first), str(directory / second)]
        expected.append(paths if as_list else paths[0])

    rows = parser({"prompt_file": files})

    assert [row[key] for row in rows] == expected

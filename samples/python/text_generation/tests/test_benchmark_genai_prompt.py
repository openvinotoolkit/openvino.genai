# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
import sys
from pathlib import Path

SAMPLE = Path(__file__).resolve().parents[1] / "benchmark_genai.py"


def _fake_openvino(directory: Path) -> None:
    genai = directory / "openvino_genai"
    genai.mkdir(parents=True)
    (genai / "__init__.py").write_text(
        "class LLMPipeline:\n"
        "    def __init__(self, *args, **kwargs):\n"
        "        raise RuntimeError('pipeline should not be constructed')\n"
        "class GenerationConfig:\n"
        "    pass\n"
        "class SchedulerConfig:\n"
        "    pass\n"
        "__version__ = 'test'\n",
        encoding="utf-8",
    )
    ov = directory / "openvino"
    ov.mkdir()
    (ov / "__init__.py").write_text("def get_version():\n    return 'test'\n", encoding="utf-8")


def _run(tmp_path, *args):
    fake = tmp_path / "fakepkgs"
    _fake_openvino(fake)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(fake) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, str(SAMPLE), "-m", "unused-model", *args],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def test_empty_prompt_is_rejected_before_the_pipeline_is_built(tmp_path):
    result = _run(tmp_path, "-p", "")
    assert result.returncode != 0
    assert "Prompt is empty!" in result.stderr
    assert "pipeline should not be constructed" not in result.stderr
    assert "pipeline should not be constructed" not in result.stdout


def test_empty_prompt_file_is_rejected(tmp_path):
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("", encoding="utf-8")
    result = _run(tmp_path, "-F", str(prompt_file))
    assert result.returncode != 0
    assert "Prompt is empty!" in result.stderr
    assert "pipeline should not be constructed" not in result.stderr

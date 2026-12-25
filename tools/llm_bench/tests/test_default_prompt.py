# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import sys
from pathlib import Path
from types import SimpleNamespace

LLM_BENCH_ROOT = Path(__file__).resolve().parents[1]
if str(LLM_BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(LLM_BENCH_ROOT))

from llm_bench_utils.config_class import UseCaseTextToSpeech  # noqa: E402
from llm_bench_utils.model_utils import get_param_from_file  # noqa: E402


def test_text_to_speech_uses_default_prompt():
    args = {
        "prompt": None,
        "prompt_file": None,
        "use_case": SimpleNamespace(task=UseCaseTextToSpeech.task),
    }
    prompts, is_json_data, _ = get_param_from_file(args, "prompt")
    assert prompts == ["What is OpenVINO?"]
    assert is_json_data is False

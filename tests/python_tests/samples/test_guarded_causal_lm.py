# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import pytest
import sys

from conftest import SAMPLES_PY_DIR, SAMPLES_CPP_DIR
from test_utils import run_sample


class TestGuardedCausalLM:
    @pytest.mark.llm
    @pytest.mark.samples
    @pytest.mark.parametrize(
        "convert_model, convert_draft_model, prompt",
        [pytest.param("Qwen2-0.5B-Instruct", "tiny-random-llama-guard", "Why is the sky blue?")],
        indirect=["convert_model", "convert_draft_model"],
    )
    def test_sample_guarded_causal_lm(self, convert_model, convert_draft_model, prompt):
        cpp_command = [SAMPLES_CPP_DIR / "guarded_causal_lm", convert_model, convert_draft_model, prompt]
        cpp_result = run_sample(cpp_command)

        py_script = SAMPLES_PY_DIR / "text_generation/guarded_causal_lm.py"
        py_command = [sys.executable, py_script, convert_model, convert_draft_model, prompt]
        py_result = run_sample(py_command)

        assert py_result.stdout == cpp_result.stdout, "Python and C++ results should match"
        # A random guard cannot answer in its output format, so the guarded generation fails closed.
        assert "label='Unparsable'" in py_result.stdout

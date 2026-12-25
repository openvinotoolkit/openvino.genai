# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import os
import pytest
import sys

from optimum.intel.utils.import_utils import is_transformers_version
from conftest import SAMPLES_PY_DIR, SAMPLES_CPP_DIR
from test_utils import run_sample


def _run_spec_case(convert_model, convert_draft_model, sample_args, env, compare_with_greedy=True):
    # Test CPP sample
    cpp_sample = SAMPLES_CPP_DIR / "speculative_decoding_lm"
    cpp_command = [cpp_sample, convert_model, convert_draft_model, sample_args]
    cpp_result = run_sample(cpp_command, env=env)

    # Test Python sample
    py_script = SAMPLES_PY_DIR / "text_generation/speculative_decoding_lm.py"
    py_command = [sys.executable, py_script, convert_model, convert_draft_model, sample_args]
    py_result = run_sample(py_command, env=env)

    # Compare results, the samples print perf metrics after the generated text
    cpp_text = cpp_result.stdout.split("MAIN MODEL")[0].strip()
    py_text = py_result.stdout.split("MAIN MODEL")[0].strip()
    assert cpp_text == py_text, "Python and CPP results should match"

    if not compare_with_greedy:
        return
    cpp_sample_ref = SAMPLES_CPP_DIR / "greedy_causal_lm"
    cpp_command_ref = [cpp_sample_ref, convert_model, sample_args]
    cpp_result_ref = run_sample(cpp_command_ref, env=env)
    assert cpp_result_ref.stdout.strip() in cpp_result.stdout.strip(), (
        "Greedy and speculative decoding results should match"
    )


speculative_decoding_models = []
if is_transformers_version("<", "5.0"):
    # error: "Tokenizers for draft and main models are different" with optimum-intel 423b423 and transformers>=5.0, CVS-185605
    speculative_decoding_models = [
        pytest.param(
            "SmolLM2-135M-GGUF",
            "SmolLM2-135M",
            "Alan Turing was a",
            marks=pytest.mark.skipif(sys.platform == "win32", reason="CVS-173467"),
        ),
    ]
else:
    speculative_decoding_models = [
        pytest.param("SmolLM2-360M", "SmolLM2-135M", "Alan Turing was a"),
    ]


class TestSpeculativeDecodingLM:
    @pytest.mark.llm
    @pytest.mark.samples
    @pytest.mark.transformers_dependent
    @pytest.mark.parametrize(
        "convert_model, convert_draft_model, sample_args",
        speculative_decoding_models,
        indirect=["convert_model", "convert_draft_model"],
    )
    def test_sample_speculative_decoding_lm(self, convert_model, convert_draft_model, sample_args):
        if sys.platform == 'darwin':
            pytest.xfail("Ticket 173586")
        env = os.environ.copy()
        env["OPENVINO_LOG_LEVEL"] = "0"
        _run_spec_case(convert_model, convert_draft_model, sample_args, env)

class TestEagle3SpeculativeDecodingLM:
    @pytest.mark.eagle3_decoding
    @pytest.mark.parametrize(
        "convert_model, convert_draft_model, sample_args",
        [
            pytest.param(
                "Qwen3-1.7B",
                "qwen3_1.7b_eagle3",
                """Code:
def add(a, b):
    return a + b

Question: Can you please add 2 and 3
A:""",
            ),
        ],
        indirect=["convert_model", "convert_draft_model"],
    )
    def test_eagle3_speculative_decoding_lm(self, convert_model, convert_draft_model, sample_args):
        if sys.platform == "darwin":
            pytest.xfail(
                "Ticket 173586"
            )  # Update mac.yml to run the test separately similar to linux.yml after resolution
        env = os.environ.copy()
        env["OPENVINO_LOG_LEVEL"] = "0"
        # greedy_causal_lm and speculative_decoding_lm can diverge for any prompt: small platform/kernel-level
        # logit differences near top-1/top-2 boundaries may flip a token. On Windows it happens since openvino#40787.
        _run_spec_case(
            convert_model, convert_draft_model, sample_args, env, compare_with_greedy=sys.platform != "win32"
        )

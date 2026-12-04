# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import os
import pytest
import sys

from conftest import logger, MODELS, SAMPLES_PY_DIR, SAMPLES_CPP_DIR, SAMPLES_C_DIR, SAMPLES_JS_DIR
from test_utils import run_sample
from utils.les_predictor import write_les_predictor
from optimum.intel.utils.import_utils import is_transformers_version


GREEDY_MODEL_LIST = []
if is_transformers_version("<", "5.0"):
    GREEDY_MODEL_LIST = [
        # fails with optimum-intel 423b423 and transformers>=5.0, CVS-185559
        pytest.param("phi-1_5", "Alan Turing was a"),
        # accuracy drop with llama architecture with optimum-intel 423b423 and transformers>=5.0, CVS-185791
        pytest.param("TinyLlama-1.1B-Chat-v1.0", "Alan Turing was a"),
    ]
else:
    GREEDY_MODEL_LIST = [
        pytest.param("SmolLM-135M", "return 0"),
        pytest.param(
            "SmolLM2-135M-GGUF", "return 0", marks=pytest.mark.skipif(sys.platform == "win32", reason="CVS-173467")
        ),
        pytest.param("Qwen2-0.5B-Instruct", "69"),
        pytest.param(
            "Qwen2-0.5B-Instruct-GGUF", "69", marks=pytest.mark.skipif(sys.platform == "win32", reason="CVS-173467")
        ),
    ]


class TestGreedyCausalLM:
    @pytest.mark.llm
    @pytest.mark.samples
    @pytest.mark.transformers_dependent
    @pytest.mark.parametrize(
        "convert_model, sample_args",
        GREEDY_MODEL_LIST,
        indirect=["convert_model"],
    )
    def test_sample_greedy_causal_lm(self, request, convert_model, sample_args, download_reference_model):
        if sys.platform == 'darwin':
            pytest.xfail("Ticket 173586")
        prompt = sample_args

        # C++ test
        cpp_sample = SAMPLES_CPP_DIR / 'greedy_causal_lm'
        cpp_command = [cpp_sample, convert_model, prompt]
        cpp_result = run_sample(cpp_command)
        cpp_predictions = cpp_result.stdout

        # Python test
        py_script = SAMPLES_PY_DIR / "text_generation/greedy_causal_lm.py"
        py_command = [sys.executable, py_script, convert_model, prompt]
        py_result = run_sample(py_command)
        py_predictions = py_result.stdout

        # Test C sample
        c_sample = SAMPLES_C_DIR / "greedy_causal_lm_c"
        c_command =[c_sample, convert_model, prompt]
        c_result = run_sample(c_command)

        # Test JS sample
        js_sample = SAMPLES_JS_DIR / "text_generation/greedy_causal_lm.js"
        js_command =['node', js_sample, convert_model, prompt]
        js_result = run_sample(js_command)

        # Compare results
        assert py_result.stdout == cpp_result.stdout, f"Results should match"
        assert cpp_result.stdout == c_result.stdout, f"Results should match"
        assert c_result.stdout == js_result.stdout, f"Results should match"

        model_name = request.node.callspec.params['convert_model']
        model = MODELS[model_name]

        # some GGUF models return different result than transformers
        if model.get("gguf_filename", None):
            return

        import transformers

        reference_path = download_reference_model(model["name"])
        tokenizer = transformers.AutoTokenizer.from_pretrained(reference_path, local_files_only=True)

        if tokenizer.chat_template:
            prompt = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False, add_generation_prompt=True)
        tokenized = tokenizer(prompt, return_tensors='pt', add_special_tokens=False)

        for output in transformers.AutoModelForCausalLM.from_pretrained(reference_path, local_files_only=True).generate(
            **tokenized, max_length=100, do_sample=False
        ):
            ref = tokenizer.decode(output[tokenized["input_ids"].numel() :], skip_special_tokens=True)
            logger.info(f'Checking for "{ref=}"')

            idx = cpp_predictions.find(ref)
            assert -1 != idx, f'Missing "{ref=}" from predictions'
            cpp_predictions = cpp_predictions[:idx] + cpp_predictions[idx + len(ref):]

    @pytest.mark.llm
    @pytest.mark.samples
    @pytest.mark.parametrize("convert_model", ["tiny-random-qwen2"], indirect=True)
    def test_sample_les_greedy_causal_lm(self, convert_model, tmp_path):
        # LES is supported only on GPU. The samples take the device as a hidden last argument for this test: CPU reads
        # the predictor and ignores it with a warning, so the LES samples generate the same text as greedy_causal_lm.
        # The predictor does not need to match the model then.
        predictor = write_les_predictor(tmp_path / "les_predictor.safetensors")
        prompt = "Why is the Sun yellow?"
        env = {**os.environ, "OPENVINO_LOG_LEVEL": "1"}  # shows the warning

        cpp_sample = SAMPLES_CPP_DIR / "les_greedy_causal_lm"
        cpp_result = run_sample([cpp_sample, convert_model, predictor, prompt, "50", "CPU"], env=env)
        py_script = SAMPLES_PY_DIR / "text_generation/les_greedy_causal_lm.py"
        py_result = run_sample([sys.executable, py_script, convert_model, predictor, prompt, "CPU"], env=env)
        ref_result = run_sample([SAMPLES_CPP_DIR / "greedy_causal_lm", convert_model, prompt])

        # the LES samples print the text, then a line with the performance metrics
        def text(stdout):
            warning = "[WARNING] LES predictor: device CPU does not support"
            assert warning in stdout, "The sample should pass the predictor to the pipeline"
            lines = [line for line in stdout.splitlines(keepends=True) if not line.startswith(warning)]
            return "".join(lines).rsplit("\nTTFT ", 1)[0]

        assert text(cpp_result.stdout) == ref_result.stdout, "Results should match"
        assert text(py_result.stdout) == ref_result.stdout, "Results should match"

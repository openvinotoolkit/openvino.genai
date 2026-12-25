# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import os
import pytest
import subprocess  # nosec B404
import sys

from conftest import SAMPLES_PY_DIR, SAMPLES_CPP_DIR
from test_utils import run_sample

class TestBenchmarkVLM:
    @pytest.mark.vlm
    @pytest.mark.samples
    @pytest.mark.parametrize(
        "convert_model, download_test_content",
        [
            pytest.param("tiny-random-phi3-vision", "images/image.png"),
        ],
        indirect=["convert_model", "download_test_content"],
    )
    def test_sample_benchmark_vlm(self, convert_model, download_test_content):
        num_iter = "3"
        # Run C++ benchmark sample
        benchmark_sample = SAMPLES_CPP_DIR / 'benchmark_vlm'
        benchmark_cpp_command = [benchmark_sample, "-m" , convert_model, "-i", download_test_content, "-n", num_iter]
        run_sample(benchmark_cpp_command)
        
        # Run Python benchmark sample
        benchmark_script = SAMPLES_PY_DIR / 'visual_language_chat/benchmark_vlm.py'
        benchmark_py_command = [sys.executable, benchmark_script, "-m" , convert_model, "-i", download_test_content, "-n", num_iter]
        run_sample(benchmark_py_command)

    @pytest.mark.vlm
    @pytest.mark.samples
    @pytest.mark.parametrize(
        "convert_model, download_test_content",
        [
            pytest.param("tiny-random-minicpmv-2_6", "images/image.png"),
        ],
        indirect=["convert_model", "download_test_content"],
    )
    def test_sample_benchmark_vlm_with_resize(self, convert_model, download_test_content):
        num_iter = "1"
        image_height = "224"
        image_width = "224"

        # Run C++ benchmark sample with image resizing
        benchmark_sample = SAMPLES_CPP_DIR / "benchmark_vlm"
        benchmark_cpp_command = [
            benchmark_sample,
            "-m",
            convert_model,
            "-i",
            download_test_content,
            "-n",
            num_iter,
            "-H",
            image_height,
            "-N",
            "0",
            "-W",
            image_width,
        ]
        run_sample(benchmark_cpp_command)

        # Run Python benchmark sample with image resizing
        benchmark_script = SAMPLES_PY_DIR / "visual_language_chat/benchmark_vlm.py"
        benchmark_py_command = [
            sys.executable,
            benchmark_script,
            "-m",
            convert_model,
            "-i",
            download_test_content,
            "-n",
            num_iter,
            "--image_height",
            image_height,
            "-N",
            "0",
            "--image_width",
            image_width,
        ]
        run_sample(benchmark_py_command)

    @pytest.mark.vlm
    @pytest.mark.samples
    @pytest.mark.parametrize("language", ["python", "cpp"])
    @pytest.mark.parametrize(
        "args, error, cpp_error",
        [
            (["--num_iter", "0"], "--num_iter: must be positive", None),
            (["--num_iter", "-1"], "--num_iter: must be positive", "failed to parse"),
            (["--num_warmup", "-1"], "--num_warmup: must be non-negative", "failed to parse"),
            (["--max_new_tokens", "0"], "--max_new_tokens: must be positive", None),
            (["--max_new_tokens", "-1"], "--max_new_tokens: must be positive", "failed to parse"),
            (["--num_assistant_tokens", "-1"], "--num_assistant_tokens: must be non-negative", "failed to parse"),
            (["--image_height", "0", "--image_width", "224"], "--image_height: must be positive", None),
            (["--image_height", "-1", "--image_width", "224"], "--image_height: must be positive", None),
            (["--image_height", "224", "--image_width", "0"], "--image_width: must be positive", None),
            (["--image_height", "224", "--image_width", "-1"], "--image_width: must be positive", None),
            (["--image_height", "0", "--image_width", "0"], "--image_height: must be positive", None),
            (["--image_height", "224"], "image_height and image_width must be provided together", None),
            (["--image_width", "224"], "image_height and image_width must be provided together", None),
            (["--pruning_ratio", "101"], "pruning_ratio must be between 0 and 100", None),
        ],
    )
    def test_sample_benchmark_vlm_invalid_cli(self, language, args, error, cpp_error):
        if language == "python":
            command = [sys.executable, SAMPLES_PY_DIR / "visual_language_chat/benchmark_vlm.py"]
        else:
            command = [SAMPLES_CPP_DIR / "benchmark_vlm"]

        with pytest.raises(subprocess.CalledProcessError) as exc_info:
            run_sample([*command, "-m", "unused_model", *args])

        if language == "python":
            assert exc_info.value.returncode == 2
        expected_error = (cpp_error or error) if language == "cpp" else error
        assert expected_error in exc_info.value.output

    @pytest.mark.vlm
    @pytest.mark.samples
    @pytest.mark.eagle3_decoding
    @pytest.mark.parametrize(
        "convert_model, convert_draft_model, download_test_content",
        [
            pytest.param("tiny-random-qwen3-vl-layer10", "tiny-random-qwen3-vl-eagle3", "images/image.png"),
        ],
        indirect=["convert_model", "convert_draft_model", "download_test_content"],
    )
    def test_benchmark_eagle3_vlm(self, convert_model, convert_draft_model, download_test_content):
        num_iter = "3"
        num_assistant_tokens = "5"

        benchmark_sample = SAMPLES_CPP_DIR / "benchmark_vlm"
        benchmark_cpp_command = [
            benchmark_sample,
            "-m",
            convert_model,
            "-D",
            convert_draft_model,
            "-a",
            num_assistant_tokens,
            "-i",
            download_test_content,
            "-n",
            num_iter,
        ]
        run_sample(benchmark_cpp_command)

        benchmark_script = SAMPLES_PY_DIR / "visual_language_chat/benchmark_vlm.py"
        benchmark_py_command = [
            sys.executable,
            benchmark_script,
            "-m",
            convert_model,
            "-D",
            convert_draft_model,
            "-a",
            num_assistant_tokens,
            "-i",
            download_test_content,
            "-n",
            num_iter,
        ]
        run_sample(benchmark_py_command)

# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import os
import sys
from setuptools import find_packages, setup

with open("requirements.txt") as f:
    required = [line.strip() for line in f.read().splitlines() if line.strip() and not line.lstrip().startswith("#")]


is_installing_editable = "develop" in sys.argv
is_building_release = not is_installing_editable and "--release" in sys.argv


def set_version(base_version: str):
    version_value = base_version
    if not is_building_release:
        if is_installing_editable:
            return version_value + ".dev0+editable"
        import subprocess  # nosec

        dev_version_id = "unknown_version"
        try:
            repo_root = os.path.dirname(os.path.realpath(__file__))
            dev_version_id = (
                subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=repo_root)  # nosec
                .strip()
                .decode()
            )
        except subprocess.CalledProcessError:
            pass
        return version_value + f".dev0+{dev_version_id}"

    return version_value


setup(
    name="whowhatbench",
    version=set_version("1.0.0"),
    url="https://github.com/openvinotoolkit/openvino.genai.git",
    author="Intel",
    author_email="andrey.anufriev@intel.com",
    description="Short test for LLMs",
    packages=find_packages(),
    install_requires=required,
    entry_points={"console_scripts": ["wwb=whowhatbench.wwb:main"]},
    package_data={"whowhatbench": ["prompts/*.yaml", "prompts/*.json", "prompts/*.jsonl"]},
    extras_require={
        "funasr": ["funasr==1.4.29"],
        "minicpm-o-2_6": [
            "torch==2.13.0",
            "torchvision==0.28.0",
            "torchaudio==2.11.0",
            "transformers>=4.50,<=4.51.3",
            "optimum-intel==1.27.0",
        ],
        "llm-test-openvino": [
            "torchaudio==2.11.0",
            "transformers[sentencepiece]==5.0.0",
            "sentence_transformers==5.3.0",
            "huggingface-hub==1.22.0",
            "tqdm==4.70.1",
            "optimum-intel[nncf,tests]==2.0.0",
        ],
        "kokoro": [
            "spacy==3.8.18",
            "kokoro==0.9.4",
            "transformers==4.57.6",
            "optimum-intel[nncf] @ https://github.com/huggingface/optimum-intel/archive/a8c4734741e766ef95d7f1a7d1e29a1d4ba2ab8f.tar.gz",
        ],
        # llama.cpp reference oracle for the opt-in GGUF accuracy tests (test_cli_text_gguf.py,
        # WWB_GGUF_TESTS=1). Extra, not install_requires: builds llama.cpp from source.
        "gguf": [
            "llama-cpp-python>=0.3.0",
        ],
        # Install qwen-asr itself with `pip install --no-deps qwen-asr==0.0.6`: it also requires gradio and other packages
        # that only its CLI demos use, and gradio conflicts with the pinned pillow (CVS-198293).
        "qwen3_forced_aligner": [
            "transformers==4.57.6",
            "accelerate==1.12.0",
            "nagisa==0.2.11",
            "soynlp==0.0.493",
            "optimum-intel[nncf] @ https://github.com/huggingface/optimum-intel/archive/d304fb56602d878547c3d416e875c02cfd5e5479.tar.gz",
        ],
        "qwen3_tts": [
            "qwen-tts",
            "transformers==4.57.3",
            "torch==2.11.0",
            "torchaudio==2.11.0",
            "optimum-intel[nncf] @ https://github.com/huggingface/optimum-intel/archive/c46fb912366bc9d25b8395621d885a457369228d.tar.gz",
        ],
    },
)

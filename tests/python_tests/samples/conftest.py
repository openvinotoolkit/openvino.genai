# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import subprocess  # nosec B404
import os
import json
import pytest
import shutil
import logging
import uuid
import requests
from importlib import metadata
from pathlib import Path
from typing import Any, Dict, Optional

from utils.network import retry_request
from utils.export import export_command
from utils.constants import (
    get_ov_cache_dir,
    get_ov_cache_downloaded_models_dir,
    get_ov_cache_converted_models_dir,
)
from utils.atomic_download import AtomicDownloadManager


# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Dictionary containing model configurations.
# Each key is a model identifier, and the value is a dictionary with:
# - "name": the model's name or path
# - "convert_args": a list of arguments for the conversion command
MODELS: Dict[str, Dict[str, Any]] = {
    "TinyLlama-1.1B-Chat-v1.0": {
        "name": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "convert_args": ["--weight-format", "fp16"],
    },
    "SmolLM-135M": {"name": "HuggingFaceTB/SmolLM-135M", "convert_args": ["--trust-remote-code"]},
    "SmolLM2-135M": {"name": "HuggingFaceTB/SmolLM2-135M", "convert_args": ["--trust-remote-code"]},
    "SmolLM2-135M-GGUF": {
        "name": "prithivMLmods/SmolLM2-135M-GGUF",
        "gguf_filename": "SmolLM2-135M.F16.gguf",
        "convert_args": ["--trust-remote-code"],
    },
    "SmolLM2-360M": {"name": "HuggingFaceTB/SmolLM2-360M", "convert_args": ["--trust-remote-code"]},
    "WhisperTiny": {"name": "openai/whisper-tiny", "convert_args": ["--trust-remote-code", "--weight-format", "fp16"]},
    "tiny-random-sense-voice-small": {
        "name": "optimum-intel-internal-testing/tiny-random-sense-voice-small",
        "convert_args": ["--trust-remote-code"],
    },
    "Qwen2.5-0.5B-Instruct": {"name": "Qwen/Qwen2.5-0.5B-Instruct", "convert_args": ["--trust-remote-code"]},
    "Qwen2.5-0.5B-Instruct-GGUF": {
        "name": "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        "gguf_filename": "qwen2.5-0.5b-instruct-q4_0.gguf",
        "convert_args": ["--trust-remote-code"],
    },
    "Qwen2-0.5B-Instruct": {"name": "Qwen/Qwen2-0.5B-Instruct", "convert_args": ["--trust-remote-code"]},
    "tiny-random-llama-guard": {
        "name": "p-wysoki1/tiny-random-llama-guard",
        "convert_args": ["--task", "text-generation-with-past"],
    },
    "Qwen2-0.5B-Instruct-GGUF": {
        "name": "Qwen/Qwen2-0.5B-Instruct-GGUF",
        "gguf_filename": "qwen2-0_5b-instruct-q4_0.gguf",
        "convert_args": ["--trust-remote-code"],
    },
    "phi-1_5": {"name": "microsoft/phi-1_5", "convert_args": ["--trust-remote-code", "--weight-format", "fp16"]},
    "TinyStories-1M": {"name": "roneneldan/TinyStories-1M", "convert_args": ["--trust-remote-code"]},
    "dreamlike-anime-1.0": {
        "name": "dreamlike-art/dreamlike-anime-1.0",
        "convert_args": ["--trust-remote-code", "--weight-format", "fp16", "--task", "stable-diffusion"],
    },
    "LCM_Dreamshaper_v7-int8-ov": {"name": "OpenVINO/LCM_Dreamshaper_v7-int8-ov", "convert_args": []},
    "llava-1.5-7b-hf": {
        "name": "llava-hf/llava-1.5-7b-hf",
        "convert_args": ["--trust-remote-code", "--weight-format", "fp16"],
    },
    "llava-v1.6-mistral-7b-hf": {
        "name": "llava-hf/llava-v1.6-mistral-7b-hf",
        "convert_args": ["--trust-remote-code", "--weight-format", "fp16"],
    },
    "tiny-random-minicpmv-2_6": {
        "name": "optimum-intel-internal-testing/tiny-random-minicpmv-2_6",
        "convert_args": ["--trust-remote-code", "--task", "image-text-to-text"],
    },
    "tiny-random-phi3-vision": {
        "name": "optimum-intel-internal-testing/tiny-random-phi3-vision",
        "convert_args": ["--trust-remote-code", "--task", "image-text-to-text"],
    },
    "tiny-random-molmo2": {
        # Exported by genai-cli (optimum_cli_convert dispatches natively converted models to it).
        "name": "optimum-intel-internal-testing/tiny-random-molmo2",
        "convert_args": ["--trust-remote-code"],
    },
    "tiny-random-minicpm-v-4": {
        # Exported by genai-cli (optimum_cli_convert dispatches natively converted models to it).
        "name": "optimum-intel-internal-testing/tiny-random-minicpm-v-4",
        "convert_args": ["--trust-remote-code"],
    },
    "InternVL2-1B": {
        "name": "OpenGVLab/InternVL2-1B",
        "convert_args": ["--trust-remote-code", "--weight-format", "fp16"],
    },
    "Qwen2-VL-2B-Instruct": {
        "name": "Qwen/Qwen2-VL-2B-Instruct",
        "convert_args": ["--trust-remote-code", "--weight-format", "fp16"],
    },
    "tiny-dummy-qwen2": {"name": "fxmarty/tiny-dummy-qwen2", "convert_args": ["--trust-remote-code"]},
    "tiny-random-qwen2": {
        "name": "fxmarty/tiny-dummy-qwen2",
        "convert_args": ["--task", "text-generation-with-past", "--weight-format", "fp16"],
    },
    "tiny-random-qwen2-int8": {
        "name": "fxmarty/tiny-dummy-qwen2",
        "convert_args": ["--task", "text-generation-with-past", "--weight-format", "int8"],
    },
    "tiny-random-latent-consistency": {
        "name": "optimum-intel-internal-testing/tiny-random-latent-consistency",
        "convert_args": ["--trust-remote-code", "--weight-format", "fp16"],
    },
    "tiny-random-latent-consistency-lora": {
        "name": "katuni4ka/tiny-random-latent-consistency-lora",
        "convert_args": [],
    },
    "tiny-random-llava": {
        "name": "optimum-intel-internal-testing/tiny-random-llava",
        "convert_args": ["--trust-remote-code", "--task", "image-text-to-text"],
    },
    "tiny-random-qwen2vl": {
        "name": "optimum-intel-internal-testing/tiny-random-qwen2vl",
        "convert_args": ["--trust-remote-code", "--task", "image-text-to-text"],
    },
    "bge-small-en-v1.5": {"name": "BAAI/bge-small-en-v1.5", "convert_args": ["--trust-remote-code"]},
    "ms-marco-TinyBERT-L2-v2": {
        "name": "cross-encoder/ms-marco-TinyBERT-L2-v2",
        "convert_args": ["--trust-remote-code", "--task", "text-classification"],
    },
    # A short key: on Windows, the path of openvino_vision_embeddings_merger_model.xml in the converted model
    # directory must not exceed MAX_PATH, otherwise the C++ sample doesn't find the file
    "tr-minicpm-ocr-jev": {
        "name": "optimum-intel-internal-testing/tiny-random-minicpm-ocr-jev",
        "convert_args": ["--task", "text-classification"],
    },
    "Qwen3-Embedding-0.6B": {
        "name": "Qwen/Qwen3-Embedding-0.6B",
        "convert_args": ["--trust-remote-code", "--task", "feature-extraction"],
    },
    "Qwen3-Reranker-0.6B": {"name": "Qwen/Qwen3-Reranker-0.6B", "convert_args": ["--trust-remote-code"]},
    "tiny-random-SpeechT5ForTextToSpeech": {
        "name": "hf-internal-testing/tiny-random-SpeechT5ForTextToSpeech",
        "convert_args": ["--model-kwargs", json.dumps({"vocoder": "fxmarty/speecht5-hifigan-tiny"})],
    },
    "tiny-random-qwen3-tts": {
        "name": "optimum-intel-internal-testing/tiny-random-qwen3-tts",
        "convert_args": ["--trust-remote-code"],
    },
    "tiny-random-qwen3-tts-customvoice": {
        "name": "optimum-intel-internal-testing/tiny-random-qwen3-tts-customvoice",
        "convert_args": ["--trust-remote-code"],
    },
    "tiny-random-qwen3-tts-voicedesign": {
        "name": "optimum-intel-internal-testing/tiny-random-qwen3-tts-voicedesign",
        "convert_args": ["--trust-remote-code"],
    },
    "Qwen3-1.7B": {
        "name": "Qwen/Qwen3-1.7B",
        "convert_args": ["--task", "text-generation-with-past", "--trust-remote-code"],
    },
    "qwen3_1.7b_eagle3": {
        "name": "AngelSlim/Qwen3-1.7B_eagle3",
        "convert_args": ["--task", "text-generation-with-past", "--trust-remote-code"],
    },
    "tiny-random-qwen3-layer10": {
        "name": "optimum-intel-internal-testing/tiny-random-qwen3-layer10",
        "convert_args": ["--task", "text-generation-with-past", "--trust-remote-code"],
    },
    "tiny-random-qwen3-eagle3": {
        "name": "optimum-intel-internal-testing/tiny-random-qwen3-eagle3",
        "convert_args": ["--task", "text-generation-with-past", "--trust-remote-code"],
    },
    "tiny-random-llava-next-video": {
        "name": "optimum-intel-internal-testing/tiny-random-llava-next-video",
        "convert_args": ["--trust-remote-code", "--task", "image-text-to-text"],
    },
    "tiny-random-ltx-video": {
        "name": "optimum-intel-internal-testing/tiny-random-ltx-video",
        "convert_args": ["--trust-remote-code"],
    },
    "tiny-random-ltx2": {
        "name": "optimum-intel-internal-testing/tiny-random-ltx2",
        "convert_args": ["--trust-remote-code"],
    },
    "tiny-random-ltx2.3": {
        "name": "optimum-intel-internal-testing/tiny-random-ltx2.3",
        "convert_args": ["--trust-remote-code"],
    },
    "tiny-random-flux": {
        "name": "optimum-intel-internal-testing/tiny-random-flux",
        "convert_args": ["--trust-remote-code", "--weight-format", "fp16"],
    },
    "stable-diffusion-3-tiny-random": {
        "name": "optimum-intel-internal-testing/stable-diffusion-3-tiny-random",
        "convert_args": ["--trust-remote-code", "--weight-format", "fp16"],
    },
    "tiny-random-qwen3-vl": {
        "name": "optimum-intel-internal-testing/tiny-random-qwen3-vl",
        "convert_args": ["--trust-remote-code", "--task", "image-text-to-text"],
    },
    "tiny-random-gemma4": {
        "name": "optimum-intel-internal-testing/tiny-random-gemma4",
        "convert_args": ["--trust-remote-code", "--task", "image-text-to-text"],
    },
    "tiny-random-gemma4-unified-it": {
        "name": "optimum-intel-internal-testing/tiny-random-gemma4-unified-it",
        "convert_args": ["--trust-remote-code", "--task", "image-text-to-text"],
    },
    "tiny-random-qwen3-omni": {
        "name": "optimum-intel-internal-testing/tiny-random-qwen3-omni",
        "convert_args": ["--trust-remote-code", "--task", "image-text-to-text"],
    },
    "tiny-random-lfm3-omni": {
        "name": "optimum-intel-internal-testing/tiny-random-lfm3-omni",
        "convert_args": ["--trust-remote-code", "--task", "image-text-to-text"],
    },
    "tiny-random-qwen3-vl-embedding": {
        "name": "optimum-intel-internal-testing/tiny-random-qwen3-vl-embedding",
        "convert_args": ["--trust-remote-code", "--task", "feature-extraction"],
    },
    "tiny-random-qwen3-vl-layer10": {
        "name": "optimum-intel-internal-testing/tiny-random-qwen3-vl-layer10",
        "convert_args": ["--trust-remote-code", "--task", "image-text-to-text"],
    },
    "tiny-random-qwen3-vl-eagle3": {
        "name": "optimum-intel-internal-testing/tiny-random-qwen3-vl-eagle3",
        "convert_args": ["--trust-remote-code", "--task", "image-text-to-text"],
    },
}

TEST_FILES = {
    "how_are_you_doing_today.wav": "https://storage.openvinotoolkit.org/models_contrib/speech/2021.2/librispeech_s5/how_are_you_doing_today.wav",
    "adapter_model.safetensors": "https://huggingface.co/smangrul/tinyllama_lora_sql/resolve/main/adapter_model.safetensors",
    "monalisa.jpg": "https://llava-vl.github.io/static/images/monalisa.jpg",
    "soulcard.safetensors": "https://civitai.com/api/download/models/72591",
    "ShareGPT_V3_unfiltered_cleaned_split.json": "https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json",
    "images/image.png": "https://raw.githubusercontent.com/CompVis/latent-diffusion/main/data/inpainting_examples/overture-creations-5sI6fQgYIuo.png",
    "mask_image.png": "https://raw.githubusercontent.com/CompVis/latent-diffusion/main/data/inpainting_examples/overture-creations-5sI6fQgYIuo_mask.png",
    "overture-creations.png": "https://raw.githubusercontent.com/CompVis/latent-diffusion/main/data/inpainting_examples/overture-creations-5sI6fQgYIuo.png",
    "overture-creations-mask.png": "https://raw.githubusercontent.com/CompVis/latent-diffusion/main/data/inpainting_examples/overture-creations-5sI6fQgYIuo_mask.png",
    "cat.png": "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/diffusers/cat.png",
    "cat": "https://github.com/openvinotoolkit/openvino_notebooks/assets/29454499/d5fbbd1a-d484-415c-88cb-9986625b7b11",
    "3283_1447_000.tar.gz": "https://huggingface.co/datasets/facebook/multilingual_librispeech/resolve/main/data/mls_polish/train/audio/3283_1447_000.tar.gz",
    "cmu_us_awb_arctic-wav-arctic_a0001.bin": "https://huggingface.co/datasets/Xenova/cmu-arctic-xvectors-extracted/resolve/main/cmu_us_awb_arctic-wav-arctic_a0001.bin",
    "video0.mp4": "https://storage.openvinotoolkit.org/repositories/openvino_notebooks/data/data/video/Coco%20Walking%20in%20Berkeley.mp4",
    "qwen2b_lora_100_adapter_model.safetensors": "https://huggingface.co/saim1212/qwen2b-lora-100/resolve/main/adapter_model.safetensors",
    "ltx_tiny_dummy_lora.safetensors": "https://huggingface.co/goyaladitya05/openvino-genai-test-files/resolve/main/ltx_tiny_dummy_lora.safetensors",
}

SAMPLES_PY_DIR = Path(
    os.environ.get(
        "SAMPLES_PY_DIR",
        Path(__file__).parent.joinpath("../../../samples/python").resolve(),
    )
)
SAMPLES_CPP_DIR = Path(os.environ.get("SAMPLES_CPP_DIR", Path.cwd()))
SAMPLES_C_DIR = Path(os.environ.get("SAMPLES_C_DIR", Path.cwd()))
SAMPLES_JS_DIR = Path(
    os.environ.get(
        "SAMPLES_JS_DIR",
        Path(__file__).parent.joinpath("../../../samples/js").resolve(),
    )
)


@pytest.fixture(scope="session", autouse=True)
def setup_and_teardown(request, tmp_path_factory):
    """Fixture to set up and tear down the temporary directories."""

    ov_cache = get_ov_cache_dir(tmp_path_factory.mktemp("ov_cache"))
    downloaded_models_dir = get_ov_cache_downloaded_models_dir()
    converted_models_dir = get_ov_cache_converted_models_dir()
    test_data = ov_cache / "test_data"

    logger.info(f"Creating directories: {downloaded_models_dir}, {converted_models_dir}, and {test_data}")
    test_data.mkdir(parents=True, exist_ok=True)

    request.config.cache.set("OV_CACHE", str(ov_cache))
    request.config.cache.set("TEST_DATA", str(test_data))

    yield

    if os.environ.get("CLEANUP_CACHE", "false").lower() != "false":
        if os.path.exists(ov_cache):
            logger.info(f"Removing temporary directory: {ov_cache}")
            shutil.rmtree(ov_cache)
        else:
            logger.info(f"Skipping cleanup of temporary directory: {ov_cache}")


def get_hf_cli_command() -> str:
    # huggingface_hub < 1.0 supports huggingface-cli
    # huggingface_hub >= 0.34 supports huggingface-cli and hf
    # huggingface_hub >= 1.0 huggingface-cli is deprecated, need to use hf
    version = metadata.version("huggingface_hub")
    major = int(version.split(".", 1)[0])
    if major >= 1:
        return "hf"
    return "huggingface-cli"


def download_gguf_model(model: Dict[str, Any], model_path: str) -> None:
    """Download the GGUF model using huggingface-cli/hf."""
    sub_env = os.environ.copy()
    model_name = model["name"]
    model_gguf_filename = model["gguf_filename"]
    dest_dir = Path(model_path)
    hf_cli_command = get_hf_cli_command()

    manager = AtomicDownloadManager(dest_dir)

    def download_to_temp(temp_path: Path) -> None:
        command = [hf_cli_command, "download", model_name, model_gguf_filename, "--local-dir", str(temp_path)]
        logger.info(f"Downloading command: {' '.join(command)}")
        result = retry_request(
            lambda: subprocess.run(
                command,
                check=True,
                text=True,
                env=sub_env,
                encoding="utf-8",
                stderr=subprocess.STDOUT,
                stdout=subprocess.PIPE,
            )
        )
        logger.info(f"Downloaded GGUF model: {result.stdout}")

    try:
        manager.execute(download_to_temp)
    except subprocess.CalledProcessError as error:
        logger.error(f"{hf_cli_command} returned {error.returncode}. Output:\n{error.output}")
        raise


def optimum_cli_convert(model, model_path):
    """Convert the model using optimum-cli, or genai-cli when it converts the model natively."""
    sub_env = os.environ.copy()
    model_name = model["name"]
    model_args = model["convert_args"]
    dest_path = Path(model_path)

    manager = AtomicDownloadManager(dest_path)

    def convert_to_temp(temp_path: Path) -> None:
        command = export_command(model_name, temp_path, model_args or [])
        logger.info(f"Conversion command: {' '.join(command)}")
        retry_request(
            lambda: subprocess.run(
                command,
                check=True,
                text=True,
                encoding="utf-8",
                env=sub_env,
                stderr=subprocess.STDOUT,
                stdout=subprocess.PIPE,
            )
        )

    try:
        manager.execute(convert_to_temp)
    except subprocess.CalledProcessError as error:
        logger.error(f"{error.cmd[0]} returned {error.returncode}. Output:\n{error.output}")
        raise


def _prepare_model_for_tests(model_id: str):
    model = MODELS[model_id]
    model_name = model["name"]

    if "gguf_filename" in model:
        downloaded_models_dir = get_ov_cache_downloaded_models_dir()
        model_cache = downloaded_models_dir / model_id
        model_path = model_cache
        gguf_file_path = model_path / model["gguf_filename"]
        logger.info(f"Preparing GGUF model: {model_name}")
        download_gguf_model(model, str(model_path))
        return str(gguf_file_path), model_cache

    if not model["convert_args"]:
        downloaded_models_dir = get_ov_cache_downloaded_models_dir()
        model_cache = downloaded_models_dir / model_id
        model_path = model_cache / model_name
        logger.info(f"Downloading pre-converted model: {model_name}")
        manager = AtomicDownloadManager(model_path)

        def download_to_temp(temp_path: Path) -> None:
            sub_env = os.environ.copy()
            command = [get_hf_cli_command(), "download", model_name, "--local-dir", str(temp_path)]
            logger.info(f"Downloading command: {' '.join(command)}")
            retry_request(
                lambda: subprocess.run(
                    command, check=True, encoding="utf-8", capture_output=True, text=True, env=sub_env
                )
            )

        manager.execute(download_to_temp)
        return str(model_path), model_cache

    converted_models_dir = get_ov_cache_converted_models_dir()
    model_cache = converted_models_dir / model_id
    model_path = model_cache / model_name
    logger.info(f"Preparing model: {model_name}")
    optimum_cli_convert(model, str(model_path))
    return str(model_path), model_cache


@pytest.fixture(scope="session")
def convert_model(request):
    """Fixture to convert the model once for the session."""
    model_path, model_cache = _prepare_model_for_tests(request.param)
    yield model_path

    if os.environ.get("CLEANUP_CACHE", "false").lower() == "true":
        if model_cache.exists():
            logger.info(f"Removing cached model: {model_cache}")
            shutil.rmtree(model_cache)


@pytest.fixture(scope="session")
def convert_draft_model(request):
    """Fixture to convert a draft model once for the session."""
    model_path, model_cache = _prepare_model_for_tests(request.param)
    yield model_path

    if os.environ.get("CLEANUP_CACHE", "false").lower() == "true":
        if model_cache.exists():
            logger.info(f"Removing cached model: {model_cache}")
            shutil.rmtree(model_cache)


@pytest.fixture(scope="session")
def download_model(request):
    """Fixture to download the model once for the session."""
    downloaded_models_dir = get_ov_cache_downloaded_models_dir()
    model_id = request.param
    model_name = MODELS[model_id]["name"]
    model_cache = downloaded_models_dir / model_id
    model_path = model_cache / model_name

    logger.info(f"Preparing model: {model_name}")

    manager = AtomicDownloadManager(model_path)

    def download_to_temp(temp_path: Path) -> None:
        sub_env = os.environ.copy()
        command = [get_hf_cli_command(), "download", model_name, "--local-dir", str(temp_path)]
        logger.info(f"Downloading command: {' '.join(command)}")
        retry_request(
            lambda: subprocess.run(command, check=True, encoding="utf-8", capture_output=True, text=True, env=sub_env)
        )

    manager.execute(download_to_temp)

    yield str(model_path)

    if os.environ.get("CLEANUP_CACHE", "false").lower() == "true":
        if model_cache.exists():
            logger.info(f"Removing downloaded model: {model_cache}")
            shutil.rmtree(model_cache)


@pytest.fixture(scope="session")
def download_test_content(request):
    """Download the test content from the given URL and return the file path or extracted folder."""

    test_data = request.config.cache.get("TEST_DATA", None)

    def download_one(file_name: str):
        file_url = TEST_FILES[file_name]
        file_path = os.path.join(test_data, file_name)

        if not os.path.exists(file_path):
            logger.info(f"Downloading test content from {file_url} to {file_path}...")
            os.makedirs(os.path.dirname(file_path), exist_ok=True)
            temp_path = f"{file_path}.tmp_{uuid.uuid4().hex[:8]}"
            try:
                response = requests.get(file_url, stream=True)
                response.raise_for_status()
                with open(temp_path, "wb") as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
                os.replace(temp_path, file_path)
            except Exception:
                if os.path.exists(temp_path):
                    os.remove(temp_path)
                raise
            logger.info(f"Downloaded test content to {file_path}")
        else:
            logger.info(f"Test content already exists at {file_path}")

        extracted_dir = None
        if file_name.endswith(".tar.gz"):
            extracted_dir = os.path.join(test_data, os.path.splitext(file_name)[0])
            if not os.path.exists(extracted_dir):
                os.makedirs(extracted_dir, exist_ok=True)
                shutil.unpack_archive(file_path, extracted_dir)
                logger.info(f"Extracted tarball to {extracted_dir}")
            else:
                logger.info(f"Extracted folder already exists at {extracted_dir}")
            return extracted_dir, file_path, extracted_dir

        return file_path, file_path, extracted_dir

    request_param = request.param
    is_multi = isinstance(request_param, (list, tuple))
    file_names = request_param if is_multi else [request_param]

    downloaded_paths = []
    cleanup_items = []
    for file_name in file_names:
        downloaded_path, file_path, extracted_dir = download_one(file_name)
        downloaded_paths.append(downloaded_path)
        cleanup_items.append((file_path, extracted_dir))

    yield downloaded_paths if is_multi else downloaded_paths[0]

    if os.environ.get("CLEANUP_CACHE", "false").lower() == "true":
        for file_path, extracted_dir in cleanup_items:
            if extracted_dir and os.path.exists(extracted_dir):
                logger.info(f"Removing extracted folder: {extracted_dir}")
                shutil.rmtree(extracted_dir)
            if os.path.exists(file_path):
                logger.info(f"Removing test content: {file_path}")
                os.remove(file_path)


@pytest.fixture(scope="session")
def generate_test_content(request):
    """Generate an image of lines and return the file path."""

    test_data = request.config.cache.get("TEST_DATA", None)

    file_name = request.param
    file_path = os.path.join(test_data, file_name)
    if not os.path.exists(file_path):
        os.makedirs(os.path.dirname(file_path), exist_ok=True)

        from PIL import Image
        import numpy as np

        res = 28, 28
        lines = np.arange(res[0] * res[1] * 3, dtype=np.uint8) % 255
        lines = lines.reshape([*res, 3])
        lines_image = Image.fromarray(lines)
        lines_image.save(file_path)
        logger.info(f"Generated test content {file_path}")
    else:
        logger.info(f"Test content already exists at {file_path}")
    yield file_path
    # Cleanup the test content after tests
    if os.environ.get("CLEANUP_CACHE", "false").lower() == "true":
        if os.path.exists(file_path):
            logger.info(f"Removing test content: {file_path}")
            os.remove(file_path)


@pytest.fixture(scope="session")
def generate_llm_bench_input_generation_jsonl(request):
    """Generate a JSONL file for image generation prompts."""

    test_data = request.config.cache.get("TEST_DATA", None)
    file_name, json_entries = request.param
    file_path = os.path.join(test_data, file_name)

    os.makedirs(os.path.dirname(file_path), exist_ok=True)

    with open(file_path, "w", encoding="utf-8") as f:
        for entry in json_entries:
            f.write(json.dumps(entry) + "\n")

    logger.info(f"Generated JSONL file at {file_path}")

    yield file_path

    # Cleanup the JSONL file after tests
    if os.environ.get("CLEANUP_CACHE", "false").lower() == "true":
        if os.path.exists(file_path):
            logger.info(f"Removing JSONL file: {file_path}")
            os.remove(file_path)

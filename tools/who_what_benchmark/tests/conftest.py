# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import json
import os
import random
import re
import pytest
import logging
import shutil
import subprocess  # nosec B404
import sys
import time
import uuid

from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict

from ov_utils import AtomicDownloadManager, get_ov_cache_dir, retry_request  # noqa
from wwb_local_datasets import AUDIO, CAT_IMAGE, INPAINTING_IMAGE, INPAINTING_MASK, VIDEO, WWB_TEST_DATA_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


MODELS: Dict[str, Dict[str, Any]] = {
    "bge-small-en-v1.5": {
        "name": "BAAI/bge-small-en-v1.5",
        "convert_args": ["--trust-remote-code", "--task", "feature-extraction"],
    },
    "Qwen3-Embedding-0.6B": {
        "name": "Qwen/Qwen3-Embedding-0.6B",
        "convert_args": ["--trust-remote-code", "--task", "feature-extraction"],
    },
    "ms-marco-TinyBERT-L2-v2": {
        "name": "cross-encoder/ms-marco-TinyBERT-L2-v2",
        "convert_args": ["--trust-remote-code", "--task", "text-classification"],
    },
    "Qwen3-Reranker-0.6B-seq-cls": {
        "name": "tomaarsen/Qwen3-Reranker-0.6B-seq-cls",
        "convert_args": ["--trust-remote-code", "--task", "text-classification"],
    },
    "Qwen3-Reranker-0.6B": {
        "name": "Qwen/Qwen3-Reranker-0.6B",
        "convert_args": ["--trust-remote-code", "--task", "text-generation"],
    },
    "tiny-random-Phi3ForCausalLM": {
        "name": "optimum-intel-internal-testing/tiny-random-Phi3ForCausalLM",
        "convert_args": ["--trust-remote-code", "--task", "text-generation"],
    },
    "Qwen2.5-0.5B-Instruct": {
        "name": "Qwen/Qwen2.5-0.5B-Instruct",
        "cache_name": "Qwen2.5-0.5B-Instruct-v2",
        "convert_args": ["--trust-remote-code"],
    },
    "tiny-random-qwen2vl": {
        "name": "optimum-intel-internal-testing/tiny-random-qwen2vl",
        "convert_args": ["--trust-remote-code", "--task", "image-text-to-text"],
    },
    "tiny-random-qwen3-omni": {
        "name": "optimum-intel-internal-testing/tiny-random-qwen3-omni",
        "convert_args": ["--trust-remote-code", "--task", "image-text-to-text"],
    },
    "tiny-random-gemma4": {
        "name": "optimum-intel-internal-testing/tiny-random-gemma4",
        "convert_args": ["--task", "image-text-to-text"],
    },
    "tiny-random-fun-asr": {
        "name": "optimum-intel-internal-testing/tiny-random-fun-asr",
        "convert_args": ["--weight-format", "fp32"],
    },
    "tiny-random-qwen3-asr": {
        "name": "optimum-intel-internal-testing/tiny-random-qwen3-asr",
        "convert_args": ["--task", "automatic-speech-recognition"],
    },
    "whisper-tiny": {
        "name": "openai/whisper-tiny",
        "convert_args": ["--weight-format", "fp32"],
    },
    "tiny-random-llava-next-video": {
        "name": "optimum-intel-internal-testing/tiny-random-llava-next-video",
        "convert_args": ["--trust-remote-code", "--task", "image-text-to-text"],
    },
    "nanoLLaVA": {
        "name": "qnguyen3/nanoLLaVA",
        "convert_args": ["--trust-remote-code", "--task", "image-text-to-text"],
    },
    "tiny-random-llava": {
        "name": "optimum-intel-internal-testing/tiny-random-llava",
        "convert_args": ["--trust-remote-code", "--task", "image-text-to-text"],
    },
    "tiny-random-mistral3": {
        "name": "optimum-intel-internal-testing/tiny-random-mistral3",
        "convert_args": ["--trust-remote-code", "--task", "image-text-to-text"],
    },
    "Qwen2-VL-2B-Instruct": {
        "name": "Qwen/Qwen2-VL-2B-Instruct",
        "convert_args": ["--trust-remote-code", "--task", "image-text-to-text"],
    },
    "tiny-random-stable-diffusion-xl": {"name": "echarlaix/tiny-random-stable-diffusion-xl", "convert_args": []},
    "stable-diffusion-3-tiny-random": {"name": "yujiepan/stable-diffusion-3-tiny-random", "convert_args": []},
    "tiny-random-flux": {"name": "optimum-intel-internal-testing/tiny-random-flux", "convert_args": []},
    "tiny-random-flux-fill": {"name": "optimum-intel-internal-testing/tiny-random-flux-fill", "convert_args": []},
    "tiny-random-qwen-image-2.1": {
        "name": "optimum-intel-internal-testing/tiny-random-qwen-image-2.1",
        "convert_args": ["--trust-remote-code", "--task", "image-to-image"],
    },
    "tiny-random-ltx-video": {"name": "optimum-intel-internal-testing/tiny-random-ltx-video", "convert_args": []},
    "tiny-random-ltx2": {"name": "optimum-intel-internal-testing/tiny-random-ltx2", "convert_args": []},
    "tiny-videochat-flash-qwen": {
        "name": "optimum-intel-internal-testing/tiny-videochat-flash-qwen",
        "convert_args": ["--trust-remote-code", "--task", "image-text-to-text"],
    },
    "speecht5_tts": {
        "name": "microsoft/speecht5_tts",
        "convert_args": ["--model-kwargs", '{"vocoder": "microsoft/speecht5_hifigan"}'],
    },
    "Kokoro-82M": {
        "name": "hexgrad/Kokoro-82M",
        "convert_args": ["--trust-remote-code"],
    },
    "Qwen3-TTS-12Hz-1.7B-VoiceDesign": {
        "name": "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        "convert_args": ["--trust-remote-code", "--weight-format", "fp32"],
    },
    "Qwen3-TTS-12Hz-1.7B-CustomVoice": {
        "name": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "convert_args": ["--trust-remote-code", "--weight-format", "fp32"],
    },
    "Qwen3-TTS-12Hz-0.6B-Base": {
        "name": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        "convert_args": ["--trust-remote-code", "--weight-format", "fp32"],
    },
    "tiny-random-qwen3-vl-embedding": {
        "name": "optimum-intel-internal-testing/tiny-random-qwen3-vl-embedding",
        "convert_args": ["--trust-remote-code", "--task", "feature-extraction"],
    },
}


def get_ov_cache_converted_models_dir():
    return get_ov_cache_dir() / "converted_models"


def convert_text_model(
    model_id: str,
    dir_name: str,
    convert_fn: Callable[[str, Path], None],
) -> str:
    models_dir = get_ov_cache_converted_models_dir()
    model_path = Path(models_dir) / f"wwb_{dir_name}"

    manager = AtomicDownloadManager(model_path)

    logger.info(f"Start conversion of: {model_id} -> {dir_name}")
    if manager.is_complete():
        logger.info("Conversion is already completed")
        return str(model_path)

    def convert(temp_path: Path) -> None:
        retry_request(lambda: convert_fn(model_id, temp_path))

    manager.execute(convert)
    return str(model_path)


def convert_model(model_name: str) -> str:
    models_dir = get_ov_cache_converted_models_dir()

    parts = model_name.split("/")
    if len(parts) != 2 or parts[1] not in MODELS:
        raise ValueError(
            f"Invalid model name '{model_name}', potentially it is not registered in MODELS set or the name is incorrect."
        )
    model_id = parts[1]

    convert_args = MODELS[model_id]["convert_args"]
    cache_name = MODELS[model_id].get("cache_name", model_id)
    model_path = Path(models_dir) / f"wwb_{cache_name}"

    manager = AtomicDownloadManager(model_path)

    logger.info(f"Start convertion of: {model_name}")
    if manager.is_complete():
        logger.info("Conversion command is already completed")
        return model_path

    def convert(temp_path: Path) -> None:
        if "--weight-format" not in convert_args:
            convert_args.extend(["--weight-format", "fp16"])
        command = [
            *_export_tool(MODELS[model_id]["name"]),
            "--model",
            MODELS[model_id]["name"],
            *convert_args,
            str(temp_path),
        ]
        logger.info(f"Conversion command: {' '.join(command)}")
        retry_request(lambda: subprocess.run(command, check=True, text=True, encoding="utf-8", capture_output=True))

    try:
        manager.execute(convert)
    except subprocess.CalledProcessError as error:
        logger.exception(f"{error.cmd[0]} returned {error.returncode}. Output:\n{error.stderr}")
        raise

    return str(model_path)


def export_text_model(model_id: str, temp_path: Path, weight_bits: int | None = None, **model_kwargs) -> None:
    from huggingface_hub import snapshot_download
    from optimum.exporters.openvino.convert import export_tokenizer
    from optimum.intel.openvino import OVModelForCausalLM, OVWeightQuantizationConfig
    from transformers import AutoTokenizer

    model_local = snapshot_download(model_id)
    tokenizer = AutoTokenizer.from_pretrained(
        model_local, trust_remote_code=model_kwargs.get("trust_remote_code", False)
    )
    if weight_bits is not None:
        model_kwargs["quantization_config"] = OVWeightQuantizationConfig(bits=weight_bits)
    model = OVModelForCausalLM.from_pretrained(model_local, **model_kwargs)
    model.save_pretrained(temp_path)
    tokenizer.save_pretrained(temp_path)
    export_tokenizer(tokenizer, temp_path)


OPT_125M_MODEL_ID = "facebook/opt-125m"


@pytest.fixture(scope="session")
def opt125m_base_path() -> str:
    return convert_text_model(OPT_125M_MODEL_ID, "opt125m", export_text_model)


@pytest.fixture(scope="session")
def opt125m_int8_path() -> str:
    return convert_text_model(OPT_125M_MODEL_ID, "opt125m_int8", partial(export_text_model, weight_bits=8))


def _export_tool(model: str) -> list[str]:
    """genai-cli for the models it converts natively, optimum-cli for all others (same export options).

    Mirrors export_command of tests/python_tests/utils/export.py, which the WWB tests cannot import. WWB can be
    installed next to an openvino-genai release that has no genai-cli, hence the ImportError fallback.
    """
    try:
        from openvino_genai._cli.main import native_exporter_for_model

        if native_exporter_for_model(model)[1] is not None:
            return [sys.executable, "-m", "openvino_genai._cli", "export"]
    except ImportError:  # openvino_genai built without genai-cli
        pass
    return ["optimum-cli", "export", "openvino"]


@pytest.fixture(scope="session", autouse=True)
def session_setup_teardown():
    ov_cache_dir = get_ov_cache_dir()
    ov_cache_converted_dir = get_ov_cache_converted_models_dir()
    logger.info(f"Creating directories: {ov_cache_converted_dir}")
    if not ov_cache_converted_dir.exists():
        ov_cache_converted_dir.mkdir(exist_ok=True, parents=True)

    yield

    if os.environ.get("CLEANUP_CACHE", "false").lower() == "true":
        if ov_cache_dir.exists():
            logger.info(f"Removing temporary directory: {ov_cache_dir}")
            shutil.rmtree(ov_cache_dir)
        else:
            logger.info(f"Skipped temporary directory cleanup because it doesn't exist: {ov_cache_dir}")


# Media of the llm_bench sample tests (tests/python_tests/samples/test_tools_llm_benchmark.py).
# wwb_local_datasets.py builds the default wwb datasets from them.
WWB_TEST_FILES = {
    CAT_IMAGE: "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/diffusers/cat.png",
    INPAINTING_IMAGE: "https://raw.githubusercontent.com/CompVis/latent-diffusion/main/data/inpainting_examples/"
    "overture-creations-5sI6fQgYIuo.png",
    INPAINTING_MASK: "https://raw.githubusercontent.com/CompVis/latent-diffusion/main/data/inpainting_examples/"
    "overture-creations-5sI6fQgYIuo_mask.png",
    VIDEO: "https://storage.openvinotoolkit.org/repositories/openvino_notebooks/data/data/video/"
    "Coco%20Walking%20in%20Berkeley.mp4",
    AUDIO: "https://storage.openvinotoolkit.org/models_contrib/speech/2021.2/librispeech_s5/how_are_you_doing_today.wav",
}
WWB_LAUNCHER = Path(__file__).parent / "wwb_local_datasets.py"


def _download_file(url: str, path: Path) -> None:
    import requests

    # A unique temporary file keeps parallel test workers from reading a partly written file.
    temp_path = path.with_name(f".tmp_{uuid.uuid4().hex[:8]}_{path.name}")
    try:
        with requests.get(url, stream=True, timeout=60) as response:
            response.raise_for_status()
            with open(temp_path, "wb") as file:
                for chunk in response.iter_content(chunk_size=1 << 20):
                    file.write(chunk)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def wwb_default_datasets(*file_names: str):
    """Returns an autouse module fixture that makes run_wwb use the local default datasets of wwb_local_datasets.py.

    file_names are the keys of WWB_TEST_FILES that the default datasets used by the test module need.
    """

    @pytest.fixture(scope="module", autouse=True, name="wwb_default_datasets")
    def fixture():
        data_dir = get_ov_cache_dir() / "test_data" / "wwb_default_datasets"
        data_dir.mkdir(parents=True, exist_ok=True)
        for name in file_names:
            if not (data_dir / name).exists():
                retry_request(partial(_download_file, WWB_TEST_FILES[name], data_dir / name))

        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setenv(WWB_TEST_DATA_DIR, str(data_dir))
            yield data_dir

    return fixture


def write_jsonl_dataset(dataset_dir: Path, field: str, values: list[str]) -> Path:
    """Writes a local dataset for --dataset with --split train: `datasets` takes the split name from the file name."""
    dataset_dir.mkdir(parents=True, exist_ok=True)
    with open(dataset_dir / "train.jsonl", "w", encoding="utf-8") as dataset_file:
        for value in values:
            dataset_file.write(json.dumps({field: value}) + "\n")
    return dataset_dir


def get_similarity(output: str) -> float:
    metric_pattern = "INFO:whowhatbench.wwb:   similarity"
    substr = output[output.find(metric_pattern) + len(metric_pattern) + 1 :]
    matches = re.findall(r"[-+]?\d*\.\d+", substr)
    return float(matches[-1])


def get_overall_score(output: str) -> float:
    m = re.search(r"INFO:whowhatbench\.wwb:.*overall similarity", output)
    assert m, "Could not find metrics header in output"

    next_line = output[m.end() :].lstrip("\r").lstrip("\n").split("\n")[0]
    matches = re.findall(r"[-+]?\d*\.\d+", next_line)
    assert matches, f"Could not find scores in line: {next_line!r}"
    return float(matches[-1])


def assert_output_artifacts(output_dir: Path) -> None:
    """Checks the files that wwb writes to --output after comparing a target with the ground truth."""
    for name in ("metrics.csv", "metrics_per_question.csv", "target.csv"):
        assert (output_dir / name).exists(), f"{name} is missing in {output_dir}"


# wwb output of a run that failed on a Hugging Face Hub rate limit or a network error, which a later run can pass.
# Keep in sync with the --only-rerun pattern of PYTEST_ADDOPTS in the "Tests" step of the genai_tests_wheel jobs.
WWB_TRANSIENT_ERROR = re.compile(
    r"Too Many Requests|\b5\d\d Server Error|Gateway Time-?out|Temporary failure in name resolution"
    r"|Name or service not known|nodename nor servname provided|getaddrinfo failed|Connection reset by peer"
    r"|forcibly closed by the remote host|Server disconnected without sending a response|Read timed out"
    r"|The read operation timed out"
)
# The Hugging Face Hub reports when the rate limit window frees up: "Retry after 45 seconds (0/3000 requests ...)".
WWB_RETRY_AFTER = re.compile(r"Retry after (\d+) seconds")
WWB_DEFAULT_RETRY_DELAY_SECONDS = 30
WWB_MAX_RETRY_DELAY_SECONDS = 120
# CI jobs share one Hugging Face token, so jobs rate-limited together get the same Retry-After.
# A random extra delay spreads their reruns instead of starting them all at the same moment.
WWB_MAX_RETRY_JITTER_SECONDS = 30
WWB_MAX_ATTEMPTS = 3
# Caps the total wait of a session, so that a long outage fails the job instead of running into its timeout.
WWB_MAX_SESSION_RETRIES = 2
_wwb_session_retries = 0


def _wwb_retry_delay(output: str) -> float | None:
    """Returns the seconds to wait before rerunning a failed wwb command, or None if the failure is not transient."""
    if not output or not WWB_TRANSIENT_ERROR.search(output):
        return None
    retry_after = [int(seconds) for seconds in WWB_RETRY_AFTER.findall(output)]
    # A few extra seconds so the rerun does not start right at the window boundary
    delay = max(retry_after) + 5 if retry_after else WWB_DEFAULT_RETRY_DELAY_SECONDS
    delay += random.uniform(0, WWB_MAX_RETRY_JITTER_SECONDS)  # nosec B311
    return round(min(delay, WWB_MAX_RETRY_DELAY_SECONDS), 1)


def write_les_predictor(path: Path, hidden_size: int = 8, num_experts: int = 4, decoder_layers=(2,)) -> Path:
    """Writes a random LES predictor file (expert_predictors.<layer>.* tensors in safetensors format).

    Devices without LES support (e.g. CPU) only read the file and ignore the predictor, so the file does not need to
    match the model: it checks that --les-predictor reaches the pipeline.
    """
    import json
    import struct

    import numpy as np

    rng = np.random.default_rng(0)
    tensors = {}
    for layer in decoder_layers:
        prefix = f"expert_predictors.{layer}."
        tensors[prefix + "weight"] = rng.standard_normal((num_experts, hidden_size), dtype=np.float32)
        tensors[prefix + "previous_weight"] = rng.standard_normal((num_experts, hidden_size), dtype=np.float32)
        tensors[prefix + "selection_bias"] = rng.standard_normal(num_experts, dtype=np.float32)
        tensors[prefix + "input_mode_code"] = np.array(2, dtype=np.int64)  # current + previous token

    header, data = {}, b""
    for name, tensor in tensors.items():
        raw = tensor.tobytes()
        header[name] = {
            "dtype": "F32" if tensor.dtype == np.float32 else "I64",
            "shape": list(tensor.shape),
            "data_offsets": [len(data), len(data) + len(raw)],
        }
        data += raw
    header_bytes = json.dumps(header).encode()
    header_bytes += b" " * (-len(header_bytes) % 8)
    path = Path(path)
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + data)
    return path


def run_wwb(args: list[str], env=None):
    global _wwb_session_retries

    base_env = {"TRANSFORMERS_VERBOSITY": "debug", "PYTHONIOENCODING": "utf-8", **os.environ}
    if env:
        base_env.update(env)
    if base_env.get(WWB_TEST_DATA_DIR):
        command = [sys.executable, str(WWB_LAUNCHER), *args]
    else:
        command = ["wwb", *args]

    for attempt in range(1, WWB_MAX_ATTEMPTS + 1):
        try:
            return subprocess.check_output(
                command,
                stderr=subprocess.STDOUT,
                encoding="utf-8",
                env=base_env,
            )
        except subprocess.CalledProcessError as error:
            logger.error(f"'{' '.join(map(str, command))}' returned {error.returncode}. Output:\n{error.output}")
            delay = _wwb_retry_delay(error.output)
            if delay is None or attempt == WWB_MAX_ATTEMPTS or _wwb_session_retries >= WWB_MAX_SESSION_RETRIES:
                raise
            _wwb_session_retries += 1
            logger.warning(
                f"wwb failed on a transient error (attempt {attempt}/{WWB_MAX_ATTEMPTS}), retrying in {delay} s"
            )
            time.sleep(delay)

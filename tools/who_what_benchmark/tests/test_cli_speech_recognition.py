# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import platform
import re
import sys

import pytest

from conftest import convert_model, run_wwb
from test_cli_image import get_similarity

VLM_MODEL = "optimum-intel-internal-testing/tiny-random-gemma4"
FUNASR_MODEL = "optimum-intel-internal-testing/tiny-random-fun-asr"
FUNASR_LANGUAGE = "en"
QWEN3_ASR_MODEL = "optimum-intel-internal-testing/tiny-random-qwen3-asr"
WHISPER_MODEL = "openai/whisper-tiny"
FORCED_ALIGNER_MODEL = "optimum-intel-internal-testing/tiny-random-qwen3-forced-aligner"


def _common_args(gt_file):
    return ["--num-samples", "1", "--gt-data", gt_file, "--device", "CPU", "--model-type", "speech-recognition"]


@pytest.fixture(scope="module")
def asr_ground_truth(tmp_path_factory):
    gt_file = tmp_path_factory.mktemp("asr_ground_truth") / "gt.csv"
    run_wwb(["--base-model", VLM_MODEL, *_common_args(gt_file), "--hf"])
    return gt_file


@pytest.mark.skipif(
    sys.platform == "darwin" and platform.machine() == "arm64",
    reason="OpenVINO oneDNN ARM CPU backend can't compile the Gemma-4 audio encoder matmul. Ticket CVS-193092",
)
def test_asr_gemma4_optimum(tmp_path, asr_ground_truth):
    common = _common_args(asr_ground_truth)

    model_path = convert_model(VLM_MODEL)
    optimum_similarity = get_similarity(run_wwb(["--target-model", model_path, *common, "--output", tmp_path]))

    assert optimum_similarity >= 0.90


@pytest.fixture(scope="module")
def funasr_ground_truth(tmp_path_factory):
    gt_file = tmp_path_factory.mktemp("funasr_ground_truth") / "gt.csv"
    run_wwb(
        [
            "--base-model",
            FUNASR_MODEL,
            *_common_args(gt_file),
            "--hf",
            "--speech-language",
            FUNASR_LANGUAGE,
            "--max_new_tokens",
            "16",
        ]
    )
    return gt_file


@pytest.fixture(scope="module")
def qwen3_asr_ground_truth(tmp_path_factory):
    gt_file = tmp_path_factory.mktemp("qwen3_asr_ground_truth") / "gt.csv"
    run_wwb(
        [
            "--base-model",
            QWEN3_ASR_MODEL,
            *_common_args(gt_file),
            "--hf",
            "--max_new_tokens",
            "16",
        ]
    )
    return gt_file


@pytest.mark.parametrize(
    "model_id, ground_truth_fixture, language",
    [
        pytest.param(FUNASR_MODEL, "funasr_ground_truth", FUNASR_LANGUAGE, id="funasr"),
        pytest.param(QWEN3_ASR_MODEL, "qwen3_asr_ground_truth", "", id="qwen3_asr"),
    ],
)
def test_asr_optimum(tmp_path, request, model_id, ground_truth_fixture, language):
    gt_file = request.getfixturevalue(ground_truth_fixture)
    common = [*_common_args(gt_file), "--max_new_tokens", "16"]
    if language:
        common += ["--speech-language", language]

    model_path = convert_model(model_id)
    optimum_similarity = get_similarity(run_wwb(["--target-model", model_path, *common, "--output", tmp_path]))
    reproduced = get_similarity(run_wwb(["--target-data", tmp_path / "target.csv", *common]))

    assert reproduced == optimum_similarity


def test_asr_funasr_genai(tmp_path, funasr_ground_truth):
    common = [*_common_args(funasr_ground_truth), "--speech-language", FUNASR_LANGUAGE, "--max_new_tokens", "16"]

    model_path = convert_model(FUNASR_MODEL)
    genai_similarity = get_similarity(run_wwb(["--target-model", model_path, *common, "--genai", "--output", tmp_path]))
    reproduced = get_similarity(run_wwb(["--target-data", tmp_path / "target.csv", *common]))

    assert reproduced == genai_similarity


@pytest.fixture(scope="module")
def whisper_ground_truth(tmp_path_factory):
    gt_file = tmp_path_factory.mktemp("whisper_ground_truth") / "gt.csv"
    run_wwb(["--base-model", WHISPER_MODEL, *_common_args(gt_file), "--hf"])
    return gt_file


def test_asr_whisper_optimum(tmp_path, whisper_ground_truth):
    common = _common_args(whisper_ground_truth)

    model_path = convert_model(WHISPER_MODEL)
    optimum_similarity = get_similarity(run_wwb(["--target-model", model_path, *common, "--output", tmp_path]))
    reproduced = get_similarity(run_wwb(["--target-data", tmp_path / "target.csv", *common]))

    assert optimum_similarity >= 0.90
    assert reproduced == optimum_similarity


def test_asr_whisper_genai(tmp_path, whisper_ground_truth):
    common = _common_args(whisper_ground_truth)

    model_path = convert_model(WHISPER_MODEL)
    genai_similarity = get_similarity(run_wwb(["--target-model", model_path, *common, "--genai", "--output", tmp_path]))
    reproduced = get_similarity(run_wwb(["--target-data", tmp_path / "target.csv", *common]))

    assert genai_similarity >= 0.90
    assert reproduced == genai_similarity


def _get_alignment_similarity(output: str) -> float:
    # The metrics row is "0   <similarity>   <mean_boundary_error_ms>   <max_boundary_error_ms>".
    header = output.rindex("similarity  mean_boundary_error_ms")
    return float(re.search(r"^\s*0\s+([-+]?\d*\.\d+)", output[header:].split("\n", 1)[1]).group(1))


@pytest.fixture(scope="module")
def forced_alignment_dataset(tmp_path_factory):
    # A local dataset keeps the forced-alignment tests independent of Hugging Face Hub access.
    import io

    import numpy as np
    import pandas as pd
    import soundfile as sf

    dataset_dir = tmp_path_factory.mktemp("forced_alignment_dataset")
    rows = []
    for seed, transcript in enumerate(["how are you doing today", "hello world"]):
        audio = (np.random.default_rng(seed).standard_normal(16000) * 0.01).astype(np.float32)
        wav = io.BytesIO()
        sf.write(wav, audio, 16000, format="WAV")
        rows.append({"audio": {"bytes": wav.getvalue(), "path": f"{seed}.wav"}, "transcription": transcript})
    pd.DataFrame(rows).to_parquet(dataset_dir / "train.parquet")
    return dataset_dir


def _forced_alignment_args(gt_file, dataset):
    return [
        "--dataset",
        dataset,
        "--split",
        "train",
        "--gt-data",
        gt_file,
        "--device",
        "CPU",
        "--model-type",
        "forced-alignment",
    ]


@pytest.fixture(scope="module")
def forced_alignment_ground_truth(tmp_path_factory, forced_alignment_dataset):
    gt_file = tmp_path_factory.mktemp("forced_alignment_ground_truth") / "gt.csv"
    run_wwb(["--base-model", FORCED_ALIGNER_MODEL, *_forced_alignment_args(gt_file, forced_alignment_dataset), "--hf"])
    return gt_file


@pytest.mark.parametrize("backend", [[], ["--genai"]], ids=["optimum", "genai"])
def test_forced_alignment(tmp_path, forced_alignment_dataset, forced_alignment_ground_truth, backend):
    common = _forced_alignment_args(forced_alignment_ground_truth, forced_alignment_dataset)

    model_path = convert_model(FORCED_ALIGNER_MODEL)
    # Pin f32 compute: CPUs with bf16 support would otherwise default to bf16 and perturb the logits.
    f32 = ["--ov-config", '{"INFERENCE_PRECISION_HINT": "f32"}']
    similarity = _get_alignment_similarity(
        run_wwb(["--target-model", model_path, *common, *backend, *f32, "--output", tmp_path])
    )
    reproduced = _get_alignment_similarity(run_wwb(["--target-data", tmp_path / "target.csv", *common]))

    # The OpenVINO backends reuse the qwen-asr text processing, so the tiny model timestamps match exactly.
    assert similarity == 1.0
    assert reproduced == similarity

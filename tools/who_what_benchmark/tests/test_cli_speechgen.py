# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import pytest
import logging
import re
from pathlib import Path
import sys

from conftest import convert_model, run_wwb
from ov_utils import get_ov_cache_dir
from huggingface_hub import hf_hub_download


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def get_speaker_embedding():
    """Download speaker embedding file for speech generation tests."""
    speaker_embeddings_cache_dir = get_ov_cache_dir() / "test_data" / "speaker_embeddings"
    speaker_embeddings_cache_dir.mkdir(parents=True, exist_ok=True)

    filename = "cmu_us_bdl_arctic-wav-arctic_a0508.bin"
    embedding_file = Path(
        hf_hub_download(
            repo_id="Xenova/cmu-arctic-xvectors-extracted",
            filename=filename,
            repo_type="dataset",
            local_dir=speaker_embeddings_cache_dir,
        )
    )

    assert embedding_file.exists(), f"Speaker embedding file wasn't downloaded: {embedding_file}"
    return str(embedding_file)


def get_overall_score(output: str) -> float:
    metric_pattern = r"INFO:whowhatbench\.wwb:.*overall similarity"
    m = re.search(metric_pattern, output)
    assert m, "Could not find metrics header in output"

    next_line = output[m.end() :].lstrip("\r").lstrip("\n").split("\n")[0]
    float_pattern = r"[-+]?\d*\.\d+"
    matches = re.findall(float_pattern, next_line)
    assert matches, f"Could not find scores in line: {next_line!r}"
    return float(matches[-1])


def run_test(
    model_id, model_type, speaker_embeddings, optimum_threshold, genai_threshold, tmp_path, execution_args=None
):
    execution_args = execution_args or []

    GT_FILE = tmp_path / "gt.csv"
    MODEL_PATH = convert_model(model_id)

    # Collect reference with HF model
    base_args = [
        "--base-model",
        model_id,
        "--num-samples",
        "1",
        "--gt-data",
        GT_FILE,
        "--device",
        "CPU",
        "--model-type",
        model_type,
        *execution_args,
        "--hf",
    ]
    if speaker_embeddings is not None:
        base_args.extend(["--speaker_embeddings", speaker_embeddings])
    run_wwb(base_args)

    # test Optimum
    optimum_args = [
        "--target-model",
        MODEL_PATH,
        "--num-samples",
        "1",
        "--gt-data",
        GT_FILE,
        "--device",
        "CPU",
        "--model-type",
        model_type,
        *execution_args,
    ]
    if speaker_embeddings is not None:
        optimum_args.extend(["--speaker_embeddings", speaker_embeddings])
    output = run_wwb(optimum_args)

    optimum_score = get_overall_score(output)
    if optimum_threshold is not None:
        assert optimum_score >= optimum_threshold

    # test GenAI
    genai_args = [
        "--target-model",
        MODEL_PATH,
        "--num-samples",
        "1",
        "--gt-data",
        GT_FILE,
        "--device",
        "CPU",
        "--model-type",
        model_type,
        *execution_args,
        "--genai",
        "--output",
        tmp_path,
    ]
    if speaker_embeddings is not None:
        genai_args.extend(["--speaker_embeddings", speaker_embeddings])
    output = run_wwb(genai_args)

    genai_score = get_overall_score(output)
    if genai_threshold is not None:
        assert genai_score >= genai_threshold

    # test w/o models (only compute metrics on pre-generated audio)
    output = run_wwb(
        [
            "--target-data",
            tmp_path / "target.csv",
            "--num-samples",
            "1",
            "--gt-data",
            GT_FILE,
            "--model-type",
            model_type,
            # The evaluator flags have to match the runs above: they select the prompt-aware transcriber and the
            # content metric (zh/ja need a multilingual whisper model and score a CER).
            *execution_args,
        ]
    )
    genai_score_no_gen = get_overall_score(output)
    assert genai_score_no_gen == genai_score


@pytest.mark.parametrize(
    ("model_id", "model_type", "optimum_threshold", "genai_threshold"),
    [
        ("microsoft/speecht5_tts", "speech-generation", 0.90, 0.90),
    ],
)
def test_tts_speecht5(model_id, model_type, optimum_threshold, genai_threshold, tmp_path):
    if sys.platform == "darwin":
        pytest.xfail("Ticket 184323")

    speaker_embeddings = get_speaker_embedding()
    run_test(model_id, model_type, speaker_embeddings, optimum_threshold, genai_threshold, tmp_path)


@pytest.mark.parametrize(
    ("model_id", "model_type", "speech_voice", "speech_language", "optimum_threshold", "genai_threshold"),
    [
        ("hexgrad/Kokoro-82M", "speech-generation", "af_heart", "en-us", 0.90, 0.90),
    ],
)
def test_tts_kokoro(model_id, model_type, speech_voice, speech_language, optimum_threshold, genai_threshold, tmp_path):
    if sys.platform == "darwin":
        pytest.xfail("CVS-187265")

    run_test(
        model_id=model_id,
        model_type=model_type,
        speaker_embeddings=None,
        optimum_threshold=optimum_threshold,
        genai_threshold=genai_threshold,
        tmp_path=tmp_path,
        execution_args=["--speech-voice", speech_voice, "--speech-language", speech_language],
    )


@pytest.mark.parametrize(
    ("model_id", "model_type", "speech_language", "optimum_threshold", "genai_threshold"),
    [
        # zh: GenAI has no Kokoro text front end, so WWB phonemizes with misaki and sends input_type=phonemes.
        # Neither --speech-voice nor --tts-eval-whisper-model is passed: --speech-language zh selects the zh voice and
        # the multilingual whisper model (the content score is a CER).
        # ja is implemented the same way but not run here: it needs misaki + pyopenjtalk-plus, and the --hf
        # reference arm additionally needs a MeCab dictionary (unidic-lite) for Kokoro's cutlet backend.
        ("hexgrad/Kokoro-82M", "speech-generation", "zh", 0.90, 0.90),
    ],
)
def test_tts_kokoro_phoneme_language(
    model_id, model_type, speech_language, optimum_threshold, genai_threshold, tmp_path
):
    if sys.platform == "darwin":
        pytest.xfail("CVS-187265")

    run_test(
        model_id=model_id,
        model_type=model_type,
        speaker_embeddings=None,
        optimum_threshold=optimum_threshold,
        genai_threshold=genai_threshold,
        tmp_path=tmp_path,
        execution_args=["--speech-language", speech_language],
    )


def test_tts_speecht5_default_speaker_embeddings(tmp_path):
    if sys.platform == "darwin":
        pytest.xfail("Ticket 184323")
    model_id = "microsoft/speecht5_tts"
    model_type = "speech-generation"
    run_test(
        model_id=model_id,
        model_type=model_type,
        speaker_embeddings=None,
        optimum_threshold=0.90,
        genai_threshold=0.90,
        tmp_path=tmp_path,
    )

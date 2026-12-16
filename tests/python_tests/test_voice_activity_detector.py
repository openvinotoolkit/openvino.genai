# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
import functools
import hashlib
import json
import math
import pathlib
import shutil

import datasets
import numpy as np
import openvino as ov
import openvino_genai as ov_genai
import pytest
from huggingface_hub import snapshot_download

from utils.atomic_download import AtomicDownloadManager
from utils.constants import get_ov_cache_converted_models_dir
from utils.export import export_with_genai_cli
from utils.network import retry_request

pytestmark = pytest.mark.automatic_speech_recognition

# Generated offline with FunASR in fixed mode (see data/fsmn_vad/generate_fsmn_vad_reference.py).
REFERENCE = json.loads(
    (pathlib.Path(__file__).parent / "data/fsmn_vad/fsmn_vad_reference.json").read_text(encoding="utf-8")
)
CASES = {case["id"]: case for case in REFERENCE["cases"]}
SAMPLE_RATE = 16000


@functools.lru_cache()
def fsmn_model_dir() -> pathlib.Path:
    source = REFERENCE["source"]
    model_dir = get_ov_cache_converted_models_dir() / f"fsmn_vad_{source['revision']}"

    def export(temp_dir: pathlib.Path) -> None:
        checkpoint = pathlib.Path(
            retry_request(
                lambda: snapshot_download(
                    source["model"],
                    revision=source["revision"],
                    allow_patterns=["model.pt", "am.mvn", "config.yaml", "configuration.json"],
                )
            )
        )
        assert hashlib.sha256((checkpoint / "model.pt").read_bytes()).hexdigest() == source["model_pt_sha256"]
        export_with_genai_cli(str(checkpoint), temp_dir)

    AtomicDownloadManager(model_dir).execute(export)
    return model_dir


@functools.lru_cache()
def recording() -> np.ndarray:
    audio = REFERENCE["audio"]
    dataset_path = retry_request(
        lambda: snapshot_download(audio["dataset"], repo_type="dataset", revision=audio["revision"])
    )
    dataset = datasets.load_dataset(dataset_path, audio["config"], split=audio["split"])
    gap = np.zeros(audio["gap_samples"], dtype=np.float32)
    samples = np.concatenate(
        [
            part
            for index in audio["utterances"]
            for part in (np.asarray(dataset[index]["audio"]["array"], dtype=np.float32), gap)
        ]
    )
    assert hashlib.sha256(samples.tobytes()).hexdigest() == audio["sha256"], "LibriSpeech dummy audio changed"
    return samples


def case_audio(case: dict) -> np.ndarray:
    return recording()[case["first_sample"] : case["first_sample"] + case["num_samples"]]


def expected_timestamps(case: dict) -> list[tuple[float, float]]:
    return [(start / SAMPLE_RATE, end / SAMPLE_RATE) for start, end in case["segments"]]


def as_tuples(results) -> list[list[tuple[float, float]]]:
    return [[(timestamp.start_ts, timestamp.end_ts) for timestamp in timestamps] for timestamps in results]


@pytest.fixture(scope="module")
def detector() -> ov_genai.VAD:
    return ov_genai.VAD(fsmn_model_dir(), "CPU")


@pytest.mark.parametrize("case", REFERENCE["cases"], ids=lambda case: case["id"])
def test_matches_funasr_fixed_mode(detector, case):
    results = detector.get_speech_timestamps(case_audio(case), **case["config"])
    assert as_tuples(results) == [expected_timestamps(case)]


def test_repeated_calls(detector):
    unconfigured = CASES["open_segment_at_end"]
    configured = CASES["max_single_segment_3000"]

    first = detector.get_speech_timestamps(case_audio(unconfigured))
    cut = detector.get_speech_timestamps(case_audio(configured), **configured["config"])
    second = detector.get_speech_timestamps(case_audio(unconfigured))

    assert as_tuples(first) == [expected_timestamps(unconfigured)]
    assert as_tuples(cut) == [expected_timestamps(configured)]
    assert as_tuples(second) == [expected_timestamps(unconfigured)]


@pytest.mark.parametrize("num_samples", [0, 399])
def test_audio_shorter_than_one_frame(detector, num_samples):
    # FunASR returns [] for empty audio but raises for 1-399 samples.
    assert detector.get_speech_timestamps(recording()[16000 : 16000 + num_samples]) == [[]]


@pytest.mark.parametrize(
    "properties,error,message",
    [
        ({"threshold": 0.5}, TypeError, "incompatible function arguments"),
        ({"max_single_segment_time_ms": 3000.5}, TypeError, "incompatible function arguments"),
        ({"max_end_silence_time_ms": 2**63}, RuntimeError, "max_end_silence_time_ms must not exceed"),
        ({"max_single_segment_time_ms": 2**63}, RuntimeError, "max_single_segment_time_ms must not exceed"),
        ({"speech_noise_threshold": math.nan}, RuntimeError, "speech_noise_threshold must be finite"),
    ],
    ids=["unsupported_property", "fractional_duration", "max_end_silence", "max_single_segment", "nan_threshold"],
)
def test_rejects_invalid_properties(detector, properties, error, message):
    with pytest.raises(error, match=message):
        detector.get_speech_timestamps(case_audio(CASES["one_second"]), **properties)


@pytest.mark.parametrize("property_name", ["max_end_silence_time_ms", "max_single_segment_time_ms"])
def test_accepts_largest_duration(detector, property_name):
    assert detector.get_speech_timestamps([], **{property_name: 2**63 - 1}) == [[]]


def test_rejects_non_finite_audio(detector):
    audio = case_audio(CASES["one_second"]).copy()
    audio[100] = math.inf
    with pytest.raises(RuntimeError, match="finite"):
        detector.get_speech_timestamps(audio)


@pytest.mark.parametrize(
    "config_text",
    [None, '{"model_type": "whisper"}', "{", '{"model_type": 5}', "{}"],
    ids=["no_config_json", "other_model_type", "malformed_json", "non_string_model_type", "missing_model_type"],
)
def test_rejects_unsupported_model_directory(tmp_path, config_text):
    if config_text is not None:
        (tmp_path / "config.json").write_text(config_text, encoding="utf-8")
    with pytest.raises(RuntimeError, match="Unsupported voice activity detector model") as error:
        ov_genai.VAD(tmp_path, "CPU")
    assert "config.json" in str(error.value)


def test_rejects_segmentation_config_at_construction(tmp_path):
    with pytest.raises(RuntimeError, match=r"max_single_segment_time_ms is a get_speech_timestamps\(\) property"):
        ov_genai.VAD(tmp_path, "AUTO", max_single_segment_time_ms=3000)


def test_rejects_dynamic_cache_shape(tmp_path):
    for name in ("config.json", "am.mvn"):
        shutil.copy(fsmn_model_dir() / name, tmp_path / name)
    model = ov.Core().read_model(fsmn_model_dir() / "openvino_model.xml")
    model.reshape({"in_cache0": ov.PartialShape([1, 128, -1, 1])})
    ov.save_model(model, tmp_path / "openvino_model.xml", compress_to_fp16=False)
    with pytest.raises(RuntimeError, match="port 'in_cache0'"):
        ov_genai.VAD(tmp_path, "CPU")

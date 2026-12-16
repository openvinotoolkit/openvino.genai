# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Offline utility for manually regenerating the committed FSMN-VAD reference JSON with FunASR in fixed mode.
# Reference environment: funasr==1.4.16, torch==2.14.0, torchaudio==2.11.0.
# CI never runs this script; test_voice_activity_detector.py compares GenAI against the committed JSON.

import hashlib
import json
import pathlib
from importlib import metadata

import datasets
import numpy as np
from funasr import AutoModel
from funasr.models.fsmn_vad_streaming.model import FsmnVADStreaming
from huggingface_hub import snapshot_download

FUNASR_VERSION = "1.4.16"
MODEL = "funasr/fsmn-vad"
MODEL_REVISION = "df20e6b30c653645fa4ff125cacfcabd1020a669"
MODEL_PT_SHA256 = "b3be75be477f0780277f3bae0fe489f48718f585f3a6e45d7dd1fbb1a4255fc5"
DATASET = "hf-internal-testing/librispeech_asr_dummy"
DATASET_CONFIG = "clean"
DATASET_SPLIT = "validation"
DATASET_REVISION = "5be91486e11a2d616f4ec5db8d3fd248585ac07a"
UTTERANCES = [0, 1, 2, 3]
GAP_SAMPLES = 16000
DEFAULT_CONFIG = {"max_end_silence_time_ms": 800, "max_single_segment_time_ms": 60000, "speech_noise_threshold": 0.6}
CASES = [
    {"id": "defaults", "first_sample": 0, "num_samples": None, "config": {}},
    {"id": "max_end_silence_300", "first_sample": 0, "num_samples": None, "config": {"max_end_silence_time_ms": 300}},
    {
        "id": "max_single_segment_3000",
        "first_sample": 0,
        "num_samples": None,
        "config": {"max_single_segment_time_ms": 3000},
    },
    {
        "id": "speech_noise_threshold_0_8",
        "first_sample": 0,
        "num_samples": None,
        "config": {"speech_noise_threshold": 0.8},
    },
    # Offset chosen so that resetting the FSMN caches between 1000-frame inference blocks changes the segments.
    {"id": "block_carry", "first_sample": 153600, "num_samples": None, "config": {}},
    {"id": "one_frame", "first_sample": 16000, "num_samples": 400, "config": {}},
    {"id": "one_second", "first_sample": 16000, "num_samples": 16000, "config": {}},
    # Exercises final-frame handling across blocks while a speech segment is still open.
    {"id": "open_segment_at_end", "first_sample": 0, "num_samples": 187920, "config": {}},
]
# Silence probabilities closer than this to a speech decision boundary could flip between PyTorch and OpenVINO.
MIN_DECISION_MARGIN = 1e-4


def recording():
    dataset_path = snapshot_download(DATASET, repo_type="dataset", revision=DATASET_REVISION)
    dataset = datasets.load_dataset(dataset_path, DATASET_CONFIG, split=DATASET_SPLIT)
    gap = np.zeros(GAP_SAMPLES, dtype=np.float32)
    return np.concatenate(
        [part for index in UTTERANCES for part in (np.asarray(dataset[index]["audio"]["array"], dtype=np.float32), gap)]
    )


def silence_probabilities(model, samples, config):
    probabilities = []
    original = FsmnVADStreaming.ComputeScores

    def compute_scores(self, feats, cache=None):
        original(self, feats, cache=cache)
        probabilities.append(cache["stats"].scores[0, -feats.shape[1] :, 0].detach().cpu().numpy().copy())

    FsmnVADStreaming.ComputeScores = compute_scores
    try:
        result = model.generate(
            input=samples,
            max_end_silence_time=config["max_end_silence_time_ms"],
            speech_noise_thres=config["speech_noise_threshold"],
            dynamic_silence=False,
            disable_pbar=True,
        )
    finally:
        FsmnVADStreaming.ComputeScores = original
    return result[0]["value"], np.concatenate(probabilities)


if __name__ == "__main__":
    assert metadata.version("funasr") == FUNASR_VERSION
    model_dir = pathlib.Path(snapshot_download(MODEL, revision=MODEL_REVISION))
    assert hashlib.sha256((model_dir / "model.pt").read_bytes()).hexdigest() == MODEL_PT_SHA256
    audio = recording()

    models = {}
    cases = []
    for case in CASES:
        samples = audio[case["first_sample"] :][: case["num_samples"]]
        config = {**DEFAULT_CONFIG, **case["config"]}
        max_single = config["max_single_segment_time_ms"]
        if max_single not in models:
            models[max_single] = AutoModel(
                model=str(model_dir), disable_update=True, device="cpu", max_single_segment_time=max_single
            )
        segments_ms, probabilities = silence_probabilities(models[max_single], samples, config)
        speech_boundary = (1.0 - config["speech_noise_threshold"]) / 2.0
        margin = float(np.abs(probabilities - speech_boundary).min())
        assert margin >= MIN_DECISION_MARGIN, (case["id"], margin)
        segments = [[start * 16, end * 16] for start, end in segments_ms]
        cases.append(
            {
                "id": case["id"],
                "first_sample": case["first_sample"],
                "num_samples": int(samples.size),
                "config": case["config"],
                "min_decision_margin": margin,
                "segments": segments,
            }
        )

    reference = {
        "source": {
            "funasr": FUNASR_VERSION,
            "torch": metadata.version("torch"),
            "torchaudio": metadata.version("torchaudio"),
            "reference": "funasr.AutoModel generate(max_end_silence_time=..., dynamic_silence=False)",
            "model": MODEL,
            "revision": MODEL_REVISION,
            "model_pt_sha256": MODEL_PT_SHA256,
        },
        "audio": {
            "dataset": DATASET,
            "config": DATASET_CONFIG,
            "split": DATASET_SPLIT,
            "revision": DATASET_REVISION,
            "utterances": UTTERANCES,
            "gap_samples": GAP_SAMPLES,
            "num_samples": int(audio.size),
            "sha256": hashlib.sha256(audio.tobytes()).hexdigest(),
        },
        "cases": cases,
    }
    out_path = pathlib.Path(__file__).parent / "fsmn_vad_reference.json"
    out_path.write_text(json.dumps(reference, indent=2) + "\n", encoding="utf-8")

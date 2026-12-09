# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import json
import math
import types
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from whowhatbench.speech_recognition_evaluator import SpeechRecognitionEvaluator
from whowhatbench.utils import AUDIO_SAMPLING_RATE, DEFAULT_NUM_SAMPLES, load_audio_dataset


def _write_wav(path, sr=16000, duration_sec=0.1, stereo=False, amplitude=0.5):
    path.parent.mkdir(parents=True, exist_ok=True)
    n_samples = int(sr * duration_sec)
    t = np.arange(n_samples, dtype=np.float32) / sr
    wave = amplitude * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
    if stereo:
        wave = np.stack([wave, -wave], axis=1)
    sf.write(str(path), wave, sr)
    return path


def _make_args(dataset=None, dataset_field=None, split=None, num_samples=None):
    return types.SimpleNamespace(
        dataset=dataset,
        dataset_field=dataset_field,
        split=split,
        num_samples=num_samples,
    )


def test_load_local_csv_default_field_and_resampling(tmp_path):
    clips_dir = tmp_path / "clips"
    _write_wav(clips_dir / "clip_a.wav", sr=16000, duration_sec=0.1, stereo=False)
    _write_wav(clips_dir / "clip_b.wav", sr=48000, duration_sec=0.1, stereo=True)

    csv_path = tmp_path / "samples.csv"
    pd.DataFrame({"audio": ["clips/clip_a.wav", "clips/clip_b.wav"]}).to_csv(csv_path, index=False)

    result = load_audio_dataset(_make_args(dataset=str(csv_path)))

    assert result["prompts"] == ["clips/clip_a.wav", "clips/clip_b.wav"]
    assert len(result["audio"]) == 2
    assert result["audio"][0].shape == (int(AUDIO_SAMPLING_RATE * 0.1),)
    assert result["audio"][0].dtype == np.float32
    # Stereo opposite-phase 48 kHz signal downmixes to ~0 and resamples to 16 kHz.
    assert result["audio"][1].shape == (int(AUDIO_SAMPLING_RATE * 0.1),)
    assert math.isclose(float(np.abs(result["audio"][1]).max()), 0.0, abs_tol=1e-3)


def test_load_local_csv_custom_dataset_field_and_num_samples(tmp_path):
    _write_wav(tmp_path / "first.wav")
    _write_wav(tmp_path / "second.wav")

    csv_path = tmp_path / "custom.csv"
    pd.DataFrame({"clip_path": ["first.wav", "second.wav"], "transcript": ["hi", "bye"]}).to_csv(csv_path, index=False)

    result = load_audio_dataset(_make_args(dataset=str(csv_path), dataset_field="clip_path", num_samples=1))

    assert result["prompts"] == ["first.wav"]
    assert len(result["audio"]) == 1


@pytest.mark.parametrize("suffix", [".json", ".jsonl"])
def test_load_local_json_and_jsonl_formats(tmp_path, suffix):
    rel_clip = _write_wav(tmp_path / "nested" / "rel.wav")
    abs_clip = _write_wav(tmp_path / "abs_dir" / "abs.wav")
    assert rel_clip.is_file() and abs_clip.is_file()

    records = [
        {"wav": "nested/rel.wav"},
        {"wav": str(abs_clip)},
    ]
    dataset_path = tmp_path / f"manifest{suffix}"
    if suffix == ".json":
        dataset_path.write_text(json.dumps(records), encoding="utf-8")
    else:
        dataset_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    result = load_audio_dataset(_make_args(dataset=str(dataset_path), dataset_field="wav"))

    assert result["prompts"] == ["nested/rel.wav", "abs.wav"]
    assert len(result["audio"]) == 2
    assert all(arr.dtype == np.float32 for arr in result["audio"])


def test_load_local_json_nested_audio_dict_and_split_slice(tmp_path):
    _write_wav(tmp_path / "a.wav")
    _write_wav(tmp_path / "b.wav")

    json_path = tmp_path / "nested_audio.json"
    json_path.write_text(
        json.dumps([{"audio": {"path": "a.wav"}}, {"audio": {"path": "b.wav"}}]),
        encoding="utf-8",
    )

    result = load_audio_dataset(_make_args(dataset=str(json_path), split="train[:1]"))

    assert result["prompts"] == ["a.wav"]
    assert len(result["audio"]) == 1


def test_load_local_dataset_missing_file_raises(tmp_path):
    missing = tmp_path / "does_not_exist.csv"
    with pytest.raises(FileNotFoundError, match="Local dataset file not found"):
        load_audio_dataset(_make_args(dataset=str(missing)))


def test_load_local_dataset_missing_field_raises(tmp_path):
    _write_wav(tmp_path / "a.wav")
    csv_path = tmp_path / "bad_col.csv"
    pd.DataFrame({"wav_file": ["a.wav"]}).to_csv(csv_path, index=False)

    with pytest.raises(ValueError, match="Field 'audio' not found.*wav_file"):
        load_audio_dataset(_make_args(dataset=str(csv_path)))


def test_load_local_dataset_missing_audio_file_raises(tmp_path):
    csv_path = tmp_path / "missing_clip.csv"
    pd.DataFrame({"audio": ["missing.wav"]}).to_csv(csv_path, index=False)

    with pytest.raises(FileNotFoundError, match="does not exist"):
        load_audio_dataset(_make_args(dataset=str(csv_path)))


def test_load_local_dataset_empty_audio_entry_raises(tmp_path):
    csv_path = tmp_path / "empty_entry.csv"
    pd.DataFrame({"audio": [""]}).to_csv(csv_path, index=False)

    with pytest.raises(ValueError, match="Invalid audio path at row 0"):
        load_audio_dataset(_make_args(dataset=str(csv_path)))


def test_load_local_audio_dataset_integrates_with_evaluator(tmp_path):
    _write_wav(tmp_path / "one.wav")
    _write_wav(tmp_path / "two.wav")
    json_path = tmp_path / "eval.json"
    json_path.write_text(json.dumps([{"audio": "one.wav"}, {"audio": "two.wav"}]), encoding="utf-8")

    test_data = load_audio_dataset(_make_args(dataset=str(json_path)))

    class _FakeTranscriber:
        def __init__(self, outputs):
            self._outputs = iter(outputs)

        def transcribe(self, audio, max_new_tokens):
            assert audio.dtype == np.float32
            return next(self._outputs)

    evaluator = SpeechRecognitionEvaluator(
        base_model=_FakeTranscriber(["hello world", "good morning"]),
        test_data=test_data,
        max_new_tokens=32,
    )
    _, aggregate = evaluator.score(_FakeTranscriber(["hello world", "good evening"]))
    assert list(evaluator.gt_data["prompts"]) == ["one.wav", "two.wav"]
    assert math.isclose(aggregate["similarity"].iloc[0], 0.75)


def test_load_hub_dataset_preserves_streaming_behavior(tmp_path, monkeypatch):
    wav_path = _write_wav(tmp_path / "hub_sample.wav")

    fake_stream = Mock()
    fake_stream.cast_column.return_value = fake_stream
    fake_stream.take.return_value = [{"audio": {"path": str(wav_path), "bytes": None}}]
    load_mock = Mock(return_value=fake_stream)
    monkeypatch.setattr("datasets.load_dataset", load_mock)

    result = load_audio_dataset(_make_args(dataset="org/asr-ds,en", split="test"))

    load_mock.assert_called_once_with(path="org/asr-ds", name="en", split="test", streaming=True)
    fake_stream.take.assert_called_once_with(DEFAULT_NUM_SAMPLES)
    assert result["prompts"] == ["hub_sample.wav"]
    assert len(result["audio"]) == 1

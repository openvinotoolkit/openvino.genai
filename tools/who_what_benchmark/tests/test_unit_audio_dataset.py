# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import json
import types
from unittest.mock import Mock

import datasets
import numpy as np
import pandas as pd
import pytest
import soundfile as sf
from whowhatbench.speech_recognition_evaluator import SpeechRecognitionEvaluator
from whowhatbench.utils import AUDIO_SAMPLING_RATE, load_audio_dataset


def _args(dataset, dataset_field=None, num_samples=None, split=None):
    return types.SimpleNamespace(
        dataset=dataset,
        dataset_field=dataset_field,
        num_samples=num_samples,
        split=split,
    )


def _write_wav(path, sampling_rate=AUDIO_SAMPLING_RATE, channels=1, duration_s=0.05):
    num_frames = int(sampling_rate * duration_s)
    t = np.arange(num_frames, dtype=np.float32) / sampling_rate
    wave = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
    if channels == 2:
        wave = np.stack([wave, -wave], axis=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wave, sampling_rate)
    return path


def test_load_local_csv_resolves_relative_and_absolute_paths_and_resamples(tmp_path):
    clips_dir = tmp_path / "clips"
    mono_wav = _write_wav(clips_dir / "mono.wav", sampling_rate=16000, channels=1)
    stereo_wav = _write_wav(tmp_path / "outside" / "stereo.wav", sampling_rate=48000, channels=2)
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame({"audio": ["clips/mono.wav", str(stereo_wav)]}).to_csv(manifest, index=False)

    result = load_audio_dataset(_args(str(manifest)))

    assert result["prompts"] == ["mono.wav", "stereo.wav"]
    assert len(result["audio"]) == 2
    assert result["audio"][0].dtype == np.float32
    assert result["audio"][0].ndim == 1
    assert result["audio"][0].shape == (800,)
    assert result["audio"][1].dtype == np.float32
    assert result["audio"][1].ndim == 1
    assert result["audio"][1].shape == (800,)
    # Equal-and-opposite stereo channels cancel to silence when downmixed to mono.
    assert np.allclose(result["audio"][1], 0.0, atol=1e-4)
    assert mono_wav.is_file()


def test_load_local_csv_respects_custom_dataset_field_and_num_samples(tmp_path):
    clip = _write_wav(tmp_path / "first.wav")
    manifest = tmp_path / "custom.csv"
    pd.DataFrame({"audio_path": [clip.name, "missing_second.wav"]}).to_csv(manifest, index=False)

    result = load_audio_dataset(_args(str(manifest), dataset_field="audio_path", num_samples=1))

    assert result["prompts"] == ["first.wav"]
    assert len(result["audio"]) == 1


def test_load_local_csv_with_default_text_field_uses_audio_column(tmp_path):
    clip = _write_wav(tmp_path / "sample.wav")
    manifest = tmp_path / "default_field.csv"
    pd.DataFrame({"audio": [clip.name]}).to_csv(manifest, index=False)

    result = load_audio_dataset(_args(str(manifest), dataset_field="text"))

    assert result["prompts"] == ["sample.wav"]
    assert len(result["audio"]) == 1


def test_load_local_json_array_and_jsonl(tmp_path):
    clip_a = _write_wav(tmp_path / "audio" / "a.wav")
    clip_b = _write_wav(tmp_path / "audio" / "b.wav")

    json_manifest = tmp_path / "dataset.json"
    json_manifest.write_text(
        json.dumps([{"audio": "audio/a.wav"}, {"audio": str(clip_b)}]),
        encoding="utf-8",
    )
    jsonl_manifest = tmp_path / "dataset.jsonl"
    jsonl_manifest.write_text(
        "\n".join(json.dumps({"clip": p}) for p in (str(clip_a), "audio/b.wav")) + "\n",
        encoding="utf-8",
    )

    json_result = load_audio_dataset(_args(str(json_manifest)))
    jsonl_result = load_audio_dataset(_args(str(jsonl_manifest), dataset_field="clip"))

    assert json_result["prompts"] == ["a.wav", "b.wav"]
    assert jsonl_result["prompts"] == ["a.wav", "b.wav"]
    assert all(wave.dtype == np.float32 for wave in json_result["audio"] + jsonl_result["audio"])


def test_load_local_csv_does_not_coerce_na_string_to_nan(tmp_path):
    manifest = tmp_path / "na.csv"
    manifest.write_text("audio\nNA\n", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="NA"):
        load_audio_dataset(_args(str(manifest)))


@pytest.mark.parametrize(
    "filename, content, match",
    [
        ("empty.csv", "audio\n", "contains no records"),
        ("empty.json", "[]", "contains no records"),
        ("empty.jsonl", "\n   \n", "contains no records"),
        ("wrong_col.csv", "path\nclip.wav\n", "must contain column 'audio'"),
        ("wrong_key.json", '[{"path": "clip.wav"}]', "missing field 'audio'"),
        ("non_dict.json", '["clip.wav"]', "expected an object"),
        ("blank.csv", 'audio\n"   "\n', "non-empty string"),
        ("non_string.json", '[{"audio": 123}]', "non-empty string"),
    ],
)
def test_load_local_audio_dataset_validation_errors(tmp_path, filename, content, match):
    manifest = tmp_path / filename
    manifest.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match=match):
        load_audio_dataset(_args(str(manifest)))


def test_load_local_audio_dataset_missing_manifest_and_missing_audio_raise(tmp_path):
    missing_manifest = tmp_path / "does_not_exist.csv"
    with pytest.raises(FileNotFoundError, match="does_not_exist.csv"):
        load_audio_dataset(_args(str(missing_manifest)))

    manifest = tmp_path / "broken.json"
    manifest.write_text(json.dumps([{"audio": "nope.wav"}]), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="nope.wav"):
        load_audio_dataset(_args(str(manifest)))


def test_load_audio_dataset_keeps_hf_hub_streaming_path(tmp_path, monkeypatch):
    clip = _write_wav(tmp_path / "hub_clip.wav")

    class _FakeDataset:
        def cast_column(self, field, spec):
            assert field == "audio"
            return self

        def take(self, n):
            assert n == 1
            return [{"audio": {"path": str(clip), "bytes": None}}]

    fake_load = Mock(return_value=_FakeDataset())
    monkeypatch.setattr(datasets, "load_dataset", fake_load)

    result = load_audio_dataset(_args("org/fake_asr,en", num_samples=1, split="test"))

    fake_load.assert_called_once_with(path="org/fake_asr", name="en", split="test", streaming=True)
    assert result["prompts"] == ["hub_clip.wav"]
    assert len(result["audio"]) == 1


def test_local_audio_dataset_integrates_with_speech_recognition_evaluator(tmp_path):
    _write_wav(tmp_path / "one.wav")
    _write_wav(tmp_path / "two.wav")
    manifest = tmp_path / "eval.json"
    manifest.write_text(json.dumps([{"audio": "one.wav"}, {"audio": "two.wav"}]), encoding="utf-8")

    data = load_audio_dataset(_args(str(manifest)))

    class _FakeTranscriber:
        def __init__(self, outputs):
            self._outputs = iter(outputs)

        def transcribe(self, audio, max_new_tokens):
            assert audio.dtype == np.float32
            assert max_new_tokens == 16
            return next(self._outputs)

    evaluator = SpeechRecognitionEvaluator(
        base_model=_FakeTranscriber(["hello world", "good morning"]),
        test_data=data,
        max_new_tokens=16,
    )
    _, summary = evaluator.score(_FakeTranscriber(["hello world", "good evening"]))

    assert summary["similarity"].iloc[0] == pytest.approx(0.75)

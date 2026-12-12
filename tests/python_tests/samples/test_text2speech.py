# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess  # nosec B404
import sys
import tempfile
import wave
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from conftest import SAMPLES_PY_DIR, SAMPLES_CPP_DIR, SAMPLES_C_DIR, SAMPLES_JS_DIR
from test_utils import run_sample
from utils.constants import get_ov_cache_converted_models_dir
from utils.kokoro_test_assets import prepare_tiny_g2p_model_path
from utils.kokoro_test_assets import prepare_tiny_g2p_ov_path
from utils.kokoro_test_assets import prepare_tiny_kokoro_model_path
from utils.kokoro_test_assets import prepare_tiny_kokoro_ov_path

rng = np.random.default_rng(34231)
SKIP_KOKORO_ON_MACOS = pytest.mark.skipif(
    sys.platform == "darwin",
    reason="CVS-201390: Kokoro TTS produces all NaN on MacOS",
)


def compare_speech_audio(
    cpp_output: Path,
    python_output: Path,
    c_output: Path,
    sample_rate: int,
    deterministic: bool,
    js_output: Path | None = None,
):
    waveforms = {}
    outputs = [("C++", cpp_output), ("Python", python_output), ("C", c_output)]
    if js_output is not None:
        outputs.append(("JS", js_output))

    for name, output in outputs:
        audio, rate = sf.read(output, dtype="float32")
        assert rate == sample_rate, f"{name} sample rate differs from {sample_rate}"
        assert audio.ndim == 1 and audio.size > 0, f"{name} must produce nonempty mono audio"
        assert np.max(np.abs(audio)) > 1e-4, f"{name} must produce non-silent audio"
        waveforms[name] = audio

    for first, second in combinations(waveforms.keys(), 2):
        first_audio, second_audio = waveforms[first], waveforms[second]
        if deterministic:
            assert first_audio.shape == second_audio.shape, f"{first} and {second} audio lengths differ"
            np.testing.assert_array_equal(first_audio.view(np.uint32), second_audio.view(np.uint32))
        else:
            # SpeechT5 waveforms and lengths vary between independent runs.
            assert 0.5 <= first_audio.size / second_audio.size <= 2.0, (
                f"{first} and {second} audio durations differ substantially"
            )


@pytest.fixture(scope="module")
def tiny_kokoro_ov_path() -> Path:
    converted_models_dir = get_ov_cache_converted_models_dir()
    tiny_kokoro_model_path = prepare_tiny_kokoro_model_path(converted_models_dir)
    return prepare_tiny_kokoro_ov_path(converted_models_dir, tiny_kokoro_model_path)


@pytest.fixture(scope="module")
def tiny_g2p_ov_path() -> Path:
    converted_models_dir = get_ov_cache_converted_models_dir()
    tiny_g2p_model_path = prepare_tiny_g2p_model_path(converted_models_dir)
    return prepare_tiny_g2p_ov_path(converted_models_dir, tiny_g2p_model_path)


@pytest.fixture(scope="module")
def tiny_kokoro_speaker_embedding_file_path(tiny_kokoro_ov_path: Path) -> str:
    voice_bin_path = tiny_kokoro_ov_path / "voices" / "tiny_voice.bin"
    if not voice_bin_path.exists():
        raise FileNotFoundError(f"Missing tiny Kokoro speaker embedding file at {voice_bin_path}")
    return str(voice_bin_path)


@pytest.fixture(scope="module", params=[1, 2], ids=["mono", "stereo"])
def qwen3_reference_audio_wav_path(tmp_path_factory, request) -> str:
    channels = request.param
    samples = 24_000
    timeline = np.arange(samples, dtype=np.float32) / np.float32(samples)
    left = 0.12 * np.sin(2.0 * np.pi * 220.0 * timeline) + 0.05 * np.sin(2.0 * np.pi * 440.0 * timeline + 0.4)

    if channels == 1:
        waveform = left
    else:
        right = 0.10 * np.sin(2.0 * np.pi * 260.0 * timeline + 0.2) + 0.04 * np.sin(2.0 * np.pi * 520.0 * timeline)
        waveform = np.stack((left, right), axis=1)

    output_dir = tmp_path_factory.mktemp("qwen3_tts_ref_audio")
    wav_path = output_dir / f"reference_24k_{channels}ch.wav"
    pcm = np.asarray(np.clip(waveform, -1.0, 1.0) * 32767.0, dtype=np.int16)
    with wave.open(str(wav_path), "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(2)
        wav_file.setframerate(24_000)
        wav_file.writeframes(pcm.tobytes())
    return str(wav_path)


class TestTextToSpeechSample:
    def setup_class(self):
        # Create temporary binary file containing speaker embedding
        self.temp_speaker_embedding_file = tempfile.NamedTemporaryFile(delete=False, suffix=".bin")
        # Generate 512 random float32 values
        data = rng.random(512, dtype=np.float32)
        # Write to file
        data.tofile(self.temp_speaker_embedding_file)
        self.temp_speaker_embedding_file.close()

    def teardown_class(self):
        # Remove temporary file
        if os.path.exists(self.temp_speaker_embedding_file.name):
            os.remove(self.temp_speaker_embedding_file.name)

    @pytest.mark.speech_generation
    @pytest.mark.samples
    @pytest.mark.parametrize("convert_model", ["tiny-random-SpeechT5ForTextToSpeech"], indirect=True)
    @pytest.mark.parametrize("input_prompt", ["Hello everyone"])
    def test_sample_text_to_speech(self, convert_model, input_prompt, tmp_path: Path):
        # Example: text2speech spt5_model_dir "Hello everyone" --speaker_embedding_file_path xvector.bin
        # Run C++ sample
        cpp_sample = SAMPLES_CPP_DIR / 'text2speech'
        cpp_command = [cpp_sample, convert_model, input_prompt, self.temp_speaker_embedding_file.name]
        cpp_dir = tmp_path / "cpp"
        cpp_dir.mkdir()
        cpp_result = run_sample(cpp_command, cwd=str(cpp_dir))

        # Run Python sample
        py_script = SAMPLES_PY_DIR / "speech_generation/text2speech.py"
        py_command = [sys.executable, py_script, convert_model, input_prompt,
                      "--speaker_embedding_file_path", self.temp_speaker_embedding_file.name]
        python_dir = tmp_path / "python"
        python_dir.mkdir()
        py_result = run_sample(py_command, cwd=str(python_dir))

        # Run C sample
        c_output = tmp_path / "c_output_audio.wav"
        c_command = [
            SAMPLES_C_DIR / "text2speech_c",
            convert_model,
            input_prompt,
            self.temp_speaker_embedding_file.name,
            c_output,
        ]
        run_sample(c_command)
        compare_speech_audio(cpp_dir / "output_audio.wav", python_dir / "output_audio.wav", c_output, 16000, False)

        # Run JS sample
        js_script = SAMPLES_JS_DIR / "speech_generation/text2speech.js"
        js_command = [
            "node",
            js_script,
            convert_model,
            input_prompt,
            "--speaker_embedding",
            self.temp_speaker_embedding_file.name,
        ]
        js_result = run_sample(js_command)

        assert "Text successfully converted to audio file" in cpp_result.stdout, (
            "C++ sample text2speech must be successfully completed"
        )
        assert "Text successfully converted to audio file" in py_result.stdout, (
            "Python sample text2speech must be successfully completed"
        )
        assert "Text successfully converted to audio file" in js_result.stdout, (
            "JS sample text2speech must be successfully completed"
        )

    @SKIP_KOKORO_ON_MACOS
    @pytest.mark.speech_generation
    @pytest.mark.samples
    @pytest.mark.parametrize("input_prompt", ["Hello, and welcome to speech generation using OpenVINO GenAI."])
    def test_sample_text_to_speech_kokoro(
        self,
        tiny_kokoro_ov_path: Path,
        tiny_kokoro_speaker_embedding_file_path: str,
        input_prompt: str,
        tmp_path: Path,
    ):
        # Run C++ sample with Kokoro model + language + explicit speaker embedding.
        cpp_sample = SAMPLES_CPP_DIR / "text2speech"
        cpp_command = [
            cpp_sample,
            str(tiny_kokoro_ov_path),
            input_prompt,
            tiny_kokoro_speaker_embedding_file_path,
            "--language",
            "en-us",
        ]
        cpp_dir = tmp_path / "cpp"
        cpp_dir.mkdir()
        cpp_result = run_sample(cpp_command, cwd=str(cpp_dir))

        # Run Python sample with the same Kokoro assets.
        py_script = SAMPLES_PY_DIR / "speech_generation/text2speech.py"
        py_command = [
            sys.executable,
            py_script,
            str(tiny_kokoro_ov_path),
            input_prompt,
            "--speaker_embedding_file_path",
            tiny_kokoro_speaker_embedding_file_path,
            "--language",
            "en-us",
        ]
        python_dir = tmp_path / "python"
        python_dir.mkdir()
        py_result = run_sample(py_command, cwd=str(python_dir))

        # Run C sample
        c_output = tmp_path / "c_output_audio.wav"
        c_command = [
            SAMPLES_C_DIR / "text2speech_c",
            str(tiny_kokoro_ov_path),
            input_prompt,
            tiny_kokoro_speaker_embedding_file_path,
            c_output,
        ]
        run_sample(c_command)

        js_script = SAMPLES_JS_DIR / "speech_generation/text2speech.js"
        js_output = tmp_path / "js_output_audio.wav"
        js_command = [
            "node",
            js_script,
            str(tiny_kokoro_ov_path),
            input_prompt,
            "--speaker_embedding_file_path",
            tiny_kokoro_speaker_embedding_file_path,
            "--language",
            "en-us",
            "--output",
            str(js_output),
        ]
        js_result = run_sample(js_command)

        compare_speech_audio(
            cpp_dir / "output_audio.wav",
            python_dir / "output_audio.wav",
            c_output,
            24000,
            True,
            js_output=js_output,
        )

        assert "Text successfully converted to audio file" in cpp_result.stdout, (
            "C++ Kokoro text2speech sample must be successfully completed"
        )
        assert "Text successfully converted to audio file" in py_result.stdout, (
            "Python Kokoro text2speech sample must be successfully completed"
        )
        assert "Text successfully converted to audio file" in js_result.stdout, (
            "JS Kokoro text2speech sample must be successfully completed"
        )

    @SKIP_KOKORO_ON_MACOS
    @pytest.mark.speech_generation
    @pytest.mark.samples
    def test_c_batch_text_to_speech_kokoro(
        self,
        tiny_kokoro_ov_path: Path,
        tiny_kokoro_speaker_embedding_file_path: str,
        tmp_path: Path,
    ):
        outputs = [tmp_path / "first.wav", tmp_path / "second.wav"]
        command = [
            SAMPLES_C_DIR / "text2speech_c",
            "--batch",
            str(tiny_kokoro_ov_path),
            "Hello from OpenVINO GenAI.",
            "This is a second speech sample.",
            tiny_kokoro_speaker_embedding_file_path,
            *outputs,
            "--speed",
            "1.1",
        ]
        result = run_sample(command)
        assert "Generated 2 speech waveform(s)" in result.stdout
        assert "Applied speech speed: 1.1" in result.stdout
        assert "Metrics: " in result.stdout

        waveforms = []
        for output in outputs:
            audio, rate = sf.read(output, dtype="float32")
            assert rate == 24000
            assert audio.ndim == 1 and audio.size > 0
            assert np.all(np.isfinite(audio))
            assert np.max(np.abs(audio)) > 1e-4
            waveforms.append(audio)
        assert waveforms[0].shape != waveforms[1].shape or not np.array_equal(*waveforms)

    @SKIP_KOKORO_ON_MACOS
    @pytest.mark.speech_generation
    @pytest.mark.samples
    def test_sample_kokoro_phonemize_fallback(
        self,
        tiny_kokoro_ov_path: Path,
        tiny_g2p_ov_path: Path,
        tiny_kokoro_speaker_embedding_file_path: str,
    ):
        fallback_prompt = "Vellorin traded copperchimes for rainmint at Candlehaven."

        # Run dedicated C++ fallback sample.
        cpp_sample = SAMPLES_CPP_DIR / "kokoro_phonemize_fallback"
        cpp_command = [
            cpp_sample,
            str(tiny_kokoro_ov_path),
            fallback_prompt,
            "--speaker_embedding_file_path",
            tiny_kokoro_speaker_embedding_file_path,
            "--language",
            "en-us",
            "--phonemize_fallback_model_dir",
            str(tiny_g2p_ov_path),
        ]
        cpp_result = run_sample(cpp_command)

        # Run dedicated Python fallback sample.
        py_script = SAMPLES_PY_DIR / "speech_generation/kokoro_phonemize_fallback.py"
        py_command = [
            sys.executable,
            py_script,
            str(tiny_kokoro_ov_path),
            fallback_prompt,
            "--speaker_embedding_file_path",
            tiny_kokoro_speaker_embedding_file_path,
            "--language",
            "en-us",
            "--phonemize_fallback_model_dir",
            str(tiny_g2p_ov_path),
        ]
        py_result = run_sample(py_command)

        assert "[Info] Saved:" in cpp_result.stdout, "C++ Kokoro fallback sample must save output WAV"
        assert "Phonemize fallback: OpenVINO model" in cpp_result.stdout, (
            "C++ Kokoro fallback sample should report OpenVINO fallback mode"
        )
        assert "OpenVINO fallback" in py_result.stdout, (
            "Python Kokoro fallback sample should report OpenVINO fallback mode"
        )

    @pytest.mark.speech_generation
    @pytest.mark.samples
    @pytest.mark.parametrize("convert_model", ["tiny-random-SpeechT5ForTextToSpeech"], indirect=True)
    @pytest.mark.parametrize("input_prompt", ["Test text to speech without speaker embedding file"])
    def test_sample_text_to_speech_no_speaker_embedding_file(self, convert_model, input_prompt, tmp_path: Path):
        # Run C++ sample
        # Example: text2speech spt5_model_dir "Hello everyone" --speaker_embedding_file_path xvector.bin
        cpp_sample = SAMPLES_CPP_DIR / 'text2speech'
        cpp_command = [cpp_sample, convert_model, input_prompt]
        cpp_dir = tmp_path / "cpp"
        cpp_dir.mkdir()
        cpp_result = run_sample(cpp_command, cwd=str(cpp_dir))

        # Run Python sample
        py_script = SAMPLES_PY_DIR / "speech_generation/text2speech.py"
        py_command = [sys.executable, py_script, convert_model, input_prompt]
        python_dir = tmp_path / "python"
        python_dir.mkdir()
        py_result = run_sample(py_command, cwd=str(python_dir))

        # Run C sample
        c_output = tmp_path / "c_output_audio.wav"
        c_command = [SAMPLES_C_DIR / "text2speech_c", convert_model, input_prompt, "-", c_output]
        run_sample(c_command)
        compare_speech_audio(cpp_dir / "output_audio.wav", python_dir / "output_audio.wav", c_output, 16000, False)

        # Run JS sample
        js_script = SAMPLES_JS_DIR / "speech_generation/text2speech.js"
        js_command = ["node", js_script, convert_model, input_prompt]
        js_result = run_sample(js_command)

        assert "Text successfully converted to audio file" in cpp_result.stdout, (
            "C++ sample text2speech must be successfully completed"
        )
        assert "Text successfully converted to audio file" in py_result.stdout, (
            "Python sample text2speech must be successfully completed"
        )
        assert "Text successfully converted to audio file" in js_result.stdout, (
            "JS sample text2speech must be successfully completed"
        )

    @pytest.mark.speech_generation
    @pytest.mark.qwen3_tts
    @pytest.mark.samples
    @pytest.mark.parametrize(
        "convert_model",
        ["tiny-random-qwen3-tts"],
        indirect=True,
    )
    def test_sample_qwen3_tts_base_xvector_and_icl_save_reuse(
        self,
        convert_model,
        qwen3_reference_audio_wav_path: str,
        tmp_path: Path,
    ):
        prompt = "Hello from OpenVINO GenAI Qwen3 Base sample."
        ref_text = "This is a tiny random reference transcript for ICL reuse testing."
        seed = "42"

        run_dir = tmp_path / "qwen3_tts_base_sample"
        run_dir.mkdir(parents=True, exist_ok=True)
        cpp_speaker_embedding_path = run_dir / "cpp_speaker_embedding.bin"
        py_speaker_embedding_path = run_dir / "py_speaker_embedding.bin"
        c_speaker_embedding_path = run_dir / "c_speaker_embedding.bin"
        js_speaker_embedding_path = run_dir / "js_speaker_embedding.bin"
        cpp_ref_codes_path = run_dir / "cpp_ref_codes.bin"
        py_ref_codes_path = run_dir / "py_ref_codes.bin"
        c_ref_codes_path = run_dir / "c_ref_codes.bin"
        js_ref_codes_path = run_dir / "js_ref_codes.bin"

        cpp_xvector_wav = run_dir / "cpp_xvector.wav"
        py_xvector_wav = run_dir / "py_xvector.wav"
        c_xvector_wav = run_dir / "c_xvector.wav"
        js_xvector_wav = run_dir / "js_xvector.wav"
        cpp_xvector_reuse_wav = run_dir / "cpp_xvector_reuse.wav"
        py_xvector_reuse_wav = run_dir / "py_xvector_reuse.wav"
        c_xvector_reuse_wav = run_dir / "c_xvector_reuse.wav"
        js_xvector_reuse_wav = run_dir / "js_xvector_reuse.wav"
        cpp_icl_wav = run_dir / "cpp_icl.wav"
        py_icl_wav = run_dir / "py_icl.wav"
        c_icl_wav = run_dir / "c_icl.wav"
        js_icl_wav = run_dir / "js_icl.wav"
        cpp_icl_reuse_wav = run_dir / "cpp_icl_reuse.wav"
        py_icl_reuse_wav = run_dir / "py_icl_reuse.wav"
        c_icl_reuse_wav = run_dir / "c_icl_reuse.wav"
        js_icl_reuse_wav = run_dir / "js_icl_reuse.wav"
        generated_wav_paths = [
            cpp_xvector_wav,
            py_xvector_wav,
            c_xvector_wav,
            js_xvector_wav,
            cpp_xvector_reuse_wav,
            py_xvector_reuse_wav,
            c_xvector_reuse_wav,
            js_xvector_reuse_wav,
            cpp_icl_wav,
            py_icl_wav,
            c_icl_wav,
            js_icl_wav,
            cpp_icl_reuse_wav,
            py_icl_reuse_wav,
            c_icl_reuse_wav,
            js_icl_reuse_wav,
        ]

        cpp_sample = SAMPLES_CPP_DIR / "qwen3_tts"
        c_sample = SAMPLES_C_DIR / "qwen3_tts_c"
        py_script = SAMPLES_PY_DIR / "speech_generation/qwen3_tts.py"
        js_script = SAMPLES_JS_DIR / "speech_generation/qwen3_tts.js"

        cpp_xvector_first = run_sample(
            [
                cpp_sample,
                "base",
                convert_model,
                prompt,
                "--ref_audio_wav_path",
                qwen3_reference_audio_wav_path,
                "--language",
                "english",
                "--max_new_tokens",
                "32",
                "--seed",
                seed,
                "--output_wav_path",
                str(cpp_xvector_wav),
                "--save_speaker_embedding_file_path",
                str(cpp_speaker_embedding_path),
            ]
        )
        py_xvector_first = run_sample(
            [
                sys.executable,
                py_script,
                "base",
                convert_model,
                prompt,
                "--ref_audio_wav_path",
                qwen3_reference_audio_wav_path,
                "--language",
                "english",
                "--max_new_tokens",
                "32",
                "--seed",
                seed,
                "--output_wav_path",
                str(py_xvector_wav),
                "--save_speaker_embedding_file_path",
                str(py_speaker_embedding_path),
            ]
        )
        c_xvector_first = run_sample(
            [
                c_sample,
                "base",
                convert_model,
                prompt,
                "--ref_audio_wav_path",
                qwen3_reference_audio_wav_path,
                "--language",
                "english",
                "--max_new_tokens",
                "32",
                "--seed",
                seed,
                "--output_wav_path",
                str(c_xvector_wav),
                "--save_speaker_embedding_file_path",
                str(c_speaker_embedding_path),
            ]
        )
        js_xvector_first = run_sample(
            [
                "node",
                js_script,
                "base",
                convert_model,
                prompt,
                "--ref_audio_wav_path",
                qwen3_reference_audio_wav_path,
                "--language",
                "english",
                "--max_new_tokens",
                "32",
                "--seed",
                seed,
                "--output_wav_path",
                str(js_xvector_wav),
                "--save_speaker_embedding_file_path",
                str(js_speaker_embedding_path),
            ]
        )

        cpp_xvector_reuse = run_sample(
            [
                cpp_sample,
                "base",
                convert_model,
                prompt,
                "--speaker_embedding_file_path",
                str(cpp_speaker_embedding_path),
                "--language",
                "english",
                "--max_new_tokens",
                "32",
                "--seed",
                seed,
                "--output_wav_path",
                str(cpp_xvector_reuse_wav),
            ]
        )
        py_xvector_reuse = run_sample(
            [
                sys.executable,
                py_script,
                "base",
                convert_model,
                prompt,
                "--speaker_embedding_file_path",
                str(py_speaker_embedding_path),
                "--language",
                "english",
                "--max_new_tokens",
                "32",
                "--seed",
                seed,
                "--output_wav_path",
                str(py_xvector_reuse_wav),
            ]
        )
        c_xvector_reuse = run_sample(
            [
                c_sample,
                "base",
                convert_model,
                prompt,
                "--speaker_embedding_file_path",
                str(c_speaker_embedding_path),
                "--language",
                "english",
                "--max_new_tokens",
                "32",
                "--seed",
                seed,
                "--output_wav_path",
                str(c_xvector_reuse_wav),
            ]
        )
        js_xvector_reuse = run_sample(
            [
                "node",
                js_script,
                "base",
                convert_model,
                prompt,
                "--speaker_embedding_file_path",
                str(js_speaker_embedding_path),
                "--language",
                "english",
                "--max_new_tokens",
                "32",
                "--seed",
                seed,
                "--output_wav_path",
                str(js_xvector_reuse_wav),
            ]
        )

        cpp_icl_first = run_sample(
            [
                cpp_sample,
                "base",
                convert_model,
                prompt,
                "--ref_audio_wav_path",
                qwen3_reference_audio_wav_path,
                "--ref_text",
                ref_text,
                "--language",
                "english",
                "--max_new_tokens",
                "32",
                "--seed",
                seed,
                "--output_wav_path",
                str(cpp_icl_wav),
                "--save_speaker_embedding_file_path",
                str(cpp_speaker_embedding_path),
                "--save_ref_codec_ids_file_path",
                str(cpp_ref_codes_path),
            ]
        )
        py_icl_first = run_sample(
            [
                sys.executable,
                py_script,
                "base",
                convert_model,
                prompt,
                "--ref_audio_wav_path",
                qwen3_reference_audio_wav_path,
                "--ref_text",
                ref_text,
                "--language",
                "english",
                "--max_new_tokens",
                "32",
                "--seed",
                seed,
                "--output_wav_path",
                str(py_icl_wav),
                "--save_speaker_embedding_file_path",
                str(py_speaker_embedding_path),
                "--save_ref_codec_ids_file_path",
                str(py_ref_codes_path),
            ]
        )
        c_icl_first = run_sample(
            [
                c_sample,
                "base",
                convert_model,
                prompt,
                "--ref_audio_wav_path",
                qwen3_reference_audio_wav_path,
                "--ref_text",
                ref_text,
                "--language",
                "english",
                "--max_new_tokens",
                "32",
                "--seed",
                seed,
                "--output_wav_path",
                str(c_icl_wav),
                "--save_speaker_embedding_file_path",
                str(c_speaker_embedding_path),
                "--save_ref_codec_ids_file_path",
                str(c_ref_codes_path),
            ]
        )
        js_icl_first = run_sample(
            [
                "node",
                js_script,
                "base",
                convert_model,
                prompt,
                "--ref_audio_wav_path",
                qwen3_reference_audio_wav_path,
                "--ref_text",
                ref_text,
                "--language",
                "english",
                "--max_new_tokens",
                "32",
                "--seed",
                seed,
                "--output_wav_path",
                str(js_icl_wav),
                "--save_speaker_embedding_file_path",
                str(js_speaker_embedding_path),
                "--save_ref_codec_ids_file_path",
                str(js_ref_codes_path),
            ]
        )

        cpp_icl_reuse = run_sample(
            [
                cpp_sample,
                "base",
                convert_model,
                prompt,
                "--speaker_embedding_file_path",
                str(cpp_speaker_embedding_path),
                "--ref_text",
                ref_text,
                "--ref_codec_ids_file_path",
                str(cpp_ref_codes_path),
                "--language",
                "english",
                "--max_new_tokens",
                "32",
                "--seed",
                seed,
                "--output_wav_path",
                str(cpp_icl_reuse_wav),
            ]
        )
        py_icl_reuse = run_sample(
            [
                sys.executable,
                py_script,
                "base",
                convert_model,
                prompt,
                "--speaker_embedding_file_path",
                str(py_speaker_embedding_path),
                "--ref_text",
                ref_text,
                "--ref_codec_ids_file_path",
                str(py_ref_codes_path),
                "--language",
                "english",
                "--max_new_tokens",
                "32",
                "--seed",
                seed,
                "--output_wav_path",
                str(py_icl_reuse_wav),
            ]
        )
        c_icl_reuse = run_sample(
            [
                c_sample,
                "base",
                convert_model,
                prompt,
                "--speaker_embedding_file_path",
                str(c_speaker_embedding_path),
                "--ref_text",
                ref_text,
                "--ref_codec_ids_file_path",
                str(c_ref_codes_path),
                "--language",
                "english",
                "--max_new_tokens",
                "32",
                "--seed",
                seed,
                "--output_wav_path",
                str(c_icl_reuse_wav),
            ]
        )
        js_icl_reuse = run_sample(
            [
                "node",
                js_script,
                "base",
                convert_model,
                prompt,
                "--speaker_embedding_file_path",
                str(js_speaker_embedding_path),
                "--ref_text",
                ref_text,
                "--ref_codec_ids_file_path",
                str(js_ref_codes_path),
                "--language",
                "english",
                "--max_new_tokens",
                "32",
                "--seed",
                seed,
                "--output_wav_path",
                str(js_icl_reuse_wav),
            ]
        )

        for result in [
            cpp_xvector_first,
            py_xvector_first,
            c_xvector_first,
            js_xvector_first,
            cpp_xvector_reuse,
            py_xvector_reuse,
            c_xvector_reuse,
            js_xvector_reuse,
            cpp_icl_first,
            py_icl_first,
            c_icl_first,
            js_icl_first,
            cpp_icl_reuse,
            py_icl_reuse,
            c_icl_reuse,
            js_icl_reuse,
        ]:
            assert "Text successfully converted to audio file" in result.stdout

        for result in [
            cpp_xvector_first,
            py_xvector_first,
            c_xvector_first,
            js_xvector_first,
            cpp_icl_first,
            py_icl_first,
            c_icl_first,
            js_icl_first,
        ]:
            assert "Saved speaker embedding" in result.stdout

        for result in [cpp_icl_first, py_icl_first, c_icl_first, js_icl_first]:
            assert "Saved reference codes" in result.stdout

        for speaker_embedding_path in [
            cpp_speaker_embedding_path,
            py_speaker_embedding_path,
            c_speaker_embedding_path,
            js_speaker_embedding_path,
        ]:
            assert os.path.exists(speaker_embedding_path), (
                f"Speaker embedding artifact should exist: {speaker_embedding_path}"
            )
        for ref_codes_path in [cpp_ref_codes_path, py_ref_codes_path, c_ref_codes_path, js_ref_codes_path]:
            assert os.path.exists(ref_codes_path), f"Reference codes artifact should exist: {ref_codes_path}"
        for wav_path in generated_wav_paths:
            assert os.path.exists(wav_path), f"Generated WAV output should exist: {wav_path}"

        compare_speech_audio(cpp_xvector_wav, py_xvector_wav, c_xvector_wav, 24000, True, js_output=js_xvector_wav)
        compare_speech_audio(
            cpp_xvector_reuse_wav,
            py_xvector_reuse_wav,
            c_xvector_reuse_wav,
            24000,
            True,
            js_output=js_xvector_reuse_wav,
        )
        compare_speech_audio(cpp_icl_wav, py_icl_wav, c_icl_wav, 24000, True, js_output=js_icl_wav)
        compare_speech_audio(
            cpp_icl_reuse_wav, py_icl_reuse_wav, c_icl_reuse_wav, 24000, True, js_output=js_icl_reuse_wav
        )
        for original, reused in (
            (cpp_xvector_wav, cpp_xvector_reuse_wav),
            (py_xvector_wav, py_xvector_reuse_wav),
            (c_xvector_wav, c_xvector_reuse_wav),
            (js_xvector_wav, js_xvector_reuse_wav),
            (cpp_icl_wav, cpp_icl_reuse_wav),
            (py_icl_wav, py_icl_reuse_wav),
            (c_icl_wav, c_icl_reuse_wav),
            (js_icl_wav, js_icl_reuse_wav),
        ):
            original_audio, _ = sf.read(original, dtype="float32")
            reused_audio, _ = sf.read(reused, dtype="float32")
            assert original_audio.shape == reused_audio.shape, f"{original} and {reused} audio lengths differ"
            np.testing.assert_allclose(original_audio, reused_audio, rtol=1e-4, atol=1e-5)

    @pytest.mark.speech_generation
    @pytest.mark.qwen3_tts
    @pytest.mark.samples
    @pytest.mark.parametrize(
        "convert_model",
        ["tiny-random-qwen3-tts-customvoice"],
        ids=["qwen3_tts_customvoice"],
        indirect=True,
    )
    @pytest.mark.parametrize(
        "case_name,prompt,speaker,language,instruct",
        [
            (
                "english_with_instruct",
                "Hello from Qwen3 custom voice sample test.",
                "serena",
                "english",
                "Speak with clear articulation and a friendly, professional tone.",
            ),
            (
                "multilingual_no_instruct",
                "今天阳光很好，愿你一切顺利。",
                "Eric",
                "Chinese",
                None,
            ),
        ],
        ids=["english", "multilingual"],
    )
    def test_sample_qwen3_tts_customvoice(
        self,
        convert_model,
        case_name: str,
        prompt: str,
        speaker: str,
        language: str,
        instruct: str | None,
        tmp_path: Path,
    ):
        seed = "42"

        run_dir = tmp_path / f"qwen3_tts_customvoice_sample_{case_name}"
        run_dir.mkdir(parents=True, exist_ok=True)
        cpp_output_wav = run_dir / "cpp_customvoice.wav"
        py_output_wav = run_dir / "py_customvoice.wav"
        c_output_wav = run_dir / "c_customvoice.wav"
        js_output_wav = run_dir / "js_customvoice.wav"

        cpp_sample = SAMPLES_CPP_DIR / "qwen3_tts"
        c_sample = SAMPLES_C_DIR / "qwen3_tts_c"
        cpp_command = [
            cpp_sample,
            "customvoice",
            convert_model,
            prompt,
            "--speaker",
            speaker,
            "--language",
            language,
            "--max_new_tokens",
            "32",
            "--seed",
            seed,
            "--output_wav_path",
            str(cpp_output_wav),
        ]
        if instruct:
            cpp_command.extend(["--instruct", instruct])
        cpp_result = run_sample(cpp_command)

        py_script = SAMPLES_PY_DIR / "speech_generation/qwen3_tts.py"
        py_command = [
            sys.executable,
            py_script,
            "customvoice",
            convert_model,
            prompt,
            "--speaker",
            speaker,
            "--language",
            language,
            "--max_new_tokens",
            "32",
            "--seed",
            seed,
            "--output_wav_path",
            str(py_output_wav),
        ]
        if instruct:
            py_command.extend(["--instruct", instruct])
        py_result = run_sample(py_command)

        c_command = [
            c_sample,
            "customvoice",
            convert_model,
            prompt,
            "--speaker",
            speaker,
            "--language",
            language,
            "--max_new_tokens",
            "32",
            "--seed",
            seed,
            "--output_wav_path",
            str(c_output_wav),
        ]
        if instruct:
            c_command.extend(["--instruct", instruct])
        c_result = run_sample(c_command)

        js_script = SAMPLES_JS_DIR / "speech_generation/qwen3_tts.js"
        js_command = [
            "node",
            js_script,
            "customvoice",
            convert_model,
            prompt,
            "--speaker",
            speaker,
            "--language",
            language,
            "--max_new_tokens",
            "32",
            "--seed",
            seed,
            "--output_wav_path",
            str(js_output_wav),
        ]
        if instruct:
            js_command.extend(["--instruct", instruct])
        js_result = run_sample(js_command)

        assert "Text successfully converted to audio file" in cpp_result.stdout
        assert "Text successfully converted to audio file" in py_result.stdout
        assert "Text successfully converted to audio file" in c_result.stdout
        assert "Text successfully converted to audio file" in js_result.stdout

        compare_speech_audio(cpp_output_wav, py_output_wav, c_output_wav, 24000, True, js_output=js_output_wav)

    @pytest.mark.speech_generation
    @pytest.mark.qwen3_tts
    @pytest.mark.samples
    @pytest.mark.parametrize(
        "convert_model",
        ["tiny-random-qwen3-tts-voicedesign"],
        indirect=True,
    )
    def test_sample_qwen3_tts_voice_design(self, convert_model, tmp_path: Path):
        prompt = "Hello from Qwen3 voice design sample test."
        instruct = "Some voice design instruct prompt"
        seed = "42"

        run_dir = tmp_path / "qwen3_tts_voice_design_sample"
        run_dir.mkdir(parents=True, exist_ok=True)
        cpp_output_wav = run_dir / "cpp_voice_design.wav"
        py_output_wav = run_dir / "py_voice_design.wav"
        c_output_wav = run_dir / "c_voice_design.wav"
        js_output_wav = run_dir / "js_voice_design.wav"

        cpp_sample = SAMPLES_CPP_DIR / "qwen3_tts"
        c_sample = SAMPLES_C_DIR / "qwen3_tts_c"
        cpp_command = [
            cpp_sample,
            "voice-design",
            convert_model,
            prompt,
            "--language",
            "english",
            "--instruct",
            instruct,
            "--max_new_tokens",
            "32",
            "--seed",
            seed,
            "--output_wav_path",
            str(cpp_output_wav),
        ]
        cpp_result = run_sample(cpp_command)

        py_script = SAMPLES_PY_DIR / "speech_generation/qwen3_tts.py"
        py_command = [
            sys.executable,
            py_script,
            "voice-design",
            convert_model,
            prompt,
            "--language",
            "english",
            "--instruct",
            instruct,
            "--max_new_tokens",
            "32",
            "--seed",
            seed,
            "--output_wav_path",
            str(py_output_wav),
        ]
        py_result = run_sample(py_command)

        c_command = [
            c_sample,
            "voice-design",
            convert_model,
            prompt,
            "--language",
            "english",
            "--instruct",
            instruct,
            "--max_new_tokens",
            "32",
            "--seed",
            seed,
            "--output_wav_path",
            str(c_output_wav),
        ]
        c_result = run_sample(c_command)

        js_script = SAMPLES_JS_DIR / "speech_generation/qwen3_tts.js"
        js_command = [
            "node",
            js_script,
            "voice-design",
            convert_model,
            prompt,
            "--language",
            "english",
            "--instruct",
            instruct,
            "--max_new_tokens",
            "32",
            "--seed",
            seed,
            "--output_wav_path",
            str(js_output_wav),
        ]
        js_result = run_sample(js_command)

        assert "Text successfully converted to audio file" in cpp_result.stdout
        assert "Text successfully converted to audio file" in py_result.stdout
        assert "Text successfully converted to audio file" in c_result.stdout
        assert "Text successfully converted to audio file" in js_result.stdout

        compare_speech_audio(cpp_output_wav, py_output_wav, c_output_wav, 24000, True, js_output=js_output_wav)

    @pytest.mark.speech_generation
    @pytest.mark.qwen3_tts
    @pytest.mark.samples
    @pytest.mark.parametrize(
        "convert_model,variant,variant_args",
        [
            ("tiny-random-qwen3-tts", "base", ()),
            ("tiny-random-qwen3-tts-customvoice", "customvoice", ("--speaker", "serena")),
            ("tiny-random-qwen3-tts-voicedesign", "voice-design", ("--instruct", "Speak calmly.")),
        ],
        ids=["base", "customvoice", "voice-design"],
        indirect=["convert_model"],
    )
    @pytest.mark.parametrize("sample_kind", ["python", "cpp", "c", "js"])
    @pytest.mark.parametrize("qwen3_reference_audio_wav_path", [1], ids=["mono"], indirect=True)
    def test_sample_qwen3_tts_sampling_options(
        self,
        convert_model,
        qwen3_reference_audio_wav_path: str,
        variant: str,
        variant_args: tuple[str, ...],
        sample_kind: str,
        tmp_path: Path,
    ):
        prompt = "Hello from OpenVINO GenAI Qwen3 sample."
        if sample_kind == "python":
            launcher = [sys.executable, SAMPLES_PY_DIR / "speech_generation/qwen3_tts.py"]
        elif sample_kind == "cpp":
            launcher = [SAMPLES_CPP_DIR / "qwen3_tts"]
        elif sample_kind == "c":
            launcher = [SAMPLES_C_DIR / "qwen3_tts_c"]
        else:
            launcher = ["node", SAMPLES_JS_DIR / "speech_generation/qwen3_tts.js"]

        if variant == "base":
            variant_args = ("--ref_audio_wav_path", qwen3_reference_audio_wav_path)

        def run_generation(output_name: str, *sampling_args: str) -> np.ndarray:
            output_wav = tmp_path / f"{output_name}.wav"
            run_sample(
                [
                    *launcher,
                    variant,
                    convert_model,
                    prompt,
                    *variant_args,
                    "--language",
                    "english",
                    "--max_new_tokens",
                    "32",
                    "--output_wav_path",
                    str(output_wav),
                    *sampling_args,
                ]
            )
            audio, sample_rate = sf.read(output_wav, dtype="float32")
            assert sample_rate == 24000
            assert audio.ndim == 1 and audio.size > 0
            assert np.isfinite(audio).all()
            return audio

        def sampling_args(do_sample: str, subtalker_dosample: str, seed: str = "7") -> tuple[str, ...]:
            return ("--do_sample", do_sample, "--subtalker_dosample", subtalker_dosample, "--seed", seed)

        greedy = run_generation("greedy_1", *sampling_args("false", "false"))
        np.testing.assert_array_equal(greedy, run_generation("greedy_2", *sampling_args("false", "false")))

        sampled = run_generation("sampled_seed_7_1", *sampling_args("true", "true"))
        np.testing.assert_array_equal(sampled, run_generation("sampled_seed_7_2", *sampling_args("true", "true")))

        do_sample_only = run_generation("do_sample_only", *sampling_args("true", "false"))
        assert not np.array_equal(do_sample_only, greedy)
        subtalker_dosample_only = run_generation("subtalker_dosample_only", *sampling_args("false", "true"))
        assert not np.array_equal(subtalker_dosample_only, greedy)
        another_seed = run_generation("sampled_seed_8", *sampling_args("true", "true", seed="8"))
        assert not np.array_equal(another_seed, sampled)

        for invalid_args in (
            ("--do_sample", "maybe"),
            ("--subtalker_dosample", "2"),
            ("--seed", "abc"),
        ):
            with pytest.raises(subprocess.CalledProcessError):
                run_generation("invalid", *invalid_args)

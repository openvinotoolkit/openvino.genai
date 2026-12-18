# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import os
import csv
import json
import pytest
import shutil
import sys
import wave
import numpy as np
import importlib.util
import types
from pathlib import Path
from unittest.mock import Mock

from test_utils import run_sample
from data.models import GGUF_MODEL_LIST
from utils.hugging_face import download_gguf_model
from utils.constants import get_ov_cache_converted_models_dir
from utils.kokoro_test_assets import prepare_tiny_kokoro_model_path
from utils.kokoro_test_assets import prepare_tiny_kokoro_ov_path
from utils.les_predictor import write_les_predictor
from conftest import SAMPLES_PY_DIR, convert_model, download_test_content

import re

convert_draft_model = convert_model
download_mask_image = download_test_content

# CPU ignores the LES predictor after reading it: checks that --les_predictor reaches the pipeline
les_predictor_path = write_les_predictor(get_ov_cache_converted_models_dir() / "les_predictor.safetensors")

image_generation_prompt = \
   "side profile centered painted portrait, Gandhi rolling a blunt, "\
   "Gloomhaven, matte painting concept art, art nouveau, "\
   "8K HD Resolution, beautifully background"
image_generation_json = [
    {"steps": 30, "width": 64, "height": 128, "guidance_scale": 1.0, "prompt": image_generation_prompt},
    {"steps": 4, "width": 64, "height": 32, "guidance_scale": 7.0, "prompt": image_generation_prompt}
]
image_generation_inpainting_json = [
    {
        "steps": 30,
        "width": 64,
        "height": 128,
        "guidance_scale": 1.0,
        "strength": "0.8",
        "media": "overture-creations.png",
        "prompt": image_generation_prompt,
        "mask_image": "overture-creations-mask.png",
    }
]
image_generation_i2i_json = [
    {
        "steps": 30,
        "width": 64,
        "height": 128,
        "guidance_scale": 1.0,
        "strength": "0.8",
        "media": "cat.png",
        "prompt": "cat wizard, gandalf, lord of the rings, detailed, fantasy, cute, adorable, Pixar, Disney, 8k",
    }
]
video_generation_json = [
    {
        "num_steps": "25",
        "width": 256,
        "height": 256,
        "guidance_scale": 3.0,
        "prompt": "A cat plays with ball on the christmas tree.",
        "negative_prompt": "worst quality, inconsistent motion, blurry, jittery, distorted",
        "num_frames": 9,
        "frame_rate": 25,
    }
]
llm_chat_json = [
    {
        "prompt": ["Tell me the plot of Mulan.", "Who is the main character?"],
    }
]
vlm_chat_json = [
    {
        "prompt": "What animal is this?",
        "media": [
            "cat.png",
        ],
    }
]

video_generation_i2v_json = [
    {
        "num_steps": "25",
        "width": 256,
        "height": 256,
        "guidance_scale": 3.0,
        "prompt": "The cat stretches, blinks, and slowly turns its head toward the camera while its tail sways.",
        "negative_prompt": "worst quality, inconsistent motion, blurry, jittery, distorted",
        "num_frames": 9,
        "frame_rate": 25,
        "media": "cat.png",
    }
]

VLM_DATASET_QUESTION = "Describe the image in details."


@pytest.fixture(scope="module")
def tiny_kokoro_ov_path() -> Path:
    converted_models_dir = get_ov_cache_converted_models_dir()
    tiny_kokoro_model_path = prepare_tiny_kokoro_model_path(converted_models_dir)
    return prepare_tiny_kokoro_ov_path(converted_models_dir, tiny_kokoro_model_path)


@pytest.fixture(scope="module")
def tiny_kokoro_speaker_embedding_file_path(tiny_kokoro_ov_path: Path) -> str:
    voice_bin_path = tiny_kokoro_ov_path / "voices" / "tiny_voice.bin"
    if not voice_bin_path.exists():
        raise FileNotFoundError(f"Missing tiny Kokoro speaker embedding file at {voice_bin_path}")
    return str(voice_bin_path)


@pytest.fixture(scope="module")
def qwen3_reference_audio_wav_path(tmp_path_factory) -> str:
    output_dir = tmp_path_factory.mktemp("qwen3_tts_ref_audio")
    wav_path = output_dir / "reference_24k.wav"
    _write_reference_wav(wav_path, 24000)
    return str(wav_path)


def _write_reference_wav(path: Path, sample_rate_hz: int, frequency_hz: float = 220.0) -> None:
    samples = sample_rate_hz
    timeline = np.arange(samples, dtype=np.float32) / np.float32(sample_rate_hz)
    waveform = 0.12 * np.sin(2.0 * np.pi * frequency_hz * timeline) + 0.05 * np.sin(
        2.0 * np.pi * (frequency_hz * 2.0) * timeline + 0.4
    )
    pcm = np.asarray(np.clip(waveform, -1.0, 1.0) * 32767.0, dtype=np.int16)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate_hz)
        wav_file.writeframes(pcm.tobytes())


@pytest.fixture(scope="module")
def qwen3_tts_base_prompt_file(tmp_path_factory) -> str:
    prompt_dir = tmp_path_factory.mktemp("qwen3_tts_base_prompt_file")
    _write_reference_wav(prompt_dir / "ref_0.wav", 24000, 220.0)
    _write_reference_wav(prompt_dir / "ref_1.wav", 24000, 246.0)
    _write_reference_wav(prompt_dir / "ref_2.wav", 24000, 261.0)

    prompts = [
        {
            "prompt": "Hello OpenVINO GenAI from base prompt-file entry zero.",
            "speech_language": "English",
            "speech_ref_audio": "ref_0.wav",
            "speech_ref_text": "Reference transcript for the first entry.",
        },
        {
            "prompt": "Second entry uses ref audio but no reference text.",
            "speech_language": "Auto",
            "speech_ref_audio": "ref_1.wav",
        },
        {
            "prompt": "Third entry uses both reference audio and text again.",
            "speech_language": "English",
            "speech_ref_audio": "ref_2.wav",
            "speech_ref_text": "Reference transcript for the third entry.",
        },
    ]

    prompt_file_path = prompt_dir / "qwen3_tts_base_prompt_file.jsonl"
    with open(prompt_file_path, "w", encoding="utf-8") as prompt_file:
        for item in prompts:
            prompt_file.write(json.dumps(item) + "\n")
    return str(prompt_file_path)


@pytest.fixture(scope="module")
def qwen3_tts_customvoice_prompt_file(tmp_path_factory) -> str:
    prompt_dir = tmp_path_factory.mktemp("qwen3_tts_customvoice_prompt_file")
    prompts = [
        {
            "prompt": "CustomVoice entry with Serena, and no speech instruction.",
            "speech_language": "English",
            "speech_voice": "serena",
        },
        {
            "prompt": "CustomVoice entry with Ryan and also using speech instruction.",
            "speech_language": "Auto",
            "speech_voice": "Ryan",
            "speech_instruct": "Use a more energetic pace while keeping pronunciation precise.",
        },
    ]

    prompt_file_path = prompt_dir / "qwen3_tts_customvoice_prompt_file.jsonl"
    with open(prompt_file_path, "w", encoding="utf-8") as prompt_file:
        for item in prompts:
            prompt_file.write(json.dumps(item) + "\n")
    return str(prompt_file_path)


@pytest.fixture(scope="module")
def qwen3_tts_voicedesign_prompt_file(tmp_path_factory) -> str:
    prompt_dir = tmp_path_factory.mktemp("qwen3_tts_voicedesign_prompt_file")
    prompts = [
        {
            "prompt": "VoiceDesign entry one for a balanced narration style.",
            "speech_language": "English",
            "speech_instruct": "Female, mid-twenties, warm and articulate with medium tempo.",
        },
        {
            "prompt": "VoiceDesign entry two for a younger expressive style.",
            "speech_language": "Auto",
            "speech_instruct": "Male, late teens, confident and expressive with slightly faster pacing.",
        },
    ]

    prompt_file_path = prompt_dir / "qwen3_tts_voicedesign_prompt_file.jsonl"
    with open(prompt_file_path, "w", encoding="utf-8") as prompt_file:
        for item in prompts:
            prompt_file.write(json.dumps(item) + "\n")
    return str(prompt_file_path)


TEXT_DATASET_QUESTIONS = [
    "Why is the Sun yellow?",
    "What is OpenVINO?",
    "Tell me the plot of Mulan.",
]


@pytest.fixture(scope="module")
def text_dataset_dir(tmp_path_factory) -> str:
    # Local dataset directory: `datasets` takes the split name (train) from the file name
    dataset_dir = tmp_path_factory.mktemp("llm_bench_text_dataset")
    with open(dataset_dir / "train.jsonl", "w", encoding="utf-8") as dataset_file:
        for idx, question in enumerate(TEXT_DATASET_QUESTIONS):
            dataset_file.write(json.dumps({"id": idx, "question": question}) + "\n")
    return str(dataset_dir)


def optimum_supports_ltx2() -> bool:
    try:
        from optimum.intel.openvino.modeling_diffusion import OV_TEXT2VIDEO_PIPELINES_MAPPING
    except ImportError:
        return False
    return "ltx2" in OV_TEXT2VIDEO_PIPELINES_MAPPING


LTX2_OPTIMUM = pytest.mark.skipif(not optimum_supports_ltx2(), reason="optimum-intel without LTX-2 support")


class TestBenchmarkLLM:
    @pytest.mark.samples
    @pytest.mark.parametrize("convert_model", ["tiny-random-qwen2"], indirect=True)
    @pytest.mark.parametrize("batch_size", [1, 2])
    def test_python_tool_llm_benchmark_batch_decode_throughput(self, convert_model, batch_size, tmp_path):
        # GenAI decode durations are per token, so with batch_size > 1 the reported 2nd token latency
        # must still be per step (it can't be lower than the latency of one model infer) to get a correct throughput
        report = tmp_path / "report.json"
        benchmark_script = SAMPLES_PY_DIR / "llm_bench/benchmark.py"
        benchmark_py_command = [
            sys.executable,
            benchmark_script,
            "-m",
            convert_model,
            "-d",
            "cpu",
            "-n",
            "3",
            "-ic",
            "20",
            "-b",
            str(batch_size),
            "-p",
            "'The capital of France is'",
            "-rj",
            report,
        ]
        run_sample(benchmark_py_command)

        perfdata = json.loads(report.read_text(encoding="utf-8"))["perfdata"]
        for result in [*perfdata["results"][1:], perfdata["results_averaged"]]:
            assert result["second_avg_latency"] >= result["second_infer_avg_latency"]
            assert result["second_token_throughput"] == pytest.approx(
                batch_size * 1000 / result["second_avg_latency"], rel=0.001
            )

    @pytest.mark.samples
    @pytest.mark.parametrize("download_model, sample_args", [
        pytest.param("tiny-dummy-qwen2", ["-d", "cpu", "-n", "1", "-f", "pt", "-ic", "20"]),
    ], indirect=["download_model"])
    def test_python_tool_llm_benchmark_download_model(self, download_model, sample_args):
        # Run Python benchmark
        benchmark_script = SAMPLES_PY_DIR / 'llm_bench/benchmark.py'
        benchmark_py_command = [sys.executable, benchmark_script, "-m" , download_model] + sample_args
        run_sample(benchmark_py_command)


    @pytest.mark.samples
    @pytest.mark.parametrize(
        "convert_model, sample_args",
        [
            pytest.param("tiny-random-qwen2", ["-d", "cpu", "-n", "1", "-ic", "10", "--optimum"]),
            pytest.param("tiny-random-qwen2", ["-d", "cpu", "-n", "1", "-ic", "10", "--optimum", "--num_beams", "2"]),
            pytest.param("tiny-random-qwen2", ["-d", "cpu", "-n", "1", "-ic", "20", "--max_ngram_size", "3", "--num_assistant_tokens", "5", "-p", "'Why is the Sun yellow?'"]),
            pytest.param("tiny-random-llava", [ "-ic", "4", "-pf", SAMPLES_PY_DIR / "llm_bench/prompts/llava-1.5-7b.jsonl"]),
            pytest.param("tiny-random-llava", [ "-ic", "4", "--optimum", "-pf", SAMPLES_PY_DIR / "llm_bench/prompts/llava-1.5-7b.jsonl"]),
            pytest.param("tiny-random-latent-consistency", [ "-d", "cpu", "-n", "1", "--num_steps", "4", "--static_reshape", "-p", "'an astronaut riding a horse on mars'"]),
            pytest.param("tiny-random-latent-consistency", [ "-d", "cpu", "-n", "1", "--num_steps", "4", "--static_reshape", "-p", "'an astronaut riding a horse on mars'", "--optimum"]),
        ], indirect=["convert_model"])
    def test_python_tool_llm_benchmark_convert_model(self, convert_model, sample_args):
        # Run Python benchmark
        benchmark_script = SAMPLES_PY_DIR / 'llm_bench/benchmark.py'
        benchmark_py_command = [sys.executable, benchmark_script, "-m" , convert_model] + sample_args
        run_sample(benchmark_py_command)


    @pytest.mark.samples
    @pytest.mark.parametrize(
        "convert_model, sample_args",
        [
            pytest.param("tiny-random-llava", [ "-ic", "20", "--prompt", "'What is unusual on this image?'"]),
            pytest.param("tiny-random-llava", [ "-ic", "20", "--optimum", "--prompt", "'What is unusual on this image?'"]),
        ], indirect=["convert_model"])
    @pytest.mark.parametrize("download_test_content", ["cat"], indirect=True)
    def test_python_tool_llm_benchmark_convert_model_media(self, convert_model, download_test_content, sample_args):
        # Run Python benchmark
        benchmark_script = SAMPLES_PY_DIR / 'llm_bench/benchmark.py'
        benchmark_py_command = [sys.executable, benchmark_script, "-m" , convert_model, "--media", download_test_content]
        benchmark_py_command += sample_args
        run_sample(benchmark_py_command)


    @pytest.mark.samples
    @pytest.mark.parametrize(
        "convert_model, convert_draft_model, sample_args",
        [
            pytest.param("tiny-random-qwen2", "tiny-random-qwen2-int8", ["-d", "cpu", "--draft_device", "cpu", "-n", "1", "--assistant_confidence_threshold", "0.4", "-ic", "20"]),
            pytest.param("tiny-random-qwen2", "tiny-random-qwen2-int8", ["-d", "cpu", "--draft_device", "cpu", "-n", "1", "--num_assistant_tokens", "5", "-ic", "20"]),
        ],
        indirect=["convert_model", "convert_draft_model"],
    )
    @pytest.mark.parametrize("prompt", ["'Why is the Sun yellow?'"])
    def test_python_tool_llm_benchmark_speculative(self, convert_model, convert_draft_model, prompt, sample_args):
        """
        Test Speculative Decoding via GenAI
        """
        # Run Python benchmark
        benchmark_script = SAMPLES_PY_DIR / 'llm_bench/benchmark.py'
        benchmark_py_command = [sys.executable, benchmark_script, "-m" , convert_model, "--draft_model", convert_draft_model, "-p", prompt] + sample_args
        result = run_sample(benchmark_py_command)
        assert "Speculative decoding: draft tokens processed:" in result.stdout, (
            "Expected log message `Speculative decoding: draft tokens processed:` not found in output"
        )
        rates = re.findall(
            r"draft candidate tokens: (\d+), accepted by main model: (\d+), "
            r"rejected by main model: (\d+), acceptance rate: ([\d.]+)%, miss rate: ([\d.]+)%",
            result.stdout,
        )
        control_command = [sys.executable, benchmark_script, "-m", convert_model, "-p", prompt] + sample_args
        control = run_sample(control_command)
        assert "Speculative decoding:" not in control.stdout
        assert "Speculative decoding main model:" not in control.stdout
        assert "Speculative decoding draft model:" not in control.stdout
        assert len(rates) >= 2, "Expected numerical SD metrics for warm-up and measured generation"
        for candidates, accepted, rejected, acceptance, miss in rates:
            candidates, accepted, rejected = int(candidates), int(accepted), int(rejected)
            assert float(acceptance) == pytest.approx(accepted / candidates * 100 if candidates else 0, abs=0.01)
            assert float(miss) == pytest.approx(rejected / candidates * 100 if candidates else 0, abs=0.01)

    @pytest.mark.samples
    @pytest.mark.parametrize(
        "convert_model, convert_draft_model, sd_sample_args",
        [
            pytest.param("tiny-random-qwen3-layer10", "tiny-random-qwen3-eagle3", {"num_assistant_tokens": 5}),
            pytest.param(
                "tiny-random-qwen3-layer10",
                "tiny-random-qwen3-eagle3",
                {"num_assistant_tokens": 10, "branching_factor": 4, "tree_depth": 3},
            ),
        ],
        indirect=["convert_model", "convert_draft_model"],
    )
    def test_python_tool_llm_benchmark_sd_generation_config(
        self, convert_model, convert_draft_model, sd_sample_args, tmp_path
    ):
        """
        Test --sd_generation_config JSON file parsing for Speculative Decoding.
        Verifies that JSON config is parsed and applied with EAGLE3 draft model.
        """
        import json

        config_path = tmp_path / "sd_config.json"
        with open(config_path, "w") as f:
            json.dump(sd_sample_args, f)

        benchmark_script = SAMPLES_PY_DIR / "llm_bench/benchmark.py"
        benchmark_py_command = [
            sys.executable,
            benchmark_script,
            "-m",
            convert_model,
            "--draft_model",
            convert_draft_model,
            "-p",
            "Why is the Sun yellow?",
            "-d",
            "cpu",
            "--draft_device",
            "cpu",
            "-n",
            "1",
            "-ic",
            "20",
            "--sd_generation_config",
            str(config_path),
        ]
        result = run_sample(benchmark_py_command)
        assert "Speculative Decoding is activated" in result.stdout, (
            "Expected log message `Speculative Decoding is activated`not found in output"
        )
        assert "Speculative decoding: draft tokens processed:" in result.stdout, (
            "Expected log message `Speculative decoding: draft tokens processed:` not found in output"
        )

    @pytest.mark.samples
    @pytest.mark.parametrize(
        "convert_model, convert_draft_model",
        [
            pytest.param("tiny-random-qwen3-layer10", "tiny-random-qwen3-eagle3"),
        ],
        indirect=["convert_model", "convert_draft_model"],
    )
    def test_python_tool_llm_benchmark_sd_generation_config_json_string(self, convert_model, convert_draft_model):
        """
        Test --sd_generation_config with a JSON string argument (no filesystem I/O).
        """
        benchmark_script = SAMPLES_PY_DIR / "llm_bench/benchmark.py"
        benchmark_py_command = [
            sys.executable,
            benchmark_script,
            "-m",
            convert_model,
            "--draft_model",
            convert_draft_model,
            "-p",
            "Why is the Sun yellow?",
            "-d",
            "cpu",
            "--draft_device",
            "cpu",
            "-n",
            "1",
            "-ic",
            "20",
            "--sd_generation_config",
            '{"num_assistant_tokens": 6, "branching_factor": 2, "tree_depth": 3}',
        ]
        result = run_sample(benchmark_py_command)
        assert "Speculative Decoding is activated" in result.stdout, (
            "Expected log message `Speculative Decoding is activated`not found in output"
        )
        assert "Speculative decoding: draft tokens processed:" in result.stdout, (
            "Expected log message `Speculative decoding: draft tokens processed:` not found in output"
        )

    @pytest.mark.samples
    @pytest.mark.parametrize("sample_args",
        [
            ["-d", "cpu", "-n", "1", "--num_steps", "4", "--optimum"],
            ["-d", "cpu", "-n", "1", "--num_steps", "4"],
        ],
    )
    @pytest.mark.parametrize("convert_model", ["tiny-random-latent-consistency"], indirect=True)
    @pytest.mark.parametrize(
        "generate_llm_bench_input_generation_jsonl", [("image_generation.jsonl", image_generation_json)], indirect=True
    )
    def test_python_tool_llm_benchmark_jsonl(
        self, convert_model, generate_llm_bench_input_generation_jsonl, sample_args
    ):
        """
        Test Speculative Decoding via GenAI with JSONL input
        """
        # Run Python benchmark
        benchmark_script = SAMPLES_PY_DIR / 'llm_bench/benchmark.py'
        benchmark_py_command = [
            sys.executable,
            benchmark_script,
            "-m",
            convert_model,
            "-pf",
            generate_llm_bench_input_generation_jsonl,
        ] + sample_args
        run_sample(benchmark_py_command)


    @pytest.mark.samples
    @pytest.mark.parametrize("sample_args", [["-d", "cpu", "-n", "1", "--num_steps", "4"], ["-d", "cpu", "-n", "1", "--num_steps", "4", "--empty_lora"]])
    @pytest.mark.parametrize("convert_model", ["tiny-random-latent-consistency"], indirect=True)
    @pytest.mark.parametrize("download_model", ["tiny-random-latent-consistency-lora"], indirect=True)
    @pytest.mark.parametrize(
        "generate_llm_bench_input_generation_jsonl", [("image_generation.jsonl", image_generation_json)], indirect=True
    )
    def test_python_tool_llm_benchmark_jsonl_lora(
        self, request, convert_model, download_model, generate_llm_bench_input_generation_jsonl, sample_args
    ):
        model_name = request.node.callspec.params["download_model"]

        # Run Python benchmark
        benchmark_script = SAMPLES_PY_DIR / 'llm_bench/benchmark.py'
        benchmark_py_command = [
            sys.executable,
            benchmark_script,
            "-m",
            convert_model,
            "-pf",
            generate_llm_bench_input_generation_jsonl,
            "--lora",
            f"{download_model}/{model_name}.safetensors",
        ] + sample_args
        run_sample(benchmark_py_command)

    @pytest.mark.samples
    @pytest.mark.parametrize(
        "sample_args", [["-d", "cpu", "-n", "1", "--num_steps", "4", "--model-type", "image-inpainting"]]
    )
    @pytest.mark.parametrize("convert_model", ["tiny-random-latent-consistency"], indirect=True)
    @pytest.mark.parametrize("download_test_content", ["overture-creations.png"], indirect=True)
    @pytest.mark.parametrize("download_mask_image", ["overture-creations-mask.png"], indirect=True)
    @pytest.mark.parametrize(
        "generate_llm_bench_input_generation_jsonl",
        [("image_generation_inpainting.jsonl", image_generation_inpainting_json)],
        indirect=True,
    )
    def test_python_tool_llm_benchmark_inpainting(
        self,
        convert_model,
        download_test_content,
        download_mask_image,
        generate_llm_bench_input_generation_jsonl,
        sample_args,
    ):
        # to use the relative media and mask_image paths
        os.chdir(os.path.dirname(download_test_content))

        # Run Python benchmark
        benchmark_script = SAMPLES_PY_DIR / 'llm_bench/benchmark.py'
        benchmark_py_command = [
            sys.executable,
            benchmark_script,
            "-m",
            convert_model,
            "-pf",
            generate_llm_bench_input_generation_jsonl,
        ] + sample_args
        run_sample(benchmark_py_command)

    @pytest.mark.samples
    @pytest.mark.parametrize(
        "sample_args", [["-d", "cpu", "-n", "1", "--num_steps", "4", "--model-type", "image-to-image"]]
    )
    @pytest.mark.parametrize("convert_model", ["tiny-random-latent-consistency"], indirect=True)
    @pytest.mark.parametrize("download_test_content", ["cat.png"], indirect=True)
    @pytest.mark.parametrize(
        "generate_llm_bench_input_generation_jsonl",
        [("image_generation_i2i.jsonl", image_generation_i2i_json)],
        indirect=True,
    )
    def test_python_tool_llm_benchmark_i2i(
        self, convert_model, download_test_content, generate_llm_bench_input_generation_jsonl, sample_args
    ):
        # to use the relative media and mask_image paths
        os.chdir(os.path.dirname(download_test_content))

        # Run Python benchmark
        benchmark_script = SAMPLES_PY_DIR / 'llm_bench/benchmark.py'
        benchmark_py_command = [
            sys.executable,
            benchmark_script,
            "-m",
            convert_model,
            "-pf",
            generate_llm_bench_input_generation_jsonl,
        ] + sample_args
        run_sample(benchmark_py_command)


    @pytest.mark.samples
    @pytest.mark.parametrize("sample_args", [
        ["-d", "cpu", "-n", "1", "-p", "'Why is the Sun yellow?'"],
        ["-d", "cpu", "-n", "1", "-p", "'Why is the Sun yellow?'", "--optimum"]])
    @pytest.mark.parametrize("convert_model", ["tiny-random-SpeechT5ForTextToSpeech"], indirect=True)
    @pytest.mark.parametrize("download_test_content", ["cmu_us_awb_arctic-wav-arctic_a0001.bin"], indirect=True)
    def test_python_tool_llm_benchmark_tts(self, convert_model, download_test_content, sample_args):
        # Run Python benchmark
        benchmark_script = SAMPLES_PY_DIR / 'llm_bench/benchmark.py'
        benchmark_py_command = [
            sys.executable,
            benchmark_script,
            "-m", convert_model,
            "--speaker_embeddings", download_test_content
        ] + sample_args
        run_sample(benchmark_py_command)

    @pytest.mark.samples
    @pytest.mark.speech_generation
    @pytest.mark.parametrize(
        "sample_args, use_explicit_speaker_embedding",
        [
            (
                [
                    "-d",
                    "cpu",
                    "-n",
                    "1",
                    "--model-type",
                    "speech-generation",
                    "--genai",
                    "--speech_language",
                    "en-us",
                    "--prompt",
                    "Why is the Sun yellow?",
                ],
                True,
            ),
            (
                [
                    "-d",
                    "cpu",
                    "-n",
                    "1",
                    "--model-type",
                    "speech-generation",
                    "--genai",
                    "--speech_voice",
                    "tiny_voice",
                    "--speech_language",
                    "en-us",
                    "--prompt",
                    "Why is the Sun yellow?",
                ],
                False,
            ),
            (
                [
                    "-d",
                    "cpu",
                    "-n",
                    "1",
                    "--model-type",
                    "speech-generation",
                    "--optimum",
                    "--speech_voice",
                    "tiny_voice",
                    "--speech_language",
                    "en-us",
                    "--prompt",
                    "Why is the Sun yellow?",
                ],
                False,
            ),
        ],
    )
    def test_python_tool_llm_benchmark_tts_kokoro(
        self,
        tiny_kokoro_ov_path: Path,
        tiny_kokoro_speaker_embedding_file_path: str,
        sample_args,
        use_explicit_speaker_embedding,
    ):
        benchmark_script = SAMPLES_PY_DIR / "llm_bench/benchmark.py"
        benchmark_py_command = [
            sys.executable,
            benchmark_script,
            "-m",
            str(tiny_kokoro_ov_path),
        ]
        if use_explicit_speaker_embedding:
            benchmark_py_command += [
                "--speaker_embeddings",
                tiny_kokoro_speaker_embedding_file_path,
            ]
        benchmark_py_command += sample_args
        run_sample(benchmark_py_command)


    @pytest.mark.samples
    @pytest.mark.transformers_lower_v5(
        reason="KeyError: 'num_frames' with optimum-intel 423b423 and transformers>=5.0, CVS-185784"
    )
    @pytest.mark.parametrize("sample_args", [["-d", "cpu", "-n", "1"], ["-d", "cpu", "-n", "1", "--optimum"]])
    @pytest.mark.parametrize("media_file", ["3283_1447_000000.flac"])
    @pytest.mark.parametrize("convert_model", ["WhisperTiny"], indirect=True)
    @pytest.mark.parametrize("download_test_content", ["3283_1447_000.tar.gz"], indirect=True)
    def test_python_tool_llm_benchmark_optimum_asr(self, convert_model, download_test_content, media_file, sample_args):
        media_path = Path(download_test_content) / media_file
        # Run Python benchmark
        benchmark_script = SAMPLES_PY_DIR / 'llm_bench/benchmark.py'
        benchmark_py_command = [
            sys.executable,
            benchmark_script,
            "-m", convert_model,
            "--media", media_path,
        ] + sample_args
        run_sample(benchmark_py_command)

    @pytest.mark.samples
    @pytest.mark.qwen3_forced_aligner
    @pytest.mark.parametrize("sample_args", [["-d", "cpu", "-n", "1"], ["-d", "cpu", "-n", "1", "--optimum"]])
    @pytest.mark.parametrize("convert_model", ["tiny-random-qwen3-forced-aligner"], indirect=True)
    @pytest.mark.parametrize("download_test_content", ["how_are_you_doing_today.wav"], indirect=True)
    def test_python_tool_llm_benchmark_qwen3_forced_aligner(
        self, convert_model, download_test_content, sample_args, tmp_path
    ):
        benchmark_script = SAMPLES_PY_DIR / "llm_bench/benchmark.py"
        report_json = tmp_path / "report.json"
        benchmark_py_command = [
            sys.executable,
            benchmark_script,
            "-m",
            convert_model,
            "--media",
            download_test_content,
            "--prompt",
            "how are you doing today",
            "--report_json",
            report_json,
        ] + sample_args
        result = run_sample(benchmark_py_command)
        assert "use_case: forced_alignment" in result.stdout
        assert "Output size: 5 words" in result.stdout
        assert any("[Average]" in line and "RTF: " in line for line in result.stdout.splitlines())
        report = json.loads(report_json.read_text())
        measured = [data for data in report["perfdata"]["results"] if data["iteration"] > 0]
        assert measured and all(data["output_size"] == 5 and data["rtf"] > 0 for data in measured)
        assert report["perfdata"]["results_averaged"]["audio_duration"] > 0

    @pytest.mark.samples
    @pytest.mark.sensevoice
    @pytest.mark.parametrize("sample_args", [["-d", "cpu", "-n", "1"], ["-d", "cpu", "-n", "1", "--optimum"]])
    @pytest.mark.parametrize("media_file", ["3283_1447_000000.flac"])
    @pytest.mark.parametrize("convert_model", ["tiny-random-sense-voice-small"], indirect=True)
    @pytest.mark.parametrize("download_test_content", ["3283_1447_000.tar.gz"], indirect=True)
    def test_python_tool_llm_benchmark_sensevoice(
        self, convert_model, download_test_content, media_file, sample_args, tmp_path
    ):
        benchmark_script = SAMPLES_PY_DIR / "llm_bench/benchmark.py"
        report_csv = tmp_path / "report.csv"
        report_json = tmp_path / "report.json"
        benchmark_py_command = [
            sys.executable,
            benchmark_script,
            "-m",
            convert_model,
            "--media",
            Path(download_test_content) / media_file,
            "--report",
            report_csv,
            "--report_json",
            report_json,
        ] + sample_args
        result = run_sample(benchmark_py_command)
        assert "model_type: sense-voice" in result.stdout
        assert "Output size: " in result.stdout
        assert "End-to-end token throughput: " in result.stdout
        assert any(
            "[Average]" in line and "End-to-end token throughput: " in line for line in result.stdout.splitlines()
        )

        perfdata = json.loads(report_json.read_text())["perfdata"]
        measured = [entry for entry in perfdata["results"] if entry["iteration"] != 0]
        for entry in perfdata["results"]:
            assert entry["throughput_token_count"] == entry["output_size"]
            assert entry["end_to_end_token_throughput"] >= 0
        assert perfdata["results_averaged"]["end_to_end_token_throughput"] == pytest.approx(
            sum(entry["throughput_token_count"] for entry in measured)
            / sum(entry["generation_time"] for entry in measured),
            rel=1e-3,
        )

        with open(report_csv, newline="") as f:
            rows = {row["iteration"]: row for row in csv.DictReader(f)}
        for iteration in ["0", "1", "avg", "mini", "median"]:
            assert rows[iteration]["throughput_token_count"] != ""
            assert float(rows[iteration]["end_to_end_token_throughput(tokens/s)"]) >= 0

    @pytest.mark.samples
    @pytest.mark.parametrize("convert_model", ["bge-small-en-v1.5"], indirect=True)
    @pytest.mark.parametrize(
        "sample_args",
        [
            ["-d", "cpu", "-n", "2", "--model-type", "embedding"],
            [
                "-d",
                "cpu",
                "-n",
                "2",
                "--embedding_max_length",
                "128",
                "--embedding_normalize",
                "--embedding_pooling",
                "mean",
                "--model-type",
                "embedding",
            ],
            ["-d", "cpu", "-n", "2", "--optimum", "--model-type", "embedding"],
            [
                "-d",
                "cpu",
                "-n",
                "1",
                "--embedding_max_length",
                "128",
                "--embedding_normalize",
                "--embedding_pooling",
                "mean",
                "--optimum",
                "--model-type",
                "embedding",
            ],
        ],
    )
    def test_python_tool_llm_benchmark_text_embeddings(self, convert_model, sample_args):
        benchmark_script = SAMPLES_PY_DIR / "llm_bench/benchmark.py"
        benchmark_py_command = [
            sys.executable,
            benchmark_script,
            "-m", convert_model,
        ] + sample_args
        run_sample(benchmark_py_command)

    @pytest.mark.samples
    @pytest.mark.parametrize("convert_model", ["Qwen3-Embedding-0.6B"], indirect=True)
    @pytest.mark.parametrize(
        "sample_args",
        [
            [
                "-d",
                "cpu",
                "-n",
                "2",
                "--model-type",
                "embedding",
                "--embedding_padding_side",
                "left",
                "--embedding_pooling",
                "last_token",
            ],
            [
                "-d",
                "cpu",
                "-n",
                "2",
                "--model-type",
                "embedding",
                "--embedding_padding_side",
                "left",
                "--embedding_pooling",
                "last_token",
                "--optimum",
            ],
        ],
    )
    def test_python_tool_llm_benchmark_text_embeddings_qwen3(self, convert_model, sample_args):
        benchmark_script = SAMPLES_PY_DIR / "llm_bench/benchmark.py"
        benchmark_py_command = [
            sys.executable,
            benchmark_script,
            "-m", convert_model,
        ] + sample_args
        run_sample(benchmark_py_command)


    @pytest.mark.samples
    @pytest.mark.parametrize("convert_model", ["tiny-random-qwen3-vl-embedding"], indirect=True)
    @pytest.mark.parametrize(
        "sample_args",
        [
            ["-d", "cpu", "-n", "1", "--model-type", "embedding"],
            ["-d", "cpu", "-n", "1", "--model-type", "embedding", "--optimum"],
        ],
    )
    def test_python_tool_llm_benchmark_qwen3_vl_embedding_text(self, convert_model, sample_args):
        benchmark_script = SAMPLES_PY_DIR / "llm_bench/benchmark.py"
        benchmark_py_command = [
            sys.executable,
            benchmark_script,
            "-m",
            convert_model,
        ] + sample_args
        run_sample(benchmark_py_command)

    @pytest.mark.samples
    @pytest.mark.parametrize("convert_model", ["tiny-random-qwen3-vl-embedding"], indirect=True)
    @pytest.mark.parametrize("download_test_content", ["cat.png"], indirect=True)
    @pytest.mark.parametrize(
        "sample_args",
        [
            ["-d", "cpu", "-n", "1", "--model-type", "embedding", "--prompt", "Represent this image"],
            ["-d", "cpu", "-n", "1", "--model-type", "embedding", "--prompt", "Represent this image", "--optimum"],
            ["-d", "cpu", "-n", "1", "--model-type", "embedding", "--prompt", "Represent this image", "-bs", "2"],
            # media-only: no --prompt, embedding is computed for the image alone
            ["-d", "cpu", "-n", "1", "--model-type", "embedding"],
            ["-d", "cpu", "-n", "1", "--model-type", "embedding", "--optimum"],
        ],
    )
    def test_python_tool_llm_benchmark_qwen3_vl_embedding_image(
        self, convert_model, download_test_content, sample_args
    ):
        benchmark_script = SAMPLES_PY_DIR / "llm_bench/benchmark.py"
        benchmark_py_command = [
            sys.executable,
            benchmark_script,
            "-m",
            convert_model,
            "--media",
            download_test_content,
        ] + sample_args
        run_sample(benchmark_py_command)

    @pytest.mark.samples
    @pytest.mark.parametrize("convert_model", ["tiny-random-qwen3-vl-embedding"], indirect=True)
    @pytest.mark.parametrize("download_test_content", ["video0.mp4"], indirect=True)
    @pytest.mark.parametrize(
        "sample_args",
        [
            ["-d", "cpu", "-n", "1", "--model-type", "embedding", "-vf", "8", "--prompt", "Represent this video"],
            [
                "-d",
                "cpu",
                "-n",
                "1",
                "--model-type",
                "embedding",
                "-vf",
                "8",
                "--prompt",
                "Represent this video",
                "--optimum",
            ],
            # media-only: no --prompt, embedding is computed for the video alone
            ["-d", "cpu", "-n", "1", "--model-type", "embedding", "-vf", "8"],
        ],
    )
    def test_python_tool_llm_benchmark_qwen3_vl_embedding_video(
        self, convert_model, download_test_content, sample_args
    ):
        benchmark_script = SAMPLES_PY_DIR / "llm_bench/benchmark.py"
        benchmark_py_command = [
            sys.executable,
            benchmark_script,
            "-m",
            convert_model,
            "--video",
            download_test_content,
        ] + sample_args
        run_sample(benchmark_py_command)

    @pytest.mark.samples
    @pytest.mark.parametrize("convert_model", ["ms-marco-TinyBERT-L2-v2"], indirect=True)
    @pytest.mark.parametrize(
        "sample_args",
        [
            ["-d", "cpu", "-n", "2", "--model-type", "text-reranking"],
            [
                "-d",
                "cpu",
                "-n",
                "2",
                "--reranking_max_length",
                "10",
                "--reranking_top_n",
                "1",
                "--model-type",
                "text-reranking",
            ],
            ["-d", "cpu", "-n", "2", "--optimum", "--model-type", "text-reranking"],
            [
                "-d",
                "cpu",
                "-n",
                "1",
                "--reranking_max_length",
                "10",
                "--reranking_top_n",
                "1",
                "--optimum",
                "--model-type",
                "text-reranking",
            ],
        ],
    )
    def test_python_tool_llm_benchmark_text_reranking(self, convert_model, sample_args):
        benchmark_script = SAMPLES_PY_DIR / "llm_bench/benchmark.py"
        benchmark_py_command = [
            sys.executable,
            benchmark_script,
            "-m", convert_model,
        ] + sample_args
        run_sample(benchmark_py_command)

    @pytest.mark.samples
    @pytest.mark.parametrize("model_id", ["Qwen/Qwen3-Reranker-0.6B"])
    @pytest.mark.parametrize(
        "sample_args",
        [
            ["-d", "cpu", "-n", "1", "--model-type", "text-reranking", "--optimum"],
        ],
    )
    def test_python_tool_llm_benchmark_text_reranking_qwen3(self, model_id, sample_args):
        from utils.hugging_face import download_and_convert_model

        model_schema = download_and_convert_model(model_id)
        benchmark_script = SAMPLES_PY_DIR / "llm_bench/benchmark.py"
        benchmark_py_command = [sys.executable, benchmark_script, "-m", model_schema.models_path] + sample_args
        run_sample(benchmark_py_command)

    @pytest.mark.samples
    @pytest.mark.parametrize(
        "sample_args",
        [
            ["-d", "cpu", "-n", "1"],
            ["-d", "cpu", "-n", "1", "-f", "pt"],
        ],
    )
    def test_python_tool_llm_benchmark_gguf_format(self, sample_args):
        benchmark_script = SAMPLES_PY_DIR / 'llm_bench/benchmark.py'
        gguf_model = GGUF_MODEL_LIST[0]
        gguf_full_path = download_gguf_model(gguf_model["gguf_model_id"], gguf_model["gguf_filename"])
        benchmark_py_command = [
            sys.executable,
            benchmark_script,
            "-m", gguf_full_path,
        ] + sample_args
        run_sample(benchmark_py_command)


    @pytest.mark.samples
    @pytest.mark.transformers_lower_v5(
        reason="llava-next-video hasn't supported by optimum-intel 423b423 with transformers>=5.0 yet"
    )
    @pytest.mark.parametrize("download_test_content", ["video0.mp4"], indirect=True)
    @pytest.mark.parametrize("convert_model, sample_args", [
        pytest.param("tiny-random-llava-next-video", ["-d", "cpu", "-n", "1", "--genai", "-vf", "5"]),
        pytest.param("tiny-random-llava-next-video", ["-d", "cpu", "-n", "1", "--genai", "-vf", "-3"]),
        pytest.param("tiny-random-llava-next-video", ["-d", "cpu", "-n", "1", "--optimum", "-vf", "5"]),
    ], indirect=["convert_model"])
    def test_python_tool_llm_benchmark_video_prompts(self, download_test_content, convert_model, sample_args):
        benchmark_script = os.path.join(SAMPLES_PY_DIR, 'llm_bench/benchmark.py')
        benchmark_py_command = [
            sys.executable,
            benchmark_script,
            "-m", convert_model,
            "--video", download_test_content,
            "--prompt", "What_is_presented_in_the_video?"
        ]
        benchmark_py_command.extend(sample_args)
        run_sample(benchmark_py_command)

    @pytest.mark.samples
    @pytest.mark.parametrize(
        "convert_model, sample_args",
        [
            pytest.param(
                "tiny-random-ltx-video",
                [
                    "-d",
                    "cpu",
                    "-n",
                    "1",
                    "--optimum",
                    "--num_steps",
                    "5",
                    "--num_frames",
                    "9",
                    "--frame_rate",
                    "25",
                    "--width",
                    "256",
                    "--height",
                    "256",
                ],
            ),
            pytest.param(
                "tiny-random-ltx-video",
                [
                    "-d",
                    "cpu",
                    "-n",
                    "1",
                    "--genai",
                    "--num_steps",
                    "5",
                    "--num_frames",
                    "9",
                    "--width",
                    "256",
                    "--height",
                    "256",
                ],
            ),
            pytest.param(
                "tiny-random-ltx-video",
                [
                    "-d",
                    "cpu",
                    "-n",
                    "1",
                    "--genai",
                    "--static_reshape",
                    "--num_steps",
                    "4",
                    "--num_frames",
                    "9",
                    "--width",
                    "256",
                    "--height",
                    "256",
                ],
            ),
            pytest.param(
                "tiny-random-ltx2",
                [
                    "-d",
                    "cpu",
                    "-n",
                    "1",
                    "--optimum",
                    "--num_steps",
                    "5",
                    "--num_frames",
                    "9",
                    "--frame_rate",
                    "25",
                    "--width",
                    "256",
                    "--height",
                    "256",
                ],
                marks=LTX2_OPTIMUM,
            ),
            pytest.param(
                "tiny-random-ltx2",
                [
                    "-d",
                    "cpu",
                    "-n",
                    "1",
                    "--genai",
                    "--num_steps",
                    "5",
                    "--num_frames",
                    "9",
                    "--width",
                    "256",
                    "--height",
                    "256",
                ],
                marks=LTX2_OPTIMUM,
            ),
            pytest.param(
                "tiny-random-ltx2",
                [
                    "-d",
                    "cpu",
                    "-n",
                    "1",
                    "--genai",
                    "--static_reshape",
                    "--num_steps",
                    "4",
                    "--num_frames",
                    "9",
                    "--width",
                    "256",
                    "--height",
                    "256",
                ],
                marks=LTX2_OPTIMUM,
            ),
        ],
        indirect=["convert_model"],
    )
    def test_python_tool_llm_benchmark_video_gen(self, convert_model, sample_args):
        benchmark_script = os.path.join(SAMPLES_PY_DIR, "llm_bench/benchmark.py")
        benchmark_py_command = [
            sys.executable,
            benchmark_script,
            "-m",
            convert_model,
            "--prompt",
            "A cat is playing with a ball on a Christmas tree.",
            "--negative_prompt",
            "worst quality, inconsistent motion, blurry, jittery, distorted",
        ]
        benchmark_py_command.extend(sample_args)
        run_sample(benchmark_py_command)

    @pytest.mark.samples
    @pytest.mark.parametrize(
        "sample_args",
        [
            ["-d", "cpu", "-n", "1", "--num_steps", "4", "--model-type", "text-to-video", "--optimum"],
            ["-d", "cpu", "-n", "1", "--num_steps", "4", "--model-type", "text-to-video", "--genai"],
        ],
    )
    @pytest.mark.parametrize("convert_model", ["tiny-random-ltx-video"], indirect=True)
    @pytest.mark.parametrize(
        "generate_llm_bench_input_generation_jsonl", [("video_generation.jsonl", video_generation_json)], indirect=True
    )
    def test_python_tool_llm_benchmark_video_gen_json(
        self, convert_model, generate_llm_bench_input_generation_jsonl, sample_args
    ):
        # Run Python benchmark
        benchmark_script = SAMPLES_PY_DIR / "llm_bench/benchmark.py"
        benchmark_py_command = [
            sys.executable,
            benchmark_script,
            "-m",
            convert_model,
            "-pf",
            generate_llm_bench_input_generation_jsonl,
        ] + sample_args
        run_sample(benchmark_py_command)

    @pytest.mark.samples
    @pytest.mark.llm_bench_qwen3_tts
    @pytest.mark.parametrize("convert_model", ["tiny-random-qwen3-tts"], indirect=True)
    @pytest.mark.parametrize(
        "sample_args",
        [
            ["-d", "cpu", "-n", "1", "-ic", "20", "--model-type", "speech-generation", "--optimum"],
            ["-d", "cpu", "-n", "1", "-ic", "20", "--model-type", "speech-generation", "--genai"],
        ],
        ids=["optimum", "genai"],
    )
    def test_python_tool_llm_benchmark_qwen3_tts_base(self, qwen3_reference_audio_wav_path, convert_model, sample_args):
        benchmark_script = SAMPLES_PY_DIR / "llm_bench/benchmark.py"
        benchmark_py_command = [
            sys.executable,
            benchmark_script,
            "-m",
            convert_model,
            "--prompt",
            "Hello OpenVINO GenAI",
            "--speech_language",
            "English",
            "--speech_ref_audio",
            qwen3_reference_audio_wav_path,
            "--speech_ref_text",
            "This is a tiny random reference transcript for benchmark testing.",
        ] + sample_args
        run_sample(benchmark_py_command)

    @pytest.mark.samples
    @pytest.mark.llm_bench_qwen3_tts
    @pytest.mark.parametrize("convert_model", ["tiny-random-qwen3-tts-customvoice"], indirect=True)
    @pytest.mark.parametrize(
        "sample_args",
        [
            ["-d", "cpu", "-n", "1", "-ic", "20", "--model-type", "speech-generation", "--optimum"],
            ["-d", "cpu", "-n", "1", "-ic", "20", "--model-type", "speech-generation", "--genai"],
        ],
        ids=["optimum", "genai"],
    )
    def test_python_tool_llm_benchmark_qwen3_tts_customvoice(self, convert_model, sample_args):
        benchmark_script = SAMPLES_PY_DIR / "llm_bench/benchmark.py"
        benchmark_py_command = [
            sys.executable,
            benchmark_script,
            "-m",
            convert_model,
            "--prompt",
            "Hello OpenVINO GenAI",
            "--speech_language",
            "English",
            "--speech_voice",
            "serena",
            "--speech_instruct",
            "Speak with clear articulation and a friendly, professional tone.",
        ] + sample_args
        run_sample(benchmark_py_command)

    @pytest.mark.samples
    @pytest.mark.llm_bench_qwen3_tts
    @pytest.mark.parametrize("convert_model", ["tiny-random-qwen3-tts-voicedesign"], indirect=True)
    @pytest.mark.parametrize(
        "sample_args",
        [
            ["-d", "cpu", "-n", "1", "-ic", "20", "--model-type", "speech-generation", "--optimum"],
            ["-d", "cpu", "-n", "1", "-ic", "20", "--model-type", "speech-generation", "--genai"],
        ],
        ids=["optimum", "genai"],
    )
    def test_python_tool_llm_benchmark_qwen3_tts_voicedesign(self, convert_model, sample_args):
        benchmark_script = SAMPLES_PY_DIR / "llm_bench/benchmark.py"
        benchmark_py_command = [
            sys.executable,
            benchmark_script,
            "-m",
            convert_model,
            "--prompt",
            "Hello OpenVINO GenAI",
            "--speech_language",
            "English",
            "--speech_instruct",
            "Some voice design instruct prompt",
        ] + sample_args
        run_sample(benchmark_py_command)

    @pytest.mark.samples
    @pytest.mark.llm_bench_qwen3_tts
    @pytest.mark.parametrize("download_model", ["tiny-random-qwen3-tts"], indirect=True)
    def test_python_tool_llm_benchmark_qwen3_tts_base_pt(self, download_model, qwen3_reference_audio_wav_path):
        benchmark_script = SAMPLES_PY_DIR / "llm_bench/benchmark.py"
        benchmark_py_command = [
            sys.executable,
            benchmark_script,
            "-m",
            download_model,
            "-d",
            "cpu",
            "-n",
            "1",
            "-f",
            "pt",
            "-ic",
            "20",
            "--model-type",
            "speech-generation",
            "--prompt",
            "Hello OpenVINO GenAI",
            "--speech_language",
            "English",
            "--speech_ref_audio",
            qwen3_reference_audio_wav_path,
            "--speech_ref_text",
            "This is a tiny random reference transcript for benchmark testing.",
        ]
        run_sample(benchmark_py_command)

    @pytest.mark.samples
    @pytest.mark.llm_bench_qwen3_tts
    @pytest.mark.parametrize("download_model", ["tiny-random-qwen3-tts-customvoice"], indirect=True)
    def test_python_tool_llm_benchmark_qwen3_tts_customvoice_pt(self, download_model):
        benchmark_script = SAMPLES_PY_DIR / "llm_bench/benchmark.py"
        benchmark_py_command = [
            sys.executable,
            benchmark_script,
            "-m",
            download_model,
            "-d",
            "cpu",
            "-n",
            "1",
            "-f",
            "pt",
            "-ic",
            "20",
            "--model-type",
            "speech-generation",
            "--prompt",
            "Hello OpenVINO GenAI",
            "--speech_language",
            "English",
            "--speech_voice",
            "serena",
            "--speech_instruct",
            "Speak with clear articulation and a friendly, professional tone.",
        ]
        run_sample(benchmark_py_command)

    @pytest.mark.samples
    @pytest.mark.llm_bench_qwen3_tts
    @pytest.mark.parametrize("download_model", ["tiny-random-qwen3-tts-voicedesign"], indirect=True)
    def test_python_tool_llm_benchmark_qwen3_tts_voicedesign_pt(self, download_model):
        benchmark_script = SAMPLES_PY_DIR / "llm_bench/benchmark.py"
        benchmark_py_command = [
            sys.executable,
            benchmark_script,
            "-m",
            download_model,
            "-d",
            "cpu",
            "-n",
            "1",
            "-f",
            "pt",
            "-ic",
            "20",
            "--model-type",
            "speech-generation",
            "--prompt",
            "Hello OpenVINO GenAI",
            "--speech_language",
            "English",
            "--speech_instruct",
            "Some voice design instruct prompt",
        ]
        run_sample(benchmark_py_command)

    @pytest.mark.samples
    @pytest.mark.llm_bench_qwen3_tts
    @pytest.mark.parametrize("convert_model", ["tiny-random-qwen3-tts"], indirect=True)
    @pytest.mark.parametrize(
        "sample_args",
        [
            ["-d", "cpu", "-n", "1", "-ic", "20", "--model-type", "speech-generation", "--genai"],
        ],
        ids=["genai"],
    )
    def test_python_tool_llm_benchmark_qwen3_tts_base_prompt_file(
        self, convert_model, qwen3_tts_base_prompt_file, sample_args
    ):
        benchmark_script = SAMPLES_PY_DIR / "llm_bench/benchmark.py"
        benchmark_py_command = [
            sys.executable,
            benchmark_script,
            "-m",
            convert_model,
            "-pf",
            qwen3_tts_base_prompt_file,
        ] + sample_args
        run_sample(benchmark_py_command)

    @pytest.mark.samples
    @pytest.mark.llm_bench_qwen3_tts
    @pytest.mark.parametrize("convert_model", ["tiny-random-qwen3-tts-customvoice"], indirect=True)
    @pytest.mark.parametrize(
        "sample_args",
        [
            ["-d", "cpu", "-n", "1", "-ic", "20", "--model-type", "speech-generation", "--genai"],
        ],
        ids=["genai"],
    )
    def test_python_tool_llm_benchmark_qwen3_tts_customvoice_prompt_file(
        self, convert_model, qwen3_tts_customvoice_prompt_file, sample_args
    ):
        benchmark_script = SAMPLES_PY_DIR / "llm_bench/benchmark.py"
        benchmark_py_command = [
            sys.executable,
            benchmark_script,
            "-m",
            convert_model,
            "-pf",
            qwen3_tts_customvoice_prompt_file,
        ] + sample_args
        run_sample(benchmark_py_command)

    @pytest.mark.samples
    @pytest.mark.llm_bench_qwen3_tts
    @pytest.mark.parametrize("convert_model", ["tiny-random-qwen3-tts-voicedesign"], indirect=True)
    @pytest.mark.parametrize(
        "sample_args",
        [
            ["-d", "cpu", "-n", "1", "-ic", "20", "--model-type", "speech-generation", "--genai"],
        ],
        ids=["genai"],
    )
    def test_python_tool_llm_benchmark_qwen3_tts_voicedesign_prompt_file(
        self, convert_model, qwen3_tts_voicedesign_prompt_file, sample_args
    ):
        benchmark_script = SAMPLES_PY_DIR / "llm_bench/benchmark.py"
        benchmark_py_command = [
            sys.executable,
            benchmark_script,
            "-m",
            convert_model,
            "-pf",
            qwen3_tts_voicedesign_prompt_file,
        ] + sample_args
        run_sample(benchmark_py_command)

    @pytest.mark.samples
    @pytest.mark.transformers_higher_v5_1
    @pytest.mark.parametrize("download_test_content", ["cat.png"], indirect=True)
    @pytest.mark.parametrize("convert_model", ["tiny-random-qwen3-omni"], indirect=True)
    @pytest.mark.parametrize(
        "sample_args",
        [
            ["-d", "cpu", "-n", "1", "-ic", "4", "--model-type", "visual-text", "--optimum"],
            ["-d", "cpu", "-n", "1", "-ic", "4", "--model-type", "visual-text", "--genai"],
        ],
    )
    def test_python_tool_llm_benchmark_qwen3_omni_visual_text_gen(
        self, download_test_content, convert_model, sample_args
    ):
        benchmark_script = SAMPLES_PY_DIR / "llm_bench/benchmark.py"
        benchmark_py_command = [
            sys.executable,
            benchmark_script,
            "-m",
            convert_model,
            "--media",
            download_test_content,
            "--prompt",
            "What animal is in this image?",
        ] + sample_args
        run_sample(benchmark_py_command)

    @pytest.mark.samples
    @pytest.mark.transformers_higher_v5_1
    @pytest.mark.parametrize("download_test_content", ["how_are_you_doing_today.wav"], indirect=True)
    @pytest.mark.parametrize("convert_model", ["tiny-random-qwen3-omni"], indirect=True)
    @pytest.mark.parametrize(
        "sample_args",
        [
            ["-d", "cpu", "-n", "1", "-ic", "4", "--model-type", "speech-recognition", "--optimum"],
            ["-d", "cpu", "-n", "1", "-ic", "4", "--model-type", "speech-recognition", "--genai"],
        ],
    )
    def test_python_tool_llm_benchmark_qwen3_omni_speech_to_text(
        self, download_test_content, convert_model, sample_args
    ):
        benchmark_script = SAMPLES_PY_DIR / "llm_bench/benchmark.py"
        benchmark_py_command = [
            sys.executable,
            benchmark_script,
            "-m",
            convert_model,
            "--media",
            download_test_content,
            "--prompt",
            "Transcribe this audio.",
        ] + sample_args
        run_sample(benchmark_py_command)

    @pytest.mark.samples
    @pytest.mark.parametrize("download_test_content", ["how_are_you_doing_today.wav"], indirect=True)
    @pytest.mark.parametrize(
        "convert_model",
        ["tiny-random-gemma4", "tiny-random-gemma4-unified-it"],
        indirect=True,
    )
    @pytest.mark.parametrize(
        "sample_args",
        [
            ["-d", "cpu", "-n", "1", "-ic", "4", "--model-type", "speech-recognition", "--optimum"],
            ["-d", "cpu", "-n", "1", "-ic", "4", "--model-type", "speech-recognition", "--genai"],
        ],
    )
    def test_python_tool_llm_benchmark_gemma4_speech_to_text(self, download_test_content, convert_model, sample_args):
        benchmark_script = SAMPLES_PY_DIR / "llm_bench/benchmark.py"
        benchmark_py_command = [
            sys.executable,
            benchmark_script,
            "-m",
            convert_model,
            "--media",
            download_test_content,
            "--prompt",
            "Transcribe this audio.",
        ] + sample_args
        result = run_sample(benchmark_py_command)
        assert "Input audio nums: 1" in result.stdout

    @pytest.mark.samples
    @pytest.mark.transformers_higher_v5_1
    @pytest.mark.parametrize("convert_model", ["tiny-random-qwen3-omni"], indirect=True)
    @pytest.mark.parametrize(
        "sample_args",
        [
            ["-d", "cpu", "-n", "1", "-ic", "4", "--model-type", "speech-generation", "--optimum"],
            ["-d", "cpu", "-n", "1", "-ic", "4", "--model-type", "speech-generation", "--genai"],
        ],
    )
    def test_python_tool_llm_benchmark_qwen3_omni_text_to_speech(self, convert_model, sample_args):
        benchmark_script = SAMPLES_PY_DIR / "llm_bench/benchmark.py"
        benchmark_py_command = [
            sys.executable,
            benchmark_script,
            "-m",
            convert_model,
            "--prompt",
            "Hello OpenVINO GenAI",
        ] + sample_args
        run_sample(benchmark_py_command)

    @pytest.mark.samples
    @pytest.mark.transformers_higher_v5_1
    @pytest.mark.parametrize("download_test_content", ["cat.png"], indirect=True)
    @pytest.mark.parametrize("download_model", ["tiny-random-qwen3-omni"], indirect=True)
    @pytest.mark.parametrize(
        "sample_args",
        [
            ["-d", "cpu", "-n", "1", "-ic", "4", "-f", "pt", "--model-type", "visual-text"],
        ],
    )
    def test_python_tool_llm_benchmark_qwen3_omni_moe_pt_visual_text_gen(
        self, download_test_content, download_model, sample_args
    ):
        # PyTorch path loads raw HF weights (not the OpenVINO IR produced by convert_model).
        # Qwen3OmniMoeForConditionalGeneration is exported by public transformers>=5.1.
        benchmark_script = SAMPLES_PY_DIR / "llm_bench/benchmark.py"
        benchmark_py_command = [
            sys.executable,
            benchmark_script,
            "-m",
            download_model,
            "--media",
            download_test_content,
            "--prompt",
            "What animal is in this image?",
        ] + sample_args
        run_sample(benchmark_py_command)

    @pytest.mark.parametrize(
        "sample_args",
        [
            [
                "-d",
                "cpu",
                "-n",
                "1",
                "-ic",
                "10",
                "--model-type",
                "text-chat",
                "--optimum",
                "-p",
                "Why the Sun is yellow?",
                "--chat_iter",
                "2",
            ],
            ["-d", "cpu", "-n", "1", "-ic", "10", "--model-type", "text-chat", "--optimum"],
            [
                "-d",
                "cpu",
                "-n",
                "1",
                "-ic",
                "10",
                "--model-type",
                "text-chat",
                "--genai",
                "-p",
                "Why the Sun is yellow?",
                "--chat_iter",
                "3",
            ],
            ["-d", "cpu", "-n", "1", "-ic", "10", "--model-type", "text-chat", "--genai"],
        ],
    )
    @pytest.mark.parametrize("convert_model", ["tiny-random-qwen2"], indirect=True)
    @pytest.mark.parametrize(
        "generate_llm_bench_input_generation_jsonl", [("llm_chat_json.jsonl", llm_chat_json)], indirect=True
    )
    def test_python_tool_llm_benchmark_llm_chat(
        self, convert_model, generate_llm_bench_input_generation_jsonl, sample_args
    ):
        prompt_args = [] if "-p" in sample_args else ["-pf", generate_llm_bench_input_generation_jsonl]
        # Run Python benchmark
        benchmark_script = SAMPLES_PY_DIR / "llm_bench/benchmark.py"
        benchmark_py_command = [sys.executable, benchmark_script, "-m", convert_model, *prompt_args] + sample_args
        run_sample(benchmark_py_command)

    @pytest.mark.samples
    @pytest.mark.parametrize("convert_model", ["tiny-random-qwen2"], indirect=True)
    @pytest.mark.parametrize("backend", ["--genai", "--optimum"])
    def test_python_tool_llm_benchmark_llm_dataset(self, convert_model, text_dataset_dir, backend):
        num_samples = 2
        benchmark_script = SAMPLES_PY_DIR / "llm_bench/benchmark.py"
        benchmark_py_command = [
            sys.executable,
            benchmark_script,
            "-m",
            convert_model,
            "-d",
            "cpu",
            "-n",
            "1",
            "-ic",
            "10",
            "--model-type",
            "text",
            backend,
            "--dataset",
            text_dataset_dir,
            "--dataset_split",
            "train",
            "--dataset_column",
            "text=question",
            "--dataset_samples",
            str(num_samples),
        ]
        result = run_sample(benchmark_py_command)
        assert f"prompt nums: {num_samples}," in result.stdout
        for question in TEXT_DATASET_QUESTIONS[:num_samples]:
            assert f"Input text: {question}" in result.stdout
        assert TEXT_DATASET_QUESTIONS[num_samples] not in result.stdout

    @pytest.mark.samples
    @pytest.mark.parametrize("convert_model", ["tiny-random-llava"], indirect=True)
    @pytest.mark.parametrize("download_test_content", ["cat.png"], indirect=True)
    @pytest.mark.parametrize("backend", ["--genai", "--optimum"])
    def test_python_tool_llm_benchmark_vlm_dataset(self, convert_model, download_test_content, backend, tmp_path):
        # Local image folder dataset: `datasets` loads the images into the `image` column
        # and the other columns from metadata.jsonl, the split name is train
        dataset_dir = tmp_path / "vlm_dataset"
        dataset_dir.mkdir()
        shutil.copy(download_test_content, dataset_dir / "cat.png")
        with open(dataset_dir / "metadata.jsonl", "w", encoding="utf-8") as metadata_file:
            metadata_file.write(json.dumps({"file_name": "cat.png", "question": VLM_DATASET_QUESTION}) + "\n")

        num_samples = 1
        benchmark_script = SAMPLES_PY_DIR / "llm_bench/benchmark.py"
        benchmark_py_command = [
            sys.executable,
            benchmark_script,
            "-m",
            convert_model,
            "-d",
            "cpu",
            "-n",
            "1",
            "-ic",
            "4",
            "--model-type",
            "visual-text",
            backend,
            "--dataset",
            dataset_dir,
            "--dataset_split",
            "train",
            "--dataset_column",
            "question",
            "image",
            "--dataset_samples",
            str(num_samples),
        ]
        result = run_sample(benchmark_py_command)
        assert f"prompt nums: {num_samples}," in result.stdout
        # The logged input has the question and the image from the dataset
        assert f"Input text: {{'prompt': '{VLM_DATASET_QUESTION}', 'media': <PIL." in result.stdout

    @pytest.mark.samples
    @pytest.mark.parametrize(
        "dataset_columns, repeated_role",
        [
            (["text=question", "text=answer"], "text"),
            (["question", "text=answer"], "text"),
            (["image=img", "question"], "image"),
        ],
    )
    def test_python_tool_llm_benchmark_dataset_column_repeated_role(self, monkeypatch, dataset_columns, repeated_role):
        monkeypatch.syspath_prepend(str(SAMPLES_PY_DIR / "llm_bench"))
        from llm_bench_utils.model_utils import parse_dataset_columns

        with pytest.raises(RuntimeError, match=f"--dataset_column sets the {repeated_role} column more than once"):
            parse_dataset_columns(dataset_columns)

    @pytest.mark.samples
    def test_python_tool_llm_benchmark_output_file_nested_dir_and_utf8(self, monkeypatch, tmp_path):
        monkeypatch.syspath_prepend(str(SAMPLES_PY_DIR / "llm_bench"))
        from llm_bench_utils.output_file import get_file_path, save_text_to_file

        nested_dir = tmp_path / "nested" / "run1"
        text = "Hello — world 中文"
        save_text_to_file(text, "out.txt", {"output_dir": str(nested_dir)})

        out_file = nested_dir / "out.txt"
        assert out_file.read_text(encoding="utf-8") == text
        assert get_file_path(str(nested_dir), "second.txt") == os.path.join(str(nested_dir), "second.txt")
        assert get_file_path(None, "local.txt") == os.path.join(".", "local.txt")

    @pytest.mark.samples
    @pytest.mark.parametrize("download_test_content", ["cat.png"], indirect=True)
    @pytest.mark.parametrize(
        "convert_model, sample_args",
        [
            pytest.param(
                "tiny-random-ltx-video",
                [
                    "-d",
                    "cpu",
                    "-n",
                    "1",
                    "--optimum",
                    "--model-type",
                    "image-to-video",
                    "--num_steps",
                    "5",
                    "--num_frames",
                    "9",
                    "--width",
                    "256",
                    "--height",
                    "256",
                ],
            ),
            pytest.param(
                "tiny-random-ltx-video",
                [
                    "-d",
                    "cpu",
                    "-n",
                    "1",
                    "--genai",
                    "--model-type",
                    "image-to-video",
                    "--num_steps",
                    "5",
                    "--num_frames",
                    "9",
                    "--width",
                    "256",
                    "--height",
                    "256",
                ],
            ),
        ],
        indirect=["convert_model"],
    )
    def test_python_tool_llm_benchmark_image2video(self, download_test_content, convert_model, sample_args):
        benchmark_script = os.path.join(SAMPLES_PY_DIR, "llm_bench/benchmark.py")
        benchmark_py_command = [
            sys.executable,
            benchmark_script,
            "-m",
            convert_model,
            "--media",
            download_test_content,
            "--prompt",
            "The cat stretches, blinks, and slowly turns its head toward the camera while its tail sways.",
            "--negative_prompt",
            "worst quality, inconsistent motion, blurry, jittery, distorted",
        ]
        benchmark_py_command.extend(sample_args)
        run_sample(benchmark_py_command)

    @pytest.mark.samples
    @pytest.mark.parametrize(
        "sample_args",
        [
            ["-d", "cpu", "-n", "1", "--num_steps", "4", "--model-type", "image-to-video", "--optimum"],
            ["-d", "cpu", "-n", "1", "--num_steps", "4", "--model-type", "image-to-video", "--genai"],
        ],
    )
    @pytest.mark.parametrize("convert_model", ["tiny-random-ltx-video"], indirect=True)
    @pytest.mark.parametrize("download_test_content", ["cat.png"], indirect=True)
    @pytest.mark.parametrize(
        "generate_llm_bench_input_generation_jsonl",
        [("video_generation_i2v.jsonl", video_generation_i2v_json)],
        indirect=True,
    )
    def test_python_tool_llm_benchmark_image2video_json(
        self, convert_model, download_test_content, generate_llm_bench_input_generation_jsonl, sample_args
    ):
        # to use the relative media path
        os.chdir(os.path.dirname(download_test_content))

        benchmark_script = SAMPLES_PY_DIR / "llm_bench/benchmark.py"
        benchmark_py_command = [
            sys.executable,
            benchmark_script,
            "-m",
            convert_model,
            "-pf",
            generate_llm_bench_input_generation_jsonl,
        ] + sample_args
        run_sample(benchmark_py_command)

    @pytest.mark.samples
    @pytest.mark.parametrize(
        "convert_model, sample_args, prefill_info_log_msg",
        [
            pytest.param(
                "tiny-random-qwen2",
                ["--num_prefill_tokens", "4"],
                "Amount of token for prefill is 4tokens. Prompt was trimmed.",
            ),
            pytest.param(
                "tiny-random-qwen2",
                ["-np", "30"],
                "The reqested number num_prefill_tokens(30tokens) is larger than the actual number of input tokens in prompt",
            ),
            pytest.param(
                "tiny-random-qwen2",
                ["--optimum", "-np", "4"],
                "Amount of token for prefill is 4tokens. Prompt was trimmed.",
            ),
            pytest.param(
                "tiny-random-qwen2",
                ["--optimum", "--num_prefill_tokens", "30"],
                "The reqested number num_prefill_tokens(30tokens) is larger than the actual number of input tokens in prompt",
            ),
            pytest.param(
                "tiny-random-qwen2",
                ["--num_prefill_tokens", "4", "--les_predictor", les_predictor_path],
                f"LES predictor: {les_predictor_path}",
                id="tiny-random-qwen2-les_predictor",
            ),
        ],
        indirect=["convert_model"],
    )
    def test_python_tool_llm_benchmark_convert_model(self, convert_model, sample_args, prefill_info_log_msg):
        # Run Python benchmark
        benchmark_script = SAMPLES_PY_DIR / "llm_bench/benchmark.py"
        benchmark_py_command = [
            sys.executable,
            benchmark_script,
            "-m",
            convert_model,
            "-d",
            "cpu",
            "-n",
            "1",
            "-ic",
            "4",
            "--model-type",
            "text",
            "-p",
            "Why is the Sun yellow?",
        ] + sample_args
        result = run_sample(benchmark_py_command)
        assert "Prefill Time: " in result.stdout, "Expected log message `Prefill Time: ` not found in output"
        assert prefill_info_log_msg in result.stdout, (
            f"Expected log message `{prefill_info_log_msg}` not found in output"
        )

    @pytest.mark.parametrize(
        "sample_args",
        [
            [
                "-d",
                "cpu",
                "-n",
                "1",
                "-ic",
                "10",
                "--model-type",
                "visual-text-chat",
                "--optimum",
                "-p",
                "Describe these image in detail",
                "--chat_iter",
                "2",
            ],
            ["-d", "cpu", "-n", "1", "-ic", "10", "--model-type", "visual-text-chat", "--optimum"],
            [
                "-d",
                "cpu",
                "-n",
                "1",
                "-ic",
                "10",
                "--model-type",
                "visual-text-chat",
                "--genai",
                "-p",
                "Describe these image in detail",
                "--chat_iter",
                "3",
            ],
            ["-d", "cpu", "-n", "1", "-ic", "10", "--model-type", "visual-text-chat", "--genai"],
        ],
    )
    @pytest.mark.parametrize("download_test_content", ["cat"], indirect=True)
    @pytest.mark.parametrize("convert_model", ["tiny-random-llava"], indirect=True)
    @pytest.mark.parametrize(
        "generate_llm_bench_input_generation_jsonl", [("vlm_chat_json.jsonl", vlm_chat_json)], indirect=True
    )
    def test_python_tool_llm_benchmark_vlm_chat(
        self, convert_model, download_test_content, generate_llm_bench_input_generation_jsonl, sample_args
    ):
        # to use the relative media and mask_image paths
        os.chdir(os.path.dirname(download_test_content))

        prompt_args = (
            ["--media", download_test_content]
            if "-p" in sample_args
            else ["-pf", generate_llm_bench_input_generation_jsonl]
        )
        # Run Python benchmark
        benchmark_script = SAMPLES_PY_DIR / "llm_bench/benchmark.py"
        benchmark_py_command = [sys.executable, benchmark_script, "-m", convert_model, *prompt_args] + sample_args
        run_sample(benchmark_py_command)


def _load_forced_aligner_wrapper():
    # Load by path: llm_bench is a script directory, not an installed package.
    path = SAMPLES_PY_DIR / "llm_bench" / "wrappers" / "forced_aligner.py"
    spec = importlib.util.spec_from_file_location("llm_bench_forced_aligner_wrapper", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _split_export_model():
    model = Mock()
    model.language_model.embed_tokens.return_value = np.zeros((1, 3, 4))
    model._process_audio_inputs.return_value = ("audio_features", "audio_lens")
    model._merge_audio_embeddings.return_value = "merged_embeddings"
    model._get_prefill_positions.return_value = ("positions", "rope_deltas")
    model.forward.return_value = "logits_output"
    return model


@pytest.mark.samples
@pytest.mark.qwen3_forced_aligner
def test_optimum_thinker_prefill_call_sequence():
    model = _split_export_model()
    input_ids = np.array([[1, 2, 3]])
    attention_mask = np.ones_like(input_ids)

    output = _load_forced_aligner_wrapper()._OptimumThinker(model)(
        input_ids=input_ids,
        attention_mask=attention_mask,
        input_features="features",
        feature_attention_mask="feature_mask",
        ignored_processor_output=None,
    )

    assert output == "logits_output"
    model.language_model.embed_tokens.assert_called_once_with(input_ids)
    model._process_audio_inputs.assert_called_once_with("features", "feature_mask")
    merge_args = model._merge_audio_embeddings.call_args.args
    assert merge_args[0] is input_ids
    assert merge_args[2:] == ("audio_features", "audio_lens")
    model._get_prefill_positions.assert_called_once_with(attention_mask)
    model.forward.assert_called_once_with(
        inputs_embeds="merged_embeddings", attention_mask=attention_mask, position_ids="positions"
    )


@pytest.mark.samples
@pytest.mark.qwen3_forced_aligner
def test_check_optimum_split_export_requires_split_export_and_private_methods():
    with pytest.raises(RuntimeError, match=r"requires the split export.*optimum-intel>=2.3.0"):
        _load_forced_aligner_wrapper().check_optimum_split_export(types.SimpleNamespace())

    incomplete = types.SimpleNamespace(audio_encoder=object(), _process_audio_inputs=lambda: None)
    with pytest.raises(RuntimeError, match=r"lacks _merge_audio_embeddings, _get_prefill_positions"):
        _load_forced_aligner_wrapper().check_optimum_split_export(incomplete)

    _load_forced_aligner_wrapper().check_optimum_split_export(_split_export_model())


@pytest.mark.samples
@pytest.mark.qwen3_forced_aligner
def test_forced_aligner_missing_qwen_asr_points_to_supported_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "qwen_asr.inference.qwen3_forced_aligner", None)

    with pytest.raises(ImportError, match=r"--no-deps qwen-asr==0\.0\.6"):
        _load_forced_aligner_wrapper().import_qwen_asr_aligner()

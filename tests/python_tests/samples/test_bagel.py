# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import json
import subprocess  # nosec B404
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from conftest import SAMPLES_CPP_DIR, SAMPLES_PY_DIR
from test_utils import run_sample
from utils.bagel_test_assets import prepare_tiny_bagel_ov_path
from utils.constants import get_ov_cache_converted_models_dir


@pytest.fixture(scope="module")
def bagel_ov_path() -> str:
    return str(prepare_tiny_bagel_ov_path(get_ov_cache_converted_models_dir()))


@pytest.fixture(scope="module")
def input_image(tmp_path_factory: pytest.TempPathFactory) -> str:
    path = tmp_path_factory.mktemp("bagel") / "input.png"
    Image.fromarray(np.random.default_rng(0).integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(path)
    return str(path)


def bagel_command(sample: str, model_dir: str, task: str, prompt: str, images: list[str]) -> list[str]:
    if sample == "cpp":
        command = [str(SAMPLES_CPP_DIR / "bagel"), model_dir, "CPU", task, prompt]
    else:
        command = [sys.executable, str(SAMPLES_PY_DIR / "bagel/bagel.py"), model_dir, "CPU", task, prompt]
    return command + images


@pytest.mark.bagel
@pytest.mark.samples
@pytest.mark.parametrize("sample", ["cpp", "py"])
@pytest.mark.parametrize(
    "task, prompt, num_images",
    [
        ("vqa", "Describe the image.", 1),
        ("vqa", "Compare the images.", 3),
        ("t2i", "A red bicycle", 0),
        ("edit", "Make it green", 1),
        ("edit", "Combine the images", 3),
        ("frames", "The robot lifts the cup", 3),
    ],
)
def test_sample_bagel(
    bagel_ov_path: str, input_image: str, sample: str, task: str, prompt: str, num_images: int, tmp_path: Path
):
    result = run_sample(
        bagel_command(sample, bagel_ov_path, task, prompt, [input_image] * num_images), cwd=str(tmp_path)
    )
    # a random tiny model may answer with an empty string, so VQA is only checked to run
    if task == "frames":
        frames = sorted(tmp_path.glob("next_frame_*.bmp"))
        assert len(frames) == 3, f"frames wrote {len(frames)} frames:\n{result.stdout}"
    elif task != "vqa":
        assert list(tmp_path.glob("image*.bmp")), f"{task} wrote no image:\n{result.stdout}"


@pytest.mark.bagel
@pytest.mark.samples
def test_sample_bagel_benchmark(bagel_ov_path: str, input_image: str, tmp_path: Path):
    config_file = tmp_path / "config.json"
    config_file.write_text('{"INFERENCE_PRECISION_HINT": "f32", "language_model": {"NUM_STREAMS": 1}}')
    command = bagel_command("py", bagel_ov_path, "edit", "Make it green", [input_image])
    command += [
        "--steps",
        "3",
        "--image-size",
        "24",
        "--config-file",
        str(config_file),
        "--warmup",
        "1",
        "--iterations",
        "2",
    ]
    result = run_sample(command, cwd=str(tmp_path))
    assert "latency over 2 iterations" in result.stdout, result.stdout
    assert "load time:" in result.stdout, result.stdout
    assert "vae decoder:" in result.stdout, result.stdout


@pytest.mark.bagel
@pytest.mark.samples
def test_sample_bagel_vqa_benchmark(bagel_ov_path: str, input_image: str, tmp_path: Path):
    command = bagel_command("py", bagel_ov_path, "vqa", "Describe the image.", [input_image])
    command += ["--max-new-tokens", "4", "--iterations", "1"]
    result = run_sample(command, cwd=str(tmp_path))
    assert "TTFT:" in result.stdout, result.stdout


def llm_bench_command(model_dir: str, args: list[str]) -> list[str]:
    # the samples job installs the samples, not llm_bench, so the tool is run from the checkout
    candidates = [SAMPLES_PY_DIR / "llm_bench", Path(__file__).resolve().parents[3] / "tools" / "llm_bench"]
    benchmark_script = next((c / "benchmark.py" for c in candidates if (c / "benchmark.py").is_file()), None)
    if benchmark_script is None:
        pytest.skip("the llm_bench tool is not available")
    probe = subprocess.run([sys.executable, str(benchmark_script), "--help"], capture_output=True, text=True)
    if "ModuleNotFoundError" in probe.stderr:
        pytest.skip(f"the llm_bench requirements are not installed: {probe.stderr.strip().splitlines()[-1]}")
    return [sys.executable, str(benchmark_script), "-m", model_dir, "-d", "cpu", "-n", "1"] + args


@pytest.mark.bagel
@pytest.mark.samples
@pytest.mark.parametrize(
    "model_type, extra",
    [
        ("visual-text", ["-p", "'Describe the image.'", "-i", "{image}"]),
        ("text-to-image", ["-p", "'A red bicycle'", "--num_steps", "2", "--width", "32", "--height", "32"]),
        ("image-to-image", ["-p", "'Make it green'", "--num_steps", "2", "--media", "{image}"]),
    ],
)
def test_llm_bench_bagel(bagel_ov_path: str, input_image: str, model_type: str, extra: list[str], tmp_path: Path):
    output_dir = tmp_path / "out"
    command = llm_bench_command(
        bagel_ov_path,
        ["--model-type", model_type, "--output_dir", str(output_dir)] + [a.format(image=input_image) for a in extra],
    )
    result = run_sample(command, cwd=str(tmp_path))
    if model_type != "visual-text":
        assert list(output_dir.rglob("*.png")), f"{model_type} saved no image:\n{result.stdout}"


@pytest.mark.bagel
@pytest.mark.samples
def test_llm_bench_bagel_frames(bagel_ov_path: str, input_image: str, tmp_path: Path):
    prompt_file = tmp_path / "frames.jsonl"
    prompt_file.write_text(
        json.dumps(
            {
                "prompt": "The robot lifts the cup",
                "media": [input_image] * 3,
                "num_frames": 3,
                "frame_labels": ["Frame 1:", "Frame 2:", "Frame 3:"],
                "steps": 2,
            }
        )
        + "\n"
    )
    output_dir = tmp_path / "out"
    command = llm_bench_command(
        bagel_ov_path, ["--model-type", "image-to-image", "-pf", str(prompt_file), "--output_dir", str(output_dir)]
    )
    result = run_sample(command, cwd=str(tmp_path))
    # 3 frames in the warm-up and in the one benchmarked iteration
    assert len(list(output_dir.rglob("*.png"))) == 6, f"frames saved the wrong number of images:\n{result.stdout}"


@pytest.mark.bagel
@pytest.mark.samples
def test_llm_bench_bagel_rejects_explicit_paged_attention(bagel_ov_path: str, input_image: str, tmp_path: Path):
    # llm_bench adds no PA default for BAGEL, an explicit request reaches VLMPipeline and is rejected
    command = llm_bench_command(
        bagel_ov_path,
        [
            "--model-type",
            "visual-text",
            "-p",
            "Describe the image.",
            "-i",
            input_image,
            "--ov-config",
            '{"ATTENTION_BACKEND": "PA"}',
        ],
    )
    with pytest.raises(subprocess.CalledProcessError) as error:
        run_sample(command, cwd=str(tmp_path))
    assert "PagedAttention" in error.value.output, error.value.output

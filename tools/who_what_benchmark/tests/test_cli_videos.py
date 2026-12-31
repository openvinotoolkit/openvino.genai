import subprocess  # nosec B404
import sys

import pandas as pd
import pytest
from test_cli_image import get_similarity
from conftest import convert_model, run_wwb
from whowhatbench.whowhat_metrics import VideoSimilarity


@pytest.mark.xfail(sys.platform == "darwin", reason="Not enough memory on macOS CI runners. Ticket CVS-179749")
@pytest.mark.xfail(sys.platform == "win32", reason="Access violation in OVLTXPipeline on Windows. Ticket CVS-179750")
@pytest.mark.parametrize(
    ("model_id", "model_type", "genai_args"),
    [
        (
            "optimum-intel-internal-testing/tiny-random-ltx-video",
            "text-to-video",
            ["--taylorseer-config", '{"disable_cache_after_step": 0}'],
        ),
        ("optimum-intel-internal-testing/tiny-random-ltx2", "text-to-video", []),
    ],
)
def test_video_model_genai(model_id, model_type, genai_args, tmp_path):
    GT_FILE = tmp_path / "gt.csv"
    MODEL_PATH = convert_model(model_id)

    run_wwb(
        [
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
            "--num-inference-steps",
            "2",
            "--video-frames-num",
            "9",
        ]
    )
    assert GT_FILE.exists()
    assert (tmp_path / "reference").exists()

    output = run_wwb(
        [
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
            "--genai",
            "--num-inference-steps",
            "2",
            "--video-frames-num",
            "9",
            "--output",
            tmp_path,
            *genai_args,
        ]
    )

    assert "Metrics for model" in output
    similarity = get_similarity(output)
    assert similarity >= 0.88
    assert (tmp_path / "target").exists()

    # test w/o models
    run_wwb(
        [
            "--target-data",
            tmp_path / "target.csv",
            "--num-samples",
            "1",
            "--gt-data",
            GT_FILE,
            "--device",
            "CPU",
            "--model-type",
            model_type,
            "--num-inference-steps",
            "2",
            "--video-frames-num",
            "9",
        ]
    )


@pytest.mark.xfail(sys.platform == "darwin", reason="Not enough memory on macOS CI runners. Ticket CVS-179749")
@pytest.mark.xfail(sys.platform == "win32", reason="Access violation in OVLTXPipeline on Windows. Ticket CVS-179750")
@pytest.mark.parametrize(
    ("model_id", "model_type"),
    [("optimum-intel-internal-testing/tiny-random-ltx-video", "text-to-video")],
)
def test_video_model_genai_with_taylorseer(model_id, model_type, tmp_path):
    GT_FILE = tmp_path / "gt.csv"
    MODEL_PATH = convert_model(model_id)

    run_wwb(
        [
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
            "--num-inference-steps",
            "4",
            "--video-frames-num",
            "9",
        ]
    )
    assert GT_FILE.exists()
    assert (tmp_path / "reference").exists()

    # Test with full TaylorSeer config
    output = run_wwb(
        [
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
            "--genai",
            "--num-inference-steps",
            "4",
            "--video-frames-num",
            "9",
            "--output",
            tmp_path,
            "--taylorseer-config",
            '{"cache_interval": 3, "disable_cache_before_step": 4, "disable_cache_after_step": -1}',
        ]
    )

    assert "Metrics for model" in output
    assert "TaylorSeer config:" in output
    similarity = get_similarity(output)
    assert similarity >= 0.97


@pytest.mark.xfail(sys.platform == "darwin", reason="Not enough memory on macOS CI runners. Ticket CVS-179749")
@pytest.mark.xfail(sys.platform == "win32", reason="Access violation in OVLTXPipeline on Windows. Ticket CVS-179750")
@pytest.mark.parametrize(
    ("model_id", "model_type"),
    [("optimum-intel-internal-testing/tiny-random-ltx-video", "image-to-video")],
)
def test_image2video_model_genai(model_id, model_type, tmp_path):
    GT_FILE = tmp_path / "gt.csv"
    MODEL_PATH = convert_model(model_id)

    run_wwb(
        [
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
            "--hf",
            "--num-inference-steps",
            "2",
            "--video-frames-num",
            "9",
        ]
    )
    assert GT_FILE.exists()
    assert (tmp_path / "reference").exists()

    output = run_wwb(
        [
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
            "--genai",
            "--num-inference-steps",
            "2",
            "--video-frames-num",
            "9",
            "--output",
            tmp_path,
        ]
    )

    assert "Metrics for model" in output
    similarity = get_similarity(output)
    assert similarity >= 0.88
    assert (tmp_path / "target").exists()

    # test w/o models
    run_wwb(
        [
            "--target-data",
            tmp_path / "target.csv",
            "--num-samples",
            "1",
            "--gt-data",
            GT_FILE,
            "--device",
            "CPU",
            "--model-type",
            model_type,
            "--num-inference-steps",
            "2",
            "--video-frames-num",
            "9",
        ]
    )


def run_test_with_lora(model_id, model_type, tmp_path, *, genai_threshold):
    if sys.platform == "darwin":
        pytest.xfail("Not enough memory on macOS CI runners. Ticket CVS-179749")
    if sys.platform == "win32":
        pytest.xfail("Access violation in OVLTXPipeline on Windows. Ticket CVS-179750")

    from ov_utils import get_ov_cache_dir, download_hf_files_to_cache

    gt_file = tmp_path / "gt.csv"
    model_path = convert_model(model_id)

    lora_cache_dir = get_ov_cache_dir() / "test_data" / "ltx_tiny_dummy_lora"
    lora_dir = download_hf_files_to_cache(
        "goyaladitya05/openvino-genai-test-files",
        lora_cache_dir,
        ["ltx_tiny_dummy_lora.safetensors"],
    )
    lora_file = lora_dir / "ltx_tiny_dummy_lora.safetensors"
    assert lora_file.exists(), f"LoRA adapter wasn't downloaded: {lora_file}"

    # 1) Generate GT using HF + LoRA
    run_wwb(
        [
            "--base-model",
            model_id,
            "--num-samples",
            "1",
            "--gt-data",
            gt_file,
            "--device",
            "CPU",
            "--model-type",
            model_type,
            "--num-inference-steps",
            "2",
            "--video-frames-num",
            "9",
            "--adapters",
            str(lora_file),
            "--alphas",
            "0.9",
            "--hf",
        ]
    )
    assert gt_file.exists(), f"GT wasn't generated: {gt_file}"
    assert (tmp_path / "reference").exists()

    # 2) Target: GenAI + LoRA
    outputs_genai = tmp_path / "genai_lora"
    out_genai = run_wwb(
        [
            "--target-model",
            model_path,
            "--num-samples",
            "1",
            "--gt-data",
            gt_file,
            "--device",
            "CPU",
            "--model-type",
            model_type,
            "--genai",
            "--num-inference-steps",
            "2",
            "--video-frames-num",
            "9",
            "--adapters",
            str(lora_file),
            "--alphas",
            "0.9",
            "--output",
            outputs_genai,
        ]
    )

    assert "Metrics for model" in out_genai
    assert (outputs_genai / "target").exists()
    similarity = get_similarity(out_genai)
    assert similarity >= genai_threshold

    # 3) GenAI + LoRA at load time, empty AdapterConfig at generate time
    outputs_empty = tmp_path / "genai_empty_adapters"
    out_empty = run_wwb(
        [
            "--target-model",
            model_path,
            "--num-samples",
            "1",
            "--gt-data",
            gt_file,
            "--device",
            "CPU",
            "--model-type",
            model_type,
            "--genai",
            "--num-inference-steps",
            "2",
            "--video-frames-num",
            "9",
            "--adapters",
            str(lora_file),
            "--alphas",
            "0.9",
            "--empty_adapters",
            "--output",
            outputs_empty,
        ]
    )
    assert "Metrics for model" in out_empty
    assert (outputs_empty / "target").exists()


@pytest.mark.parametrize(
    ("model_id", "model_type"),
    [("optimum-intel-internal-testing/tiny-random-ltx-video", "text-to-video")],
)
def test_video_model_genai_with_lora(model_id, model_type, tmp_path):
    run_test_with_lora(model_id, model_type, tmp_path, genai_threshold=0.88)


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (
            ["--model-type", "text-to-image", "--video-width", "64", "--video-height", "64"],
            "--video-width is supported only with --model-type text-to-video",
        ),
        (
            ["--model-type", "text-to-video", "--video-width", "64"],
            "--video-width and --video-height must be given together",
        ),
        (
            ["--model-type", "text-to-video", "--video-width", "960", "--video-height", "540"],
            "must be divisible by 32, got 960x540",
        ),
        (
            ["--model-type", "text-to-video", "--ltx2-distilled", "--genai"],
            "--ltx2-distilled is not supported with --genai",
        ),
    ],
)
def test_video_size_and_distilled_args_are_checked(args, message, tmp_path):
    with pytest.raises(subprocess.CalledProcessError) as error:
        run_wwb(["--gt-data", str(tmp_path / "gt.csv"), *args])
    assert message in error.value.output


@pytest.mark.xfail(sys.platform == "darwin", reason="Not enough memory on macOS CI runners. Ticket CVS-179749")
@pytest.mark.xfail(sys.platform == "win32", reason="Access violation in OVLTXPipeline on Windows. Ticket CVS-179750")
def test_video_model_ltx2_distilled(tmp_path):
    model_id = "optimum-intel-internal-testing/tiny-random-ltx2.5"
    gt_file = tmp_path / "gt.csv"
    model_path = convert_model(model_id)
    # one size for every prompt and more frames than the 32 that ViViT takes
    video_args = [
        "--model-type",
        "text-to-video",
        "--num-samples",
        "1",
        "--ltx2-distilled",
        "--video-width",
        "96",
        "--video-height",
        "64",
        "--video-frames-num",
        "41",
    ]

    run_wwb(["--base-model", model_id, "--gt-data", gt_file, "--hf", *video_args])
    gt = pd.read_csv(gt_file)
    assert gt["width"].tolist() == [96] and gt["height"].tolist() == [64]
    assert VideoSimilarity.load_video_frames(gt["videos"][0]).shape == (41, 64, 96, 3)

    output = run_wwb(
        ["--target-model", model_path, "--gt-data", gt_file, "--device", "CPU", "--output", tmp_path, *video_args]
    )

    assert "Metrics for model" in output
    assert get_similarity(output) >= 0.88
    target = pd.read_csv(tmp_path / "target.csv")
    assert VideoSimilarity.load_video_frames(target["videos"][0]).shape == (41, 64, 96, 3)

# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import json
import logging
import sys
from types import SimpleNamespace
from unittest.mock import ANY, Mock

import cv2
import numpy as np
import pandas as pd
import pytest
import torch
from diffusers.utils import export_to_video
from PIL import Image
from transformers import VivitImageProcessor
from whowhatbench import wwb
from whowhatbench.image2video_evaluator import Image2VideoEvaluator
from whowhatbench.model_loaders import GenAIModelWrapper
from whowhatbench.text2video_evaluator import (
    LARGER_VIDEO_PROMPTS_FILE,
    Text2VideoEvaluator,
    check_ltx2_5_distilled,
    is_ltx2_5_pipeline,
    ltx2_distilled_kwargs,
)
from whowhatbench.whowhat_metrics import VideoSimilarity

# The frame size of _write_video: export_to_video would resize a frame to a multiple of 16 pixels
VIDEO_WIDTH, VIDEO_HEIGHT = 48, 32
VIDEO_FRAME_BYTES = VIDEO_WIDTH * VIDEO_HEIGHT * 3
# The transformer config of an LTX-2.5 pipeline loaded from the Hub cache
LTX2_5_SNAPSHOT = "/hf/hub/models--Lightricks--LTX-2.5-Diffusers/snapshots/0123abcd"
LTX2_5_TRANSFORMER = {"use_keyframes_abs_pos_embedding": True, "_name_or_path": f"{LTX2_5_SNAPSHOT}/transformer"}
# The scheduler of Lightricks/LTX-2.5-Diffusers, and the one that its model card sets up for the full transformer
DISTILLED_SCHEDULER = {"use_dynamic_shifting": False, "shift_terminal": None}
FULL_SCHEDULER = {"use_dynamic_shifting": True, "shift_terminal": 0.1}


def _configure_evaluator(evaluator, test_data):
    evaluator.test_data = test_data
    evaluator.num_samples = None
    evaluator.num_inference_steps = 1
    evaluator.num_frames = 9
    evaluator.frame_rate = 25
    evaluator.seed = 42
    evaluator.decode_timestep = 0.4
    evaluator.decode_noise_scale = 0.7
    evaluator.is_genai = False
    evaluator.empty_adapters = False


def test_text2video_missing_optional_columns_use_defaults(monkeypatch, tmp_path):
    evaluator = Text2VideoEvaluator.__new__(Text2VideoEvaluator)
    _configure_evaluator(
        evaluator,
        {
            "prompt": ["minimal dataset"],
            "decode_timestep": [0.2],
            "decode_noise_scale": [0.3],
        },
    )
    calls = []

    def generate_video(_model, **kwargs):
        calls.append(kwargs)
        return []

    monkeypatch.setattr("whowhatbench.text2video_evaluator.export_to_video", lambda *_args: None)
    result = evaluator._generate_data(None, generate_video, str(tmp_path))

    assert result[["negative_prompt", "width", "height", "guidance_scale"]].to_dict("records") == [
        {
            "negative_prompt": "",
            "width": Text2VideoEvaluator.DEF_WIDTH,
            "height": Text2VideoEvaluator.DEF_HEIGHT,
            "guidance_scale": Text2VideoEvaluator.DEF_GUIDANCE_SCALE,
        }
    ]
    actual_generation_values = [
        (
            call["negative_prompt"],
            call["width"],
            call["height"],
            call["guidance_scale"],
            call["guidance_rescale"],
        )
        for call in calls
    ]
    assert actual_generation_values == [
        (
            "",
            Text2VideoEvaluator.DEF_WIDTH,
            Text2VideoEvaluator.DEF_HEIGHT,
            Text2VideoEvaluator.DEF_GUIDANCE_SCALE,
            Text2VideoEvaluator.DEF_GUIDANCE_RESCALE,
        )
    ]


@pytest.mark.parametrize(
    ("evaluator_class", "evaluator_module", "include_images"),
    [
        (Text2VideoEvaluator, "text2video_evaluator", False),
        (Image2VideoEvaluator, "image2video_evaluator", True),
    ],
    ids=["text-to-video", "image-to-video"],
)
def test_video_decode_parameters_treat_nan_as_missing_and_preserve_zero(
    monkeypatch, tmp_path, evaluator_class, evaluator_module, include_images
):
    evaluator = evaluator_class.__new__(evaluator_class)
    test_data = {
        "prompt": ["missing timestep", "missing noise scale"],
        "negative_prompt": ["", ""],
        "width": [32, 32],
        "height": [32, 32],
        "guidance_scale": [1.0, 1.0],
        "decode_timestep": [float("nan"), 0.0],
        "decode_noise_scale": [0.0, float("nan")],
    }
    if include_images:
        test_data["images"] = [Image.new("RGB", (32, 32)), Image.new("RGB", (32, 32))]
        evaluator.image_dir = None
    _configure_evaluator(evaluator, test_data)
    calls = []

    def generate_video(_model, **kwargs):
        calls.append(kwargs)
        return []

    monkeypatch.setattr(f"whowhatbench.{evaluator_module}.export_to_video", lambda *_args: None)
    result = evaluator._generate_data(None, generate_video, str(tmp_path))

    assert [(call["decode_timestep"], call["decode_noise_scale"]) for call in calls] == [
        (0.4, 0.0),
        (0.0, 0.7),
    ]
    assert result["decode_timestep"].tolist() == [0.4, 0.0]
    assert result["decode_noise_scale"].tolist() == [0.0, 0.7]


@pytest.mark.parametrize("image_column", ["images", "image", None], ids=["images", "image", "image-dir"])
def test_csv_image2video_conditioning_image_sources(monkeypatch, tmp_path, image_column):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    image = Image.new("RGB", (32, 32), color=(12, 34, 56))
    image.save(image_dir / "0.png")
    dataset_path = tmp_path / "dataset.csv"
    if image_column is None:
        dataset_path.write_text("prompts\ntest prompt\n", encoding="utf-8")
    else:
        dataset_path.write_text(f"prompts,{image_column}\ntest prompt,0.png\n", encoding="utf-8")

    test_data = wwb.load_prompts(SimpleNamespace(dataset=str(dataset_path), model_type="image-to-video"))
    evaluator = Image2VideoEvaluator.__new__(Image2VideoEvaluator)
    _configure_evaluator(evaluator, test_data)
    evaluator.image_dir = str(image_dir)
    calls = []

    def generate_video(_model, **kwargs):
        calls.append(kwargs)
        return []

    monkeypatch.setattr("whowhatbench.image2video_evaluator.export_to_video", lambda *_args: None)
    evaluator._generate_data(None, generate_video, str(tmp_path / "videos"))

    assert len(calls) == 1
    assert calls[0]["image"].mode == "RGB"
    assert calls[0]["image"].size == image.size
    assert calls[0]["image"].tobytes() == image.tobytes()


def test_load_prompts_preserves_video_dataset_columns(monkeypatch):
    class Dataset:
        @staticmethod
        def to_dict():
            return {
                "caption": ["prompt"],
                "decode_timestep": [0.2],
                "decode_noise_scale": [0.3],
            }

    class Args:
        dataset = "video-dataset"
        split = "test"
        dataset_field = "caption"
        model_type = "text-to-video"

    monkeypatch.setattr("whowhatbench.wwb.load_dataset", lambda **_kwargs: Dataset())

    assert wwb.load_prompts(Args()) == {
        "prompt": ["prompt"],
        "decode_timestep": [0.2],
        "decode_noise_scale": [0.3],
    }


@pytest.mark.parametrize("model_type", ["text-to-video", "image-to-video"])
@pytest.mark.parametrize(
    ("cli_options", "dataset_values", "expected_values"),
    [
        ([], {}, (None, None)),
        (["--decode-timestep", "0.2", "--decode-noise-scale", "0.3"], {}, (0.2, 0.3)),
        (
            ["--decode-timestep", "0.2", "--decode-noise-scale", "0.3"],
            {"decode_timestep": [0.4], "decode_noise_scale": [0.5]},
            (0.4, 0.5),
        ),
    ],
    ids=["defaults", "explicit-cli", "dataset-overrides-cli"],
)
def test_video_decode_cli_options_reach_generation(
    monkeypatch, tmp_path, model_type, cli_options, dataset_values, expected_values
):
    calls = []

    def generate_video(_model, **kwargs):
        calls.append(kwargs)
        return []

    dataset_rows = {"prompt": ["test prompt"], **dataset_values}
    if model_type == "image-to-video":
        dataset_rows["images"] = [Image.new("RGB", (32, 32))]

    monkeypatch.setattr(
        sys, "argv", ["wwb", "--model-type", model_type, "--genai", "--gt-data", str(tmp_path / "gt.csv"), *cli_options]
    )
    monkeypatch.setattr(wwb, "load_prompts", lambda _args: dataset_rows)
    monkeypatch.setattr(wwb, "genai_gen_text2video", generate_video)
    monkeypatch.setattr(wwb, "genai_gen_image2video", generate_video)
    monkeypatch.setattr("whowhatbench.text2video_evaluator.VideoSimilarity", lambda: None)
    monkeypatch.setattr("whowhatbench.text2video_evaluator.export_to_video", lambda *_args: None)
    monkeypatch.setattr("whowhatbench.image2video_evaluator.export_to_video", lambda *_args: None)

    evaluator = wwb.create_evaluator(object(), wwb.parse_args())

    assert evaluator.test_data == dataset_rows
    assert len(calls) == 1
    if expected_values == (None, None):
        assert "decode_timestep" not in calls[0]
        assert "decode_noise_scale" not in calls[0]
        assert "decode_timestep" not in evaluator.gt_data.columns
        assert "decode_noise_scale" not in evaluator.gt_data.columns
    else:
        assert (calls[0]["decode_timestep"], calls[0]["decode_noise_scale"]) == expected_values
        assert evaluator.gt_data["decode_timestep"].tolist() == [expected_values[0]]
        assert evaluator.gt_data["decode_noise_scale"].tolist() == [expected_values[1]]


@pytest.mark.parametrize(
    ("evaluator_class", "evaluator_module", "include_images"),
    [
        (Text2VideoEvaluator, "text2video_evaluator", False),
        (Image2VideoEvaluator, "image2video_evaluator", True),
    ],
    ids=["text-to-video", "image-to-video"],
)
def test_video_evaluator_preserves_positional_args_and_legacy_callback(
    monkeypatch, tmp_path, evaluator_class, evaluator_module, include_images
):
    calls = []

    if include_images:

        def legacy_gen_video_fn(
            model,
            prompt,
            image,
            negative_prompt,
            num_inference_steps,
            width,
            height,
            num_frames,
            frame_rate,
            guidance_scale,
            guidance_rescale,
            generator,
            empty_adapters,
        ):
            calls.append((prompt, width, height))
            return []
    else:

        def legacy_gen_video_fn(
            model,
            prompt,
            negative_prompt,
            num_inference_steps,
            width,
            height,
            num_frames,
            frame_rate,
            guidance_scale,
            guidance_rescale,
            generator,
            empty_adapters,
        ):
            calls.append((prompt, width, height))
            return []

    test_data = {"prompt": ["legacy callback"]}
    if include_images:
        test_data["images"] = [Image.new("RGB", (32, 32))]

    monkeypatch.setattr("whowhatbench.text2video_evaluator.VideoSimilarity", lambda: None)
    monkeypatch.setattr(f"whowhatbench.{evaluator_module}.export_to_video", lambda *_args: None)

    # 7th positional argument is crop_prompts (False), not decode_timestep
    evaluator = evaluator_class(
        object(),
        str(tmp_path / "gt.csv"),
        test_data,
        "similarity",
        1,
        9,
        False,
        1,
        legacy_gen_video_fn,
    )

    assert evaluator.crop_prompt is False
    assert evaluator.decode_timestep is None
    assert evaluator.decode_noise_scale is None
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("evaluator_class", "test_data"),
    [
        (Text2VideoEvaluator, {"prompt": ["prompt"]}),
        (Image2VideoEvaluator, {"prompt": ["prompt"], "images": [Image.new("RGB", (32, 32))]}),
    ],
    ids=["text-to-video", "image-to-video"],
)
def test_video_generation_gets_the_default_frame_count_without_num_frames(
    monkeypatch, tmp_path, evaluator_class, test_data
):
    generate_video = Mock(return_value=[])
    monkeypatch.setattr("whowhatbench.text2video_evaluator.VideoSimilarity", lambda: None)
    monkeypatch.setattr("whowhatbench.text2video_evaluator.export_to_video", lambda *_args: None)
    monkeypatch.setattr("whowhatbench.image2video_evaluator.export_to_video", lambda *_args: None)

    evaluator_class(
        base_model=object(), gt_data=str(tmp_path / "gt.csv"), test_data=test_data, gen_video_fn=generate_video
    )

    assert generate_video.call_args.kwargs["num_frames"] == evaluator_class.DEF_NUM_FRAMES


def _write_video(path, num_frames):
    """Writes a black MP4 video of `num_frames` frames of VIDEO_WIDTH x VIDEO_HEIGHT and returns its path."""
    return export_to_video([np.zeros((VIDEO_HEIGHT, VIDEO_WIDTH, 3))] * num_frames, str(path))


def test_video_similarity_scores_every_frame(tmp_path):
    similarity = VideoSimilarity.__new__(VideoSimilarity)  # no ViViT or LPIPS download: the scorers are mocks
    similarity.get_embedding = Mock(return_value=0.9)
    similarity.get_ssim = Mock(return_value=[0.8])
    similarity.get_lpips = Mock(return_value=0.1)
    similarity.get_temporal_lpips = Mock(return_value=0.2)
    # more frames than the 32 that ViViT takes, and fewer
    videos = pd.DataFrame({"videos": [_write_video(tmp_path / f"{frames}.mp4", frames) for frames in (41, 9)]})

    summary, per_video = similarity.evaluate(videos, videos)

    for scorer in (similarity.get_embedding, similarity.get_ssim, similarity.get_lpips, similarity.get_temporal_lpips):
        assert [len(call.args[0]) for call in scorer.call_args_list] == [41, 9]  # the frame count of each video pair
    assert summary == {"similarity": pytest.approx(0.9)}
    assert per_video == {
        "similarity": [0.9, 0.9],
        "SSIM (higher is better, 1.0 best)": [0.8, 0.8],
        "LPIPS (lower is better, 0 best)": [0.1, 0.1],
        "tLPIPS (lower is better, 0 best)": [0.2, 0.2],
    }


def test_match_frames_compares_the_common_frames_of_videos_of_one_size(caplog):
    gold = np.zeros((17, 32, 48, 3), dtype=np.uint8)  # 17 frames of 48x32

    with caplog.at_level(logging.WARNING):
        matched = VideoSimilarity.match_frames("gold.mp4", "shorter.mp4", gold, gold[:9])

    assert [len(video) for video in matched] == [9, 9]
    assert "only the first 9 are compared" in caplog.text


def test_match_frames_compares_the_only_videos_of_one_size(caplog):
    gold = np.zeros((17, 32, 48, 3), dtype=np.uint8)  # 17 frames of 48x32
    larger = np.zeros((17, 64, 96, 3), dtype=np.uint8)  # 17 frames of 96x64

    with pytest.raises(ValueError, match="gold.mp4 is 48x32, larger.mp4 is 96x64"):
        VideoSimilarity.match_frames("gold.mp4", "larger.mp4", gold, larger)


def _record_decoded_frames(monkeypatch, hide_frame_count):
    """Makes cv2.VideoCapture append the frames it decodes to the returned list and, with `hide_frame_count`, report
    no frame count, as OpenCV does for some files."""
    decoded = []
    open_video = cv2.VideoCapture

    class VideoCapture:  # a wrapper: subclasses of cv2.VideoCapture can crash the interpreter on exit
        def __init__(self, path):
            self.capture = open_video(path)

        def get(self, prop):
            return 0 if hide_frame_count and prop == cv2.CAP_PROP_FRAME_COUNT else self.capture.get(prop)

        def read(self):
            ok, frame = self.capture.read()
            if ok:
                decoded.append(frame)
            return ok, frame

        def release(self):
            self.capture.release()

    monkeypatch.setattr(cv2, "VideoCapture", VideoCapture)
    return decoded


def test_load_video_frames_rejects_videos_over_max_bytes(tmp_path):
    path = _write_video(tmp_path / "video.mp4", 41)

    with pytest.raises(ValueError, match=f"has more than 8 frames of {VIDEO_WIDTH}x{VIDEO_HEIGHT}"):
        VideoSimilarity.load_video_frames(path, max_bytes=9 * VIDEO_FRAME_BYTES - 1)  # a byte short of 9 frames


@pytest.mark.parametrize(
    ("hide_frame_count", "decoded_frames"),
    [
        (False, 0),  # the frame count in the file rejects the video before decoding
        (True, 9),  # without it, the decoding stops at the first frame over the limit
    ],
    ids=["frame-count", "no-frame-count"],
)
def test_load_video_frames_stops_decoding_at_max_bytes(tmp_path, monkeypatch, hide_frame_count, decoded_frames):
    path = _write_video(tmp_path / "video.mp4", 41)
    decoded = _record_decoded_frames(monkeypatch, hide_frame_count)

    with pytest.raises(ValueError):
        VideoSimilarity.load_video_frames(path, max_bytes=9 * VIDEO_FRAME_BYTES - 1)  # 8 frames fit

    assert len(decoded) == decoded_frames


# without the frame count in the file, the decoding reads to the end of the video
@pytest.mark.parametrize("hide_frame_count", [False, True], ids=["frame-count", "no-frame-count"])
def test_load_video_frames_loads_videos_within_max_bytes(tmp_path, monkeypatch, hide_frame_count):
    path = _write_video(tmp_path / "video.mp4", 41)
    _record_decoded_frames(monkeypatch, hide_frame_count)

    assert len(VideoSimilarity.load_video_frames(path, max_bytes=41 * VIDEO_FRAME_BYTES)) == 41


@pytest.mark.parametrize(
    ("frames", "height", "width", "num_views", "end_frame"),
    [
        (41, 32, 56, 2 * 2, 41),  # 2 clips x 2 crops: the frame is 224x392 after resizing
        (33, 32, 64, 1 * 2, 32),  # 32 + 1 frames: 1 clip before the last frame; 2:1: 2 crops without overlap
        (9, 32, 56, 1 * 2, 32),  # stretched to 32 frames: 1 clip
        (32, 48, 48, 1 * 1, 32),  # square: 1 crop
        (32, 56, 32, 1 * 2, 32),  # portrait: the crops run down the frame
        (32, 128, 129, 1 * 2, 32),  # 224x225 after resizing: a second crop scores the last column
    ],
)
def test_vivit_views_cover_all_frames_and_the_whole_frame(frames, height, width, num_views, end_frame):
    similarity = VideoSimilarity.__new__(VideoSimilarity)
    similarity.embeds_model_frame_num = 32
    similarity.processor = VivitImageProcessor()  # the defaults of google/vivit-b-16x2: 224x224 crops, no download
    # in memory: export_to_video would resize a frame to a multiple of 16 pixels
    video = np.random.default_rng(0).integers(0, 256, (frames, height, width, 3), dtype=np.uint8)

    views = torch.stack(list(similarity.get_vivit_views(video)))

    assert views.shape == (num_views, 32, 3, 224, 224)
    # the views start at the top left corner of the first frame and end at the bottom right corner of the last one
    # (of the frame before it, when a single last frame is left over)
    full = similarity.processor(list(video), size={"shortest_edge": 224}, do_center_crop=False, return_tensors="pt")
    full = full["pixel_values"][0]
    if frames < 32:
        full = full[np.linspace(0, frames - 1, 32).astype(int)]
    assert torch.equal(views[0], full[:32, :, :224, :224])
    assert torch.equal(views[-1], full[end_frame - 32 : end_frame, :, -224:, -224:])


def test_temporal_lpips_scales_the_frame_differences_by_the_pixel_range():
    similarity = VideoSimilarity.__new__(VideoSimilarity)
    similarity.lpips_model = Mock(return_value=torch.tensor(0.5))
    # videos of a single pixel, by its value in each frame
    gold = np.array([0, 10, 30, 30], dtype=np.uint8).reshape(-1, 1, 1, 1)  # changes by 10, 20, 0
    prediction = np.array([100, 104, 100, 100], dtype=np.uint8).reshape(-1, 1, 1, 1)  # by 4, -4, 0
    still = np.full((4, 1, 1, 1), 7, dtype=np.uint8)

    assert similarity.get_temporal_lpips(gold, prediction) == pytest.approx(0.5)
    assert similarity.get_temporal_lpips(still, still) == pytest.approx(0.5)
    assert np.isnan(similarity.get_temporal_lpips(gold[:1], prediction[:1]))  # a single frame has no motion

    # LPIPS gets the frame differences of both videos divided by 255, not by the largest one of each video
    lpips_inputs = [diff.item() for call in similarity.lpips_model.call_args_list for diff in call.args]
    assert lpips_inputs == pytest.approx([diff / 255 for diff in [10, 4, 20, -4, 0, 0] + [0, 0] * 3])


def _pipeline(transformer_config, scheduler_config=DISTILLED_SCHEDULER):
    """A mock of a Diffusers text-to-video pipeline with the configs of its transformer and scheduler."""
    return Mock(
        transformer=SimpleNamespace(config=transformer_config),
        scheduler=SimpleNamespace(config=scheduler_config),
        return_value=SimpleNamespace(frames=[[]]),
    )


def _genai_pipeline(model_dir, transformer_config, scheduler_config=DISTILLED_SCHEDULER):
    """A mock of a GenAI text-to-video pipeline, whose model directory has the configs of its transformer and
    scheduler."""
    configs = {
        "model_index.json": {"_class_name": "LTX2Pipeline"},
        "transformer/config.json": transformer_config,
        "scheduler/scheduler_config.json": scheduler_config,
    }
    for name, config in configs.items():
        (model_dir / name).parent.mkdir(parents=True, exist_ok=True)
        (model_dir / name).write_text(json.dumps(config))
    return GenAIModelWrapper(Mock(spec=["generate"]), str(model_dir), "text-to-video")


@pytest.fixture
def offline_evaluator(monkeypatch):
    """Text2VideoEvaluator without ViViT/LPIPS downloads and without writing the videos."""
    monkeypatch.setattr("whowhatbench.text2video_evaluator.VideoSimilarity", lambda: None)
    monkeypatch.setattr("whowhatbench.text2video_evaluator.export_to_video", lambda *_args: None)


@pytest.mark.parametrize("genai", [False, True], ids=["diffusers", "genai"])
@pytest.mark.parametrize(
    ("transformer_config", "expected"),
    [
        ({"use_keyframes_abs_pos_embedding": True}, True),
        ({"use_keyframes_abs_pos_embedding": False}, False),
        ({}, False),  # LTX-Video, LTX-2.0/2.3
    ],
    ids=["ltx2.5", "flag-off", "no-flag"],
)
def test_is_ltx2_5_pipeline(tmp_path, genai, transformer_config, expected):
    # GenAI: the transformer config is read from the model directory
    model = _genai_pipeline(tmp_path, transformer_config) if genai else _pipeline(transformer_config)

    assert is_ltx2_5_pipeline(model) is expected


def test_is_ltx2_5_pipeline_is_false_without_a_transformer():
    assert is_ltx2_5_pipeline(object()) is False


@pytest.mark.parametrize(
    "name_or_path",
    [
        f"{LTX2_5_SNAPSHOT}/transformer",
        "/saved_pipeline/transformer",  # saved and reloaded: the folder of the last load
        "Lightricks/LTX-2.5-Diffusers",  # a transformer loaded on its own records the repository only
        None,
    ],
)
def test_check_ltx2_5_distilled_accepts_the_scheduler_of_the_distilled_transformer(name_or_path):
    check_ltx2_5_distilled(_pipeline({**LTX2_5_TRANSFORMER, "_name_or_path": name_or_path}))


@pytest.mark.parametrize(
    ("name_or_path", "scheduler_config"),
    [
        ("/saved_pipeline/transformer", FULL_SCHEDULER),  # saved and reloaded, set up as the model card shows
        (f"{LTX2_5_SNAPSHOT}/transformer", {**DISTILLED_SCHEDULER, "use_dynamic_shifting": True}),
        (f"{LTX2_5_SNAPSHOT}/transformer", {**DISTILLED_SCHEDULER, "shift_terminal": 0.1}),
        (f"{LTX2_5_SNAPSHOT}/transformer_full", DISTILLED_SCHEDULER),  # without the scheduler of the full transformer
        ("C:\\models\\ltx-2.5\\transformer_full\\", DISTILLED_SCHEDULER),  # Windows, with a trailing separator
    ],
)
def test_check_ltx2_5_distilled_rejects_pipelines_of_the_full_transformer(name_or_path, scheduler_config):
    model = _pipeline({**LTX2_5_TRANSFORMER, "_name_or_path": name_or_path}, scheduler_config)

    with pytest.raises(ValueError, match="supported only with its distilled transformer"):
        check_ltx2_5_distilled(model)


def test_check_ltx2_5_distilled_reads_the_scheduler_config_of_a_genai_export(tmp_path):
    check_ltx2_5_distilled(_genai_pipeline(tmp_path / "distilled", LTX2_5_TRANSFORMER))
    with pytest.raises(ValueError, match="use_dynamic_shifting=True and shift_terminal=0.1"):
        check_ltx2_5_distilled(_genai_pipeline(tmp_path / "full", LTX2_5_TRANSFORMER, FULL_SCHEDULER))


@pytest.mark.parametrize(
    ("scheduler_config", "options", "message"),
    [
        (FULL_SCHEDULER, {}, "LTX-2.5 is supported only with its distilled transformer"),
        (DISTILLED_SCHEDULER, {"num_inference_steps": 8}, "--num-inference-steps cannot be used with LTX-2.5"),
    ],
)
def test_ltx2_5_is_rejected(tmp_path, offline_evaluator, scheduler_config, options, message):
    model = _pipeline(LTX2_5_TRANSFORMER, scheduler_config)

    with pytest.raises(ValueError, match=message):
        Text2VideoEvaluator(base_model=model, gt_data=str(tmp_path / "gt.csv"), num_samples=1, **options)

    model.assert_not_called()


def test_ltx2_5_pipeline_is_sampled_with_the_distilled_recipe_and_its_prompts(tmp_path, offline_evaluator):
    utils = pytest.importorskip("diffusers.pipelines.ltx2.utils")
    model = _pipeline(LTX2_5_TRANSFORMER)

    evaluator = Text2VideoEvaluator(
        base_model=model, gt_data=str(tmp_path / "gt.csv"), num_samples=2, decode_timestep=0.05
    )

    prompts = evaluator.collect_default_data(LARGER_VIDEO_PROMPTS_FILE)[:2]
    calls = [call.kwargs for call in model.call_args_list]
    assert [call["prompt"] for call in calls] == [row["prompt"] for row in prompts]
    for call in calls:
        assert (call["width"], call["height"], call["num_frames"]) == (1024, 512, 129)
        assert call["sigmas"] == list(utils.DISTILLED_SIGMA_VALUES) and call["guidance_scale"] == 1.0
        assert "negative_prompt" not in call and "num_inference_steps" not in call
        assert call["decode_timestep"] == 0.05 and "decode_noise_scale" not in call
    assert evaluator.gt_data[["width", "height", "num_frames"]].values.tolist() == [[1024, 512, 129]] * 2


def test_ltx2_5_genai_pipeline_is_sampled_with_the_same_recipe(tmp_path, offline_evaluator):
    pytest.importorskip("diffusers.pipelines.ltx2.utils")
    model = _genai_pipeline(tmp_path / "model", LTX2_5_TRANSFORMER)
    model.generate.return_value = SimpleNamespace(video=SimpleNamespace(data=[np.zeros((1, 2, 2, 3), np.uint8)]))
    genai_gen_video_fn = Mock()

    evaluator = Text2VideoEvaluator(
        base_model=model,
        gt_data=str(tmp_path / "gt.csv"),
        num_samples=1,
        gen_video_fn=genai_gen_video_fn,
        is_genai=True,
    )

    # exactly these arguments: GenAI would sample with a num_inference_steps instead of the sigmas
    recipe = {**ltx2_distilled_kwargs(), "width": 1024, "height": 512, "num_frames": 129, "frame_rate": 25.0}
    model.generate.assert_called_once_with(evaluator.gt_data["prompt"][0], generator=ANY, **recipe)
    genai_gen_video_fn.assert_not_called()
    assert evaluator.gt_data["guidance_scale"].tolist() == [1.0]

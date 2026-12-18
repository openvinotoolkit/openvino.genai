# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Offline tests for the video similarity metrics and LTX-2.5 generation: no model download, tiny videos."""

import json
import logging
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import pytest
import torch
from diffusers.utils import export_to_video
from transformers import VivitImageProcessor
from whowhatbench import text2video_evaluator, whowhat_metrics
from whowhatbench.model_loaders import GenAIModelWrapper
from whowhatbench.text2video_evaluator import (
    LTX2_5_PROMPTS_FILE,
    Text2VideoEvaluator,
    is_ltx2_5_distilled,
    is_ltx2_5_pipeline,
)
from whowhatbench.whowhat_metrics import VideoSimilarity

SSIM_KEY = "SSIM (higher is better, 1.0 best)"
LPIPS_KEY = "LPIPS (lower is better, 0 best)"
TLPIPS_KEY = "tLPIPS (lower is better, 0 best)"
# The transformer configs of an LTX-2.5 pipeline loaded from the Hub cache, by the folder of its transformer
LTX2_5_SNAPSHOT = "/hf/hub/models--Lightricks--LTX-2.5-Diffusers/snapshots/0123abcd"
LTX2_5_DISTILLED = {"use_keyframes_abs_pos_embedding": True, "_name_or_path": f"{LTX2_5_SNAPSHOT}/transformer"}
LTX2_5_FULL = {"use_keyframes_abs_pos_embedding": True, "_name_or_path": f"{LTX2_5_SNAPSHOT}/transformer_full"}


def _write_video(path, frames, shift=0, height=32, width=48):
    """A moving gradient; `shift` changes the content so two videos differ."""
    yy, xx = np.mgrid[0:height, 0:width]
    video = [
        np.stack([(xx * 5 + 7 * t + shift) % 256, (yy * 8) % 256, np.full_like(xx, 90)], -1).astype(np.uint8)
        for t in range(frames)
    ]
    export_to_video(video, str(path), fps=8)
    return str(path)


def _record_frames(similarity, monkeypatch):
    """Stubs the scorers of `similarity`; returns the frame counts each of them was given, per video pair."""
    seen = {"vivit": [], "ssim": [], "lpips": [], "tlpips": []}

    def scorer(name, value):
        def score(gold, prediction):
            assert gold.shape == prediction.shape
            seen[name].append(len(gold))
            return value

        return score

    monkeypatch.setattr(similarity, "get_embedding", scorer("vivit", 0.9))
    monkeypatch.setattr(similarity, "get_ssim", scorer("ssim", [0.8]))
    monkeypatch.setattr(similarity, "get_lpips", scorer("lpips", 0.1))
    monkeypatch.setattr(similarity, "get_temporal_lpips", scorer("tlpips", 0.2))
    return seen


def _count_decoded_frames(monkeypatch, frame_count=None):
    """Counts the frames VideoSimilarity decodes; `frame_count` replaces the frame count in the file."""
    decoded = []
    opencv_capture = cv2.VideoCapture

    class VideoCapture:  # a wrapper: subclasses of cv2.VideoCapture can crash the interpreter on exit
        def __init__(self, path):
            self.capture = opencv_capture(path)

        def get(self, prop):
            if prop == cv2.CAP_PROP_FRAME_COUNT and frame_count is not None:
                return frame_count
            return self.capture.get(prop)

        def read(self):
            ok, frame = self.capture.read()
            decoded.extend([frame] * ok)
            return ok, frame

        def release(self):
            self.capture.release()

    monkeypatch.setattr(whowhat_metrics.cv2, "VideoCapture", VideoCapture)
    return decoded


def test_video_similarity_scores_every_frame(tmp_path, monkeypatch):
    similarity = VideoSimilarity.__new__(VideoSimilarity)  # no ViViT/LPIPS download: the scorers are stubbed
    seen = _record_frames(similarity, monkeypatch)
    # more frames than the 32 that ViViT takes, and fewer: all of them are scored, none is repeated
    long_videos = [_write_video(tmp_path / f"long_{i}.mp4", 41, shift=40 * i) for i in range(2)]
    short_videos = [_write_video(tmp_path / f"short_{i}.mp4", 9, shift=40 * i) for i in range(2)]
    gold = pd.DataFrame({"videos": [long_videos[0], short_videos[0]]})
    prediction = pd.DataFrame({"videos": [long_videos[1], short_videos[1]]})

    summary, per_video = similarity.evaluate(gold, prediction)

    assert seen == {"vivit": [41, 9], "ssim": [41, 9], "lpips": [41, 9], "tlpips": [41, 9]}
    assert summary == {"similarity": pytest.approx(0.9)}
    assert per_video == {"similarity": [0.9] * 2, SSIM_KEY: [0.8] * 2, LPIPS_KEY: [0.1] * 2, TLPIPS_KEY: [0.2] * 2}


def test_video_similarity_compares_the_common_frames_of_videos_of_one_size(tmp_path, monkeypatch, caplog):
    similarity = VideoSimilarity.__new__(VideoSimilarity)
    seen = _record_frames(similarity, monkeypatch)
    gold = pd.DataFrame({"videos": [_write_video(tmp_path / "gold.mp4", 17)]})
    shorter = pd.DataFrame({"videos": [_write_video(tmp_path / "shorter.mp4", 9, shift=40)]})
    larger = pd.DataFrame({"videos": [_write_video(tmp_path / "larger.mp4", 17, height=64, width=96)]})

    with caplog.at_level(logging.WARNING):
        similarity.evaluate(gold, shorter)

    assert seen["ssim"] == [9] and "only the first 9 are compared" in caplog.text
    with pytest.raises(ValueError, match="gold.mp4 is 48x32, .*larger.mp4 is 96x64"):
        similarity.evaluate(gold, larger)


@pytest.mark.parametrize("frame_count", [None, 0])  # 0: OpenCV reports no frame count for some files
def test_load_video_frames_rejects_videos_over_max_bytes(tmp_path, monkeypatch, frame_count):
    path = _write_video(tmp_path / "video.mp4", 41)  # 32x48 frames
    decoded = _count_decoded_frames(monkeypatch, frame_count)

    assert len(VideoSimilarity.load_video_frames(path, max_bytes=41 * 32 * 48 * 3)) == 41
    decoded.clear()
    with pytest.raises(ValueError, match="has more than 40 frames of 48x32"):
        VideoSimilarity.load_video_frames(path, max_bytes=41 * 32 * 48 * 3 - 1)
    # the frame count in the file rejects the video before decoding; without it, the decoding stops at the limit
    assert len(decoded) == (0 if frame_count is None else 41)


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
    # in memory: an encoded video would be padded to a multiple of 16 pixels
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


def test_temporal_lpips_normalizes_by_the_largest_difference_of_each_video():
    similarity = VideoSimilarity.__new__(VideoSimilarity)
    pairs = []
    similarity.lpips_model = lambda gold, prediction: pairs.append((gold, prediction)) or torch.tensor(0.5)
    rng = np.random.default_rng(0)
    gold = rng.integers(0, 256, (5, 8, 12, 3), dtype=np.uint8)
    prediction = rng.integers(100, 140, (5, 8, 12, 3), dtype=np.uint8)
    still = np.repeat(gold[:1], 5, axis=0)

    assert similarity.get_temporal_lpips(gold, prediction) == pytest.approx(0.5)
    assert similarity.get_temporal_lpips(still, still) == pytest.approx(0.5)
    assert np.isnan(similarity.get_temporal_lpips(gold[:1], prediction[:1]))

    def expected(video):
        diffs = torch.from_numpy(np.diff(video.astype(np.float32), axis=0)).permute(0, 3, 1, 2)
        max_diff = diffs.abs().max()
        return diffs / max_diff if max_diff else diffs

    assert len(pairs) == 8
    for i, (gold_diff, prediction_diff) in enumerate(pairs[:4]):
        assert torch.equal(gold_diff, expected(gold)[i : i + 1])
        assert torch.equal(prediction_diff, expected(prediction)[i : i + 1])
        assert gold_diff.abs().max() <= 1 and prediction_diff.abs().max() <= 1
    assert all(not diff.any() for pair in pairs[4:] for diff in pair)  # no motion: zeros, not NaN


class _Pipeline:
    """A text-to-video pipeline stand-in with a transformer config: records its calls, returns black frames."""

    def __init__(self, transformer_config):
        self.transformer = SimpleNamespace(config=transformer_config)
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        frame = np.zeros((kwargs["height"], kwargs["width"], 3), dtype=np.uint8)
        return SimpleNamespace(frames=[[frame] * kwargs["num_frames"]])


@pytest.fixture
def offline_evaluator(monkeypatch):
    """Text2VideoEvaluator without ViViT/LPIPS downloads and without writing the videos."""
    monkeypatch.setattr(text2video_evaluator, "VideoSimilarity", lambda: None)
    monkeypatch.setattr(text2video_evaluator, "export_to_video", lambda frames, path, fps: None)


def test_is_ltx2_5_pipeline(tmp_path):
    assert is_ltx2_5_pipeline(_Pipeline({"use_keyframes_abs_pos_embedding": True}))
    assert not is_ltx2_5_pipeline(_Pipeline({"use_keyframes_abs_pos_embedding": False}))
    assert not is_ltx2_5_pipeline(_Pipeline({}))  # LTX-Video, LTX-2.0/2.3
    assert not is_ltx2_5_pipeline(object())
    # GenAI: the transformer config is read from the model directory
    (tmp_path / "transformer").mkdir()
    (tmp_path / "model_index.json").write_text(json.dumps({"_class_name": "LTX2Pipeline"}))
    (tmp_path / "transformer" / "config.json").write_text(json.dumps({"use_keyframes_abs_pos_embedding": True}))
    assert is_ltx2_5_pipeline(GenAIModelWrapper(object(), str(tmp_path), "text-to-video"))


@pytest.mark.parametrize(
    ("name_or_path", "expected"),
    [
        (f"{LTX2_5_SNAPSHOT}/transformer", True),
        (f"{LTX2_5_SNAPSHOT}/transformer_full", False),
        ("C:\\models\\ltx-2.5\\transformer\\", True),  # a Windows directory, with a trailing separator
        ("Lightricks/LTX-2.5-Diffusers", None),  # a transformer loaded on its own records the repository only
        (None, None),
    ],
)
def test_is_ltx2_5_distilled(name_or_path, expected):
    assert (
        is_ltx2_5_distilled(_Pipeline({"use_keyframes_abs_pos_embedding": True, "_name_or_path": name_or_path}))
        is expected
    )


@pytest.mark.parametrize(
    ("transformer_config", "options", "message"),
    [
        (LTX2_5_FULL, {}, "LTX-2.5 is supported only with its distilled transformer"),
        (
            {**LTX2_5_DISTILLED, "_name_or_path": "Lightricks/LTX-2.5-Diffusers"},  # a transformer loaded on its own
            {},
            "LTX-2.5 is supported only with its distilled transformer",
        ),
        (LTX2_5_DISTILLED, {"num_inference_steps": 8}, "--num-inference-steps cannot be used with LTX-2.5"),
        (LTX2_5_DISTILLED, {"is_genai": True}, "GenAI Text2VideoPipeline does not take"),
    ],
)
def test_ltx2_5_is_rejected(tmp_path, offline_evaluator, transformer_config, options, message):
    model = _Pipeline(transformer_config)

    with pytest.raises(ValueError, match=message):
        Text2VideoEvaluator(base_model=model, gt_data=str(tmp_path / "gt.csv"), num_samples=1, **options)

    assert not model.calls


def test_ltx2_5_pipeline_is_sampled_with_the_distilled_recipe_and_its_prompts(tmp_path, offline_evaluator):
    utils = pytest.importorskip("diffusers.pipelines.ltx2.utils")
    model = _Pipeline(LTX2_5_DISTILLED)

    evaluator = Text2VideoEvaluator(
        base_model=model, gt_data=str(tmp_path / "gt.csv"), num_samples=2, decode_timestep=0.05
    )

    prompts = evaluator.collect_default_data(LTX2_5_PROMPTS_FILE)[:2]
    assert [call["prompt"] for call in model.calls] == [row["prompt"] for row in prompts]
    for call in model.calls:
        assert (call["width"], call["height"], call["num_frames"]) == (1024, 512, 129)
        assert call["sigmas"] == list(utils.DISTILLED_SIGMA_VALUES) and call["guidance_scale"] == 1.0
        assert "negative_prompt" not in call and "num_inference_steps" not in call
        assert call["decode_timestep"] == 0.05 and "decode_noise_scale" not in call
    assert evaluator.gt_data[["width", "height", "num_frames"]].values.tolist() == [[1024, 512, 129]] * 2

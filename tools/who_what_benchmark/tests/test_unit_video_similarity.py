# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Offline tests for the text-to-video similarity metrics and generation options: no model download, tiny videos."""

import json
import logging
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from diffusers.utils import export_to_video
from transformers import VivitImageProcessor
from whowhatbench import text2video_evaluator
from whowhatbench.model_loaders import GenAIModelWrapper
from whowhatbench.text2video_evaluator import (
    LTX2_5_PROMPTS_FILE,
    Text2VideoEvaluator,
    is_ltx2_5_pipeline,
    ltx2_distilled_gen_video_fn,
)
from whowhatbench.whowhat_metrics import VideoSimilarity

SSIM_KEY = "SSIM (higher is better, 1.0 best)"
LPIPS_KEY = "LPIPS (lower is better, 0 best)"
TLPIPS_KEY = "tLPIPS (lower is better, 0 best)"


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

    monkeypatch.setattr(similarity, "get_embedding", scorer("vivit", 1.0))
    monkeypatch.setattr(similarity, "get_ssim", scorer("ssim", [1.0]))
    monkeypatch.setattr(similarity, "get_lpips", scorer("lpips", 0.0))
    monkeypatch.setattr(similarity, "get_temporal_lpips", scorer("tlpips", 0.0))
    return seen


def test_load_video_frames_reads_every_frame(tmp_path):
    frames = VideoSimilarity.load_video_frames(_write_video(tmp_path / "video.mp4", 41))

    assert frames.shape == (41, 32, 48, 3) and frames.dtype == np.uint8


def test_video_similarity_reports_every_distance_per_video(tmp_path, monkeypatch):
    similarity = VideoSimilarity.__new__(VideoSimilarity)  # no ViViT/LPIPS download: the scorers are stubbed
    scores = iter([(0.9, 0.8, 0.1, 0.2), (0.7, 0.6, 0.3, 0.4)])  # cosine, SSIM, LPIPS, tLPIPS per video
    current = {}

    def embedding(gold, prediction):
        current["scores"] = next(scores)
        return current["scores"][0]

    monkeypatch.setattr(similarity, "get_embedding", embedding)
    monkeypatch.setattr(similarity, "get_ssim", lambda gold, prediction: [current["scores"][1]])
    monkeypatch.setattr(similarity, "get_lpips", lambda gold, prediction: current["scores"][2])
    monkeypatch.setattr(similarity, "get_temporal_lpips", lambda gold, prediction: current["scores"][3])
    videos = [_write_video(tmp_path / f"video_{i}.mp4", 9, shift=40 * i) for i in range(4)]
    gold = pd.DataFrame({"videos": videos[:2]})
    prediction = pd.DataFrame({"videos": videos[2:]})

    summary, per_video = similarity.evaluate(gold, prediction)

    assert summary == {"similarity": pytest.approx(0.8)}
    assert per_video["similarity"] == [0.9, 0.7]
    assert per_video[SSIM_KEY] == [0.8, 0.6]
    assert per_video[LPIPS_KEY] == [0.1, 0.3]
    assert per_video[TLPIPS_KEY] == [0.2, 0.4]


def test_video_similarity_scores_every_frame(tmp_path, monkeypatch):
    similarity = VideoSimilarity.__new__(VideoSimilarity)
    seen = _record_frames(similarity, monkeypatch)
    # more frames than the 32 that ViViT takes, and fewer: all of them are scored, none is repeated
    long_videos = [_write_video(tmp_path / f"long_{i}.mp4", 41, shift=40 * i) for i in range(2)]
    short_videos = [_write_video(tmp_path / f"short_{i}.mp4", 9, shift=40 * i) for i in range(2)]
    gold = pd.DataFrame({"videos": [long_videos[0], short_videos[0]]})
    prediction = pd.DataFrame({"videos": [long_videos[1], short_videos[1]]})

    similarity.evaluate(gold, prediction)

    assert seen == {"vivit": [41, 9], "ssim": [41, 9], "lpips": [41, 9], "tlpips": [41, 9]}


def test_video_similarity_compares_common_frames(tmp_path, monkeypatch, caplog):
    similarity = VideoSimilarity.__new__(VideoSimilarity)
    seen = _record_frames(similarity, monkeypatch)
    gold = pd.DataFrame({"videos": [_write_video(tmp_path / "gold.mp4", 17)]})
    prediction = pd.DataFrame({"videos": [_write_video(tmp_path / "prediction.mp4", 9, shift=40)]})

    with caplog.at_level(logging.WARNING):
        similarity.evaluate(gold, prediction)

    assert seen["ssim"] == [9]
    assert "only the first 9 are compared" in caplog.text


def test_video_similarity_rejects_different_frame_sizes(tmp_path, monkeypatch):
    similarity = VideoSimilarity.__new__(VideoSimilarity)
    _record_frames(similarity, monkeypatch)
    gold = pd.DataFrame({"videos": [_write_video(tmp_path / "gold.mp4", 9)]})
    prediction = pd.DataFrame({"videos": [_write_video(tmp_path / "prediction.mp4", 9, height=64, width=96)]})

    with pytest.raises(ValueError, match="gold.mp4 is 48x32, .*prediction.mp4 is 96x64"):
        similarity.evaluate(gold, prediction)


def test_window_starts_cover_the_whole_length():
    assert VideoSimilarity.window_starts(32, 32) == [0]
    assert VideoSimilarity.window_starts(64, 32) == [0, 32]
    assert VideoSimilarity.window_starts(121, 32) == [0, 30, 59, 89]  # LTX-2: 121 frames
    assert VideoSimilarity.window_starts(395, 224) == [0, 171]  # 960x544 with the shorter side resized to 224
    assert VideoSimilarity.window_starts(448, 224) == [0, 224]  # 1024x512: 2 crops without overlap
    # 32m + 1 frames (LTX: 8k + 1): m clips before the last frame, not m + 1 clips that share 31 frames
    assert VideoSimilarity.window_starts(33, 32) == [0]
    assert VideoSimilarity.window_starts(129, 32) == [0, 32, 64, 96]
    for length, window in [(33, 32), (41, 32), (121, 32), (129, 32), (257, 32), (395, 224), (449, 224), (700, 224)]:
        starts = VideoSimilarity.window_starts(length, window)
        covered = np.zeros(length, dtype=bool)
        for start in starts:
            covered[start : start + window] = True
        end = length - int(length % window == 1)  # a single last frame left over is dropped
        assert covered[:end].all() and starts[0] == 0 and starts[-1] + window == end
        assert len(starts) == -(-end // window)


@pytest.mark.parametrize(
    ("frames", "height", "width", "num_views", "end_frame"),
    [
        (41, 32, 56, 2 * 2, 41),  # 2 clips x 2 crops: the frame is 224x392 after resizing
        (33, 32, 64, 1 * 2, 32),  # 32 + 1 frames: 1 clip before the last frame; 2:1: 2 crops without overlap
        (9, 32, 56, 1 * 2, 32),  # stretched to 32 frames: 1 clip
        (32, 48, 48, 1 * 1, 32),  # square: 1 crop
        (32, 56, 32, 1 * 2, 32),  # portrait: the crops run down the frame
    ],
)
def test_vivit_views_cover_all_frames_and_the_whole_frame(tmp_path, frames, height, width, num_views, end_frame):
    similarity = VideoSimilarity.__new__(VideoSimilarity)
    similarity.embeds_model_frame_num = 32
    similarity.processor = VivitImageProcessor()  # the defaults of google/vivit-b-16x2: 224x224 crops, no download
    video = VideoSimilarity.load_video_frames(_write_video(tmp_path / "video.mp4", frames, height=height, width=width))

    views = similarity.get_vivit_views(video)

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


def test_ltx2_5_pipeline_is_sampled_with_the_distilled_recipe_and_its_prompts(tmp_path, offline_evaluator):
    utils = pytest.importorskip("diffusers.pipelines.ltx2.utils")
    model = _Pipeline({"use_keyframes_abs_pos_embedding": True})

    evaluator = Text2VideoEvaluator(base_model=model, gt_data=str(tmp_path / "gt.csv"), num_samples=2)

    prompts = evaluator.collect_default_data(LTX2_5_PROMPTS_FILE)[:2]
    assert [call["prompt"] for call in model.calls] == [row["prompt"] for row in prompts]
    for call in model.calls:
        assert (call["width"], call["height"], call["num_frames"]) == (1024, 512, 129)
        assert call["sigmas"] == list(utils.DISTILLED_SIGMA_VALUES) and call["guidance_scale"] == 1.0
        assert "negative_prompt" not in call and "num_inference_steps" not in call
    assert evaluator.gt_data.columns.tolist() == ["prompt", "width", "height", "num_frames", "videos"]
    assert evaluator.gt_data["num_frames"].tolist() == [129, 129]


@pytest.mark.parametrize("transformer_config", [{}, {"use_keyframes_abs_pos_embedding": False}])
def test_other_pipelines_keep_the_default_recipe_and_prompts(tmp_path, offline_evaluator, transformer_config):
    model = _Pipeline(transformer_config)

    evaluator = Text2VideoEvaluator(base_model=model, gt_data=str(tmp_path / "gt.csv"), num_samples=3)

    prompts = evaluator.collect_default_data()[:3]  # different sizes: 256x128, 256x256, 704x480
    assert [
        (call["prompt"], call["width"], call["height"], call["num_frames"], call["num_inference_steps"])
        for call in model.calls
    ] == [(row["prompt"], row["width"], row["height"], 33, 25) for row in prompts]
    assert all(
        "sigmas" not in call and call["negative_prompt"] == prompts[0]["negative_prompt"] for call in model.calls
    )
    assert evaluator.gt_data.columns.tolist() == [
        "prompt",
        "negative_prompt",
        "width",
        "height",
        "guidance_scale",
        "videos",
    ]


@pytest.mark.parametrize(("num_frames", "expected"), [(None, [9, 17]), (5, [5, 5])])
def test_evaluator_reads_the_frame_count_of_each_prompt(tmp_path, offline_evaluator, num_frames, expected):
    calls = []

    def gen_video_fn(model, prompt, width, height, num_frames, **kwargs):
        calls.append((prompt, width, height, num_frames))
        return []

    evaluator = Text2VideoEvaluator(
        base_model=object(),
        gt_data=str(tmp_path / "gt.csv"),
        test_data={"prompt": ["a", "b"], "width": [64, 96], "height": [32, 32], "num_frames": [9, 17]},
        num_frames=num_frames,  # an explicit frame count replaces the one of each prompt
        gen_video_fn=gen_video_fn,
    )

    assert calls == [("a", 64, 32, expected[0]), ("b", 96, 32, expected[1])]
    assert evaluator.gt_data["num_frames"].tolist() == expected


def test_ltx2_5_is_rejected_with_genai(tmp_path, offline_evaluator):
    with pytest.raises(ValueError, match="GenAI Text2VideoPipeline does not take"):
        Text2VideoEvaluator(
            base_model=_Pipeline({"use_keyframes_abs_pos_embedding": True}),
            gt_data=str(tmp_path / "gt.csv"),
            is_genai=True,
            gen_video_fn=lambda *args, **kwargs: [],
        )


def test_ltx2_5_prompts_tile_the_vivit_views_without_overlap():
    evaluator = Text2VideoEvaluator.__new__(Text2VideoEvaluator)
    prompts = evaluator.collect_default_data(LTX2_5_PROMPTS_FILE)
    assert [row["prompt"] for row in prompts] == [row["prompt"] for row in evaluator.collect_default_data()]
    processor = VivitImageProcessor()
    for row in prompts:
        # sizes and frame counts that LTX generates as they are
        assert row["width"] % 32 == 0 and row["height"] % 32 == 0 and (row["num_frames"] - 1) % 8 == 0
        frame = np.zeros((row["height"], row["width"], 3), dtype=np.uint8)
        pixels = processor([frame], size={"shortest_edge": 224}, do_center_crop=False, return_tensors="pt")
        height, width = pixels["pixel_values"].shape[-2:]
        for length, window in [(row["num_frames"], 32), (height, 224), (width, 224)]:
            starts = VideoSimilarity.window_starts(length, window)
            # back-to-back windows from the start, which leave out at most the single last frame
            assert starts == list(range(0, len(starts) * window, window)) and length - len(starts) * window in (0, 1)


def test_ltx2_distilled_gen_video_fn_passes_the_recipe_only():
    utils = pytest.importorskip("diffusers.pipelines.ltx2.utils")
    calls = []

    class Pipeline:
        def __call__(self, **kwargs):
            calls.append(kwargs)
            return type("Output", (), {"frames": [["frame"]]})()

    generator = torch.Generator().manual_seed(42)
    frames = ltx2_distilled_gen_video_fn(
        Pipeline(),
        prompt="a cat",
        negative_prompt="worst quality",
        num_inference_steps=25,
        width=1024,
        height=512,
        num_frames=129,
        frame_rate=25,
        guidance_scale=3,
        guidance_rescale=0,
        generator=generator,
        empty_adapters=False,
    )

    assert frames == ["frame"]
    assert calls == [
        {
            "prompt": "a cat",
            "width": 1024,
            "height": 512,
            "num_frames": 129,
            "frame_rate": 25.0,
            "generator": generator,
            "sigmas": list(utils.DISTILLED_SIGMA_VALUES),
            "guidance_scale": 1.0,
            "audio_guidance_scale": 1.0,
            "stg_scale": 0.0,
            "audio_stg_scale": 0.0,
            "modality_scale": 1.0,
            "audio_modality_scale": 1.0,
        }
    ]

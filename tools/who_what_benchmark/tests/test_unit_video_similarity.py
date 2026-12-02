# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Offline tests for the text-to-video similarity metrics and generation options: no model download, tiny videos."""

import logging

import numpy as np
import pandas as pd
import pytest
import torch
from diffusers.utils import export_to_video
from transformers import VivitImageProcessor
from whowhatbench import text2video_evaluator
from whowhatbench.text2video_evaluator import Text2VideoEvaluator, ltx2_distilled_gen_video_fn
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
    for length, window in [(33, 32), (121, 32), (257, 32), (395, 224), (700, 224)]:
        starts = VideoSimilarity.window_starts(length, window)
        covered = np.zeros(length, dtype=bool)
        for start in starts:
            covered[start : start + window] = True
        assert covered.all() and starts[-1] + window == length
        assert len(starts) == -(-length // window)


@pytest.mark.parametrize(
    ("frames", "height", "width", "num_views"),
    [
        (41, 32, 56, 2 * 2),  # 2 clips x 2 crops: the frame is 224x392 after resizing
        (9, 32, 56, 1 * 2),  # stretched to 32 frames: 1 clip
        (32, 48, 48, 1 * 1),  # square: 1 crop
        (32, 56, 32, 1 * 2),  # portrait: the crops run down the frame
    ],
)
def test_vivit_views_cover_all_frames_and_the_whole_frame(tmp_path, frames, height, width, num_views):
    similarity = VideoSimilarity.__new__(VideoSimilarity)
    similarity.embeds_model_frame_num = 32
    similarity.processor = VivitImageProcessor()  # the defaults of google/vivit-b-16x2: 224x224 crops, no download
    video = VideoSimilarity.load_video_frames(_write_video(tmp_path / "video.mp4", frames, height=height, width=width))

    views = similarity.get_vivit_views(video)

    assert views.shape == (num_views, 32, 3, 224, 224)
    # the views start at the top left corner of the first frame and end at the bottom right corner of the last one
    full = similarity.processor(list(video), size={"shortest_edge": 224}, do_center_crop=False, return_tensors="pt")
    full = full["pixel_values"][0]
    if frames < 32:
        full = full[np.linspace(0, frames - 1, 32).astype(int)]
    assert torch.equal(views[0], full[:32, :, :224, :224])
    assert torch.equal(views[-1], full[-32:, :, -224:, -224:])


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


def test_evaluator_resolution_replaces_prompt_sizes(tmp_path, monkeypatch):
    monkeypatch.setattr(text2video_evaluator, "VideoSimilarity", lambda: None)  # no ViViT/LPIPS download
    calls = []

    def gen_video_fn(model, prompt, negative_prompt, width, height, num_frames, guidance_scale, **kwargs):
        calls.append((prompt, negative_prompt, width, height, guidance_scale))
        return [np.zeros((height, width, 3), dtype=np.uint8)] * num_frames

    evaluator = Text2VideoEvaluator(
        base_model=object(),
        gt_data=str(tmp_path / "gt.csv"),
        num_samples=3,  # the built-in prompts have different sizes: 256x128, 256x256, 704x480
        num_frames=3,
        gen_video_fn=gen_video_fn,
        resolution=(64, 96),  # (height, width)
    )

    prompts = pd.DataFrame(evaluator.collect_default_data()).iloc[:3]
    # only the size changes; the other columns are still read from the prompts
    assert calls == [
        (row.prompt, row.negative_prompt, 96, 64, row.guidance_scale) for row in prompts.itertuples(index=False)
    ]
    assert evaluator.gt_data["width"].tolist() == [96] * 3 and evaluator.gt_data["height"].tolist() == [64] * 3
    assert VideoSimilarity.load_video_frames(evaluator.gt_data["videos"][0]).shape == (3, 64, 96, 3)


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
        width=960,
        height=544,
        num_frames=121,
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
            "width": 960,
            "height": 544,
            "num_frames": 121,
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

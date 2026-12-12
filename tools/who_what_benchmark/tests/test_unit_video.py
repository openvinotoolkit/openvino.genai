# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
from whowhatbench.whowhat_metrics import VideoSimilarity


def _video(frame_offsets, size=8, seed=0):
    """uint8 video whose frames are one random image shifted by the given intensity offsets."""
    base = np.random.default_rng(seed).integers(0, 156, (size, size, 3))
    return np.stack([(base + offset).astype(np.uint8) for offset in frame_offsets])


def _similarity():
    # Skip __init__ so no ViViT / LPIPS weights are downloaded. Mean absolute difference
    # stands in for the LPIPS network, which is enough to compare the inputs it receives.
    similarity = VideoSimilarity.__new__(VideoSimilarity)
    similarity.lpips_model = lambda gold, prediction: (gold - prediction).abs().mean()
    return similarity


def test_frame_differences_use_fixed_scale():
    similarity = _similarity()
    weak = similarity.get_frame_differences_for_tlpips(_video([0, 1, 0, 1]))
    strong = similarity.get_frame_differences_for_tlpips(_video([0, 100, 0, 100]))

    assert weak.shape == (3, 3, 8, 8)
    assert weak.abs().max().item() == pytest.approx(1 / 255)
    assert strong.abs().max().item() == pytest.approx(100 / 255)


def test_frame_differences_stay_in_lpips_range():
    full_flip = np.stack([np.zeros((4, 4, 3), np.uint8), np.full((4, 4, 3), 255, np.uint8)])
    differences = _similarity().get_frame_differences_for_tlpips(full_flip)

    assert differences.min().item() >= -1.0
    assert differences.max().item() == pytest.approx(1.0)


def test_temporal_lpips_of_still_gold():
    similarity = _similarity()
    gold = _video([0, 0, 0, 0])
    same = similarity.get_temporal_lpips(gold, _video([0, 0, 0, 0]))
    weak = similarity.get_temporal_lpips(gold, _video([0, 1, 0, 1]))  # +-1 flicker, not visible
    strong = similarity.get_temporal_lpips(gold, _video([0, 100, 0, 100]))

    assert same == 0.0
    assert weak < 0.01
    assert weak < strong


def test_temporal_lpips_tells_motion_strength_apart():
    # same motion pattern, 10x stronger in the prediction
    similarity = _similarity()
    score = similarity.get_temporal_lpips(_video([0, 3, 6, 9]), _video([0, 30, 60, 90]))

    assert score > 0.05

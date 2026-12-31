# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import logging
import sys
import types
from pathlib import Path

LLM_BENCH_ROOT = Path(__file__).resolve().parents[1]
if str(LLM_BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(LLM_BENCH_ROOT))

from llm_bench_utils.metrics_print import print_stable_diffusion_infer_latency  # noqa: E402


class _StubStableDiffusionMetrics:
    def __init__(self, unet_durations, transformer_durations):
        self.raw_metrics = types.SimpleNamespace(
            unet_inference_durations=unet_durations,
            transformer_inference_durations=transformer_durations,
        )

    @staticmethod
    def _first_and_other(durations):
        first = durations[0] if durations else 0.0
        other = sum(durations[1:]) / (len(durations) - 1) if len(durations) > 1 else 0.0
        return first, other

    def get_first_and_other_unet_infer_duration(self):
        return self._first_and_other(self.raw_metrics.unet_inference_durations)

    def get_first_and_other_trans_infer_duration(self):
        return self._first_and_other(self.raw_metrics.transformer_inference_durations)

    def get_text_encoder_infer_duration(self):
        return {}

    def get_vae_decoder_infer_duration(self):
        return 0.0

    def get_vae_encoder_infer_duration(self):
        return 0.0


def test_print_stable_diffusion_infer_latency_transformer(caplog):
    metrics = _StubStableDiffusionMetrics(
        unet_durations=[],
        transformer_durations=[120.0, 80.0, 85.0, 90.0],
    )
    iter_data = {}

    with caplog.at_level(logging.INFO):
        print_stable_diffusion_infer_latency("1", iter_data, stable_diffusion=metrics, prompt_idx=0)

    assert iter_data["first_token_latency"] == 120.0
    assert iter_data["other_tokens_avg_latency"] == 85.0
    assert iter_data["first_token_infer_latency"] == 120.0
    assert iter_data["other_tokens_infer_avg_latency"] == 85.0
    assert (
        "[1][P0] First step of transformer latency: 120.00 ms, "
        "other steps of transformer latency: 85.00 ms/step, transformer step count: 4"
    ) in caplog.text


def test_print_stable_diffusion_infer_latency_unet(caplog):
    metrics = _StubStableDiffusionMetrics(
        unet_durations=[100.0, 50.0, 60.0],
        transformer_durations=[],
    )
    iter_data = {}

    with caplog.at_level(logging.INFO):
        print_stable_diffusion_infer_latency("1", iter_data, stable_diffusion=metrics, prompt_idx=0)

    assert iter_data["first_token_latency"] == 100.0
    assert iter_data["other_tokens_avg_latency"] == 55.0
    assert iter_data["first_token_infer_latency"] == 100.0
    assert iter_data["other_tokens_infer_avg_latency"] == 55.0
    assert (
        "[1][P0] First step of unet latency: 100.00 ms, other steps of unet latency: 55.00 ms/step, unet step count: 3"
    ) in caplog.text


def test_print_stable_diffusion_infer_latency_empty_durations(caplog):
    metrics = _StubStableDiffusionMetrics(
        unet_durations=[],
        transformer_durations=[],
    )
    iter_data = {}

    with caplog.at_level(logging.INFO):
        print_stable_diffusion_infer_latency("warm-up", iter_data, stable_diffusion=metrics, prompt_idx=0)

    assert iter_data["first_token_latency"] == 0.0
    assert iter_data["other_tokens_avg_latency"] == 0.0
    assert (
        "[warm-up][P0] First step of transformer latency: 0.00 ms, "
        "other steps of transformer latency: 0.00 ms/step, transformer step count: 0"
    ) in caplog.text


def test_print_stable_diffusion_infer_latency_single_step_transformer(caplog):
    metrics = _StubStableDiffusionMetrics(
        unet_durations=[],
        transformer_durations=[150.0],
    )
    iter_data = {}

    with caplog.at_level(logging.INFO):
        print_stable_diffusion_infer_latency("1", iter_data, stable_diffusion=metrics, prompt_idx=0)

    assert iter_data["first_token_latency"] == 150.0
    assert iter_data["other_tokens_avg_latency"] == 0.0
    assert (
        "[1][P0] First step of transformer latency: 150.00 ms, "
        "other steps of transformer latency: 0.00 ms/step, transformer step count: 1"
    ) in caplog.text


def test_print_stable_diffusion_infer_latency_shared_durations_list(caplog):
    shared_durations = [90.0, 40.0, 50.0]
    metrics = _StubStableDiffusionMetrics(
        unet_durations=shared_durations,
        transformer_durations=shared_durations,
    )
    iter_data = {}

    with caplog.at_level(logging.INFO):
        print_stable_diffusion_infer_latency("1", iter_data, stable_diffusion=metrics, prompt_idx=0)

    assert iter_data["first_token_latency"] == 90.0
    assert iter_data["other_tokens_avg_latency"] == 45.0
    assert (
        "[1][P0] First step of unet latency: 90.00 ms, other steps of unet latency: 45.00 ms/step, unet step count: 3"
    ) in caplog.text

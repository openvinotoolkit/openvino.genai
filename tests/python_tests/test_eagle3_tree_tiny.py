# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest
import openvino as ov
import openvino.properties.hint as hints
from openvino_genai import ContinuousBatchingPipeline, GenerationConfig, SchedulerConfig, Tokenizer, draft_model
from openvino_genai.py_openvino_genai import EncodedGenerationResult

from utils.hugging_face import download_and_convert_model

PROMPTS = ["Why is the Sun yellow?", "What's OpenVINO?"]
PROPERTIES = {hints.inference_precision: ov.Type.f32, hints.kv_cache_precision: ov.Type.f32}
NUM_ASSISTANT_TOKENS = 6
MAX_NEW_TOKENS = 16


def make_config(branching_factor: int | None = None, tree_depth: int | None = None) -> GenerationConfig:
    config = GenerationConfig(
        do_sample=False, max_new_tokens=MAX_NEW_TOKENS, ignore_eos=True, num_assistant_tokens=NUM_ASSISTANT_TOKENS
    )
    if branching_factor is not None:
        config.branching_factor = branching_factor
        config.tree_depth = tree_depth
    return config


def draft_tokens(results: list[EncodedGenerationResult]) -> list[int]:
    return [result.extended_perf_metrics.get_num_draft_tokens() for result in results]


@pytest.fixture(scope="module")
def model_paths() -> tuple[Path, Path]:
    target_path = download_and_convert_model("optimum-intel-internal-testing/tiny-random-qwen3-layer10").models_path
    draft_path = download_and_convert_model("optimum-intel-internal-testing/tiny-random-qwen3-eagle3").models_path
    return target_path, draft_path


@pytest.fixture(scope="module")
def input_ids(model_paths: tuple[Path, Path]) -> list[list[int]]:
    # The Eagle3 draft has no tokenizer, so the target one encodes the prompts.
    tokenizer = Tokenizer(model_paths[0])
    return [tokenizer.encode(prompt).input_ids for prompt in PROMPTS]


@pytest.fixture(scope="module")
def reference_ids(model_paths: tuple[Path, Path], input_ids: list[list[int]]) -> list[list[int]]:
    main_only = ContinuousBatchingPipeline(model_paths[0], SchedulerConfig(), "CPU", PROPERTIES)
    config = GenerationConfig(do_sample=False, max_new_tokens=MAX_NEW_TOKENS, ignore_eos=True)
    return [result.m_generation_ids[0] for result in main_only.generate(input_ids, [config] * len(input_ids))]


@pytest.fixture(scope="module")
def eagle3_pipe(model_paths: tuple[Path, Path]) -> ContinuousBatchingPipeline:
    target_path, draft_path = model_paths
    return ContinuousBatchingPipeline(
        target_path,
        SchedulerConfig(),
        "CPU",
        {**PROPERTIES, "draft_model": draft_model(draft_path, "CPU", **PROPERTIES)},
    )


@pytest.fixture(scope="module")
def linear_draft_tokens(eagle3_pipe: ContinuousBatchingPipeline, input_ids: list[list[int]]) -> list[int]:
    return draft_tokens(eagle3_pipe.generate(input_ids, [make_config()] * len(input_ids)))


@pytest.mark.parametrize(
    ("branching_factor", "tree_depth"),
    [
        pytest.param(None, None, id="linear"),
        pytest.param(4, 2, id="4-2"),
        pytest.param(6, 3, id="6-3"),
        pytest.param(1, 4, id="1-4"),
        pytest.param(1, 0, id="1-0"),
    ],
)
def test_eagle3_matches_target_greedy(
    eagle3_pipe: ContinuousBatchingPipeline,
    input_ids: list[list[int]],
    reference_ids: list[list[int]],
    branching_factor: int | None,
    tree_depth: int | None,
    linear_draft_tokens: list[int],
) -> None:
    results = eagle3_pipe.generate(input_ids, [make_config(branching_factor, tree_depth)] * len(input_ids))

    assert [result.m_generation_ids[0] for result in results] == reference_ids
    # Acceptance is not asserted: the random tiny draft never matches the target, so only rejection and tree shape run.
    drafted = draft_tokens(results)
    assert all(count > 0 for count in drafted)
    if tree_depth:
        assert drafted != linear_draft_tokens
    else:
        assert drafted == linear_draft_tokens

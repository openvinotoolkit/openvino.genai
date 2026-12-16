# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Linear-attention checkpoints at message boundaries (LinearAttentionCheckpointMode.MESSAGE_BOUNDARY)."""

import pytest
from openvino_genai import (
    ChatHistory,
    ContinuousBatchingPipeline,
    GenerationConfig,
    LinearAttentionCheckpointMode,
    SchedulerConfig,
    Tokenizer,
)

from test_vlm_pipeline import _get_ov_model

HYBRID_MODEL_ID = "optimum-intel-internal-testing/tiny-random-qwen3.5"
# Default KV cache block size on CPU; saved states are rounded down to it.
KV_BLOCK_SIZE = 32
WORDS = "cache prefix token block state model layer request agent tool file patch build test error trace".split()

pytestmark = pytest.mark.vlm


def _text(seed: int, num_words: int) -> str:
    return " ".join(WORDS[(seed * 7 + i * 3) % len(WORDS)] for i in range(num_words))


def _scheduler_config(mode: LinearAttentionCheckpointMode | None) -> SchedulerConfig:
    config = SchedulerConfig()
    config.num_kv_blocks = 256
    config.max_num_batched_tokens = 256
    config.dynamic_split_fuse = True
    if mode is not None:
        config.enable_prefix_caching = True
        # One checkpoint every 16 KV blocks in INTERVAL mode; the same total LA budget in MESSAGE_BOUNDARY.
        config.cache_interval_multiplier = 16
        config.linear_attention_checkpoint_mode = mode
    return config


@pytest.fixture(scope="module")
def model_path():
    return _get_ov_model(HYBRID_MODEL_ID)


@pytest.fixture(scope="module")
def tokenizer(model_path):
    return Tokenizer(model_path)


@pytest.fixture(scope="module")
def reference_pipe(model_path):
    return ContinuousBatchingPipeline(model_path, _scheduler_config(None), "CPU")


def _generate(pipe: ContinuousBatchingPipeline, prompts: list[str]) -> tuple[list[str], list[int]]:
    config = GenerationConfig(max_new_tokens=8, ignore_eos=True, do_sample=False, apply_chat_template=False)
    results = pipe.generate(prompts, [config] * len(prompts))
    return [result.m_generation_ids[0] for result in results], [
        result.perf_metrics.get_num_prefix_cache_hit_tokens() for result in results
    ]


def _num_tokens(tokenizer: Tokenizer, text: str) -> int:
    return tokenizer.encode(text, add_special_tokens=False).input_ids.get_size()


@pytest.mark.parametrize(
    "mode, expected_reuse",
    [
        # Each turn continues from the end of the previous turn's last user message, rounded down to a KV block.
        (LinearAttentionCheckpointMode.MESSAGE_BOUNDARY, "previous_user_message"),
        # Checkpoints every 512 tokens: turns shorter than that reuse nothing new.
        (LinearAttentionCheckpointMode.INTERVAL, "interval"),
    ],
)
def test_conversation_continues_from_previous_message_boundary(
    model_path, tokenizer, reference_pipe, mode, expected_reuse
):
    pipe = ContinuousBatchingPipeline(model_path, _scheduler_config(mode), "CPU")
    history = ChatHistory([{"role": "system", "content": _text(0, 200)}])
    previous_message_end = 0
    for turn in range(3):
        history.append({"role": "user", "content": _text(turn + 1, 60)})
        prompt = tokenizer.apply_chat_template(history, add_generation_prompt=True)
        answers, hits = _generate(pipe, [prompt])
        reference_answers, _ = _generate(reference_pipe, [prompt])

        assert answers == reference_answers
        if expected_reuse == "previous_user_message":
            assert hits[0] == previous_message_end // KV_BLOCK_SIZE * KV_BLOCK_SIZE
        else:
            assert hits[0] == previous_message_end // 512 * 512
        previous_message_end = _num_tokens(
            tokenizer, tokenizer.apply_chat_template(history, add_generation_prompt=False)
        )
        history.append({"role": "assistant", "content": answers[0]})


def test_requests_sharing_system_prompt_continue_from_it(model_path, tokenizer, reference_pipe):
    pipe = ContinuousBatchingPipeline(
        model_path, _scheduler_config(LinearAttentionCheckpointMode.MESSAGE_BOUNDARY), "CPU"
    )
    system = {"role": "system", "content": _text(0, 300)}
    prompts = [
        tokenizer.apply_chat_template(ChatHistory([system, {"role": "user", "content": _text(seed, 30)}]), True)
        for seed in range(1, 4)
    ]
    system_end = _num_tokens(tokenizer, prompts[0].split("<|im_start|>user")[0])
    shared_prefix = _num_tokens(tokenizer, prompts[0].split("<|im_start|>user")[0] + "<|im_start|>user\n")

    hits = []
    for prompt in prompts:
        answers, request_hits = _generate(pipe, [prompt])
        assert answers == _generate(reference_pipe, [prompt])[0]
        hits += request_hits

    # The first request saves the state where the system message ends; the second continues from there and saves
    # it where its KV prefix cache hit ends, which the third continues from.
    assert hits == [
        0,
        system_end // KV_BLOCK_SIZE * KV_BLOCK_SIZE,
        shared_prefix // KV_BLOCK_SIZE * KV_BLOCK_SIZE,
    ]


def test_message_boundary_checkpoints_require_prefix_caching(model_path):
    config = SchedulerConfig()
    config.linear_attention_checkpoint_mode = LinearAttentionCheckpointMode.MESSAGE_BOUNDARY
    with pytest.raises(
        RuntimeError, match="linear_attention_checkpoint_mode MESSAGE_BOUNDARY requires enable_prefix_caching"
    ):
        ContinuousBatchingPipeline(model_path, config, "CPU")


def test_message_boundary_checkpoints_stay_within_derived_pool_budget(model_path, tokenizer, reference_pipe):
    config = _scheduler_config(LinearAttentionCheckpointMode.MESSAGE_BOUNDARY)
    config.num_kv_blocks = 512
    config.cache_interval_multiplier = 64
    pipe = ContinuousBatchingPipeline(model_path, config, "CPU")

    prompts = [
        tokenizer.apply_chat_template(
            ChatHistory(
                [
                    {"role": "system", "content": f"System {i}: " + _text(i, 90)},
                    {"role": "user", "content": _text(i + 1, 40)},
                ]
            ),
            add_generation_prompt=True,
        )
        for i in range(10)
    ]
    for prompt in prompts:
        answers, _ = _generate(pipe, [prompt])
        assert answers == _generate(reference_pipe, [prompt])[0]
    assert pipe.get_metrics().la_peak_pool_blocks == 8

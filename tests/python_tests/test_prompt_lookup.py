# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import logging

import openvino as ov
import openvino.properties.hint as hints
import pytest
from openvino_genai import ContinuousBatchingPipeline, GenerationConfig, GenerationFinishReason, SchedulerConfig
from openvino_genai.py_openvino_genai import EncodedGenerationResult

from utils.hugging_face import OVConvertedModelSchema, download_and_convert_model

logger = logging.getLogger(__name__)

NUM_ASSISTANT_TOKENS = 5
MAX_NGRAM_SIZE = 3
MAX_NEW_TOKENS = 24
# f32 KV too: a validation window and single-token decoding must not differ by f16 rounding.
PROPERTIES = {hints.inference_precision: ov.Type.f32, hints.kv_cache_precision: ov.Type.f32}
PROMPTS = {
    "repetitive": " ".join(["one two three four"] * 8),
    "unique": "Quantum computers promise faster drug discovery because",
}


@pytest.fixture(scope="module")
def model_facebook_opt_125m() -> OVConvertedModelSchema:
    return download_and_convert_model("facebook/opt-125m")


@pytest.fixture(scope="module")
def reference_pipe(model_facebook_opt_125m: OVConvertedModelSchema) -> ContinuousBatchingPipeline:
    return ContinuousBatchingPipeline(model_facebook_opt_125m.models_path, SchedulerConfig(), "CPU", PROPERTIES)


@pytest.fixture(scope="module")
def prompt_lookup_pipe(model_facebook_opt_125m: OVConvertedModelSchema) -> ContinuousBatchingPipeline:
    properties = {**PROPERTIES, "prompt_lookup": True}
    return ContinuousBatchingPipeline(model_facebook_opt_125m.models_path, SchedulerConfig(), "CPU", properties)


def encode(pipe: ContinuousBatchingPipeline, prompt: str) -> ov.Tensor:
    return pipe.get_tokenizer().encode(prompt, add_special_tokens=True).input_ids


def greedy_config(max_new_tokens: int, max_ngram_size: int = 0) -> GenerationConfig:
    """A positive max_ngram_size turns on prompt lookup with NUM_ASSISTANT_TOKENS candidates."""
    config = GenerationConfig(
        do_sample=False, max_new_tokens=max_new_tokens, ignore_eos=True, apply_chat_template=False
    )
    if max_ngram_size > 0:
        config.max_ngram_size = max_ngram_size
        config.num_assistant_tokens = NUM_ASSISTANT_TOKENS
    return config


def generate_one(
    pipe: ContinuousBatchingPipeline, input_ids: ov.Tensor, config: GenerationConfig
) -> EncodedGenerationResult:
    results = pipe.generate([input_ids], [config])
    assert len(results) == 1
    return results[0]


def continues_prompt_cycle(prompt_ids: list[int], tokens: list[int], count: int) -> bool:
    """True if the first count tokens repeat the prompt's trailing token cycle."""
    period = next((p for p in range(1, len(prompt_ids) // 2 + 1) if prompt_ids[-2 * p : -p] == prompt_ids[-p:]), None)
    if period is None:
        return False
    ids = prompt_ids + tokens[:count]
    return all(ids[i] == ids[i - period] for i in range(len(prompt_ids), len(ids)))


class TestPromptLookup:
    def test_repetitive_prompt_matches_greedy(
        self, reference_pipe: ContinuousBatchingPipeline, prompt_lookup_pipe: ContinuousBatchingPipeline
    ) -> None:
        input_ids = encode(reference_pipe, PROMPTS["repetitive"])
        reference = generate_one(reference_pipe, input_ids, greedy_config(MAX_NEW_TOKENS))
        result = generate_one(prompt_lookup_pipe, input_ids, greedy_config(MAX_NEW_TOKENS, MAX_NGRAM_SIZE))

        assert result.m_generation_ids == reference.m_generation_ids
        assert len(result.m_generation_ids[0]) == MAX_NEW_TOKENS
        logger.info("Prompt lookup batch sizes: %s", result.perf_metrics.raw_metrics.m_batch_sizes)
        # A step yields more than one token only when a validation window accepts a candidate.
        assert max(result.perf_metrics.raw_metrics.m_batch_sizes) > 1, "no prompt-lookup candidate was accepted"

    def test_prompt_without_ngram_matches_greedy(
        self, reference_pipe: ContinuousBatchingPipeline, prompt_lookup_pipe: ContinuousBatchingPipeline
    ) -> None:
        input_ids = encode(reference_pipe, PROMPTS["unique"])
        prompt_ids = input_ids.data[0].tolist()
        # No repeated token means no n-gram match in the prompt, so the first window is padding only.
        assert len(set(prompt_ids)) == len(prompt_ids), "the prompt repeats a token"

        reference = generate_one(reference_pipe, input_ids, greedy_config(MAX_NEW_TOKENS))
        result = generate_one(prompt_lookup_pipe, input_ids, greedy_config(MAX_NEW_TOKENS, MAX_NGRAM_SIZE))

        assert result.m_generation_ids == reference.m_generation_ids
        assert len(result.m_generation_ids[0]) == MAX_NEW_TOKENS

    def test_batch_matches_greedy(
        self, reference_pipe: ContinuousBatchingPipeline, prompt_lookup_pipe: ContinuousBatchingPipeline
    ) -> None:
        prompts = [PROMPTS["repetitive"], PROMPTS["unique"], "Why is the Sun yellow?"]
        # Different lengths make requests leave the batch while other windows are still in flight.
        lengths = [24, 16, 8]
        input_ids = [encode(reference_pipe, prompt) for prompt in prompts]

        reference = reference_pipe.generate(input_ids, [greedy_config(n) for n in lengths])
        results = prompt_lookup_pipe.generate(input_ids, [greedy_config(n, MAX_NGRAM_SIZE) for n in lengths])

        assert [r.m_generation_ids for r in results] == [r.m_generation_ids for r in reference]
        assert [len(r.m_generation_ids[0]) for r in results] == lengths

    @pytest.mark.parametrize("max_new_tokens", [1, 2])
    def test_short_generation_matches_greedy(
        self,
        reference_pipe: ContinuousBatchingPipeline,
        prompt_lookup_pipe: ContinuousBatchingPipeline,
        max_new_tokens: int,
    ) -> None:
        # NUM_ASSISTANT_TOKENS exceeds what is left: 1 ends at prefill, 2 allows zero candidates.
        input_ids = encode(reference_pipe, PROMPTS["repetitive"])
        reference = generate_one(reference_pipe, input_ids, greedy_config(max_new_tokens))
        result = generate_one(prompt_lookup_pipe, input_ids, greedy_config(max_new_tokens, MAX_NGRAM_SIZE))

        assert result.m_generation_ids == reference.m_generation_ids
        assert len(result.m_generation_ids[0]) == max_new_tokens
        assert result.finish_reasons == [GenerationFinishReason.LENGTH]

    def test_stop_token_inside_accepted_window(
        self, reference_pipe: ContinuousBatchingPipeline, prompt_lookup_pipe: ContinuousBatchingPipeline
    ) -> None:
        input_ids = encode(reference_pipe, PROMPTS["repetitive"])
        tokens = generate_one(reference_pipe, input_ids, greedy_config(MAX_NEW_TOKENS)).m_generation_ids[0]
        # Candidates are copied from the prompt, so the batch sizes below hold only if greedy output repeats its cycle.
        if not continues_prompt_cycle(input_ids.data[0].tolist(), tokens, NUM_ASSISTANT_TOKENS + 1):
            pytest.skip(f"model quirk, not a hook bug: greedy opt-125m output {tokens} leaves the prompt's token cycle")

        # The first window covers tokens[1..5]: index >= 2 keeps an accepted candidate before the stop,
        # index <= 4 leaves one after it to drop, and a fresh token avoids stopping earlier.
        stop_index = next((i for i in range(2, NUM_ASSISTANT_TOKENS) if tokens[i] not in tokens[:i]), None)
        assert stop_index is not None, f"no fresh token at indices 2..{NUM_ASSISTANT_TOKENS - 1} of {tokens}"
        logger.info("Stop token %d at index %d", tokens[stop_index], stop_index)

        reference_config = greedy_config(MAX_NEW_TOKENS)
        lookup_config = greedy_config(MAX_NEW_TOKENS, MAX_NGRAM_SIZE)
        for config in (reference_config, lookup_config):
            # ignore_eos=True makes the sampler skip stop_token_ids.
            config.ignore_eos = False
            config.stop_token_ids = {tokens[stop_index]}

        reference = generate_one(reference_pipe, input_ids, reference_config)
        result = generate_one(prompt_lookup_pipe, input_ids, lookup_config)

        assert reference.m_generation_ids == [tokens[: stop_index + 1]]
        assert result.m_generation_ids == reference.m_generation_ids
        assert result.finish_reasons == [GenerationFinishReason.STOP]
        logger.info("Prompt lookup batch sizes: %s", result.perf_metrics.raw_metrics.m_batch_sizes)
        # Prefill yields one token, then one window accepts tokens[1..stop_index] and drops the rest.
        assert result.perf_metrics.raw_metrics.m_batch_sizes == [1, stop_index]

    def test_ngram_larger_than_prompt_matches_greedy(
        self, reference_pipe: ContinuousBatchingPipeline, prompt_lookup_pipe: ContinuousBatchingPipeline
    ) -> None:
        max_ngram_size = 16
        input_ids = encode(reference_pipe, "Hello")
        assert input_ids.data.shape[1] < max_ngram_size

        lookup_config = greedy_config(MAX_NEW_TOKENS, max_ngram_size)
        # num_return_sequences=1 is the default; set explicitly to pin the spec's case.
        lookup_config.num_return_sequences = 1
        reference = generate_one(reference_pipe, input_ids, greedy_config(MAX_NEW_TOKENS))
        result = generate_one(prompt_lookup_pipe, input_ids, lookup_config)

        assert result.m_generation_ids == reference.m_generation_ids
        assert len(result.m_generation_ids) == 1
        assert len(result.m_generation_ids[0]) == MAX_NEW_TOKENS

    @pytest.mark.parametrize("prompt_kind", ["repetitive", "unique"])
    def test_generated_token_count_matches_greedy(
        self,
        reference_pipe: ContinuousBatchingPipeline,
        prompt_lookup_pipe: ContinuousBatchingPipeline,
        prompt_kind: str,
    ) -> None:
        # The accepting and the rejecting path count tokens in different validation branches.
        input_ids = encode(reference_pipe, PROMPTS[prompt_kind])
        reference = generate_one(reference_pipe, input_ids, greedy_config(MAX_NEW_TOKENS))
        result = generate_one(prompt_lookup_pipe, input_ids, greedy_config(MAX_NEW_TOKENS, MAX_NGRAM_SIZE))

        assert result.perf_metrics.get_num_generated_tokens() == reference.perf_metrics.get_num_generated_tokens()
        assert reference.perf_metrics.get_num_generated_tokens() == MAX_NEW_TOKENS

    def test_no_running_requests_after_generate(
        self, reference_pipe: ContinuousBatchingPipeline, prompt_lookup_pipe: ContinuousBatchingPipeline
    ) -> None:
        input_ids = encode(reference_pipe, PROMPTS["repetitive"])
        generate_one(reference_pipe, input_ids, greedy_config(MAX_NEW_TOKENS))
        generate_one(prompt_lookup_pipe, input_ids, greedy_config(MAX_NEW_TOKENS, MAX_NGRAM_SIZE))

        assert not prompt_lookup_pipe.has_non_finished_requests()
        assert not reference_pipe.has_non_finished_requests()

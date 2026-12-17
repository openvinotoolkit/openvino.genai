# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import openvino_genai as ov_genai
import pytest
from optimum.intel.openvino import OVModelForVisualCausalLM

from utils.constants import get_default_llm_properties
from utils.hugging_face import (
    OVConvertedModelSchema,
    download_and_convert_model,
    download_and_convert_model_class,
    generate_and_save_gemma4_mtp_assistant_model,
)

GEMMA4_MTP_MODEL_ID = "optimum-intel-internal-testing/tiny-random-gemma4"
PROMPTS = ["OpenVINO is", "The capital of France is", "Hello, my name is"]


def gemma4_mtp_greedy_config(**overrides: object) -> ov_genai.GenerationConfig:
    config = ov_genai.GenerationConfig(
        do_sample=False,
        max_new_tokens=8,
        ignore_eos=True,
        num_assistant_tokens=3,
        apply_chat_template=False,
    )
    for name, value in overrides.items():
        setattr(config, name, value)
    return config


def scheduler_config(enable_prefix_caching: bool) -> ov_genai.SchedulerConfig:
    config = ov_genai.SchedulerConfig()
    config.enable_prefix_caching = enable_prefix_caching
    return config


# The stateful strategy reads the text-only export (input_ids, mtp_* outputs).
@pytest.fixture(scope="module")
def gemma4_mtp_text_target() -> OVConvertedModelSchema:
    return download_and_convert_model(GEMMA4_MTP_MODEL_ID)


# CB embeds the assistant's token with the main text embeddings model, so it needs the decomposed export.
@pytest.fixture(scope="module")
def gemma4_mtp_vlm_target() -> OVConvertedModelSchema:
    return download_and_convert_model_class(GEMMA4_MTP_MODEL_ID, OVModelForVisualCausalLM)


@pytest.fixture(scope="module")
def gemma4_mtp_draft_path(gemma4_mtp_text_target: OVConvertedModelSchema) -> Path:
    return generate_and_save_gemma4_mtp_assistant_model(gemma4_mtp_text_target.models_path)


@pytest.fixture(scope="module")
def gemma4_mtp_cb_pipe(
    gemma4_mtp_vlm_target: OVConvertedModelSchema, gemma4_mtp_draft_path: Path
) -> ov_genai.ContinuousBatchingPipeline:
    properties = get_default_llm_properties()
    properties["draft_model"] = ov_genai.draft_model(gemma4_mtp_draft_path, "CPU")
    return ov_genai.ContinuousBatchingPipeline(
        gemma4_mtp_vlm_target.models_path, scheduler_config(enable_prefix_caching=False), "CPU", properties
    )


@pytest.fixture(scope="module")
def gemma4_mtp_stateful_pipe(
    gemma4_mtp_text_target: OVConvertedModelSchema, gemma4_mtp_draft_path: Path
) -> ov_genai.LLMPipeline:
    return ov_genai.LLMPipeline(
        gemma4_mtp_text_target.models_path,
        "CPU",
        draft_model=ov_genai.draft_model(gemma4_mtp_draft_path, "CPU"),
        ATTENTION_BACKEND="SDPA",
        **get_default_llm_properties(),
    )


@pytest.fixture(scope="module")
def gemma4_mtp_target_pipe(gemma4_mtp_text_target: OVConvertedModelSchema) -> ov_genai.LLMPipeline:
    return ov_genai.LLMPipeline(
        gemma4_mtp_text_target.models_path, "CPU", ATTENTION_BACKEND="SDPA", **get_default_llm_properties()
    )


def generate_stateful_tokens(pipe: ov_genai.LLMPipeline, prompt: str, **overrides: object) -> list[int]:
    inputs = pipe.get_tokenizer().encode(prompt, add_special_tokens=True)
    return list(pipe.generate(inputs, gemma4_mtp_greedy_config(**overrides)).tokens[0])


# The CB pipe runs on embeddings, so it takes prompts as text; read_all() keeps the generated token ids.
def generate_cb_tokens(pipe: ov_genai.ContinuousBatchingPipeline, prompts: list[str]) -> list[list[int]]:
    handles = [
        pipe.add_request(request_id, prompt, gemma4_mtp_greedy_config()) for request_id, prompt in enumerate(prompts)
    ]
    while pipe.has_non_finished_requests():
        pipe.step()
    tokens = []
    for handle in handles:
        outputs = handle.read_all()
        assert len(outputs) == 1
        tokens.append(list(outputs[0].generated_ids))
    return tokens


@pytest.fixture(scope="module")
def gemma4_mtp_target_tokens(gemma4_mtp_target_pipe: ov_genai.LLMPipeline) -> list[list[int]]:
    return [generate_stateful_tokens(gemma4_mtp_target_pipe, prompt, num_assistant_tokens=0) for prompt in PROMPTS]


@pytest.fixture(scope="module")
def gemma4_mtp_stateful_tokens(gemma4_mtp_stateful_pipe: ov_genai.LLMPipeline) -> list[list[int]]:
    return [generate_stateful_tokens(gemma4_mtp_stateful_pipe, prompt) for prompt in PROMPTS]


def test_gemma4_mtp_stateful_matches_target(
    gemma4_mtp_stateful_tokens: list[list[int]], gemma4_mtp_target_tokens: list[list[int]]
) -> None:
    assert gemma4_mtp_stateful_tokens == gemma4_mtp_target_tokens


@pytest.mark.parametrize("prompt_index", range(len(PROMPTS)))
def test_gemma4_mtp_cb_matches_stateful_and_target(
    gemma4_mtp_cb_pipe: ov_genai.ContinuousBatchingPipeline,
    gemma4_mtp_stateful_tokens: list[list[int]],
    gemma4_mtp_target_tokens: list[list[int]],
    prompt_index: int,
) -> None:
    tokens = generate_cb_tokens(gemma4_mtp_cb_pipe, [PROMPTS[prompt_index]])

    assert tokens == [gemma4_mtp_stateful_tokens[prompt_index]]
    assert tokens == [gemma4_mtp_target_tokens[prompt_index]]


def test_gemma4_mtp_cb_batch_matches_target(
    gemma4_mtp_cb_pipe: ov_genai.ContinuousBatchingPipeline, gemma4_mtp_target_tokens: list[list[int]]
) -> None:
    assert generate_cb_tokens(gemma4_mtp_cb_pipe, PROMPTS) == gemma4_mtp_target_tokens


def test_gemma4_mtp_cb_reports_speculative_metrics(gemma4_mtp_cb_pipe: ov_genai.ContinuousBatchingPipeline) -> None:
    config = gemma4_mtp_greedy_config()

    metrics = gemma4_mtp_cb_pipe.generate([PROMPTS[0]], [config])[0].extended_perf_metrics

    assert metrics.main_model_metrics.get_num_generated_tokens() == config.max_new_tokens
    assert metrics.get_num_draft_tokens() > 0
    assert 0 <= metrics.get_num_accepted_tokens() <= metrics.get_num_draft_tokens()


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"do_sample": True}, "greedy decoding only"),
        ({"num_beams": 2, "num_return_sequences": 2}, "greedy decoding only"),
        ({"num_assistant_tokens": 0}, "num_assistant_tokens > 0"),
        # The last token and its candidates must fit in one forward.
        (
            {"num_assistant_tokens": ov_genai.SchedulerConfig().max_num_batched_tokens},
            "max_num_batched_tokens > num_assistant_tokens",
        ),
    ],
    ids=["sampling", "beam_search", "zero_assistant_tokens", "window_over_batch"],
)
def test_gemma4_mtp_cb_rejects_generation_config(
    gemma4_mtp_cb_pipe: ov_genai.ContinuousBatchingPipeline, overrides: dict[str, object], message: str
) -> None:
    with pytest.raises(RuntimeError, match=message):
        gemma4_mtp_cb_pipe.generate([PROMPTS[0]], [gemma4_mtp_greedy_config(**overrides)])


def test_gemma4_mtp_cb_rejects_prefix_caching(
    gemma4_mtp_vlm_target: OVConvertedModelSchema, gemma4_mtp_draft_path: Path
) -> None:
    properties = get_default_llm_properties()
    properties["draft_model"] = ov_genai.draft_model(gemma4_mtp_draft_path, "CPU")

    with pytest.raises(RuntimeError, match="does not support prefix caching"):
        ov_genai.ContinuousBatchingPipeline(
            gemma4_mtp_vlm_target.models_path, scheduler_config(enable_prefix_caching=True), "CPU", properties
        )


def test_gemma4_mtp_cb_rejects_cache_eviction(
    gemma4_mtp_vlm_target: OVConvertedModelSchema, gemma4_mtp_draft_path: Path
) -> None:
    properties = get_default_llm_properties()
    properties["draft_model"] = ov_genai.draft_model(gemma4_mtp_draft_path, "CPU")
    config = scheduler_config(enable_prefix_caching=False)
    config.use_cache_eviction = True
    config.cache_eviction_config = ov_genai.CacheEvictionConfig(
        start_size=32, recent_size=128, max_cache_size=960, aggregation_mode=ov_genai.AggregationMode.NORM_SUM
    )

    with pytest.raises(RuntimeError, match="does not support cache eviction"):
        ov_genai.ContinuousBatchingPipeline(gemma4_mtp_vlm_target.models_path, config, "CPU", properties)


# The assistant reads the main KV cache in place, so it cannot run on another device.
def test_gemma4_mtp_cb_rejects_other_assistant_device(
    gemma4_mtp_vlm_target: OVConvertedModelSchema, gemma4_mtp_draft_path: Path
) -> None:
    properties = get_default_llm_properties()
    properties["draft_model"] = ov_genai.draft_model(gemma4_mtp_draft_path, "GPU")

    with pytest.raises(RuntimeError, match="must run on the main device CPU, got GPU"):
        ov_genai.ContinuousBatchingPipeline(
            gemma4_mtp_vlm_target.models_path, scheduler_config(enable_prefix_caching=False), "CPU", properties
        )


# ATTENTION_BACKEND="PA" must select the CB assistant, not the stateful one; the text-only export has no embedder.
def test_gemma4_mtp_llm_pipeline_pa_selects_cb_assistant(
    gemma4_mtp_text_target: OVConvertedModelSchema, gemma4_mtp_draft_path: Path
) -> None:
    with pytest.raises(RuntimeError, match="shared-KV assistant embeds tokens with the main text embeddings model"):
        ov_genai.LLMPipeline(
            gemma4_mtp_text_target.models_path,
            "CPU",
            draft_model=ov_genai.draft_model(gemma4_mtp_draft_path, "CPU"),
            ATTENTION_BACKEND="PA",
            **get_default_llm_properties(),
        )

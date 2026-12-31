# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
import openvino as ov
import pytest
import torch
from openvino_genai import (
    ASRGenerationConfig,
    ChatHistory,
    ContinuousBatchingPipeline,
    GenerationConfig,
    LLMPipeline,
    SchedulerConfig,
    VLMPipeline,
    WhisperGenerationConfig,
)

from test_vlm_pipeline import _get_ov_model
from utils.hugging_face import OVConvertedModelSchema, download_and_convert_model
from utils.ov_genai_pipelines import (
    PipelineType,
    create_ov_cb_pipeline,
    create_ov_pipeline,
    dict_to_scheduler_config,
)

PROMPT = "The Sun is"
VLM_MODEL_ID = "optimum-intel-internal-testing/tiny-random-qwen2vl"
TOP_LOGPROBS = 3
LOGPROB_TOKEN_IDS = [100, 200]
REQUESTS = [{"top_logprobs": 1}, {"logprob_token_ids": LOGPROB_TOKEN_IDS}]
MAX_SIZE_T = 2**64 - 1
# The pipelines and the reference model compute the logits with different inference settings.
TOLERANCE = 1e-3


@pytest.fixture(scope="module")
def model() -> OVConvertedModelSchema:
    return download_and_convert_model("facebook/opt-125m")


@pytest.fixture(scope="module")
def prompt_ids(model: OVConvertedModelSchema) -> list[int]:
    return model.hf_tokenizer(PROMPT, add_special_tokens=True)["input_ids"]


@pytest.fixture(scope="module")
def input_ids(prompt_ids: list[int]) -> ov.Tensor:
    return ov.Tensor(np.array([prompt_ids], dtype=np.int64))


@pytest.fixture(scope="module")
def stateful_pipe(model: OVConvertedModelSchema) -> LLMPipeline:
    return create_ov_pipeline(model.models_path, PipelineType.STATEFUL)


@pytest.fixture(scope="module")
def paged_attention_pipe(model: OVConvertedModelSchema) -> LLMPipeline:
    return create_ov_pipeline(model.models_path, PipelineType.PAGED_ATTENTION)


@pytest.fixture(scope="module")
def cb_pipe(model: OVConvertedModelSchema) -> ContinuousBatchingPipeline:
    return create_ov_cb_pipeline(model.models_path, PipelineType.CONTINUOUS_BATCHING)


@pytest.fixture(scope="module")
def speculative_pipe(model: OVConvertedModelSchema) -> ContinuousBatchingPipeline:
    return create_ov_cb_pipeline(model.models_path, PipelineType.SPECULATIVE_DECODING)


@pytest.fixture(scope="module")
def chunking_pipe(model: OVConvertedModelSchema) -> ContinuousBatchingPipeline:
    # A step processes two prompt tokens.
    scheduler_config = dict_to_scheduler_config({"dynamic_split_fuse": True, "max_num_batched_tokens": 2})
    return create_ov_cb_pipeline(model.models_path, PipelineType.CONTINUOUS_BATCHING, scheduler_config=scheduler_config)


@pytest.fixture(scope="module")
def prefix_caching_pipe(model: OVConvertedModelSchema) -> ContinuousBatchingPipeline:
    scheduler_config = dict_to_scheduler_config({"enable_prefix_caching": True})
    return create_ov_cb_pipeline(model.models_path, PipelineType.CONTINUOUS_BATCHING, scheduler_config=scheduler_config)


@pytest.fixture(scope="module", params=["SDPA", "PA"])
def vlm_pipe(request: pytest.FixtureRequest) -> VLMPipeline:
    return VLMPipeline(_get_ov_model(VLM_MODEL_ID), "CPU", ATTENTION_BACKEND=request.param)


@pytest.fixture(scope="module")
def vlm_cb_pipe() -> ContinuousBatchingPipeline:
    return ContinuousBatchingPipeline(_get_ov_model(VLM_MODEL_ID), SchedulerConfig(), "CPU")


def generate_with_llm_pipeline(pipe: LLMPipeline, input_ids: ov.Tensor, config: GenerationConfig) -> list[tuple]:
    results = pipe.generate(input_ids, config)
    return list(zip(results.tokens, results.top_logprobs, results.token_id_logprobs))


def generate_with_cb_pipeline(
    pipe: ContinuousBatchingPipeline, input_ids: ov.Tensor, config: GenerationConfig
) -> list[tuple]:
    result = pipe.generate([input_ids], [config])[0]
    return list(zip(result.m_generation_ids, result.top_logprobs, result.token_id_logprobs))


def generate_with_handle(
    pipe: ContinuousBatchingPipeline, input_ids: ov.Tensor, config: GenerationConfig
) -> list[tuple]:
    handle = pipe.add_request(0, input_ids, config)
    while pipe.has_non_finished_requests():
        pipe.step()
    return [(output.generated_ids, output.top_logprobs, output.token_id_logprobs) for output in handle.read_all()]


# Each returns (token ids, top_logprobs, token_id_logprobs) of every generated sequence.
GENERATORS = {
    "stateful": ("stateful_pipe", generate_with_llm_pipeline),
    "paged_attention": ("paged_attention_pipe", generate_with_llm_pipeline),
    "cb_generate": ("cb_pipe", generate_with_cb_pipeline),
    "cb_handle": ("cb_pipe", generate_with_handle),
}


@pytest.fixture(params=GENERATORS)
def generate(request: pytest.FixtureRequest):
    pipe_fixture, generator = GENERATORS[request.param]
    pipe = request.getfixturevalue(pipe_fixture)
    return lambda input_ids, config: generator(pipe, input_ids, config)


def assert_logprobs_match_reference(
    model: OVConvertedModelSchema,
    prompt_ids: list[int],
    sequence: tuple,
    top_logprobs: int = TOP_LOGPROBS,
    logprob_token_ids: list[int] = LOGPROB_TOKEN_IDS,
) -> None:
    tokens, top_rows, token_id_rows = sequence
    assert len(tokens) > 0
    assert len(top_rows) == len(tokens)
    assert len(token_id_rows) == len(tokens)
    logits = model.opt_model(input_ids=torch.tensor([prompt_ids + list(tokens)])).logits[0].float()
    # Row i of the reference predicts token i + 1.
    reference = torch.log_softmax(logits, dim=-1)[len(prompt_ids) - 1 :]
    for position in range(len(tokens)):
        expected_top = reference[position].topk(top_logprobs)
        assert top_rows[position].token_ids.tolist() == expected_top.indices.tolist()
        np.testing.assert_allclose(top_rows[position].logprobs, expected_top.values.numpy(), atol=TOLERANCE)
        np.testing.assert_allclose(
            token_id_rows[position], reference[position][logprob_token_ids].numpy(), atol=TOLERANCE
        )


def assert_echo_logprobs_match_reference(model: OVConvertedModelSchema, prompt_ids: list[int], sequence: tuple) -> None:
    tokens, top_rows, token_id_rows = sequence
    assert list(tokens[: len(prompt_ids)]) == prompt_ids
    # No token precedes the first prompt token.
    assert top_rows[0].token_ids.size == 0
    assert top_rows[0].logprobs.size == 0
    assert token_id_rows[0] == []
    assert_logprobs_match_reference(model, prompt_ids[:1], (tokens[1:], top_rows[1:], token_id_rows[1:]))


@pytest.mark.parametrize(
    "decoding",
    [
        {},
        # The values don't depend on what changes the choice of the token.
        {"repetition_penalty": 2.0},
        {"do_sample": True, "temperature": 0.7, "top_k": 2, "rng_seed": 0},
    ],
    ids=["greedy", "penalty", "multinomial"],
)
def test_logprobs_match_reference(
    model: OVConvertedModelSchema, prompt_ids: list[int], input_ids: ov.Tensor, generate, decoding: dict
):
    config = GenerationConfig(
        max_new_tokens=4, top_logprobs=TOP_LOGPROBS, logprob_token_ids=LOGPROB_TOKEN_IDS, **decoding
    )
    sequences = generate(input_ids, config)
    assert len(sequences) == 1
    assert len(sequences[0][0]) == 4
    assert_logprobs_match_reference(model, prompt_ids, sequences[0])


# The stateful pipeline is left out: the logits of its forked sequences differ from the reference model's.
@pytest.mark.parametrize("generate", ["paged_attention", "cb_generate", "cb_handle"], indirect=True)
def test_num_return_sequences(model: OVConvertedModelSchema, prompt_ids: list[int], input_ids: ov.Tensor, generate):
    config = GenerationConfig(
        max_new_tokens=3,
        do_sample=True,
        rng_seed=0,
        num_return_sequences=3,
        top_logprobs=TOP_LOGPROBS,
        logprob_token_ids=LOGPROB_TOKEN_IDS,
    )
    sequences = generate(input_ids, config)
    assert len(sequences) == 3
    for sequence in sequences:
        assert_logprobs_match_reference(model, prompt_ids, sequence)
    # The sequences are forked after the first token.
    for _, top_rows, token_id_rows in sequences[1:]:
        assert top_rows[0].logprobs.tolist() == sequences[0][1][0].logprobs.tolist()
        assert token_id_rows[0] == sequences[0][2][0]


@pytest.mark.parametrize("top_logprobs", [None, MAX_SIZE_T], ids=["vocab_size", "max_size_t"])
def test_whole_vocabulary(
    model: OVConvertedModelSchema,
    prompt_ids: list[int],
    input_ids: ov.Tensor,
    stateful_pipe: LLMPipeline,
    top_logprobs: int | None,
):
    logits = model.opt_model(input_ids=torch.tensor([prompt_ids])).logits[0].float()
    reference = torch.log_softmax(logits, dim=-1)[-1]
    vocab_size = reference.shape[0]
    config = GenerationConfig(max_new_tokens=1)
    # Keyword arguments are limited to signed 64-bit values.
    config.top_logprobs = vocab_size if top_logprobs is None else top_logprobs
    results = stateful_pipe.generate(input_ids, config)
    whole_vocabulary = results.top_logprobs[0][0]
    assert whole_vocabulary.token_ids.size == 0
    assert whole_vocabulary.logprobs.shape == (vocab_size,)
    np.testing.assert_allclose(whole_vocabulary.logprobs, reference.numpy(), atol=TOLERANCE)

    config.top_logprobs = vocab_size - 1
    below_vocabulary = stateful_pipe.generate(input_ids, config).top_logprobs[0][0]
    assert below_vocabulary.token_ids.size == vocab_size - 1
    assert below_vocabulary.token_ids[0] == whole_vocabulary.logprobs.argmax()


# The stateful pipeline doesn't support echo.
@pytest.mark.parametrize("generate", ["paged_attention", "cb_generate", "cb_handle"], indirect=True)
@pytest.mark.parametrize(
    "generation",
    [
        {"max_new_tokens": 0},
        {"max_new_tokens": 2},
        {"max_new_tokens": 2, "do_sample": True, "rng_seed": 0, "num_return_sequences": 2},
    ],
    ids=["prompt_only", "greedy", "two_sequences"],
)
def test_echo(model: OVConvertedModelSchema, prompt_ids: list[int], input_ids: ov.Tensor, generate, generation: dict):
    config = GenerationConfig(echo=True, top_logprobs=TOP_LOGPROBS, logprob_token_ids=LOGPROB_TOKEN_IDS, **generation)
    sequences = generate(input_ids, config)
    assert len(sequences) == generation.get("num_return_sequences", 1)
    for sequence in sequences:
        assert len(sequence[0]) == len(prompt_ids) + generation["max_new_tokens"]
        assert_echo_logprobs_match_reference(model, prompt_ids, sequence)


@pytest.mark.parametrize("max_new_tokens", [0, 2])
@pytest.mark.parametrize(
    "requested,not_requested",
    [({"top_logprobs": 1}, "token_id_logprobs"), ({"logprob_token_ids": LOGPROB_TOKEN_IDS}, "top_logprobs")],
    ids=["top_logprobs", "logprob_token_ids"],
)
def test_echo_returns_requested_only(
    prompt_ids: list[int],
    input_ids: ov.Tensor,
    cb_pipe: ContinuousBatchingPipeline,
    max_new_tokens: int,
    requested: dict,
    not_requested: str,
):
    handle = cb_pipe.add_request(0, input_ids, GenerationConfig(max_new_tokens=max_new_tokens, echo=True, **requested))
    while cb_pipe.has_non_finished_requests():
        cb_pipe.step()
    output = handle.read_all()[0]
    assert len(output.generated_ids) == len(prompt_ids) + max_new_tokens
    assert len(output.top_logprobs) + len(output.token_id_logprobs) == len(output.generated_ids)
    assert getattr(output, not_requested) == []


@pytest.mark.parametrize("max_new_tokens", [0, 2])
def test_echo_of_prompt_processed_in_chunks(
    model: OVConvertedModelSchema,
    prompt_ids: list[int],
    input_ids: ov.Tensor,
    chunking_pipe: ContinuousBatchingPipeline,
    max_new_tokens: int,
):
    config = GenerationConfig(
        max_new_tokens=max_new_tokens, echo=True, top_logprobs=TOP_LOGPROBS, logprob_token_ids=LOGPROB_TOKEN_IDS
    )
    handle = chunking_pipe.add_request(0, input_ids, config)
    num_steps = 0
    streamed_tokens, streamed_top, streamed_token_ids = [], [], []
    while chunking_pipe.has_non_finished_requests() or handle.can_read():
        if chunking_pipe.has_non_finished_requests():
            chunking_pipe.step()
            num_steps += 1
        if handle.can_read():
            for output in handle.read().values():
                streamed_tokens += output.generated_ids
                streamed_top += output.top_logprobs
                streamed_token_ids += output.token_id_logprobs
    assert len(prompt_ids) == 4
    # The step of the last prompt tokens generates the first token.
    assert num_steps == 2 + max(max_new_tokens - 1, 0)
    assert len(streamed_tokens) == len(prompt_ids) + max_new_tokens
    assert_echo_logprobs_match_reference(model, prompt_ids, (streamed_tokens, streamed_top, streamed_token_ids))


@pytest.mark.parametrize("num_steps_before_echo", [0, 1], ids=["prompt", "decoding"])
def test_echo_after_another_request(
    model: OVConvertedModelSchema,
    prompt_ids: list[int],
    input_ids: ov.Tensor,
    cb_pipe: ContinuousBatchingPipeline,
    num_steps_before_echo: int,
):
    other_ids = ov.Tensor(np.array([model.hf_tokenizer("Why is the sky blue?")["input_ids"]], dtype=np.int64))
    other_handle = cb_pipe.add_request(0, other_ids, GenerationConfig(max_new_tokens=4))
    for _ in range(num_steps_before_echo):
        cb_pipe.step()
    config = GenerationConfig(
        max_new_tokens=2, echo=True, top_logprobs=TOP_LOGPROBS, logprob_token_ids=LOGPROB_TOKEN_IDS
    )
    handle = cb_pipe.add_request(1, input_ids, config)
    while cb_pipe.has_non_finished_requests():
        cb_pipe.step()
    assert len(other_handle.read_all()[0].generated_ids) == 4
    output = handle.read_all()[0]
    assert_echo_logprobs_match_reference(
        model, prompt_ids, (output.generated_ids, output.top_logprobs, output.token_id_logprobs)
    )


def test_echo_whole_vocabulary(
    model: OVConvertedModelSchema, prompt_ids: list[int], input_ids: ov.Tensor, cb_pipe: ContinuousBatchingPipeline
):
    config = GenerationConfig(max_new_tokens=1, echo=True)
    config.top_logprobs = MAX_SIZE_T
    rows = cb_pipe.generate([input_ids], [config])[0].top_logprobs[0]
    assert all(row.token_ids.size == 0 for row in rows)
    assert rows[0].logprobs.size == 0
    logits = model.opt_model(input_ids=torch.tensor([prompt_ids])).logits[0].float()
    # The row after the first one of each input token is the model output after that token.
    # The difference from the reference model grows with the magnitude of the unlikely tokens' values.
    np.testing.assert_allclose(
        np.stack([row.logprobs for row in rows[1:]]),
        torch.log_softmax(logits, dim=-1).numpy(),
        atol=TOLERANCE,
        rtol=1e-4,
    )


@pytest.mark.parametrize("requested", REQUESTS, ids=["top_logprobs", "logprob_token_ids"])
def test_echo_with_prefix_caching_is_rejected(
    input_ids: ov.Tensor, prefix_caching_pipe: ContinuousBatchingPipeline, requested: dict
):
    with pytest.raises(RuntimeError, match="SchedulerConfig::enable_prefix_caching is true"):
        prefix_caching_pipe.add_request(0, input_ids, GenerationConfig(max_new_tokens=1, echo=True, **requested))
    assert not prefix_caching_pipe.has_non_finished_requests()
    result = prefix_caching_pipe.generate([input_ids], [GenerationConfig(max_new_tokens=1, **requested)])[0]
    assert len(result.top_logprobs[0]) + len(result.token_id_logprobs[0]) == 1


@pytest.mark.parametrize("logprobs", [0, 1])
def test_generated_log_probs_do_not_depend_on_other_logprobs(
    input_ids: ov.Tensor, cb_pipe: ContinuousBatchingPipeline, logprobs: int
):
    def read_all(**requested) -> tuple:
        config = GenerationConfig(max_new_tokens=4, do_sample=True, rng_seed=0, logprobs=logprobs, **requested)
        handle = cb_pipe.add_request(0, input_ids, config)
        while cb_pipe.has_non_finished_requests():
            cb_pipe.step()
        output = handle.read_all()[0]
        return output.generated_ids, output.generated_log_probs, output.score

    assert read_all(top_logprobs=TOP_LOGPROBS, logprob_token_ids=LOGPROB_TOKEN_IDS) == read_all()


def test_top_logprob_equals_generated_log_prob(input_ids: ov.Tensor, cb_pipe: ContinuousBatchingPipeline):
    handle = cb_pipe.add_request(0, input_ids, GenerationConfig(max_new_tokens=4, logprobs=1, top_logprobs=1))
    while cb_pipe.has_non_finished_requests():
        cb_pipe.step()
    output = handle.read_all()[0]
    # Greedy decoding without penalties generates the most likely token.
    assert [top.token_ids.tolist() for top in output.top_logprobs] == [[token] for token in output.generated_ids]
    assert [top.logprobs.tolist() for top in output.top_logprobs] == [
        [logprob] for logprob in output.generated_log_probs
    ]


def test_stop_string_and_streaming(
    model: OVConvertedModelSchema, prompt_ids: list[int], input_ids: ov.Tensor, cb_pipe: ContinuousBatchingPipeline
):
    config = GenerationConfig(max_new_tokens=8, top_logprobs=TOP_LOGPROBS, logprob_token_ids=LOGPROB_TOKEN_IDS)
    tokens = generate_with_handle(cb_pipe, input_ids, config)[0][0]
    # The first token would leave no output. The text must not be stripped: it is encoded back to match the tokens.
    stop_token = next(token for token in tokens[1:] if model.hf_tokenizer.decode([token]).strip())
    config.stop_strings = {model.hf_tokenizer.decode([stop_token])}

    handle = cb_pipe.add_request(0, input_ids, config)
    streamed_tokens, streamed_top, streamed_token_ids = [], [], []
    while cb_pipe.has_non_finished_requests() or handle.can_read():
        if cb_pipe.has_non_finished_requests():
            cb_pipe.step()
        # read() waits for the tokens that the stop string holds back.
        if handle.can_read():
            for output in handle.read().values():
                streamed_tokens += output.generated_ids
                streamed_top += output.top_logprobs
                streamed_token_ids += output.token_id_logprobs
    assert 0 < len(streamed_tokens) < len(tokens)
    assert_logprobs_match_reference(model, prompt_ids, (streamed_tokens, streamed_top, streamed_token_ids))


def test_config_loading(tmp_path):
    expected = {"top_logprobs": TOP_LOGPROBS, "logprob_token_ids": LOGPROB_TOKEN_IDS}
    json_path = tmp_path / "generation_config.json"
    json_path.write_text(json.dumps(expected))
    updated = GenerationConfig()
    updated.update_generation_config(**expected)
    for config in GenerationConfig(json_path), GenerationConfig(**expected), updated:
        assert config.top_logprobs == TOP_LOGPROBS
        assert config.logprob_token_ids == LOGPROB_TOKEN_IDS
    assert GenerationConfig().top_logprobs == 0
    assert GenerationConfig().logprob_token_ids == []


@pytest.mark.parametrize("requested", REQUESTS, ids=["top_logprobs", "logprob_token_ids"])
@pytest.mark.parametrize(
    "unsupported",
    [{"num_beams": 2}, {"num_assistant_tokens": 5}],
    ids=["beam_search", "assisting_generation"],
)
def test_unsupported_config_is_rejected(requested: dict, unsupported: dict):
    with pytest.raises(RuntimeError, match="'top_logprobs' and 'logprob_token_ids' are"):
        GenerationConfig(max_new_tokens=1, **requested, **unsupported).validate()


@pytest.mark.parametrize("requested", REQUESTS, ids=["top_logprobs", "logprob_token_ids"])
@pytest.mark.parametrize(
    "config_type,properties", [(WhisperGenerationConfig, {"is_multilingual": False}), (ASRGenerationConfig, {})]
)
def test_speech_recognition_config_is_rejected(config_type: type, properties: dict, requested: dict):
    with pytest.raises(RuntimeError, match="'top_logprobs' and 'logprob_token_ids' are not supported"):
        config_type(max_new_tokens=1, **properties, **requested).validate()


@pytest.mark.parametrize("requested", REQUESTS, ids=["top_logprobs", "logprob_token_ids"])
@pytest.mark.parametrize("pipe_fixture", ["stateful_pipe", "paged_attention_pipe", "cb_pipe"])
def test_text_results_are_rejected(request: pytest.FixtureRequest, pipe_fixture: str, requested: dict):
    pipe = request.getfixturevalue(pipe_fixture)
    config = GenerationConfig(max_new_tokens=1, **requested)
    with pytest.raises(RuntimeError, match="are not returned with text"):
        if isinstance(pipe, ContinuousBatchingPipeline):
            pipe.generate([PROMPT], [config])
        else:
            pipe.generate(PROMPT, config)


@pytest.mark.vlm
@pytest.mark.parametrize("requested", REQUESTS, ids=["top_logprobs", "logprob_token_ids"])
@pytest.mark.parametrize("is_chat_history", [False, True], ids=["string", "chat_history"])
def test_vlm_text_results_are_rejected(vlm_pipe: VLMPipeline, is_chat_history: bool, requested: dict):
    inputs = ChatHistory([{"role": "user", "content": PROMPT}]) if is_chat_history else PROMPT
    with pytest.raises(RuntimeError, match="are not returned with text"):
        vlm_pipe.generate(inputs, generation_config=GenerationConfig(max_new_tokens=1, **requested))
    assert len(vlm_pipe.generate(inputs, generation_config=GenerationConfig(max_new_tokens=1)).texts) == 1


@pytest.mark.vlm
@pytest.mark.parametrize("max_new_tokens", [0, 2])
def test_vlm_echo(vlm_cb_pipe: ContinuousBatchingPipeline, max_new_tokens: int):
    image = ov.Tensor(np.full((1, 64, 64, 3), 127, dtype=np.uint8))
    config = GenerationConfig(max_new_tokens=max_new_tokens, echo=True, logprobs=1)
    config.top_logprobs = MAX_SIZE_T
    handle = vlm_cb_pipe.add_request(0, PROMPT, [image], config)
    while vlm_cb_pipe.has_non_finished_requests():
        vlm_cb_pipe.step()
    output = handle.read_all()[0]
    assert len(output.generated_ids) > max_new_tokens
    assert len(output.top_logprobs) == len(output.generated_ids)
    assert output.top_logprobs[0].logprobs.size == 0
    # logprobs returns the log-probability of each token after the first one.
    assert [
        row.logprobs[token] for token, row in zip(output.generated_ids[1:], output.top_logprobs[1:])
    ] == pytest.approx(output.generated_log_probs[1:], abs=1e-5)


def test_token_id_out_of_vocabulary_is_rejected(
    input_ids: ov.Tensor, stateful_pipe: LLMPipeline, cb_pipe: ContinuousBatchingPipeline
):
    out_of_vocabulary = GenerationConfig(max_new_tokens=1, logprob_token_ids=[10**9])
    multinomial = GenerationConfig(max_new_tokens=4, do_sample=True, temperature=1.7, rng_seed=42)
    expected_tokens = stateful_pipe.generate(input_ids, multinomial).tokens

    with pytest.raises(RuntimeError, match="'logprob_token_ids' must be within"):
        stateful_pipe.generate(input_ids, out_of_vocabulary)
    # The rejected greedy request must not leave its sampler state to the next request.
    assert stateful_pipe.generate(input_ids, multinomial).tokens == expected_tokens

    with pytest.raises(RuntimeError, match="'logprob_token_ids' must be within"):
        cb_pipe.add_request(0, input_ids, out_of_vocabulary)
    with pytest.raises(RuntimeError, match="'logprob_token_ids' must be within"):
        cb_pipe.generate([input_ids, input_ids], [GenerationConfig(max_new_tokens=1), out_of_vocabulary])
    assert not cb_pipe.has_non_finished_requests()
    assert len(cb_pipe.generate([input_ids], [GenerationConfig(max_new_tokens=1)])[0].m_generation_ids[0]) == 1


@pytest.mark.parametrize("requested", REQUESTS, ids=["top_logprobs", "logprob_token_ids"])
def test_speculative_decoding_is_rejected(
    input_ids: ov.Tensor, speculative_pipe: ContinuousBatchingPipeline, requested: dict
):
    # The config has no assisting generation parameters, so validate() accepts it.
    with pytest.raises(RuntimeError, match="are not supported with assisting generation"):
        speculative_pipe.add_request(0, input_ids, GenerationConfig(max_new_tokens=1, **requested))
    assert not speculative_pipe.has_non_finished_requests()
    results = speculative_pipe.generate([input_ids], [GenerationConfig(max_new_tokens=2, num_assistant_tokens=2)])
    assert len(results[0].m_generation_ids[0]) == 2


@pytest.mark.parametrize("requested", REQUESTS, ids=["top_logprobs", "logprob_token_ids"])
def test_echo_prompt_logprobs_after_preemption(
    model_dir: Path, input_ids: ov.Tensor, cb_pipe: ContinuousBatchingPipeline, requested: dict
):
    config = GenerationConfig(max_new_tokens=4, do_sample=False, echo=True, **requested)
    expected = cb_pipe.generate([input_ids], [config])[0]

    scheduler_config = SchedulerConfig()
    scheduler_config.num_kv_blocks = 2
    scheduler_config.dynamic_split_fuse = True
    scheduler_config.max_num_batched_tokens = 256
    scheduler_config.max_num_seqs = 256
    scheduler_config.enable_prefix_caching = False

    preempting_pipe = ContinuousBatchingPipeline(model_dir, scheduler_config, "CPU")
    results = preempting_pipe.generate([input_ids, input_ids], [config, config])
    for actual in results:
        assert actual.m_generation_ids == expected.m_generation_ids
        assert len(actual.m_top_logprobs[0]) == len(expected.m_top_logprobs[0])
        for actual_row, expected_row in zip(actual.m_top_logprobs[0], expected.m_top_logprobs[0]):
            assert actual_row.token_ids.tolist() == expected_row.token_ids.tolist()
            assert actual_row.logprobs.tolist() == pytest.approx(expected_row.logprobs.tolist(), abs=1e-5)

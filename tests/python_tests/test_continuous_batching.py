# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import os
import gc
import json
import pytest
import math
import random
import sys
import tempfile
import threading
import numpy as np

from pathlib import Path
from shutil import rmtree
from optimum.intel.utils.import_utils import is_transformers_version

import openvino as ov
import openvino.properties.hint as hints
from openvino_genai import (
    ContinuousBatchingPipeline,
    LLMPipeline,
    GenerationConfig,
    SchedulerConfig,
    draft_model,
    GenerationFinishReason,
    GenerationStatus,
    StreamingStatus,
    ChatHistory,
    Tokenizer,
)

from test_sampling import RandomSamplingTestStruct, get_current_platform_ref_texts

from utils.generation_config import get_greedy, get_beam_search, \
    get_multinomial_all_parameters, get_multinomial_temperature_and_num_return_sequence, \
    get_multinomial_temperature_and_top_k, get_multinomial_temperature, get_multinomial_temperature_and_top_p
from utils.atomic_download import AtomicDownloadManager
from utils.constants import get_default_llm_properties, get_ov_cache_converted_models_dir
from utils.network import retry_request
from utils.hugging_face import (
    OVConvertedModelSchema,
    download_and_convert_model,
    export_with_optimum_cli,
    run_hugging_face,
    sanitize_model_id,
)
from utils.ov_genai_pipelines import (
    create_ov_pipeline,
    create_ov_cb_pipeline,
    PipelineType,
    dict_to_scheduler_config,
    generate_and_compare,
    prepare_generation_config_by_pipe_type,
    convert_decoded_results_to_generation_result,
    GenerationChatInputsType,
)
from utils.comparation import compare_generation_results
from data.models import CHAT_MODELS_LIST, LINEAR_ATTENTION_MODELS_LIST
from data.test_dataset import get_test_dataset
from utils.custom_op import assert_ir_contains_op_type, get_extension_model, get_extension_lib_path, CustomAdd

#
# e2e tests on random and real models
#

FILE_DIR_NAME = Path(__file__).parent

COMMON_QUESTIONS = [
    '1+1=',
    'What is the previous answer?',
    'Why is the Sun yellow?',
    'What was my first question?'
]


COMMON_QUESTIONS_SHORT = [
    '1+1=',
    'Why is the Sun yellow?',
]


def test_generation_status_values_are_stable():
    assert GenerationStatus.RUNNING.value == 0
    assert GenerationStatus.FINISHED.value == 1
    assert GenerationStatus.IGNORED.value == 2
    assert GenerationStatus.CANCEL.value == 3
    assert GenerationStatus.STOP.value == 4
    assert GenerationStatus.FAILED.value == 5


def read_models_list(file_name: str) -> list[str]:
    models = []
    with open(file_name, encoding="utf-8") as f:
        for model_name in f:
            model_name = model_name.strip()
            # skip comment in model scope file
            if model_name.startswith('#'):
                continue
            models.append(model_name)
    return models

@pytest.fixture(scope="module")
def llm_model(request: pytest.FixtureRequest) -> OVConvertedModelSchema:
    return download_and_convert_model(request.param)


@pytest.fixture(scope="module")
def model_facebook_opt_125m() -> OVConvertedModelSchema:
    model_id : str = "facebook/opt-125m"
    return download_and_convert_model(model_id)


@pytest.fixture(scope="module")
def model_tinyllama_1_1b_chat() -> OVConvertedModelSchema:
    model_id: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    return download_and_convert_model(model_id)


@pytest.fixture(scope="module")
def tinyllama_lora_adapter() -> Path:
    from huggingface_hub import snapshot_download

    filename = "adapter_model.safetensors"
    adapter_dir = retry_request(
        lambda: snapshot_download(repo_id="smangrul/tinyllama_lora_sql", allow_patterns=[filename])
    )
    return Path(adapter_dir) / filename

@pytest.mark.parametrize(
    "read_method, expected_output",
    [("read", {}), ("read_all", [])],
)
def test_generation_handle_concurrent_stop_and_read_smoke(
    model_facebook_opt_125m: OVConvertedModelSchema,
    read_method: str,
    expected_output,
):
    cb_pipe = create_ov_cb_pipeline(
        model_facebook_opt_125m.models_path,
        pipeline_type=PipelineType.CONTINUOUS_BATCHING,
    )
    handle = cb_pipe.add_request(0, "The Sun is", generation_config=GenerationConfig(max_new_tokens=1))
    reader_thread_started = threading.Event()
    reader_output = []
    reader_error = []

    def read_output():
        reader_thread_started.set()
        try:
            reader_output.append(getattr(handle, read_method)())
        except RuntimeError as error:
            reader_error.append(error)

    reader = threading.Thread(target=read_output)
    reader.start()
    assert reader_thread_started.wait(timeout=5)

    handle.stop()
    reader.join(timeout=5)

    assert not reader.is_alive()
    assert handle.get_status() == GenerationStatus.STOP
    if reader_error:
        assert reader_output == []
        assert len(reader_error) == 1
        assert "GenerationHandle cannot be used after it is stopped / cancelled." in str(reader_error[0])
    else:
        assert reader_output == [expected_output]


def test_generation_handle_echo_only_publishes_output_and_finished_status(
    model_facebook_opt_125m: OVConvertedModelSchema,
):
    cb_pipe = create_ov_cb_pipeline(
        model_facebook_opt_125m.models_path,
        pipeline_type=PipelineType.CONTINUOUS_BATCHING,
    )
    handle = cb_pipe.add_request(
        0,
        "The Sun is",
        generation_config=GenerationConfig(max_new_tokens=0, echo=True),
    )

    while cb_pipe.has_non_finished_requests():
        cb_pipe.step()

    outputs = handle.read_all()

    assert handle.get_status() == GenerationStatus.FINISHED
    assert len(outputs) == 1
    assert outputs[0].generated_ids


def _raw_full_vocab_log_softmax(opt_model, full_ids):
    import torch

    # Independent reference: the full-vocabulary log-softmax of the raw model logits, computed outside
    # the genai sampler. Comparing against the pipeline's own generated_log_probs would share the
    # sampler's log-partition math and let a common normalization bug pass. The stateful model resets
    # its KV state on every call without past_key_values, so each call is independent.
    logits = opt_model(input_ids=torch.as_tensor([full_ids], dtype=torch.long)).logits[0].float()
    return torch.log_softmax(logits, dim=-1)


def test_logprob_token_ids_shape_and_echo(model_facebook_opt_125m: OVConvertedModelSchema):
    model_path = model_facebook_opt_125m.models_path
    id_a, id_b = 100, 200  # valid token ids for opt-125m (vocab 50257)

    cb_pipe = create_ov_cb_pipeline(model_path, pipeline_type=PipelineType.CONTINUOUS_BATCHING)
    h_standalone = cb_pipe.add_request(
        0,
        "The Sun is",
        generation_config=GenerationConfig(max_new_tokens=4, logprob_token_ids=[id_a, id_b]),
    )
    h_topk = cb_pipe.add_request(
        1,
        "The Sun is",
        generation_config=GenerationConfig(
            max_new_tokens=2, do_sample=True, temperature=1.0, top_k=2, logprob_token_ids=[id_a, id_b]
        ),
    )
    h_echo = cb_pipe.add_request(
        2,
        "The Sun is",
        generation_config=GenerationConfig(max_new_tokens=2, echo=True, logprob_token_ids=[id_a, id_b]),
    )
    while cb_pipe.has_non_finished_requests():
        cb_pipe.step()
    out_standalone = h_standalone.read_all()[0]
    out_topk = h_topk.read_all()[0]
    out_echo = h_echo.read_all()[0]

    # Standalone: logprobs defaults to 0, the feature must work on its own. One row per generated position,
    # each row holding (token_id, full-vocab log-probability) for every requested id.
    assert out_standalone.generated_ids
    requested = out_standalone.requested_token_logprobs
    assert requested
    assert len(requested) == len(out_standalone.generated_log_probs)
    for row in requested:
        assert [tid for tid, _ in row] == [id_a, id_b]
        for _, lp in row:
            assert math.isfinite(lp) and lp <= 1e-6  # log-probabilities are <= 0

    # Beyond top-k: requested ids outside the top-k filter must still be returned (bounds are checked against
    # the vocabulary size, not the post-filter candidate count).
    requested = out_topk.requested_token_logprobs
    assert requested
    for row in requested:
        assert [tid for tid, _ in row] == [id_a, id_b]

    # Echo: rows index generated positions only, not the echoed prompt tokens (which are prepended to
    # generated_log_probs). The pipeline encodes plain (non-chat) prompts with special tokens, so the
    # echoed prefix must equal the tokenizer output.
    prompt_ids = model_facebook_opt_125m.hf_tokenizer("The Sun is", add_special_tokens=True)["input_ids"]
    assert out_echo.generated_ids[: len(prompt_ids)] == prompt_ids
    assert len(out_echo.requested_token_logprobs) < len(out_echo.generated_log_probs)

    # Stop-string truncation: removing the stop string from the output truncates the requested
    # logprobs rows in lockstep, so the row count still equals the number of generated tokens.
    # Generate once without a stop string (greedy is deterministic), then re-run with the exact
    # decoded text of one generated token as the stop string. The exact (unstripped) decode matters:
    # the sampler re-encodes the stop string to size its match window, and a stripped fragment
    # re-encodes to a different token sequence that the window never reproduces. The token is taken
    # from position >= 1 so the match cannot fire on the first step (which would empty the output).
    h_nostop = cb_pipe.add_request(
        3,
        "The Sun is",
        generation_config=GenerationConfig(max_new_tokens=8, logprob_token_ids=[id_a, id_b]),
    )
    while cb_pipe.has_non_finished_requests():
        cb_pipe.step()
    out_nostop = h_nostop.read_all()[0]
    hf_tokenizer = model_facebook_opt_125m.hf_tokenizer
    stop_token = next(t for t in out_nostop.generated_ids[1:] if hf_tokenizer.decode([t]).strip())
    stop_string = hf_tokenizer.decode([stop_token])
    h_stop = cb_pipe.add_request(
        4,
        "The Sun is",
        generation_config=GenerationConfig(
            max_new_tokens=8,
            stop_strings={stop_string},
            include_stop_str_in_output=False,
            logprob_token_ids=[id_a, id_b],
        ),
    )
    while cb_pipe.has_non_finished_requests():
        cb_pipe.step()
    out_stop = h_stop.read_all()[0]
    assert out_stop.generated_ids
    assert len(out_stop.requested_token_logprobs) == len(out_stop.generated_ids)
    # The stop string must have truncated the output relative to the no-stop run.
    assert len(out_stop.generated_ids) < len(out_nostop.generated_ids)

    # Streaming via read(): concatenating per-iteration read() results must reproduce the
    # requested_token_logprobs (and generated_ids) returned by read_all(). Two handles run in the
    # same batch (greedy is deterministic), so their token streams are identical.
    h_stream = cb_pipe.add_request(
        5,
        "The Sun is",
        generation_config=GenerationConfig(max_new_tokens=4, logprob_token_ids=[id_a, id_b]),
    )
    h_ref = cb_pipe.add_request(
        6,
        "The Sun is",
        generation_config=GenerationConfig(max_new_tokens=4, logprob_token_ids=[id_a, id_b]),
    )
    streamed_ids = []
    streamed_requested = []
    while cb_pipe.has_non_finished_requests():
        cb_pipe.step()
        for _seq_idx, out in h_stream.read().items():
            streamed_ids.extend(out.generated_ids)
            streamed_requested.extend(out.requested_token_logprobs)
    while h_stream.can_read():
        for _seq_idx, out in h_stream.read().items():
            streamed_ids.extend(out.generated_ids)
            streamed_requested.extend(out.requested_token_logprobs)
    out_ref = h_ref.read_all()[0]
    assert streamed_ids == list(out_ref.generated_ids)
    assert len(streamed_requested) == len(out_ref.requested_token_logprobs)
    for streamed_row, ref_row in zip(streamed_requested, out_ref.requested_token_logprobs):
        assert [tid for tid, _ in streamed_row] == [tid for tid, _ in ref_row]
        for (_tid, lp), (_rid, ref_lp) in zip(streamed_row, ref_row):
            assert abs(lp - ref_lp) < 1e-5


def test_logprob_token_ids_match_reference(model_facebook_opt_125m: OVConvertedModelSchema):
    model_path = model_facebook_opt_125m.models_path
    opt_model = model_facebook_opt_125m.opt_model
    id_a, id_b = 100, 200  # valid token ids for opt-125m (vocab 50257)
    prompt = "The Sun is"
    prompt_ids = model_facebook_opt_125m.hf_tokenizer(prompt, add_special_tokens=True)["input_ids"]
    prefix = len(prompt_ids)

    def compare_requested(rows, full_ids, tol=1e-3):
        ref = _raw_full_vocab_log_softmax(opt_model, full_ids)
        assert len(rows) == len(full_ids) - prefix
        for pos, row in enumerate(rows):
            dist = ref[prefix + pos - 1]
            for token_id, logprob in row:
                assert abs(logprob - dist[token_id].item()) < tol, (
                    f"position {pos}, token {token_id}: requested {logprob} != raw {dist[token_id].item()}"
                )

    cb_pipe = create_ov_cb_pipeline(model_path, pipeline_type=PipelineType.CONTINUOUS_BATCHING)

    # Greedy: every requested score at every generated position equals the raw full-vocab log-softmax.
    h_greedy = cb_pipe.add_request(
        0,
        prompt,
        generation_config=GenerationConfig(max_new_tokens=4, logprob_token_ids=[id_a, id_b]),
    )
    while cb_pipe.has_non_finished_requests():
        cb_pipe.step()
    out_greedy = h_greedy.read_all()[0]
    compare_requested(out_greedy.requested_token_logprobs, prompt_ids + list(out_greedy.generated_ids))

    # Beyond top-k, numerically: an id ranked 3rd at position 0 is outside the top_k=2 filter, yet its
    # raw logprob must still be reported at every position.
    ref_pos0 = _raw_full_vocab_log_softmax(opt_model, prompt_ids + list(out_greedy.generated_ids))[prefix - 1]
    id_out = ref_pos0.topk(3).indices[2].item()
    assert id_out not in (id_a, id_b)
    h_topk_full = cb_pipe.add_request(
        1,
        prompt,
        generation_config=GenerationConfig(
            max_new_tokens=4, do_sample=True, temperature=1.0, top_k=2, logprob_token_ids=[id_a, id_b, id_out]
        ),
    )
    while cb_pipe.has_non_finished_requests():
        cb_pipe.step()
    out_topk_full = h_topk_full.read_all()[0]
    # Position-0 logits depend only on the prompt, so id_out is verifiably outside top-2 there.
    top2 = (
        _raw_full_vocab_log_softmax(opt_model, prompt_ids + list(out_topk_full.generated_ids))[prefix - 1]
        .topk(2)
        .indices
    )
    assert id_out not in set(top2.tolist())
    compare_requested(out_topk_full.requested_token_logprobs, prompt_ids + list(out_topk_full.generated_ids))

    # Multinomial with non-unit temperature: requested logprobs are raw, pre-sampling values, so they
    # match the same reference along the sampled sequence at every position.
    h_temp = cb_pipe.add_request(
        2,
        prompt,
        generation_config=GenerationConfig(
            max_new_tokens=4, do_sample=True, temperature=0.7, logprob_token_ids=[id_a, id_b]
        ),
    )
    while cb_pipe.has_non_finished_requests():
        cb_pipe.step()
    out_temp = h_temp.read_all()[0]
    compare_requested(out_temp.requested_token_logprobs, prompt_ids + list(out_temp.generated_ids))

    # Internal consistency: the requested logprob of the generated token equals the pipeline's own
    # top-1 generated_log_probs at the same position (both read the same raw distribution).
    t0 = out_greedy.generated_ids[0]
    h_num = cb_pipe.add_request(
        3,
        prompt,
        generation_config=GenerationConfig(max_new_tokens=1, logprobs=1, logprob_token_ids=[t0]),
    )
    while cb_pipe.has_non_finished_requests():
        cb_pipe.step()
    out_num = h_num.read_all()[0]
    lp_num = dict(out_num.requested_token_logprobs[0])[t0]
    assert abs(lp_num - out_num.generated_log_probs[0]) < 1e-4
    assert lp_num < -1e-4  # a real (strictly negative) logprob, not a 0.0 placeholder


def test_logprob_token_ids_config_loading():
    id_a, id_b = 100, 200

    # Both the JSON config file and the AnyMap update populate the field.
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump({"max_new_tokens": 4, "logprob_token_ids": [id_a, id_b]}, f)
        json_path = f.name
    assert GenerationConfig(json_path).logprob_token_ids == [id_a, id_b]
    cfg = GenerationConfig()
    cfg.update_generation_config(logprob_token_ids=[id_a, id_b])
    assert cfg.logprob_token_ids == [id_a, id_b]


def test_logprob_token_ids_encoded_results(model_facebook_opt_125m: OVConvertedModelSchema):
    # Identical encoded requests must return identical result contents regardless of backend:
    # the synchronous encoded generate() must expose requested_token_logprobs on the paged-attention
    # (continuous batching) adapter exactly as on the stateful pipeline. Encoded (tensor) inputs
    # are required: a plain string prompt returns a decoded string for a single sequence.
    model_path = model_facebook_opt_125m.models_path
    id_a, id_b = 100, 200
    cfg = GenerationConfig(max_new_tokens=4, logprob_token_ids=[id_a, id_b])
    prompt_ids = model_facebook_opt_125m.hf_tokenizer("The Sun is", add_special_tokens=True)["input_ids"]
    input_ids = ov.Tensor(np.array([prompt_ids], dtype=np.int64))

    stateful = create_ov_pipeline(model_path, pipeline_type=PipelineType.STATEFUL).generate(
        input_ids, generation_config=cfg
    )
    cb = create_ov_pipeline(model_path, pipeline_type=PipelineType.PAGED_ATTENTION).generate(
        input_ids, generation_config=cfg
    )

    assert stateful.requested_token_logprobs  # sanity: the stateful pipeline already fills this
    assert cb.tokens == stateful.tokens
    # The two attention backends round the logits differently, so compare the requested logprobs
    # with a tolerance (the same 1e-3 as the HF reference comparison in this file).
    assert len(cb.requested_token_logprobs) == len(stateful.requested_token_logprobs)
    for cb_seq, sf_seq in zip(cb.requested_token_logprobs, stateful.requested_token_logprobs):
        assert len(cb_seq) == len(sf_seq)
        for cb_row, sf_row in zip(cb_seq, sf_seq):
            assert [tid for tid, _ in cb_row] == [tid for tid, _ in sf_row]
            for (_tid, cb_lp), (_sfid, sf_lp) in zip(cb_row, sf_row):
                assert abs(cb_lp - sf_lp) < 1e-3

    # The raw ContinuousBatchingPipeline batch encoded generate() returns EncodedGenerationResult;
    # the field must be exposed there too, with the same per-position contents.
    raw_cb_results = create_ov_cb_pipeline(model_path, pipeline_type=PipelineType.CONTINUOUS_BATCHING).generate(
        [input_ids], [cfg]
    )
    assert len(raw_cb_results) == 1
    assert raw_cb_results[0].m_generation_ids[0] == stateful.tokens[0]
    # The zipped comparison below passes vacuously on an empty field, so pin the outer lengths first.
    assert raw_cb_results[0].requested_token_logprobs
    assert len(raw_cb_results[0].requested_token_logprobs) == len(stateful.requested_token_logprobs)
    for raw_seq, sf_seq in zip(raw_cb_results[0].requested_token_logprobs, stateful.requested_token_logprobs):
        assert len(raw_seq) == len(sf_seq)
        for raw_row, sf_row in zip(raw_seq, sf_seq):
            assert [tid for tid, _ in raw_row] == [tid for tid, _ in sf_row]
            for (_tid, raw_lp), (_sfid, sf_lp) in zip(raw_row, sf_row):
                assert abs(raw_lp - sf_lp) < 1e-3


def test_logprob_token_ids_rejected(model_facebook_opt_125m: OVConvertedModelSchema):
    model_path = model_facebook_opt_125m.models_path
    id_a, id_b = 100, 200

    # Unsupported mode: beam search + logprob_token_ids must be rejected by validate().
    with pytest.raises(Exception, match="logprob_token_ids"):
        GenerationConfig(max_new_tokens=1, num_beams=2, logprob_token_ids=[id_a, id_b]).validate()

    # Assisted generation (speculative decoding / prompt lookup) is rejected by validate().
    with pytest.raises(Exception, match="logprob_token_ids"):
        GenerationConfig(max_new_tokens=1, num_assistant_tokens=5, logprob_token_ids=[id_a, id_b]).validate()

    # Out-of-range ids are rejected at enqueue time, before they can fail in step() and poison the pipeline.
    cb_pipe = create_ov_cb_pipeline(model_path, pipeline_type=PipelineType.CONTINUOUS_BATCHING)
    with pytest.raises(Exception, match="out of vocabulary range"):
        cb_pipe.add_request(
            0, "The Sun is", generation_config=GenerationConfig(max_new_tokens=1, logprob_token_ids=[10**9])
        )

    # A failed batch must not leave partially enqueued requests behind: in generate([p0, p1]) the
    # first (valid) request is enqueued before the second (out-of-range) config is rejected, so
    # without a rollback the next generate() would fail with "already in running state".
    prompt_ids = model_facebook_opt_125m.hf_tokenizer("The Sun is", add_special_tokens=True)["input_ids"]
    prompt_tensor = ov.Tensor(np.array([prompt_ids], dtype=np.int64))
    with pytest.raises(Exception, match="out of vocabulary range"):
        cb_pipe.generate(
            [prompt_tensor, prompt_tensor],
            [GenerationConfig(max_new_tokens=1), GenerationConfig(max_new_tokens=1, logprob_token_ids=[10**9])],
        )
    follow_up = cb_pipe.generate([prompt_tensor], [GenerationConfig(max_new_tokens=1)])
    assert follow_up and follow_up[0].m_generation_ids

    # A non-CB (stateful) pipeline has no enqueue-time check and reaches the shared sampler directly,
    # so the range check must live in the sampler: an out-of-range id throws a clean error instead of
    # reading the logits buffer out of bounds.
    stateful_pipe = create_ov_pipeline(model_path, pipeline_type=PipelineType.STATEFUL)
    with pytest.raises(Exception, match="out of vocabulary range"):
        stateful_pipe.generate(
            "The Sun is", generation_config=GenerationConfig(max_new_tokens=2, logprob_token_ids=[10**9])
        )

    # A rejected request must not leave stale sampler state behind: a follow-up request on the
    # same stateful pipeline (multinomial sampling, fixed seed) must produce exactly what a fresh
    # pipeline produces. A stale greedy LogitProcessor from the rejected request would skip the
    # temperature transform and diverge.
    follow_up_cfg = GenerationConfig(
        max_new_tokens=8, do_sample=True, temperature=1.7, rng_seed=42, logprob_token_ids=[id_a, id_b]
    )
    prompt_ids = stateful_pipe.get_tokenizer().encode("The Sun is", add_special_tokens=True).input_ids.data[0].tolist()
    input_ids = ov.Tensor(np.array([prompt_ids], dtype=np.int64))
    follow_up = stateful_pipe.generate(input_ids, generation_config=follow_up_cfg)
    fresh_pipe = create_ov_pipeline(model_path, pipeline_type=PipelineType.STATEFUL)
    fresh = fresh_pipe.generate(input_ids, generation_config=follow_up_cfg)
    assert follow_up.tokens[0] and follow_up.tokens[0] == fresh.tokens[0]
    assert follow_up.requested_token_logprobs[0] == fresh.requested_token_logprobs[0]

    # A speculative pipeline rejects logprob_token_ids at add_request: a per-request config does not
    # carry the pipeline's assistant settings, so validate() passes and the rejection must happen at
    # the enqueue point, not in step() where it would fail every running request.
    sd_pipe = ContinuousBatchingPipeline(
        model_path, SchedulerConfig(), "CPU", properties={"draft_model": draft_model(model_path)}
    )
    with pytest.raises(Exception, match="not supported with speculative decoding"):
        sd_pipe.add_request(
            1, "The Sun is", generation_config=GenerationConfig(max_new_tokens=1, logprob_token_ids=[id_a, id_b])
        )

    # The rejection happened before the request was enqueued: nothing is in flight, and a follow-up
    # request still completes normally, proving the pipeline was not poisoned by the rejected request.
    assert not sd_pipe.has_non_finished_requests()
    follow_up = sd_pipe.add_request(
        2, "The Sun is", generation_config=GenerationConfig(max_new_tokens=2, num_assistant_tokens=5)
    )
    while sd_pipe.has_non_finished_requests():
        sd_pipe.step()
    follow_up_outputs = follow_up.read_all()
    assert follow_up_outputs
    assert follow_up_outputs[0].generated_ids

    # A prompt-lookup pipeline also cannot fill requested-token logprobs. The rejection takes a
    # different path than speculative decoding: PromptLookupImpl::add_request requires a
    # prompt-lookup config (is_prompt_lookup()), and the base add_request's validate() then
    # rejects logprob_token_ids combined with the assisting-generation fields it carries.
    pl_pipe = ContinuousBatchingPipeline(model_path, SchedulerConfig(), "CPU", properties={"prompt_lookup": True})
    with pytest.raises(Exception, match="logprob_token_ids"):
        pl_pipe.add_request(
            3,
            "The Sun is",
            generation_config=GenerationConfig(
                max_new_tokens=1, num_assistant_tokens=5, max_ngram_size=3, logprob_token_ids=[id_a, id_b]
            ),
        )
    assert not pl_pipe.has_non_finished_requests()


def test_logprob_token_ids_rejected_batch_speculative_recovers(model_facebook_opt_125m: OVConvertedModelSchema):
    # A batch whose second request is rejected mid-enqueue must roll the whole batch back.
    # SpeculativeDecodingImpl::add_request enqueues the draft request (and registers its handle)
    # before the main pipeline rejects logprob_token_ids, so without a rollback both pipelines
    # keep dirty awaiting queues with restored block tables and stale draft handles, and the
    # next generate() would fail with "already in running state".
    model_path = model_facebook_opt_125m.models_path
    id_a, id_b = 100, 200
    prompt_ids = model_facebook_opt_125m.hf_tokenizer("The Sun is", add_special_tokens=True)["input_ids"]
    prompt_tensor = ov.Tensor(np.array([prompt_ids], dtype=np.int64))

    sd_pipe = ContinuousBatchingPipeline(
        model_path, SchedulerConfig(), "CPU", properties={"draft_model": draft_model(model_path)}
    )
    with pytest.raises(Exception, match="not supported with speculative decoding"):
        sd_pipe.generate(
            [prompt_tensor, prompt_tensor],
            [
                GenerationConfig(max_new_tokens=2),
                GenerationConfig(max_new_tokens=1, logprob_token_ids=[id_a, id_b]),
            ],
        )
    assert not sd_pipe.has_non_finished_requests()

    # The rollback must not poison the pipelines: a follow-up speculative generate completes.
    follow_up = sd_pipe.generate([prompt_tensor], [GenerationConfig(max_new_tokens=2, num_assistant_tokens=5)])
    assert follow_up and follow_up[0].m_generation_ids[0]


def test_logprob_token_ids_rejected_batch_prompt_lookup_recovers(model_facebook_opt_125m: OVConvertedModelSchema):
    # Same rollback on the prompt-lookup path: the second config carries both the prompt-lookup
    # fields and logprob_token_ids, which validate() rejects after the first, valid request of
    # the batch is already enqueued into the pipeline's awaiting queue.
    model_path = model_facebook_opt_125m.models_path
    id_a, id_b = 100, 200
    prompt_ids = model_facebook_opt_125m.hf_tokenizer("The Sun is", add_special_tokens=True)["input_ids"]
    prompt_tensor = ov.Tensor(np.array([prompt_ids], dtype=np.int64))

    pl_pipe = ContinuousBatchingPipeline(model_path, SchedulerConfig(), "CPU", properties={"prompt_lookup": True})
    with pytest.raises(Exception, match="logprob_token_ids"):
        pl_pipe.generate(
            [prompt_tensor, prompt_tensor],
            [
                GenerationConfig(max_new_tokens=2, num_assistant_tokens=5, max_ngram_size=3),
                GenerationConfig(
                    max_new_tokens=1, num_assistant_tokens=5, max_ngram_size=3, logprob_token_ids=[id_a, id_b]
                ),
            ],
        )
    assert not pl_pipe.has_non_finished_requests()

    follow_up = pl_pipe.generate(
        [prompt_tensor], [GenerationConfig(max_new_tokens=2, num_assistant_tokens=5, max_ngram_size=3)]
    )
    assert follow_up and follow_up[0].m_generation_ids[0]


@pytest.mark.transformers_dependent(
    reason="Cases with group beam search fails with optimum-intel 423b423 and transformers>=5.0, CVS-185790"
)
@pytest.mark.parametrize("llm_model", read_models_list(FILE_DIR_NAME / "models" / "lightweight"), indirect=True)
def test_e2e_lightweight_models(llm_model: OVConvertedModelSchema):
    prompts, generation_configs = get_test_dataset()
    generate_and_compare(
        model_schema=llm_model,
        prompts=prompts,
        generation_config=generation_configs,
        pipeline_type=PipelineType.CONTINUOUS_BATCHING,
    )


@pytest.mark.real_models
@pytest.mark.parametrize("llm_model", read_models_list(FILE_DIR_NAME / "models" / "real_models"), indirect=True)
def test_e2e_real_models(llm_model: OVConvertedModelSchema):
    prompts, generation_config = get_test_dataset()
    generate_and_compare(
        model_schema=llm_model,
        prompts=prompts,
        generation_config=generation_config,
        pipeline_type=PipelineType.CONTINUOUS_BATCHING,
    )

#
# Comparison with stateful
# TODO: remove these tests once test_llm_pipeline.py are generalized 
# and parametrized to test both Stateful and PA paths
@pytest.mark.parametrize(
    "generation_config", 
    [
        {"max_new_tokens": 20},
        {"max_new_tokens": 200, "ignore_eos": True},
        {"max_new_tokens": 20, "num_beam_groups": 3, "num_beams": 15, "diversity_penalty": 1.0},
    ]
)
@pytest.mark.parametrize(
    "prompt",
    [
        ['hello', 'Here is the longest nowel ever: '],
        ['Alan Turing was a', 'return 0', '你好！ 你好嗎？'],
        ['table is made', 'table is made [force left pad tokens]'],
    ]
)  # num_beams=15 diverges on the first prompt.
@pytest.mark.skip(reason="CVS-162891: Fix test_continuous_batching_vs_stateful tests after we started to compare cb vs sdpa")
def test_continuous_batching_vs_stateful(model_facebook_opt_125m: OVConvertedModelSchema, prompt, generation_config):
    models_path = model_facebook_opt_125m.models_path
    cb_pipe = create_ov_pipeline(models_path, pipeline_type=PipelineType.PAGED_ATTENTION)
    ov_pipe = create_ov_pipeline(models_path, pipeline_type=PipelineType.STATEFUL)

    generated = cb_pipe.generate(prompt, **generation_config)
    reference = ov_pipe.generate(prompt, **generation_config)

    assert generated.texts == reference.texts
    if 1 != generation_config.get("num_return_sequences", 1):
        # Stateful puts zeroes to generated.scores. Don't compare them.
        for gen, ref in zip(generated.scores, reference.scores):
            assert math.isclose(gen, ref, abs_tol=0.0003)


@pytest.mark.parametrize(
    "prompt", 
    [
        'The Sun is yellow because', 
        'Difference between Jupiter and Mars is that', 
        'table is made of'
    ]
)
def test_cb_streamer_vs_return_vs_stateful(model_facebook_opt_125m: OVConvertedModelSchema, prompt: str):
    models_path = model_facebook_opt_125m.models_path

    ov_pipe = create_ov_pipeline(models_path, pipeline_type=PipelineType.STATEFUL)
    cb_pipe = create_ov_pipeline(models_path, pipeline_type=PipelineType.PAGED_ATTENTION)

    streamed = []
    generated = cb_pipe.generate(prompt, max_new_tokens=20, streamer=lambda subword: streamed.append(subword))
    reference = ov_pipe.generate(prompt, max_new_tokens=20)
    assert generated == "".join(streamed)
    assert "".join(streamed) == reference


@pytest.mark.transformers_lower_v5(
    reason="group beam search fails with optimum-intel 423b423 and transformers>=5.0, CVS-185790"
)
@pytest.mark.parametrize(
    "generation_config_kwargs", 
    [
        {
            "do_sample": False, 
            "num_beam_groups": 3, 
            "num_beams": 15, 
            "num_return_sequences": 1, 
            "max_new_tokens": 10, 
            "diversity_penalty": 1.0, 
            "repetition_penalty": 1.0,
        }
    ]
)
@pytest.mark.parametrize("llm_model", CHAT_MODELS_LIST, indirect=True)
@pytest.mark.parametrize(
    "pipeline_type", 
    [
        PipelineType.PAGED_ATTENTION, 
        PipelineType.PROMPT_LOOKUP_DECODING, 
        PipelineType.SPECULATIVE_DECODING,
    ] 
)
@pytest.mark.parametrize("input_type", [
    GenerationChatInputsType.STRING,
    GenerationChatInputsType.CHAT_HISTORY])
def test_chat_scenario_vs_stateful(
    llm_model: OVConvertedModelSchema, 
    generation_config_kwargs: dict, 
    pipeline_type: PipelineType,
    input_type: GenerationChatInputsType
):
    models_path = llm_model.models_path

    ov_pipe = create_ov_pipeline(models_path, pipeline_type=PipelineType.STATEFUL)
    cb_pipe = create_ov_pipeline(models_path, pipeline_type=pipeline_type)

    generation_config = GenerationConfig(**generation_config_kwargs)
    # assisted generation is not supported for beam search
    if generation_config.is_beam_search() and pipeline_type != PipelineType.PAGED_ATTENTION:
        return

    generation_config = prepare_generation_config_by_pipe_type(
        generation_config=generation_config, 
        pipeline_type=pipeline_type,
    )

    ov_pipe.set_generation_config(generation_config)
    
    if input_type == GenerationChatInputsType.STRING:
        ov_pipe.start_chat()
        cb_pipe.start_chat()
    
        for question in COMMON_QUESTIONS:
            generated = cb_pipe.generate(question, generation_config=generation_config)
            reference = ov_pipe.generate(question)
            assert generated == reference

        # Test that finish_chat() doesn't fail just in case.
        cb_pipe.finish_chat()
    elif input_type == GenerationChatInputsType.CHAT_HISTORY:
        chat_history = ChatHistory()
        for question in COMMON_QUESTIONS:
            chat_history.append({"role": "user", "content": question})
            cb_decoded_results = cb_pipe.generate(chat_history, generation_config=generation_config)
            generated = cb_decoded_results.texts[0]
            stateful_decoded_results = ov_pipe.generate(chat_history)
            reference = stateful_decoded_results.texts[0]
            chat_history.append({"role": "assistant", "content": generated})
            assert generated == reference


@pytest.mark.parametrize("llm_model", CHAT_MODELS_LIST, indirect=True)
@pytest.mark.parametrize(
    "generation_config_kwargs",
    [
        {"do_sample": False, "max_new_tokens": 20},
        {"do_sample": True, "max_new_tokens": 20, "temperature": 0.7},
        {"do_sample": False, "num_beam_groups": 3, "num_beams": 15, "num_return_sequences": 1, "max_new_tokens": 10, "diversity_penalty": 1.0, "repetition_penalty": 1.0},
    ]
)
@pytest.mark.parametrize(
    "pipeline_type", 
    [
        PipelineType.CONTINUOUS_BATCHING, 
        PipelineType.SPECULATIVE_DECODING, 
        PipelineType.PROMPT_LOOKUP_DECODING,
    ]
)
def test_continuous_batching_add_request_health_check(
    llm_model: OVConvertedModelSchema, 
    generation_config_kwargs: dict, 
    pipeline_type: PipelineType
):
    models_path = llm_model.models_path

    cb_pipe = create_ov_cb_pipeline(models_path, pipeline_type=pipeline_type)

    generation_config = GenerationConfig(**generation_config_kwargs)

    if generation_config.is_beam_search() and pipeline_type != PipelineType.CONTINUOUS_BATCHING:
        pytest.skip("Assisted generation does not support beam search")

    generation_config = prepare_generation_config_by_pipe_type(generation_config=generation_config, pipeline_type=pipeline_type)
    handles = []
    for idx, question in enumerate(COMMON_QUESTIONS_SHORT):
        handle = cb_pipe.add_request(idx, question, generation_config=generation_config)
        handles.append(handle)

    while cb_pipe.has_non_finished_requests():
        cb_pipe.step()
        
    for handle in handles:
        outputs = handle.read_all()
        for output in outputs:
            assert output.finish_reason == GenerationFinishReason.STOP or output.finish_reason == GenerationFinishReason.LENGTH

@pytest.mark.parametrize(
    "generation_config_kwargs", 
    [
        {"max_length": 1, "ignore_eos": True}, # max_length smaller than number of prompt tokens, generation should stop right away
    ]
)
@pytest.mark.parametrize("llm_model", CHAT_MODELS_LIST, indirect=True)
@pytest.mark.parametrize("pipeline_type", [PipelineType.CONTINUOUS_BATCHING, PipelineType.SPECULATIVE_DECODING, PipelineType.PROMPT_LOOKUP_DECODING,])
def test_continuous_batching_add_request_fails(
    llm_model: OVConvertedModelSchema, 
    generation_config_kwargs: dict, 
    pipeline_type: PipelineType,
):
    models_path = llm_model.models_path

    cb_pipe = create_ov_cb_pipeline(models_path, pipeline_type=pipeline_type)

    generation_config = GenerationConfig(**generation_config_kwargs)

    if generation_config.is_beam_search() and pipeline_type != PipelineType.CONTINUOUS_BATCHING:
        pytest.skip("Assisted generation does not support beam search")

    generation_config = prepare_generation_config_by_pipe_type(
        generation_config=generation_config, pipeline_type=pipeline_type
    )
    for idx, question in enumerate(COMMON_QUESTIONS_SHORT):
        with pytest.raises(RuntimeError):
            cb_pipe.add_request(idx, question, generation_config=generation_config)

#
# Stress tests to check OOM case
#

# todo: iefode: bug reproducer!!!
@pytest.mark.parametrize(
    "sampling_config", 
    [get_greedy(), get_beam_search(), get_multinomial_all_parameters()],
    ids=["greedy", "beam_search", "multinomial_all_parameters"]
)
def test_post_oom_health(model_facebook_opt_125m: OVConvertedModelSchema, sampling_config):
    generation_config = sampling_config
    generation_config.ignore_eos = True
    generation_config.max_new_tokens = 1000000

    scheduler_config = dict_to_scheduler_config()
    scheduler_config.num_kv_blocks = 10 # Low cache size to trigger OOM quickly

    models_path = model_facebook_opt_125m.models_path

    cb_pipe = create_ov_pipeline(
        models_path,
        pipeline_type=PipelineType.CONTINUOUS_BATCHING,
        device="CPU",
        scheduler_config=scheduler_config,
    )

    # First run should return incomplete response
    output = cb_pipe.generate(["What is OpenVINO?"], [generation_config])
    assert (len(output))
    assert (len(output[0].m_generation_ids))

    # Same for the second run, here we want to make sure the cleanup works and we have free blocks after recent OOM
    output = cb_pipe.generate(["What is OpenVINO?"], [generation_config])
    assert (len(output))
    assert (len(output[0].m_generation_ids))

#
# Pre-emption
#

def get_parallel_sampling_seq_len_300() -> GenerationConfig:
    generation_config = GenerationConfig()
    # TODO: add generation_config.generator and return parameters below
    # generation_config.num_return_sequences = 3
    # generation_config.do_sample = True
    # generation_config.top_k = 10
    # generation_config.top_p = 0.5
    generation_config.max_new_tokens = 300
    return generation_config


def get_beam_search_seq_len_300() -> GenerationConfig:
    generation_config = GenerationConfig()
    generation_config.num_beam_groups = 3
    generation_config.num_beams = 6
    generation_config.diversity_penalty = 1
    generation_config.max_new_tokens = 300
    generation_config.num_return_sequences = generation_config.num_beams
    return generation_config


if is_transformers_version("<", "5.0"):
    # beam search fails with optimum-intel 423b423 and transformers>=5.0
    # restore after fix of CVS-185790
    preemption_params = [
        ({"num_kv_blocks": 34, "dynamic_split_fuse": True, "max_num_batched_tokens": 256, "max_num_seqs": 256}, get_beam_search()),
        ({"num_kv_blocks": 34, "dynamic_split_fuse": False, "max_num_batched_tokens": 256, "max_num_seqs": 256}, get_beam_search()),
        ({"num_kv_blocks": 100, "dynamic_split_fuse": True}, get_beam_search_seq_len_300()),
        ({"num_kv_blocks": 100, "dynamic_split_fuse": False}, get_beam_search_seq_len_300()),
    ]
else:
    preemption_params = [
        (
            {"num_kv_blocks": 2, "dynamic_split_fuse": True, "max_num_batched_tokens": 256, "max_num_seqs": 256},
            get_greedy(),
        ),
        (
            {"num_kv_blocks": 2, "dynamic_split_fuse": False, "max_num_batched_tokens": 256, "max_num_seqs": 256},
            get_greedy(),
        ),
        ({"num_kv_blocks": 10, "dynamic_split_fuse": True}, get_parallel_sampling_seq_len_300()),
        ({"num_kv_blocks": 10, "dynamic_split_fuse": False}, get_parallel_sampling_seq_len_300()),
    ]


@pytest.mark.transformers_dependent
@pytest.mark.parametrize("params", preemption_params)
def test_preemption(model_facebook_opt_125m: OVConvertedModelSchema, params):
    scheduler_params = params[0]
    generation_config = params[1]

    prompts, _ = get_test_dataset()
    generate_and_compare(
        model_schema=model_facebook_opt_125m,
        prompts=prompts,
        pipeline_type=PipelineType.CONTINUOUS_BATCHING,
        scheduler_config=scheduler_params,
        generation_config=generation_config
    )


def get_hybrid_prefix_caching_scheduler_config(num_kv_blocks: int, cache_interval_multiplier: int) -> SchedulerConfig:
    scheduler_config = SchedulerConfig()
    scheduler_config.num_kv_blocks = num_kv_blocks
    scheduler_config.num_linear_attention_blocks = 64
    scheduler_config.cache_interval_multiplier = cache_interval_multiplier
    scheduler_config.enable_prefix_caching = True
    scheduler_config.dynamic_split_fuse = True
    scheduler_config.max_num_batched_tokens = 256
    scheduler_config.max_num_seqs = 16
    return scheduler_config


HYBRID_PREEMPTION_MODELS_LIST = [
    pytest.param(model_id, marks=pytest.mark.skip(reason="CVS-195736: LFM2 conversion fails in CI"))
    if model_id == "optimum-intel-internal-testing/tiny-random-lfm2"
    else model_id
    for model_id in LINEAR_ATTENTION_MODELS_LIST
]


@pytest.mark.transformers_dependent(
    reason="qwen3_next is not supported by optimum-intel 423b423 with transformers>=5.0"
)
@pytest.mark.parametrize("llm_model", HYBRID_PREEMPTION_MODELS_LIST, indirect=True)
def test_hybrid_prefix_caching_preemption_matches_unconstrained_cache(llm_model: OVConvertedModelSchema):
    prompts = ["What is OpenVINO?", "Why is the Sun yellow?", "Tell me something about Canada", "1+1="]
    generation_configs = [GenerationConfig(max_new_tokens=64, ignore_eos=True, do_sample=False)] * len(prompts)

    reference_pipe = ContinuousBatchingPipeline(
        llm_model.models_path, get_hybrid_prefix_caching_scheduler_config(256, 1), "CPU"
    )
    reference = reference_pipe.generate(prompts, generation_configs)

    # A smaller interval gives preempted victims checkpoints to rewind to instead of recomputing from scratch.
    constrained_pipe = ContinuousBatchingPipeline(
        llm_model.models_path, get_hybrid_prefix_caching_scheduler_config(4, 1), "CPU"
    )
    constrained = constrained_pipe.generate(prompts, generation_configs)

    assert constrained_pipe.get_metrics().max_cache_usage >= 99.0, "KV pool was not under pressure"
    for ref, res in zip(reference, constrained):
        assert res.m_generation_ids == ref.m_generation_ids


@pytest.mark.transformers_dependent(
    reason="qwen3_next is not supported by optimum-intel 423b423 with transformers>=5.0"
)
@pytest.mark.parametrize("llm_model", HYBRID_PREEMPTION_MODELS_LIST, indirect=True)
def test_hybrid_prefix_caching_preemption_with_cancellations_does_not_raise(llm_model: OVConvertedModelSchema):
    # Deterministic add_request / step / cancel workload from model_server#4428.
    pipe = ContinuousBatchingPipeline(llm_model.models_path, get_hybrid_prefix_caching_scheduler_config(16, 64), "CPU")
    base_prompt = "Explain the history of distributed systems and consensus algorithms such as Paxos and Raft. "
    prompt_pool = [base_prompt * n for n in (1, 2, 4, 8)]

    rng = random.Random(1000)  # nosec B311 - reproducible test schedule, not security-sensitive
    # Handles must stay alive: dropping one stops its request.
    handles, cancel_at = {}, {}
    next_id = step = 0
    for _ in range(3):
        for _ in range(12):
            config = GenerationConfig(min_new_tokens=32, max_new_tokens=rng.randint(64, 192))
            handles[next_id] = pipe.add_request(next_id, rng.choice(prompt_pool), config)
            if rng.random() < 0.75:
                cancel_at[next_id] = step + rng.randint(5, 60)
            next_id += 1
        while pipe.has_non_finished_requests():
            pipe.step()
            step += 1
            for request_id in [rid for rid, at in cancel_at.items() if step >= at]:
                handles[request_id].cancel()
                del cancel_at[request_id]

    assert pipe.get_metrics().max_cache_usage >= 99.0, "KV pool was not under pressure"


multinomial_params = RandomSamplingTestStruct(
    generation_config=[
        get_multinomial_temperature(),
        get_multinomial_temperature_and_top_p(),
        get_multinomial_temperature_and_top_k(),
    ],
    prompts=[
        "What is OpenVINO?",
        "How are you?",
        "Tell me something about Canada?",
    ],
    ref_texts=get_current_platform_ref_texts({
        "linux": [
            [
                "\n\nOpenVINO is a live platform that allows users to create and manage a new library for open source applications.\n\nOpenVINO is"
            ],
            [
                "  You're getting much better results from doing this, than you are by not doing this.  I have a BH and I was so far"
            ],
            [
                "\nI'm from Canada, and I'm from the US, so I'm not sure.\nI think you mean the Canadian version."
            ],
        ],
        "win32": [
            [
                "\n\nOpenVINO is a live platform that allows users to create and manage a new library of applications on the Virtuoso server, which can"
            ],
            [
                "  You're getting much better results from doing this, than you are by not doing this.  If you are truly trying to do something good,"
            ],
            [
                "\nI'm from Canada, and I'm from the US, so I'm not sure what you're talking about.\nI'm Canadian and I"
            ],
        ],
    }),
)


# todo: Anastasiia Pnevskaya: fix the test because it is hanging according max_new_tokens = std::numeric_limits<std::size_t>::max()
@pytest.mark.parametrize("dynamic_split_fuse", [True, False])
@pytest.mark.skip(
    reason=(
        "Random sampling results are non deterministic due to: discrete_distribution impl depends on platform, "
        "model inference results may depend on CPU. Test passes on CI but fails locally."
    )
)
def test_preemption_with_multinomial(model_facebook_opt_125m: OVConvertedModelSchema, dynamic_split_fuse):
    generation_configs = multinomial_params.generation_config
    for config in generation_configs:
        config.max_new_tokens = 30

    scheduler_config = dict_to_scheduler_config({"num_kv_blocks": 3, "dynamic_split_fuse": dynamic_split_fuse, "max_num_batched_tokens": 256, "max_num_seqs": 256})
    generate_and_compare(
        model_schema=model_facebook_opt_125m,
        pipeline_type=PipelineType.CONTINUOUS_BATCHING,
        prompts=multinomial_params.prompts,
        ref=multinomial_params.ref_texts,
        generation_config=generation_configs,
        scheduler_config=scheduler_config,
    )


multinomial_params_n_seq = RandomSamplingTestStruct(
    generation_config=[
        get_multinomial_temperature(),
        get_multinomial_temperature_and_num_return_sequence(),
        get_multinomial_all_parameters(),
    ],
    prompts=[
        "Artificial intelligence ",
        "What is the current",
        "Tell me something about UAE?",
    ],
    ref_texts=get_current_platform_ref_texts({
        "linux": [
            [
                "\nI've seen this expression used too many times without making sense.\nAs an AI engineer, and as a scientist, we should make everything easier"
            ],
            [
                " position of the Z-shaped groove?\n0.41\nWhat is the current position of the Z-shaped groove?\n0.11\n",
                " status of all of this? I can't stop thinking about it.\nIt's been a while since I've seen it. I found it a",
                " status of your blog? Do you accept feedback?\nYes, I’m happy to accept feedback at this time (I’m a"
            ],
            [
                "\nIt's in the middle of nowhere if you haven’t seen one yet! It might be more convenient there than anywhere else.. maybe take",
                "\nUAE is a country with some great culture that has been living under Islamic oppression for almost 60 years now (including 20 years as part of Arab",
                "\nNope, just wanted to say how awesome and beautiful it was when my brother came back from an adventure trip across Asia - our 2nd year",
                "\nI don't know anything.  I'm not sure what kind this sub wants though... but apparently they are pretty bad at making videos/photos",
            ],
        ],
        "win32": [
            [
                "\nI've had a friend with the capacity to test this in his own words.\nThe big problem with real-world results is the economics of"
            ],
            [
                " position of the patent application number of the present invention?\n\nIn the present invention, the present invention relates to an improved method for manufacturing a semic",
                " status of your town? How many houses do you have?\nThere are about three houses in our town. The closest place to us is about 25",
                " status of all the other passengers?\nWe're the only ones left, so no...\nI don't think they'll really leave.\nThey"
            ],
            [
                "\nI don't have any knowledge on them. We are based out near Dubai so hopefully they will take care of us soon enough :) thanks though :",
                "\nUAE is not one of the richest countries in Asia but definitely among those most corrupt nations because this corruption (and its own endemic practices) still",
                "\nNope, I'm just going through my first semester there right now and it was nice to see some people who were doing well haha - we",
                "\nIt's a country where your parents can never give you anything at all!  It also has an extremely low education system for many years... You",
            ],
        ],
        "darwin": [
            [
                "\nI've had a friend with the capacity to test this in his own words.\nThe big problem with real-world results is the rigidity"
            ],
            [
               " position of the patent application number of the present invention?\n\nIn the present invention, the present invention relates to an improved method for manufacturing a semic",
               " status of your town? How many houses do you have?\nThere are about three houses in our town. The closest place to us is about 25",
               " status of all the other passengers?\nWe're the only ones left, so no...\nI don't think they'll really leave.\nThey"
            ],
            [
                "\nI don't have any knowledge on them. We are based out near Dubai so hopefully they will take care of us soon enough :) thanks though :",
                "\nUAE is not one of the richest countries in Asia but definitely among those most corrupt nations because this corruption (and its own endemic practices) still",
                "\nNope, I'm just going through my first semester there right now and it was nice to see some people who were doing well haha - we",
                "\nIt's a country where your parents can never give you anything at all!  It also has an extremely low education system for many years... You",
            ],
        ],
    }),
)


@pytest.mark.parametrize("dynamic_split_fuse", [True, False])
@pytest.mark.skip(reason="Random sampling results are non deterministic due to: discrete_distribution impl depends on platform, model inference results may depend on CPU. Test passes on CI but fails locally.")
def test_preemption_with_multinomial_n_seq(model_facebook_opt_125m: OVConvertedModelSchema, dynamic_split_fuse):
    # needed kv_blocks - 16 (2 blocks per sequence (30 tokens to generated text + prompt (> 2 tokens)) * (1 + 3 + 4) seq )
    scheduler_config = dict_to_scheduler_config({"num_kv_blocks": 8, "dynamic_split_fuse": dynamic_split_fuse, "max_num_batched_tokens": 256, "max_num_seqs": 256})
    generate_and_compare(
        model_schema=model_facebook_opt_125m,
        pipeline_type=PipelineType.CONTINUOUS_BATCHING,
        prompts=multinomial_params_n_seq.prompts,
        ref=multinomial_params_n_seq.ref_texts,
        generation_config=multinomial_params_n_seq.generation_config,
        scheduler_config=scheduler_config
    )


@pytest.mark.parametrize("num_assistant_tokens", [1, 4])
@pytest.mark.parametrize("enable_prefix_caching", [False, True])
@pytest.mark.parametrize("pipeline_type", [PipelineType.PROMPT_LOOKUP_DECODING, PipelineType.SPECULATIVE_DECODING])
@pytest.mark.parametrize("dynamic_split_fuse", [False, True])
@pytest.mark.parametrize("llm_model", LINEAR_ATTENTION_MODELS_LIST, indirect=True)
def test_hybrid_verifier_cache_contract(
    llm_model, num_assistant_tokens, enable_prefix_caching, pipeline_type, dynamic_split_fuse, monkeypatch, capfd
):
    model_path = llm_model.models_path
    monkeypatch.setenv("OPENVINO_LOG_LEVEL", "5")
    scheduler_config = dict_to_scheduler_config(
        {
            "enable_prefix_caching": enable_prefix_caching,
            "dynamic_split_fuse": dynamic_split_fuse,
            "max_num_batched_tokens": 256,
            "cache_interval_multiplier": 1,
            "cache_size": 1,
            "num_linear_attention_blocks": 12,
        }
    )
    lookup_pipe = create_ov_pipeline(
        Path(model_path),
        pipeline_type=pipeline_type,
        scheduler_config=scheduler_config,
    )
    input_ids = (
        lookup_pipe.get_tokenizer()
        .encode(
            "Repeat this sequence: " + "one two three four. " * 32,
            add_special_tokens=True,
        )
        .input_ids
    )
    lookup_config = GenerationConfig(
        do_sample=False,
        max_new_tokens=16,
        ignore_eos=True,
        apply_chat_template=False,
        num_assistant_tokens=num_assistant_tokens,
        max_ngram_size=3 if pipeline_type == PipelineType.PROMPT_LOOKUP_DECODING else 0,
    )
    scheduler_config.enable_prefix_caching = False
    reference_pipe = create_ov_pipeline(
        Path(model_path),
        pipeline_type=PipelineType.PAGED_ATTENTION,
        scheduler_config=scheduler_config,
    )
    reference_config = GenerationConfig(
        do_sample=False,
        max_new_tokens=16,
        ignore_eos=True,
        apply_chat_template=False,
    )
    reference = reference_pipe.generate(input_ids, reference_config)
    for iteration in range(2):
        capfd.readouterr()
        result = lookup_pipe.generate(input_ids, lookup_config)
        captured = capfd.readouterr()
        if enable_prefix_caching and iteration == 1:
            assert "Hybrid prefix restore:" in captured.out + captured.err
        assert result.tokens == reference.tokens
        assert len(result.tokens[0]) == 16
        if pipeline_type == PipelineType.SPECULATIVE_DECODING:
            assert result.extended_perf_metrics.get_num_draft_tokens() > 0
            assert result.extended_perf_metrics.get_num_accepted_tokens() > 0

    extended_ids = (
        lookup_pipe.get_tokenizer()
        .encode(
            "Repeat this sequence: " + "one two three four. " * 32 + "Now continue with five six seven.",
            add_special_tokens=True,
        )
        .input_ids
    )
    extended_reference = reference_pipe.generate(extended_ids, reference_config)
    capfd.readouterr()
    extended_result = lookup_pipe.generate(extended_ids, lookup_config)
    captured = capfd.readouterr()
    if enable_prefix_caching:
        assert "Hybrid prefix restore:" in captured.out + captured.err
    assert extended_result.tokens == extended_reference.tokens

    streamed_chunks = []

    def cancel_generation(chunk):
        streamed_chunks.append(chunk)
        return StreamingStatus.CANCEL

    lookup_pipe.generate(input_ids, lookup_config, streamer=cancel_generation)
    assert streamed_chunks
    result_after_cancel = lookup_pipe.generate(input_ids, lookup_config)
    assert result_after_cancel.tokens == reference.tokens


@pytest.mark.parametrize("llm_model", LINEAR_ATTENTION_MODELS_LIST, indirect=True)
def test_hybrid_cached_prefix_with_new_input(llm_model: OVConvertedModelSchema):
    model_path = llm_model.models_path
    scheduler_config = dict_to_scheduler_config(
        {
            "enable_prefix_caching": True,
            "dynamic_split_fuse": False,
            "max_num_batched_tokens": 256,
            "cache_interval_multiplier": 1,
            "cache_size": 1,
        }
    )
    cached_pipe = create_ov_pipeline(
        Path(model_path),
        pipeline_type=PipelineType.PAGED_ATTENTION,
        scheduler_config=scheduler_config,
    )
    scheduler_config.enable_prefix_caching = False
    reference_pipe = create_ov_pipeline(
        Path(model_path),
        pipeline_type=PipelineType.PAGED_ATTENTION,
        scheduler_config=scheduler_config,
    )
    prefix_ids = _build_input_ids_with_exact_token_count(cached_pipe.get_tokenizer(), 128)
    producer_config = GenerationConfig(
        do_sample=False,
        max_new_tokens=1,
        ignore_eos=True,
        apply_chat_template=False,
    )
    cached_pipe.generate(prefix_ids, producer_config)
    generation_config = GenerationConfig(
        do_sample=False,
        max_new_tokens=16,
        ignore_eos=True,
        apply_chat_template=False,
    )
    for suffix in (" Explain the result.", " Describe a different example."):
        suffix_ids = cached_pipe.get_tokenizer().encode(suffix, add_special_tokens=False).input_ids
        input_ids = ov.Tensor(np.concatenate((prefix_ids.data, suffix_ids.data), axis=1))
        reference = reference_pipe.generate(input_ids, generation_config)
        result = cached_pipe.generate(input_ids, generation_config)
        assert result.tokens == reference.tokens
        assert len(result.tokens[0]) == 16


def test_dynamic_split_fuse_doesnt_affect_generated_text():
    model_id : str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    pipeline_type = PipelineType.PROMPT_LOOKUP_DECODING
    models_path = download_and_convert_model(model_id).models_path

    scheduler_config_ref = dict_to_scheduler_config({"dynamic_split_fuse": False, "max_num_batched_tokens": sys.maxsize})
    cb_pipe_ref = create_ov_pipeline(models_path, scheduler_config=scheduler_config_ref, pipeline_type=pipeline_type)

    # The smallest budget for a validation window of num_assistant_tokens + 1 = 6 tokens; the prompt still splits.
    scheduler_config_target = dict_to_scheduler_config({"dynamic_split_fuse": True, "max_num_batched_tokens": 6})
    cb_pipe_target = create_ov_pipeline(models_path, scheduler_config=scheduler_config_target, pipeline_type=pipeline_type)

    generation_config = GenerationConfig(do_sample=False, max_new_tokens=20, eos_token_id=cb_pipe_ref.get_tokenizer().get_eos_token_id())

    generation_config = prepare_generation_config_by_pipe_type(generation_config=generation_config, pipeline_type=pipeline_type)
    cb_pipe_ref.set_generation_config(generation_config)
    cb_pipe_target.set_generation_config(generation_config)

    question = "Why is the Sun yellow?"
    reference = cb_pipe_ref.generate(question, generation_config=generation_config)
    generated = cb_pipe_target.generate(question, generation_config=generation_config)
    assert generated == reference


eagle_models_and_input = [
    (
        "Qwen/Qwen3-1.7B",
        "AngelSlim/Qwen3-1.7B_eagle3",
        """Code:
def add(a, b):
    return a + b

Question: Can you please add 2 and 3
A:""",
    )
]

speculative_cases = [
    ("TinyLlama/TinyLlama-1.1B-Chat-v1.0", None, "Why is the Sun yellow?"),
    eagle_models_and_input[0],
]

# u8 stores the KV cache quantized, which selects different attention kernels than f16.
# None leaves the hint unset so the plugin resolves the cache type for the main and KV-update models.
kv_cache_precisions = [ov.Type.f16, ov.Type.u8, None]


def kv_cache_precision_id(kv_cache_precision: ov.Type | None) -> str:
    if kv_cache_precision is None:
        return "kv_cache_precision=unset"
    return f"kv_cache_precision={kv_cache_precision.get_type_name()}"


def get_llm_properties_for_kv_cache_precision(kv_cache_precision: ov.Type | None) -> dict:
    properties = get_default_llm_properties()
    if kv_cache_precision is None:
        properties.pop(hints.kv_cache_precision, None)
        return properties
    return properties | {hints.kv_cache_precision: kv_cache_precision}


@pytest.mark.parametrize(
    "pipeline_type", 
    [
        PipelineType.PAGED_ATTENTION,
        PipelineType.SPECULATIVE_DECODING,
    ]
)
@pytest.mark.parametrize("main_model_id,draft_model_id, prompt", speculative_cases)
@pytest.mark.parametrize("kv_cache_precision", kv_cache_precisions, ids=kv_cache_precision_id)
def test_speculative_decoding_extended_perf_metrics(
    pipeline_type: PipelineType, main_model_id, draft_model_id, prompt, kv_cache_precision
):
    def run_extended_perf_metrics_collection(
        model_id: str,
        generation_config: GenerationConfig,
        prompt: str,
        pipeline_type: PipelineType,
        draft_model_id: str,
    ):
        model_path = download_and_convert_model(model_id).models_path
        draft_model_path = None
        if draft_model_id is not None:
            draft_model_path = download_and_convert_model(draft_model_id).models_path
        ov_pipe = create_ov_pipeline(
            model_path,
            pipeline_type=pipeline_type,
            draft_model_path=draft_model_path,
            ov_config=get_llm_properties_for_kv_cache_precision(kv_cache_precision),
        )
        return ov_pipe.generate([prompt], generation_config).extended_perf_metrics

    import time
    start_time = time.perf_counter()
    generation_config = GenerationConfig(
        do_sample=False, 
        max_new_tokens=20, 
        ignore_eos=True, 
        num_assistant_tokens=5,
    )
    extended_perf_metrics = None
    if draft_model_id is None:
        extended_perf_metrics = run_extended_perf_metrics_collection(
            main_model_id, generation_config, prompt, pipeline_type, draft_model_id
        )
        total_time = (time.perf_counter() - start_time) * 1000

    else:
        if pipeline_type == PipelineType.SPECULATIVE_DECODING:
            generation_config = GenerationConfig(
                do_sample=False, max_new_tokens=20, ignore_eos=True, num_assistant_tokens=5
            )
            extended_perf_metrics = run_extended_perf_metrics_collection(
                main_model_id, generation_config, prompt, pipeline_type, draft_model_id
            )
            total_time = (time.perf_counter() - start_time) * 1000

    if pipeline_type == PipelineType.SPECULATIVE_DECODING:
        assert not extended_perf_metrics is None
        assert not extended_perf_metrics.main_model_metrics is None
        assert not extended_perf_metrics.draft_model_metrics is None

        assert extended_perf_metrics.get_num_accepted_tokens() > 0
        num_draft_tokens = extended_perf_metrics.get_num_draft_tokens()
        assert num_draft_tokens > 0
        assert extended_perf_metrics.get_num_accepted_tokens() <= num_draft_tokens
        assert (
            extended_perf_metrics.get_num_rejected_tokens()
            == num_draft_tokens - extended_perf_metrics.get_num_accepted_tokens()
        )
        assert 0 <= extended_perf_metrics.get_draft_acceptance_rate() <= 1

        num_draft_processed_tokens = extended_perf_metrics.get_num_draft_processed_tokens()
        assert num_draft_processed_tokens == extended_perf_metrics.draft_model_metrics.get_num_generated_tokens()
        assert num_draft_processed_tokens > 0
        assert math.isclose(
            extended_perf_metrics.get_draft_processed_to_candidate_ratio(),
            num_draft_processed_tokens / num_draft_tokens,
            rel_tol=1e-6,
        )
        duration_ratio = extended_perf_metrics.get_draft_to_main_inference_duration_ratio()
        assert math.isfinite(duration_ratio) and duration_ratio >= 0

        num_generated_tokens_main = extended_perf_metrics.main_model_metrics.get_num_generated_tokens()
        assert num_generated_tokens_main > 0 and num_generated_tokens_main <= generation_config.max_new_tokens

        # max num_generated_tokens for draft model will be reached if it will generate num_assistant_tokens at each step
        # plus fist token, which was generated by main model
        num_generated_tokens_draft = extended_perf_metrics.draft_model_metrics.get_num_generated_tokens()
        assert num_generated_tokens_draft > 0 and num_generated_tokens_draft < ((generation_config.max_new_tokens - 1) * generation_config.num_assistant_tokens + 1)

        total_iteration_number_main = len(extended_perf_metrics.main_model_metrics.raw_metrics.m_durations)
        assert total_iteration_number_main > 0 and total_iteration_number_main <= generation_config.max_new_tokens

        total_iteration_number_draft = len(extended_perf_metrics.draft_model_metrics.raw_metrics.m_durations)
        assert total_iteration_number_draft > 0 and total_iteration_number_draft < ((generation_config.max_new_tokens - 1) * generation_config.num_assistant_tokens + 1)

        for model_metrics in [
            extended_perf_metrics.main_model_metrics, 
            extended_perf_metrics.draft_model_metrics,
        ]:
            mean_ttst, std_ttst = model_metrics.get_ttst()
            assert (mean_ttst, std_ttst) == (model_metrics.get_ttst().mean, model_metrics.get_ttst().std)
            assert mean_ttst > 0 and mean_ttst < model_metrics.get_ttft().mean
            assert std_ttst == 0

            mean_latency, std_latency = model_metrics.get_latency()
            assert (mean_latency, std_latency) == (model_metrics.get_latency().mean, model_metrics.get_latency().std)
            assert mean_latency > 0 and mean_latency < 1000.0

            mean_gen_duration, std_gen_duration = model_metrics.get_generate_duration()
            assert (mean_gen_duration, std_gen_duration) == (model_metrics.get_generate_duration().mean, model_metrics.get_generate_duration().std)
            assert mean_gen_duration > 0 and mean_gen_duration < total_time
            assert std_gen_duration == 0
    else:
        assert extended_perf_metrics is None


devices = [("CPU", "CPU")]


@pytest.mark.parametrize("main_model,draft_model,prompt", eagle_models_and_input)
@pytest.mark.parametrize("main_device,draft_device", devices)
@pytest.mark.parametrize("kv_cache_precision", kv_cache_precisions, ids=kv_cache_precision_id)
def test_eagle3_sd_string_inputs(main_model, main_device, draft_model, draft_device, prompt, kv_cache_precision):
    # Download and convert model:
    main_model_schema = download_and_convert_model(main_model)
    main_opt_model = main_model_schema.opt_model
    main_hf_tokenizer = main_model_schema.hf_tokenizer
    main_model_path = main_model_schema.models_path

    draft_model_path = download_and_convert_model(draft_model).models_path

    # Create OpenVINO GenAI pipeline:

    ov_pipe = create_ov_pipeline(
        main_model_path,
        pipeline_type=PipelineType.SPECULATIVE_DECODING,
        draft_model_path=draft_model_path,
        ov_config=get_llm_properties_for_kv_cache_precision(kv_cache_precision),
    )

    # Run reference HF model:
    ov_generation_config = GenerationConfig(max_new_tokens=20)
    ref_gen_results = run_hugging_face(main_opt_model, main_hf_tokenizer, [prompt], ov_generation_config)

    # Run OpenVINO GenAI pipeline:
    ov_decoded_results = ov_pipe.generate([prompt], ov_generation_config)
    ov_gen_results = convert_decoded_results_to_generation_result(ov_decoded_results, 1, 1, False)

    del ov_pipe

    # Compare results:
    compare_generation_results([prompt], ref_gen_results, ov_gen_results, ov_generation_config)


def compare_results_for_dynamic_split_fuse_config(main_model_id, draft_model_id, prompts, max_num_batched_tokens=5):
    main_model_path = download_and_convert_model(main_model_id).models_path
    draft_model_path = download_and_convert_model(draft_model_id).models_path

    scheduler_config_ref = dict_to_scheduler_config(
        {"dynamic_split_fuse": False, "max_num_batched_tokens": sys.maxsize}
    )
    ov_pipe_ref = create_ov_pipeline(
        main_model_path,
        pipeline_type=PipelineType.SPECULATIVE_DECODING,
        draft_model_path=draft_model_path,
        scheduler_config=scheduler_config_ref,
    )

    scheduler_config_target = dict_to_scheduler_config(
        {"dynamic_split_fuse": True, "max_num_batched_tokens": max_num_batched_tokens}
    )
    ov_pipe_target = create_ov_pipeline(
        main_model_path,
        pipeline_type=PipelineType.SPECULATIVE_DECODING,
        draft_model_path=draft_model_path,
        scheduler_config=scheduler_config_target,
    )

    generation_config = GenerationConfig(max_new_tokens=20, num_assistant_tokens=4)
    result_ref = ov_pipe_ref.generate(prompts, generation_config)
    result_gen = ov_pipe_target.generate(prompts, generation_config)

    assert len(result_gen.texts) == len(result_ref.texts)
    for ref_text, gen_text in zip(result_ref.texts, result_gen.texts):
        assert gen_text == ref_text

    extended_perf_metrics_gen = result_gen.extended_perf_metrics
    total_iteration_number_main = len(extended_perf_metrics_gen.main_model_metrics.raw_metrics.m_durations)
    num_generated_tokens_main = extended_perf_metrics_gen.main_model_metrics.get_num_generated_tokens()
    assert total_iteration_number_main > 0 and total_iteration_number_main < num_generated_tokens_main


dynamic_split_fuse_prompt_cases = [
    (["Why is the Sun yellow?"], 5),
    (["Why is the Sun yellow?", "What's OpenVINO?", "Tell me something about Canada.", "Why is the grass green?"], 20),
]


@pytest.fixture(scope="module")
def qwen35_mtp_model_path() -> Path:
    model_id = "Qwen/Qwen3.5-0.8B"
    model_path = get_ov_cache_converted_models_dir() / f"{sanitize_model_id(model_id)}_image-text-to-text"
    manager = AtomicDownloadManager(model_path)
    manager.execute(
        lambda temp_path: export_with_optimum_cli(
            model_id,
            "image-text-to-text",
            temp_path,
            trust_remote_code=False,
        )
    )
    return model_path


def test_qwen35_mtp_matches_main_only(qwen35_mtp_model_path: Path):
    main_only_pipe = create_ov_cb_pipeline(
        qwen35_mtp_model_path,
        pipeline_type=PipelineType.CONTINUOUS_BATCHING,
    )
    generation_config = GenerationConfig(do_sample=False, max_new_tokens=20, num_assistant_tokens=3)
    prompt = "OpenVINO is"

    main_only_result = main_only_pipe.generate([prompt], [generation_config])
    main_only_texts = main_only_result[0].m_generation_ids
    del main_only_result
    del main_only_pipe
    gc.collect()

    mtp_pipe = create_ov_cb_pipeline(
        qwen35_mtp_model_path,
        pipeline_type=PipelineType.SPECULATIVE_DECODING,
    )
    mtp_result = mtp_pipe.generate([prompt], [generation_config])

    assert mtp_result[0].m_generation_ids == main_only_texts


# After preemption, pending tokens must be replayed before MTP can enter its atomic verification window.
# Currently step() raises instead, failing the batch rather than replaying and continuing generation.
@pytest.mark.skip(reason="Hybrid MTP verification rejects preempted requests with pending tokens to replay, CVS-198275")
def test_qwen35_mtp_preemption_replays_before_verification(qwen35_mtp_model_path: Path):
    scheduler = get_hybrid_prefix_caching_scheduler_config(64, 64)
    draft_scheduler = SchedulerConfig()
    draft_scheduler.num_kv_blocks = 128
    draft_scheduler.enable_prefix_caching = True
    pipe = ContinuousBatchingPipeline(
        qwen35_mtp_model_path,
        scheduler,
        "CPU",
        {"draft_model": draft_model(qwen35_mtp_model_path, "CPU", scheduler_config=draft_scheduler)},
    )

    prompt_pool = [
        "Explain in detail the history of distributed systems and consensus algorithms, covering "
        "Paxos, Raft, and Byzantine fault tolerance. " * count
        for count in (2, 4, 6, 8, 10)
    ]
    rng = random.Random(1000)  # nosec B311 - reproducible test schedule, not security-sensitive
    handles, prompts, configs, cancel_at = {}, {}, {}, {}
    cancelled_ids = set()
    for request_id in range(12):
        prompts[request_id] = rng.choice(prompt_pool)
        configs[request_id] = GenerationConfig(
            min_new_tokens=100, max_new_tokens=rng.randint(200, 600), num_assistant_tokens=4
        )
        handles[request_id] = pipe.add_request(request_id, prompts[request_id], configs[request_id])
        if rng.random() < 0.75:
            cancel_at[request_id] = rng.randint(5, 60)

    for step in range(1000):
        if not pipe.has_non_finished_requests():
            break
        pipe.step()
        for request_id, cancel_step in list(cancel_at.items()):
            if step + 1 >= cancel_step:
                handles[request_id].cancel()
                cancelled_ids.add(request_id)
                del cancel_at[request_id]
    else:
        pytest.fail("MTP requests did not finish within 1000 steps")

    assert pipe.get_metrics().max_cache_usage >= 99.0, "Cache was not under pressure"
    surviving_ids = [request_id for request_id in handles if request_id not in cancelled_ids]
    assert surviving_ids
    assert all(handles[request_id].get_status() == GenerationStatus.FINISHED for request_id in surviving_ids)
    survivor_id = surviving_ids[0]
    output_ids = handles[survivor_id].read_all()[0].generated_ids

    reference_scheduler = get_hybrid_prefix_caching_scheduler_config(256, 64)
    reference = ContinuousBatchingPipeline(qwen35_mtp_model_path, reference_scheduler, "CPU")
    reference_handle = reference.add_request(survivor_id, prompts[survivor_id], configs[survivor_id])
    while reference.has_non_finished_requests():
        reference.step()
    assert output_ids == reference_handle.read_all()[0].generated_ids


def test_qwen35_mtp_extended_perf_metrics(qwen35_mtp_model_path: Path):
    mtp_pipe = create_ov_cb_pipeline(
        qwen35_mtp_model_path,
        pipeline_type=PipelineType.SPECULATIVE_DECODING,
    )
    generation_config = GenerationConfig(
        do_sample=False,
        max_new_tokens=20,
        ignore_eos=True,
        num_assistant_tokens=3,
    )

    def generate_and_collect_metrics():
        result = mtp_pipe.generate(["OpenVINO is"], [generation_config])[0]
        metrics = result.extended_perf_metrics

        assert metrics is not None
        assert metrics.draft_model_metrics is not None
        num_draft_generated = metrics.draft_model_metrics.get_num_generated_tokens()
        num_draft_tokens = metrics.get_num_draft_tokens()
        num_accepted = metrics.get_num_accepted_tokens()
        assert num_draft_generated > 0
        assert num_draft_generated <= generation_config.max_new_tokens * generation_config.num_assistant_tokens
        assert num_draft_tokens > 0
        assert 0 < num_accepted <= num_draft_tokens

    generate_and_collect_metrics()
    generate_and_collect_metrics()


def test_qwen35_mtp_sampled_streaming(qwen35_mtp_model_path: Path):
    mtp_pipe = create_ov_cb_pipeline(
        qwen35_mtp_model_path,
        pipeline_type=PipelineType.SPECULATIVE_DECODING,
    )
    generation_config = GenerationConfig(
        do_sample=True,
        temperature=0.8,
        top_k=20,
        top_p=0.95,
        rng_seed=5,
        max_new_tokens=32,
        ignore_eos=True,
        num_assistant_tokens=3,
    )
    streamed = []

    def streamer(subword):
        streamed.append(subword)
        return StreamingStatus.RUNNING

    result = mtp_pipe.generate(["OpenVINO is"], [generation_config], streamer)[0]

    assert result.m_generation_ids[0]
    assert "".join(streamed) == result.m_generation_ids[0]
    metrics = result.extended_perf_metrics
    assert len(metrics.main_model_metrics.raw_metrics.m_durations) > 1
    assert metrics.get_num_draft_tokens() > 0
    assert metrics.get_num_accepted_tokens() <= metrics.get_num_draft_tokens()


def test_qwen35_mtp_sampling_rejects_prefix_caching(qwen35_mtp_model_path: Path):
    mtp_pipe = create_ov_cb_pipeline(
        qwen35_mtp_model_path,
        pipeline_type=PipelineType.SPECULATIVE_DECODING,
        scheduler_config=dict_to_scheduler_config({"enable_prefix_caching": True}),
    )
    generation_config = GenerationConfig(do_sample=True, max_new_tokens=8, num_assistant_tokens=3)

    with pytest.raises(RuntimeError, match="set enable_prefix_caching to false"):
        mtp_pipe.generate(["OpenVINO is"], [generation_config])


@pytest.mark.parametrize(
    "prompts,max_num_batched_tokens",
    dynamic_split_fuse_prompt_cases,
    ids=["single_prompt", "multi_prompts"],
)
def test_dynamic_split_fuse_for_speculative_decoding(prompts, max_num_batched_tokens):
    compare_results_for_dynamic_split_fuse_config(
        "HuggingFaceTB/SmolLM2-360M",
        "HuggingFaceTB/SmolLM2-135M",
        prompts,
        max_num_batched_tokens,
    )


@pytest.mark.parametrize(
    "prompts,max_num_batched_tokens",
    dynamic_split_fuse_prompt_cases,
    ids=["single_prompt", "multi_prompts"],
)
def test_dynamic_split_fuse_for_eagle3(prompts, max_num_batched_tokens):
    compare_results_for_dynamic_split_fuse_config(
        "Qwen/Qwen3-1.7B",
        "AngelSlim/Qwen3-1.7B_eagle3",
        prompts,
        max_num_batched_tokens,
    )


EAGLE3_FIXED_PROMPT_BASE = (
    "During speculative decoding, the draft path proposes several tokens and the main path validates them in order. "
    "Prefix caching reduces recomputation by reusing KV blocks that correspond to the unchanged prompt prefix. "
    "A robust scheduler tracks block ownership, eviction pressure, and per-request progress across decoding steps. "
    "When accepted-token streaks are long, throughput improves because fewer full-model validations are required. "
    "If a mismatch appears, the pipeline rolls back to the last verified state and resumes from the main model output. "
    "Stable request alignment is important so that hidden-state transitions and cache indices remain consistent. "
    "Latency can vary with block size, batching policy, and how aggressively the system reuses"
)


@pytest.fixture(scope="module")
def eagle3_model_paths() -> tuple[Path, Path]:
    main_model_path = download_and_convert_model("Qwen/Qwen3-1.7B").models_path
    draft_model_path = download_and_convert_model("AngelSlim/Qwen3-1.7B_eagle3").models_path
    return main_model_path, draft_model_path


def test_eagle3_cb_generate_zero_assistant_tokens_matches_main_only(eagle3_model_paths: tuple[Path, Path]):
    main_model_path, draft_model_path = eagle3_model_paths

    scheduler_config = dict_to_scheduler_config({"dynamic_split_fuse": False, "max_num_batched_tokens": sys.maxsize})
    sd_cb_pipe = create_ov_cb_pipeline(
        main_model_path,
        pipeline_type=PipelineType.SPECULATIVE_DECODING,
        draft_model_path=draft_model_path,
        scheduler_config=scheduler_config,
    )
    main_only_cb_pipe = create_ov_cb_pipeline(
        main_model_path,
        pipeline_type=PipelineType.CONTINUOUS_BATCHING,
        scheduler_config=scheduler_config,
    )

    prompt = "Explain why sunsets often appear orange."
    sd_config = GenerationConfig(do_sample=False, max_new_tokens=20, num_assistant_tokens=0)
    main_only_config = GenerationConfig(do_sample=False, max_new_tokens=20)

    sd_result = sd_cb_pipe.generate([prompt], [sd_config])
    main_only_result = main_only_cb_pipe.generate([prompt], [main_only_config])

    assert len(sd_result) == 1
    assert len(main_only_result) == 1
    assert len(sd_result[0].m_generation_ids) == 1
    assert len(main_only_result[0].m_generation_ids) == 1
    assert len(sd_result[0].m_generation_ids[0]) > 0
    assert sd_result[0].m_generation_ids[0] == main_only_result[0].m_generation_ids[0]


def test_eagle3_llm_generate_zero_assistant_tokens_matches_main_only(eagle3_model_paths: tuple[Path, Path]):
    main_model_path, draft_model_path = eagle3_model_paths

    scheduler_config = dict_to_scheduler_config({"dynamic_split_fuse": False, "max_num_batched_tokens": sys.maxsize})
    sd_pipe = create_ov_pipeline(
        main_model_path,
        pipeline_type=PipelineType.SPECULATIVE_DECODING,
        device="CPU",
        draft_model_path=draft_model_path,
        scheduler_config=scheduler_config,
    )
    main_only_pipe = create_ov_pipeline(
        main_model_path,
        pipeline_type=PipelineType.PAGED_ATTENTION,
        device="CPU",
        scheduler_config=scheduler_config,
    )

    prompt = "Explain why sunsets often appear orange."
    sd_config = GenerationConfig(do_sample=False, max_new_tokens=20, num_assistant_tokens=0)
    main_only_config = GenerationConfig(do_sample=False, max_new_tokens=20)

    sd_result = sd_pipe.generate([prompt], sd_config)
    main_only_result = main_only_pipe.generate([prompt], main_only_config)

    assert len(sd_result.texts) == 1
    assert len(main_only_result.texts) == 1
    assert len(sd_result.texts[0]) > 0
    assert sd_result.texts[0] == main_only_result.texts[0]


def test_eagle3_sampled_streaming(eagle3_model_paths: tuple[Path, Path]):
    main_model_path, draft_model_path = eagle3_model_paths
    sd_cb_pipe = create_ov_cb_pipeline(
        main_model_path,
        pipeline_type=PipelineType.SPECULATIVE_DECODING,
        draft_model_path=draft_model_path,
    )
    generation_config = GenerationConfig(
        do_sample=True,
        temperature=0.8,
        top_k=20,
        top_p=0.95,
        rng_seed=5,
        max_new_tokens=32,
        ignore_eos=True,
        num_assistant_tokens=3,
    )
    streamed = []

    def streamer(subword):
        streamed.append(subword)
        return StreamingStatus.RUNNING

    result = sd_cb_pipe.generate(["Explain why sunsets often appear orange."], [generation_config], streamer)[0]

    assert result.m_generation_ids[0]
    assert "".join(streamed) == result.m_generation_ids[0]
    metrics = result.extended_perf_metrics
    assert len(metrics.main_model_metrics.raw_metrics.m_durations) > 1
    # A draft whose hidden states fall out of step with the target would have almost none accepted.
    assert 0 < metrics.get_num_accepted_tokens() <= metrics.get_num_draft_tokens()


@pytest.mark.parametrize(
    "config_kwargs, use_streamer",
    [
        pytest.param({"do_sample": True, "num_return_sequences": 2}, True, id="sampled_streaming"),
        pytest.param({"do_sample": True, "num_return_sequences": 2}, False, id="sampled"),
        pytest.param({"num_beams": 2}, False, id="beam_search"),
    ],
)
def test_eagle3_rejects_several_sequences_per_request(
    eagle3_model_paths: tuple[Path, Path], config_kwargs: dict, use_streamer: bool
):
    main_model_path, draft_model_path = eagle3_model_paths
    sd_cb_pipe = create_ov_cb_pipeline(
        main_model_path,
        pipeline_type=PipelineType.SPECULATIVE_DECODING,
        draft_model_path=draft_model_path,
    )
    # num_assistant_tokens=0 turns drafting off, so GenerationConfig::validate() allows several sequences.
    generation_config = GenerationConfig(max_new_tokens=8, num_assistant_tokens=0, **config_kwargs)
    prompt = "Explain why sunsets often appear orange."
    streamer = (lambda subword: StreamingStatus.RUNNING) if use_streamer else None

    with pytest.raises(RuntimeError, match="one sequence per request"):
        sd_cb_pipe.generate([prompt], [generation_config], streamer)
    with pytest.raises(RuntimeError, match="one sequence per request"):
        sd_cb_pipe.add_request(0, prompt, generation_config=generation_config)


def test_eagle3_cb_add_request_mixed_batch_zero_assistant_tokens_matches_main_only(
    eagle3_model_paths: tuple[Path, Path],
):
    main_model_path, draft_model_path = eagle3_model_paths

    scheduler_config = dict_to_scheduler_config({"dynamic_split_fuse": False, "max_num_batched_tokens": sys.maxsize})
    sd_cb_pipe = create_ov_cb_pipeline(
        main_model_path,
        pipeline_type=PipelineType.SPECULATIVE_DECODING,
        draft_model_path=draft_model_path,
        scheduler_config=scheduler_config,
    )
    main_only_cb_pipe = create_ov_cb_pipeline(
        main_model_path,
        pipeline_type=PipelineType.CONTINUOUS_BATCHING,
        scheduler_config=scheduler_config,
    )

    main_only_prompt = "Write one sentence about OpenVINO."
    speculative_prompt = "Write one sentence about the Moon."
    zero_assistant_config = GenerationConfig(do_sample=False, max_new_tokens=20, num_assistant_tokens=0)
    speculative_config = GenerationConfig(do_sample=False, max_new_tokens=20, num_assistant_tokens=4)

    handle_main_only = sd_cb_pipe.add_request(0, main_only_prompt, generation_config=zero_assistant_config)
    handle_speculative = sd_cb_pipe.add_request(1, speculative_prompt, generation_config=speculative_config)
    while sd_cb_pipe.has_non_finished_requests():
        sd_cb_pipe.step()

    sd_main_only_outputs = handle_main_only.read_all()
    sd_speculative_outputs = handle_speculative.read_all()

    baseline_handle = main_only_cb_pipe.add_request(
        2, main_only_prompt, generation_config=GenerationConfig(do_sample=False, max_new_tokens=20)
    )
    while main_only_cb_pipe.has_non_finished_requests():
        main_only_cb_pipe.step()
    baseline_outputs = baseline_handle.read_all()

    assert len(sd_main_only_outputs) == 1
    assert len(sd_speculative_outputs) == 1
    assert len(baseline_outputs) == 1
    assert len(sd_main_only_outputs[0].generated_ids) > 0
    assert len(sd_speculative_outputs[0].generated_ids) > 0
    assert sd_main_only_outputs[0].generated_ids == baseline_outputs[0].generated_ids


def _build_input_ids_with_exact_token_count(ov_tokenizer, target_tokens: int) -> ov.Tensor:
    if target_tokens not in (127, 128, 129):
        raise ValueError(f"Unsupported target_tokens={target_tokens}. Supported values are 129, 128, 127.")

    fixed_prompt = EAGLE3_FIXED_PROMPT_BASE
    encoded = ov_tokenizer.encode(fixed_prompt, add_special_tokens=False).input_ids.data[0].tolist()

    while len(encoded) < target_tokens:
        encoded.extend(ov_tokenizer.encode(" " + fixed_prompt, add_special_tokens=False).input_ids.data[0].tolist())

    return ov.Tensor(np.array([encoded[:target_tokens]], dtype=np.int64))


@pytest.mark.parametrize("target_prompt_tokens", [127, 128, 129])
def test_eagle3_prefix_caching_no_crash(target_prompt_tokens: int, eagle3_model_paths: tuple[Path, Path]):
    main_model_path, draft_model_path = eagle3_model_paths

    scheduler_config = dict_to_scheduler_config(
        {"enable_prefix_caching": True, "dynamic_split_fuse": False, "max_num_batched_tokens": sys.maxsize}
    )
    ov_pipe = create_ov_pipeline(
        main_model_path,
        pipeline_type=PipelineType.SPECULATIVE_DECODING,
        draft_model_path=draft_model_path,
        scheduler_config=scheduler_config,
    )

    ov_tokenizer = ov_pipe.get_tokenizer()
    input_ids = _build_input_ids_with_exact_token_count(ov_tokenizer, target_prompt_tokens)

    pipeline_generation_config = GenerationConfig(max_new_tokens=20, num_assistant_tokens=4, apply_chat_template=False)
    first_results = ov_pipe.generate(input_ids, pipeline_generation_config)
    try:
        second_results = ov_pipe.generate(input_ids, pipeline_generation_config)
    except RuntimeError as exc:
        pytest.fail(
            "Second Eagle3 generate with prefix cache reuse must not raise RuntimeError. "
            f"prompt_tokens={target_prompt_tokens}, error={exc}"
        )

    assert len(first_results.tokens) == 1
    assert len(second_results.tokens) == 1
    assert len(first_results.tokens[0]) > 0
    assert len(second_results.tokens[0]) > 0


@pytest.mark.parametrize("target_prompt_tokens", [127, 128, 129])
def test_eagle3_prefix_caching_add_request_no_crash(target_prompt_tokens: int, eagle3_model_paths: tuple[Path, Path]):
    main_model_path, draft_model_path = eagle3_model_paths

    scheduler_config = dict_to_scheduler_config(
        {"enable_prefix_caching": True, "dynamic_split_fuse": False, "max_num_batched_tokens": sys.maxsize}
    )
    cb_pipe = create_ov_cb_pipeline(
        main_model_path,
        pipeline_type=PipelineType.SPECULATIVE_DECODING,
        draft_model_path=draft_model_path,
        scheduler_config=scheduler_config,
    )

    ov_tokenizer = cb_pipe.get_tokenizer()
    input_ids = _build_input_ids_with_exact_token_count(ov_tokenizer, target_prompt_tokens)

    generation_config = GenerationConfig(max_new_tokens=20, num_assistant_tokens=4, apply_chat_template=False)

    first_handle = cb_pipe.add_request(0, input_ids, generation_config=generation_config)
    while cb_pipe.has_non_finished_requests():
        cb_pipe.step()
    first_outputs = first_handle.read_all()

    try:
        second_handle = cb_pipe.add_request(1, input_ids, generation_config=generation_config)
        while cb_pipe.has_non_finished_requests():
            cb_pipe.step()
        second_outputs = second_handle.read_all()
    except RuntimeError as exc:
        pytest.fail(
            "Second Eagle3 add_request with prefix cache reuse must not raise RuntimeError. "
            f"prompt_tokens={target_prompt_tokens}, error={exc}"
        )

    assert len(first_outputs) == 1
    assert len(second_outputs) == 1
    assert len(first_outputs[0].generated_ids) > 0
    assert len(second_outputs[0].generated_ids) > 0


@pytest.mark.parametrize("main_model,draft_model,prompt", eagle_models_and_input)
@pytest.mark.parametrize("main_device,draft_device", devices)
@pytest.mark.parametrize("branching_factor,tree_depth", [(4, 2), (8, 4), (6, 3), (1, 0), (1, 4)])
@pytest.mark.parametrize("kv_cache_precision", kv_cache_precisions, ids=kv_cache_precision_id)
def test_eagle3_tree_decode(
    main_model, main_device, draft_model, draft_device, prompt, branching_factor, tree_depth, kv_cache_precision
):
    """Test EAGLE3 with tree-based speculative decoding using different tree configurations."""
    # Download and convert model
    main_model_schema = download_and_convert_model(main_model)
    main_opt_model = main_model_schema.opt_model
    main_hf_tokenizer = main_model_schema.hf_tokenizer
    main_model_path = main_model_schema.models_path
    draft_model_path = download_and_convert_model(draft_model).models_path

    # Create pipeline
    ov_pipe = create_ov_pipeline(
        main_model_path,
        pipeline_type=PipelineType.SPECULATIVE_DECODING,
        draft_model_path=draft_model_path,
        ov_config=get_llm_properties_for_kv_cache_precision(kv_cache_precision),
    )

    # Test with tree-based configuration
    num_assistant_tokens = max(tree_depth, 10)  # Ensure num_assistant_tokens >= tree_depth
    tree_gen_config = GenerationConfig(
        max_new_tokens=10,
        num_assistant_tokens=num_assistant_tokens,
        branching_factor=branching_factor,
        tree_depth=tree_depth,
    )

    # Run with tree configuration
    tree_result = ov_pipe.generate([prompt], tree_gen_config)
    tree_perf_metrics = tree_result.extended_perf_metrics

    # Verify tree mode is working
    assert tree_perf_metrics is not None
    assert tree_perf_metrics.main_model_metrics is not None
    assert tree_perf_metrics.draft_model_metrics is not None
    assert tree_perf_metrics.get_num_accepted_tokens() > 0

    # Run reference HF model for correctness check
    ref_gen_config = GenerationConfig(max_new_tokens=10)
    ref_gen_results = run_hugging_face(main_opt_model, main_hf_tokenizer, [prompt], ref_gen_config)
    tree_gen_results = convert_decoded_results_to_generation_result(tree_result, 1, 1, False)

    # Compare with reference (should produce same output with greedy decoding)
    compare_generation_results([prompt], ref_gen_results, tree_gen_results, ref_gen_config)

    del ov_pipe


@pytest.mark.parametrize("main_model,draft_model,prompt", eagle_models_and_input)
@pytest.mark.parametrize("main_device,draft_device", devices)
def test_eagle3_tree_vs_sequential(main_model, main_device, draft_model, draft_device, prompt):
    """Compare EAGLE3 tree decode vs sequential decode performance and correctness."""
    main_model_path = download_and_convert_model(main_model).models_path
    draft_model_path = download_and_convert_model(draft_model).models_path

    # Create pipeline
    ov_pipe = create_ov_pipeline(
        main_model_path, pipeline_type=PipelineType.SPECULATIVE_DECODING, draft_model_path=draft_model_path
    )

    # Sequential configuration (tree_depth=0 or branching_factor=1)
    seq_config = GenerationConfig(
        max_new_tokens=10, num_assistant_tokens=4, branching_factor=1, tree_depth=0, do_sample=False
    )
    seq_result = ov_pipe.generate([prompt], seq_config)

    # Tree configuration
    tree_config = GenerationConfig(
        max_new_tokens=10, num_assistant_tokens=8, branching_factor=4, tree_depth=2, do_sample=False
    )
    tree_result = ov_pipe.generate([prompt], tree_config)
    # Both should produce the same output with greedy decoding
    assert seq_result.texts[0] == tree_result.texts[0], "Tree and sequential decode should produce same output"

    # Tree mode should generally have higher acceptance rate
    seq_accepted = seq_result.extended_perf_metrics.get_num_accepted_tokens()
    tree_accepted = tree_result.extended_perf_metrics.get_num_accepted_tokens()

    # Both should have accepted at least some tokens
    assert seq_accepted > 0
    assert tree_accepted > 0

    del ov_pipe


def test_eagle3_counts_the_tree_window_that_ends_a_request():
    # The second token of the target stops each request, so the tree the target validates after the first token ends
    # the request.
    target_path = download_and_convert_model("optimum-intel-internal-testing/tiny-random-qwen3-layer10").models_path
    draft_path = download_and_convert_model("optimum-intel-internal-testing/tiny-random-qwen3-eagle3").models_path
    tokenizer = Tokenizer(target_path)
    prompts = ["Why is the Sun yellow?", "What's OpenVINO?", "Tell me something about Canada."]
    input_ids = [tokenizer.encode(prompt).input_ids for prompt in prompts]
    properties = {hints.inference_precision: ov.Type.f32, hints.kv_cache_precision: ov.Type.f32}
    main_only = ContinuousBatchingPipeline(target_path, SchedulerConfig(), "CPU", properties)
    reference = [
        result.m_generation_ids[0]
        for result in main_only.generate(input_ids, [GenerationConfig(max_new_tokens=2)] * len(input_ids))
    ]
    configs = []
    for tokens in reference:
        config = GenerationConfig(max_new_tokens=20, num_assistant_tokens=6, branching_factor=2, tree_depth=3)
        config.stop_token_ids = {tokens[1]}
        configs.append(config)
    pipe = ContinuousBatchingPipeline(
        target_path,
        SchedulerConfig(),
        "CPU",
        {**properties, "draft_model": draft_model(draft_path, "CPU", **properties)},
    )

    results = pipe.generate(input_ids, configs)

    assert [result.m_generation_ids[0] for result in results] == reference
    metrics = results[0].extended_perf_metrics
    assert metrics.get_num_draft_tokens() == len(input_ids) * 6
    assert metrics.get_num_accepted_tokens() <= metrics.get_num_draft_tokens()


def test_speculative_decoding_counts_candidates_a_stop_string_removes():
    # The target drafts for itself, so it accepts every candidate. A stop string in the first window removes the
    # accepted candidates after it from the output, and its own tokens unless they are included; they count all the same.
    target_path = download_and_convert_model("optimum-intel-internal-testing/tiny-random-qwen3").models_path
    properties = {hints.inference_precision: ov.Type.f32, hints.kv_cache_precision: ov.Type.f32}
    pipe = ContinuousBatchingPipeline(
        target_path,
        SchedulerConfig(),
        "CPU",
        {**properties, "draft_model": draft_model(target_path, "CPU", **properties)},
    )
    tokenizer = pipe.get_tokenizer()
    input_ids = tokenizer.encode("What's OpenVINO?").input_ids
    config = GenerationConfig(do_sample=False, max_new_tokens=30, ignore_eos=True, num_assistant_tokens=5)
    generated_ids = pipe.generate([input_ids], [config])[0].m_generation_ids[0]
    # the target generates the first token from the prompt, and the first window drafts the next ones
    stop_string = tokenizer.decode(generated_ids[1:3])
    assert stop_string.strip()

    def counts(include_stop_str_in_output):
        config.stop_strings = {stop_string}
        config.include_stop_str_in_output = include_stop_str_in_output
        metrics = pipe.generate([input_ids], [config])[0].extended_perf_metrics
        return metrics.get_num_draft_tokens(), metrics.get_num_accepted_tokens()

    num_drafted, num_accepted = counts(False)
    assert num_accepted == num_drafted
    assert counts(True) == (num_drafted, num_accepted)


@pytest.fixture(scope="module")
def cb_model(request: pytest.FixtureRequest) -> OVConvertedModelSchema:
    return download_and_convert_model(request.param)


@pytest.mark.parametrize("cb_model", ["katuni4ka/tiny-random-phi3"], indirect=True)
def test_continuous_batching_add_extension(
    cb_model: OVConvertedModelSchema,
    tmp_path: Path,
) -> None:
    myadd_model_path = get_extension_model(cb_model.models_path, tmp_path, "MyAdd")
    assert_ir_contains_op_type(myadd_model_path, "MyAdd")

    generation_config = GenerationConfig(max_new_tokens=20)
    scheduler_config = SchedulerConfig()
    prompt = "Generate json of a person"

    # The custom op "MyAdd" is provided by a compiled extension library and is intended to behave like OpenVINO "Add".
    properties_path = {"extensions": [str(get_extension_lib_path())]}
    pipe_extension_path = ContinuousBatchingPipeline(
        myadd_model_path, scheduler_config, "CPU", properties=properties_path
    )
    result_extension_path = pipe_extension_path.generate([prompt], [generation_config])

    # The Python custom op "CustomAdd" is intended to behave like OpenVINO "Add", but it exercises Python ov.Op registration and callback-based evaluation.
    customadd_model_path = get_extension_model(cb_model.models_path, tmp_path, "CustomAdd")
    assert_ir_contains_op_type(customadd_model_path, "CustomAdd")
    CustomAdd.evaluate_calls = 0
    properties_obj = {"extensions": [ov.OpExtension(CustomAdd)]}
    pipe_extension_obj = ContinuousBatchingPipeline(
        customadd_model_path, scheduler_config, "CPU", properties=properties_obj
    )
    result_extension_obj = pipe_extension_obj.generate([prompt], [generation_config])
    assert CustomAdd.evaluate_calls > 0, "Python custom op 'CustomAdd' was not called"

    # Reference result with the original model and without custom extensions.
    pipe_ref = ContinuousBatchingPipeline(cb_model.models_path, scheduler_config, "CPU")
    result_ref = pipe_ref.generate([prompt], [generation_config])

    assert result_extension_path[0].m_generation_ids[0].strip() == result_ref[0].m_generation_ids[0].strip(), (
        "Result should be the same for model with extension 'MyAdd' and reference model."
    )
    assert result_extension_obj[0].m_generation_ids[0].strip() == result_ref[0].m_generation_ids[0].strip(), (
        "Result should be the same for model with extension 'CustomAdd' and reference model."
    )


def _run_cb_requests(pipe: ContinuousBatchingPipeline, prompt: str, configs: list) -> list[list[int]]:
    """Submit requests via add_request/step and return generated token IDs for each."""
    handles = [pipe.add_request(idx, prompt, generation_config=cfg) for idx, cfg in enumerate(configs)]
    while pipe.has_non_finished_requests():
        pipe.step()
    return [handle.read_all()[0].generated_ids for handle in handles]


def test_cb_same_seed_produces_identical_output(model_facebook_opt_125m: OVConvertedModelSchema):
    """Two requests with the same rng_seed must produce identical token sequences."""
    pipe = ContinuousBatchingPipeline(model_facebook_opt_125m.models_path, SchedulerConfig(), "CPU")
    config = GenerationConfig(do_sample=True, temperature=1.5, max_new_tokens=20, rng_seed=42)
    prompt = "Tell me an interesting fact about space."

    tokens_a, tokens_b = _run_cb_requests(pipe, prompt, [config, config])

    assert tokens_a == tokens_b, (
        f"Requests with the same rng_seed=42 must produce identical output.\nGot:\n  a: {tokens_a}\n  b: {tokens_b}"
    )


def test_cb_different_seed_produces_different_output(model_facebook_opt_125m: OVConvertedModelSchema):
    """Requests with different rng_seeds must diverge for at least one trial."""
    rng_seeds = [42, 123, 777, 2024]
    configs = [
        GenerationConfig(do_sample=True, temperature=2.0, max_new_tokens=30, rng_seed=seed) for seed in rng_seeds
    ]
    prompt = "Tell me an interesting fact about space."

    pipe = ContinuousBatchingPipeline(model_facebook_opt_125m.models_path, SchedulerConfig(), "CPU")
    token_seqs = _run_cb_requests(pipe, prompt, configs)

    assert len(set(map(tuple, token_seqs))) > 1, (
        f"Requests with different rng_seeds {rng_seeds} must produce at least one distinct output, "
        f"but all produced identical token sequences: {token_seqs[0]}"
    )


def test_cb_add_request_accepts_empty_lora_config(model_facebook_opt_125m: OVConvertedModelSchema):
    """add_request() must allow an explicit empty LoRA config."""
    import openvino_genai as ov_genai

    pipe = ContinuousBatchingPipeline(model_facebook_opt_125m.models_path, SchedulerConfig(), "CPU")

    modes = [
        ov_genai.AdapterConfig.Mode.MODE_AUTO,
        ov_genai.AdapterConfig.Mode.MODE_DYNAMIC,
        ov_genai.AdapterConfig.Mode.MODE_STATIC_RANK,
    ]
    for request_id, mode in enumerate(modes):
        config = GenerationConfig()
        config.max_new_tokens = 10
        config.adapters = ov_genai.AdapterConfig(mode=mode)

        pipe.add_request(request_id, "test prompt", generation_config=config)


@pytest.mark.parametrize("mode_name", ["MODE_AUTO", "MODE_DYNAMIC", "MODE_STATIC_RANK"])
def test_cb_add_request_rejects_non_empty_unsupported_lora_mode(
    model_tinyllama_1_1b_chat: OVConvertedModelSchema, tinyllama_lora_adapter: Path, mode_name: str
):
    """add_request() must reject unsupported modes when LoRA adapters are present."""
    import openvino_genai as ov_genai

    pipe = ContinuousBatchingPipeline(model_tinyllama_1_1b_chat.models_path, SchedulerConfig(), "CPU")

    config = GenerationConfig()
    config.max_new_tokens = 10
    config.adapters = ov_genai.AdapterConfig(
        ov_genai.Adapter(tinyllama_lora_adapter), mode=getattr(ov_genai.AdapterConfig.Mode, mode_name)
    )

    with pytest.raises(
        RuntimeError, match="MODE_DYNAMIC, MODE_AUTO, and MODE_STATIC_RANK LoRA adapters are not supported"
    ):
        pipe.add_request(0, "test prompt", generation_config=config)


@pytest.mark.parametrize("mode_name", ["MODE_AUTO", "MODE_DYNAMIC", "MODE_STATIC_RANK"])
def test_cb_add_request_rejects_non_empty_unsupported_pipeline_lora_mode(
    model_tinyllama_1_1b_chat: OVConvertedModelSchema, tinyllama_lora_adapter: Path, mode_name: str
):
    """add_request() must reject unsupported pipeline modes when LoRA adapters are present."""
    import openvino_genai as ov_genai

    adapter_config = ov_genai.AdapterConfig(
        ov_genai.Adapter(tinyllama_lora_adapter), mode=getattr(ov_genai.AdapterConfig.Mode, mode_name)
    )
    pipe = ContinuousBatchingPipeline(
        model_tinyllama_1_1b_chat.models_path,
        SchedulerConfig(),
        "CPU",
        properties={"adapters": adapter_config},
    )

    config = GenerationConfig()
    config.max_new_tokens = 10

    with pytest.raises(
        RuntimeError, match="MODE_DYNAMIC, MODE_AUTO, and MODE_STATIC_RANK LoRA adapters are not supported"
    ):
        pipe.add_request(0, "test prompt", generation_config=config)


@pytest.mark.parametrize("mode_name", ["MODE_AUTO", "MODE_DYNAMIC", "MODE_STATIC_RANK"])
@pytest.mark.parametrize("backend", ["continuous_batching", "prompt_lookup", "speculative_decoding"])
def test_cb_generate_allows_unsupported_add_request_lora_mode(
    model_tinyllama_1_1b_chat: OVConvertedModelSchema, tinyllama_lora_adapter: Path, mode_name: str, backend: str
):
    """generate() applies the adapters itself, so the add_request() mode restriction must not affect any backend."""
    import openvino_genai as ov_genai

    adapter_config = ov_genai.AdapterConfig(
        ov_genai.Adapter(tinyllama_lora_adapter), mode=getattr(ov_genai.AdapterConfig.Mode, mode_name)
    )

    properties = {"adapters": adapter_config}
    config = GenerationConfig()
    config.max_new_tokens = 5
    if backend == "prompt_lookup":
        properties["prompt_lookup"] = True
        config.max_ngram_size = 3
        config.num_assistant_tokens = 3
    elif backend == "speculative_decoding":
        properties["draft_model"] = draft_model(model_tinyllama_1_1b_chat.models_path)
        config.num_assistant_tokens = 3

    pipe = ContinuousBatchingPipeline(
        model_tinyllama_1_1b_chat.models_path, SchedulerConfig(), "CPU", properties=properties
    )

    results = pipe.generate(["test prompt"], [config])

    assert len(results[0].m_generation_ids[0]) > 0


@pytest.mark.parametrize(
    "backend, rejection",
    [
        ("continuous_batching", "max_length"),
        ("prompt_lookup", "max_length"),
        ("prompt_lookup", "validation_window"),
        ("speculative_decoding", "max_length"),
        ("speculative_decoding", "validation_window"),
    ],
)
def test_cb_generate_discards_its_requests_when_one_is_rejected(
    model_facebook_opt_125m: OVConvertedModelSchema, backend: str, rejection: str
):
    """A request that add_request() rejects must not leave the requests generate() added before it queued."""
    models_path = model_facebook_opt_125m.models_path
    properties = {}
    if backend == "prompt_lookup":
        properties["prompt_lookup"] = True
    elif backend == "speculative_decoding":
        properties["draft_model"] = draft_model(models_path)

    def make_config(num_assistant_tokens: int = 3) -> GenerationConfig:
        config = GenerationConfig()
        config.max_new_tokens = 5
        if backend != "continuous_batching":
            config.num_assistant_tokens = num_assistant_tokens
        if backend == "prompt_lookup":
            config.max_ngram_size = 3
        return config

    scheduler_config = SchedulerConfig()
    if rejection == "max_length":
        rejected = make_config()
        rejected.max_length = 1
        error = "'max_length' must be greater than the number of prompt tokens"
    else:
        # windows of 1 + 3 tokens fit the budget, windows of 1 + 4 tokens do not
        scheduler_config.max_num_batched_tokens = 4
        rejected = make_config(num_assistant_tokens=4)
        error = "is too small to ever schedule the speculative validation windows"
    pipe = ContinuousBatchingPipeline(models_path, scheduler_config, "CPU", properties=properties)

    with pytest.raises(RuntimeError, match=error):
        pipe.generate(["test prompt", "test prompt"], [make_config(), rejected])

    results = pipe.generate(["test prompt"], [make_config()])

    assert len(results[0].m_generation_ids[0]) > 0


def test_cb_perf_metrics_available_after_concurrent_read(model_facebook_opt_125m: OVConvertedModelSchema):
    """Metrics must be committed before the final token push so the reader never hits the assertion."""
    models_path = model_facebook_opt_125m.models_path
    cb_pipe = ContinuousBatchingPipeline(models_path, SchedulerConfig(), "CPU")
    config = GenerationConfig(max_new_tokens=10)

    for i in range(50):
        handle = cb_pipe.add_request(i, "1+1=", generation_config=config)
        errors = []

        def make_reader(h, errs):
            def reader():
                try:
                    h.read_all()
                    # no sleep: immediate call is the exact race window the fix closes
                    metrics = h.get_perf_metrics()
                    assert metrics.get_num_generated_tokens() > 0
                except Exception as e:
                    errs.append(e)

            return reader

        t = threading.Thread(target=make_reader(handle, errors))
        t.start()
        while cb_pipe.has_non_finished_requests():
            cb_pipe.step()
        t.join(timeout=10)
        assert not t.is_alive(), f"Iteration {i}: reader thread did not finish within timeout"
        assert not errors, f"Iteration {i}: get_perf_metrics() raised: {errors[0]}"


@pytest.mark.parametrize(
    "generation_config_factory",
    [
        get_greedy,
        get_beam_search,
        get_multinomial_temperature,
    ],
)
def test_cb_perf_metrics_valid_per_sampling_mode(
    model_facebook_opt_125m: OVConvertedModelSchema,
    generation_config_factory,
):
    """get_perf_metrics() must return valid data for every sampling mode after generation."""
    models_path = model_facebook_opt_125m.models_path
    cb_pipe = ContinuousBatchingPipeline(models_path, SchedulerConfig(), "CPU")
    config = generation_config_factory()
    config.max_new_tokens = 10
    handle = cb_pipe.add_request(0, "What is OpenVINO?", generation_config=config)
    while cb_pipe.has_non_finished_requests():
        cb_pipe.step()
    handle.read_all()
    metrics = handle.get_perf_metrics()
    assert metrics.get_num_generated_tokens() > 0
    assert metrics.get_num_input_tokens() > 0


def test_cb_perf_metrics_available_for_echo_only(model_facebook_opt_125m: OVConvertedModelSchema):
    """Echo-only requests (max_new_tokens=0) use a separate notify path; metrics must still be set."""
    models_path = model_facebook_opt_125m.models_path
    cb_pipe = ContinuousBatchingPipeline(models_path, SchedulerConfig(), "CPU")
    config = GenerationConfig(max_new_tokens=0, echo=True)
    handle = cb_pipe.add_request(0, "What is OpenVINO?", generation_config=config)
    while cb_pipe.has_non_finished_requests():
        cb_pipe.step()
    outputs = handle.read_all()
    metrics = handle.get_perf_metrics()
    assert metrics.get_num_input_tokens() > 0
    assert len(outputs) > 0
    assert len(outputs[0].generated_ids) == metrics.get_num_input_tokens(), (
        "Echo-only output must contain the whole prompt; got an empty/partial range instead"
    )

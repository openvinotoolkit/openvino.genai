# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
import gc
import threading
import time
import utils.patch_pyav_for_servercore as patch_pyav_for_servercore

patch_pyav_for_servercore.install_av_stub_module_for_windows()

# ruff: noqa: E402
import numpy as np
import openvino_genai as ov_genai
import pytest

from test_asr_pipeline import (
    PipelineType,
    QWEN3_ASR_SPLIT_EXPORT_ASR_PARAMS,
    get_model_pipeline_pair_params,
    make_deterministic_audio,
    pipelines_fixture,  # noqa: F401 -- pytest fixture, requested by name.
    sample_from_dataset,  # noqa: F401 -- pytest fixture, requested by name.
)
from utils.asr_utils.fun_asr import FUN_ASR_MODEL_ID
from utils.asr_utils.qwen3_asr import QWEN3_ASR_MODEL_ID, QWEN3_ASR_SPLIT_EXPORT_SUFFIX
from utils.asr_utils.sensevoice import SENSEVOICE_SMALL_TINY_MODEL_ID
from utils.constants import get_ov_cache_converted_models_dir

# Every model/backend entry that implements streaming. The shared streaming tests parametrize over these lists, so
# each entry's id and marks select its streaming tests the same way as its other tests under CI's `-k <model-id>` and
# `-m <marker>` filters. A model that implements streaming adds its entries to the lists that apply to it.
STREAMING_ASR_PARAMS = [*QWEN3_ASR_SPLIT_EXPORT_ASR_PARAMS]
# Entries that implement re-decode streaming (the ASRStreamingConfig window_*/warmup_pass_num/context_* fields apply).
STREAMING_REDECODE_ASR_PARAMS = [*QWEN3_ASR_SPLIT_EXPORT_ASR_PARAMS]
# Entries whose backend keeps ASRPipelineImplBase::max_streaming_sessions()'s default of 1 (SDPA/VLM; PA is unbounded).
STREAMING_SINGLE_SLOT_PARAMS = QWEN3_ASR_SPLIT_EXPORT_ASR_PARAMS[1:]
# ASRGenerationConfig kwargs the shared streaming tests need per model.
STREAMING_GENERATION_KWARGS = {QWEN3_ASR_MODEL_ID: {"language": "English"}}


def make_streaming_generation_config(model_id, max_new_tokens, auto_detect_language=False):
    kwargs = {} if auto_detect_language else STREAMING_GENERATION_KWARGS[model_id]
    return ov_genai.ASRGenerationConfig(**kwargs, max_new_tokens=max_new_tokens)


# Qwen3-ASR implements streaming (see test_asr_streaming_session_transcribes below); every other backend
# inherits ASRPipelineImplBase::create_streaming_session_impl()'s throwing default. This test fails if one of
# these backends overrides the hook without actually wiring up a working streaming session.
@pytest.mark.parametrize(
    "pipelines_fixture",
    get_model_pipeline_pair_params(
        [
            ("openai/whisper-tiny", PipelineType.ASR),
            ("distil-whisper/distil-small.en", PipelineType.ASR),
            (FUN_ASR_MODEL_ID, PipelineType.ASR),
            (SENSEVOICE_SMALL_TINY_MODEL_ID, PipelineType.ASR),
        ]
    ),
    indirect=True,
)
def test_asr_streaming_session_not_supported(pipelines_fixture):
    _, genai_pipe, _, _ = pipelines_fixture
    with pytest.raises(RuntimeError, match="Streaming is not supported for this ASR model type"):
        ov_genai.ASRStreamingSession(genai_pipe)


@pytest.mark.parametrize(
    "pipelines_fixture",
    STREAMING_ASR_PARAMS,
    indirect=True,
)
@pytest.mark.parametrize("sample_from_dataset", [{"sample_id": 0}], indirect=True)
def test_asr_streaming_session_transcribes(pipelines_fixture, sample_from_dataset):
    # The tiny test models have random weights, so neither their offline nor their streamed output is real speech --
    # this only checks the streaming plumbing (push/read/end, committed text accumulates, a final result is
    # delivered), not transcription quality. Semantic correctness belongs to who_what_benchmark, not here.
    _, genai_pipe, model_id, _ = pipelines_fixture
    audio = sample_from_dataset

    streaming_config = ov_genai.ASRStreamingConfig()
    streaming_config.chunk_size_sec = 1.0
    generation_config = make_streaming_generation_config(model_id, max_new_tokens=64)
    session = ov_genai.ASRStreamingSession(genai_pipe, streaming_config, generation_config)

    # try/finally (rather than relying on normal scope exit) guarantees the session's slot is released even if
    # an assertion below fails -- otherwise pytest's traceback keeps `session` referenced, leaking the slot into
    # whatever test runs next against this same (fixture-cached) pipeline.
    try:
        block_size = 8000  # 0.5s at 16 kHz
        results = []
        for start in range(0, len(audio), block_size):
            session.push(audio[start : start + block_size].tolist())
            results.extend(drain_reads(session))
        session.end()
        results.extend(drain_reads(session))
    finally:
        del session

    saw_final = any(result.is_final for result in results)
    committed_text = results[-1].committed_text if results else ""
    assert saw_final, "Session never delivered a final (is_final=True) result."
    assert committed_text.strip(), "Streaming session produced no committed text."


@pytest.mark.parametrize(
    "pipelines_fixture",
    STREAMING_SINGLE_SLOT_PARAMS,
    indirect=True,
)
@pytest.mark.parametrize("sample_from_dataset", [{"sample_id": 0}], indirect=True)
def test_asr_streaming_session_single_slot(pipelines_fixture, sample_from_dataset):
    # These backends keep ASRPipelineImplBase::max_streaming_sessions()'s default of 1. The slot is reserved by the
    # first read() that actually runs a decode pass, so constructing two sessions up front is fine; it's the second
    # session's first decode-needing read() that must throw while the first session still holds the slot, and the
    # slot frees again as soon as the first session's last decode pass completes.
    _, genai_pipe, model_id, _ = pipelines_fixture
    audio = sample_from_dataset

    streaming_config = ov_genai.ASRStreamingConfig()
    streaming_config.chunk_size_sec = 1.0
    generation_config = make_streaming_generation_config(model_id, max_new_tokens=32)
    first_session = ov_genai.ASRStreamingSession(genai_pipe, streaming_config, generation_config)
    second_session = ov_genai.ASRStreamingSession(genai_pipe, streaming_config, generation_config)

    block_size = 16000  # 1.0s at 16 kHz, matching chunk_size_sec so one push() makes a decode pass due.
    first_session.push(audio[:block_size].tolist())
    result = first_session.read()  # Runs a decode pass, reserving the only slot for first_session.
    assert result is not None

    second_session.push(audio[:block_size].tolist())
    with pytest.raises(RuntimeError, match="concurrent streaming session"):
        second_session.read()  # first_session still holds the only slot.

    first_session.end()
    assert any(result.is_final for result in drain_reads(first_session)), (
        "Session never delivered a final (is_final=True) result."
    )

    # The slot was released right after that last decode pass completed, so this succeeds even though
    # first_session hasn't been destroyed (or even dropped) yet.
    result = second_session.read()
    assert result is not None


@pytest.mark.parametrize(
    "pipelines_fixture",
    STREAMING_REDECODE_ASR_PARAMS,
    indirect=True,
)
@pytest.mark.parametrize(
    "config_fields, error_pattern",
    [
        pytest.param({"chunk_size_sec": 0.0}, "chunk_size_sec", id="zero_chunk_size"),
        pytest.param(
            {"window_max_chunk_num": 2, "window_rollback_chunk_num": 2},
            "window_max_chunk_num .* greater than window_rollback_chunk_num",
            id="window_not_above_rollback",
        ),
        pytest.param(
            {"window_max_chunk_num": 3, "window_rollback_chunk_num": 1, "warmup_pass_num": 3},
            "window_max_chunk_num .* greater than warmup_pass_num",
            id="window_not_above_warmup",
        ),
        pytest.param(
            {"window_max_chunk_num": 3, "window_rollback_chunk_num": 2, "warmup_pass_num": 2},
            None,
            id="window_just_above_rollback_and_warmup",
        ),
        pytest.param(
            {"window_max_chunk_num": 0, "window_rollback_chunk_num": 5, "warmup_pass_num": 10},
            None,
            id="unbounded_window",
        ),
        pytest.param(
            {"window_max_chunk_num": 4, "window_rollback_chunk_num": 0},
            "window_rollback_chunk_num must be at least 1",
            id="bounded_window_zero_rollback",
        ),
        pytest.param(
            {"window_max_chunk_num": 0, "window_rollback_chunk_num": 0},
            None,
            id="unbounded_window_zero_rollback",
        ),
    ],
)
def test_asr_streaming_redecode_config_validation(pipelines_fixture, config_fields, error_pattern):
    _, genai_pipe, _, _ = pipelines_fixture
    streaming_config = ov_genai.ASRStreamingConfig()
    for name, value in config_fields.items():
        setattr(streaming_config, name, value)

    if error_pattern is None:
        session = ov_genai.ASRStreamingSession(genai_pipe, streaming_config)
        del session
    else:
        with pytest.raises(RuntimeError, match=error_pattern):
            ov_genai.ASRStreamingSession(genai_pipe, streaming_config)


def test_asr_streaming_config_defaults_and_setters():
    config = ov_genai.ASRStreamingConfig()
    assert config.chunk_size_sec == 2.0
    assert config.window_max_chunk_num == 8
    assert config.window_rollback_chunk_num == 3
    assert config.warmup_pass_num == 1
    assert config.context_rollback_token_num == 5

    config.chunk_size_sec = 0.5
    config.window_max_chunk_num = 4
    config.window_rollback_chunk_num = 1
    config.warmup_pass_num = 0
    config.context_rollback_token_num = 3
    assert (config.chunk_size_sec, config.window_max_chunk_num, config.window_rollback_chunk_num) == (0.5, 4, 1)
    assert (config.warmup_pass_num, config.context_rollback_token_num) == (0, 3)

    kw_config = ov_genai.ASRStreamingConfig(chunk_size_sec=1.0, warmup_pass_num=2)
    assert kw_config.chunk_size_sec == 1.0
    assert kw_config.warmup_pass_num == 2
    assert kw_config.window_max_chunk_num == 8
    assert "ASRStreamingConfig(" in repr(kw_config)
    assert "warmup_pass_num=2" in repr(kw_config)

    with pytest.raises(TypeError):
        ov_genai.ASRStreamingConfig(1.0)


STREAMING_CHUNK_SAMPLES = 8000  # chunk_size_sec = 0.5 at 16 kHz.


def make_redecode_streaming_config(**fields):
    config = ov_genai.ASRStreamingConfig()
    config.chunk_size_sec = 0.5
    for name, value in fields.items():
        setattr(config, name, value)
    return config


MAX_RESULTS_PER_DRAIN = 200  # Far above what any test here needs; only a runaway loop reaches it.


def drain_reads(session, max_results=MAX_RESULTS_PER_DRAIN):
    """Calls read() until it returns None and returns the results.

    A read() that returns a result without consuming audio would loop forever. The bound turns that into a failure.
    """
    results = []
    while (result := session.read()) is not None:
        results.append(result)
        assert len(results) <= max_results, f"read() returned more than {max_results} results in one drain."
    return results


def audio_of_length(audio, num_samples):
    return np.tile(audio, -(-num_samples // len(audio)))[:num_samples]


def stream_audio(
    genai_pipe, audio, streaming_config, generation_config, block_size=STREAMING_CHUNK_SAMPLES, end_after_drain=True
):
    """Pushes `audio` in blocks, draining read() after each push, and returns every result in order.

    end_after_drain=False calls end() right after the last push, before draining that push's reads.
    """
    results = []
    session = ov_genai.ASRStreamingSession(genai_pipe, streaming_config, generation_config)
    try:
        starts = list(range(0, len(audio), block_size))
        for index, start in enumerate(starts):
            session.push(audio[start : start + block_size].tolist())
            if not end_after_drain and index == len(starts) - 1:
                session.end()
            results.extend(drain_reads(session))
        if end_after_drain:
            session.end()
        results.extend(drain_reads(session))
    finally:
        del session
    return results


def assert_result_stream_invariants(results):
    assert results, "The session produced no results."
    assert [result.is_final for result in results] == [False] * (len(results) - 1) + [True]
    assert results[-1].partial_text == ""
    previous = ""
    for result in results:
        assert result.committed_text == previous + result.new_committed_text
        previous = result.committed_text


@pytest.mark.parametrize("pipelines_fixture", STREAMING_REDECODE_ASR_PARAMS, indirect=True)
@pytest.mark.parametrize("sample_from_dataset", [{"sample_id": 0}], indirect=True)
@pytest.mark.parametrize("streaming_fields", [{}, {"window_max_chunk_num": 3, "window_rollback_chunk_num": 1}])
def test_asr_streaming_redecode_result_stream_invariants(pipelines_fixture, sample_from_dataset, streaming_fields):
    # The second parametrization uses a window small enough that the 12-chunk input slides it several times.
    _, genai_pipe, model_id, _ = pipelines_fixture
    audio = audio_of_length(sample_from_dataset, 12 * STREAMING_CHUNK_SAMPLES)
    results = stream_audio(
        genai_pipe,
        audio,
        make_redecode_streaming_config(**streaming_fields),
        make_streaming_generation_config(model_id, max_new_tokens=16),
    )
    assert_result_stream_invariants(results)


@pytest.mark.parametrize("pipelines_fixture", STREAMING_REDECODE_ASR_PARAMS, indirect=True)
@pytest.mark.parametrize("sample_from_dataset", [{"sample_id": 0}], indirect=True)
@pytest.mark.parametrize("warmup_pass_num", [0, 1, 3])
def test_asr_streaming_redecode_warmup_passes_commit_nothing(pipelines_fixture, sample_from_dataset, warmup_pass_num):
    # Warmup gating is independent of what the model outputs: however random the weights, the first warmup_pass_num
    # decode passes must not commit anything.
    _, genai_pipe, model_id, _ = pipelines_fixture
    audio = audio_of_length(sample_from_dataset, (warmup_pass_num + 4) * STREAMING_CHUNK_SAMPLES)
    results = stream_audio(
        genai_pipe,
        audio,
        make_redecode_streaming_config(warmup_pass_num=warmup_pass_num),
        make_streaming_generation_config(model_id, max_new_tokens=16),
    )
    assert len(results) > warmup_pass_num + 1
    for result in results[:warmup_pass_num]:
        assert result.committed_text == ""
        assert result.new_committed_text == ""


@pytest.mark.parametrize("pipelines_fixture", STREAMING_REDECODE_ASR_PARAMS, indirect=True)
@pytest.mark.parametrize("sample_from_dataset", [{"sample_id": 0}], indirect=True)
def test_asr_streaming_redecode_final_text_is_independent_of_push_block_size(pipelines_fixture, sample_from_dataset):
    # Decode passes are cut at chunk boundaries of the stream, so how the caller slices push() must not matter.
    _, genai_pipe, model_id, _ = pipelines_fixture
    audio = audio_of_length(sample_from_dataset, 8 * STREAMING_CHUNK_SAMPLES)
    generation_config = make_streaming_generation_config(model_id, max_new_tokens=16)
    streaming_config = make_redecode_streaming_config()

    final_texts = {
        block_size: stream_audio(genai_pipe, audio, streaming_config, generation_config, block_size)[-1].committed_text
        for block_size in (1600, STREAMING_CHUNK_SAMPLES, len(audio))
    }
    assert len(set(final_texts.values())) == 1, final_texts


@pytest.mark.parametrize("pipelines_fixture", STREAMING_REDECODE_ASR_PARAMS, indirect=True)
@pytest.mark.parametrize("sample_from_dataset", [{"sample_id": 0}], indirect=True)
def test_asr_streaming_redecode_final_text_is_independent_of_end_timing(pipelines_fixture, sample_from_dataset):
    # With audio that is an exact multiple of the chunk size, end() called after the last chunk was already decoded
    # and end() called before it is decoded take different paths in read() (an empty final pass vs. the last chunk
    # as the final pass). Both must commit the same text.
    _, genai_pipe, model_id, _ = pipelines_fixture
    audio = audio_of_length(sample_from_dataset, 6 * STREAMING_CHUNK_SAMPLES)
    generation_config = make_streaming_generation_config(model_id, max_new_tokens=16)
    streaming_config = make_redecode_streaming_config()

    ended_after_decode = stream_audio(genai_pipe, audio, streaming_config, generation_config, end_after_drain=True)
    ended_before_decode = stream_audio(genai_pipe, audio, streaming_config, generation_config, end_after_drain=False)

    assert_result_stream_invariants(ended_after_decode)
    assert_result_stream_invariants(ended_before_decode)
    assert ended_after_decode[-1].committed_text == ended_before_decode[-1].committed_text


@pytest.mark.parametrize("pipelines_fixture", STREAMING_REDECODE_ASR_PARAMS, indirect=True)
@pytest.mark.parametrize("sample_from_dataset", [{"sample_id": 0}], indirect=True)
def test_asr_streaming_redecode_sessions_do_not_share_state(pipelines_fixture, sample_from_dataset):
    # Back-to-back sessions on one pipeline must not leak decoder or cache state into each other.
    _, genai_pipe, model_id, _ = pipelines_fixture
    audio = audio_of_length(sample_from_dataset, 6 * STREAMING_CHUNK_SAMPLES)
    generation_config = make_streaming_generation_config(model_id, max_new_tokens=16)
    streaming_config = make_redecode_streaming_config()

    first = stream_audio(genai_pipe, audio, streaming_config, generation_config)
    second = stream_audio(genai_pipe, audio, streaming_config, generation_config)
    assert [r.committed_text for r in first] == [r.committed_text for r in second]


@pytest.mark.parametrize("pipelines_fixture", STREAMING_REDECODE_ASR_PARAMS, indirect=True)
@pytest.mark.parametrize("sample_from_dataset", [{"sample_id": 0}], indirect=True)
def test_asr_streaming_redecode_committed_text_has_no_replacement_characters(pipelines_fixture, sample_from_dataset):
    # Rollback must never cut inside a multi-byte character, so a replacement character may not reach the committed
    # transcript. A random-weight model emits arbitrary tokens, including partial byte sequences, which is what
    # makes this exercise rollback's UTF-8 handling.
    _, genai_pipe, model_id, _ = pipelines_fixture
    audio = audio_of_length(sample_from_dataset, 10 * STREAMING_CHUNK_SAMPLES)
    results = stream_audio(
        genai_pipe,
        audio,
        make_redecode_streaming_config(),
        make_streaming_generation_config(model_id, max_new_tokens=32),
    )
    for result in results:
        assert "\ufffd" not in result.committed_text


@pytest.mark.parametrize("pipelines_fixture", STREAMING_REDECODE_ASR_PARAMS, indirect=True)
@pytest.mark.parametrize("sample_from_dataset", [{"sample_id": 0}], indirect=True)
@pytest.mark.parametrize("num_samples", [0, 160, 1600, STREAMING_CHUNK_SAMPLES - 1])
def test_asr_streaming_redecode_audio_shorter_than_a_chunk(pipelines_fixture, sample_from_dataset, num_samples):
    _, genai_pipe, model_id, _ = pipelines_fixture
    audio = audio_of_length(sample_from_dataset, STREAMING_CHUNK_SAMPLES)[:num_samples]
    results = stream_audio(
        genai_pipe,
        audio,
        make_redecode_streaming_config(),
        make_streaming_generation_config(model_id, max_new_tokens=16),
    )
    assert len(results) == 1
    assert results[0].is_final
    if num_samples == 0:
        assert results[0].committed_text == ""


@pytest.mark.parametrize("pipelines_fixture", STREAMING_REDECODE_ASR_PARAMS, indirect=True)
@pytest.mark.parametrize("sample_from_dataset", [{"sample_id": 0}], indirect=True)
def test_asr_streaming_redecode_chunk_shorter_than_minimum_model_input(pipelines_fixture, sample_from_dataset):
    # A 1 ms chunk makes the first pass decode 16 samples, fewer than the feature extractor needs.
    # The pass must succeed instead of failing and being retried forever.
    _, genai_pipe, model_id, _ = pipelines_fixture
    audio = audio_of_length(sample_from_dataset, STREAMING_CHUNK_SAMPLES)[:160]  # 10 passes
    session = ov_genai.ASRStreamingSession(
        genai_pipe,
        make_redecode_streaming_config(chunk_size_sec=0.001),
        make_streaming_generation_config(model_id, max_new_tokens=16),
    )
    session.push(audio.tolist())
    session.end()
    # 160 samples in 16-sample chunks: 9 full-chunk passes plus the final one. 11 allows for the chunk size
    # rounding down to 15 samples. The bound inside the loop turns a pass that doesn't consume audio into a test
    # failure instead of an endless loop.
    max_passes = 11
    results = []
    while (result := session.read()) is not None:
        results.append(result)
        assert len(results) <= max_passes
    assert 10 <= len(results) <= max_passes
    assert results[-1].is_final


@pytest.mark.parametrize("pipelines_fixture", STREAMING_REDECODE_ASR_PARAMS, indirect=True)
def test_asr_streaming_redecode_rejects_repetition_penalty(pipelines_fixture):
    # The penalty would count the committed prefix in the prompt, which is not what it is meant for.
    _, genai_pipe, model_id, _ = pipelines_fixture
    generation_config = make_streaming_generation_config(model_id, max_new_tokens=16)
    generation_config.repetition_penalty = 1.1
    with pytest.raises(RuntimeError, match="repetition_penalty"):
        ov_genai.ASRStreamingSession(genai_pipe, make_redecode_streaming_config(), generation_config)


@pytest.mark.parametrize("pipelines_fixture", STREAMING_REDECODE_ASR_PARAMS, indirect=True)
@pytest.mark.parametrize("sample_from_dataset", [{"sample_id": 0}], indirect=True)
def test_asr_streaming_redecode_rejects_incomplete_language_header(pipelines_fixture, sample_from_dataset):
    # With language detection, a decode pass without a prefix starts with "language X<asr_text>". A token budget that
    # ends inside that header must raise, not commit the header fragment as speech.
    _, genai_pipe, model_id, _ = pipelines_fixture
    generation_config = make_streaming_generation_config(model_id, max_new_tokens=1, auto_detect_language=True)
    session = ov_genai.ASRStreamingSession(genai_pipe, make_redecode_streaming_config(), generation_config)
    try:
        session.push(audio_of_length(sample_from_dataset, STREAMING_CHUNK_SAMPLES).tolist())
        session.end()
        with pytest.raises(RuntimeError, match="language header"):
            session.read()
    finally:
        del session


@pytest.mark.parametrize("pipelines_fixture", STREAMING_REDECODE_ASR_PARAMS, indirect=True)
def test_asr_streaming_redecode_rejects_echo(pipelines_fixture):
    # Echo would put the prompt in the decoder output, which streaming commits and feeds back as prefix.
    _, genai_pipe, model_id, _ = pipelines_fixture
    generation_config = make_streaming_generation_config(model_id, max_new_tokens=16)
    generation_config.echo = True
    with pytest.raises(RuntimeError, match="echo"):
        ov_genai.ASRStreamingSession(genai_pipe, make_redecode_streaming_config(), generation_config)


@pytest.mark.parametrize("pipelines_fixture", STREAMING_ASR_PARAMS, indirect=True)
def test_asr_streaming_session_input_contract(pipelines_fixture):
    _, genai_pipe, model_id, _ = pipelines_fixture
    session = ov_genai.ASRStreamingSession(
        genai_pipe, make_redecode_streaming_config(), make_streaming_generation_config(model_id, max_new_tokens=16)
    )
    try:
        assert session.read() is None  # Nothing buffered yet.
        session.push([])  # An empty push is allowed and buffers nothing.
        assert session.read() is None

        session.push(make_deterministic_audio(1600).tolist())
        session.end()
        with pytest.raises(RuntimeError):
            session.push([0.0])
        with pytest.raises(RuntimeError):
            session.end()

        final = session.read()
        assert final is not None and final.is_final
        assert session.read() is None  # The final result is delivered exactly once.
    finally:
        del session


@pytest.mark.parametrize("pipelines_fixture", STREAMING_ASR_PARAMS, indirect=True)
@pytest.mark.parametrize("bad_sample", [float("nan"), float("inf"), float("-inf")], ids=["nan", "inf", "-inf"])
def test_asr_streaming_session_rejects_non_finite_samples(pipelines_fixture, bad_sample):
    # A rejected block is not buffered, so the session stays usable and its decode passes don't fail.
    _, genai_pipe, model_id, _ = pipelines_fixture
    session = ov_genai.ASRStreamingSession(
        genai_pipe, make_redecode_streaming_config(), make_streaming_generation_config(model_id, max_new_tokens=16)
    )
    try:
        block = make_deterministic_audio(1600).tolist()
        block[len(block) // 2] = bad_sample
        with pytest.raises(RuntimeError, match="non-finite"):
            session.push(block)

        session.push(make_deterministic_audio(1600).tolist())
        session.end()
        results = drain_reads(session)
        assert results
        assert results[-1].is_final
    finally:
        del session


@pytest.mark.parametrize("pipelines_fixture", STREAMING_REDECODE_ASR_PARAMS, indirect=True)
@pytest.mark.parametrize("sample_from_dataset", [{"sample_id": 0}], indirect=True)
def test_asr_streaming_redecode_results_carry_pass_metrics(pipelines_fixture, sample_from_dataset):
    _, genai_pipe, model_id, _ = pipelines_fixture
    audio = audio_of_length(sample_from_dataset, 4 * STREAMING_CHUNK_SAMPLES)
    results = stream_audio(
        genai_pipe,
        audio,
        make_redecode_streaming_config(),
        make_streaming_generation_config(model_id, max_new_tokens=16),
    )
    # The last result, after the audio was already decoded, is an empty finalize that runs no decode pass.
    for result in results[:-1]:
        assert result.perf_metrics.get_generate_duration().mean > 0


@pytest.mark.parametrize("pipelines_fixture", STREAMING_REDECODE_ASR_PARAMS, indirect=True)
@pytest.mark.parametrize("sample_from_dataset", [{"sample_id": 0}], indirect=True)
def test_asr_streaming_redecode_single_pass_matches_offline_generate(pipelines_fixture, sample_from_dataset):
    # With a chunk larger than the whole audio, end() makes a single final decode pass over all of it with no text
    # prefix -- the same prompt and audio an offline generate() builds -- so both must produce the same text.
    _, genai_pipe, model_id, _ = pipelines_fixture
    audio = sample_from_dataset
    config = make_redecode_streaming_config(chunk_size_sec=len(audio) / 16000 + 1.0)

    streamed = stream_audio(
        genai_pipe,
        audio,
        config,
        make_streaming_generation_config(model_id, max_new_tokens=32),
        block_size=len(audio),
    )
    assert len(streamed) == 1
    offline = genai_pipe.generate(audio, **STREAMING_GENERATION_KWARGS[model_id], max_new_tokens=32).texts[0]
    assert streamed[0].committed_text.strip() == offline.strip()


@pytest.mark.parametrize("pipelines_fixture", STREAMING_REDECODE_ASR_PARAMS, indirect=True)
@pytest.mark.parametrize("sample_from_dataset", [{"sample_id": 0}], indirect=True)
def test_asr_streaming_redecode_producer_and_consumer_threads(pipelines_fixture, sample_from_dataset):
    # push()/end() on one thread while read() runs on another is the documented usage; the result must match a
    # single-threaded run, since decode passes are cut at chunk boundaries regardless of arrival timing.
    _, genai_pipe, model_id, _ = pipelines_fixture
    audio = audio_of_length(sample_from_dataset, 8 * STREAMING_CHUNK_SAMPLES)
    generation_config = make_streaming_generation_config(model_id, max_new_tokens=16)
    streaming_config = make_redecode_streaming_config()
    reference = stream_audio(genai_pipe, audio, streaming_config, generation_config)

    session = ov_genai.ASRStreamingSession(genai_pipe, streaming_config, generation_config)
    producer_errors = []

    def produce():
        try:
            for start in range(0, len(audio), 1600):
                session.push(audio[start : start + 1600].tolist())
                time.sleep(0.002)
            session.end()
        except Exception as error:  # noqa: BLE001 -- reported to the test thread below.
            producer_errors.append(error)

    results = []
    producer = threading.Thread(target=produce)
    try:
        producer.start()
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            result = session.read()
            if result is None:
                time.sleep(0.005)
                continue
            results.append(result)
            if result.is_final:
                break
    finally:
        producer.join(timeout=60)
        del session

    assert not producer_errors, producer_errors
    assert_result_stream_invariants(results)
    assert results[-1].committed_text == reference[-1].committed_text


@pytest.mark.parametrize("pipelines_fixture", STREAMING_SINGLE_SLOT_PARAMS, indirect=True)
@pytest.mark.parametrize("sample_from_dataset", [{"sample_id": 0}], indirect=True)
def test_asr_streaming_session_abandoned_mid_stream_releases_its_slot(pipelines_fixture, sample_from_dataset):
    _, genai_pipe, model_id, _ = pipelines_fixture
    audio = audio_of_length(sample_from_dataset, 4 * STREAMING_CHUNK_SAMPLES)
    generation_config = make_streaming_generation_config(model_id, max_new_tokens=16)
    streaming_config = make_redecode_streaming_config()

    abandoned = ov_genai.ASRStreamingSession(genai_pipe, streaming_config, generation_config)
    abandoned.push(audio[:STREAMING_CHUNK_SAMPLES].tolist())
    assert abandoned.read() is not None  # Takes the backend's only slot.
    del abandoned  # Dropped without end() or a final result, as when a client disconnects.

    assert_result_stream_invariants(stream_audio(genai_pipe, audio, streaming_config, generation_config))


@pytest.mark.parametrize("pipelines_fixture", STREAMING_SINGLE_SLOT_PARAMS, indirect=True)
@pytest.mark.parametrize("sample_from_dataset", [{"sample_id": 0}], indirect=True)
def test_asr_streaming_session_rejected_read_loses_no_audio(pipelines_fixture, sample_from_dataset):
    _, genai_pipe, model_id, _ = pipelines_fixture
    audio = audio_of_length(sample_from_dataset, 6 * STREAMING_CHUNK_SAMPLES)
    generation_config = make_streaming_generation_config(model_id, max_new_tokens=16)
    streaming_config = make_redecode_streaming_config()
    reference = stream_audio(genai_pipe, audio, streaming_config, generation_config)

    holder = ov_genai.ASRStreamingSession(genai_pipe, streaming_config, generation_config)
    waiting = ov_genai.ASRStreamingSession(genai_pipe, streaming_config, generation_config)
    try:
        holder.push(audio[:STREAMING_CHUNK_SAMPLES].tolist())
        assert holder.read() is not None  # Takes the backend's only slot.

        waiting.push(audio.tolist())
        with pytest.raises(RuntimeError, match="concurrent streaming session"):
            waiting.read()

        holder.end()
        drain_reads(holder)  # The final result releases the slot.

        waiting.end()
        results = drain_reads(waiting)
    finally:
        del holder, waiting

    # Nothing the rejected read() looked at was consumed: the waiting session decodes the whole stream.
    assert_result_stream_invariants(results)
    assert results[-1].committed_text == reference[-1].committed_text


@pytest.mark.parametrize("pipelines_fixture", STREAMING_ASR_PARAMS, indirect=True)
@pytest.mark.parametrize("sample_from_dataset", [{"sample_id": 0}], indirect=True)
def test_asr_streaming_session_outlives_its_pipeline(request, pipelines_fixture, sample_from_dataset):
    # The session co-owns the pipeline implementation, so it keeps working after the ASRPipeline object is gone.
    # The pipeline is built here, not taken from the fixture cache, so this test holds its only reference.
    _, genai_pipe, model_id, _ = pipelines_fixture  # Also makes sure the converted model exists on disk.
    options = request.node.callspec.params["pipelines_fixture"][2]
    model_path = get_ov_cache_converted_models_dir() / (model_id.split("/")[-1] + QWEN3_ASR_SPLIT_EXPORT_SUFFIX)
    audio = audio_of_length(sample_from_dataset, 4 * STREAMING_CHUNK_SAMPLES)
    generation_config = make_streaming_generation_config(model_id, max_new_tokens=16)
    streaming_config = make_redecode_streaming_config()
    reference = stream_audio(genai_pipe, audio, streaming_config, generation_config)

    own_pipe = ov_genai.ASRPipeline(
        model_path, "CPU", ATTENTION_BACKEND=options["attention_backend"], ENABLE_MMAP=False
    )
    session = ov_genai.ASRStreamingSession(own_pipe, streaming_config, generation_config)
    del own_pipe
    gc.collect()

    results = []
    try:
        for start in range(0, len(audio), STREAMING_CHUNK_SAMPLES):
            session.push(audio[start : start + STREAMING_CHUNK_SAMPLES].tolist())
            results.extend(drain_reads(session))
        session.end()
        results.extend(drain_reads(session))
    finally:
        del session

    assert_result_stream_invariants(results)
    assert results[-1].committed_text == reference[-1].committed_text


@pytest.mark.parametrize(
    "pipelines_fixture",
    QWEN3_ASR_SPLIT_EXPORT_ASR_PARAMS[:1],  # PA only.
    indirect=True,
)
@pytest.mark.parametrize("sample_from_dataset", [{"sample_id": 0}], indirect=True)
def test_qwen3_asr_streaming_session_concurrent_on_pa(pipelines_fixture, sample_from_dataset):
    # Qwen3ASRContinuousBatchingAdapter overrides max_streaming_sessions() to unbounded, since concurrent infer_streaming()
    # calls cooperatively share one ContinuousBatchingPipeline via step() rather than contending for exclusive
    # access to it. This drives two sessions concurrently from separate threads to exercise the mutex/condvar-
    # guarded add_request()/step() cooperation in Qwen3ASRContinuousBatchingAdapter::infer_streaming() itself, which is the
    # part of this backend's streaming support that actually needed the careful review. push()/end()/read() all
    # release the GIL (see py_asr_pipeline.cpp), so these threads genuinely run concurrently in the C++ layer.
    _, genai_pipe, _, _ = pipelines_fixture
    audio = sample_from_dataset

    def run_session():
        streaming_config = ov_genai.ASRStreamingConfig()
        streaming_config.chunk_size_sec = 1.0
        generation_config = ov_genai.ASRGenerationConfig(language="English", max_new_tokens=32)
        session = ov_genai.ASRStreamingSession(genai_pipe, streaming_config, generation_config)
        try:
            block_size = 8000  # 0.5s at 16 kHz
            session_results = []
            for start in range(0, len(audio), block_size):
                session.push(audio[start : start + block_size].tolist())
                session_results.extend(drain_reads(session))
            session.end()
            session_results.extend(drain_reads(session))
            saw_final = any(result.is_final for result in session_results)
            committed_text = session_results[-1].committed_text if session_results else ""
            return saw_final, committed_text
        finally:
            del session

    results = [None, None]
    errors = []

    def run_session_into(index):
        try:
            results[index] = run_session()
        except Exception as error:  # noqa: BLE001 -- reported to the test thread below.
            errors.append(error)

    # Daemon threads that are joined with a deadline, so that a deadlock fails the test instead of hanging it.
    threads = [threading.Thread(target=run_session_into, args=(index,), daemon=True) for index in range(2)]
    for thread in threads:
        thread.start()
    deadline = time.monotonic() + 120
    for thread in threads:
        thread.join(timeout=max(0.0, deadline - time.monotonic()))
    assert not any(thread.is_alive() for thread in threads), "Concurrent sessions did not finish in 120 s (deadlock?)"
    assert not errors, errors

    for saw_final, committed_text in results:
        assert saw_final, "A concurrent session never delivered a final (is_final=True) result."
        assert committed_text.strip(), "A concurrent session produced no committed text."


def assert_session_read_rejected_during_generate(genai_pipe, audio, error_pattern):
    # generate() calls the streamer while its decode is running, so a read() from inside the streamer overlaps that
    # decode deterministically. The streamer then stops generation. Only its first call reads: a later call can be the
    # final flush of the streamer, which runs after the decode has finished.
    audio = audio_of_length(audio, 4 * STREAMING_CHUNK_SAMPLES)
    session = ov_genai.ASRStreamingSession(
        genai_pipe,
        make_redecode_streaming_config(),
        ov_genai.ASRGenerationConfig(language="English", max_new_tokens=16),
    )
    streamer_calls = 0
    rejections = []
    try:
        session.push(audio[:STREAMING_CHUNK_SAMPLES].tolist())

        def streamer(_):
            nonlocal streamer_calls
            streamer_calls += 1
            if streamer_calls == 1:
                try:
                    session.read()
                except RuntimeError as error:
                    rejections.append(str(error))
            return True  # Stop generating.

        genai_pipe.generate(audio, streamer=streamer, language="English", max_new_tokens=16)

        assert streamer_calls > 0, "generate() never called the streamer."
        assert len(rejections) == 1, "A read() during generate() was not rejected."
        assert error_pattern in rejections[0], rejections[0]
        # The rejected read() consumed no audio: the same chunk is decoded once generate() has finished.
        assert session.read() is not None
    finally:
        del session


@pytest.mark.parametrize(
    "pipelines_fixture",
    QWEN3_ASR_SPLIT_EXPORT_ASR_PARAMS[:1],  # PA only.
    indirect=True,
)
@pytest.mark.parametrize("sample_from_dataset", [{"sample_id": 0}], indirect=True)
def test_qwen3_asr_streaming_read_is_rejected_during_generate_on_pa(pipelines_fixture, sample_from_dataset):
    # Qwen3ASRContinuousBatchingAdapter::infer() (a plain generate() call) runs its chunks through
    # ContinuousBatchingPipeline::generate(), which requires sole use of the pipeline, so a streaming decode
    # (infer_streaming()) must not start while it runs.
    _, genai_pipe, _, _ = pipelines_fixture
    assert_session_read_rejected_during_generate(genai_pipe, sample_from_dataset, "a streaming decode cannot run")


@pytest.mark.parametrize(
    "pipelines_fixture",
    QWEN3_ASR_SPLIT_EXPORT_ASR_PARAMS[1:],  # SDPA/VLM only.
    indirect=True,
)
@pytest.mark.parametrize("sample_from_dataset", [{"sample_id": 0}], indirect=True)
def test_qwen3_asr_streaming_read_is_rejected_during_generate_on_sdpa(pipelines_fixture, sample_from_dataset):
    # Qwen3ASRVLMPipelineAdapter runs every decode (streaming or generate()) through one shared VLMPipeline, whose
    # request state is reset at the start of each call, so overlapping decodes must be rejected rather than run.
    _, genai_pipe, _, _ = pipelines_fixture
    assert_session_read_rejected_during_generate(
        genai_pipe, sample_from_dataset, "cannot run a decode while another decode"
    )

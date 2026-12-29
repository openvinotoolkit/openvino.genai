# Copyright (C) 2024-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from openvino_genai import (
    ContinuousBatchingPipeline,
    GenerationConfig,
    GenerationFinishReason,
    Tokenizer,
    LLMPipeline,
    StreamerBase,
    ChatHistory,
    TokenizedInputs,
    StreamingStatus,
    SchedulerConfig,
    VLMPipeline,
    draft_model,
)
from pathlib import Path

import openvino as ov
import numpy as np
import pytest
import platform
import shutil
import sys
import logging

from utils.constants import get_default_llm_properties
from utils.tokenizers import model_tmp_path
from utils.hugging_face import download_and_convert_model, OVConvertedModelSchema
from utils.generation_config import (
    get_greedy,
    get_greedy_with_penalties,
    get_multinomial_all_parameters,
    get_multinomial_temperature_and_presence_penalty,
    get_beam_search,
)
from data.models import get_models_list
from test_stateful_speculative_decoding import get_npu_llm_properties_for_test


if sys.platform == "darwin" or platform.machine() in ["aarch64", "arm64", "ARM64"]:
    pytest.skip("NPU plugin is available only on Linux and Windows x86_64", allow_module_level=True)


DEFAULT_CONFIG: dict = {"NPUW_DEVICES": "CPU", "NPUW_ONLINE_PIPELINE": "NONE"} | get_default_llm_properties()

STATIC_CONFIG: dict = {**DEFAULT_CONFIG, "STATIC_PIPELINE": "STATEFUL"}

# Test both, static and generic pipelines
PIPELINE_CONFIGS: list[dict] = [
    pytest.param(DEFAULT_CONFIG, id="generic_pipeline"),
    pytest.param(STATIC_CONFIG, id="static_pipeline"),
]

BLOB_WITH_WEIGHTS: list[bool] = [True, False]

MODELS_LIST = get_models_list()


@pytest.fixture(scope="module")
def llm_model(request: pytest.FixtureRequest) -> OVConvertedModelSchema:
    return download_and_convert_model(request.param)


@pytest.fixture(scope="module")
def ov_model(llm_model: OVConvertedModelSchema) -> LLMPipeline:
    return LLMPipeline(
        llm_model.models_path,
        "CPU",
        **get_default_llm_properties(),
    )


@pytest.fixture(scope="module")
def tokenizer(llm_model: OVConvertedModelSchema) -> Tokenizer:
    return Tokenizer(llm_model.models_path)


@pytest.fixture(scope="module")
def npu_config(request: pytest.FixtureRequest) -> LLMPipeline:
    return request.param


@pytest.fixture(scope="module")
def npu_model(llm_model: OVConvertedModelSchema, npu_config: dict) -> LLMPipeline:
    return LLMPipeline(
        llm_model.models_path,
        "NPU",
        **npu_config,
    )


@pytest.mark.parametrize("llm_model", MODELS_LIST, indirect=True)
@pytest.mark.parametrize("npu_config", PIPELINE_CONFIGS, indirect=True)
@pytest.mark.parametrize("with_weights", BLOB_WITH_WEIGHTS)
def test_pipeline_from_blob(
    llm_model: OVConvertedModelSchema,
    ov_model: LLMPipeline,
    npu_config: dict,
    model_tmp_path: tuple[str, Path],
    with_weights: bool,
):
    prompt = "What is OpenVINO?"
    model_path = llm_model.models_path
    _, temp_path = model_tmp_path

    blob_path = temp_path / "compiled_model.blob"

    ref_out = ov_model.generate(prompt, max_new_tokens=30)

    blob_path = str(blob_path)
    model_path_bin = str(model_path / "openvino_model.bin")

    # NB: Generate the blob
    cfg = {"EXPORT_BLOB": "YES", "BLOB_PATH": blob_path}
    cfg |= npu_config
    if with_weights:
        cfg |= {"CACHE_MODE": "OPTIMIZE_SPEED"}
    npu_pipe = LLMPipeline(model_path, "NPU", **cfg)
    actual_out = npu_pipe.generate(prompt, max_new_tokens=30)
    assert ref_out == actual_out
    del npu_pipe

    # Import blob and check accuracy
    import_cfg = {"BLOB_PATH": blob_path, "WEIGHTS_PATH": model_path_bin}
    import_cfg |= npu_config
    if with_weights:
        import_cfg.pop("WEIGHTS_PATH")
    npu_pipe = LLMPipeline(model_path, "NPU", **import_cfg)
    actual_out = npu_pipe.generate(prompt, max_new_tokens=30)

    assert ref_out == actual_out


@pytest.mark.parametrize(
    "generation_config",
    [
        pytest.param(get_greedy(), id="greedy"),
        pytest.param(get_greedy_with_penalties(), id="greedy_with_penalties"),
    ],
)
@pytest.mark.parametrize("llm_model", MODELS_LIST, indirect=True)
@pytest.mark.parametrize("npu_config", PIPELINE_CONFIGS, indirect=True)
@pytest.mark.xfail(reason="Generation result mismatch. Ticket 171117", raises=AssertionError)
def test_generation_compare_with_stateful_list_input(
    ov_model: LLMPipeline,
    npu_model: LLMPipeline,
    generation_config: GenerationConfig,
):
    input_data = ["What is OpenVINO?"]
    ref_out = ov_model.generate(input_data, generation_config)
    actual_out = npu_model.generate(input_data, generation_config)

    assert ref_out.texts == actual_out.texts


@pytest.mark.parametrize(
    "generation_config",
    [
        pytest.param(get_greedy(), id="greedy"),
        pytest.param(get_greedy_with_penalties(), id="greedy_with_penalties"),
    ],
)
@pytest.mark.parametrize("llm_model", MODELS_LIST, indirect=True)
@pytest.mark.parametrize("npu_config", PIPELINE_CONFIGS, indirect=True)
@pytest.mark.xfail(reason="Generation result mismatch. Ticket 171117", raises=AssertionError)
def test_generation_compare_with_stateful_chat_history(
    llm_model: OVConvertedModelSchema,
    npu_config: dict,
    generation_config: GenerationConfig,
):
    # ChatHistory input sets internal chat state that conflicts with other input types
    input_data = ChatHistory([{"role": "user", "content": "What is OpenVINO?"}])

    ov_model_chat = LLMPipeline(llm_model.models_path, "CPU", **get_default_llm_properties())
    ref_out = ov_model_chat.generate(input_data, generation_config)

    npu_model_chat = LLMPipeline(llm_model.models_path, "NPU", **npu_config)
    actual_out = npu_model_chat.generate(input_data, generation_config)

    assert ref_out.texts == actual_out.texts


@pytest.mark.parametrize("llm_model", MODELS_LIST, indirect=True)
@pytest.mark.parametrize("npu_config", PIPELINE_CONFIGS, indirect=True)
@pytest.mark.parametrize("with_weights", BLOB_WITH_WEIGHTS)
def test_pipeline_cache_dir(
    llm_model: OVConvertedModelSchema,
    ov_model: LLMPipeline,
    model_tmp_path: tuple[str, Path],
    npu_config: dict,
    with_weights: bool,
):
    prompt = "What is OpenVINO?"
    model_path = llm_model.models_path
    _, temp_path = model_tmp_path
    temp_path = Path(temp_path)

    ref_out = ov_model.generate(prompt, max_new_tokens=30)

    # NB: Generate the blob
    cfg = {"NPUW_DEVICES": "CPU", "CACHE_DIR": str(temp_path)}
    cfg |= npu_config
    if with_weights:
        cfg |= {"CACHE_MODE": "OPTIMIZE_SPEED"}
    npu_pipe = LLMPipeline(model_path, "NPU", **cfg)
    actual_out = npu_pipe.generate(prompt, max_new_tokens=30)
    assert ref_out == actual_out
    del npu_pipe

    # Check that blob was cached
    blobs = [file for file in temp_path.iterdir() if file.suffix == ".blob"]
    assert len(blobs) > 0, "Blob was not cached"

    # Import blob and check accuracy
    npu_pipe = LLMPipeline(model_path, "NPU", **(npu_config | {"CACHE_DIR": str(temp_path)}))
    actual_out = npu_pipe.generate(prompt, max_new_tokens=30)

    # Check that blob was used from cache
    blobs = [file for file in temp_path.iterdir() if file.suffix == ".blob"]
    assert len(blobs) > 0, "Blob was not cached"

    assert ref_out == actual_out


@pytest.mark.parametrize(
    "generation_config",
    [
        pytest.param(get_multinomial_temperature_and_presence_penalty(), id="temp+presence"),
    ],
)
@pytest.mark.parametrize("llm_model", MODELS_LIST, indirect=True)
@pytest.mark.parametrize("npu_config", PIPELINE_CONFIGS, indirect=True)
def test_multinomial_sampling(
    npu_model: LLMPipeline,
    generation_config: GenerationConfig,
):
    # Multinomial sampling is highly sensitive to raw logits values. For fair comparison,
    # a reference implementation producing identical logits (e.g., from StaticLLMPipeline)
    # would be necessary. However, the CPU in StatefulPipeline and StaticLLMPipeline may apply
    # different optimizations due to differences in provided topologies, leading to slight
    # variations in raw logits. Therefore, there is no reliable reference for validation,
    # so only ensure that no exceptions are raised.
    prompt = "What is OpenVINO?"
    npu_model.generate(prompt, generation_config)


@pytest.mark.parametrize("llm_model", MODELS_LIST, indirect=True)
@pytest.mark.parametrize("npu_config", PIPELINE_CONFIGS, indirect=True)
def test_length_properties_set_no_exception(llm_model: OVConvertedModelSchema, npu_config: dict):
    model_path = llm_model.models_path
    # NB: Check it doesn't throw any exception
    pipeline_config = {"MAX_PROMPT_LEN": 256, "MIN_RESPONSE_LEN": 64}
    pipeline_config |= npu_config
    LLMPipeline(model_path, "NPU", **pipeline_config)


@pytest.mark.parametrize(
    "length_config",
    [
        {"MAX_PROMPT_LEN": -1},
        {"MAX_PROMPT_LEN": "1"},
        {"MIN_RESPONSE_LEN": -1},
        {"MIN_RESPONSE_LEN": "1"},
    ],
)
@pytest.mark.parametrize("llm_model", MODELS_LIST, indirect=True)
@pytest.mark.parametrize("npu_config", PIPELINE_CONFIGS, indirect=True)
def test_invalid_length_properties_raise_error(
    llm_model: OVConvertedModelSchema,
    npu_config: dict,
    length_config: dict,
):
    model_path = llm_model.models_path
    length_config |= npu_config
    with pytest.raises(RuntimeError):
        LLMPipeline(model_path, "NPU", **length_config)


@pytest.mark.parametrize("llm_model", MODELS_LIST, indirect=True)
@pytest.mark.parametrize("npu_config", PIPELINE_CONFIGS, indirect=True)
def test_batch_one_no_exception(npu_model: LLMPipeline):
    prompt = "The Sun is yellow because"
    # Check it doesn't throw any exception when batch of size 1 is provided
    npu_model.generate([prompt], max_new_tokens=20)


# TODO: For the further batch support
@pytest.mark.parametrize("llm_model", MODELS_LIST, indirect=True)
@pytest.mark.parametrize("npu_config", PIPELINE_CONFIGS, indirect=True)
def test_batch_raise_error(npu_model: LLMPipeline):
    prompt = "The Sun is yellow because"
    with pytest.raises(RuntimeError):
        npu_model.generate([prompt] * 3, max_new_tokens=100)


# TODO: For the further sampling support
@pytest.mark.parametrize(
    "generation_config",
    [
        pytest.param(get_beam_search(), id="beam_search"),
        # NB: Only num_return_sequences=1 is supported!
        pytest.param(get_multinomial_all_parameters(), id="multinomial"),
    ],
)
@pytest.mark.parametrize("llm_model", MODELS_LIST, indirect=True)
@pytest.mark.parametrize("npu_config", PIPELINE_CONFIGS, indirect=True)
def test_unsupported_sampling_raise_error(
    npu_model: LLMPipeline,
    generation_config: GenerationConfig,
):
    prompt = "What is OpenVINO?"

    with pytest.raises(RuntimeError):
        npu_model.generate(prompt, generation_config)


@pytest.mark.parametrize("llm_model", MODELS_LIST, indirect=True)
@pytest.mark.parametrize("npu_config", PIPELINE_CONFIGS, indirect=True)
def test_terminate_by_max_number_of_tokens(
    npu_model: LLMPipeline,
    tokenizer: Tokenizer,
):
    prompt = "The Sun is yellow because"
    num_tokens = 128

    tokenized_input = tokenizer.encode(prompt)
    # ignore_eos=True to ensure model will generate exactly num_tokens
    encoded_results = npu_model.generate(tokenized_input, max_new_tokens=num_tokens, ignore_eos=True)
    assert len(encoded_results.tokens[0]) == num_tokens


@pytest.mark.parametrize("llm_model", MODELS_LIST, indirect=True)
@pytest.mark.parametrize("npu_config", PIPELINE_CONFIGS, indirect=True)
def test_terminate_by_out_of_memory(
    llm_model: OVConvertedModelSchema,
    npu_config: dict,
    tokenizer: Tokenizer,
):
    model_path = llm_model.models_path
    prompt = "The Sun is yellow because"
    pipeline_config = {"MAX_PROMPT_LEN": 256, "MIN_RESPONSE_LEN": 64}
    pipeline_config |= npu_config
    kv_cache_size = pipeline_config["MAX_PROMPT_LEN"] + pipeline_config["MIN_RESPONSE_LEN"] - 1

    tokenized_input = tokenizer.encode(prompt)
    input_len = tokenized_input.input_ids.get_shape()[1]

    pipe = LLMPipeline(model_path, "NPU", **pipeline_config)
    encoded_results = pipe.generate(tokenized_input, max_new_tokens=1000, ignore_eos=True)

    assert len(encoded_results.tokens[0]) == (kv_cache_size - input_len + 1)


@pytest.mark.parametrize("llm_model", MODELS_LIST, indirect=True)
@pytest.mark.parametrize("npu_config", PIPELINE_CONFIGS, indirect=True)
def test_terminate_by_sampler(
    npu_model: LLMPipeline,
    tokenizer: Tokenizer,
):
    prompt = "The Sun is yellow because"

    current_iter = 0
    num_iters = 10

    class TestStreamer(StreamerBase):
        def __init__(self):
            StreamerBase.__init__(self)

        def write(self, token_id) -> StreamingStatus:
            nonlocal current_iter
            current_iter += 1
            return StreamingStatus.RUNNING if current_iter != num_iters else StreamingStatus.STOP

        def end(self):
            pass

    tokenized_input = tokenizer.encode(prompt)

    encoded_results = npu_model.generate(
        tokenized_input,
        max_new_tokens=1000,
        ignore_eos=True,
        streamer=TestStreamer(),
    )

    assert len(encoded_results.tokens[0]) == num_iters


@pytest.mark.parametrize("llm_model", MODELS_LIST, indirect=True)
@pytest.mark.parametrize(
    ("streaming_status", "expected_finish_reason"),
    [
        pytest.param(StreamingStatus.STOP, GenerationFinishReason.STOP, id="stop"),
        pytest.param(StreamingStatus.TOOL_CALL_STOP, GenerationFinishReason.TOOL_CALL, id="tool_call_stop"),
    ],
)
def test_terminate_finish_reason_by_sampler(
    llm_model: OVConvertedModelSchema,
    streaming_status: StreamingStatus,
    expected_finish_reason: GenerationFinishReason,
    tokenizer: Tokenizer,
):
    model_path = llm_model.models_path
    prompt = "The Sun is yellow because"

    current_iter = 0
    num_iters = 10

    class TestStreamer(StreamerBase):
        def __init__(self):
            StreamerBase.__init__(self)

        def write(self, token_id) -> StreamingStatus:
            nonlocal current_iter
            current_iter += 1
            return StreamingStatus.RUNNING if current_iter != num_iters else streaming_status

        def end(self):
            pass

    tokenized_input = tokenizer.encode(prompt)
    static_cpu_model = LLMPipeline(
        model_path,
        "CPU",
        get_default_llm_properties(),
        ATTENTION_BACKEND="SDPA",
    )

    encoded_results = static_cpu_model.generate(
        tokenized_input,
        max_new_tokens=1000,
        ignore_eos=True,
        streamer=TestStreamer(),
    )

    assert len(encoded_results.tokens[0]) == num_iters
    assert encoded_results.finish_reasons == [expected_finish_reason]


# FIXME: Known problem, output differs from stateful pipeline starting from 3rd prompt!
@pytest.mark.skip(reason="JIRA-144780: Output differs from stateful pipeline")
@pytest.mark.parametrize("llm_model", MODELS_LIST, indirect=True)
@pytest.mark.parametrize("npu_config", PIPELINE_CONFIGS, indirect=True)
def test_chat_generation(
    ov_model: LLMPipeline,
    npu_model: LLMPipeline,
):
    def generate_with_chat_history(pipe: LLMPipeline, questions: list[str]) -> ChatHistory:
        chat_history = ChatHistory()
        for question in questions:
            chat_history.append({"role": "user", "content": question})
            decoded_results = pipe.generate(chat_history, max_new_tokens=50, do_sample=False)
            chat_history.append({"role": "assistant", "content": decoded_results.texts[0]})
        return chat_history

    questions = ["1+1=", "What is the previous answer?", "Why is the Sun yellow?", "What was my first question?"]

    chat_history_stateful = generate_with_chat_history(ov_model, questions)
    messages_stateful = chat_history_stateful.get_messages()
    chat_history_static = generate_with_chat_history(npu_model, questions)
    messages_static = chat_history_static.get_messages()
    assert messages_stateful == messages_static, f"CPU output:\n{messages_stateful}\nNPU output:\n{messages_static}"


@pytest.mark.parametrize("llm_model", MODELS_LIST, indirect=True)
@pytest.mark.parametrize("npu_config", PIPELINE_CONFIGS, indirect=True)
def test_readonly_input_tensor(npu_model: LLMPipeline):
    input_ids = np.array([[1, 4, 42]], dtype=np.int64)
    input_ids.flags.writeable = False

    attention_mask = np.array([[1, 1, 1]], dtype=np.int64)
    attention_mask.flags.writeable = False

    inputs_ov = TokenizedInputs(ov.Tensor(input_ids), ov.Tensor(attention_mask))
    npu_model.generate(inputs_ov, max_new_tokens=5)

    readonly_tensor = ov.Tensor(input_ids)
    npu_model.generate(readonly_tensor, max_new_tokens=5)


# The NPU PA front-end on CPU: NPUW_PA routes LLMPipeline on NPU to the
# continuous batching pipeline, whose PA model the front-end runs. NPU_USE_NPUW defaults to YES there.
NPUW_PA_CONFIG: dict = {"NPUW_PA": "YES", "NPUW_DEVICES": "CPU", "NPUW_F16IC": "NO"}

# A batch of two prompts, which only the continuous batching route accepts on NPU.
NPUW_PA_PROMPTS: list[str] = ["What is OpenVINO?", "Why do LLM servers batch requests?"]


def npuw_pa_greedy() -> GenerationConfig:
    # A few tokens are enough to check the route, and each one is slow on the emulated NPUW.
    config = get_greedy()
    config.max_new_tokens = 8
    return config


@pytest.mark.parametrize("llm_model", MODELS_LIST, indirect=True)
@pytest.mark.parametrize(
    "npuw_pa_config",
    [
        pytest.param(NPUW_PA_CONFIG, id="top_level"),
        pytest.param({"NPU_USE_NPUW": "YES", "DEVICE_PROPERTIES": {"NPU": NPUW_PA_CONFIG}}, id="device_properties"),
        pytest.param(
            {"NPU_USE_NPUW": "YES", "MODEL_PROPERTIES": {"language_model": NPUW_PA_CONFIG}}, id="model_properties"
        ),
    ],
)
def test_npuw_pa_runs_through_continuous_batching(
    llm_model: OVConvertedModelSchema, ov_model: LLMPipeline, npuw_pa_config: dict
):
    npu_pipe = LLMPipeline(llm_model.models_path, "NPU", **(npuw_pa_config | get_default_llm_properties()))

    ref_out = ov_model.generate(NPUW_PA_PROMPTS, npuw_pa_greedy())
    actual_out = npu_pipe.generate(NPUW_PA_PROMPTS, npuw_pa_greedy())

    assert ref_out.texts == actual_out.texts


@pytest.mark.parametrize("llm_model", MODELS_LIST, indirect=True)
def test_npuw_pa_off_keeps_the_stateful_pipeline(llm_model: OVConvertedModelSchema):
    npu_pipe = LLMPipeline(llm_model.models_path, "NPU", **(DEFAULT_CONFIG | {"NPUW_PA": "NO"}))

    with pytest.raises(RuntimeError, match="batch size"):
        npu_pipe.generate(NPUW_PA_PROMPTS, npuw_pa_greedy())


@pytest.mark.parametrize("llm_model", MODELS_LIST, indirect=True)
@pytest.mark.parametrize(
    "properties, with_draft, message",
    [
        pytest.param(
            NPUW_PA_CONFIG | {"ATTENTION_BACKEND": "SDPA"},
            False,
            "NPUW_PA=YES needs ATTENTION_BACKEND=PA",
            id="sdpa_backend",
        ),
        pytest.param(NPUW_PA_CONFIG, True, "NPUW_PA=YES does not support speculative decoding", id="draft_model"),
        pytest.param(NPUW_PA_CONFIG | {"NPUW_PA": "MAYBE"}, False, "'NPUW_PA' must be 'YES' or 'NO'", id="bad_value"),
        pytest.param(
            NPUW_PA_CONFIG | {"NPU_USE_NPUW": "NO"},
            False,
            "NPUW_PA=YES runs on NPUW, but NPU_USE_NPUW is NO",
            id="npuw_off",
        ),
        pytest.param(
            DEFAULT_CONFIG | {"ATTENTION_BACKEND": "PA"},
            False,
            "ATTENTION_BACKEND=PA on NPU needs NPUW_PA=YES",
            id="pa_backend_without_npuw_pa",
        ),
        pytest.param(
            DEFAULT_CONFIG | {"scheduler_config": SchedulerConfig()},
            False,
            "scheduler config on NPU needs NPUW_PA=YES",
            id="scheduler_config_without_npuw_pa",
        ),
    ],
)
def test_npuw_pa_rejects_conflicting_properties(
    llm_model: OVConvertedModelSchema, properties: dict, with_draft: bool, message: str
):
    if with_draft:
        properties = properties | {
            "draft_model": draft_model(llm_model.models_path, "CPU", **get_default_llm_properties())
        }
    with pytest.raises(RuntimeError, match=message):
        LLMPipeline(llm_model.models_path, "NPU", **properties)


# The inputs of a model with paged attention in its own NPU kernel. A refusal happens before the NPU compiles the model,
# so no NPU and no kernel are needed.
NPU_PAGED_KERNEL_INPUTS: dict = {
    "input_ids": (ov.Type.i64, [8]),
    "position_ids": (ov.Type.i64, [8]),
    "past_lens": (ov.Type.i32, [1]),
    "subsequence_begins": (ov.Type.i32, [2]),
    "block_indices": (ov.Type.i32, [2]),
    "block_indices_begins": (ov.Type.i32, [2]),
    "max_context_len": (ov.Type.i32, []),
    "key_cache.0": (ov.Type.f16, [2, 1, 128, 1]),
    "value_cache.0": (ov.Type.f16, [2, 1, 1, 1]),
    "sampled_tokens_indices": (ov.Type.i64, [1]),
}


def save_npu_paged_kernel_model(
    models_path: Path, out: Path, input_changes: dict, version: int | None, model_file: str = "openvino_model.xml"
):
    for file in Path(models_path).iterdir():
        if file.name.startswith(("openvino_tokenizer", "openvino_detokenizer", "tokenizer", "config", "generation")):
            shutil.copy(file, out / file.name)
    parameters = []
    changes = dict(input_changes)
    logits_type = changes.pop("logits_type", np.float32)
    for name, port in (NPU_PAGED_KERNEL_INPUTS | changes).items():
        if port is None:  # the model lacks this input
            continue
        element_type, shape = port
        parameter = ov.opset13.parameter(ov.PartialShape(shape), element_type, name=name)
        parameter.output(0).set_names({name})
        parameters.append(parameter)
    logits = ov.opset13.constant(np.zeros((1, 1, 16), logits_type)).output(0)
    logits.set_names({"logits"})
    model = ov.Model([ov.opset13.result(logits, name="logits")], parameters, "npu_paged_kernel")
    model.set_rt_info(False, ["npu_paged_kernel", "prefix_caching"])
    if version is not None:
        model.set_rt_info(version, ["npu_paged_kernel", "version"])
    ov.serialize(model, out / model_file)


def sparse_attention_config() -> SchedulerConfig:
    config = SchedulerConfig()
    config.enable_prefix_caching = False
    config.use_sparse_attention = True
    return config


@pytest.mark.parametrize("llm_model", MODELS_LIST, indirect=True)
@pytest.mark.parametrize(
    "input_changes, version, properties, message",
    [
        pytest.param({}, None, {"NPU_USE_NPUW": "NO"}, "interface version 0", id="no_version"),
        pytest.param({}, 2, {"NPU_USE_NPUW": "NO"}, "interface version 2", id="other_version"),
        pytest.param({}, 1, {}, "set NPU_USE_NPUW=NO", id="npuw_not_off"),
        pytest.param(
            {"extra": (ov.Type.i32, [1])},
            1,
            {"NPU_USE_NPUW": "NO"},
            "does not fill the input extra",
            id="unknown_input",
        ),
        pytest.param(
            {"token_type_ids": (ov.Type.i64, [8, 1])},
            1,
            {"NPU_USE_NPUW": "NO"},
            "does not fill the input token_type_ids",
            id="input_of_another_route",
        ),
        pytest.param(
            {"sampled_tokens_indices": (ov.Type.i64, [2])},
            1,
            {"NPU_USE_NPUW": "NO"},
            "sampled_tokens_indices .* must be i64",
            id="two_logits_rows",
        ),
        pytest.param(
            {"key_cache.0": (ov.Type.f16, [2, 1, 0, 1])},
            1,
            {"NPU_USE_NPUW": "NO"},
            "key_cache.0 .* must be static",
            id="zero_block_size",
        ),
        pytest.param(
            {"past_lens": None},
            1,
            {"NPU_USE_NPUW": "NO"},
            "'past_lens' is not found",
            id="missing_input",
        ),
        pytest.param(
            {"input_ids": (ov.Type.i64, [4])},
            1,
            {"NPU_USE_NPUW": "NO"},
            "input_ids .* hold at least 8",
            id="short_input_ids",
        ),
        pytest.param(
            {"past_lens": (ov.Type.i32, [1, 1])},
            1,
            {"NPU_USE_NPUW": "NO"},
            "past_lens .* of rank 1",
            id="past_lens_rank",
        ),
        pytest.param(
            {"max_context_len": (ov.Type.i32, [1])},
            1,
            {"NPU_USE_NPUW": "NO"},
            "max_context_len .* of rank 0",
            id="max_context_len_rank",
        ),
        pytest.param(
            {"logits_type": np.float16},
            1,
            {"NPU_USE_NPUW": "NO"},
            "must return f32 logits",
            id="f16_logits",
        ),
        pytest.param(
            {},
            1,
            {"NPU_USE_NPUW": "NO", "scheduler_config": sparse_attention_config()},
            "only enable_prefix_caching",
            id="sparse_attention",
        ),
        pytest.param(
            {},
            1,
            {"NPU_USE_NPUW": "NO", "prompt_lookup": True},
            "Speculative decoding is not supported",
            id="prompt_lookup",
        ),
    ],
)
def test_npu_paged_kernel_refusals(
    llm_model: OVConvertedModelSchema,
    tmp_path: Path,
    input_changes: dict,
    version: int | None,
    properties: dict,
    message: str,
):
    save_npu_paged_kernel_model(llm_model.models_path, tmp_path, input_changes, version)
    with pytest.raises(RuntimeError, match=message):
        LLMPipeline(tmp_path, "NPU", **properties)


@pytest.mark.parametrize("llm_model", MODELS_LIST, indirect=True)
@pytest.mark.parametrize(
    "input_changes, message",
    [
        pytest.param({"input_ids": (ov.Type.i64, [8])}, "does not fill the input input_ids", id="input_ids"),
        pytest.param({"inputs_embeds": None}, "'inputs_embeds' is not found", id="missing_inputs_embeds"),
        pytest.param({"inputs_embeds": (ov.Type.f32, [4, 4])}, "inputs_embeds .* hold at least 8", id="short_embeds"),
        pytest.param({"inputs_embeds": (ov.Type.f32, [8])}, "inputs_embeds .* of rank 2", id="embeds_rank"),
        pytest.param(
            {"per_layer_inputs": (ov.Type.f32, [4, 1, 1, 4])},
            "per_layer_inputs .* hold at least 8",
            id="short_per_layer_inputs",
        ),
    ],
)
def test_npu_paged_kernel_vlm_refusals(
    llm_model: OVConvertedModelSchema, tmp_path: Path, input_changes: dict, message: str
):
    embeddings_route = {"input_ids": None, "inputs_embeds": (ov.Type.f32, [8, 4])} | input_changes
    save_npu_paged_kernel_model(llm_model.models_path, tmp_path, embeddings_route, 1, "openvino_language_model.xml")
    with pytest.raises(RuntimeError, match=message):
        VLMPipeline(tmp_path, "NPU", NPU_USE_NPUW="NO")


@pytest.mark.parametrize("llm_model", MODELS_LIST, indirect=True)
def test_npu_paged_kernel_is_refused_by_continuous_batching_pipeline(llm_model: OVConvertedModelSchema, tmp_path: Path):
    save_npu_paged_kernel_model(llm_model.models_path, tmp_path, {}, 1)
    with pytest.raises(RuntimeError, match="LLMPipeline and VLMPipeline only"):
        ContinuousBatchingPipeline(tmp_path, SchedulerConfig(), "NPU")


# A CPU main model with an NPU draft model stays on stateful speculative decoding with an explicit
# ATTENTION_BACKEND=PA (llm_bench sets it): the NPUW_PA checks apply only to a main model on NPU.
@pytest.mark.parametrize("llm_model", MODELS_LIST, indirect=True)
def test_cpu_main_with_npu_draft_keeps_the_stateful_pipeline(llm_model: OVConvertedModelSchema, ov_model: LLMPipeline):
    draft = draft_model(llm_model.models_path, "NPU", **get_npu_llm_properties_for_test())
    pipe = LLMPipeline(
        llm_model.models_path,
        "CPU",
        **(get_default_llm_properties() | {"ATTENTION_BACKEND": "PA"}),
        draft_model=draft,
    )

    prompt = NPUW_PA_PROMPTS[:1]
    assert pipe.generate(prompt, npuw_pa_greedy()).texts == ov_model.generate(prompt, npuw_pa_greedy()).texts

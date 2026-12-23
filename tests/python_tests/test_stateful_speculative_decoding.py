# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import pytest
import numpy as np

from pathlib import Path

import openvino as ov
import openvino_genai as ov_genai

from utils.constants import get_default_llm_properties
from utils.hugging_face import (
    download_and_convert_model,
    generate_and_save_gemma4_mtp_assistant_model,
    run_hugging_face,
)
from test_vlm_pipeline import _get_ov_model
from utils.comparation import compare_generation_results
from utils.ov_genai_pipelines import convert_decoded_results_to_generation_result

def get_npu_llm_properties_for_test():
    config = get_default_llm_properties()
    config["NPUW_DEVICES"] = "CPU"
    config["GENERATE_HINT"] = "BEST_PERF"
    return config

models_and_input = [
    ("HuggingFaceTB/SmolLM2-360M-Instruct", "HuggingFaceTB/SmolLM2-135M-Instruct", "Alan Turing was a")]
devices = [
    # FIXME: add 'CPU' and 'GPU' cases in future
    ('CPU', 'NPU'),
    ('NPU', 'CPU'),
    ('NPU', 'NPU')
]
@pytest.mark.parametrize("main_model,draft_model,prompt", models_and_input)
@pytest.mark.parametrize("main_device,draft_device", devices)
def test_string_inputs(main_model, main_device, draft_model, draft_device, prompt):
    # Download and convert model:
    main_model_schema = download_and_convert_model(main_model)
    main_opt_model = main_model_schema.opt_model
    main_hf_tokenizer = main_model_schema.hf_tokenizer
    main_model_path = main_model_schema.models_path
    draft_model_path = download_and_convert_model(draft_model).models_path

    # Create OpenVINO GenAI pipeline:
    draft_config = get_npu_llm_properties_for_test() \
                       if (draft_device == "NPU") else \
                   get_default_llm_properties()
    ov_draft_model = ov_genai.draft_model(draft_model_path, draft_device, **draft_config)

    main_config = get_npu_llm_properties_for_test() \
                      if (main_device == "NPU") else \
                  get_default_llm_properties()
    ov_pipe = ov_genai.LLMPipeline(main_model_path, main_device, main_config, draft_model=ov_draft_model)

    # Run reference HF model:
    ov_generation_config = ov_genai.GenerationConfig(max_new_tokens=20)
    main_hf_tokenizer.add_special_tokens({'pad_token': '[PAD]'})
    ref_gen_results = run_hugging_face(main_opt_model, main_hf_tokenizer, [prompt], ov_generation_config)  

    # Run OpenVINO GenAI pipeline:
    ov_decoded_results = ov_pipe.generate([prompt], ov_generation_config)
    ov_gen_results = convert_decoded_results_to_generation_result(ov_decoded_results, 1, 1, False)

    # Run OpenVINO GenAI pipeline with ChatHistory:
    chat_history = ov_genai.ChatHistory([{ "role": "user", "content": prompt }])
    ov_chat_history_decoded_results = ov_pipe.generate(chat_history, ov_generation_config)
    ov_chat_history_gen_results = convert_decoded_results_to_generation_result(ov_chat_history_decoded_results, 1, 1, False)

    # Compare results:
    compare_generation_results([prompt], ref_gen_results, ov_gen_results, ov_generation_config)
    compare_generation_results([prompt], ref_gen_results, ov_chat_history_gen_results, ov_generation_config)


def test_perf_metrics():
    import time
    start_time = time.perf_counter()
    model_id = "optimum-intel-internal-testing/tiny-random-gemma2"
    model_path = download_and_convert_model(model_id).models_path

    # Create OpenVINO GenAI pipeline:
    ov_draft_model = ov_genai.draft_model(model_path, "NPU", **get_npu_llm_properties_for_test())
    ov_pipe = ov_genai.LLMPipeline(model_path, "NPU", get_npu_llm_properties_for_test(), draft_model=ov_draft_model)

    prompt = 'table is made of'
    generation_config = ov_genai.GenerationConfig(do_sample=False, max_new_tokens=20, ignore_eos=True, num_assistant_tokens=5)
    perf_metrics = ov_pipe.generate([prompt], generation_config).perf_metrics
    total_time = (time.perf_counter() - start_time) * 1000

    # Check that load time is adequate.
    load_time = perf_metrics.get_load_time()
    assert load_time > 0 and load_time < total_time

    # Check that num input and generated tokens are adequate.
    num_generated_tokens = perf_metrics.get_num_generated_tokens()
    assert num_generated_tokens > 0 and num_generated_tokens <= generation_config.max_new_tokens

    num_input_tokens = perf_metrics.get_num_input_tokens()
    assert num_input_tokens > 0 and num_input_tokens <= len(prompt)

    mean_ttft, std_ttft = perf_metrics.get_ttft()
    assert (mean_ttft, std_ttft) == (perf_metrics.get_ttft().mean, perf_metrics.get_ttft().std)
    assert mean_ttft > 0 and mean_ttft < 1000.0

    raw_metrics = perf_metrics.raw_metrics
    durations = np.array(raw_metrics.m_durations) / 1000
    # Check that prefill is not included in durations for TPOT calculation.
    # For the very long prompt prefill is slow and TTFT is much larger than any other token generation duration.
    assert np.all(mean_ttft > durations)

    mean_tpot, std_tpot = perf_metrics.get_tpot()
    assert (mean_tpot, std_tpot) == (perf_metrics.get_tpot().mean, perf_metrics.get_tpot().std)
    assert mean_tpot > 0 and mean_ttft < 1000.0

    mean_throughput, std_throughput = perf_metrics.get_throughput()
    assert (mean_throughput, std_throughput) == (perf_metrics.get_throughput().mean, perf_metrics.get_throughput().std)
    assert mean_throughput > 0 and mean_throughput < 20000.0

    mean_gen_duration, std_gen_duration = perf_metrics.get_generate_duration()
    assert (mean_gen_duration, std_gen_duration) == (perf_metrics.get_generate_duration().mean, perf_metrics.get_generate_duration().std)
    assert mean_gen_duration > 0 and load_time + mean_gen_duration < total_time
    assert std_gen_duration == 0

    mean_tok_duration, std_tok_duration = perf_metrics.get_tokenization_duration()
    assert (mean_tok_duration, std_tok_duration) == (perf_metrics.get_tokenization_duration().mean, perf_metrics.get_tokenization_duration().std)
    assert mean_tok_duration > 0 and mean_tok_duration < mean_gen_duration
    assert std_tok_duration == 0

    mean_detok_duration, std_detok_duration = perf_metrics.get_detokenization_duration()
    assert (mean_detok_duration, std_detok_duration) == (perf_metrics.get_detokenization_duration().mean, perf_metrics.get_detokenization_duration().std)
    assert mean_detok_duration > 0 and mean_detok_duration < mean_gen_duration
    assert std_detok_duration == 0

    # assert that calculating statistics manually from the raw counters we get the same restults as from PerfMetrics
    assert np.allclose(mean_tpot, np.mean(durations))
    assert np.allclose(std_tpot, np.std(durations), atol=0.00002)

    raw_dur = np.array(raw_metrics.generate_durations) / 1000
    assert np.allclose(mean_gen_duration, np.mean(raw_dur))
    assert np.allclose(std_gen_duration, np.std(raw_dur))

    raw_dur = np.array(raw_metrics.tokenization_durations) / 1000
    assert np.allclose(mean_tok_duration, np.mean(raw_dur))
    assert np.allclose(std_tok_duration, np.std(raw_dur))

    raw_dur = np.array(raw_metrics.detokenization_durations) / 1000
    assert np.allclose(mean_detok_duration, np.mean(raw_dur))
    assert np.allclose(std_detok_duration, np.std(raw_dur))

    assert len(raw_metrics.m_times_to_first_token) > 0
    assert len(raw_metrics.m_batch_sizes) > 0
    assert len(raw_metrics.m_durations) > 0

def test_extended_perf_metrics():
    import time
    start_time = time.perf_counter()
    model_id : str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    model_path = download_and_convert_model(model_id).models_path

    ov_draft_model = ov_genai.draft_model(model_path, "NPU", **get_npu_llm_properties_for_test())
    ov_pipe = ov_genai.LLMPipeline(model_path, "NPU", get_npu_llm_properties_for_test(), draft_model=ov_draft_model)

    generation_config = ov_genai.GenerationConfig(do_sample=False, max_new_tokens=20, ignore_eos=True, num_assistant_tokens=5)
    extended_perf_metrics = ov_pipe.generate(["Why is the Sun yellow?"], generation_config).extended_perf_metrics
    total_time = (time.perf_counter() - start_time) * 1000

    assert extended_perf_metrics is not None
    assert extended_perf_metrics.main_model_metrics is not None
    assert extended_perf_metrics.draft_model_metrics is not None

    assert extended_perf_metrics.get_num_accepted_tokens() > 0

    num_generated_tokens_main = extended_perf_metrics.main_model_metrics.get_num_generated_tokens()
    assert num_generated_tokens_main > 0 and num_generated_tokens_main <= generation_config.max_new_tokens

    num_generated_tokens_draft = extended_perf_metrics.draft_model_metrics.get_num_generated_tokens()
    # As Stateful Speculative Decoding pipeline is dynamically adjusting its number of candidates at
    # each step, here we check that generated tokens is less than upper candidates limit multiplied by
    # maximum number of generated tokens.
    assert num_generated_tokens_draft > 0 and \
        num_generated_tokens_draft < ((generation_config.max_new_tokens - 1) * \
                                      generation_config.num_assistant_tokens * 2 + 1)

    total_iteration_number_main = len(extended_perf_metrics.main_model_metrics.raw_metrics.m_durations)
    assert total_iteration_number_main > 0 and total_iteration_number_main <= generation_config.max_new_tokens

    total_iteration_number_draft = len(extended_perf_metrics.draft_model_metrics.raw_metrics.m_durations)
    assert total_iteration_number_draft > 0 and \
        total_iteration_number_draft < ((generation_config.max_new_tokens - 1) * \
                                       generation_config.num_assistant_tokens * 2 + 1)

    for model_metrics in [extended_perf_metrics.main_model_metrics, extended_perf_metrics.draft_model_metrics]:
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


def test_perf_metrics_reset_between_generate_calls():
    """Perf metrics of each generate() call must not include the previous calls."""
    main_model, draft_model, prompt = models_and_input[0]
    main_model_path = download_and_convert_model(main_model).models_path
    draft_model_path = download_and_convert_model(draft_model).models_path

    ov_draft_model = ov_genai.draft_model(draft_model_path, "NPU", **get_npu_llm_properties_for_test())
    ov_pipe = ov_genai.LLMPipeline(
        main_model_path, "NPU", get_npu_llm_properties_for_test(), draft_model=ov_draft_model
    )
    generation_config = ov_genai.GenerationConfig(max_new_tokens=5, ignore_eos=True, num_assistant_tokens=5)

    def generate_and_count() -> dict:
        results = ov_pipe.generate([prompt], generation_config)
        raw_metrics = results.perf_metrics.raw_metrics
        extended_perf_metrics = results.extended_perf_metrics
        assert np.isclose(
            extended_perf_metrics.get_generate_duration().mean,
            extended_perf_metrics.raw_metrics.generate_durations[0] / 1000,
        )
        return {
            "tokenization": len(raw_metrics.tokenization_durations),
            "detokenization": len(raw_metrics.detokenization_durations),
            "generated": results.perf_metrics.get_num_generated_tokens(),
            "sd_iterations": len(extended_perf_metrics.raw_metrics.m_batch_sizes),
            "main_iterations": len(extended_perf_metrics.main_model_metrics.raw_metrics.m_durations),
            "draft_iterations": len(extended_perf_metrics.draft_model_metrics.raw_metrics.m_durations),
        }

    first = generate_and_count()
    second = generate_and_count()
    assert first["tokenization"] == 1 and first["detokenization"] == 1
    assert first["generated"] <= generation_config.max_new_tokens
    assert second == first


# assistant model is randomly generated from the target model
gemma4_mtp_models_and_input = [
    (
        "optimum-intel-internal-testing/tiny-random-gemma4",
        "OpenVINO is",
    )
]

gemma4_mtp_devices = [("CPU", "CPU")]


@pytest.fixture(params=gemma4_mtp_models_and_input)
def gemma4_mtp_model_input(request):
    return request.param


@pytest.fixture(params=gemma4_mtp_devices)
def gemma4_mtp_device_pair(request):
    return request.param


@pytest.fixture
def gemma4_mtp_target_model_schema(gemma4_mtp_model_input):
    target_model, _ = gemma4_mtp_model_input
    target_model_schema = download_and_convert_model(target_model)
    return target_model_schema


@pytest.fixture
def gemma4_mtp_draft_model_path(gemma4_mtp_target_model_schema):
    return generate_and_save_gemma4_mtp_assistant_model(
        gemma4_mtp_target_model_schema.models_path,
    )


@pytest.fixture
def gemma4_mtp_pipeline(gemma4_mtp_target_model_schema, gemma4_mtp_draft_model_path, gemma4_mtp_device_pair):
    target_device, draft_device = gemma4_mtp_device_pair
    ov_draft_model = ov_genai.draft_model(gemma4_mtp_draft_model_path, draft_device)

    target_config = get_default_llm_properties()
    ov_pipe = ov_genai.LLMPipeline(
        gemma4_mtp_target_model_schema.models_path,
        target_device,
        target_config,
        draft_model=ov_draft_model,
        ATTENTION_BACKEND="SDPA",
    )
    return ov_pipe


def test_gemma4_mtp_string_inputs(gemma4_mtp_pipeline, gemma4_mtp_target_model_schema, gemma4_mtp_model_input):
    _, prompt = gemma4_mtp_model_input
    generation_config = ov_genai.GenerationConfig(do_sample=False, max_new_tokens=20, num_assistant_tokens=3)
    ref_gen_results = run_hugging_face(
        gemma4_mtp_target_model_schema.opt_model,
        gemma4_mtp_target_model_schema.hf_tokenizer,
        [prompt],
        generation_config,
    )

    ov_decoded_results = gemma4_mtp_pipeline.generate([prompt], generation_config)
    ov_gen_results = convert_decoded_results_to_generation_result(ov_decoded_results, 1, 1, False)

    chat_history = ov_genai.ChatHistory([{"role": "user", "content": prompt}])
    ov_chat_history_decoded_results = gemma4_mtp_pipeline.generate(chat_history, generation_config)
    ov_chat_history_gen_results = convert_decoded_results_to_generation_result(
        ov_chat_history_decoded_results,
        1,
        1,
        False,
    )

    compare_generation_results([prompt], ref_gen_results, ov_gen_results, generation_config)
    compare_generation_results([prompt], ref_gen_results, ov_chat_history_gen_results, generation_config)


def test_gemma4_mtp_tokenized_inputs(gemma4_mtp_pipeline, gemma4_mtp_target_model_schema, gemma4_mtp_model_input):
    _, prompt = gemma4_mtp_model_input
    generation_config = ov_genai.GenerationConfig(
        do_sample=False,
        max_new_tokens=20,
        num_assistant_tokens=3,
        apply_chat_template=False,
    )
    tokenized = gemma4_mtp_target_model_schema.hf_tokenizer(prompt, return_tensors="np")
    tokenized_inputs = ov_genai.TokenizedInputs(
        ov.Tensor(tokenized["input_ids"].astype(np.int64)),
        ov.Tensor(tokenized["attention_mask"].astype(np.int64)),
    )

    ov_string_results = gemma4_mtp_pipeline.generate([prompt], generation_config)
    ov_string_gen_results = convert_decoded_results_to_generation_result(ov_string_results, 1, 1, False)

    ov_encoded_results = gemma4_mtp_pipeline.generate(tokenized_inputs, generation_config)
    ov_result = ov_genai.GenerationResult()
    ov_result.m_generation_ids = [
        gemma4_mtp_target_model_schema.hf_tokenizer.decode(ov_encoded_results.tokens[0], skip_special_tokens=True)
    ]
    ov_gen_results = [ov_result]

    compare_generation_results([prompt], ov_string_gen_results, ov_gen_results, generation_config)


def test_gemma4_mtp_perf_metrics(gemma4_mtp_pipeline, gemma4_mtp_model_input):
    _, prompt = gemma4_mtp_model_input
    generation_config = ov_genai.GenerationConfig(
        do_sample=False,
        max_new_tokens=20,
        ignore_eos=True,
        num_assistant_tokens=3,
    )

    def generate_and_validate():
        extended_perf_metrics = gemma4_mtp_pipeline.generate([prompt], generation_config).extended_perf_metrics

        assert extended_perf_metrics is not None
        assert extended_perf_metrics.main_model_metrics is not None
        assert extended_perf_metrics.draft_model_metrics is not None

        num_main_generated = extended_perf_metrics.main_model_metrics.get_num_generated_tokens()
        num_draft_generated = extended_perf_metrics.draft_model_metrics.get_num_generated_tokens()
        assert num_main_generated > 0 and num_main_generated <= generation_config.max_new_tokens
        assert num_draft_generated >= 0

        num_accepted = extended_perf_metrics.get_num_accepted_tokens()
        assert num_accepted >= 0
        assert num_accepted <= num_draft_generated, (
            "Inconsistent extended perf metrics: accepted tokens exceed draft-generated tokens "
            f"(accepted={num_accepted}, draft_generated={num_draft_generated})"
        )
        num_draft_tokens = extended_perf_metrics.get_num_draft_tokens()
        num_draft_processed = extended_perf_metrics.get_num_draft_processed_tokens()
        assert num_draft_processed == num_draft_generated
        assert num_draft_processed >= num_draft_tokens
        if num_draft_tokens > 0:
            assert np.isclose(
                extended_perf_metrics.get_draft_processed_to_candidate_ratio(),
                num_draft_processed / num_draft_tokens,
            )
        duration_ratio = extended_perf_metrics.get_draft_to_main_inference_duration_ratio()
        assert np.isfinite(duration_ratio) and duration_ratio >= 0

        target_iterations = len(extended_perf_metrics.main_model_metrics.raw_metrics.m_durations)
        draft_iterations = len(extended_perf_metrics.draft_model_metrics.raw_metrics.m_durations)
        assert target_iterations > 0 and target_iterations <= generation_config.max_new_tokens
        assert draft_iterations > 0

        return {
            "main_iterations": target_iterations,
            "draft_iterations": draft_iterations,
            "main_generated": num_main_generated,
            "draft_generated": num_draft_generated,
            "accepted": num_accepted,
        }

    first = generate_and_validate()
    second = generate_and_validate()
    assert second == first, (
        "Per-model perf metrics accumulate across generate() calls instead of being reset. "
        f"first={first}, second={second}"
    )


QWEN38_FLASH_NEXT_MODEL_ID = "optimum-intel-internal-testing/tiny-random-qwen38-flash-next"
QWEN38_FLASH_NEXT_PROMPT = "OpenVINO is"


@pytest.fixture(scope="module")
def qwen38_flash_next_mtp_model_path(request) -> Path:
    model_path = Path(_get_ov_model(QWEN38_FLASH_NEXT_MODEL_ID))
    assert (model_path / "openvino_mtp_model.xml").is_file(), "Qwen3.5/8 export must include the MTP draft model"
    return model_path


@pytest.fixture(scope="module")
def qwen38_flash_next_mtp_llm_pipe(qwen38_flash_next_mtp_model_path: Path) -> ov_genai.LLMPipeline:
    return ov_genai.LLMPipeline(
        qwen38_flash_next_mtp_model_path,
        "CPU",
        get_default_llm_properties(),
        draft_model=ov_genai.draft_model(qwen38_flash_next_mtp_model_path, "CPU"),
    )


@pytest.fixture(scope="module")
def qwen38_flash_next_mtp_cb_pipe(qwen38_flash_next_mtp_model_path: Path) -> ov_genai.ContinuousBatchingPipeline:
    return ov_genai.ContinuousBatchingPipeline(
        qwen38_flash_next_mtp_model_path,
        ov_genai.SchedulerConfig(),
        "CPU",
        get_default_llm_properties() | {"draft_model": ov_genai.draft_model(qwen38_flash_next_mtp_model_path, "CPU")},
    )


def assert_mtp_draft_was_used(extended_perf_metrics) -> None:
    assert extended_perf_metrics is not None
    assert extended_perf_metrics.draft_model_metrics is not None
    assert extended_perf_metrics.draft_model_metrics.get_num_generated_tokens() > 0
    assert extended_perf_metrics.get_num_draft_tokens() > 0


@pytest.mark.xfail(reason="CVS-201663")
def test_qwen38_flash_next_mtp_llm_pipeline(qwen38_flash_next_mtp_llm_pipe: ov_genai.LLMPipeline):
    generation_config = ov_genai.GenerationConfig(
        do_sample=False, max_new_tokens=10, ignore_eos=True, num_assistant_tokens=3
    )

    results = qwen38_flash_next_mtp_llm_pipe.generate([QWEN38_FLASH_NEXT_PROMPT], generation_config)
    assert len(results.texts) == 1
    assert_mtp_draft_was_used(results.extended_perf_metrics)

    chat_history = ov_genai.ChatHistory([{"role": "user", "content": QWEN38_FLASH_NEXT_PROMPT}])
    chat_results = qwen38_flash_next_mtp_llm_pipe.generate(chat_history, generation_config)
    assert len(chat_results.texts) == 1
    assert_mtp_draft_was_used(chat_results.extended_perf_metrics)


def test_qwen38_flash_next_mtp_cb_generate(qwen38_flash_next_mtp_cb_pipe: ov_genai.ContinuousBatchingPipeline):
    generation_config = ov_genai.GenerationConfig(
        do_sample=False, max_new_tokens=10, ignore_eos=True, num_assistant_tokens=3
    )

    results = qwen38_flash_next_mtp_cb_pipe.generate([QWEN38_FLASH_NEXT_PROMPT], [generation_config])
    assert len(results) == 1
    assert len(results[0].m_generation_ids) == 1
    assert_mtp_draft_was_used(results[0].extended_perf_metrics)


def test_qwen38_flash_next_mtp_cb_add_request(qwen38_flash_next_mtp_cb_pipe: ov_genai.ContinuousBatchingPipeline):
    generation_config = ov_genai.GenerationConfig(
        do_sample=False, max_new_tokens=10, ignore_eos=True, num_assistant_tokens=3
    )

    handle = qwen38_flash_next_mtp_cb_pipe.add_request(0, QWEN38_FLASH_NEXT_PROMPT, generation_config)
    while qwen38_flash_next_mtp_cb_pipe.has_non_finished_requests():
        qwen38_flash_next_mtp_cb_pipe.step()

    assert handle.get_status() == ov_genai.GenerationStatus.FINISHED
    outputs = handle.read_all()
    assert len(outputs) == 1
    assert len(outputs[0].generated_ids) == generation_config.max_new_tokens


@pytest.mark.parametrize("requested", [{"top_logprobs": 1}, {"logprob_token_ids": [100, 200]}])
def test_gemma4_mtp_token_logprobs_rejected(gemma4_mtp_pipeline, gemma4_mtp_model_input, requested):
    _, prompt = gemma4_mtp_model_input
    # The config has no assisting generation parameters, so validate() accepts it.
    generation_config = ov_genai.GenerationConfig(max_new_tokens=4, **requested)
    with pytest.raises(RuntimeError, match="are not supported with assisting generation"):
        gemma4_mtp_pipeline.generate(prompt, generation_config=generation_config)


# Eagle3 specific tests
eagle3_models_and_input = [
    (
        "Qwen/Qwen3-1.7B",
        "AngelSlim/Qwen3-1.7B_eagle3",
        """Code:
def add(a, b):
    return a + b

Question: Can you please add 2 and 3
A:""",
    ),
    (
        "Qwen/Qwen3-1.7B",
        "AngelSlim/Qwen3-1.7B_eagle3",
        "What is the capital of Ireland?/no_think",
    ),
]

eagle3_devices = [("NPU", "NPU")]

# Tree search parameter configurations: (branching_factor, tree_depth, num_assistant_tokens)
# (0, 0, 0) means "use pipeline defaults" — do not set tree params in GenerationConfig.
eagle3_tree_params = [
    (0, 0, 0),  # default: pipeline uses ensure_tree_params_is_set() defaults (bf=2, td=4, nat=7)
    (4, 2, 7),  # topk: wide and shallow tree
    (1, 4, 4),  # top-1: linear chain, no branching
]


@pytest.mark.parametrize("target_model,draft_model,prompt", [eagle3_models_and_input[0]])
def test_eagle3_npu_cache_capacity(target_model, draft_model, prompt):
    target_model_path = download_and_convert_model(target_model).models_path
    draft_model_path = download_and_convert_model(draft_model).models_path
    npu_config = get_npu_llm_properties_for_test()
    npu_config.update({"MAX_PROMPT_LEN": 64, "MIN_RESPONSE_LEN": 64})
    ov_draft_model = ov_genai.draft_model(draft_model_path, "NPU", **npu_config)
    pipe = ov_genai.LLMPipeline(target_model_path, "NPU", **npu_config, draft_model=ov_draft_model)
    inputs = pipe.get_tokenizer().encode(prompt)
    remaining = 128 - inputs.input_ids.shape[1]
    assert remaining > 1

    for max_new_tokens in (remaining - 1, remaining):
        config = ov_genai.GenerationConfig(max_new_tokens=max_new_tokens, ignore_eos=True, do_sample=False)
        speculative = pipe.generate(inputs, config)
        assert len(speculative.tokens[0]) == max_new_tokens
        config.num_assistant_tokens = 0
        target_only = pipe.generate(inputs, config)
        assert speculative.tokens[0] == target_only.tokens[0]

    # A budget beyond capacity is only an upper bound: generation stops at capacity instead of failing.
    config = ov_genai.GenerationConfig(max_new_tokens=remaining + 1, ignore_eos=True, do_sample=False)
    overbudget = pipe.generate(inputs, config)
    assert len(overbudget.tokens[0]) == remaining

    # The prompt alone not fitting in the cache is the only unsatisfiable case.
    long_inputs = pipe.get_tokenizer().encode(prompt * 20)
    assert long_inputs.input_ids.shape[1] > 128
    with pytest.raises(RuntimeError, match="KV-Cache is full"):
        pipe.generate(long_inputs, ov_genai.GenerationConfig(max_new_tokens=1, ignore_eos=True, do_sample=False))


@pytest.mark.parametrize("target_model,draft_model,prompt", [eagle3_models_and_input[0]])
def test_eagle3_npu_prompt_at_cache_capacity(target_model, draft_model, prompt):
    target_model_path = download_and_convert_model(target_model).models_path
    draft_model_path = download_and_convert_model(draft_model).models_path
    npu_config = get_npu_llm_properties_for_test()
    npu_config.update({"MAX_PROMPT_LEN": 64, "MIN_RESPONSE_LEN": 0})
    draft = ov_genai.draft_model(draft_model_path, "NPU", **npu_config)
    pipe = ov_genai.LLMPipeline(target_model_path, "NPU", **npu_config, draft_model=draft)
    token_ids = pipe.get_tokenizer().encode(prompt * 20).input_ids.data
    assert token_ids.shape[1] >= 65

    for num_assistant_tokens in (0, 7):
        config = ov_genai.GenerationConfig(max_new_tokens=2, ignore_eos=True, do_sample=False,
                                           num_assistant_tokens=num_assistant_tokens)
        for length in (63, 64, 65):
            ids = np.ascontiguousarray(token_ids[:, :length], dtype=np.int64)
            inputs = ov_genai.TokenizedInputs(ov.Tensor(ids), ov.Tensor(np.ones_like(ids)))
            if length == 63:
                assert len(pipe.generate(inputs, config).tokens[0]) == 1
            else:
                with pytest.raises(RuntimeError, match="KV-Cache is full"):
                    pipe.generate(inputs, config)


@pytest.mark.parametrize("target_model,draft_model,prompt", [eagle3_models_and_input[0]])
def test_eagle3_single_token_does_not_require_draft_capacity(target_model, draft_model, prompt):
    target_model_path = download_and_convert_model(target_model).models_path
    draft_model_path = download_and_convert_model(draft_model).models_path
    npu_config = get_npu_llm_properties_for_test()
    draft = ov_genai.draft_model(draft_model_path, "NPU", **(npu_config | {"MAX_PROMPT_LEN": 64, "MIN_RESPONSE_LEN": 0}))
    pipe = ov_genai.LLMPipeline(target_model_path, "NPU", draft_model=draft,
                               **(npu_config | {"MAX_PROMPT_LEN": 128, "MIN_RESPONSE_LEN": 0}))
    token_ids = pipe.get_tokenizer().encode(prompt * 20).input_ids.data
    assert token_ids.shape[1] >= 127

    for length, max_new_tokens in ((64, 1), (127, 2)):
        ids = np.ascontiguousarray(token_ids[:, :length], dtype=np.int64)
        inputs = ov_genai.TokenizedInputs(ov.Tensor(ids), ov.Tensor(np.ones_like(ids)))
        config = ov_genai.GenerationConfig(max_new_tokens=max_new_tokens, ignore_eos=True, do_sample=False)
        assert len(pipe.generate(inputs, config).tokens[0]) == 1

    ids = np.ascontiguousarray(token_ids[:, :64], dtype=np.int64)
    inputs = ov_genai.TokenizedInputs(ov.Tensor(ids), ov.Tensor(np.ones_like(ids)))
    config = ov_genai.GenerationConfig(max_new_tokens=2, ignore_eos=True, do_sample=False)
    with pytest.raises(RuntimeError, match="KV-Cache is full"):
        pipe.generate(inputs, config)


@pytest.mark.parametrize("branching_factor,tree_depth,num_assistant_tokens", eagle3_tree_params)
@pytest.mark.parametrize("target_model,draft_model,prompt", eagle3_models_and_input)
@pytest.mark.parametrize("target_device,draft_device", eagle3_devices)
def test_eagle3_string_inputs(
    target_model, target_device, draft_model, draft_device, prompt, branching_factor, tree_depth, num_assistant_tokens
):
    """Test Eagle3 pipeline with string inputs on different device combinations"""
    # Download and convert models:
    target_model_schema = download_and_convert_model(target_model)
    target_opt_model = target_model_schema.opt_model
    target_hf_tokenizer = target_model_schema.hf_tokenizer
    target_model_path = target_model_schema.models_path
    draft_model_path = download_and_convert_model(draft_model).models_path

    # Create OpenVINO GenAI Eagle3 pipeline:
    use_default_tree_params = branching_factor == 0
    draft_config = get_npu_llm_properties_for_test() if (draft_device == "NPU") else get_default_llm_properties()
    if draft_device == "NPU" and not use_default_tree_params:
        draft_config.update(
            {
                "MAX_TREE_DEPTH": tree_depth,
                "MAX_BRANCHING_FACTOR": branching_factor,
                "MAX_ASSISTANT_TOKENS": num_assistant_tokens,
            }
        )
    ov_draft_model = ov_genai.draft_model(draft_model_path, draft_device, **draft_config)

    target_config = get_npu_llm_properties_for_test() if (target_device == "NPU") else get_default_llm_properties()
    ov_pipe = ov_genai.LLMPipeline(target_model_path, target_device, target_config, draft_model=ov_draft_model)

    # Run reference HF model:
    if use_default_tree_params:
        ov_generation_config = ov_genai.GenerationConfig(
            max_new_tokens=30,
            do_sample=False,
        )
    else:
        ov_generation_config = ov_genai.GenerationConfig(
            max_new_tokens=30,
            do_sample=False,
            branching_factor=branching_factor,
            tree_depth=tree_depth,
            num_assistant_tokens=num_assistant_tokens,
        )
    target_hf_tokenizer.add_special_tokens({"pad_token": "[PAD]"})
    ref_gen_results = run_hugging_face(target_opt_model, target_hf_tokenizer, [prompt], ov_generation_config)

    # Run OpenVINO GenAI Eagle3 pipeline:
    ov_decoded_results = ov_pipe.generate([prompt], ov_generation_config)
    ov_gen_results = convert_decoded_results_to_generation_result(ov_decoded_results, 1, 1, False)

    # Run OpenVINO GenAI pipeline with ChatHistory:
    chat_history = ov_genai.ChatHistory([{"role": "user", "content": prompt}])
    ov_chat_history_decoded_results = ov_pipe.generate(chat_history, ov_generation_config)
    ov_chat_history_gen_results = convert_decoded_results_to_generation_result(
        ov_chat_history_decoded_results, 1, 1, False
    )

    # Compare results:
    compare_generation_results([prompt], ref_gen_results, ov_gen_results, ov_generation_config)
    compare_generation_results([prompt], ref_gen_results, ov_chat_history_gen_results, ov_generation_config)


@pytest.mark.parametrize("branching_factor,tree_depth,num_assistant_tokens", eagle3_tree_params)
@pytest.mark.parametrize("target_model,draft_model,prompt", eagle3_models_and_input)
@pytest.mark.parametrize("target_device,draft_device", eagle3_devices)
def test_eagle3_perf_metrics(
    target_model, target_device, draft_model, draft_device, prompt, branching_factor, tree_depth, num_assistant_tokens
):
    """Test Eagle3 pipeline performance metrics to verify speculative decoding is actually working"""
    # Download and convert models:
    target_model_path = download_and_convert_model(target_model).models_path
    draft_model_path = download_and_convert_model(draft_model).models_path

    # Create OpenVINO GenAI Eagle3 pipeline:
    use_default_tree_params = branching_factor == 0
    draft_config = get_npu_llm_properties_for_test() if (draft_device == "NPU") else get_default_llm_properties()
    if draft_device == "NPU" and not use_default_tree_params:
        draft_config.update(
            {
                "MAX_TREE_DEPTH": tree_depth,
                "MAX_BRANCHING_FACTOR": branching_factor,
                "MAX_ASSISTANT_TOKENS": num_assistant_tokens,
            }
        )
    ov_draft_model = ov_genai.draft_model(draft_model_path, draft_device, **draft_config)

    target_config = get_npu_llm_properties_for_test() if (target_device == "NPU") else get_default_llm_properties()
    ov_pipe = ov_genai.LLMPipeline(target_model_path, target_device, target_config, draft_model=ov_draft_model)
    if use_default_tree_params:
        generation_config = ov_genai.GenerationConfig(
            do_sample=False,
            max_new_tokens=30,
            ignore_eos=True,
        )
    else:
        generation_config = ov_genai.GenerationConfig(
            do_sample=False,
            max_new_tokens=30,
            ignore_eos=True,
            branching_factor=branching_factor,
            tree_depth=tree_depth,
            num_assistant_tokens=num_assistant_tokens,
        )

    # Generate and collect both basic and extended performance metrics
    results = ov_pipe.generate([prompt], generation_config)
    extended_perf_metrics = results.extended_perf_metrics

    # Verify extended metrics exist (proves Eagle3 speculative decoding is enabled)
    assert extended_perf_metrics is not None
    assert extended_perf_metrics.main_model_metrics is not None
    assert extended_perf_metrics.draft_model_metrics is not None

    # Check that draft model actually generated tokens (proves it executed)
    num_draft_generated = extended_perf_metrics.draft_model_metrics.get_num_generated_tokens()
    assert num_draft_generated > 0, "Draft model did not generate any tokens"

    # Check that tokens were accepted (proves speculative decoding worked)
    num_accepted = extended_perf_metrics.get_num_accepted_tokens()
    assert num_accepted > 0, "No tokens were accepted from draft model"
    num_draft_tokens = extended_perf_metrics.get_num_draft_tokens()
    assert num_draft_tokens > 0, "Draft model did not produce validation candidates"
    assert num_accepted <= num_draft_tokens
    assert extended_perf_metrics.get_num_rejected_tokens() == num_draft_tokens - num_accepted

    num_draft_processed = extended_perf_metrics.get_num_draft_processed_tokens()
    assert num_draft_processed == extended_perf_metrics.draft_model_metrics.get_num_generated_tokens()
    assert num_draft_processed >= num_draft_tokens
    assert np.isclose(
        extended_perf_metrics.get_draft_processed_to_candidate_ratio(),
        num_draft_processed / num_draft_tokens,
    )

    # Calculate and verify acceptance rate is reasonable for Eagle3
    acceptance_rate = extended_perf_metrics.get_draft_acceptance_rate()
    assert 0 <= acceptance_rate <= 1
    assert acceptance_rate > 0.1, f"Acceptance rate too low ({acceptance_rate:.2%}), Eagle3 may not be working properly"

    duration_ratio = extended_perf_metrics.get_draft_to_main_inference_duration_ratio()
    assert np.isfinite(duration_ratio) and duration_ratio >= 0

    # Verify both models had reasonable iteration counts
    target_iterations = len(extended_perf_metrics.main_model_metrics.raw_metrics.m_durations)
    draft_iterations = len(extended_perf_metrics.draft_model_metrics.raw_metrics.m_durations)
    assert target_iterations > 0 and target_iterations <= generation_config.max_new_tokens
    assert draft_iterations > 0, "Draft model had no iterations"


@pytest.mark.parametrize("target_model,draft_model,prompt", [eagle3_models_and_input[0]])
def test_eagle3_num_assistant_tokens_zero(target_model, draft_model, prompt):
    """Verify that num_assistant_tokens=0 bypasses the Stateful Eagle3 draft model."""
    target_model_schema = download_and_convert_model(target_model)
    target_model_path = target_model_schema.models_path
    draft_model_path = download_and_convert_model(draft_model).models_path

    npu_config = get_npu_llm_properties_for_test()
    ov_draft_model = ov_genai.draft_model(draft_model_path, "NPU", **npu_config)
    sd_pipe = ov_genai.LLMPipeline(target_model_path, "NPU", **npu_config, draft_model=ov_draft_model)
    cb_pipe = ov_genai.LLMPipeline(target_model_path, "NPU", **npu_config)

    generation_config = ov_genai.GenerationConfig(
        do_sample=False,
        max_new_tokens=30,
        ignore_eos=True,
        num_assistant_tokens=0,
    )
    sd_results = sd_pipe.generate([prompt], generation_config)
    cb_results = cb_pipe.generate([prompt], generation_config)
    extended_perf_metrics = sd_results.extended_perf_metrics

    assert extended_perf_metrics is not None
    assert extended_perf_metrics.main_model_metrics is not None
    assert extended_perf_metrics.draft_model_metrics is not None
    assert extended_perf_metrics.main_model_metrics.get_num_generated_tokens() > 0
    assert extended_perf_metrics.draft_model_metrics.get_num_generated_tokens() == 0
    assert extended_perf_metrics.get_num_accepted_tokens() == 0

    sd_generation_results = convert_decoded_results_to_generation_result(sd_results, 1, 1, False)
    cb_generation_results = convert_decoded_results_to_generation_result(cb_results, 1, 1, False)
    compare_generation_results([prompt], cb_generation_results, sd_generation_results, generation_config)


@pytest.mark.parametrize("target_model,draft_model,prompt", [eagle3_models_and_input[0]])
def test_eagle3_switch_from_speculative_to_zero_assistant_tokens(target_model, draft_model, prompt):
    """Verify that Stateful Eagle3 can switch from speculative to target-only generation."""
    target_model_path = download_and_convert_model(target_model).models_path
    draft_model_path = download_and_convert_model(draft_model).models_path

    npu_config = get_npu_llm_properties_for_test()
    ov_draft_model = ov_genai.draft_model(draft_model_path, "NPU", **npu_config)
    sd_pipe = ov_genai.LLMPipeline(target_model_path, "NPU", **npu_config, draft_model=ov_draft_model)
    cb_pipe = ov_genai.LLMPipeline(target_model_path, "NPU", **npu_config)

    generation_config = ov_genai.GenerationConfig(
        do_sample=False,
        max_new_tokens=30,
        ignore_eos=True,
        num_assistant_tokens=4,
    )
    speculative_results = sd_pipe.generate([prompt], generation_config)
    speculative_metrics = speculative_results.extended_perf_metrics
    assert speculative_metrics is not None
    assert speculative_metrics.draft_model_metrics.get_num_generated_tokens() > 0

    generation_config.num_assistant_tokens = 0
    zero_assistant_results = sd_pipe.generate([prompt], generation_config)

    cb_results = cb_pipe.generate([prompt], generation_config)
    zero_assistant_generation_results = convert_decoded_results_to_generation_result(
        zero_assistant_results, 1, 1, False
    )
    cb_generation_results = convert_decoded_results_to_generation_result(cb_results, 1, 1, False)
    compare_generation_results([prompt], cb_generation_results, zero_assistant_generation_results, generation_config)


@pytest.mark.parametrize("target_model,draft_model,prompt", [eagle3_models_and_input[0]])
def test_eagle3_switch_from_zero_to_speculative(target_model, draft_model, prompt):
    """Verify that Stateful Eagle3 can switch from main-only to speculative generation."""
    target_model_path = download_and_convert_model(target_model).models_path
    draft_model_path = download_and_convert_model(draft_model).models_path

    npu_config = get_npu_llm_properties_for_test()
    ov_draft_model = ov_genai.draft_model(draft_model_path, "NPU", **npu_config)
    sd_pipe = ov_genai.LLMPipeline(target_model_path, "NPU", **npu_config, draft_model=ov_draft_model)
    cb_pipe = ov_genai.LLMPipeline(target_model_path, "NPU", **npu_config)

    generation_config = ov_genai.GenerationConfig(
        do_sample=False,
        max_new_tokens=30,
        ignore_eos=True,
        num_assistant_tokens=0,
    )
    initial_main_only_results = sd_pipe.generate([prompt], generation_config)
    initial_cb_results = cb_pipe.generate([prompt], generation_config)
    initial_main_only_generation_results = convert_decoded_results_to_generation_result(
        initial_main_only_results,
        1,
        1,
        False,
    )
    initial_cb_generation_results = convert_decoded_results_to_generation_result(initial_cb_results, 1, 1, False)
    compare_generation_results(
        [prompt], initial_cb_generation_results, initial_main_only_generation_results, generation_config
    )

    generation_config.num_assistant_tokens = 4
    speculative_results = sd_pipe.generate([prompt], generation_config)
    speculative_metrics = speculative_results.extended_perf_metrics
    assert speculative_metrics is not None
    assert speculative_metrics.draft_model_metrics.get_num_generated_tokens() > 0

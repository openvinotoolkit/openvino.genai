# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
import enum
import platform
import sys
import threading
import time
import utils.patch_pyav_for_servercore as patch_pyav_for_servercore

patch_pyav_for_servercore.install_av_stub_module_for_windows()

# ruff: noqa: E402
import openvino_genai as ov_genai
import functools
import pytest
import openvino
import datasets
from transformers import AutoProcessor, AutoTokenizer, LogitsProcessor, LogitsProcessorList
from transformers.pipelines.automatic_speech_recognition import AutomaticSpeechRecognitionPipeline
from optimum.intel.openvino import OVModelForSpeechSeq2Seq
import gc
import json
import typing
import math
import numpy as np
import torch
import pathlib
import shutil
import importlib.metadata as metadata
from packaging.version import parse
from utils.constants import (
    NPUW_CPU_PROPERTIES,
    get_ov_cache_converted_models_dir,
    extra_generate_kwargs,
    get_default_llm_properties,
)

from utils.network import retry_request
from utils.atomic_download import AtomicDownloadManager
from utils.ov_genai_pipelines import should_skip_npuw_tests
from typing import Any, Literal
from difflib import SequenceMatcher

from utils.dataset_utils import load_dataset_via_snapshot, load_parquet_dataset_via_snapshot
from utils.asr_utils.fun_asr import FUN_ASR_MODEL_ID, FunASROptimumPipeline, skip_if_fun_asr_package_is_unavailable
from utils.asr_utils.qwen3_asr import (
    QWEN3_ASR_MODEL_ID,
    QWEN3_ASR_SPLIT_EXPORT_SUFFIX,
    SKIP_IF_PAGED_ATTENTION_UNAVAILABLE,
    Qwen3ASROptimumPipeline,
    qwen3_asr_split_model_path,
    save_model,
    skip_if_qwen3_asr_package_is_unavailable,
)
from utils.asr_utils.sensevoice import (
    SENSEVOICE_MODEL_IDS,
    SENSEVOICE_SMALL_TINY_MODEL_ID,
    SenseVoiceOptimumPipeline,
    save_model as save_sensevoice_model,
    skip_if_sensevoice_package_is_unavailable,
)


class PipelineType(enum.Enum):
    WHISPER = "whisper"
    ASR = "asr"
    CONTINUOUS_BATCHING = "continuous_batching"


def get_pipeline_cls(pipeline_type: PipelineType):
    return ov_genai.ASRPipeline if pipeline_type == PipelineType.ASR else ov_genai.WhisperPipeline


def get_config_cls(pipeline_type: PipelineType):
    return ov_genai.ASRGenerationConfig if pipeline_type == PipelineType.ASR else ov_genai.WhisperGenerationConfig


def get_word_text(word, pipeline_type: PipelineType):
    return word.text if pipeline_type == PipelineType.ASR else word.word


def get_raw_metrics(perf_metrics, pipeline_type: PipelineType):
    return perf_metrics.asr_raw_metrics if pipeline_type == PipelineType.ASR else perf_metrics.whisper_raw_metrics


@pytest.fixture(params=[PipelineType.WHISPER, PipelineType.ASR])
def pipeline_type(request):
    return request.param


@pytest.fixture(scope="class", autouse=True)
def run_gc_after_test():
    """
    Fixture to run garbage collection after each test class.
    This is a workaround to minimize memory consumption during tests and allow the use of less powerful CI runners.
    """
    yield
    gc.collect()


def get_whisper_models_list(tiny_only=False):
    model_ids = [
        "openai/whisper-tiny",
        "distil-whisper/distil-small.en",
    ]

    if tiny_only:
        model_ids = ["openai/whisper-tiny"]

    if pytest.selected_model_ids:
        model_ids = [model_id for model_id in model_ids if model_id in pytest.selected_model_ids.split(" ")]

    prefix = get_ov_cache_converted_models_dir()
    return [(model_id, prefix / model_id.split("/")[1]) for model_id in model_ids]


# used whisper models are relatively small
# cache them in memory to speedup tests
@functools.lru_cache()
def read_asr_model(params, word_timestamps=False, pipeline_type=PipelineType.WHISPER, attention_backend=None):
    model_id, path = params
    if model_id == QWEN3_ASR_MODEL_ID:
        skip_if_qwen3_asr_package_is_unavailable()
    elif model_id == FUN_ASR_MODEL_ID:
        skip_if_fun_asr_package_is_unavailable()
    elif model_id in SENSEVOICE_MODEL_IDS:
        skip_if_sensevoice_package_is_unavailable()

    manager = AtomicDownloadManager(path)

    expected_model_file = "openvino_model.xml" if model_id in SENSEVOICE_MODEL_IDS else "openvino_encoder_model.xml"
    if not manager.is_complete() and not (path / expected_model_file).exists():
        if model_id in SENSEVOICE_MODEL_IDS:
            save_sensevoice_model(model_id=model_id, tmp_path=path)
        else:
            save_model(model_id=model_id, tmp_path=path)

    opt_model = None
    if model_id not in SENSEVOICE_MODEL_IDS:
        opt_model = retry_request(
            lambda: OVModelForSpeechSeq2Seq.from_pretrained(
                path,
                trust_remote_code=True,
                compile=False,
                device="CPU",
                load_in_8bit=False,
                local_files_only=True,
            )
        )

    if model_id == QWEN3_ASR_MODEL_ID:
        processor = retry_request(
            lambda: AutoProcessor.from_pretrained(
                path,
                trust_remote_code=True,
                local_files_only=True,
            )
        )
        hf_pipe = Qwen3ASROptimumPipeline(
            model=opt_model,
            processor=processor,
        )
    elif model_id == FUN_ASR_MODEL_ID:
        # processor cannot be loaded for FunASR
        # so processor loading removed from common path
        # consider create model specific save/load functions.
        hf_pipe = FunASROptimumPipeline(
            model=opt_model,
            tokenizer=retry_request(
                lambda: AutoTokenizer.from_pretrained(
                    model_id,
                    subfolder="Qwen3-0.6B",
                    trust_remote_code=True,
                )
            ),
        )
    elif model_id in SENSEVOICE_MODEL_IDS:
        sensevoice_model = retry_request(
            lambda: OVModelForSpeechSeq2Seq.from_pretrained(
                path,
                local_files_only=True,
            )
        )
        hf_pipe = SenseVoiceOptimumPipeline(sensevoice_model)
    else:
        processor = retry_request(
            lambda: AutoProcessor.from_pretrained(
                path,
                trust_remote_code=True,
                local_files_only=True,
            )
        )
        hf_pipe = AutomaticSpeechRecognitionPipeline(
            model=opt_model,
            tokenizer=processor.tokenizer,
            feature_extractor=processor.feature_extractor,
        )

    properties = {}
    if word_timestamps:
        properties["word_timestamps"] = True
    if attention_backend:
        properties["ATTENTION_BACKEND"] = attention_backend
    if pipeline_type == PipelineType.CONTINUOUS_BATCHING:
        assert (path / "openvino_audio_encoder_model.xml").is_file(), "Continuous batching requires a split ASR export"
        genai_pipe = ov_genai.ContinuousBatchingPipeline(
            path, ov_genai.SchedulerConfig(), "CPU", get_default_llm_properties()
        )
    else:
        pipeline_cls = get_pipeline_cls(pipeline_type)
        genai_pipe = pipeline_cls(path, "CPU", **properties, ENABLE_MMAP=False)

    return (
        model_id,
        path,
        hf_pipe,
        genai_pipe,
    )


def run_huggingface(
    pipeline,
    sample,
    config: ov_genai.ASRGenerationConfig | ov_genai.WhisperGenerationConfig | None = None,
):
    if not config:
        config = ov_genai.ASRGenerationConfig()

    from optimum.intel.utils.import_utils import is_transformers_version

    if is_transformers_version(">=", "4.51"):
        if hasattr(pipeline.model.config, "forced_decoder_ids"):
            pipeline.model.config.forced_decoder_ids = None

        if hasattr(pipeline.model, "generation_config"):
            if hasattr(pipeline.model.generation_config, "forced_decoder_ids"):
                pipeline.model.generation_config.forced_decoder_ids = None

    return pipeline(
        sample,
        return_timestamps=config.return_timestamps,
        generate_kwargs={
            "language": config.language,
            "task": config.task,
            "max_new_tokens": min(config.max_new_tokens, 444),
            "top_p": config.top_p,
            "do_sample": config.do_sample,
            "num_beams": config.num_beams,
        }
        | extra_generate_kwargs(),
    )


def run_genai(
    pipeline,
    sample,
    config: ov_genai.ASRGenerationConfig | ov_genai.WhisperGenerationConfig | None = None,
    streamer: typing.Callable[[str], bool] | None = None,
):
    if not config:
        config = ov_genai.ASRGenerationConfig()

    genai_config = pipeline.get_generation_config()

    genai_config.max_new_tokens = config.max_new_tokens
    genai_config.return_timestamps = config.return_timestamps
    genai_config.task = config.task
    genai_config.language = config.language
    genai_config.do_sample = config.do_sample
    genai_config.top_p = config.top_p
    genai_config.num_beams = config.num_beams
    genai_config.word_timestamps = config.word_timestamps
    if config.alignment_heads:
        genai_config.alignment_heads = config.alignment_heads

    return pipeline.generate(sample, genai_config, streamer=streamer)


MAX_DATASET_LENGTH = 30


@functools.lru_cache(16)
def get_audio_dataset(long_form: bool) -> list:
    if not long_form:
        ds = load_dataset_via_snapshot("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation")
    else:
        ds = load_dataset_via_snapshot(
            "distil-whisper/meanwhile",
            split="test",
            streaming=True,
        )
    ds = typing.cast(datasets.IterableDataset, ds)
    ds = ds.cast_column("audio", datasets.Audio(sampling_rate=16000))
    ds = ds.take(MAX_DATASET_LENGTH)

    return [x["audio"]["array"] for x in ds]


@functools.lru_cache(16)
def get_multilingual_audio_dataset(language: Literal["de", "fr", "es"]) -> list:
    mls_config = {"de": "german", "fr": "french", "es": "spanish"}
    # the whole dataset is too big (450gb) for snapshot download, so only the test split of the language is fetched
    ds = load_parquet_dataset_via_snapshot(
        "facebook/multilingual_librispeech",
        {"test": f"{mls_config[language]}/test-*"},
        split="test",
        streaming=True,
    )
    ds = typing.cast(datasets.IterableDataset, ds)
    ds = ds.cast_column("audio", datasets.Audio(sampling_rate=16000))
    ds = ds.take(1)

    return [x["audio"]["array"] for x in ds]


@pytest.fixture
def sample_from_dataset(request):
    long_form = request.param.get("long_form", False)

    sample_id = request.param.get("sample_id", 0)
    samples = get_audio_dataset(long_form)
    assert sample_id < MAX_DATASET_LENGTH

    return samples[sample_id]


def get_fixture_params_for_n_whisper_dataset_samples(n: int, long_form: bool = False) -> list[dict[str, Any]]:
    return [{"long_form": long_form, "sample_id": i} for i in range(n)]


@pytest.fixture
def sample_from_multilingual_dataset(request):
    language = request.param
    samples = get_multilingual_audio_dataset(language)
    return samples[0]


def run_pipeline_with_ref(
    model_id: str,
    tmp_path: str,
    sample: np.ndarray | list[np.ndarray],
    generation_config: ov_genai.ASRGenerationConfig | ov_genai.WhisperGenerationConfig | None = None,
    streamer: typing.Callable[[str], bool] | None = None,
    pipeline_type: PipelineType = PipelineType.WHISPER,
):
    _, _, hf_pipe, genai_pipe = read_asr_model((model_id, tmp_path), pipeline_type=pipeline_type)

    if type(sample) is np.ndarray and len(sample.shape) == 1:
        sample = np.expand_dims(sample, 0)

    for _sample in sample:
        genai_result = run_genai(genai_pipe, _sample, generation_config, streamer)
        hf_result = run_huggingface(hf_pipe, _sample, generation_config)

        compare_results(hf_result, genai_result)


def compare_results(hf_result, genai_result):
    assert genai_result.texts[0] == hf_result["text"]

    # transformers 4.47 updated return_timestamps implementation
    # remove once genai implementation aligned with transformers. Ticket 160205.
    transformers_version_greater_4_47 = parse(metadata.version("transformers")) >= parse("4.47.0")

    if transformers_version_greater_4_47:
        return

    if "chunks" not in hf_result and genai_result.chunks is None:
        return

    genai_chunks = (
        genai_result.chunks[0]
        if len(genai_result.chunks) and isinstance(genai_result.chunks[0], list)
        else genai_result.chunks
    )
    assert len(genai_chunks) == len(hf_result["chunks"])

    for opt_chunk, genai_chunk in zip(hf_result["chunks"], genai_chunks):
        assert opt_chunk["text"] == genai_chunk.text
        assert opt_chunk["timestamp"][0] == round(genai_chunk.start_ts, 2)
        if opt_chunk["timestamp"][1]:
            assert opt_chunk["timestamp"][1] == round(genai_chunk.end_ts, 2)
        else:
            assert opt_chunk["timestamp"][1] == None
            assert round(genai_chunk.end_ts, 2) == -1.0


MODEL_PIPELINE_PAIRS = [
    ("openai/whisper-tiny", PipelineType.ASR),
    ("distil-whisper/distil-small.en", PipelineType.ASR),
    (QWEN3_ASR_MODEL_ID, PipelineType.ASR),
    (FUN_ASR_MODEL_ID, PipelineType.ASR),
    # test backward compatibility for tiny model only
    ("openai/whisper-tiny", PipelineType.WHISPER),
]


def get_model_pipeline_pair_id(model_pipeline_pair):
    model_id, pipeline_type = model_pipeline_pair[:2]
    return f"pipeline_{pipeline_type.name}_{model_id.split('/')[-1]}"


def get_model_pipeline_pair_params(model_pipeline_pairs=MODEL_PIPELINE_PAIRS):
    return [
        pytest.param(
            model_pipeline_pair,
            id=get_model_pipeline_pair_id(model_pipeline_pair),
            marks=[pytest.mark.sensevoice] if model_pipeline_pair[0] in SENSEVOICE_MODEL_IDS else [],
        )
        for model_pipeline_pair in model_pipeline_pairs
    ]


def make_deterministic_audio(num_samples: int) -> np.ndarray:
    return (0.1 * np.random.default_rng(num_samples).standard_normal(num_samples)).astype(np.float32)


# ASRPipeline runs Qwen3-ASR split export through ContinuousBatchingPipeline for PA and VLMPipeline for SDPA.
QWEN3_ASR_SPLIT_EXPORT_ASR_PARAMS = [
    pytest.param(
        (QWEN3_ASR_MODEL_ID, PipelineType.ASR, {"attention_backend": "PA"}),
        id=f"{get_model_pipeline_pair_id((QWEN3_ASR_MODEL_ID, PipelineType.ASR))}{QWEN3_ASR_SPLIT_EXPORT_SUFFIX}-PA",
        marks=[pytest.mark.qwen3_asr_split_export, SKIP_IF_PAGED_ATTENTION_UNAVAILABLE],
    ),
    pytest.param(
        (QWEN3_ASR_MODEL_ID, PipelineType.ASR, {"attention_backend": "SDPA"}),
        id=f"{get_model_pipeline_pair_id((QWEN3_ASR_MODEL_ID, PipelineType.ASR))}{QWEN3_ASR_SPLIT_EXPORT_SUFFIX}-SDPA",
        marks=pytest.mark.qwen3_asr_split_export,
    ),
]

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


@pytest.fixture
def pipelines_fixture(request):
    model_id, pipeline_type = request.param[:2]
    options = request.param[2] if len(request.param) > 2 else {}
    if options.get("device") == "NPU":
        model_path = pathlib.Path(qwen3_asr_split_model_path())
        assert (model_path / "openvino_audio_encoder_model.xml").is_file()
        genai_pipe = ov_genai.ASRPipeline(
            model_path,
            "NPU",
            DEVICE_PROPERTIES={"NPU": NPUW_CPU_PROPERTIES},
            MAX_PROMPT_LEN=1024,
            MIN_RESPONSE_LEN=16,
        )
        return None, genai_pipe, model_id, pipeline_type
    model_name = model_id.split("/")[-1]
    if request.node.get_closest_marker("qwen3_asr_split_export"):
        model_name += QWEN3_ASR_SPLIT_EXPORT_SUFFIX
    model_path = get_ov_cache_converted_models_dir() / model_name
    model_id, _, hf_pipe, genai_pipe = read_asr_model((model_id, model_path), pipeline_type=pipeline_type, **options)
    return hf_pipe, genai_pipe, model_id, pipeline_type


@pytest.mark.qwen3_asr_split_export
@SKIP_IF_PAGED_ATTENTION_UNAVAILABLE
@pytest.mark.parametrize(
    "pipelines_fixture",
    get_model_pipeline_pair_params([(QWEN3_ASR_MODEL_ID, PipelineType.CONTINUOUS_BATCHING)]),
    indirect=True,
)
@pytest.mark.parametrize(
    "audios",
    [
        # 137 and 261 mel frames (hop length 160) end with partial chunks.
        pytest.param([make_deterministic_audio(num_samples) for num_samples in (21920, 41760)], id="short-first"),
        pytest.param([make_deterministic_audio(num_samples) for num_samples in (41760, 21920)], id="long-first"),
    ],
)
def test_qwen3_asr_cb_add_request_matches_optimum(pipelines_fixture, audios):
    optimum_pipe, pipe, _, _ = pipelines_fixture
    config = ov_genai.GenerationConfig(max_new_tokens=16, do_sample=False)
    expected_ids = [
        optimum_pipe.generate_ids(audio, max_new_tokens=16, do_sample=False)[0].tolist() for audio in audios
    ]
    handles = [
        pipe.add_request(request_id, "", [], [], [openvino.Tensor(audio)], config)
        for request_id, audio in enumerate(audios)
    ]

    while pipe.has_non_finished_requests():
        pipe.step()

    for handle, expected in zip(handles, expected_ids, strict=True):
        results = handle.read_all()
        assert len(results) == 1
        assert expected
        assert results[0].generated_ids == expected
    assert not pipe.has_non_finished_requests()


@pytest.mark.parametrize("model_descr", get_whisper_models_list(tiny_only=True))
def test_asr_config_constructor(model_descr, pipeline_type):
    model_id, path, _, _ = read_asr_model(model_descr, pipeline_type=pipeline_type)

    config_cls = get_config_cls(pipeline_type)
    config = config_cls(path / "generation_config.json")

    with open(path / "generation_config.json", encoding="utf-8") as f:
        original_config = json.load(f)

    assert original_config["decoder_start_token_id"] == config.decoder_start_token_id
    assert original_config["max_length"] == config.max_length
    assert original_config["eos_token_id"] == config.eos_token_id
    assert original_config["pad_token_id"] == config.pad_token_id
    if "task_to_id" in original_config:
        assert original_config["task_to_id"]["translate"] == config.translate_token_id
        assert original_config["task_to_id"]["transcribe"] == config.transcribe_token_id
    assert original_config["no_timestamps_token_id"] == config.no_timestamps_token_id
    assert original_config["is_multilingual"] == config.is_multilingual

    assert set(original_config["begin_suppress_tokens"]) == set(config.begin_suppress_tokens)

    assert set(original_config["suppress_tokens"]) == set(config.suppress_tokens)

    config = config_cls(
        suppress_tokens=[1, 2],
        begin_suppress_tokens=[3, 4],
        max_new_tokens=100,
        lang_to_id={"<|_ru|>": 42},
    )

    assert set(config.suppress_tokens) == set([1, 2])
    assert set(config.begin_suppress_tokens) == set([3, 4])
    assert config.max_new_tokens == 100
    assert config.lang_to_id["<|_ru|>"] == 42


@pytest.mark.transformers_lower_v5(reason="CVS-185784")
@pytest.mark.parametrize("model_descr", get_whisper_models_list(tiny_only=True))
@pytest.mark.parametrize("sample_from_dataset", [{"sample_id": 0}], indirect=True)
def test_asr_constructors(model_descr, sample_from_dataset, pipeline_type):
    model_id, path, hf_pipe, genai_pipe = read_asr_model(model_descr, pipeline_type=pipeline_type)

    expected = hf_pipe(sample_from_dataset)["text"]

    pipeline_cls = get_pipeline_cls(pipeline_type)

    genai_result = pipeline_cls(models_path=path, device="CPU", **{"ENABLE_MMAP": False}).generate(sample_from_dataset)

    assert genai_result.texts[0] == expected

    genai_result = pipeline_cls(path, "CPU", **{"ENABLE_MMAP": False}).generate(sample_from_dataset)
    assert genai_result.texts[0] == expected


@pytest.mark.transformers_lower_v5(reason="CVS-185784")
@pytest.mark.parametrize("model_descr", get_whisper_models_list(tiny_only=True))
@pytest.mark.parametrize("sample_from_dataset", [{"sample_id": 0}], indirect=True)
def test_max_new_tokens(model_descr, sample_from_dataset, pipeline_type):
    model_id, path, hf_pipe, genai_pipe = read_asr_model(model_descr, pipeline_type=pipeline_type)

    expected = hf_pipe(sample_from_dataset, max_new_tokens=10)

    genai_result = genai_pipe.generate(sample_from_dataset, max_new_tokens=10)

    compare_results(expected, genai_result)

    config = genai_pipe.get_generation_config()
    config.max_new_tokens = 10
    genai_result = genai_pipe.generate(sample_from_dataset, config)
    compare_results(expected, genai_result)


@pytest.mark.transformers_lower_v5(reason="CVS-185784")
@pytest.mark.parametrize("model_descr", get_whisper_models_list(tiny_only=True))
@pytest.mark.parametrize("language", ["fr", "de"])
@pytest.mark.parametrize("language_format", ["plain", "wrapped"])
def test_language_mode(model_descr, language, language_format, pipeline_type):
    model_id, path, hf_pipe, genai_pipe = read_asr_model(model_descr, pipeline_type=pipeline_type)
    sample = get_multilingual_audio_dataset(language)[0]

    # Derive the config value to exercise both accepted API forms; the plain
    # `language` still selects the dataset.
    language_value = language if language_format == "plain" else f"<|{language}|>"

    config_cls = get_config_cls(pipeline_type)
    config = config_cls(max_new_tokens=30, language=language)

    expected = run_huggingface(hf_pipe, sample, config)

    genai_result = genai_pipe.generate(sample, max_new_tokens=30, language=language_value)

    compare_results(expected, genai_result)

    genai_config = genai_pipe.get_generation_config()
    genai_config.max_new_tokens = 30
    genai_config.language = language_value
    genai_result = genai_pipe.generate(sample, genai_config)

    compare_results(expected, genai_result)


@pytest.mark.transformers_lower_v5(reason="CVS-185784")
@pytest.mark.parametrize("model_descr", get_whisper_models_list(tiny_only=True))
@pytest.mark.parametrize("sample_from_multilingual_dataset", ["fr"], indirect=True)
def test_task_mode(model_descr, sample_from_multilingual_dataset, pipeline_type):
    model_id, path, hf_pipe, genai_pipe = read_asr_model(model_descr, pipeline_type=pipeline_type)

    config_cls = get_config_cls(pipeline_type)
    hf_config = config_cls(max_new_tokens=30, language="fr", task="translate")

    expected = run_huggingface(hf_pipe, sample_from_multilingual_dataset, hf_config)

    genai_result = genai_pipe.generate(
        sample_from_multilingual_dataset, max_new_tokens=30, language="<|fr|>", task="translate"
    )

    compare_results(expected, genai_result)

    genai_config = genai_pipe.get_generation_config()
    genai_config.max_new_tokens = 30
    genai_config.language = "<|fr|>"
    genai_config.task = "translate"
    genai_result = genai_pipe.generate(sample_from_multilingual_dataset, genai_config)

    compare_results(expected, genai_result)

    # seems to be equivalent to translate task
    hf_config = config_cls(max_new_tokens=30, language="en", task="transcribe")

    expected = run_huggingface(hf_pipe, sample_from_multilingual_dataset, hf_config)

    genai_result = genai_pipe.generate(
        sample_from_multilingual_dataset, max_new_tokens=30, language="<|en|>", task="transcribe"
    )

    compare_results(expected, genai_result)

    genai_config = genai_pipe.get_generation_config()
    genai_config.max_new_tokens = 30
    genai_config.language = "<|en|>"
    genai_config.task = "transcribe"
    genai_result = genai_pipe.generate(sample_from_multilingual_dataset, genai_config)

    compare_results(expected, genai_result)


@pytest.mark.transformers_lower_v5(reason="CVS-185784")
@pytest.mark.parametrize("model_descr", get_whisper_models_list(tiny_only=True))
@pytest.mark.parametrize("sample_from_multilingual_dataset", ["fr", "de", "es"], indirect=True)
def test_language_autodetect(model_descr, sample_from_multilingual_dataset, pipeline_type):
    model_id, path, hf_pipe, genai_pipe = read_asr_model(model_descr, pipeline_type=pipeline_type)

    input_features = hf_pipe.feature_extractor(sample_from_multilingual_dataset)
    language_id = hf_pipe.model.detect_language(input_features["input_features"])[0]
    # ensure detected language is not english
    assert language_id != genai_pipe.get_generation_config().lang_to_id["<|en|>"]

    config_cls = get_config_cls(pipeline_type)
    run_pipeline_with_ref(
        model_id=model_descr[0],
        tmp_path=model_descr[1],
        sample=sample_from_multilingual_dataset,
        generation_config=config_cls(max_new_tokens=30),
        pipeline_type=pipeline_type,
    )


@pytest.mark.parametrize("model_descr", get_whisper_models_list())
@pytest.mark.parametrize("sample_from_dataset", [{"sample_id": 0}], indirect=True)
def test_language_detection_en(model_descr, sample_from_dataset, pipeline_type):
    _, _, _, genai_pipe = read_asr_model(model_descr, pipeline_type=pipeline_type)

    result = genai_pipe.generate(sample_from_dataset)
    detected_language = result.languages[0] if hasattr(result, "languages") else result.language
    assert detected_language == "en"


@pytest.mark.parametrize("model_descr", get_whisper_models_list(tiny_only=True))
@pytest.mark.parametrize(
    "sample_from_multilingual_dataset,language",
    [
        ("de", "de"),
        ("fr", "fr"),
        ("es", "es"),
    ],
    indirect=["sample_from_multilingual_dataset"],
)
def test_language_detection(model_descr, sample_from_multilingual_dataset, language, pipeline_type):
    _, _, _, genai_pipe = read_asr_model(model_descr, pipeline_type=pipeline_type)

    result = genai_pipe.generate(sample_from_multilingual_dataset)
    detected_language = result.languages[0] if hasattr(result, "languages") else result.language
    assert detected_language == language


@pytest.mark.parametrize(
    "pipelines_fixture",
    get_model_pipeline_pair_params(
        [
            ("openai/whisper-tiny", PipelineType.ASR),
            ("openai/whisper-tiny", PipelineType.WHISPER),
            (QWEN3_ASR_MODEL_ID, PipelineType.ASR),
            (FUN_ASR_MODEL_ID, PipelineType.ASR),
            (SENSEVOICE_SMALL_TINY_MODEL_ID, PipelineType.ASR),
        ]
    )
    + QWEN3_ASR_SPLIT_EXPORT_ASR_PARAMS,
    indirect=True,
)
@pytest.mark.parametrize("sample_from_multilingual_dataset", ["fr"], indirect=True)
def test_forced_language(sample_from_multilingual_dataset, pipelines_fixture):
    _, genai_pipe, model_id, _ = pipelines_fixture

    config = {"language": "en"}
    if model_id in (QWEN3_ASR_MODEL_ID, FUN_ASR_MODEL_ID):
        # tiny random model used for Qwen3-ASR testing. It was not trained to autodetect language.
        # Internal streamer suppresses language autodetection prefix, so if language is not forced all output is suppressed
        # also max_new_tokens have to be set as model cannot generate eos token
        config = {"language": "English", "max_new_tokens": 200}

    genai_result = genai_pipe.generate(sample_from_multilingual_dataset, **config)
    detected_language = genai_result.languages[0] if hasattr(genai_result, "languages") else genai_result.language
    expected_language = "en" if model_id not in (QWEN3_ASR_MODEL_ID, FUN_ASR_MODEL_ID) else "English"
    assert detected_language == expected_language

    if model_id == SENSEVOICE_SMALL_TINY_MODEL_ID:
        assert genai_result.metadata is not None
        assert len(genai_result.metadata) == len(genai_result.texts)
        assert isinstance(genai_result.metadata[0], dict)


@pytest.mark.parametrize(
    "pipelines_fixture",
    get_model_pipeline_pair_params([(SENSEVOICE_SMALL_TINY_MODEL_ID, PipelineType.ASR)]),
    indirect=True,
)
@pytest.mark.parametrize("sample_from_dataset", [{"sample_id": 0}], indirect=True)
def test_sensevoice_use_itn_changes_transcription(sample_from_dataset, pipelines_fixture):
    _, genai_pipe, _, _ = pipelines_fixture

    text_without_itn = genai_pipe.generate(sample_from_dataset, use_itn=False).texts[0]
    text_with_itn = genai_pipe.generate(sample_from_dataset, use_itn=True).texts[0]

    assert text_without_itn != text_with_itn


@pytest.mark.sensevoice
@pytest.mark.parametrize("generate_kwargs", [{}, {"language": "en", "use_itn": True}], ids=["default", "en_itn"])
def test_sensevoice_batch_matches_single(generate_kwargs):
    model_id = SENSEVOICE_SMALL_TINY_MODEL_ID
    path = get_ov_cache_converted_models_dir() / model_id.split("/")[-1]
    _, _, hf_pipe, _ = read_asr_model((model_id, path), pipeline_type=PipelineType.ASR)
    genai_pipe = ov_genai.ASRPipeline(path, "CPU", INFERENCE_PRECISION_HINT="f32", ENABLE_MMAP=False)

    samples = get_audio_dataset(long_form=False)
    audios = [samples[0], samples[2], samples[1]]

    singles = [genai_pipe.generate(audio, **generate_kwargs) for audio in audios]
    single_texts = [result.texts[0] for result in singles]
    assert len(set(single_texts)) == len(audios)

    batch = genai_pipe.generate(audios, **generate_kwargs)

    assert batch.texts == single_texts
    assert batch.languages == [result.languages[0] for result in singles]
    assert batch.metadata == [result.metadata[0] for result in singles]
    assert len(batch.scores) == len(audios)
    assert batch.perf_metrics.get_num_generated_tokens() == sum(
        result.perf_metrics.get_num_generated_tokens() for result in singles
    )
    batch_of_one = genai_pipe.generate([audios[0]], **generate_kwargs)
    assert batch_of_one.texts == [single_texts[0]]
    assert batch_of_one.metadata == singles[0].metadata

    optimum_texts = [hf_pipe(audio, **generate_kwargs)["text"] for audio in audios]
    if optimum_texts != single_texts and sys.platform == "darwin" and platform.machine() == "arm64":
        pytest.xfail(
            "Optimum runs at the default f16 inference precision on macOS arm64, "
            "which can flip near-tied CTC tokens of the tiny random model"
        )
    assert single_texts == optimum_texts


@pytest.mark.parametrize(
    "pipelines_fixture",
    get_model_pipeline_pair_params([(SENSEVOICE_SMALL_TINY_MODEL_ID, PipelineType.ASR)]),
    indirect=True,
)
@pytest.mark.parametrize("sample_from_dataset", [{"sample_id": 0}], indirect=True)
@pytest.mark.parametrize("streamer_for_test", ["streamer_callback"], indirect=True)
def test_sensevoice_batch_streamer(sample_from_dataset, pipelines_fixture, streamer_for_test):
    _, genai_pipe, _, _ = pipelines_fixture
    streamer, result_handler = streamer_for_test

    result = genai_pipe.generate([sample_from_dataset], streamer=streamer)
    assert result_handler.decode(genai_pipe.get_tokenizer()) == result.texts[0]

    with pytest.raises(RuntimeError, match="streamers only for a single audio input"):
        genai_pipe.generate([sample_from_dataset, sample_from_dataset], streamer=streamer)


@pytest.mark.parametrize("model_type", ["whisper", "qwen3_asr", "fun_asr"])
def test_chunk_length_s_rejected_for_non_sensevoice(tmp_path, model_type):
    # The dispatcher rejects the property before constructing a backend.
    (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type}))
    with pytest.raises(RuntimeError, match="only supported for SenseVoiceSmall"):
        ov_genai.ASRPipeline(tmp_path, "CPU", chunk_length_s=10)


@pytest.mark.parametrize("model_type", ["whisper", "qwen3_asr", "fun_asr"])
def test_mask_padding_rejected_for_non_sensevoice(tmp_path, model_type):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type}))
    with pytest.raises(RuntimeError, match="only supported for SenseVoiceSmall"):
        ov_genai.ASRPipeline(tmp_path, "CPU", mask_padding=False)


@pytest.mark.sensevoice
def test_sensevoice_unmasked_padding_rejected_on_cpu():
    model_id = SENSEVOICE_SMALL_TINY_MODEL_ID
    path = get_ov_cache_converted_models_dir() / model_id.split("/")[-1]
    read_asr_model((model_id, path), pipeline_type=PipelineType.ASR)
    ov_genai.ASRPipeline(path, "CPU", mask_padding=True, INFERENCE_PRECISION_HINT="f32", ENABLE_MMAP=False)
    with pytest.raises(RuntimeError, match="only supported on NPU"):
        ov_genai.ASRPipeline(path, "CPU", mask_padding=False)


@pytest.mark.sensevoice
def test_sensevoice_chunk_length_s():
    model_id = SENSEVOICE_SMALL_TINY_MODEL_ID
    path = get_ov_cache_converted_models_dir() / model_id.split("/")[-1]
    read_asr_model((model_id, path), pipeline_type=PipelineType.ASR)
    properties = {"INFERENCE_PRECISION_HINT": "f32", "ENABLE_MMAP": False}
    default_pipe = ov_genai.ASRPipeline(path, "CPU", **properties)
    chunked_pipe = ov_genai.ASRPipeline(path, "CPU", chunk_length_s=5, **properties)

    samples = get_audio_dataset(long_form=False)
    long_audio = np.concatenate(samples[:10])
    assert len(long_audio) > 5 * 16000

    # A chunk length longer than the audio does not change the result.
    wide_pipe = ov_genai.ASRPipeline(path, "CPU", chunk_length_s=len(long_audio) // 16000 + 1, **properties)
    assert wide_pipe.generate(long_audio).texts == default_pipe.generate(long_audio).texts

    result = chunked_pipe.generate(long_audio)
    assert len(result.texts) == 1
    assert len(result.languages) == 1
    assert len(result.metadata) == 1

    batch = chunked_pipe.generate([samples[0], long_audio])
    assert batch.texts == [chunked_pipe.generate(samples[0]).texts[0], result.texts[0]]

    # A stop request of the streamer skips the inference of the remaining chunks.
    stopped = chunked_pipe.generate(long_audio, streamer=lambda _: True)
    assert len(stopped.perf_metrics.asr_raw_metrics.encode_inference_durations) == 1

    for invalid_length in (0, -1):
        with pytest.raises(RuntimeError, match="chunk_length_s"):
            ov_genai.ASRPipeline(path, "CPU", chunk_length_s=invalid_length, **properties)


@pytest.mark.sensevoice
@pytest.mark.skipif(**should_skip_npuw_tests())
def test_sensevoice_npu_default_chunk_length_is_30_seconds():
    model_id = SENSEVOICE_SMALL_TINY_MODEL_ID
    path = get_ov_cache_converted_models_dir() / model_id.split("/")[-1]
    read_asr_model((model_id, path), pipeline_type=PipelineType.ASR)
    default_pipe = ov_genai.ASRPipeline(path, "NPU", **NPUW_CPU_PROPERTIES)
    explicit_pipe = ov_genai.ASRPipeline(path, "NPU", chunk_length_s=30, **NPUW_CPU_PROPERTIES)

    samples = get_audio_dataset(long_form=False)
    # Longer than 30 seconds, but within the aligned capacity of the static input shape.
    audio = np.pad(np.concatenate(samples[:10])[: 30 * 16000], (0, 3 * 16000 // 10))

    default_result = default_pipe.generate(audio)
    assert default_result.texts == explicit_pipe.generate(audio).texts
    assert len(default_result.perf_metrics.asr_raw_metrics.encode_inference_durations) > 1


@pytest.mark.sensevoice
@pytest.mark.skipif(**should_skip_npuw_tests())
def test_sensevoice_npu_chunk_length_s_matches_cpu():
    model_id = SENSEVOICE_SMALL_TINY_MODEL_ID
    path = get_ov_cache_converted_models_dir() / model_id.split("/")[-1]
    read_asr_model((model_id, path), pipeline_type=PipelineType.ASR)
    cpu_pipe = ov_genai.ASRPipeline(path, "CPU", chunk_length_s=10, INFERENCE_PRECISION_HINT="f32", ENABLE_MMAP=False)
    npu_pipe = ov_genai.ASRPipeline(path, "NPU", chunk_length_s=10, **NPUW_CPU_PROPERTIES)

    samples = get_audio_dataset(long_form=False)
    long_audio = np.concatenate(samples[:10])
    assert len(long_audio) > 10 * 16000

    expected = cpu_pipe.generate(long_audio)
    actual = npu_pipe.generate(long_audio)
    assert actual.texts == expected.texts
    assert actual.metadata == expected.metadata


@pytest.mark.sensevoice
@pytest.mark.skipif(**should_skip_npuw_tests())
def test_sensevoice_npu_matches_cpu():
    model_id = SENSEVOICE_SMALL_TINY_MODEL_ID
    path = get_ov_cache_converted_models_dir() / model_id.split("/")[-1]
    read_asr_model((model_id, path), pipeline_type=PipelineType.ASR)
    cpu_pipe = ov_genai.ASRPipeline(path, "CPU", INFERENCE_PRECISION_HINT="f32", ENABLE_MMAP=False)
    npu_pipe = ov_genai.ASRPipeline(path, "NPU", **NPUW_CPU_PROPERTIES)

    samples = get_audio_dataset(long_form=False)
    # The NPU model has static shapes: shorter audio is zero-padded and real lengths are passed to the model.
    audios = [samples[0], samples[2], samples[1]]
    for audio in audios:
        expected = cpu_pipe.generate(audio)
        actual = npu_pipe.generate(audio)
        assert actual.texts == expected.texts
        assert actual.languages == expected.languages
        assert actual.metadata == expected.metadata

    expected = cpu_pipe.generate(audios)
    actual = npu_pipe.generate(audios)
    assert actual.texts == expected.texts
    assert actual.metadata == expected.metadata


def make_sensevoice_logits_probe(source_dir, probe_dir, logits_frames, frame_tokens):
    """Copy the config and tokenizers of a SenseVoice model and replace its network with one that outputs fixed logits.

    `frame_tokens` maps an encoder frame to the token it decodes to; every other frame decodes to the blank token.
    """
    from openvino import opset13 as ops

    shutil.copytree(source_dir, probe_dir, ignore=shutil.ignore_patterns("openvino_model.*"))
    blank_id = json.loads((probe_dir / "config.json").read_text())["blank_id"]
    logits = np.zeros((1, logits_frames, max(blank_id, *frame_tokens.values()) + 1), np.float32)
    logits[:, :, blank_id] = 1.0
    for frame, token in frame_tokens.items():
        logits[0, frame, token] = 2.0

    def parameter(name, dtype, shape):
        node = ops.parameter(shape, dtype, name=name)
        node.output(0).get_tensor().set_names({name})
        return node

    input_features = parameter("input_features", np.float32, [-1, -1, 560])
    speech_lengths = parameter("speech_lengths", np.int64, [-1])
    language = parameter("language", np.int64, [-1])
    textnorm = parameter("textnorm", np.int64, [-1])

    # Keeps every input connected to the logits without changing them.
    def zero(value):
        return ops.multiply(ops.reduce_sum(ops.convert(value, "f32"), [0], False), ops.constant(0.0, np.float32))

    connected = ops.add(ops.add(zero(ops.shape_of(input_features)), zero(language)), zero(textnorm))
    outputs = {
        "logits": ops.add(ops.constant(logits), connected),
        "encoder_out_lens": ops.convert(ops.add(speech_lengths, ops.constant(4, np.int64)), "i32"),
    }
    results = []
    for name, output in outputs.items():
        result = ops.result(output)
        result.output(0).get_tensor().set_names({name})
        results.append(result)
    openvino.save_model(
        openvino.Model(results, [input_features, speech_lengths, language, textnorm]),
        probe_dir / "openvino_model.xml",
    )


@pytest.mark.sensevoice
@pytest.mark.skipif(**should_skip_npuw_tests())
def test_sensevoice_npu_unmasked_padding(tmp_path):
    model_id = SENSEVOICE_SMALL_TINY_MODEL_ID
    path = get_ov_cache_converted_models_dir() / model_id.split("/")[-1]
    read_asr_model((model_id, path), pipeline_type=PipelineType.ASR)
    pipe = ov_genai.ASRPipeline(path, "NPU", chunk_length_s=5, mask_padding=False, **NPUW_CPU_PROPERTIES)

    samples = get_audio_dataset(long_form=False)
    short_audio = samples[0][: 3 * 16000]
    long_audio = np.concatenate(samples[:10])
    assert len(short_audio) < 5 * 16000 < len(long_audio)

    short_result = pipe.generate(short_audio)
    assert len(short_result.texts) == 1
    assert len(short_result.languages) == 1
    assert len(short_result.metadata) == 1

    # Audio longer than the window is split, and each window is padded independently.
    long_result = pipe.generate(long_audio)
    assert len(long_result.texts) == 1
    assert len(long_result.perf_metrics.asr_raw_metrics.encode_inference_durations) > 1

    batch = pipe.generate([short_audio, long_audio])
    assert batch.texts == [short_result.texts[0], long_result.texts[0]]

    # A model with fixed logits shows where the decoding cutoff of unmasked audio falls.
    tokenizer = ov_genai.Tokenizer(path)

    # Four tokens that decode to distinct non-empty text and are not <|tags|>.
    tokens = {}
    for token_id in range(100, 200):
        text = tokenizer.decode([token_id]).strip()
        if text and not text.startswith("<") and text not in tokens:
            tokens[text] = token_id
    first, last_valid, tail, later_tail = list(tokens.values())[:4]

    # The 5 s window has 96 encoder frames. 3 s of audio has 50 feature rows and 4 prefix tokens, so frames 0..53
    # are valid and frame 54 is padding.
    probe_dir = tmp_path / "probe"
    make_sensevoice_logits_probe(
        path, probe_dir, logits_frames=96, frame_tokens={5: first, 53: last_valid, 54: tail, 60: later_tail}
    )
    probe_pipe = ov_genai.ASRPipeline(probe_dir, "NPU", chunk_length_s=5, mask_padding=False, **NPUW_CPU_PROPERTIES)

    result = probe_pipe.generate(make_deterministic_audio(3 * 16000))
    assert result.texts == [tokenizer.decode([first, last_valid])]


@pytest.mark.sensevoice
@pytest.mark.skipif(**should_skip_npuw_tests())
def test_sensevoice_npu_splits_audio_longer_than_30_seconds():
    model_id = SENSEVOICE_SMALL_TINY_MODEL_ID
    path = get_ov_cache_converted_models_dir() / model_id.split("/")[-1]
    read_asr_model((model_id, path), pipeline_type=PipelineType.ASR)
    npu_pipe = ov_genai.ASRPipeline(path, "NPU", **NPUW_CPU_PROPERTIES)

    samples = get_audio_dataset(long_form=False)
    short_audio = samples[0]
    long_audio = np.concatenate(samples[:10])
    assert len(long_audio) > 30 * 16000

    result = npu_pipe.generate(long_audio)
    assert len(result.texts) == 1
    assert len(result.languages) == 1
    assert len(result.metadata) == 1
    assert len(result.perf_metrics.asr_raw_metrics.encode_inference_durations) > 1

    batch = npu_pipe.generate([short_audio, long_audio])
    assert batch.texts == [npu_pipe.generate(short_audio).texts[0], result.texts[0]]

    # Streamed tokens of consecutive windows are written without a separator, so only the resulting text is compared.
    streamed = npu_pipe.generate(long_audio, streamer=lambda _: False)
    assert streamed.texts == result.texts

    # A stop request of the streamer skips the remaining windows.
    stopped = npu_pipe.generate(long_audio, streamer=lambda _: True)
    assert len(stopped.perf_metrics.asr_raw_metrics.encode_inference_durations) == 1


@pytest.mark.skipif(**should_skip_npuw_tests())
@pytest.mark.parametrize("model_descr", get_whisper_models_list(tiny_only=True))
@pytest.mark.parametrize("sample_from_dataset", [{"sample_id": 0}], indirect=True)
def test_whisper_npu_pipeline_from_blob(model_descr, sample_from_dataset, tmp_path):
    _, _, _, cpu_pipe = read_asr_model(model_descr, pipeline_type=PipelineType.ASR)
    expected = cpu_pipe.generate(sample_from_dataset)

    blob_path = tmp_path / "compiled_model.blob"

    export_pipe = ov_genai.ASRPipeline(
        model_descr[1],
        "NPU",
        EXPORT_BLOB="YES",
        BLOB_PATH=str(blob_path),
        CACHE_MODE="OPTIMIZE_SPEED",
        **NPUW_CPU_PROPERTIES,
    )
    assert export_pipe.generate(sample_from_dataset).texts == expected.texts
    del export_pipe

    assert blob_path.is_file() and blob_path.stat().st_size > 0, "Blob was not exported"

    import_pipe = ov_genai.ASRPipeline(model_descr[1], "NPU", BLOB_PATH=str(blob_path), **NPUW_CPU_PROPERTIES)
    assert import_pipe.generate(sample_from_dataset).texts == expected.texts


@pytest.mark.parametrize(
    "pipelines_fixture",
    get_model_pipeline_pair_params([("openai/whisper-tiny", PipelineType.ASR)]),
    indirect=True,
)
@pytest.mark.parametrize("sample_from_dataset", [{"sample_id": 0}], indirect=True)
def test_asr_batch_requires_batch_capable_model(sample_from_dataset, pipelines_fixture):
    _, genai_pipe, _, _ = pipelines_fixture

    assert genai_pipe.generate([sample_from_dataset]).texts == genai_pipe.generate(sample_from_dataset).texts

    with pytest.raises(RuntimeError, match="only one audio per generate"):
        genai_pipe.generate([sample_from_dataset, sample_from_dataset])


@pytest.mark.transformers_lower_v5(reason="CVS-185784")
@pytest.mark.parametrize("model_descr", get_whisper_models_list(tiny_only=True))
@pytest.mark.parametrize("sample_from_dataset", [*get_fixture_params_for_n_whisper_dataset_samples(n=1)], indirect=True)
@pytest.mark.xfail(condition=(sys.platform == "darwin"), reason="Ticket - 173169")
def test_return_timestamps_short_form(model_descr, sample_from_dataset, pipeline_type):
    config_cls = get_config_cls(pipeline_type)
    run_pipeline_with_ref(
        model_id=model_descr[0],
        tmp_path=model_descr[1],
        sample=sample_from_dataset,
        generation_config=config_cls(return_timestamps=True),
        pipeline_type=pipeline_type,
    )


@pytest.mark.transformers_lower_v5(reason="CVS-185784")
@pytest.mark.parametrize("model_descr", get_whisper_models_list(tiny_only=True))
@pytest.mark.parametrize("sample_from_dataset", [{"sample_id": 1}], indirect=True)
@pytest.mark.xfail(condition=(sys.platform == "darwin"), reason="Ticket - 173169")
def test_return_timestamps_on_cut_sample(model_descr, sample_from_dataset, pipeline_type):
    sample_from_dataset = sample_from_dataset[: 30 * 16000]

    config_cls = get_config_cls(pipeline_type)
    run_pipeline_with_ref(
        model_id=model_descr[0],
        tmp_path=model_descr[1],
        sample=sample_from_dataset,
        generation_config=config_cls(return_timestamps=True),
        pipeline_type=pipeline_type,
    )


@pytest.mark.transformers_lower_v5(reason="CVS-185784")
@pytest.mark.parametrize("model_descr", get_whisper_models_list(tiny_only=True))
@pytest.mark.parametrize("sample_from_dataset", [*get_fixture_params_for_n_whisper_dataset_samples(n=1)], indirect=True)
@pytest.mark.parametrize("max_new_tokens", [1, 30])
@pytest.mark.xfail(condition=(sys.platform == "darwin"), reason="Ticket - 173169")
def test_return_timestamps_max_new_tokens_short_form(model_descr, sample_from_dataset, pipeline_type, max_new_tokens):
    config_cls = get_config_cls(pipeline_type)
    run_pipeline_with_ref(
        model_id=model_descr[0],
        tmp_path=model_descr[1],
        sample=sample_from_dataset,
        generation_config=config_cls(return_timestamps=True, language="en", max_new_tokens=max_new_tokens),
        pipeline_type=pipeline_type,
    )


@pytest.mark.transformers_lower_v5(reason="CVS-185784")
@pytest.mark.parametrize(
    "pipelines_fixture",
    get_model_pipeline_pair_params(
        [
            ("openai/whisper-tiny", PipelineType.ASR),
            ("openai/whisper-tiny", PipelineType.WHISPER),
            (QWEN3_ASR_MODEL_ID, PipelineType.ASR),
            (FUN_ASR_MODEL_ID, PipelineType.ASR),
        ]
    )
    + QWEN3_ASR_SPLIT_EXPORT_ASR_PARAMS,
    indirect=True,
)
@pytest.mark.parametrize(
    "sample_from_dataset", [*get_fixture_params_for_n_whisper_dataset_samples(n=10, long_form=True)], indirect=True
)
def test_longform_audio(sample_from_dataset, pipelines_fixture):
    hf_pipe, genai_pipe, model_id, pipeline_type = pipelines_fixture

    streamer_result = []

    config_cls = get_config_cls(pipeline_type)

    config = {}
    if model_id in (QWEN3_ASR_MODEL_ID, FUN_ASR_MODEL_ID):
        # tiny random model used for Qwen3-ASR testing.
        # it cannot predict language so we have to force it to prevent streamer autodetection prefix suppression
        # also max_new_tokens have to be set as model cannot stop at eos token
        config = {"language": "English", "max_new_tokens": 200}

    genai_result = run_genai(
        genai_pipe,
        sample_from_dataset,
        config=config_cls(return_timestamps=True, **config),
        streamer=lambda x: streamer_result.append(x),
    )

    hf_result = run_huggingface(
        hf_pipe,
        sample_from_dataset,
        config=ov_genai.ASRGenerationConfig(return_timestamps=True, **config),
    )

    compare_results(hf_result, genai_result)

    assert "".join(streamer_result) == hf_result["text"]


@pytest.mark.transformers_lower_v5(reason="CVS-185784")
@pytest.mark.parametrize("model_descr", get_whisper_models_list())
@pytest.mark.xfail(condition=(sys.platform == "darwin"), reason="Ticket - 173169")
def test_shortform(model_descr, pipeline_type):
    if model_descr[0] == "openai/whisper-tiny":
        pytest.xfail("Accuracy issue. Ticket CVS-185132")
    samples = []
    ds = load_dataset_via_snapshot("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation")

    for ds_row in ds:
        samples.append(ds_row["audio"]["array"])

    run_pipeline_with_ref(
        model_id=model_descr[0],
        tmp_path=model_descr[1],
        sample=samples,
        pipeline_type=pipeline_type,
    )


@pytest.fixture
def whisper_librispeech_10_openai_tiny_reference():
    json_path = pathlib.Path(__file__).parent / "data/whisper/librispeech_asr_dummy_10_openai_whisper_tiny_results.json"
    with open(json_path, "r", encoding="utf-8") as f:
        reference = json.load(f)
    return reference


def align_words_by_text(ref_words, test_words):
    """Align two word lists by matching their text content."""
    ref_texts = [w["word"].strip() for w in ref_words]
    test_texts = [w["word"].strip() for w in test_words]

    matcher = SequenceMatcher(None, ref_texts, test_texts)
    matches = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for i, j in zip(range(i1, i2), range(j1, j2)):
                matches.append((ref_words[i], test_words[j]))

    return matches


@pytest.mark.parametrize("model_descr", get_whisper_models_list(tiny_only=True))
@pytest.mark.xfail(condition=(sys.platform == "darwin"), reason="Ticket - 173169")
def test_word_level_timestamps(model_descr, whisper_librispeech_10_openai_tiny_reference, pipeline_type):
    ds = load_dataset_via_snapshot("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation").take(10)
    samples = [i["audio"]["array"] for i in ds]

    pipe = read_asr_model(model_descr, word_timestamps=True, pipeline_type=pipeline_type)[3]

    def openai_reference_to_words(reference):
        results = []
        for segment in reference["segments"]:
            for w in segment["words"]:
                results.append(
                    {
                        "word": w["word"],
                        "start_ts": w["start"],
                        "end_ts": w["end"],
                    }
                )
        return results

    matches = 0
    total_words = 0
    match_threshold = 0.02

    for i, sample in enumerate(samples):
        result = pipe.generate(
            sample,
            return_timestamps=True,
            word_timestamps=True,
        )
        words = result.words[0] if pipeline_type == PipelineType.ASR else result.words
        result_words = [
            {"word": get_word_text(w, pipeline_type), "start_ts": round(w.start_ts, 2), "end_ts": round(w.end_ts, 2)}
            for w in words
        ]

        reference = whisper_librispeech_10_openai_tiny_reference[i]
        reference_words = openai_reference_to_words(reference)

        aligned_words = align_words_by_text(reference_words, result_words)
        total_words += len(reference_words)

        for ref_word, test_word in aligned_words:
            start_diff = abs(ref_word["start_ts"] - test_word["start_ts"])
            end_diff = abs(ref_word["end_ts"] - test_word["end_ts"])

            if round(start_diff, 2) <= match_threshold and round(end_diff, 2) <= match_threshold:
                matches += 1

    assert total_words > 0
    accuracy = matches / total_words if total_words > 0 else 0
    assert accuracy > 0.95


@pytest.mark.parametrize("model_descr", get_whisper_models_list())
@pytest.mark.parametrize(
    "sample_from_dataset", [*get_fixture_params_for_n_whisper_dataset_samples(n=2, long_form=True)], indirect=True
)
@pytest.mark.xfail(condition=(sys.platform == "darwin"), reason="Ticket - 173169")
def test_longform_audio_with_word_level_timestamps(model_descr, sample_from_dataset, pipeline_type):
    genai_pipe = read_asr_model(model_descr, word_timestamps=True, pipeline_type=pipeline_type)[3]

    config_cls = get_config_cls(pipeline_type)
    config = config_cls(return_timestamps=True, word_timestamps=True)

    if model_descr[0] == "distil-whisper/distil-small.en":
        config.alignment_heads = [[2, 2], [3, 0], [3, 2], [3, 3], [3, 4], [3, 5]]

    genai_result = run_genai(
        genai_pipe,
        sample_from_dataset,
        config=config,
    )

    words = genai_result.words[0] if pipeline_type == PipelineType.ASR else genai_result.words
    assert len(words) > 0


@pytest.mark.transformers_lower_v5(reason="CVS-185784")
@pytest.mark.parametrize("model_descr", get_whisper_models_list(tiny_only=True))
@pytest.mark.parametrize(
    "sample_from_dataset", [*get_fixture_params_for_n_whisper_dataset_samples(n=2, long_form=True)], indirect=True
)
@pytest.mark.xfail(condition=(sys.platform == "darwin"), reason="Ticket - 173169")
@pytest.mark.parametrize("return_timestamps", [False, True])
def test_beam_search(model_descr, sample_from_dataset, pipeline_type, return_timestamps):
    # Cut to 30 seconds to keep this regression focused and limit CI cost.
    sample_from_dataset = sample_from_dataset[: 30 * 16000]
    _, _, hf_pipe, genai_pipe = read_asr_model(model_descr, pipeline_type=pipeline_type)
    config_cls = get_config_cls(pipeline_type)
    generation_config = config_cls(
        num_beams=2,
        return_timestamps=return_timestamps,
    )

    genai_result = run_genai(genai_pipe, sample_from_dataset, generation_config)
    hf_result = run_huggingface(hf_pipe, sample_from_dataset, generation_config)

    compare_results(hf_result, genai_result)


@pytest.mark.parametrize("model_descr", get_whisper_models_list(tiny_only=True))
@pytest.mark.parametrize("sample_from_dataset", [{"sample_id": 0}], indirect=True)
def test_initial_prompt_hotwords(model_descr, sample_from_dataset, pipeline_type):
    model_id, path, hf_pipe, genai_pipe = read_asr_model(model_descr, pipeline_type=pipeline_type)

    result = genai_pipe.generate(sample_from_dataset)
    assert "Kwilter" not in result.texts[0]
    assert "Quilter" in result.texts[0]

    # initial_prompt steers spelling of proper nouns
    result = genai_pipe.generate(sample_from_dataset, initial_prompt="Mr. Kwilter is known for his work.")
    assert "Kwilter" in result.texts[0]
    assert "Quilter" not in result.texts[0]

    result = genai_pipe.generate(sample_from_dataset, hotwords="Mr. Kwilter is known for his work.")
    assert "Kwilter" in result.texts[0]
    assert "Quilter" not in result.texts[0]


NO_SPEECH_PROB_REFERENCE_CASES = {
    "openai/whisper-tiny": (
        True,
        PipelineType.ASR,
        {"initial_prompt": "Mr. Kwilter is known for his work.", "hotwords": "Kwilter, Quilter"},
    ),
    # With timestamps and no context, the start-of-transcript token is the only prompt token of an English-only model.
    "distil-whisper/distil-small.en": (False, PipelineType.WHISPER, {"return_timestamps": True}),
}


@pytest.mark.parametrize("model_descr", get_whisper_models_list())
def test_no_speech_prob_matches_reference(model_descr):
    long_form, pipeline_type, generate_kwargs = NO_SPEECH_PROB_REFERENCE_CASES[model_descr[0]]
    audio = get_audio_dataset(long_form)[0]
    _, path, hf_pipe, _ = read_asr_model(model_descr)
    tokenizer, feature_extractor = hf_pipe.tokenizer, hf_pipe.feature_extractor
    # The default inference precision is f16 or bf16 on some hosts, which is too coarse for the 1e-3 tolerance.
    precision = {"INFERENCE_PRECISION_HINT": "f32"}
    full_logits_model = OVModelForSpeechSeq2Seq.from_pretrained(path, ov_config=precision, local_files_only=True)
    genai_pipe = get_pipeline_cls(pipeline_type)(path, "CPU", **precision, ENABLE_MMAP=False)

    # max_new_tokens=2 keeps windows 30 s apart and still runs one decoder step without the extra logits row.
    result = genai_pipe.generate(audio, return_no_speech_prob=True, max_new_tokens=2, **generate_kwargs)
    if pipeline_type == PipelineType.ASR:
        no_speech_probs = [metadata["no_speech_probs"] for metadata in result.metadata]
        default = genai_pipe.generate(audio, max_new_tokens=2, **generate_kwargs)
        assert not default.metadata or "no_speech_probs" not in default.metadata[0]
    else:
        no_speech_probs = result.no_speech_probs

    vocab = tokenizer.get_vocab()
    no_speech_token_id = vocab["<|nospeech|>"] if "<|nospeech|>" in vocab else vocab["<|nocaptions|>"]
    initial_prompt, hotwords = generate_kwargs.get("initial_prompt"), generate_kwargs.get("hotwords")
    window_frames = feature_extractor.nb_max_frames
    features = feature_extractor(audio, sampling_rate=16000, truncation=False, return_tensors="pt").input_features
    expected = []
    for offset in range(0, features.shape[-1], window_frames):
        window = features[..., offset : offset + window_frames]
        window = torch.nn.functional.pad(window, (0, window_frames - window.shape[-1]))
        context = []
        for text in (initial_prompt if offset == 0 else None, hotwords):
            if text:
                context += tokenizer.get_prompt_ids(text).tolist()[1:]
        prompt = [vocab["<|startofprev|>"]] + context if context else []
        decoder_input_ids = torch.tensor([prompt + [vocab["<|startoftranscript|>"]]])
        logits = full_logits_model(input_features=window, decoder_input_ids=decoder_input_ids).logits
        expected.append(torch.softmax(logits[0, -1].double(), dim=-1)[no_speech_token_id].item())

    if long_form:
        assert len(expected) > 1
    assert len(no_speech_probs) == 1
    assert no_speech_probs[0] == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize("model_descr", get_whisper_models_list(tiny_only=True))
@pytest.mark.parametrize("sample_from_dataset", [{"sample_id": 0}], indirect=True)
@pytest.mark.parametrize(
    "generate_kwargs",
    [
        pytest.param({}, id="greedy"),
        pytest.param(
            {"num_beams": 2, "return_timestamps": True},
            id="beam_search-timestamps",
            marks=pytest.mark.xfail(
                condition=(sys.platform == "darwin" and platform.machine() == "arm64"),
                reason="CVS-201229: CPU MatMul failure on macOS arm64; failed inference corrupts the compiled decoder",
                run=False,
            ),
        ),
    ],
)
def test_no_speech_prob_does_not_change_generation(model_descr, sample_from_dataset, generate_kwargs):
    genai_pipe = ov_genai.WhisperPipeline(read_asr_model(model_descr)[1], "CPU", ENABLE_MMAP=False)

    def output(result):
        chunks = [(chunk.start_ts, chunk.end_ts, chunk.text) for chunk in result.chunks or []]
        return result.texts, chunks, result.perf_metrics.get_num_generated_tokens()

    disabled = genai_pipe.generate(sample_from_dataset, return_no_speech_prob=False, **generate_kwargs)
    enabled = genai_pipe.generate(sample_from_dataset, return_no_speech_prob=True, **generate_kwargs)
    default = genai_pipe.generate(sample_from_dataset, **generate_kwargs)

    assert disabled.no_speech_probs is None
    assert default.no_speech_probs is None
    assert len(enabled.no_speech_probs) == 1
    assert len(enabled.no_speech_probs[0]) >= 1
    assert output(enabled) == output(disabled) == output(default)


@pytest.mark.transformers_lower_v5(reason="CVS-185784")
@pytest.mark.parametrize("model_descr", get_whisper_models_list(tiny_only=True))
@pytest.mark.parametrize("sample_from_dataset", [{"sample_id": 0}], indirect=True)
def test_random_sampling(model_descr, sample_from_dataset, pipeline_type):
    _, _, hf_pipe, genai_pipe = read_asr_model(model_descr, pipeline_type=pipeline_type)

    config_cls = get_config_cls(pipeline_type)
    config = config_cls(do_sample=True, top_p=0.01)

    genai_result = run_genai(
        genai_pipe,
        sample_from_dataset,
        config=config,
    )

    hf_result = run_huggingface(
        hf_pipe,
        sample_from_dataset,
        config=config,
    )

    compare_results(hf_result, genai_result)

    config.top_p = 0.6

    genai_result = run_genai(
        genai_pipe,
        sample_from_dataset,
        config=config,
    )

    hf_result = run_huggingface(
        hf_pipe,
        sample_from_dataset,
        config=config,
    )

    assert genai_result.texts[0] != hf_result["text"]


AVG_LOGPROB_TOLERANCE = 1e-3
SAMPLING_AVG_LOGPROB_TOLERANCE = 5e-3
EOT_LOGPROB_TOLERANCE = 5e-4


class ScoreRecorder(LogitsProcessor):
    def __init__(self) -> None:
        self.scores: list[torch.Tensor] = []

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        self.scores.append(scores[0].detach().clone())
        return scores


def openai_avg_logprob(token_logprobs: list[float], ends_with_eot: bool) -> float:
    return sum(token_logprobs) / (len(token_logprobs) - int(ends_with_eot) + 1)


def teacher_forced_logprobs(hf_pipe, sample, prompt: list[int], tokens: list[int], genai_config) -> list[float]:
    input_features = hf_pipe.feature_extractor(sample, sampling_rate=16000, return_tensors="pt").input_features
    decoder_input_ids = torch.tensor([prompt + tokens[:-1]])
    logits = hf_pipe.model(input_features=input_features, decoder_input_ids=decoder_input_ids).logits
    logits = logits[0, len(prompt) - 1 :]
    logits[:, genai_config.suppress_tokens] = -math.inf
    logits[0, genai_config.begin_suppress_tokens] = -math.inf
    logprobs = torch.log_softmax(logits, dim=-1)
    return [logprobs[step, token].item() for step, token in enumerate(tokens)]


@pytest.mark.parametrize("model_descr", get_whisper_models_list(tiny_only=True))
@pytest.mark.parametrize("sample_from_dataset", [{"sample_id": 0}], indirect=True)
@pytest.mark.parametrize("streamer_for_test", ["Streamer"], indirect=True)
@pytest.mark.parametrize(
    "generate_kwargs,avg_logprob_tolerance",
    [
        pytest.param({}, AVG_LOGPROB_TOLERANCE, id="greedy"),
        pytest.param(
            {"do_sample": True, "temperature": 0.7, "top_p": 0.9, "rng_seed": 42},
            SAMPLING_AVG_LOGPROB_TOLERANCE,
            id="sampling",
        ),
    ],
)
def test_avg_logprob_matches_teacher_forced_reference(
    model_descr, sample_from_dataset, streamer_for_test, generate_kwargs, avg_logprob_tolerance
):
    _, _, hf_pipe, genai_pipe = read_asr_model(model_descr)
    genai_config = genai_pipe.get_generation_config()
    streamer, result_handler = streamer_for_test

    disabled_result = genai_pipe.generate(
        sample_from_dataset, language="en", return_avg_logprob=False, **generate_kwargs
    )
    result = genai_pipe.generate(
        sample_from_dataset, language="en", return_avg_logprob=True, streamer=streamer, **generate_kwargs
    )

    assert disabled_result.avg_logprobs is None
    assert result.texts == disabled_result.texts

    tokens = result_handler.container.copy()
    prompt = [
        genai_config.decoder_start_token_id,
        genai_config.lang_to_id["<|en|>"],
        genai_config.transcribe_token_id,
        genai_config.no_timestamps_token_id,
    ]
    logprobs = teacher_forced_logprobs(hf_pipe, sample_from_dataset, prompt, tokens, genai_config)
    ends_with_eot = tokens[-1] == genai_config.eos_token_id
    expected = openai_avg_logprob(logprobs, ends_with_eot)
    assert len(result.avg_logprobs) == len(result.texts) == 1
    assert result.avg_logprobs[0] == pytest.approx([expected], abs=avg_logprob_tolerance)

    if not generate_kwargs:
        assert ends_with_eot
        result_handler.reset()
        truncated_result = genai_pipe.generate(
            sample_from_dataset,
            language="en",
            return_avg_logprob=True,
            streamer=streamer,
            max_new_tokens=len(tokens) - 1,
        )
        assert result_handler.container == tokens[:-1]
        truncated_expected = openai_avg_logprob(logprobs[:-1], ends_with_eot=False)
        assert truncated_result.avg_logprobs[0] == pytest.approx([truncated_expected], abs=AVG_LOGPROB_TOLERANCE)

        eot_contribution = len(tokens) * (result.avg_logprobs[0][0] - truncated_result.avg_logprobs[0][0])
        assert logprobs[-1] < -2 * EOT_LOGPROB_TOLERANCE
        assert eot_contribution == pytest.approx(logprobs[-1], abs=EOT_LOGPROB_TOLERANCE)


@pytest.mark.parametrize("model_descr", get_whisper_models_list(tiny_only=True))
@pytest.mark.parametrize("sample_from_dataset", [{"sample_id": 0}], indirect=True)
def test_avg_logprob_with_timestamps_matches_hf(model_descr, sample_from_dataset):
    _, _, hf_pipe, genai_pipe = read_asr_model(model_descr, pipeline_type=PipelineType.ASR)
    eos_token_id = genai_pipe.get_generation_config().eos_token_id

    result = genai_pipe.generate(sample_from_dataset, language="en", return_timestamps=True, return_avg_logprob=True)
    disabled_result = genai_pipe.generate(sample_from_dataset, language="en", return_timestamps=True)

    input_features = hf_pipe.feature_extractor(sample_from_dataset, sampling_rate=16000, return_tensors="pt")
    recorder = ScoreRecorder()
    hf_pipe.model.generate(
        input_features.input_features,
        language="en",
        task="transcribe",
        return_timestamps=True,
        logits_processor=LogitsProcessorList([recorder]),
    )
    logprobs = [torch.log_softmax(scores, dim=-1).max().item() for scores in recorder.scores]
    ends_with_eot = recorder.scores[-1].argmax().item() == eos_token_id

    expected = openai_avg_logprob(logprobs, ends_with_eot)
    assert len(result.metadata) == len(result.texts) == 1
    assert result.metadata[0]["avg_logprobs"] == pytest.approx([expected], abs=AVG_LOGPROB_TOLERANCE)
    assert disabled_result.texts == result.texts
    assert disabled_result.metadata is None


@pytest.mark.parametrize("model_descr", get_whisper_models_list(tiny_only=True))
@pytest.mark.parametrize("sample_from_dataset", [{"sample_id": 0, "long_form": True}], indirect=True)
def test_avg_logprob_longform_has_one_entry_per_window(model_descr, sample_from_dataset, pipeline_type):
    _, _, _, genai_pipe = read_asr_model(model_descr, pipeline_type=pipeline_type)

    result = genai_pipe.generate(sample_from_dataset, language="en", return_avg_logprob=True)

    if pipeline_type == PipelineType.ASR:
        assert len(result.metadata) == len(result.texts) == 1
        avg_logprobs = result.metadata[0]["avg_logprobs"]
    else:
        assert len(result.avg_logprobs) == len(result.texts) == 1
        avg_logprobs = result.avg_logprobs[0]
    num_windows = len(get_raw_metrics(result.perf_metrics, pipeline_type).encode_inference_durations)
    assert num_windows > 1
    assert len(avg_logprobs) == num_windows
    assert all(-math.inf < avg_logprob <= 0.0 for avg_logprob in avg_logprobs)


@pytest.mark.parametrize(
    "pipelines_fixture",
    get_model_pipeline_pair_params(
        [
            ("openai/whisper-tiny", PipelineType.ASR, {"word_timestamps": True}),
            ("openai/whisper-tiny", PipelineType.WHISPER, {"word_timestamps": True}),
            (QWEN3_ASR_MODEL_ID, PipelineType.ASR),
            (FUN_ASR_MODEL_ID, PipelineType.ASR),
        ]
    )
    + QWEN3_ASR_SPLIT_EXPORT_ASR_PARAMS,
    indirect=True,
)
@pytest.mark.parametrize("sample_from_dataset", [{"sample_id": 0}], indirect=True)
@pytest.mark.xfail(condition=(sys.platform == "darwin"), reason="Ticket - 173169")
def test_perf_metrics(sample_from_dataset, pipelines_fixture, request):
    _, genai_pipe, model_id, pipeline_type = pipelines_fixture
    # Qwen3-ASR split export extracts mel features inside the audio encoding stage.
    has_features_extraction = request.node.get_closest_marker("qwen3_asr_split_export") is None

    if model_id in (QWEN3_ASR_MODEL_ID, FUN_ASR_MODEL_ID):
        generate_kwargs = {"language": "English", "max_new_tokens": 200}
    else:
        generate_kwargs = {"return_timestamps": True, "word_timestamps": True}

    result = genai_pipe.generate(
        sample_from_dataset,
        **generate_kwargs,
    )

    perf_metrics = result.perf_metrics

    assert perf_metrics is not None

    assert perf_metrics.get_load_time() > 0
    assert perf_metrics.get_num_generated_tokens() > 0
    assert perf_metrics.get_num_input_tokens() == 0
    assert perf_metrics.get_ttft().mean > 0
    assert perf_metrics.get_tpot().mean > 0
    assert perf_metrics.get_ipot().mean > 0
    assert perf_metrics.get_throughput().mean > 0
    assert perf_metrics.get_inference_duration().mean > 0
    assert perf_metrics.get_generate_duration().mean > 0
    if model_id in (QWEN3_ASR_MODEL_ID, FUN_ASR_MODEL_ID):
        assert perf_metrics.get_tokenization_duration().mean > 0
    else:
        assert perf_metrics.get_tokenization_duration().mean == 0
    assert perf_metrics.get_detokenization_duration().mean > 0
    if has_features_extraction:
        assert perf_metrics.get_features_extraction_duration().mean > 0
    if model_id not in (QWEN3_ASR_MODEL_ID, FUN_ASR_MODEL_ID):
        assert perf_metrics.get_word_level_timestamps_processing_duration().mean > 0
    assert perf_metrics.get_encode_inference_duration().mean > 0
    assert perf_metrics.get_decode_inference_duration().mean > 0
    assert perf_metrics.get_sampling_duration().mean > 0

    # assert that calculating statistics manually from the raw counters we get the same results as from PerfMetrics
    raw_metrics = get_raw_metrics(perf_metrics, pipeline_type)

    if has_features_extraction:
        raw_dur = np.array(raw_metrics.features_extraction_durations) / 1000
        mean_dur, std_dur = perf_metrics.get_features_extraction_duration()
        assert np.allclose(mean_dur, np.mean(raw_dur))
        assert np.allclose(std_dur, np.std(raw_dur))
    else:
        assert len(raw_metrics.features_extraction_durations) == 0

    if model_id not in (QWEN3_ASR_MODEL_ID, FUN_ASR_MODEL_ID):
        assert len(raw_metrics.word_level_timestamps_processing_durations) == 1
        word_ts_raw_dur = np.array(raw_metrics.word_level_timestamps_processing_durations) / 1000
        mean_dur, std_dur = perf_metrics.get_word_level_timestamps_processing_duration()
        assert np.allclose(mean_dur, np.mean(word_ts_raw_dur))
        assert np.allclose(std_dur, np.std(word_ts_raw_dur))

    enc_raw_dur = np.array(raw_metrics.encode_inference_durations) / 1000
    mean_dur, std_dur = perf_metrics.get_encode_inference_duration()
    assert len(enc_raw_dur) > 0
    assert np.allclose(mean_dur, np.mean(enc_raw_dur))
    assert np.allclose(std_dur, np.std(enc_raw_dur))

    dec_raw_dur = np.array(raw_metrics.decode_inference_durations) / 1000
    mean_dur, std_dur = perf_metrics.get_decode_inference_duration()
    assert len(dec_raw_dur) > 0
    assert np.allclose(mean_dur, np.mean(dec_raw_dur))
    assert np.allclose(std_dur, np.std(dec_raw_dur))

    smp_raw_dur = np.array(perf_metrics.raw_metrics.sampling_durations) / 1000
    mean_dur, std_dur = perf_metrics.get_sampling_duration()
    assert len(smp_raw_dur) > 0
    assert np.allclose(mean_dur, np.mean(smp_raw_dur))
    assert np.allclose(std_dur, np.std(smp_raw_dur))


@pytest.fixture(params=["Streamer", "streamer_callback", "streamer_bool_callback"])
def streamer_for_test(request):
    class ResultHandler:
        def __init__(self, container: list[int] | list[str]):
            self.container: list[int] | list[str] = container

        def decode(self, tokenizer: ov_genai.Tokenizer) -> str:
            if type(self.container[0]) == int:
                return tokenizer.decode(typing.cast(list[int], self.container))
            return "".join(typing.cast(list[str], self.container))

        def reset(self) -> None:
            self.container.clear()

    class Streamer(ov_genai.StreamerBase):
        def __init__(self) -> None:
            super().__init__()
            self.tokens = []

        def write(self, token: int | list[int]) -> ov_genai.StreamingStatus:
            if type(token) == list:
                self.tokens += token
            else:
                self.tokens.append(token)
            return ov_genai.StreamingStatus.RUNNING

        def end(self) -> None:
            pass

    if request.param == "Streamer":
        streamer = Streamer()
        return streamer, ResultHandler(streamer.tokens)

    if request.param == "streamer_callback":
        texts = []

        def streamer_callback(subword):
            texts.append(subword)
            return ov_genai.StreamingStatus.RUNNING

        return streamer_callback, ResultHandler(texts)

    if request.param == "streamer_bool_callback":
        texts = []

        def streamer_bool_callback(subword):
            texts.append(subword)
            return False

        return streamer_bool_callback, ResultHandler(texts)


@pytest.mark.parametrize("sample_from_dataset", [{"sample_id": 0}], indirect=True)
@pytest.mark.parametrize(
    "pipelines_fixture",
    get_model_pipeline_pair_params(
        [
            ("openai/whisper-tiny", PipelineType.ASR),
            ("openai/whisper-tiny", PipelineType.WHISPER),
            (QWEN3_ASR_MODEL_ID, PipelineType.ASR),
            (FUN_ASR_MODEL_ID, PipelineType.ASR),
            (SENSEVOICE_SMALL_TINY_MODEL_ID, PipelineType.ASR),
        ]
    )
    + QWEN3_ASR_SPLIT_EXPORT_ASR_PARAMS,
    indirect=True,
)
def test_streamers(sample_from_dataset, pipelines_fixture, streamer_for_test):
    _, genai_pipe, model_id, pipeline_type = pipelines_fixture

    generate_kwargs = {}
    if model_id in (QWEN3_ASR_MODEL_ID, FUN_ASR_MODEL_ID):
        generate_kwargs = {"language": "English", "max_new_tokens": 30}

    streamer, result_handler = streamer_for_test

    result = genai_pipe.generate(sample_from_dataset, streamer=streamer, **generate_kwargs)

    expected = result.texts[0]

    assert expected == result_handler.decode(genai_pipe.get_tokenizer())
    result_handler.reset()

    config = genai_pipe.get_generation_config()
    genai_pipe.generate(sample_from_dataset, config, streamer=streamer, **generate_kwargs)

    assert expected == result_handler.decode(genai_pipe.get_tokenizer())
    result_handler.reset()

    genai_pipe.generate(sample_from_dataset, config, streamer=streamer, **generate_kwargs)

    assert expected == result_handler.decode(genai_pipe.get_tokenizer())
    result_handler.reset()

    genai_pipe.generate(sample_from_dataset, generation_config=config, streamer=streamer, **generate_kwargs)

    assert expected == result_handler.decode(genai_pipe.get_tokenizer())
    result_handler.reset()

    result = genai_pipe.generate(sample_from_dataset, return_timestamps=True, streamer=streamer, **generate_kwargs)

    assert expected == result_handler.decode(genai_pipe.get_tokenizer())

    if model_id == "openai/whisper-tiny" and isinstance(streamer, ov_genai.StreamerBase):
        chunks = result.chunks[0] if pipeline_type == PipelineType.ASR else result.chunks
        assert result.perf_metrics.get_num_generated_tokens() == (len(result_handler.container) + 2 * len(chunks) + 1)
    result_handler.reset()


@pytest.mark.parametrize("model_descr", get_whisper_models_list(tiny_only=True))
@pytest.mark.parametrize("sample_from_dataset", [{"sample_id": 0}], indirect=True)
def test_interrupted_streaming_leaves_pipeline_reusable(model_descr, sample_from_dataset):
    class RaiseOnThirdWrite(ov_genai.StreamerBase):
        def __init__(self) -> None:
            super().__init__()
            self.writes = 0

        def write(self, token: int | list[int]) -> ov_genai.StreamingStatus:
            self.writes += 1
            if self.writes == 3:
                raise ValueError("streamer failure")
            return ov_genai.StreamingStatus.RUNNING

        def end(self) -> None:
            pass

    _, path, _, _ = read_asr_model(model_descr)
    genai_pipe = ov_genai.WhisperPipeline(path, "CPU", ENABLE_MMAP=False)
    expected = genai_pipe.generate(sample_from_dataset, language="en").texts

    genai_pipe.generate(sample_from_dataset, language="en", min_new_tokens=200)
    assert genai_pipe.generate(sample_from_dataset, language="en").texts == expected

    with pytest.raises(ValueError, match="streamer failure"):
        genai_pipe.generate(sample_from_dataset, language="en", min_new_tokens=200, streamer=RaiseOnThirdWrite())

    assert genai_pipe.generate(sample_from_dataset, language="en").texts == expected


@pytest.mark.parametrize(
    "pipelines_fixture",
    get_model_pipeline_pair_params([(QWEN3_ASR_MODEL_ID, PipelineType.ASR)]) + QWEN3_ASR_SPLIT_EXPORT_ASR_PARAMS,
    indirect=True,
)
def test_qwen3_asr_streamer_rejects_multi_chunk_audio(pipelines_fixture):
    _, genai_pipe, _, _ = pipelines_fixture
    audio = np.zeros(1210 * 16000, dtype=np.float32)

    with pytest.raises(RuntimeError, match="Qwen3-ASR streaming supports audio up to 1200 seconds"):
        genai_pipe.generate(audio, language="English", max_new_tokens=1, streamer=lambda subword: False)


@pytest.mark.parametrize(
    "pipelines_fixture,device",
    [pytest.param(*case.values, "CPU", id=case.id, marks=case.marks) for case in QWEN3_ASR_SPLIT_EXPORT_ASR_PARAMS]
    + [
        pytest.param(
            (QWEN3_ASR_MODEL_ID, PipelineType.ASR, {"device": "NPU"}),
            "NPU",
            id="qwen3-asr-split-NPU",
            marks=[pytest.mark.qwen3_asr_split_export, pytest.mark.skipif(**should_skip_npuw_tests())],
        ),
    ],
    indirect=["pipelines_fixture"],
)
def test_qwen3_asr_split_multi_chunk_audio(pipelines_fixture, device):
    _, genai_pipe, _, _ = pipelines_fixture
    generation_options = {}
    if device == "NPU":
        with pytest.raises(RuntimeError, match="supports only the SDPA attention backend"):
            ov_genai.ASRPipeline(qwen3_asr_split_model_path(), device, ATTENTION_BACKEND="PA")
        generation_options["ignore_eos"] = True
    audio = make_deterministic_audio((66 if device == "NPU" else 1210) * 16000)

    results = [genai_pipe.generate(audio, language="English", max_new_tokens=4, **generation_options) for _ in range(2)]

    # Repeated calls must not leak state or metrics between generate() calls.
    assert results[0].texts == results[1].texts
    for result in results:
        assert len(result.texts) == 1
        asr_raw_metrics = result.perf_metrics.asr_raw_metrics
        assert len(asr_raw_metrics.encode_inference_durations) == 2
        assert len(asr_raw_metrics.decode_inference_durations) > 0
        assert result.perf_metrics.get_inference_duration().mean > 0
        if device == "NPU":
            assert result.perf_metrics.get_num_generated_tokens() == 8


@pytest.mark.parametrize("model_id", ["openai/whisper-tiny", QWEN3_ASR_MODEL_ID])
def test_attention_backend_without_paged_attention(model_id):
    _, path, _, _ = read_asr_model(
        (model_id, get_ov_cache_converted_models_dir() / model_id.split("/")[-1]), pipeline_type=PipelineType.ASR
    )

    ov_genai.ASRPipeline(path, "CPU", ATTENTION_BACKEND="SDPA")
    with pytest.raises(RuntimeError, match="attention backend is supported only for Qwen3-ASR split export"):
        ov_genai.ASRPipeline(path, "CPU", ATTENTION_BACKEND="PA")
    with pytest.raises(RuntimeError, match="Attention backend must be either 'PA' or 'SDPA'"):
        ov_genai.ASRPipeline(path, "CPU", ATTENTION_BACKEND="SDPA_BACKEND")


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
    assert [result.is_segment_end for result in results] == [False] * (len(results) - 1) + [True]
    assert all(result.segment_timestamp is None for result in results[:-1])
    assert results[-1].segment_timestamp is not None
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
    assert results[0].is_segment_end
    timestamp = results[0].segment_timestamp
    assert (timestamp.start_ts, timestamp.end_ts) == (0.0, num_samples / 16000)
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
@pytest.mark.parametrize("sample_from_dataset", [{"sample_id": 0}], indirect=True)
def test_asr_streaming_redecode_supports_repetition_penalty(pipelines_fixture, sample_from_dataset):
    # The repetition penalty covers prompt tokens, so a streaming decode pass must hand the request's prompt ids,
    # including the committed prefix, to the engine.
    _, genai_pipe, model_id, _ = pipelines_fixture
    audio = audio_of_length(sample_from_dataset, 2 * STREAMING_CHUNK_SAMPLES)
    generation_config = make_streaming_generation_config(model_id, max_new_tokens=16)
    generation_config.repetition_penalty = 1.1
    results = stream_audio(genai_pipe, audio, make_redecode_streaming_config(), generation_config)
    assert results
    assert results[-1].is_final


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


@pytest.mark.parametrize("pipelines_fixture", STREAMING_ASR_PARAMS, indirect=True)
def test_asr_streaming_session_final_result_covers_the_accepted_audio(pipelines_fixture):
    _, genai_pipe, model_id, _ = pipelines_fixture
    audio = make_deterministic_audio(3 * STREAMING_CHUNK_SAMPLES + 1234)
    session = ov_genai.ASRStreamingSession(
        genai_pipe, make_redecode_streaming_config(), make_streaming_generation_config(model_id, max_new_tokens=16)
    )
    try:
        results = []
        for start in range(0, len(audio), 5000):
            session.push(audio[start : start + 5000].tolist())
            with pytest.raises(RuntimeError, match="non-finite"):
                session.push([float("nan")])
            results.extend(drain_reads(session))
        session.end()
        results.extend(drain_reads(session))
    finally:
        del session

    assert_result_stream_invariants(results)
    timestamp = results[-1].segment_timestamp
    assert (timestamp.start_ts, timestamp.end_ts) == (0.0, len(audio) / 16000)


def test_asr_streaming_result_segment_fields():
    result = ov_genai.ASRStreamingResult()
    assert result.is_segment_end is False
    assert result.segment_timestamp is None
    result.is_segment_end = True
    result.segment_timestamp = None
    assert result.is_segment_end is True
    assert result.segment_timestamp is None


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
    # Qwen3ASRContinuousBatchingAdapter overrides max_streaming_sessions() to unbounded, since concurrent infer()
    # calls cooperatively share one ContinuousBatchingPipeline via step() rather than contending for exclusive
    # access to it. This drives two sessions concurrently from separate threads to exercise the mutex/condvar-
    # guarded add_request()/step() cooperation in Qwen3ASRContinuousBatchingAdapter::infer() itself, which is the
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
    # Qwen3ASRContinuousBatchingAdapter::infer_exclusive() (a plain generate() call) runs its chunks through
    # ContinuousBatchingPipeline::generate(), which requires sole use of the pipeline, so a streaming decode
    # (infer()) must not start while it runs.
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

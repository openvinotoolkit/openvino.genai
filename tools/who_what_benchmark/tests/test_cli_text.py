# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import pandas as pd
import pytest
import logging
import json
import sys

from functools import partial

from conftest import (
    assert_output_artifacts,
    convert_text_model,
    export_text_model,
    get_similarity,
    run_wwb,
    write_jsonl_dataset,
    write_les_predictor,
)
from wwb_local_datasets import TEXT_QUESTIONS


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# awq/gptq models are skipped for now: 180586
awq_model_id = "TitanML/tiny-mixtral-AWQ-4bit"
# model load failed - ticket: 178940, 180586
gptq_model_id = "ybelkada/opt-125m-gptq-4bit"

PA_IS_NOT_SUPPORTED = (
    "Continuous batching backend requires PagedAttention operation support, "
    "which is available on x86_64 or ARM64 platforms only"
)
OV_CONFIG = {"KV_CACHE_PRECISION": "f16", "ATTENTION_BACKEND": "PA"}
OV_CONFIG_LOG = f"INFO:whowhatbench.model_loaders:OpenVINO Config: {OV_CONFIG}"


def test_text_gt_data(tmp_path, opt125m_base_path):
    temp_file_name = tmp_path / "gt.csv"
    dataset_dir = write_jsonl_dataset(tmp_path / "dataset", "question", TEXT_QUESTIONS)
    run_wwb(
        [
            "--base-model",
            opt125m_base_path,
            "--gt-data",
            temp_file_name,
            "--dataset",
            dataset_dir,
            "--dataset-field",
            "question",
            "--split",
            "train",
            "--num-samples",
            "2",
            "--device",
            "CPU",
            "--short-prompt",
        ]
    )
    data = pd.read_csv(temp_file_name)
    assert list(data["prompts"].values) == TEXT_QUESTIONS[:2]


def test_text_output_directory(tmp_path, opt125m_base_path, opt125m_int8_path):
    temp_file_name = tmp_path / "gt.csv"
    output = run_wwb(
        [
            "--base-model",
            opt125m_base_path,
            "--gt-data",
            temp_file_name,
            "--target-model",
            opt125m_int8_path,
            "--num-samples",
            "2",
            "--device",
            "CPU",
            "--output",
            tmp_path,
            "--short-prompt",
            "--verbose",
        ]
    )
    assert "Metrics for model" in output
    assert "## Diff:" in output
    assert_output_artifacts(tmp_path)

    measurement_without_models = run_wwb([
        "--gt-data",
        temp_file_name,
        "--target-data",
        tmp_path / "target.csv",
        "--num-samples",
        "2",
        "--device",
        "CPU",
    ])
    assert "Metrics for model" in measurement_without_models


def test_text_hf_model(tmp_path):
    temp_file_name = tmp_path / "gt.csv"
    run_wwb(
        [
            "--base-model",
            "facebook/opt-125m",
            "--gt-data",
            temp_file_name,
            "--num-samples",
            "1",
            "--device",
            "CPU",
            "--short-prompt",
            "--hf",
        ]
    )
    data = pd.read_csv(temp_file_name)
    assert len(data["prompts"].values) == 1


@pytest.mark.parametrize("les_predictor", [False, True], ids=["default", "les_predictor"])
def test_text_genai_model(les_predictor, tmp_path, opt125m_base_path, opt125m_int8_path):
    extra_args = []
    if les_predictor:
        # CPU ignores the LES predictor after reading it: checks that --les-predictor reaches the pipeline
        extra_args = ["--les-predictor", write_les_predictor(tmp_path / "les_predictor.safetensors")]
    output_dir = tmp_path / "target"
    output = run_wwb(
        [
            "--base-model",
            opt125m_base_path,
            "--target-model",
            opt125m_int8_path,
            "--gt-data",
            tmp_path / "gt.csv",
            "--num-samples",
            "2",
            "--device",
            "CPU",
            "--genai",
            "--short-prompt",
            "--output",
            output_dir,
        ]
        + extra_args
    )
    assert "Metrics for model" in output
    assert "## Reference text" not in output
    if les_predictor:
        assert f"LES predictor: {extra_args[1]}" in output

    # GenAI generates both answers itself and doesn't compute reference-based metrics
    metrics = pd.read_csv(output_dir / "metrics.csv")
    assert "kl_divergency" not in metrics.columns
    assert metrics["similarity"].values[0] > 0.99


@pytest.mark.parametrize("as_file", [True, False], ids=["file", "json_string"])
def test_text_genai_cb_config(as_file, tmp_path, opt125m_base_path, opt125m_int8_path):
    if sys.platform == "darwin":
        pytest.xfail(PA_IS_NOT_SUPPORTED)
    cb_config = {
        "max_num_batched_tokens": 4096,
        "dynamic_split_fuse": True,
        "use_cache_eviction": True,
        "cache_eviction_config": {"start_size": 32, "recent_size": 32, "max_cache_size": 96},
    }
    cb_config_arg, ov_config_arg = json.dumps(cb_config), json.dumps(OV_CONFIG)
    if as_file:
        cb_config_arg, ov_config_arg = tmp_path / "cb_config.json", tmp_path / "ov_config.json"
        cb_config_arg.write_text(json.dumps(cb_config))
        ov_config_arg.write_text(json.dumps(OV_CONFIG))

    output = run_wwb(
        [
            "--base-model",
            opt125m_base_path,
            "--target-model",
            opt125m_int8_path,
            "--num-samples",
            "2",
            "--device",
            "CPU",
            "--genai",
            "--cb-config",
            cb_config_arg,
            "--ov-config",
            ov_config_arg,
            "--short-prompt",
        ]
    )
    assert "Metrics for model" in output
    assert "## Reference text" not in output
    # The configurations reach the GenAI APIs
    assert f"INFO:whowhatbench.wwb:cb_config: {cb_config}" in output
    assert OV_CONFIG_LOG in output


sd_main_model_id = "xf2022/tiny-random-qwen3-layer10"
sd_draft_model_id = "xf2022/tiny-random-qwen3-eagle3"


@pytest.fixture(scope="module")
def sd_main_model_path():
    return convert_text_model(sd_main_model_id, "tiny-random-qwen3-layer10", export_text_model)


@pytest.fixture(scope="module")
def sd_draft_model_path():
    return convert_text_model(
        sd_draft_model_id,
        "tiny-random-qwen3-eagle3",
        partial(export_text_model, trust_remote_code=True, ignore_mismatched_sizes=True),
    )


SD_SIMILARITY_THRESHOLD = 0.9
SD_COLUMNS = {
    "draft_processed_tokens",
    "draft_candidate_tokens",
    "num_accepted",
    "rejected_tokens",
    "acceptance_rate",
    "miss_rate",
}
SD_CONFIG = {"num_assistant_tokens": 5}
SD_TOPK_CONFIG = {"num_assistant_tokens": 6, "branching_factor": 3, "tree_depth": 2}
skip_sd_on_macos = pytest.mark.skipif(
    sys.platform == "darwin", reason="Speculative decoding requires PagedAttention, not supported on macOS"
)


@pytest.fixture(scope="module")
def sd_gt_data(tmp_path_factory, sd_main_model_path):
    gt_data = tmp_path_factory.mktemp("sd_gt") / "gt.csv"
    run_wwb(
        [
            "--base-model",
            sd_main_model_path,
            "--gt-data",
            gt_data,
            "--num-samples",
            "2",
            "--device",
            "CPU",
            "--genai",
            "--short-prompt",
        ]
    )
    reference = pd.read_csv(gt_data)
    assert SD_COLUMNS.isdisjoint(reference.columns)
    assert reference["answers"].map(lambda answer: isinstance(answer, str)).all()
    return gt_data


def run_sd_target(gt_data, sd_main_model_path, sd_draft_model_path, *extra_args) -> str:
    return run_wwb(
        [
            "--target-model",
            sd_main_model_path,
            "--gt-data",
            gt_data,
            "--num-samples",
            "2",
            "--device",
            "CPU",
            "--genai",
            "--short-prompt",
            "--draft-model",
            sd_draft_model_path,
            *extra_args,
        ]
    )


@skip_sd_on_macos
@pytest.mark.parametrize(
    "sd_config, as_file",
    [(SD_CONFIG, False), (SD_CONFIG, True), (SD_TOPK_CONFIG, False), (SD_TOPK_CONFIG, True)],
    ids=["json_string", "json_file", "topk", "topk_file"],
)
def test_text_genai_sd_generation_config(
    sd_config, as_file, tmp_path, sd_gt_data, sd_main_model_path, sd_draft_model_path
):
    sd_config_arg = json.dumps(sd_config)
    if as_file:
        sd_config_arg = tmp_path / "sd_config.json"
        sd_config_arg.write_text(json.dumps(sd_config))

    output_dir = tmp_path / "sd_output"
    output = run_sd_target(
        sd_gt_data,
        sd_main_model_path,
        sd_draft_model_path,
        "--sd-generation-config",
        sd_config_arg,
        "--output",
        output_dir,
    )
    assert "sd_generation_config:" in output
    assert "Metrics for model" in output
    similarity = get_similarity(output)
    assert similarity >= SD_SIMILARITY_THRESHOLD

    predictions = pd.read_csv(output_dir / "target.csv")
    assert len(predictions) == 2
    assert SD_COLUMNS.issubset(predictions.columns)
    assert predictions[list(SD_COLUMNS)].notna().all().all()
    assert predictions["answers"].map(lambda answer: isinstance(answer, str)).all()
    for row in predictions.itertuples():
        candidates = row.draft_candidate_tokens
        assert row.draft_processed_tokens >= 0
        assert row.num_accepted >= 0
        assert row.rejected_tokens >= 0
        if candidates:
            assert row.num_accepted + row.rejected_tokens == candidates
        assert row.acceptance_rate == pytest.approx(row.num_accepted / candidates * 100 if candidates else 0)
        assert row.miss_rate == pytest.approx(row.rejected_tokens / candidates * 100 if candidates else 0)


@skip_sd_on_macos
def test_text_genai_sd_generation_config_unsupported_key(sd_gt_data, sd_main_model_path, sd_draft_model_path):
    """Test --sd-generation-config warns on unsupported keys."""
    output = run_sd_target(
        sd_gt_data,
        sd_main_model_path,
        sd_draft_model_path,
        "--sd-generation-config",
        '{"num_assistant_tokens": 5, "unsupported_key": 99}',
    )
    assert "not supported" in output


@skip_sd_on_macos
def test_text_genai_sd_generation_config_override(sd_gt_data, sd_main_model_path, sd_draft_model_path):
    """Test --sd-generation-config overrides --num-assistant-tokens from cmdline."""
    output = run_sd_target(
        sd_gt_data,
        sd_main_model_path,
        sd_draft_model_path,
        "--num-assistant-tokens",
        "3",
        "--sd-generation-config",
        '{"num_assistant_tokens": 7}',
    )
    # JSON should override cmdline: num_assistant_tokens=7 takes precedence over --num-assistant-tokens=3
    assert "num_assistant_tokens (final): 7" in output
    assert "Metrics for model" in output
    similarity = get_similarity(output)
    assert similarity >= SD_SIMILARITY_THRESHOLD


@pytest.mark.parametrize(
    ("model_id"),
    [("optimum-intel-internal-testing/tiny-random-Phi3ForCausalLM")],
)
def test_text_chat_model(model_id, tmp_path):
    if sys.platform == "darwin":
        pytest.xfail("Ticket 183495")

    SIMILARITY_THRESHOLD = 0.9
    temp_file_name = tmp_path / "gt.csv"
    chat_model_path = convert_text_model(model_id, model_id.split("/")[1], export_text_model)

    run_wwb(
        [
            "--base-model",
            model_id,
            "--gt-data",
            temp_file_name,
            "--num-samples",
            "1",
            "--device",
            "CPU",
            "--model-type",
            "text-chat",
            "--hf",
            "--max_new_tokens",
            "10",
        ]
    )

    outputs_path = tmp_path / "optimum"
    output = run_wwb(
        [
            "--target-model",
            chat_model_path,
            "--gt-data",
            temp_file_name,
            "--num-samples",
            "1",
            "--device",
            "CPU",
            "--model-type",
            "text-chat",
            "--output",
            outputs_path,
            "--max_new_tokens",
            "10",
        ]
    )
    assert "Metrics for model" in output
    assert_output_artifacts(outputs_path)

    similarity = get_similarity(output)
    assert similarity >= SIMILARITY_THRESHOLD

    outputs_path = tmp_path / "genai"
    output = run_wwb(
        [
            "--target-model",
            chat_model_path,
            "--gt-data",
            temp_file_name,
            "--num-samples",
            "1",
            "--device",
            "CPU",
            "--model-type",
            "text-chat",
            "--genai",
            "--output",
            outputs_path,
            "--max_new_tokens",
            "10",
        ]
    )
    assert "Metrics for model" in output
    assert_output_artifacts(outputs_path)

    similarity = get_similarity(output)
    assert similarity >= SIMILARITY_THRESHOLD

# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import sys
import pytest
from conftest import (
    CAT_IMAGE,
    VIDEO,
    assert_output_artifacts,
    convert_model,
    get_similarity,
    run_wwb,
    wwb_default_datasets,
)

local_datasets = wwb_default_datasets(CAT_IMAGE, VIDEO)

QWEN3_EMBEDDING = "Qwen/Qwen3-Embedding-0.6B"
QWEN3_VL_EMBEDDING = "optimum-intel-internal-testing/tiny-random-qwen3-vl-embedding"


@pytest.mark.parametrize(
    ("model_id", "model_type", "batch_size", "similarity_threshold"),
    [
        pytest.param(
            "BAAI/bge-small-en-v1.5",
            "text-embedding",
            None,
            0.99,
            marks=pytest.mark.xfail(sys.platform == "darwin", reason="Hangs. Ticket 175534", run=False),
            id="bge",
        ),
        pytest.param(QWEN3_EMBEDDING, "text-embedding", 1, 0.99, id="qwen3-batch1"),
        pytest.param(QWEN3_EMBEDDING, "text-embedding", 12, 0.99, id="qwen3-batch12"),
        pytest.param(QWEN3_VL_EMBEDDING, "image-embedding", None, 0.9, id="qwen3-vl-image"),
        pytest.param(QWEN3_VL_EMBEDDING, "video-embedding", None, 0.9, id="qwen3-vl-video"),
    ],
)
def test_embeddings(model_id, model_type, batch_size, similarity_threshold, tmp_path):
    gt_file = tmp_path / "gt.csv"
    model_path = convert_model(model_id)
    common_args = ["--num-samples", "1", "--gt-data", gt_file, "--device", "CPU", "--model-type", model_type]
    if batch_size is not None:
        common_args += ["--embeds_batch_size", str(batch_size)]

    # Collect reference with HF model
    run_wwb(["--base-model", model_id, *common_args, "--hf"])

    for backend_args in ([], ["--genai"]):
        outputs_path = tmp_path / ("genai" if backend_args else "optimum")
        outputs = run_wwb(["--target-model", model_path, *common_args, *backend_args, "--output", outputs_path])
        assert "Metrics for model" in outputs
        assert_output_artifacts(outputs_path)
        assert (outputs_path / "target").exists()
        similarity = get_similarity(outputs)
        assert similarity >= similarity_threshold

    # test w/o models
    outputs = run_wwb(["--target-data", outputs_path / "target.csv", *common_args, "--genai"])
    assert get_similarity(outputs) == similarity

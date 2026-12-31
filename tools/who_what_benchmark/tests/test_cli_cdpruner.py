# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import pytest
import logging
import sys
from conftest import CAT_IMAGE, convert_model, run_wwb, wwb_default_datasets


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

local_datasets = wwb_default_datasets(CAT_IMAGE)

MODEL_ID = "optimum-intel-internal-testing/tiny-random-qwen2vl"
MODEL_TYPE = "visual-text"


@pytest.fixture(scope="module")
def hf_gt_data(tmp_path_factory):
    # The pruning settings apply to the GenAI target only, so the cases share the HF reference
    gt_file = tmp_path_factory.mktemp("cdpruner_gt") / "gt.csv"
    run_wwb(
        [
            "--base-model",
            MODEL_ID,
            "--num-samples",
            "1",
            "--gt-data",
            gt_file,
            "--device",
            "CPU",
            "--model-type",
            MODEL_TYPE,
            "--hf",
        ]
    )
    return gt_file


@pytest.mark.xfail(sys.platform == "darwin", reason="Ticket 173169", run=False)
@pytest.mark.xfail(
    sys.platform == "linux",
    reason="wwb aborts at interpreter shutdown with PyGILState_Release. Ticket 194373",
    strict=False,
)
@pytest.mark.parametrize(
    ("pruning_ratio", "pruner_info"),
    [
        ("0", "pruning_ratio is 0, pruning disabled!"),
        ("20", "Pruning Ratio: 20%"),
        ("100", "Original visual tokens and pruned visual tokens are the same!"),
    ],
)
def test_pruner_basic(pruning_ratio, pruner_info, hf_gt_data, tmp_path):
    output = run_wwb(
        [
            "--target-model",
            convert_model(MODEL_ID),
            "--num-samples",
            "1",
            "--gt-data",
            hf_gt_data,
            "--device",
            "CPU",
            "--model-type",
            MODEL_TYPE,
            "--genai",
            "--output",
            tmp_path,
            "--pruning_ratio",
            pruning_ratio,
            "--relevance_weight",
            "0.8",
        ],
        {"OPENVINO_LOG_LEVEL": "7"},
    )
    assert pruner_info in output

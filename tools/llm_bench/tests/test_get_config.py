# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest

from llm_bench_utils.model_utils import get_config

SCHEDULER_CONFIG = Path(__file__).resolve().parents[1] / "prompts" / "scheduler_config.json"


def test_get_config_accepts_same_config_as_file_and_string():
    config = json.loads(SCHEDULER_CONFIG.read_text(encoding="utf-8"))
    config_string = json.dumps(config)
    # longer than the 255 bytes file name limit
    assert len(config_string) > 255

    assert get_config(str(SCHEDULER_CONFIG)) == config
    assert get_config(config_string) == config


def test_get_config_reports_long_invalid_json():
    with pytest.raises(RuntimeError, match="json format is incorrect"):
        get_config('{"CACHE_DIR": "' + "a" * 300)

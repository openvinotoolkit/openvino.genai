# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from whowhatbench.utils import get_json_config


def test_get_json_config_accepts_same_config_as_file_and_string(tmp_path):
    # longer than the 255 bytes file name limit
    config = {"CACHE_DIR": "a" * 300}
    config_string = json.dumps(config)
    config_file = tmp_path / "ov_config.json"
    config_file.write_text(config_string, encoding="utf-8")

    assert get_json_config(str(config_file)) == config
    assert get_json_config(config_string) == config


def test_get_json_config_reports_long_invalid_json():
    with pytest.raises(RuntimeError, match="Failed to parse JSON config"):
        get_json_config('{"CACHE_DIR": "' + "a" * 300)

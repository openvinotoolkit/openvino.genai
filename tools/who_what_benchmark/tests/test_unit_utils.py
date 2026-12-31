# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import json

from whowhatbench.utils import get_json_config


def test_get_json_config_reads_utf8_file(tmp_path):
    expected = {"CACHE_DIR": "C:/Users/नमस्ते/cache"}
    config_file = tmp_path / "ov_config.json"
    config_file.write_text(json.dumps(expected, ensure_ascii=False), encoding="utf-8")

    assert get_json_config(str(config_file)) == expected

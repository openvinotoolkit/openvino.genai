# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import copy

from whowhatbench.model_loaders import get_scheduler_config_genai


def test_scheduler_config_can_be_built_twice_from_one_cb_config():
    # wwb.main() passes the same --cb-config dict when it loads the base and the target model
    cb_config = {
        "cache_size": 1,
        "use_sparse_attention": True,
        "sparse_attention_config": {"mode": "XATTENTION", "xattention_threshold": 0.5},
    }
    original = copy.deepcopy(cb_config)

    base = get_scheduler_config_genai(cb_config)
    target = get_scheduler_config_genai(cb_config)

    assert cb_config == original
    for scheduler_config in (base, target):
        assert scheduler_config.use_sparse_attention is True
        assert scheduler_config.sparse_attention_config.xattention_threshold == 0.5

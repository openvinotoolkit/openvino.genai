# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from whowhatbench.utils import genai_generator, is_bagel_model_dir
from whowhatbench.wwb import genai_noise_kwargs


@pytest.fixture
def bagel_dir(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "bagel"}))
    return tmp_path


def test_bagel_export_is_detected(bagel_dir):
    assert is_bagel_model_dir(bagel_dir)


def test_diffusers_export_is_not_bagel(bagel_dir):
    (bagel_dir / "model_index.json").write_text("{}")
    assert not is_bagel_model_dir(bagel_dir)


def test_other_config_is_not_bagel(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama"}))
    assert not is_bagel_model_dir(tmp_path)
    assert not is_bagel_model_dir(tmp_path / "missing")


class _Wrapper:
    def __init__(self, model_dir):
        self.model_dir = model_dir


def test_bagel_gets_the_seed_instead_of_a_generator(bagel_dir):
    generator = genai_generator(_Wrapper(bagel_dir), 42)
    assert generator == 42
    assert genai_noise_kwargs(generator) == {"rng_seed": 42}


def test_other_models_get_a_generator(tmp_path):
    (tmp_path / "model_index.json").write_text("{}")
    generator = genai_generator(_Wrapper(tmp_path), 42)
    assert not isinstance(generator, int)
    assert genai_noise_kwargs(generator) == {"generator": generator}

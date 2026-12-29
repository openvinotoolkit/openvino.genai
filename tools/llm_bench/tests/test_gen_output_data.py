# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the text size helpers in ``llm_bench_utils.gen_output_data``."""

import pytest

from llm_bench_utils.gen_output_data import (
    count_words,
    embed_iterate_data,
    gen_iterate_data,
    text_output_repr,
)


# --------------------------------------------------------------------------- #
# count_words                                                                  #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Hello, world.", 2),
        ("Hello , world .", 2),  # standalone punctuation is not a word
        ("- item one", 2),
        ("don't", 1),
        ("don’t", 1),  # typographic apostrophe
        ("state-of-the-art", 1),
        ("snake_case", 2),  # underscore separates, like punctuation
        ("  one\ttwo\n\nthree  ", 3),
        ("x = 3.14", 3),
        ("这是一个测试", 6),  # one word per CJK character
        ("カタカナ", 4),
        ("GPU加速", 3),  # a Latin run and each CJK character are separate
        ("Zażółć gęślą jaźń", 3),  # non-ASCII letters are word characters
        ("...", 0),
        ("", 0),
        (None, 0),
    ],
)
def test_count_words(text, expected):
    assert count_words(text) == expected


@pytest.mark.parametrize(
    "inputs, expected",
    [
        (["Hello, world.", 2], "text:2w/2t"),
        (["....", 5], "text:0w/5t"),
        (["  \n\t", 3], "text:0w/3t"),  # whitespace-only output, e.g. a run of EOS tokens
        (["", 2], "empty"),
    ],
)
def test_text_output_repr(inputs, expected):
    assert text_output_repr(*inputs) == expected


def test_gen_iterate_data_stores_text_tokens():
    assert gen_iterate_data(in_text_tokens=7)["input_text_tokens"] == 7
    assert gen_iterate_data(in_text_tokens=None)["input_text_tokens"] == ""
    assert gen_iterate_data()["input_text_tokens"] == ""


def test_embed_iterate_data_output_repr():
    assert embed_iterate_data()["output_repr"] == ""  # embeddings
    assert embed_iterate_data(output_repr="docs:2")["output_repr"] == "docs:2"  # rerankers


def test_embed_iterate_data_input_text_tokens():
    assert embed_iterate_data(in_text_tokens=5)["input_text_tokens"] == 5  # rerankers
    assert embed_iterate_data(in_text_tokens=None)["input_text_tokens"] == ""
    assert embed_iterate_data()["input_text_tokens"] == ""  # embeddings

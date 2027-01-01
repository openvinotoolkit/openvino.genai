# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

from whowhatbench.text_agent_evaluator import TextAgentEvaluator


def test_get_tokenizer_chat_template_falls_back_to_attribute_without_getter():
    """Tokenizers like openvino_genai.Tokenizer expose .chat_template without get_chat_template()."""
    tokenizer = SimpleNamespace(chat_template="{{ messages }}")

    assert TextAgentEvaluator._get_tokenizer_chat_template(tokenizer) == "{{ messages }}"


def test_get_tokenizer_chat_template_uses_getter_when_present():
    tokenizer = SimpleNamespace(
        chat_template="attr-template",
        get_chat_template=lambda: "getter-template",
    )

    assert TextAgentEvaluator._get_tokenizer_chat_template(tokenizer) == "getter-template"


def test_get_tokenizer_chat_template_falls_back_when_getter_returns_none():
    tokenizer = SimpleNamespace(
        chat_template="attr-template",
        get_chat_template=lambda: None,
    )

    assert TextAgentEvaluator._get_tokenizer_chat_template(tokenizer) == "attr-template"


def test_get_tokenizer_chat_template_falls_back_when_getter_raises():
    def failing_getter():
        raise ValueError("template lookup failed")

    tokenizer = SimpleNamespace(
        chat_template="attr-template",
        get_chat_template=failing_getter,
    )

    assert TextAgentEvaluator._get_tokenizer_chat_template(tokenizer) == "attr-template"


def test_get_tokenizer_chat_template_handles_none_and_missing_attribute():
    assert TextAgentEvaluator._get_tokenizer_chat_template(None) is None
    assert TextAgentEvaluator._get_tokenizer_chat_template(SimpleNamespace()) is None


def test_load_chat_template_reads_attribute_only_tokenizer():
    evaluator = object.__new__(TextAgentEvaluator)
    evaluator.chat_template_source = None
    tokenizer = SimpleNamespace(chat_template="{{ messages }}")

    assert evaluator._load_chat_template(model=None, tokenizer=tokenizer) == "{{ messages }}"

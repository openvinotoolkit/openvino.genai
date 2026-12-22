# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import sys
from types import SimpleNamespace

import pytest
from jinja2 import Template
from jinja2.exceptions import TemplateSyntaxError

from whowhatbench import text_agent_evaluator
from whowhatbench.text_agent_evaluator import TextAgentEvaluator

USER_MESSAGES = [{"role": "user", "content": "hi"}]

# Jinja comments only add the option names to the template source, which is what the evaluator looks at.
THINKING_TEMPLATES = {
    "neither": ("{{ messages | length }}", {}),
    "enable_thinking": ("{# enable_thinking #}{{ messages | length }}", {"enable_thinking": False}),
    "reasoning_effort": ("{# reasoning_effort #}{{ messages | length }}", {"reasoning_effort": "low"}),
    "both": ("{# enable_thinking reasoning_effort #}{{ messages | length }}", {"enable_thinking": False}),
}

# Condensed Qwen4-style template: generation blocks, tools, and the same thinking-settings validation.
QWEN4_LIKE_TEMPLATE = (
    "{%- set enable_thinking = enable_thinking | default(none) -%}"
    "{%- set reasoning_effort = reasoning_effort | default(none) -%}"
    "{%- if enable_thinking is false and reasoning_effort is not none and reasoning_effort != 'off' -%}"
    "{{- raise_exception('Conflicting thinking settings') -}}"
    "{%- endif -%}"
    "{%- set effort = 'off' if enable_thinking is false else (reasoning_effort or 'high') -%}"
    "<|im_start|>system\nReasoning effort is set to {{ effort }}."
    "{%- if tools %}\n{{ tools | tojson }}{% endif %}<|im_end|>{{ '\\n' }}"
    "{%- for message in messages -%}"
    "{%- if message['role'] == 'assistant' -%}"
    "<|im_start|>assistant\n<think></think>"
    "{%- generation -%}{{ message['content'] }}<|im_end|>{%- endgeneration -%}{{ '\\n' }}"
    "{%- else -%}"
    "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>{{ '\\n' }}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}<|im_start|>assistant\n<think></think>{%- endif -%}"
)


class FakeChatHistory:
    def __init__(self):
        self.messages = []
        self.extra_context = None

    def append(self, message):
        self.messages.append(message)

    def set_extra_context(self, extra_context):
        self.extra_context = extra_context


class FakeGenAITokenizer:
    def __init__(self, chat_template):
        self.chat_template = chat_template

    def set_chat_template(self, chat_template):
        self.chat_template = chat_template


class FakeGenAIModel:
    def __init__(self, chat_template):
        self.tokenizer = FakeGenAITokenizer(chat_template)

    def generate(self, history, **kwargs):
        return SimpleNamespace(texts=["answer"])


class FakeHFTokenizer:
    def __init__(self, chat_template=None, prompt="rendered prompt"):
        self.chat_template = chat_template
        self.prompt = prompt
        self.calls = []

    def get_chat_template(self):
        return self.chat_template

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return self.prompt


def make_evaluator(**attrs):
    evaluator = object.__new__(TextAgentEvaluator)
    defaults = {
        "max_new_tokens": 16,
        "num_assistant_tokens": 0,
        "assistant_confidence_threshold": 0.0,
        "empty_adapters": False,
        "chat_template_source": None,
    }
    evaluator.__dict__.update(defaults | attrs)
    return evaluator


def render(template, messages=None, tools=None):
    return make_evaluator()._render_messages_to_prompt(messages or USER_MESSAGES, tools, template)


@pytest.mark.parametrize(
    "template, expected",
    [
        ("{% generation %}body{% endgeneration %}", "body"),
        ("before {% generation %}body{% endgeneration %} after", "before body after"),
        ("{% generation %}{{ messages[0]['content'] }}{% endgeneration %}", "hi"),
        ("{% generation %}a{% endgeneration %}|{% generation %}b{% endgeneration %}", "a|b"),
        ("{% generation %}{% for i in range(3) %}{{ i }}{% endfor %}{% endgeneration %}", "012"),
        ("{% generation %}{% generation %}x{% endgeneration %}{% endgeneration %}", "x"),
        ("{% for m in messages %}{% generation %}{{ m['role'] }}{% endgeneration %};{% endfor %}", "user;"),
        ("{% if true %}{% generation %}yes{% endgeneration %}{% else %}no{% endif %}", "yes"),
        ("{% generation %}{% endgeneration %}", ""),
        (
            "head \n{%- generation -%}\n  body {{ messages[0]['content'] }}  \n{%- endgeneration -%}\n tail",
            "headbody hitail",
        ),
    ],
    ids=[
        "plain",
        "surrounding_text",
        "variable",
        "two_blocks",
        "loop_inside",
        "nested",
        "inside_loop",
        "inside_if",
        "empty",
        "whitespace_control",
    ],
)
def test_generation_tag_preserves_rendered_contents(template, expected):
    assert render(template) == expected


def test_generation_tag_keeps_assistant_turn_with_tool_calls():
    template = (
        "{% for m in messages %}<|{{ m['role'] }}|>"
        "{% if m['role'] == 'assistant' %}{% generation %}{{ m['content'] }}"
        "{% for c in m.get('tool_calls', []) %}[{{ c['name'] }}]{% endfor %}<|end|>{% endgeneration %}"
        "{% else %}{{ m['content'] }}<|end|>{% endif %}\n{% endfor %}"
        "{% if add_generation_prompt %}<|assistant|>{% endif %}"
    )
    messages = [*USER_MESSAGES, {"role": "assistant", "content": "hello", "tool_calls": [{"name": "f"}]}]

    assert render(template, messages) == "<|user|>hi<|end|>\n<|assistant|>hello[f]<|end|>\n<|assistant|>"


@pytest.mark.parametrize(
    "template", ["{% generation %}body", "{% generation %}body{% endif %}", "body{% endgeneration %}"]
)
def test_generation_tag_requires_matching_endgeneration(template):
    with pytest.raises(TemplateSyntaxError):
        render(template)


def test_unknown_tag_is_still_rejected():
    with pytest.raises(TemplateSyntaxError, match="unknown tag 'unknown'"):
        render("{% unknown %}x{% endunknown %}")


@pytest.mark.parametrize("case", THINKING_TEMPLATES)
def test_get_thinking_kwargs_selects_single_option(case):
    template, expected = THINKING_TEMPLATES[case]

    kwargs = make_evaluator()._get_thinking_kwargs(template)

    assert kwargs == expected
    assert len(kwargs) <= 1


@pytest.mark.parametrize("case", THINKING_TEMPLATES)
def test_render_never_receives_both_thinking_options(monkeypatch, case):
    template, expected = THINKING_TEMPLATES[case]
    render_kwargs = []
    original_render = Template.render

    def spy_render(self, *args, **kwargs):
        render_kwargs.append(kwargs)
        return original_render(self, *args, **kwargs)

    monkeypatch.setattr(Template, "render", spy_render)

    assert render(template) == "1"

    assert len(render_kwargs) == 1
    assert {k: v for k, v in render_kwargs[0].items() if k in ("enable_thinking", "reasoning_effort")} == expected
    assert render_kwargs[0]["add_generation_prompt"] is True


@pytest.mark.parametrize("case", THINKING_TEMPLATES)
@pytest.mark.parametrize("from_source", [False, True], ids=["model_template", "chat_template_source"])
def test_genai_extra_context_never_receives_both_thinking_options(monkeypatch, case, from_source):
    template, expected = THINKING_TEMPLATES[case]
    histories = []
    fake_genai = SimpleNamespace(
        ChatHistory=lambda: histories.append(FakeChatHistory()) or histories[-1], AdapterConfig=object
    )
    monkeypatch.setitem(sys.modules, "openvino_genai", fake_genai)
    evaluator = make_evaluator(chat_template_source="template.jinja" if from_source else None)
    model = FakeGenAIModel("unrelated template" if from_source else template)

    answer = evaluator._generate_genai(model, None, {"messages": USER_MESSAGES}, template if from_source else None)

    assert answer == "answer"
    assert model.tokenizer.chat_template == template
    assert len(histories) == 1
    assert histories[0].extra_context == (expected or None)


def test_qwen4_like_template_renders_without_conflicting_thinking_settings():
    prompt = make_evaluator()._build_templated_prompt(
        None, [*USER_MESSAGES, {"role": "assistant", "content": "hello"}], None, QWEN4_LIKE_TEMPLATE, "HF"
    )

    assert prompt == (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        "<|im_start|>user\nhi<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>hello<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>"
    )


def test_load_chat_template_reads_local_file(tmp_path):
    template_file = tmp_path / "chat_template.jinja"
    template_file.write_text("{{ messages }} \u00e9", encoding="utf-8")

    assert (
        make_evaluator(chat_template_source=str(template_file))._load_chat_template(None, FakeHFTokenizer("ignored"))
        == "{{ messages }} \u00e9"
    )


@pytest.mark.parametrize("scheme", ["http", "https"])
def test_load_chat_template_downloads_url(monkeypatch, scheme):
    url = f"{scheme}://host/chat_template.jinja"
    requests = []

    class FakeResponse:
        headers = SimpleNamespace(get_content_charset=lambda default: default)

        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return False

        def read(self):
            return "{{ 'url' }} \u00e9".encode("utf-8")

    class FakeOpener:
        def open(self, request, timeout):
            requests.append((request.full_url, request.get_method(), timeout))
            return FakeResponse()

    monkeypatch.setattr(text_agent_evaluator.urllib.request, "build_opener", lambda *handlers: FakeOpener())

    assert make_evaluator(chat_template_source=url)._load_chat_template(None, None) == "{{ 'url' }} \u00e9"
    assert requests == [(url, "GET", 30)]


def test_load_chat_template_from_model_id_retries_with_trust_remote_code(monkeypatch):
    calls = []

    def from_pretrained(source, trust_remote_code):
        calls.append((source, trust_remote_code))
        if not trust_remote_code:
            raise ValueError("needs remote code")
        return FakeHFTokenizer("custom template")

    monkeypatch.setattr(text_agent_evaluator, "AutoTokenizer", SimpleNamespace(from_pretrained=from_pretrained))

    assert (
        make_evaluator(chat_template_source="org/model")._load_chat_template(None, FakeHFTokenizer("ignored"))
        == "custom template"
    )
    assert calls == [("org/model", False), ("org/model", True)]


def test_load_chat_template_from_model_id_rejects_empty_template(monkeypatch):
    monkeypatch.setattr(
        text_agent_evaluator,
        "AutoTokenizer",
        SimpleNamespace(from_pretrained=lambda source, trust_remote_code: SimpleNamespace()),
    )

    with pytest.raises(ValueError, match="custom template is empty"):
        make_evaluator(chat_template_source="org/model")._load_chat_template(None, None)


def test_load_chat_template_falls_back_to_tokenizer_template():
    assert make_evaluator()._load_chat_template(None, FakeHFTokenizer("tokenizer template")) == "tokenizer template"


def test_load_chat_template_uses_tokenizer_attribute_when_getter_fails():
    class BrokenGetterTokenizer:
        chat_template = "attribute template"

        def get_chat_template(self):
            raise ValueError("no default template")

    assert make_evaluator()._load_chat_template(None, BrokenGetterTokenizer()) == "attribute template"


@pytest.mark.parametrize(
    "tokenizer", [None, FakeHFTokenizer(None), SimpleNamespace()], ids=["no_tokenizer", "no_template", "no_getter"]
)
def test_load_chat_template_returns_none_without_any_template(tokenizer):
    assert make_evaluator()._load_chat_template(None, tokenizer) is None


def test_build_templated_prompt_renders_explicit_template_without_tokenizer():
    tokenizer = FakeHFTokenizer()

    prompt = make_evaluator()._build_templated_prompt(
        tokenizer, USER_MESSAGES, None, "{{ messages[0]['content'] }}|{{ add_generation_prompt }}", "HF"
    )

    assert prompt == "hi|True"
    assert tokenizer.calls == []


def test_build_templated_prompt_passes_tools_to_explicit_template():
    tools = [{"type": "function", "function": {"name": "f"}}]

    prompt = make_evaluator()._build_templated_prompt(
        None, USER_MESSAGES, tools, "{{ tools[0]['function']['name'] }}", "HF"
    )

    assert prompt == "f"


@pytest.mark.parametrize(
    "tools, expected_kwargs",
    [
        (None, {"tokenize": False, "add_generation_prompt": True}),
        ([{"name": "f"}], {"tokenize": False, "add_generation_prompt": True, "tools": [{"name": "f"}]}),
    ],
)
def test_build_templated_prompt_uses_tokenizer_without_template(tools, expected_kwargs):
    tokenizer = FakeHFTokenizer()

    prompt = make_evaluator()._build_templated_prompt(tokenizer, USER_MESSAGES, tools, None, "HF")

    assert prompt == "rendered prompt"
    assert tokenizer.calls == [(USER_MESSAGES, expected_kwargs)]


@pytest.mark.parametrize("prompt", ["", "  \n", None])
def test_build_templated_prompt_rejects_empty_tokenizer_prompt(prompt):
    with pytest.raises(ValueError, match="Rendered prompt is empty"):
        make_evaluator()._build_templated_prompt(FakeHFTokenizer(prompt=prompt), USER_MESSAGES, None, None, "HF")


@pytest.mark.parametrize("tokenizer", [None, SimpleNamespace()], ids=["no_tokenizer", "no_apply_chat_template"])
def test_build_templated_prompt_requires_tokenizer_without_template(tokenizer):
    with pytest.raises(ValueError, match="Tokenizer with apply_chat_template is required"):
        make_evaluator()._build_templated_prompt(tokenizer, USER_MESSAGES, None, None, "HF")

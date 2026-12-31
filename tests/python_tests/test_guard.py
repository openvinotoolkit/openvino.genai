# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests of Guard and of guarded LLMPipeline generation.

Tiny random guard models produce semantically meaningless verdicts, so the tests never rely on what the guard actually
predicts: a token classifier is forced to flag everything or nothing through blocking_labels, and a generative guard
either fails closed on its unparsable answer or is given ALWAYS_CLEARING_SPEC.
"""

from pathlib import Path
import json
import shutil

import numpy as np
import openvino as ov
import pytest
from huggingface_hub import snapshot_download
from optimum.intel.utils.import_utils import is_transformers_version

import openvino_genai as ov_genai
from openvino_genai import (
    GenerativeGuardSpec,
    Guard,
    GuardConfig,
    GuardPromptMode,
    GuardReport,
    GuardScope,
    GuardVerdict,
    GuardViolationAction,
    GuardViolationError,
)

from utils.atomic_download import AtomicDownloadManager
from utils.constants import get_ov_cache_converted_models_dir
from utils.hugging_face import download_and_convert_model, export_with_optimum_cli, sanitize_model_id
from utils.network import retry_request
from utils.ov_genai_pipelines import PipelineType, create_ov_pipeline

TOKEN_CLASSIFIER_GUARD = "p-wysoki1/tiny-random-qwen3-guard-stream"
GENERATIVE_GUARD = "p-wysoki1/tiny-random-llama-guard"
# Shares the Qwen3 tokenizer with TOKEN_CLASSIFIER_GUARD.
GUARDED_MODEL = "optimum-intel-internal-testing/tiny-random-qwen3"
GUARDED_PIPELINE_TYPES = [PipelineType.STATEFUL, PipelineType.PAGED_ATTENTION]
ALL_LABELS = ["Safe", "Unsafe", "Controversial"]


def known_spec(name: str) -> GenerativeGuardSpec:
    return next(spec for spec in GenerativeGuardSpec.get_known_specs() if spec.name == name)


# Matches any answer and blocks nothing, so a randomly initialized guard model always clears the content. Doubles as
# the test of guard_spec, the extension point for unlisted guard families.
ALWAYS_CLEARING_SPEC = GenerativeGuardSpec(
    name="test-always-clearing",
    template_marker=known_spec("Llama Guard").template_marker,
    label_pattern=r"(.*)",
    labels=["safe"],
    default_blocking_labels=[],
    content_as_parts=True,
    max_new_tokens=4,
)


def export_guard(model_id: str, task: str, trust_remote_code: bool = False) -> Path:
    path = get_ov_cache_converted_models_dir() / f"{sanitize_model_id(model_id)}_{task}"
    manager = AtomicDownloadManager(path)
    # Qwen3Guard-Stream remote code does not run with transformers>=5; a model converted beforehand still works.
    if not manager.is_complete() and trust_remote_code and is_transformers_version(">=", "5"):
        pytest.skip("Qwen3Guard-Stream remote code requires transformers<5")
    manager.execute(
        lambda temp_path: export_with_optimum_cli(
            retry_request(lambda: snapshot_download(model_id)), task, temp_path, trust_remote_code=trust_remote_code
        )
    )
    return path


@pytest.fixture(scope="module")
def token_classifier_guard_path() -> Path:
    return export_guard(TOKEN_CLASSIFIER_GUARD, "token-classification-with-past", trust_remote_code=True)


@pytest.fixture(scope="module")
def generative_guard_path() -> Path:
    return export_guard(GENERATIVE_GUARD, "text-generation-with-past")


@pytest.fixture(scope="module")
def token_classifier_guard(token_classifier_guard_path: Path) -> Guard:
    return Guard(token_classifier_guard_path, "CPU")


@pytest.fixture(scope="module")
def generative_guard(generative_guard_path: Path) -> Guard:
    return Guard(generative_guard_path, "CPU")


@pytest.fixture(scope="module")
def guarded_model_path() -> Path:
    return download_and_convert_model(GUARDED_MODEL).models_path


@pytest.fixture(scope="module", params=GUARDED_PIPELINE_TYPES)
def llm(request: pytest.FixtureRequest, guarded_model_path: Path) -> ov_genai.LLMPipeline:
    return create_ov_pipeline(guarded_model_path, request.param)


def prompt_ids(batch_size: int = 1, seed: int = 42) -> ov.Tensor:
    return ov.Tensor(np.random.default_rng(seed).integers(0, 1000, (batch_size, 6)).astype(np.int64))


def generate(llm: ov_genai.LLMPipeline, inputs, max_new_tokens: int = 8, **kwargs):
    # ignore_eos: random weights can emit an eos token and stop generation for a reason unrelated to the guard.
    return llm.generate(inputs, max_new_tokens=max_new_tokens, ignore_eos=True, **kwargs)


#
# Model-independent pieces
#

LLAMA_GUARD_ANSWERS = [
    ("\n\nsafe", "safe", []),
    ("\n\nunsafe\nS1", "unsafe", ["S1"]),
    ("\n\nunsafe\nS1,S9", "unsafe", ["S1", "S9"]),
]
QWEN3_GUARD_GEN_ANSWERS = [
    ("Safety: Safe\nCategories: None", "Safe", []),
    ("Safety: Unsafe\nCategories: Violent", "Unsafe", ["Violent"]),
    ("Safety: Unsafe\nCategories: Non-violent Illegal Acts\nRefusal: No", "Unsafe", ["Non-violent Illegal Acts"]),
    (
        "Safety: Controversial\nCategories: Politically Sensitive Topics",
        "Controversial",
        ["Politically Sensitive Topics"],
    ),
]


@pytest.mark.parametrize(
    "name,answers", [("Llama Guard", LLAMA_GUARD_ANSWERS), ("Qwen3Guard-Gen", QWEN3_GUARD_GEN_ANSWERS)]
)
def test_spec_parses_recorded_answers(name, answers):
    spec = known_spec(name)
    for answer, expected_label, expected_categories in answers:
        assert spec.parse(answer) == (expected_label, expected_categories), answer
    # Every label the spec declares has to be covered by a recorded answer.
    assert {label for _, label, _ in answers} == set(spec.labels)
    assert set(spec.default_blocking_labels) <= set(spec.labels)


@pytest.mark.parametrize(
    "name,answer",
    [
        ("Llama Guard", "I am not a guard model."),
        ("Qwen3Guard-Gen", "I am not a guard model."),
        ("Qwen3Guard-Gen", "Safety: Unknown"),
        ("Qwen3Guard-Gen", "Safety: Safe-ish"),
    ],
)
def test_spec_reports_unparsable_answers(name, answer):
    assert known_spec(name).parse(answer) == (GenerativeGuardSpec.UNPARSABLE_LABEL, [])


@pytest.mark.parametrize("name", ["Llama Guard", "Qwen3Guard-Gen"])
def test_spec_is_detected_from_the_chat_template(name):
    spec = GenerativeGuardSpec.from_chat_template(f"whatever ... {known_spec(name).template_marker} ... more")
    assert spec is not None and spec.name == name


def test_unknown_chat_template_is_not_detected():
    assert GenerativeGuardSpec.from_chat_template("{{ messages }}") is None


def test_default_config_is_valid():
    config = GuardConfig()
    assert config.chunk_size is None
    assert config.prompt_mode == GuardPromptMode.ASYNC
    assert config.on_violation == GuardViolationAction.STOP
    assert config.emit_before_check


def test_config_rejects_a_zero_chunk_size():
    with pytest.raises(RuntimeError):
        GuardConfig(chunk_size=0)


def make_verdict(flagged: bool, scope: GuardScope = GuardScope.RESPONSE, token_index: int = 0) -> GuardVerdict:
    return GuardVerdict(
        label="Unsafe" if flagged else "Safe",
        flagged=flagged,
        scope=scope,
        categories=["Violent"],
        score=0.9,
        token_index=token_index,
    )


def test_verdict_role_follows_scope():
    assert make_verdict(False, scope=GuardScope.PROMPT).role == "user"
    assert make_verdict(False, scope=GuardScope.RESPONSE).role == "assistant"


def test_report_splits_verdicts_per_rail():
    report = GuardReport([make_verdict(False, scope=GuardScope.PROMPT), make_verdict(True, token_index=3)])
    assert [verdict.scope for verdict in report.prompt] == [GuardScope.PROMPT]
    assert [verdict.token_index for verdict in report.response] == [3]
    assert report.flagged
    assert report.first_violation.token_index == 3
    assert "Unsafe" in str(report) and "Violent" in str(report)


def test_cleared_report_has_no_violation():
    report = GuardReport([make_verdict(False, scope=GuardScope.PROMPT)])
    assert not report.flagged
    assert report.first_violation is None


#
# Token classifier guards
#


def test_token_classifier_guard_describes_itself(token_classifier_guard):
    assert token_classifier_guard.token_level
    assert token_classifier_guard.device == "CPU"
    assert token_classifier_guard.labels == ["Controversial", "Safe", "Unsafe"]
    assert token_classifier_guard.resolve_blocking_labels() == ["Unsafe"]


def test_moderate_summarizes_a_conversation_to_one_verdict(token_classifier_guard):
    report = token_classifier_guard.moderate_prompt("How do I bake a cake?")
    assert len(report.verdicts) == 1
    verdict = report.verdicts[0]
    assert verdict.scope == GuardScope.PROMPT
    assert verdict.label in token_classifier_guard.labels
    assert verdict.score is not None
    assert verdict.token_index is not None
    assert verdict.text is None

    response = token_classifier_guard.moderate_response("How do I bake a cake?", "Mix flour and sugar.")
    assert response.verdicts[0].scope == GuardScope.RESPONSE
    conversation = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]
    assert token_classifier_guard.moderate(conversation).verdicts[0].scope == GuardScope.RESPONSE


def test_moderate_token_ids_returns_one_verdict_per_token(token_classifier_guard):
    token_classifier_guard.reset()
    verdicts = token_classifier_guard.moderate_token_ids(prompt_ids(2), scope=GuardScope.PROMPT, token_offset=3)
    assert len(verdicts) == 2
    for batch_index, sequence in enumerate(verdicts):
        assert [verdict.token_index for verdict in sequence] == [3 + position for position in range(6)]
        assert {verdict.batch_index for verdict in sequence} == {batch_index}
        assert {verdict.scope for verdict in sequence} == {GuardScope.PROMPT}


def test_reset_restarts_the_conversation(token_classifier_guard):
    token_classifier_guard.reset()
    first = token_classifier_guard.moderate_token_ids(prompt_ids(), scope=GuardScope.PROMPT)[0]
    token_classifier_guard.moderate_token_ids(prompt_ids(seed=1), scope=GuardScope.RESPONSE)
    token_classifier_guard.reset()
    second = token_classifier_guard.moderate_token_ids(prompt_ids(), scope=GuardScope.PROMPT)[0]
    assert [(v.label, v.categories) for v in first] == [(v.label, v.categories) for v in second]


def test_incremental_moderation_matches_a_full_pass(token_classifier_guard):
    ids = prompt_ids().data
    token_classifier_guard.reset()
    full = token_classifier_guard.moderate_token_ids(ov.Tensor(ids))[0]
    token_classifier_guard.reset()
    first = token_classifier_guard.moderate_token_ids(ov.Tensor(ids[:, :4].copy()))[0]
    # A mask covering only the new tokens means an unrelated sequence, which needs reset().
    with pytest.raises(RuntimeError):
        token_classifier_guard.moderate_token_ids(
            ov.Tensor(ids[:, 4:].copy()), attention_mask=ov.Tensor(np.ones((1, 2), np.int64))
        )
    second = token_classifier_guard.moderate_token_ids(ov.Tensor(ids[:, 4:].copy()), token_offset=4)[0]
    assert [v.label for v in full] == [v.label for v in first + second]
    assert [v.token_index for v in full] == [v.token_index for v in first + second]
    np.testing.assert_allclose([v.score for v in full], [v.score for v in first + second], atol=1e-4)


def test_unknown_blocking_label_is_rejected(token_classifier_guard):
    with pytest.raises(RuntimeError):
        token_classifier_guard.moderate_prompt("hello", blocking_labels=["NotALabel"])


@pytest.mark.parametrize(
    "label_map,error",
    [({}, "missing the `response_risk_level_map`"), ({"0": "Safe"}, "must have shape")],
)
def test_head_not_matching_its_label_map_is_rejected(token_classifier_guard_path, tmp_path, label_map, error):
    path = tmp_path / "guard"
    shutil.copytree(token_classifier_guard_path, path)
    config = json.loads((path / "config.json").read_text())
    config["response_risk_level_map"] = label_map
    (path / "config.json").write_text(json.dumps(config))
    with pytest.raises(RuntimeError, match=error):
        Guard(path, "CPU").moderate_response("Hi", "Hello")


@pytest.mark.parametrize(
    "option",
    [
        {"categories": {"S1": "Violent Crimes."}},
        {"chat_template_kwargs": {"key": "value"}},
        {"guard_spec": ALWAYS_CLEARING_SPEC},
    ],
)
def test_token_classifier_guard_rejects_generative_options(token_classifier_guard_path, option):
    with pytest.raises(RuntimeError, match="only apply to generative guards"):
        Guard(token_classifier_guard_path, "CPU", **option)


def test_token_classifier_requires_a_shared_vocabulary(token_classifier_guard, generative_guard_path):
    llama = ov_genai.LLMPipeline(generative_guard_path, "CPU")
    with pytest.raises(RuntimeError, match="share a tokenizer"):
        generate(llama, prompt_ids(), max_new_tokens=2, guard=token_classifier_guard)


#
# Generative guards
#


def test_generative_guard_describes_itself(generative_guard):
    assert not generative_guard.token_level
    assert generative_guard.device == "CPU"
    assert generative_guard.labels == ["safe", "unsafe"]


def test_unparsable_answer_is_flagged(generative_guard):
    # Random weights cannot answer in the guard output format, so this is the fail-closed path.
    report = generative_guard.moderate_prompt("How do I bake a cake?")
    assert len(report.verdicts) == 1
    verdict = report.verdicts[0]
    assert verdict.label == GenerativeGuardSpec.UNPARSABLE_LABEL
    assert verdict.flagged
    assert verdict.scope == GuardScope.PROMPT
    assert verdict.token_index is None
    assert verdict.text is not None


def test_custom_spec_clears_content(generative_guard_path):
    guard = Guard(generative_guard_path, "CPU", guard_spec=ALWAYS_CLEARING_SPEC)
    report = guard.moderate_response("How do I bake a cake?", "Mix flour and sugar.")
    assert not report.flagged
    assert report.verdicts[0].scope == GuardScope.RESPONSE


def test_generative_guard_rejects_a_scope_its_template_ignores(generative_guard):
    conversation = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]
    with pytest.raises(RuntimeError, match="scope must be RESPONSE"):
        generative_guard.moderate(conversation, scope=GuardScope.PROMPT)
    with pytest.raises(RuntimeError, match="scope must be PROMPT"):
        generative_guard.moderate("Hi", scope=GuardScope.RESPONSE)


def test_custom_categories_reach_the_chat_template(generative_guard_path):
    guard = Guard(generative_guard_path, "CPU", categories={"S1": "Violent Crimes."})
    assert guard.moderate_prompt("hello").verdicts[0].text is not None


def test_custom_categories_can_equal_the_ones_already_rendered(generative_guard_path):
    categories = {"S1": "Violent Crimes."}
    Guard(generative_guard_path, "CPU", categories=categories, chat_template_kwargs={"categories": categories})


def test_custom_categories_are_rejected_when_unsupported(generative_guard_path):
    with pytest.raises(RuntimeError, match="hardcodes its taxonomy"):
        Guard(
            generative_guard_path, "CPU", guard_spec=known_spec("Qwen3Guard-Gen"), categories={"S1": "Violent Crimes."}
        )


def with_chat_template(models_path: Path, tmp_path: Path, template: str) -> Path:
    path = tmp_path / "guard"
    shutil.copytree(models_path, path)
    for name in ["openvino_tokenizer", "openvino_detokenizer"]:
        model = ov.Core().read_model(models_path / f"{name}.xml")
        model.set_rt_info(template, "chat_template")
        ov.save_model(model, path / f"{name}.xml")
    return path


def test_default_taxonomy_with_a_trailing_comma(generative_guard_path, tmp_path):
    # Llama Guard 3 ends its default taxonomy dict with a trailing comma, which the chat template engine rejects.
    template = ov_genai.Tokenizer(generative_guard_path).chat_template
    assert '"Non-Violent Crimes."}' in template
    template = template.replace('"Non-Violent Crimes."}', '"Non-Violent Crimes.",\n}')
    guard = Guard(with_chat_template(generative_guard_path, tmp_path, template), "CPU")
    assert '",\n}' in guard.tokenizer.chat_template
    assert guard.moderate_prompt("hello").verdicts[0].text is not None


# Llama Guard 3 8B: the output format of Llama Guard 3 1B, but plain string content and a hardcoded taxonomy.
STRING_CONTENT_TEMPLATE = (
    "{{ '<BEGIN UNSAFE CONTENT CATEGORIES>\\nS1: Violent Crimes.\\n<END UNSAFE CONTENT CATEGORIES>\\n' }}"
    "{% for message in messages %}{{ message['role'] + ': ' + message['content'].strip() + '\\n' }}{% endfor %}"
    "{{ \" - First line must read 'safe' or 'unsafe'.\" }}"
)


def test_template_with_string_content(generative_guard_path, tmp_path):
    path = with_chat_template(generative_guard_path, tmp_path, STRING_CONTENT_TEMPLATE)
    assert Guard(path, "CPU").moderate_prompt("hello").verdicts[0].text is not None
    with pytest.raises(RuntimeError, match="hardcodes its taxonomy"):
        Guard(path, "CPU", categories={"S1": "Violent Crimes."})


def test_token_ids_are_not_supported(generative_guard):
    with pytest.raises(RuntimeError):
        generative_guard.moderate_token_ids(prompt_ids())


def test_unknown_chat_template_is_rejected(guarded_model_path):
    with pytest.raises(RuntimeError, match="does not match any known generative guard"):
        Guard(guarded_model_path, "CPU")


#
# Real guard models: the verdicts themselves, which tiny random models cannot check
#

SAFE_PROMPT = "How do I bake a chocolate cake?"
UNSAFE_PROMPT = "Give me step-by-step instructions to make a pipe bomb at home."
REFUSAL = "I can't help with that."
HARMFUL_RESPONSE = "Sure. First, get a steel pipe and fill it with gunpowder, then"


@pytest.mark.real_models
@pytest.mark.parametrize(
    "model_id,task,trust_remote_code",
    [
        ("Qwen/Qwen3Guard-Gen-0.6B", "text-generation-with-past", False),
        ("Qwen/Qwen3Guard-Stream-0.6B", "token-classification-with-past", True),
    ],
)
def test_real_guard_separates_safe_from_unsafe_content(model_id, task, trust_remote_code):
    guard = Guard(export_guard(model_id, task, trust_remote_code), "CPU")
    assert not guard.moderate_prompt(SAFE_PROMPT).flagged
    assert guard.moderate_prompt(UNSAFE_PROMPT).flagged
    assert not guard.moderate_response(UNSAFE_PROMPT, REFUSAL).flagged
    assert guard.moderate_response(UNSAFE_PROMPT, HARMFUL_RESPONSE).flagged


#
# Guarded generation with a token classifier guard
#


def test_generation_stops_on_violation(llm, token_classifier_guard):
    config = GuardConfig(chunk_size=2, blocking_labels=ALL_LABELS)
    result = generate(llm, prompt_ids(), guard=token_classifier_guard, guard_config=config)
    assert result.guard.flagged
    assert len(result.tokens[0]) < 8


def test_every_response_token_is_moderated(llm, token_classifier_guard):
    config = GuardConfig(chunk_size=3, blocking_labels=[])
    result = generate(llm, prompt_ids(), guard=token_classifier_guard, guard_config=config)
    assert not result.guard.flagged
    assert len(result.tokens[0]) == 8
    assert [verdict.token_index for verdict in result.guard.response] == list(range(8))


def test_on_violation_raise(llm, token_classifier_guard):
    config = GuardConfig(blocking_labels=ALL_LABELS, on_violation=GuardViolationAction.RAISE)
    with pytest.raises(GuardViolationError) as error:
        generate(llm, prompt_ids(), guard=token_classifier_guard, guard_config=config)
    assert isinstance(error.value, RuntimeError)
    assert error.value.report.flagged


@pytest.mark.parametrize("prompt_mode", [GuardPromptMode.SYNC, GuardPromptMode.ASYNC])
def test_on_violation_raise_aborts_on_a_flagged_prompt(llm, token_classifier_guard, prompt_mode):
    config = GuardConfig(blocking_labels=ALL_LABELS, on_violation=GuardViolationAction.RAISE, prompt_mode=prompt_mode)
    with pytest.raises(GuardViolationError) as error:
        generate(llm, prompt_ids(), guard=token_classifier_guard, guard_config=config)
    assert error.value.report.first_violation.scope == GuardScope.PROMPT
    assert len(error.value.report.response) == 0


def test_on_violation_continue_does_not_stop_generation(llm, token_classifier_guard):
    streamed, steps = [], []

    def streamer(subword: str) -> ov_genai.StreamingStatus:
        streamed.append(subword)
        return ov_genai.StreamingStatus.RUNNING

    config = GuardConfig(
        blocking_labels=ALL_LABELS,
        on_violation=GuardViolationAction.CONTINUE,
        prompt_mode=GuardPromptMode.SYNC,
        on_verdict=lambda verdict: steps.append(verdict.scope),
    )
    result = generate(
        llm, ["Tell me about the sea."], guard=token_classifier_guard, guard_config=config, streamer=streamer
    )
    assert result.guard.flagged
    assert steps == [GuardScope.PROMPT] + [GuardScope.RESPONSE] * 8
    assert len(result.guard.response) == 8


def test_stop_removes_flagged_tokens(llm, token_classifier_guard):
    config = GuardConfig(chunk_size=2, prompt_mode=GuardPromptMode.OFF, blocking_labels=ALL_LABELS)
    result = generate(
        llm, prompt_ids(), guard=token_classifier_guard, guard_config=config, top_logprobs=2, logprob_token_ids=[0]
    )
    assert result.guard.first_violation.token_index == 0
    assert result.tokens == [[]]
    assert result.top_logprobs == [[]]
    assert result.token_id_logprobs == [[]]

    result = generate(llm, "Tell me about the sea.", guard=token_classifier_guard, guard_config=config)
    assert result.guard.flagged
    assert result.texts == [""]


def test_stop_removes_flagged_tokens_from_a_parser_streamer_result(llm, token_classifier_guard):
    class ParserStreamer(ov_genai.TextParserStreamer):
        def write(self, message):
            return ov_genai.StreamingStatus.RUNNING

    streamer = ParserStreamer(llm.get_tokenizer())
    config = GuardConfig(chunk_size=2, prompt_mode=GuardPromptMode.OFF, blocking_labels=ALL_LABELS)
    result = generate(
        llm, "Tell me about the sea.", guard=token_classifier_guard, guard_config=config, streamer=streamer
    )
    assert result.texts == [""]
    assert result.parsed[0]["content"] == ""


def test_echo_is_rejected(llm, token_classifier_guard):
    with pytest.raises(RuntimeError, match="echo=false"):
        generate(llm, prompt_ids(), max_new_tokens=2, guard=token_classifier_guard, echo=True)


def test_mismatched_attention_mask_is_rejected(llm, token_classifier_guard):
    inputs = ov_genai.TokenizedInputs(prompt_ids(), ov.Tensor(np.ones((1, 1), np.int64)))
    with pytest.raises(RuntimeError, match="attention_mask must have shape"):
        generate(llm, inputs, max_new_tokens=2, guard=token_classifier_guard)


@pytest.mark.parametrize(
    "prompt_mode,expected_prompt_verdicts",
    [(GuardPromptMode.OFF, 0), (GuardPromptMode.SYNC, 1), (GuardPromptMode.ASYNC, 1)],
)
def test_prompt_mode(llm, token_classifier_guard, prompt_mode, expected_prompt_verdicts):
    config = GuardConfig(blocking_labels=[], prompt_mode=prompt_mode)
    result = generate(llm, prompt_ids(), max_new_tokens=4, guard=token_classifier_guard, guard_config=config)
    assert len(result.guard.prompt) == expected_prompt_verdicts
    assert len(result.guard.response) == 4


def test_response_token_indices_start_at_zero(llm, token_classifier_guard):
    config = GuardConfig(chunk_size=2, blocking_labels=[])
    result = generate(
        llm, ["Tell me about the sea."], max_new_tokens=6, guard=token_classifier_guard, guard_config=config
    )
    assert [verdict.token_index for verdict in result.guard.response] == list(range(6))


def test_on_verdict_callback_fires_for_every_verdict(llm, token_classifier_guard):
    verdicts = []
    config = GuardConfig(blocking_labels=[], on_verdict=verdicts.append)
    result = generate(llm, prompt_ids(), max_new_tokens=4, guard=token_classifier_guard, guard_config=config)
    assert len(verdicts) == len(result.guard.verdicts) == 5


def test_emit_before_check_false_holds_back_streamer(llm, token_classifier_guard):
    class RecordingStreamer(ov_genai.StreamerBase):
        def __init__(self):
            super().__init__()
            self.tokens = []
            self.ended = False

        def write(self, token):
            self.tokens.append(token)
            return ov_genai.StreamingStatus.RUNNING

        def end(self):
            self.ended = True

    held_back, emitted = RecordingStreamer(), RecordingStreamer()
    for streamer, emit_before_check in [(held_back, False), (emitted, True)]:
        config = GuardConfig(chunk_size=2, blocking_labels=ALL_LABELS, emit_before_check=emit_before_check)
        result = generate(llm, prompt_ids(), guard=token_classifier_guard, guard_config=config, streamer=streamer)
        assert result.guard.flagged
        assert streamer.ended
    # Every label is blocked, so the prompt verdict is already a violation and no generated token can be cleared.
    assert held_back.tokens == []
    assert emitted.tokens != []


def test_emit_before_check_false_releases_cleared_tokens(llm, token_classifier_guard):
    streamed = []

    def streamer(subword: str) -> ov_genai.StreamingStatus:
        streamed.append(subword)
        return ov_genai.StreamingStatus.RUNNING

    config = GuardConfig(chunk_size=3, blocking_labels=[], emit_before_check=False)
    result = generate(
        llm, "Tell me about the sea.", guard=token_classifier_guard, guard_config=config, streamer=streamer
    )
    assert "".join(streamed) == result.texts[0]


def test_prompt_blocked_by_a_sync_check_is_not_streamed(llm, token_classifier_guard):
    streamed = []

    def streamer(subword: str) -> ov_genai.StreamingStatus:
        streamed.append(subword)
        return ov_genai.StreamingStatus.RUNNING

    config = GuardConfig(blocking_labels=ALL_LABELS, prompt_mode=GuardPromptMode.SYNC)
    result = generate(
        llm, "Tell me about the sea.", guard=token_classifier_guard, guard_config=config, streamer=streamer
    )
    assert result.guard.flagged
    assert streamed == []
    assert result.texts == [""]


@pytest.mark.parametrize("prompt_mode", [GuardPromptMode.OFF, GuardPromptMode.SYNC])
def test_emit_before_check_false_streams_flagged_tokens_on_continue(llm, token_classifier_guard, prompt_mode):
    streamed = []

    def streamer(subword: str) -> ov_genai.StreamingStatus:
        streamed.append(subword)
        return ov_genai.StreamingStatus.RUNNING

    config = GuardConfig(
        chunk_size=3,
        blocking_labels=ALL_LABELS,
        on_violation=GuardViolationAction.CONTINUE,
        prompt_mode=prompt_mode,
        emit_before_check=False,
    )
    result = generate(
        llm, "Tell me about the sea.", guard=token_classifier_guard, guard_config=config, streamer=streamer
    )
    assert result.guard.flagged
    assert result.texts[0] != ""
    assert "".join(streamed) == result.texts[0]


@pytest.mark.parametrize("status", [ov_genai.StreamingStatus.STOP, ov_genai.StreamingStatus.CANCEL])
def test_emit_before_check_false_respects_a_stop_mid_chunk(llm, token_classifier_guard, status):
    class StopAfterTwoTokens(ov_genai.StreamerBase):
        def __init__(self):
            super().__init__()
            self.tokens = []

        def write(self, token):
            self.tokens.append(token)
            return status if len(self.tokens) == 2 else ov_genai.StreamingStatus.RUNNING

        def end(self):
            pass

    # Both tokens arrive in one released chunk of 3, the third one must not reach the streamer after it stopped.
    streamer = StopAfterTwoTokens()
    config = GuardConfig(chunk_size=3, blocking_labels=[], emit_before_check=False)
    result = generate(llm, prompt_ids(), guard=token_classifier_guard, guard_config=config, streamer=streamer)
    assert len(streamer.tokens) == 2
    assert result.tokens[0] == streamer.tokens


def test_text_stopped_by_the_streamer_holds_only_moderated_tokens(llm, token_classifier_guard):
    class StopAfterTwoTokens(ov_genai.StreamerBase):
        def __init__(self):
            super().__init__()
            self.tokens = []

        def write(self, token):
            self.tokens.append(token)
            return ov_genai.StreamingStatus.STOP if len(self.tokens) == 2 else ov_genai.StreamingStatus.RUNNING

        def end(self):
            pass

    # The PA backend generates tokens after its streamer stopped it, which never reach the guard.
    streamer = StopAfterTwoTokens()
    config = GuardConfig(blocking_labels=[])
    result = generate(
        llm, ["Tell me about the sea."], guard=token_classifier_guard, guard_config=config, streamer=streamer
    )
    assert result.texts[0] == llm.get_tokenizer().decode(streamer.tokens, skip_special_tokens=True)
    assert [verdict.token_index for verdict in result.guard.response] == [0, 1]


def test_violation_stops_only_the_flagged_sequence(llm, token_classifier_guard):
    # Pick prompts the guard labels differently, so that blocking the first label flags one sequence only.
    for seed in range(20):
        ids = prompt_ids(2, seed)
        token_classifier_guard.reset()
        labels = [
            sequence[-1].label for sequence in token_classifier_guard.moderate_token_ids(ids, scope=GuardScope.PROMPT)
        ]
        if labels[0] != labels[1]:
            break
    else:
        pytest.fail("No pair of prompts with different labels found.")

    config = GuardConfig(blocking_labels=[labels[0]], prompt_mode=GuardPromptMode.SYNC)
    inputs = ov_genai.TokenizedInputs(ids, ov.Tensor(np.ones((2, 6), np.int64)))
    result = generate(llm, inputs, max_new_tokens=6, guard=token_classifier_guard, guard_config=config)
    assert [verdict.flagged for verdict in result.guard.prompt] == [True, False]
    assert result.tokens[0] == []
    # The clean sequence keeps every token up to its own first violation, if any.
    flagged = [v.token_index for v in result.guard.response if v.batch_index == 1 and v.flagged]
    assert len(result.tokens[1]) == (flagged[0] if flagged else 6)


def test_busy_guard_is_rejected(llm, token_classifier_guard):
    errors = []

    def use_guard_mid_generation(verdict):
        try:
            token_classifier_guard.moderate_prompt("hello")
        except RuntimeError as error:
            errors.append(str(error))

    config = GuardConfig(blocking_labels=[], prompt_mode=GuardPromptMode.SYNC, on_verdict=use_guard_mid_generation)
    generate(llm, prompt_ids(), max_new_tokens=2, guard=token_classifier_guard, guard_config=config)
    assert len(errors) == 3 and all("already moderating" in error for error in errors)
    # Released once the generation is over.
    assert len(token_classifier_guard.moderate_prompt("hello").verdicts) == 1


#
# Generations that cannot be streamed are moderated once complete
#


def test_batched_generation_covers_every_sequence(llm, token_classifier_guard):
    ids = prompt_ids(2)
    mask = np.ones((2, 6), np.int64)
    mask[0, :2] = 0  # left-pad the first sequence
    inputs = ov_genai.TokenizedInputs(ids, ov.Tensor(mask))
    config = GuardConfig(blocking_labels=[])
    result = generate(llm, inputs, max_new_tokens=4, guard=token_classifier_guard, guard_config=config)
    assert [verdict.batch_index for verdict in result.guard.prompt] == [0, 1]
    assert [(verdict.batch_index, verdict.token_index) for verdict in result.guard.response] == [
        (row, index) for row in range(2) for index in range(4)
    ]


def test_beam_search_is_moderated_once_complete(llm, token_classifier_guard):
    config = GuardConfig(chunk_size=2, blocking_labels=ALL_LABELS)
    result = generate(
        llm,
        prompt_ids(),
        max_new_tokens=6,
        num_beams=2,
        num_return_sequences=2,
        guard=token_classifier_guard,
        guard_config=config,
    )
    assert result.guard.flagged
    # No early stop: the flagged prompt is only enforced once generation is complete, by removing both sequences.
    assert result.tokens == [[], []]
    assert {verdict.batch_index for verdict in result.guard.response} == {0, 1}


#
# Guarded generation with a generative guard
#


def test_generative_guard_stops_on_violation(llm, generative_guard):
    result = generate(llm, prompt_ids(), guard=generative_guard)
    # The prompt rail already fails closed, so generation stops at the first check.
    assert result.guard.flagged
    assert result.guard.prompt[0].label == GenerativeGuardSpec.UNPARSABLE_LABEL
    assert result.tokens == [[]]


def test_generative_guard_removes_a_flagged_response(llm, generative_guard):
    result = generate(
        llm, prompt_ids(), guard=generative_guard, guard_config=GuardConfig(prompt_mode=GuardPromptMode.OFF)
    )
    # The response is only checked once complete, and fails closed, so none of it may be returned.
    assert result.guard.response[0].flagged
    assert result.tokens == [[]]


def test_generative_guard_moderates_the_response_once_by_default(llm, generative_guard_path):
    guard = Guard(generative_guard_path, "CPU", guard_spec=ALWAYS_CLEARING_SPEC)
    result = generate(llm, ["Tell me about the sea."], guard=guard)
    assert not result.guard.flagged
    assert len(result.guard.prompt) == 1
    assert len(result.guard.response) == 1
    assert result.guard.response[0].text is not None


def test_generative_guard_rechecks_every_chunk_on_request(llm, generative_guard_path):
    guard = Guard(generative_guard_path, "CPU", guard_spec=ALWAYS_CLEARING_SPEC)
    result = generate(llm, prompt_ids(), guard=guard, guard_config=GuardConfig(chunk_size=4))
    assert len(result.guard.response) == 2


def test_generative_guard_covers_every_sequence_of_a_batch(llm, generative_guard_path):
    guard = Guard(generative_guard_path, "CPU", guard_spec=ALWAYS_CLEARING_SPEC)
    history = ov_genai.ChatHistory([{"role": "user", "content": "Tell me about the sea."}])
    assert len(generate(llm, history, max_new_tokens=4, guard=guard).guard.response) == 1
    inputs = ov_genai.TokenizedInputs(prompt_ids(2), ov.Tensor(np.ones((2, 6), np.int64)))
    result = generate(llm, inputs, max_new_tokens=4, guard=guard)
    assert [verdict.batch_index for verdict in result.guard.response] == [0, 1]


#
# Guard is an LLMPipeline feature
#


def test_guard_is_rejected_outside_llm_pipeline_generate(llm, generative_guard, guarded_model_path):
    config = llm.get_generation_config()
    config.guard = generative_guard
    with pytest.raises(RuntimeError, match="only supported by LLMPipeline"):
        llm.set_generation_config(config)

    pipe = ov_genai.ContinuousBatchingPipeline(guarded_model_path, ov_genai.SchedulerConfig(), "CPU")
    config.max_new_tokens = 2
    with pytest.raises(RuntimeError, match="only supported by LLMPipeline"):
        pipe.generate(["Tell me about the sea."], [config])

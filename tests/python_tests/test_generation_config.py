# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from openvino_genai import GenerationConfig, ReasoningConfig, WhisperGenerationConfig, ASRGenerationConfig
import json
import math
import os
import numpy as np
import pytest


def verify_set_values(generation_config, kwargs):
    generation_config.validate()
    for key, value in kwargs.items():
        if key == "stop_token_ids":
            continue
        actual = getattr(generation_config, key)
        if isinstance(value, float):
            assert math.isclose(actual, value, rel_tol=1e-5), f"{key}: {actual} != {value}"
        else:
            assert actual == value
    if "eos_token_id" in kwargs:
        assert kwargs["eos_token_id"] in generation_config.stop_token_ids
        if "stop_token_ids" in kwargs:
            for stop_id in kwargs["stop_token_ids"]:
                assert stop_id in generation_config.stop_token_ids

configs = [
    # stop conditions
    dict(max_new_tokens=12),
    dict(max_length=12),
    dict(stop_token_ids={2}),
    dict(eos_token_id=1),
    dict(eos_token_id=1, stop_token_ids={1}),
    dict(eos_token_id=1, stop_token_ids={2}),
    dict(stop_strings={"a", "b"}),
    dict(ignore_eos=True, max_new_tokens=10),
    dict(ignore_eos=True, max_length=10),
    dict(max_new_tokens=0, echo=True),
    dict(min_new_tokens=1, max_new_tokens=1),
    # multinomial
    dict(max_new_tokens=1, do_sample=True, num_return_sequences=2),
    dict(max_new_tokens=1, do_sample=True, top_k=1),
    dict(max_new_tokens=1, do_sample=True, top_p=0.5),
    dict(max_new_tokens=1, do_sample=True, temperature=0.5),
    dict(max_new_tokens=1, do_sample=True, min_p=0.0),  # 0.0 disables the filter
    dict(max_new_tokens=1, do_sample=True, min_p=0.05),  # typical value
    dict(max_new_tokens=1, do_sample=True, min_p=0.1),
    dict(max_new_tokens=1, do_sample=True, top_k=40, top_p=0.95, min_p=0.05),  # combined
    dict(max_new_tokens=1, no_repeat_ngram_size=2),
    dict(max_new_tokens=1, do_sample=True, no_repeat_ngram_size=2),
    dict(max_new_tokens=1, no_repeat_ngram_size=0),  # 0 disables the n-gram ban, as in Hugging Face
    # parameters requiring multinomial are ignored when do_sample=False
    dict(max_new_tokens=1, top_k=1), # requires do_sample=True
    dict(max_new_tokens=1, top_p=0.5), # requires do_sample=True
    dict(max_new_tokens=1, temperature=2.0), # requires do_sample=True
    # beam search
    dict(max_new_tokens=1, num_beams=2),
    dict(max_new_tokens=1, num_beams=2, num_return_sequences=1),
    dict(max_new_tokens=1, num_beams=2, num_return_sequences=2),
    dict(max_new_tokens=1, num_beams=4, num_beam_groups=2, diversity_penalty=1.0),
    dict(max_new_tokens=1, num_beams=4, length_penalty=1.0),
    dict(max_new_tokens=1, num_beams=4, no_repeat_ngram_size=2),
    # parameters requiring beam search are ignored when num_beams == 1
    dict(max_new_tokens=1, num_beam_groups=2), # requiring beam search
    dict(max_new_tokens=1, diversity_penalty=1.0), # requiring beam search
    dict(max_new_tokens=1, length_penalty=2), # requiring beam search
    # assistant generation
    dict(max_new_tokens=1, assistant_confidence_threshold=0.5),
    dict(max_new_tokens=1, num_assistant_tokens=0),
    dict(max_new_tokens=1, num_assistant_tokens=2),
    dict(max_new_tokens=1, num_assistant_tokens=100),
    dict(max_new_tokens=1, num_assistant_tokens=100, max_ngram_size=2),
    dict(max_new_tokens=1, num_assistant_tokens=100, branching_factor=2, tree_depth=1),
    dict(max_new_tokens=1, num_assistant_tokens=2, max_ngram_size=2), # prompt lookup
    dict(max_new_tokens=1, apply_chat_template=True),
    dict(max_new_tokens=1, apply_chat_template=False),
    # omni
    dict(max_new_tokens=1, return_omni_outputs=True),
    dict(max_new_tokens=1, stream_text2speech=True),
    dict(max_new_tokens=1, stream_text2speech=False),
    # reasoning budget
    dict(max_new_tokens=10, reasoning_config=ReasoningConfig(budget=5, end_token_id=1)),
    dict(max_new_tokens=10, reasoning_config=ReasoningConfig(budget=10, end_token_id=0)),
    # budget == 0 disables the feature, so an unset end_token_id stays acceptable
    dict(max_new_tokens=10, reasoning_config=ReasoningConfig(budget=0, end_token_id=-1)),
]
@pytest.mark.parametrize("generation_config_kwargs", configs)
def test_valid_configs(generation_config_kwargs):
    config = GenerationConfig(**generation_config_kwargs)
    verify_set_values(config, generation_config_kwargs)

    config = GenerationConfig()
    config.update_generation_config(**generation_config_kwargs)
    verify_set_values(config, generation_config_kwargs)


invalid_configs = [
    dict(num_return_sequences=0), # no reason to run with empty output
    dict(num_return_sequences=2), # beam search or multimonial is required
    # stop conditions
    dict(), # no stop conditions at all
    dict(ignore_eos=True),  # no 'max_new_tokens', no 'max_length' with 'ignore_eos'
    dict(stop_token_ids={-1}), # value in 'stop_token_ids' must be non-negative 
    dict(max_new_tokens=0), # max new tokens cannot be empty (only when 'echo' is True)
    dict(max_new_tokens=10, min_new_tokens=20), # 'max_new_tokens' must be >= 'min_new_tokens'
    # penalties
    dict(max_new_tokens=1, repetition_penalty=-1.0), # invalid repetition_penalty
    dict(max_new_tokens=1, presence_penalty=-3.0), # invalid presence_penalty
    dict(max_new_tokens=1, frequency_penalty=3.0), # invalid frequency_penalty
    # multinomial sampling
    dict(max_new_tokens=1, do_sample=True, top_p=1.1),  # 'top_p' must be within (0, 1] when 'do_sample' is True
    dict(max_new_tokens=1, do_sample=True, top_p=0),  # 'top_p' must be within (0, 1] when 'do_sample' is True
    dict(max_new_tokens=1, do_sample=True, temperature=-1.0),  # invalid temp
    dict(max_new_tokens=1, do_sample=True, min_p=-0.1),  # min_p must be >= 0.0
    dict(max_new_tokens=1, do_sample=True, min_p=1.0),  # min_p must be < 1.0
    # beam search
    dict(max_new_tokens=1, num_beams=2, num_return_sequences=3),  # 'num_beams' must be >= 'num_return_sequences'
    dict(max_new_tokens=1, num_beams=3, num_beam_groups=2),  # 'num_beams' must be divisible by 'num_beam_groups'
    dict(max_new_tokens=1, num_beams=2, num_beam_groups=0),  # 'num_beam_groups' must be greater than 0
    dict(max_new_tokens=1, num_beams=3, do_sample=True),  # 'beam sample is not supported
    dict(max_new_tokens=1, num_beams=3, no_repeat_ngram_size=0),  # invalid 'no_repeat_ngram_size'
    dict(
        max_new_tokens=1, num_beams=4, num_beam_groups=2, diversity_penalty=0.0
    ),  # 'diversity_penalty' should not be a default value
    dict(
        max_new_tokens=1, num_beams=4, diversity_penalty=1.0
    ),  # 'diversity_penalty' is used only for grouped beam search
    dict(max_new_tokens=1, num_beams=2, frequency_penalty=1.0),  # 'frequency_penalty' is not supported by beam search
    dict(max_new_tokens=1, num_beams=2, presence_penalty=1.0),  # 'presence_penalty' is not supported by beam search
    dict(max_new_tokens=1, num_beams=2, repetition_penalty=0.0),  # 'repetition_penalty' is not supported by beam search
    dict(max_new_tokens=1, num_beams=2, length_penalty=float("nan")),  # 'length_penalty' must be finite
    dict(max_new_tokens=1, num_beams=2, length_penalty=float("inf")),  # 'length_penalty' must be finite
    dict(
        max_new_tokens=1, num_beams=4, num_beam_groups=2, diversity_penalty=float("nan")
    ),  # 'diversity_penalty' must be finite
    dict(
        max_new_tokens=1, num_beams=4, num_beam_groups=2, diversity_penalty=float("inf")
    ),  # 'diversity_penalty' must be finite
    # assistant generation
    dict(
        max_new_tokens=1, assistant_confidence_threshold=float("nan")
    ),  # 'assistant_confidence_threshold' must be within [0, 1]
    dict(
        max_new_tokens=1, assistant_confidence_threshold=-0.5
    ),  # 'assistant_confidence_threshold' must be within [0, 1]
    dict(
        max_new_tokens=1, assistant_confidence_threshold=1.5
    ),  # 'assistant_confidence_threshold' must be within [0, 1]
    dict(
        max_new_tokens=1, num_assistant_tokens=2, do_sample=True, num_return_sequences=2
    ),  # 'num_return_sequences' must be 1, as we cannot use different number of tokens per sequence within a group
    dict(
        max_new_tokens=1, assistant_confidence_threshold=1.0, do_sample=True, num_return_sequences=2
    ),  # 'num_return_sequences' must be 1, as we cannot use different number of tokens per sequence within a group
    dict(
        max_new_tokens=1, num_assistant_tokens=2, num_beams=2
    ),  # beam search is not compatible with assistant generation
    dict(
        max_new_tokens=1, assistant_confidence_threshold=1.0, num_assistant_tokens=2
    ),  # 'assistant_confidence_threshold' and 'num_assistant_tokens' are mutually exclusive
    dict(
        max_new_tokens=1, max_ngram_size=1
    ),  # 'max_ngram_size' is for prompt lookup, but assistant generation is turned off ('num_assistant_tokens' is 0)
    # reasoning budget
    dict(
        max_new_tokens=10, reasoning_config=ReasoningConfig(budget=5, end_token_id=-1)
    ),  # 'end_token_id' must be non-negative
    dict(
        max_new_tokens=10, reasoning_config=ReasoningConfig(budget=20, end_token_id=1)
    ),  # 'budget' must not exceed 'max_new_tokens'
    dict(
        max_new_tokens=10, num_beams=2, reasoning_config=ReasoningConfig(budget=5, end_token_id=1)
    ),  # beam search is unsupported
    dict(
        max_new_tokens=10, num_assistant_tokens=2, reasoning_config=ReasoningConfig(budget=5, end_token_id=1)
    ),  # assistant generation is unsupported
    dict(
        max_new_tokens=10,
        num_assistant_tokens=2,
        branching_factor=2,
        tree_depth=1,
        reasoning_config=ReasoningConfig(budget=5, end_token_id=1),
    ),  # tree search (EAGLE) is unsupported
    dict(
        max_new_tokens=10, num_assistant_tokens=2, branching_factor=2, tree_depth=1, no_repeat_ngram_size=2
    ),  # 'no_repeat_ngram_size' is not supported by tree search (EAGLE)
    # TODO: add tests for invalid properties
]
@pytest.mark.parametrize("generation_config_kwargs", invalid_configs)
def test_invalid_generation_configs_throws(generation_config_kwargs):
    config = GenerationConfig(**generation_config_kwargs)
    with pytest.raises(RuntimeError):
        config.validate()

    config = GenerationConfig()
    config.update_generation_config(**generation_config_kwargs)
    with pytest.raises(RuntimeError):
        config.validate()


@pytest.mark.parametrize("num_beams", [2, 4])
def test_zero_num_beam_groups_throws(num_beams):
    # num_beam_groups is a divisor of num_beams, so 0 must be rejected before any division
    config = GenerationConfig(max_new_tokens=1, num_beams=num_beams, num_beam_groups=0)
    with pytest.raises(RuntimeError, match="'num_beam_groups' must be greater than 0"):
        config.validate()


@pytest.mark.parametrize("fields", invalid_configs + [
    dict(eos_token_id=1), # 'stop_token_ids' does not contain 'eos_token_id'
    dict(eos_token_id=1, stop_token_ids={2}), # 'stop_token_ids' is not empty, but does not contain 'eos_token_id'
])
def test_invalid_fields_assinment_rises(fields):
    config = GenerationConfig()
    for key, val in fields.items():
        setattr(config, key, val)
    with pytest.raises(RuntimeError):
        config.validate()


# Whisper lang_to_id uses the wrapped key format from converted-model
# generation_config.json files.
WHISPER_LANG_TO_ID = {"<|en|>": 50259, "<|fr|>": 50265, "<|de|>": 50261}


@pytest.mark.parametrize("code", ["en", "fr", "de"])
@pytest.mark.parametrize("language_format", ["plain", "wrapped"])
def test_whisper_language_validate_accepts_plain_and_wrapped(code, language_format):
    # Both accepted input forms ("en" and "<|en|>") must resolve against the
    # wrapped keys stored in lang_to_id.
    # max_new_tokens satisfies the base stop-condition requirement of validate().
    language = code if language_format == "plain" else f"<|{code}|>"

    config = WhisperGenerationConfig(
        is_multilingual=True,
        lang_to_id=WHISPER_LANG_TO_ID,
        max_new_tokens=10,
    )

    # Accepted; validate() must not mutate the user-visible field.
    config.language = language
    config.validate()
    assert config.language == language


def test_whisper_language_validate_rejects_unknown():
    config = WhisperGenerationConfig(
        is_multilingual=True,
        lang_to_id=WHISPER_LANG_TO_ID,
        max_new_tokens=10,
    )

    # Unknown language is still rejected.
    config.language = "unknown"
    with pytest.raises(RuntimeError):
        config.validate()


@pytest.mark.parametrize("num_assistant_tokens", [101, 1094795585, 2**63 - 1])
@pytest.mark.parametrize("assistant_config", [{}, {"max_ngram_size": 2}, {"branching_factor": 2, "tree_depth": 1}])
@pytest.mark.parametrize("config_source", ["kwargs", "update", "assignment", "json"])
def test_num_assistant_tokens_upper_bound(tmp_path, num_assistant_tokens, assistant_config, config_source):
    fields = dict(max_new_tokens=1, num_assistant_tokens=num_assistant_tokens, **assistant_config)
    if config_source == "kwargs":
        config = GenerationConfig(**fields)
    elif config_source == "update":
        config = GenerationConfig()
        config.update_generation_config(**fields)
    elif config_source == "assignment":
        config = GenerationConfig()
        for key, value in fields.items():
            setattr(config, key, value)
    else:
        config_path = tmp_path / "generation_config.json"
        config_path.write_text(json.dumps(fields), encoding="utf-8")
        config = GenerationConfig(config_path)

    with pytest.raises(RuntimeError, match="'num_assistant_tokens' must be less than or equal to 100"):
        config.validate()
    assert config.num_assistant_tokens == num_assistant_tokens


def test_num_assistant_tokens_zero_and_tree_search_validation():
    # Explicitly disabling assistant tokens should still be a valid non-assisting setup.
    disabled_assistant_cfg = GenerationConfig(max_new_tokens=1, num_assistant_tokens=0)
    disabled_assistant_cfg.validate()

    # Tree search now requires explicit, positive num_assistant_tokens.
    missing_assistant_cfg = GenerationConfig(max_new_tokens=10, branching_factor=2, tree_depth=1)
    with pytest.raises(RuntimeError):
        missing_assistant_cfg.validate()

    zero_assistant_tree_cfg = GenerationConfig(
        max_new_tokens=10, branching_factor=2, tree_depth=1, num_assistant_tokens=0
    )
    with pytest.raises(RuntimeError):
        zero_assistant_tree_cfg.validate()

    valid_tree_cfg = GenerationConfig(max_new_tokens=10, branching_factor=2, tree_depth=1, num_assistant_tokens=2)
    valid_tree_cfg.validate()


def load_genai_generation_config_from_file(configs: list[tuple], temp_path):
    for json_file in temp_path.glob("*.json"):
        json_file.unlink()

    for config_json, config_name in configs:
        with (temp_path / config_name).open('w', encoding="utf-8") as f:
            json.dump(config_json, f)

    ov_generation_config = GenerationConfig(temp_path / "generation_config.json")

    for _, config_name in configs:
        os.remove(temp_path / config_name)

    return ov_generation_config

def test_multiple_eos_are_read_as_stop_token_ids(tmp_path):
    generation_config_json = {
        "eos_token_id": [
            2,
            32000,
            32007
        ]
    }
    configs = [
        (generation_config_json, "generation_config.json"),
    ]

    generation_config = load_genai_generation_config_from_file(configs, tmp_path)

    assert generation_config.eos_token_id == 2
    assert generation_config.stop_token_ids == { 2, 32000, 32007 }


# HF GenerationConfig documents stop_strings as `str or list[str]`
@pytest.mark.parametrize("stop_strings", ["<|end|>", ["<|end|>"], ["<|end|>", "###"]])
def test_stop_strings_are_read_from_json(tmp_path, stop_strings):
    configs = [
        ({"eos_token_id": 2, "stop_strings": stop_strings}, "generation_config.json"),
    ]

    generation_config = load_genai_generation_config_from_file(configs, tmp_path)

    expected = {stop_strings} if isinstance(stop_strings, str) else set(stop_strings)
    assert generation_config.stop_strings == expected


@pytest.mark.parametrize("config_source", ["kwargs", "update"])
@pytest.mark.parametrize(
    "stop_strings, expected",
    [
        ({"<|end|>", "###"}, {"<|end|>", "###"}),
        (["<|end|>", "###"], {"<|end|>", "###"}),
        (["Observation: done"], {"Observation: done"}),
        ("<|end|>", {"<|end|>"}),
        (" the", {" the"}),
        ("", set()),
        # a string with spaces is a single stop string, it isn't split into words
        ("Observation: done", {"Observation: done"}),
    ],
)
def test_stop_strings_from_kwargs(config_source, stop_strings, expected):
    if config_source == "kwargs":
        config = GenerationConfig(max_new_tokens=1, stop_strings=stop_strings)
    else:
        config = GenerationConfig(max_new_tokens=1)
        config.update_generation_config(stop_strings=stop_strings)

    assert config.stop_strings == expected


@pytest.mark.parametrize("config_source", ["kwargs", "update"])
@pytest.mark.parametrize("stop_token_ids", [{2, 5}, [2, 5], [5, 2, 5]])
def test_stop_token_ids_from_kwargs(config_source, stop_token_ids):
    if config_source == "kwargs":
        config = GenerationConfig(max_new_tokens=1, stop_token_ids=stop_token_ids)
    else:
        config = GenerationConfig(max_new_tokens=1)
        config.update_generation_config(stop_token_ids=stop_token_ids)

    assert config.stop_token_ids == {2, 5}


@pytest.mark.parametrize("use_itn", [True, False])
def test_asr_use_itn_read_from_json(tmp_path, use_itn):
    config_path = tmp_path / "generation_config.json"
    with config_path.open("w", encoding="utf-8") as f:
        json.dump({"use_itn": use_itn}, f)

    config = ASRGenerationConfig(config_path)

    assert config.use_itn == use_itn


@pytest.mark.parametrize("config_source", ["kwargs", "update"])
@pytest.mark.parametrize(
    "fields",
    [
        dict(max_new_tokens=np.int64(7)),
        dict(max_new_tokens=np.int32(7), top_k=np.uint8(3)),
        dict(do_sample=np.bool_(True), top_p=np.float64(0.5)),
        dict(do_sample=np.bool_(False), ignore_eos=np.bool_(True)),
        dict(do_sample=True, temperature=np.float32(0.5)),
        dict(do_sample=True, temperature=np.float16(0.5)),
    ],
)
def test_numpy_scalars_from_kwargs(config_source, fields):
    if config_source == "kwargs":
        config = GenerationConfig(**fields)
    else:
        config = GenerationConfig()
        config.update_generation_config(**fields)

    for key, value in fields.items():
        assert getattr(config, key) == value, key


@pytest.mark.parametrize("config_source", ["kwargs", "update"])
@pytest.mark.parametrize(
    "stop_token_ids",
    [
        {np.int64(2), np.int64(3)},
        [np.int64(2), np.int64(3)],
        [np.int32(2), np.uint16(3)],
        # token ids as they come from a Tokenizer.encode() result
        set(np.array([2, 3], dtype=np.int64)),
        list(np.array([2, 3], dtype=np.int64)),
    ],
)
def test_numpy_integers_in_list_and_set_from_kwargs(config_source, stop_token_ids):
    if config_source == "kwargs":
        config = GenerationConfig(stop_token_ids=stop_token_ids)
    else:
        config = GenerationConfig()
        config.update_generation_config(stop_token_ids=stop_token_ids)

    assert config.stop_token_ids == {2, 3}


@pytest.mark.parametrize("stop_token_ids", [{2, np.int64(3)}, [2, np.int64(3)]])
def test_python_and_numpy_integers_mixed_from_kwargs(stop_token_ids):
    assert GenerationConfig(stop_token_ids=stop_token_ids).stop_token_ids == {2, 3}


def test_numpy_float_and_int_mixed_in_list_raise():
    with pytest.raises(RuntimeError):
        GenerationConfig(stop_token_ids=[np.float32(2.0), 3])


def test_reasoning_config_defaults():
    config = ReasoningConfig()
    assert config.budget == 0
    assert config.end_token_id == -1


def test_reasoning_config_kwargs_and_repr():
    config = ReasoningConfig(budget=512, end_token_id=151658)
    assert config.budget == 512
    assert config.end_token_id == 151658
    assert config == ReasoningConfig(512, 151658)
    assert config != ReasoningConfig(512, 1)
    assert config != ReasoningConfig(256, 151658)
    assert repr(config) == "ReasoningConfig(budget=512, end_token_id=151658)"


def test_reasoning_config_attribute_assignment():
    config = GenerationConfig(max_new_tokens=10)
    assert config.reasoning_config is None
    config.reasoning_config = ReasoningConfig(budget=5, end_token_id=1)
    assert config.reasoning_config == ReasoningConfig(5, 1)
    config.reasoning_config.budget = 7
    config.reasoning_config.end_token_id = 2
    assert config.reasoning_config == ReasoningConfig(7, 2)
    config.validate()


def test_reasoning_config_update_generation_config():
    config = GenerationConfig(max_new_tokens=10)
    config.update_generation_config(reasoning_config=ReasoningConfig(budget=5, end_token_id=1))
    assert config.reasoning_config == ReasoningConfig(5, 1)
    config.validate()

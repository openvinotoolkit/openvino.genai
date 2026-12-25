# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import sys
import pytest
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

from openvino_genai import (
    GenerationConfig,
    LLMPipeline,
    ReasoningConfig,
    StopCriteria,
    StreamerBase,
    StreamingStatus,
)
from optimum.intel.utils.import_utils import is_transformers_version

from utils.ov_genai_pipelines import generate_and_compare, run_ov_pipeline, MAIN_PIPELINE_TYPES, PipelineType
from utils.hugging_face import OVConvertedModelSchema, download_and_convert_model
from utils.constants import get_default_llm_properties



@pytest.fixture(scope="module")
def model_facebook_opt_125m() -> OVConvertedModelSchema:
    model_id : str = "facebook/opt-125m"
    return download_and_convert_model(model_id)


@pytest.fixture(scope="module")
def model_tiny_random_phi3() -> OVConvertedModelSchema:
    model_id: str = "optimum-intel-internal-testing/tiny-random-Phi3ForCausalLM"
    return download_and_convert_model(model_id)


@pytest.fixture(scope="module")
def model_tinyllama_1_1b_chat() -> OVConvertedModelSchema:
    model_id : str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    return download_and_convert_model(model_id)


@pytest.mark.parametrize(
    "generation_config,prompt",
    [
        ({"max_new_tokens": 30}, "table is made of"),
        ({"max_new_tokens": 30, "min_new_tokens": 30}, "你好！ 你好嗎？"),
        ({"max_new_tokens": 30, "ignore_eos": True}, "Alan Turing was a"),
        ({"max_length": 30, "ignore_eos": True}, "table is made of"),
        ({"stop_token_ids": {18392}, "apply_chat_template": False}, "The Sun is yellow because"),
    ],
    ids=[
        "max_new_tokens",
        "min_and_max_new_tokens",
        "max_new_tokens_and_ignore_eos_true",
        "max_length",
        "stop_token_ids",
    ]
)
def test_basic_stop_criteria(
    model_tiny_random_phi3: OVConvertedModelSchema, generation_config: GenerationConfig, prompt
):
    generate_and_compare(model_tiny_random_phi3, [prompt], generation_config)


@pytest.mark.parametrize("no_repeat_ngram_size", [1, 2, 3])
@pytest.mark.parametrize("pipeline_type", MAIN_PIPELINE_TYPES)
def test_no_repeat_ngram_size(
    model_tiny_random_phi3: OVConvertedModelSchema, no_repeat_ngram_size: int, pipeline_type: PipelineType
):
    # Greedy decoding of these prompts repeats n-grams without the ban.
    generation_config = {"max_new_tokens": 30, "no_repeat_ngram_size": no_repeat_ngram_size}
    for prompt in ["table is made of", "Once upon a time there was a"]:
        generate_and_compare(model_tiny_random_phi3, [prompt], generation_config, pipeline_type)


def test_no_repeat_ngram_size_multinomial(model_tiny_random_phi3: OVConvertedModelSchema):
    # A low temperature makes the sequences repeat tokens without the ban. Each of them bans the tokens of its own history.
    pipe = LLMPipeline(model_tiny_random_phi3.models_path, "CPU", **get_default_llm_properties())
    config = GenerationConfig(
        max_new_tokens=30,
        do_sample=True,
        temperature=0.01,
        num_return_sequences=3,
        rng_seed=1,
        no_repeat_ngram_size=1,
    )
    prompt_ids = pipe.get_tokenizer().encode("table is made of").input_ids
    results = pipe.generate(prompt_ids, config)
    assert len(results.tokens) == 3
    prompt_tokens = set(prompt_ids.data[0].tolist())
    for tokens in results.tokens:
        assert len(set(tokens)) == len(tokens)
        assert not prompt_tokens.intersection(tokens)


@pytest.mark.parametrize(
    "generation_config",
    [
        {
            "max_new_tokens": 50,
            "min_new_tokens": 15,
            "stop_strings": {"anag"},
            "include_stop_str_in_output": True
        },
        {
            "max_new_tokens": 50,
            "min_new_tokens": 1,
            "stop_strings": {".", "software", "Intel"},
            "include_stop_str_in_output": True
        },
        {
            "max_new_tokens": 50,
            "min_new_tokens": 1,
            "stop_strings": {"Einstein", "sunny", "geothermal"},
            "include_stop_str_in_output": True
        },
        {
            "max_new_tokens": 30,
            "stop_strings": {"machines"},
            "include_stop_str_in_output": False
        },
        {
            "max_new_tokens": 30,
            "stop_strings": {"machines"},
            "include_stop_str_in_output": True
        },
        {
            "max_new_tokens": 30,
            "stop_strings": {"machines", "manage"},
            "include_stop_str_in_output": False
        },
        {
            "max_new_tokens": 30,
            "stop_strings": {"machines", "manage"},
            "include_stop_str_in_output": True
        },
    ],
    ids=[
        "single_stop_string",
        "multiple_stop_strings_match",
        "multiple_stop_strings_no_match",
        "single_stop_string_exclude_from_output",
        "single_stop_string_include_to_output",
        "multiple_stop_strings_exclude_from_output",
        "multiple_stop_strings_include_to_output",
    ]
)
@pytest.mark.parametrize("pipeline_type", MAIN_PIPELINE_TYPES)
def test_stop_strings_facebook_opt(
    model_facebook_opt_125m: OVConvertedModelSchema,
    generation_config: GenerationConfig,
    pipeline_type
):
    prompts = [ "What is OpenVINO?" ]
    generate_and_compare(model_facebook_opt_125m, prompts, generation_config, pipeline_type=pipeline_type)


@pytest.mark.parametrize("include_stop_str_in_output", [True, False])
@pytest.mark.parametrize("pipeline_type", MAIN_PIPELINE_TYPES)
def test_stop_strings_in_first_validation_window(
    model_facebook_opt_125m: OVConvertedModelSchema, include_stop_str_in_output: bool, pipeline_type
):
    # The repetition lets prompt lookup accept its first window, and the long stop string makes the window checked
    # for stop strings longer than the generated sequence.
    prompts = ["OpenVINO is a toolkit. OpenVINO is a toolkit. OpenVINO is a toolkit. OpenVINO"]
    generation_config = {
        "max_new_tokens": 30,
        "stop_strings": {"toolkit", "software toolkit developed by"},
        "include_stop_str_in_output": include_stop_str_in_output,
    }
    generate_and_compare(model_facebook_opt_125m, prompts, generation_config, pipeline_type=pipeline_type)


@pytest.mark.parametrize("pipeline_type", MAIN_PIPELINE_TYPES)
def test_stop_string_at_start_of_generation(model_facebook_opt_125m: OVConvertedModelSchema, pipeline_type):
    # The generation starts with " is", so excluding the stop string leaves only the space before it, which is
    # trimmed. The long stop string makes the first prompt-lookup window longer than the generated sequence.
    prompts = ["OpenVINO is a toolkit. OpenVINO is a toolkit. OpenVINO is a toolkit. OpenVINO"]
    generation_config = GenerationConfig(
        max_new_tokens=30,
        stop_strings={"is", "software toolkit developed by"},
        include_stop_str_in_output=False,
    )
    results = run_ov_pipeline(model_facebook_opt_125m.models_path, prompts, generation_config, pipeline_type)

    assert results[0].m_generation_ids == [""]


@pytest.mark.parametrize(
    "include_stop_str_in_output,expected_text",
    [(True, " is"), (False, "")],
    ids=["include_to_output", "exclude_from_output"],
)
@pytest.mark.parametrize("pipeline_type", MAIN_PIPELINE_TYPES)
def test_stop_string_before_longest_stop_string_length(
    model_facebook_opt_125m: OVConvertedModelSchema, include_stop_str_in_output: bool, expected_text: str, pipeline_type
):
    # The generation starts with " is", and max_new_tokens ends it before it is as long as the encoded long stop string.
    prompts = ["OpenVINO is a toolkit. OpenVINO is a toolkit. OpenVINO is a toolkit. OpenVINO"]
    generation_config = GenerationConfig(
        max_new_tokens=3,
        stop_strings={"is", "software toolkit developed by"},
        include_stop_str_in_output=include_stop_str_in_output,
    )
    results = run_ov_pipeline(model_facebook_opt_125m.models_path, prompts, generation_config, pipeline_type)

    assert results[0].m_generation_ids == [expected_text]


@pytest.mark.parametrize(
    "include_stop_str_in_output,expected_text",
    [(True, " is a toolkit"), (False, " is a")],
    ids=["include_to_output", "exclude_from_output"],
)
@pytest.mark.parametrize("pipeline_type", MAIN_PIPELINE_TYPES)
def test_stop_string_completed_by_last_allowed_token(
    model_facebook_opt_125m: OVConvertedModelSchema, include_stop_str_in_output: bool, expected_text: str, pipeline_type
):
    # The generation starts with " is a tool" + "kit", so the stop string is completed by the fourth token, the one
    # that reaches max_new_tokens.
    prompts = ["OpenVINO is a toolkit. OpenVINO is a toolkit. OpenVINO is a toolkit. OpenVINO"]
    generation_config = GenerationConfig(
        max_new_tokens=4,
        stop_strings={"toolkit", "software toolkit developed by"},
        include_stop_str_in_output=include_stop_str_in_output,
    )
    results = run_ov_pipeline(model_facebook_opt_125m.models_path, prompts, generation_config, pipeline_type)

    assert results[0].m_generation_ids == [expected_text]


@pytest.mark.parametrize(
    "generation_config",
    [
        {
            "max_new_tokens": 30,
            "stop_strings": {"software toolkit developed 1 by", "Intel"},
            "include_stop_str_in_output": False
        },
    ],
    ids=[
        "multiple_stop_strings_one_no_match_and_long_exclude_from_output",
    ]
)
@pytest.mark.parametrize("pipeline_type", MAIN_PIPELINE_TYPES)
def test_stop_strings_tinyllama(
    model_tinyllama_1_1b_chat: OVConvertedModelSchema,
    generation_config: GenerationConfig,
    pipeline_type
):
    prompts = [ "What is OpenVINO?" ]
    generate_and_compare(model_tinyllama_1_1b_chat, prompts, generation_config, pipeline_type=pipeline_type)


@pytest.mark.parametrize(
    "generation_config",
    [
        {"max_new_tokens": 30},
        {"max_new_tokens": 30, "repetition_penalty": 2.0},
        {"max_new_tokens": 300, "apply_chat_template": False},
    ],
    ids=["basic", "repetition_penalty", "long_max_new_tokens"]
)
@pytest.mark.parametrize(
    "prompt",
    [
        "What is OpenVINO?",
        "table is made of",
        "The Sun is yellow because",
        "你好！ 你好嗎？".encode("unicode_escape"),  # to escape Win limitation on Unicode tmp path
        "I have an interview about product speccing with the company Weekend Health. Give me an example of a question they might ask with regards about a new feature",
    ],
)
def test_greedy(model_tiny_random_phi3: OVConvertedModelSchema, generation_config, prompt):
    prompt = prompt.decode("unicode_escape") if isinstance(prompt, bytes) else prompt

    generate_and_compare(model_tiny_random_phi3, prompt, generation_config)


if is_transformers_version("<", "5.0"):
    # group beam search fails with optimum-intel 423b423 and transformers>=5.0
    # restore after fix of CVS-185790
    beam_search_generation_configs = [
        {
            "max_new_tokens": 30,
            "num_beams": 6,
            "num_beam_groups": 3,
            "diversity_penalty": 1.2,
            "num_return_sequences": 3
        },
    ]

    beam_search_ids = [
        "multiple_groups",
    ]
else:
    beam_search_generation_configs = [
        {"max_new_tokens": 30, "num_beams": 2},
        {"max_new_tokens": 30, "num_beams": 2, "stop_criteria": StopCriteria.NEVER},
        {"max_new_tokens": 30, "num_beams": 2, "stop_criteria": StopCriteria.EARLY},
        {"max_new_tokens": 30, "num_beams": 2, "length_penalty": 1.0},
        {"max_new_tokens": 30, "num_beams": 2, "no_repeat_ngram_size": 2},
        {"max_new_tokens": 30, "min_new_tokens": 15, "num_beams": 2, "num_return_sequences": 1},
        {
            "max_new_tokens": 30,
            "num_beams": 2,
            "stop_strings": {"Einstein", "sunny", "geothermal"},
            "include_stop_str_in_output": True
        },
        {"max_new_tokens": 1, "min_new_tokens": 0, "echo": True},
        {"max_new_tokens": 30, "num_beams": 2, "echo": True},
    ]

    beam_search_ids = [
        "single_group_stop_criteria_heuristic",
        "single_group_stop_criteria_never",
        "single_group_stop_criteria_early",
        "single_group_lenght_penalty",
        "single_group_no_repeat_ngram_size",
        "single_group_min_new_tokens",
        "single_group_with_multiple_stop_strings_no_match",
        "echo_with_generation",
        "single_group_with_echo",
    ]


@pytest.mark.transformers_dependent(
    reason="Some cases with group beam search fails with optimum-intel 423b423 and transformers>=5.0, CVS-185790"
)
@pytest.mark.parametrize("generation_config", beam_search_generation_configs, ids=beam_search_ids)
def test_beam_search(model_facebook_opt_125m: OVConvertedModelSchema, generation_config: GenerationConfig):
    prompts = ["What is OpenVINO?"]
    generate_and_compare(model_facebook_opt_125m, prompts, generation_config)


@pytest.mark.transformers_lower_v5(
    reason="Group beam search fails with optimum-intel 423b423 and transformers>=5.0, CVS-185790"
)
@pytest.mark.xfail(
    raises=(AssertionError, ValueError),
    reason="Stop strings do not seem to work as expected with beam search in HF, so comparison will fail. "
    "Since transformers 4.57 group beam search runs from a custom_generate Hub module that does not "
    "forward the tokenizer stop strings need, so HF raises ValueError instead of a mismatching result. "
    "If it changes, these cases shall be merged to the test above.",
    strict=True,
)
@pytest.mark.parametrize(
    "generation_config",
    [
        {
            "max_new_tokens": 50,
            "num_beams": 6,
            "num_beam_groups": 3,
            "diversity_penalty": 1.0,
            "num_return_sequences": 6,
            "stop_strings": {"open sour"},
            "include_stop_str_in_output": True
        },
        {
            "max_new_tokens": 50,
            "num_beams": 6,
            "num_beam_groups": 3,
            "diversity_penalty": 1.0,
            "num_return_sequences": 6,
            "stop_strings": {".", "software", "Intel"},
            "include_stop_str_in_output": True
        },
    ],
    ids=[
        "single_stop_string_match",
        "multiple_stop_strings_match",
    ]
)
def test_beam_search_with_stop_string(
    model_facebook_opt_125m: OVConvertedModelSchema, generation_config: GenerationConfig
):
    prompts = [ "What is OpenVINO?" ]
    generate_and_compare(model_facebook_opt_125m, prompts, generation_config)


# TODO: remove platform specific reference texts once CVS-159912 is done and use comparison with HF
# and merge this tests with 'test_sampling_against_optimum' by extending a list of generation configs

class PlatformsRefTexts(TypedDict, total=False):
    linux: list[list[str]]
    win32: list[list[str]]
    darwin: list[list[str]]


def get_current_platform_ref_texts(ref_texts: PlatformsRefTexts) -> list[list[str]]:
    # mac and win often have identical results
    # to avoid duplication, use win32 ref_text if no mac ref_texts were found
    if sys.platform == "darwin":
        result = ref_texts.get("darwin") or ref_texts.get("win32")
    else:
        result = ref_texts.get(sys.platform)
    if not result:
        raise RuntimeError("No ref_texts were provided")
    return result



@dataclass
class RandomSamplingTestStruct:
    generation_config: GenerationConfig
    prompts: list[str]
    ref_texts: list[list[str]]

from utils.generation_config import get_multinomial_temperature, get_greedy_with_penalties, \
    get_multinomial_temperature_and_top_k, get_multinomial_temperature_and_top_p, \
    get_multinomial_temperature_top_p_and_top_k, get_multinomial_all_parameters, \
    get_multinomial_temperature_and_num_return_sequence, get_multinomial_max_and_min_token, \
    get_multinomial_temperature_and_frequence_penalty, get_multinomial_temperature_and_presence_penalty, \
    get_multinomial_temperature_and_repetition_penalty

RANDOM_SAMPLING_TEST_CASES = [
    RandomSamplingTestStruct(
        generation_config=get_multinomial_temperature(),
        prompts=["What is OpenVINO?"],
        ref_texts=[
            [
                "\n\nOpenVINO is a software development platform developed by OpenVINO, a set of technology companies and startups that enables developers to use the most"
            ]
        ],
    ),
    RandomSamplingTestStruct(
        generation_config=get_multinomial_temperature_and_top_p(),
        prompts=["What is OpenVINO?"],
        ref_texts=get_current_platform_ref_texts({
            "linux": [
                [
                    "\nOpenVINO is an online application that allows users to create, test, and analyze their own software using a collection of software packages. The application"
                ]
            ],
            "win32": [
                [
                    "\n\nOpenVINO is a software development platform designed to allow developers to develop and commercialize the most important software products on the web. OpenV"
                ]
            ],
        })
    ),
    RandomSamplingTestStruct(
        generation_config=get_multinomial_temperature_and_top_k(),
        prompts=["What is OpenVINO?"],
        ref_texts=[
            [
                "\n\nOpenVINO is a software that allows users to create a virtual machine with the ability to create a virtual machine in a virtual environment. Open"
            ]
        ],
    ),
    RandomSamplingTestStruct(
        generation_config=get_multinomial_temperature_top_p_and_top_k(),
        prompts=["What is OpenVINO?"],
        ref_texts=get_current_platform_ref_texts({
            "linux": [
                [
                    "\nOpenVINO is an open source software that allows developers to create, manage, and distribute software. It is an open source project that allows developers"
                ]
            ],
            "win32": [
                [
                    "\n\nOpenVINO is a software that allows users to create a virtual machine with the ability to create a virtual machine in a virtual environment. Open"
                ]
            ],
        }),
    ),
    RandomSamplingTestStruct(
        generation_config=get_multinomial_temperature_and_repetition_penalty(),
        prompts=["What is OpenVINO?"],
        ref_texts=[
            [
                "\nOpen Vino's are a new and improved way to find cheap, fast-investment frozen vegetables that have no waste or calories. They're"
            ]
        ],
    ),
    RandomSamplingTestStruct(
        generation_config=get_multinomial_temperature_and_num_return_sequence(),
        prompts=["What is location of"],
        ref_texts=[
            [
                " the exact same image?\nI've tried multiple times to find it, but I'm still not sure. I am sure it's the exact same",
                " your new house?\nAnywhere that has a GPS. It will be up to you.",
                " your cat?  He is more likely to be on the floor with him.\nTalduck"
            ]
        ],
    ),
    RandomSamplingTestStruct(
        generation_config=get_multinomial_all_parameters(),
        prompts=["Tell me something about UAE"],
        ref_texts=get_current_platform_ref_texts({
            "linux": [
                [
                    " and how it's not like we're all in the same boat right now lol (or even close) 😂😁! Just curious :) If",
                    "?  You are my country... so what does our military do here?? What am i missing out on?? And why don't u tell us?",
                    "?\nThe U.S government has been doing quite well with foreign-made aircraft for many years under US administration....and they have very good reasons",
                    "? I think that is a bit of an anomaly, but you might want to ask yourself this question: Where can some young people from Dubai or Bahrain",
                ]
            ],
            "win32": [
                [
                    "? I think that is a bit of an anomaly, especially since there aren't many Americans living here (like us). What makes you say they've",
                    "?  You are my country... so what does our future have to do with your problems?? \U0001f609\U0001f608\U0001f495 \U0001f5a4\ufffd",
                    "?\nThe U.S government has been doing quite well for decades now when compared strictly directly or indirectly as regards security issues.. They even made some",
                    " and how it's not like we're all in the same boat either! We had such fun meeting each other at different times this past summer :) It",
                ]
            ],
        }),
    ),
    RandomSamplingTestStruct(
        generation_config=get_multinomial_temperature_and_presence_penalty(),
        prompts=["What is OpenVINO?"],
        ref_texts=[
            [
                "\n\nOpenVINO is a software development platform developed by OpenVINO, Inc., which uses a RESTful API for server-side web applications"
            ]
        ],
    ),
    RandomSamplingTestStruct(
        generation_config=get_multinomial_temperature_and_frequence_penalty(),
        prompts=["What is OpenVINO?"],
        ref_texts=[
            [
                "\n\nOpenVINO is a software development platform developed by OpenVINO, Inc., which offers the Linux-based platform. OpenVINO's"
            ]
        ],
    ),
    RandomSamplingTestStruct(
        generation_config=get_greedy_with_penalties(),
        prompts=["What is OpenVINO?"],
        ref_texts=[
            [
                "\nOpenVINO is a software that allows users to create and manage their own virtual machines. It's designed for use with Windows, Mac OS X"
            ]
        ],
    ),
    RandomSamplingTestStruct(
        generation_config=get_multinomial_max_and_min_token(),
        prompts=["What is OpenVINO?"],
        ref_texts=get_current_platform_ref_texts({
            "linux": [
                [
                    "\nOpenVINO is a Linux distro. It's not as simple as using the Linux distro itself. OpenVINO is essentially a dist",
                    "\nOpenVINO is an open-source open-source software that allows anyone to work with a virtual machine, from a smartphone to an iPhone,",
                    "\n\nOpenVINO is a social networking tool. OpenVINO is a free virtualization service that works at scale. The tool provides the ability",
                ]
            ],
            "win32": [
                [
                    "\nOpenVINO is the latest addition to the OpenVINO series of platforms. OpenVINO is an open source software development framework for all platforms",
                    "\nOpenVINO is a browser-based virtual assistant that enables developers and developers to quickly communicate with their own virtual machines. Using this virtual assistant,",
                    "\n\nOpenVINO is a program designed to help you find the best open source open source software. The program, which is a lightweight package and",
                ]
            ],
        }),
    ),
]


@pytest.mark.parametrize(
    "test_struct", 
    RANDOM_SAMPLING_TEST_CASES,
    ids=[
        "multinomial_temperature",
        "multinomial_temperature_and_top_p",
        "multinomial_temperature_and_top_k",
        "multinomial_temperature_top_p_and_top_k",
        "multinomial_temperature_and_repetition_penalty",
        "multinomial_temperature_and_num_return_sequence",
        "multinomial_all_parameters",
        "multinomial_temperature_and_presence_penalty",
        "multinomial_temperature_and_frequence_penalty",
        "greedy_with_penalties",
        "multinomial_max_and_min_token",
    ]
)
def test_multinomial_sampling_against_reference(
    model_facebook_opt_125m: OVConvertedModelSchema,
    test_struct: RandomSamplingTestStruct
):
    generation_config = test_struct.generation_config

    prompts = test_struct.prompts
    generation_config.rng_seed = 0

    # Run multinomial without comparison with HF reference.
    run_ov_pipeline(
        models_path=model_facebook_opt_125m.models_path,
        prompt=prompts,
        generation_config=generation_config
    )

    # Reference comparison is not performed as sampling results are non-deterministic.
    # Discrete_distribution impl depends on platform, model inference results may depend on CPU.


class TokenCollector(StreamerBase):
    """Accumulates every generated token id."""

    def __init__(self):
        super().__init__()
        self.tokens: list[int] = []

    def write(self, token) -> StreamingStatus:
        try:
            self.tokens.append(int(token))
        except TypeError:
            self.tokens.extend(int(t) for t in token)
        return StreamingStatus.RUNNING

    def end(self) -> None:
        pass


def _generate_token_ids(
    model_schema: OVConvertedModelSchema, prompt: str, generation_config: GenerationConfig
) -> list[int]:
    pipe = LLMPipeline(model_schema.models_path, "CPU")
    collector = TokenCollector()
    pipe.generate(prompt, generation_config, collector)
    return collector.tokens


# A token id the tiny random model does not emit for this prompt at step 2,
# checked by the precondition assert below.
REASONING_END_TOKEN_ID = 1337


def test_reasoning_budget_force_close_greedy(model_tiny_random_phi3: OVConvertedModelSchema):
    prompt = "table is made of"
    baseline = _generate_token_ids(model_tiny_random_phi3, prompt, GenerationConfig(max_new_tokens=5, ignore_eos=True))
    # Precondition: the end-of-reasoning token must not occur naturally at the forced position.
    assert REASONING_END_TOKEN_ID not in baseline[:3]

    budgeted = _generate_token_ids(
        model_tiny_random_phi3,
        prompt,
        GenerationConfig(
            max_new_tokens=5,
            ignore_eos=True,
            reasoning_config=ReasoningConfig(budget=2, end_token_id=REASONING_END_TOKEN_ID),
        ),
    )
    # Tokens within the budget are untouched, the budget step force-closes the reasoning.
    assert budgeted[0] == baseline[0]
    assert budgeted[1] == baseline[1]
    assert budgeted[2] == REASONING_END_TOKEN_ID


def test_reasoning_budget_no_intervention_within_budget(model_tiny_random_phi3: OVConvertedModelSchema):
    prompt = "table is made of"
    baseline = _generate_token_ids(model_tiny_random_phi3, prompt, GenerationConfig(max_new_tokens=5, ignore_eos=True))
    # The budget can never be exhausted when it equals max_new_tokens, so the output is unchanged.
    budgeted = _generate_token_ids(
        model_tiny_random_phi3,
        prompt,
        GenerationConfig(
            max_new_tokens=5,
            ignore_eos=True,
            reasoning_config=ReasoningConfig(budget=5, end_token_id=REASONING_END_TOKEN_ID),
        ),
    )
    assert budgeted == baseline


def test_reasoning_budget_force_close_multinomial(model_tiny_random_phi3: OVConvertedModelSchema):
    prompt = "table is made of"
    # top_k=1 makes the multinomial path deterministic while still exercising the
    # truncated candidate-set (m_vector) code path of the budget transform.
    config = {
        "max_new_tokens": 5,
        "ignore_eos": True,
        "do_sample": True,
        "top_k": 1,
    }
    baseline = _generate_token_ids(model_tiny_random_phi3, prompt, GenerationConfig(**config))
    assert REASONING_END_TOKEN_ID not in baseline[:3]

    budgeted = _generate_token_ids(
        model_tiny_random_phi3,
        prompt,
        GenerationConfig(
            **config,
            reasoning_config=ReasoningConfig(budget=2, end_token_id=REASONING_END_TOKEN_ID),
        ),
    )
    assert budgeted[0] == baseline[0]
    assert budgeted[1] == baseline[1]
    # The end token replaces the truncated candidate set even though top_k kept another token.
    assert budgeted[2] == REASONING_END_TOKEN_ID


def test_reasoning_budget_force_close_stops_generation(model_tiny_random_phi3: OVConvertedModelSchema):
    prompt = "table is made of"
    baseline = _generate_token_ids(model_tiny_random_phi3, prompt, GenerationConfig(max_new_tokens=2, ignore_eos=True))
    assert len(baseline) == 2

    # When the forced end-of-reasoning token is also a stop token, generation ends at the budget.
    budgeted = _generate_token_ids(
        model_tiny_random_phi3,
        prompt,
        GenerationConfig(
            max_new_tokens=5,
            stop_token_ids={REASONING_END_TOKEN_ID},
            reasoning_config=ReasoningConfig(budget=2, end_token_id=REASONING_END_TOKEN_ID),
        ),
    )
    assert budgeted[:2] == baseline
    assert budgeted[-1] == REASONING_END_TOKEN_ID
    assert len(budgeted) == 3

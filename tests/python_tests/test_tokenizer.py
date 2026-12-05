# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import json
from pathlib import Path

import numpy as np
import openvino
import openvino.properties.hint as hints
import openvino.properties as props
import pytest
from data.models import get_models_list
from data.tokenizer_configs import get_tokenizer_configs
from openvino_genai import Tokenizer, ChatHistory
from openvino_tokenizers import convert_tokenizer
from transformers import AutoTokenizer
from huggingface_hub import snapshot_download

from utils.constants import get_disabled_mmap_ov_config
from optimum.utils.import_utils import is_transformers_version
from utils.hugging_face import convert_and_save_tokenizer, download_and_convert_model
from utils.network import retry_request
from utils.tokenizers import delete_rt_info, model_tmp_path


def load_genai_tokenizer_with_configs(configs: list[tuple], temp_path):
    delete_rt_info(configs, temp_path)

    for json_file in temp_path.glob("*.json"):
        json_file.unlink()

    for config_json, config_name in configs:
        with (temp_path / config_name).open("w", encoding="utf-8") as f:
            json.dump(config_json, f)

    ov_tokenizer = Tokenizer(temp_path)
    return ov_tokenizer


def get_chat_templates():
    # Returns chat templates saved in tokenizer_configs.py,
    # but skips some models that currently are not processed correctly.

    skipped_models = {
        # The following models fail even on HF, e.g. due to different message structure.
        "alexsobolev/IcaroLM",  # jinja2.exceptions.UndefinedError: 'dict object' has no attribute 'value'
        "AliAbdelrasheed/maqa_llama_4bit",  # jinja2.exceptions.UndefinedError: 'dict object' has no attribute 'from'
        "stephenlzc/Mistral-7B-v0.3-Chinese-Chat-uncensored",  # jinja2.exceptions.UndefinedError: 'system_message' is undefined
    }

    return [(k, v) for k, v in get_tokenizer_configs().items() if k not in skipped_models]


def assert_hf_equals_genai(hf_str: str, genai_str: str):
    assert hf_str == genai_str, f"HF reference:\n{hf_str}\nGenAI output:\n{genai_str}"


prompts = [
    "table is made of",
    "你好！ 你好嗎？",
    "Alan Turing was a",
    "The Sun is yellow because",
    ["The Sun is yellow because", "Alan Turing was a", "Alan Turing was a"],
]


@pytest.mark.parametrize(
    "pre_type,text,expected_tokens",
    [
        ("qwen35", " \na", ["\u0120\u010a", "a"]),
        ("qwen35", " (s)", ["\u0120(", "s", ")"]),
        ("qwen35", ":e", [":e"]),
        ("qwen35", "a\u0301", ["a\u00cc\u0123"]),
        ("qwen35", "1234", ["1", "2", "3", "4"]),
        ("qwen2", " \na", ["\u0120\u010a", "a"]),
        ("qwen2", " (s)", ["\u0120(", "s", ")"]),
        ("qwen2", ":e", [":e"]),
        ("qwen2", "a\u0301", ["a", "\u00cc", "\u0123"]),
        ("qwen2", "1234", ["1", "2", "3", "4"]),
        ("smollm", " \na", ["\u0120", "\u010a", "a"]),
        ("smollm", " (s)", ["\u0120(", "s", ")"]),
        ("smollm", ":e", [":", "e"]),
        ("smollm", "a\u0301", ["a", "\u00cc", "\u0123"]),
        ("smollm", "1234", ["1", "2", "3", "4"]),
        ("default", " \na", ["\u0120", "\u010a", "a"]),
        ("default", " (s)", ["\u0120", "(", "s", ")"]),
        ("default", ":e", [":", "e"]),
        ("default", "a\u0301", ["a", "\u00cc", "\u0123"]),
        ("default", "1234", ["123", "4"]),
    ],
)
def test_gguf_pre_tokenization(tmp_path, pre_type, text, expected_tokens):
    gguf = pytest.importorskip("gguf")
    from openvino_genai import GGUFTokenizer

    byte_alphabet = [
        chr(codepoint)
        for begin, end in [(33, 127), (161, 173), (174, 256), (256, 324)]
        for codepoint in range(begin, end)
    ]
    vocab = ["<eos>"] + sorted(byte_alphabet)
    vocab += ["\u0120\u010a", "\u0120(", ":e", "a\u00cc", "a\u00cc\u0123", "12", "123", "1234"]
    model_path = tmp_path / "tokenizer.gguf"
    writer = gguf.GGUFWriter(model_path, "gpt2")
    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre(pre_type)
    writer.add_token_list(vocab)
    writer.add_token_types([3] + [1] * (len(vocab) - 1))
    writer.add_token_merges(["\u0120 \u010a", "\u0120 (", ": e", "a \u00cc", "a\u00cc \u0123", "1 2", "12 3", "123 4"])
    writer.add_eos_token_id(0)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    tokenizer = GGUFTokenizer(model_path)
    actual = tokenizer.encode(text, add_special_tokens=False).input_ids.data.tolist()[0]
    expected = [vocab.index(token) for token in expected_tokens]
    assert actual == expected
    assert tokenizer.decode(actual, skip_special_tokens=False) == text


@pytest.fixture(scope="module")
def ov_hf_tokenizers(request):
    model_schema = download_and_convert_model(request.param)
    hf_tokenizer = model_schema.hf_tokenizer
    models_path = model_schema.models_path
    ov_tokenizer = Tokenizer(models_path)
    return ov_tokenizer, hf_tokenizer


@pytest.mark.parametrize("ov_hf_tokenizers", get_models_list(), indirect=True)
@pytest.mark.parametrize("prompt", prompts)
def test_encode(ov_hf_tokenizers, prompt):
    ov_tokenizer, hf_tokenizer = ov_hf_tokenizers

    encoded_ov = ov_tokenizer.encode(prompt).input_ids.data
    if is_transformers_version("<", "5.0"):
        if isinstance(prompt, list):
            encoded_hf = hf_tokenizer.batch_encode_plus(prompt)["input_ids"]
            for tokens_ov, tokens_hf in zip(encoded_ov, encoded_hf):
                assert np.all(tokens_ov == tokens_hf)
        else:
            encoded_hf = hf_tokenizer.encode(prompt)
            assert np.all(encoded_hf == encoded_ov[0])
    else:
        encoded_hf = hf_tokenizer(prompt, return_tensors="np", padding=True)["input_ids"]
        for tokens_ov, tokens_hf in zip(encoded_ov, encoded_hf):
            assert np.all(tokens_ov == tokens_hf)


@pytest.mark.parametrize("ov_hf_tokenizers", get_models_list(), indirect=True)
@pytest.mark.parametrize(
    "encoded_prompt", 
    [
        [1, 1591, 338, 1754, 310],
        [1, 17102, 323, 3864, 471, 263],
        # chinese characters
        [1, 29871, 30919, 31076, 30584, 29871, 30919, 31076, 232, 154, 145, 30882],
        # On meta-llama/Meta-Llama-3-8B-Instruct this becomes longer  after removing the last token
        [3113, 264, 364, 267],
        # batched tokens
        [
            [1, 1591, 338, 1754, 310],
            [1, 1591, 338, 1754, 310],
            [1, 17102, 323, 3864, 471, 263],
        ],
    ],
    ids=[
        "encoded_prompt",
        "encoded_prompt_2",
        "encoded_prompt_chinese",
        "encoded_prompt_meta_llama",
        "encoded_prompt_batched",
    ],
)
def test_decode(ov_hf_tokenizers, encoded_prompt):
    ov_tokenizer, hf_tokenizer = ov_hf_tokenizers
    decoded_ov = ov_tokenizer.decode(encoded_prompt)

    if isinstance(encoded_prompt[0], list):
        decoded_hf = hf_tokenizer.batch_decode(encoded_prompt, skip_special_tokens=True)
        for tokens_ov, tokens_hf in zip(decoded_ov, decoded_hf):
            assert np.all(tokens_ov == tokens_hf)
    else:
        decoded_hf = hf_tokenizer.decode(encoded_prompt, skip_special_tokens=True)
        assert decoded_hf == decoded_ov


CONVERSATION_EXAMPLE = [
    {"role": "user", "content": "1+1="},
    {"role": "assistant", "content": "1 + 1 = 2"},
    {"role": "user", "content": "What is the previous answer?"},
    {
        "role": "assistant",
        "content": "The previous answer was: 1 + 1 = 2. Please ask me your next question.",
    },
    {"role": "user", "content": "Why is the sun yellow?"},
    {"role": "assistant", "content": "Because it emits yeloow light."},
    {"role": "user", "content": "What was my first question?"},
]


@pytest.mark.parametrize("chat_config", get_chat_templates())
@pytest.mark.parametrize("ov_hf_tokenizers", get_models_list(), indirect=True)
def test_apply_chat_template(model_tmp_path, chat_config: tuple[str, dict], ov_hf_tokenizers):
    tokenizer_config = chat_config[1]
    # load hf_tokenizer only to apply chat template to ov_tokenizer later
    _, hf_tokenizer = ov_hf_tokenizers

    if isinstance(tokenizer_config["chat_template"], dict):
        tokenizer_config["chat_template"] = tokenizer_config["chat_template"]["default"]

    hf_full_history_str = hf_tokenizer.apply_chat_template(
        CONVERSATION_EXAMPLE, add_generation_prompt=False, tokenize=False, **tokenizer_config
    )

    ov_tokenizer = load_genai_tokenizer_with_configs([(tokenizer_config, "tokenizer_config.json")], model_tmp_path[1])
    ov_tokenizer.set_chat_template(tokenizer_config["chat_template"])
    ov_full_history_str = ov_tokenizer.apply_chat_template(CONVERSATION_EXAMPLE, add_generation_prompt=False)

    assert_hf_equals_genai(hf_full_history_str, ov_full_history_str)


@pytest.mark.parametrize("ov_hf_tokenizers", get_models_list(), indirect=True)
@pytest.mark.parametrize("tokenizer_config_model_id", ["google/gemma-3-1b-it"])
def test_apply_chat_template_nested_content(model_tmp_path, ov_hf_tokenizers, tokenizer_config_model_id):
    _, hf_tokenizer = ov_hf_tokenizers
    tokenizer_config = get_tokenizer_configs()[tokenizer_config_model_id] # Model from gated repo, use saved tokenizer config

    messages = [{
        "role": "user",
        "content": [
            { "type": "text", "text": "sample text"},
            { "type": "image" }
        ]
    }]

    add_generation_prompt = True
    
    hf_full_history_str = hf_tokenizer.apply_chat_template(
        messages, add_generation_prompt=add_generation_prompt, tokenize=False, **tokenizer_config
    )

    genai_tokenizer = load_genai_tokenizer_with_configs([(tokenizer_config, "tokenizer_config.json")], model_tmp_path[1])

    ov_full_history_str = genai_tokenizer.apply_chat_template(
        messages, add_generation_prompt=add_generation_prompt
    )

    assert_hf_equals_genai(hf_full_history_str, ov_full_history_str)

    chat_history = ChatHistory(messages)
    
    assert chat_history.get_messages() == messages

    genai_templated_chat_history = genai_tokenizer.apply_chat_template(
        chat_history, add_generation_prompt=add_generation_prompt
    )

    assert genai_templated_chat_history == ov_full_history_str


@pytest.mark.parametrize("ov_hf_tokenizers", get_models_list(), indirect=True)
@pytest.mark.parametrize("tokenizer_config_model_id", ["Qwen/Qwen3-8B-Base"])
def test_apply_chat_template_with_tools_and_extra_context(model_tmp_path, ov_hf_tokenizers, tokenizer_config_model_id):
    _, hf_tokenizer = ov_hf_tokenizers
    tokenizer_config = get_tokenizer_configs()[tokenizer_config_model_id] # Use saved tokenizer config

    tools = [{
        "type": "function",
        "function": {
            "name": "test",
            "parameters": {
                "type": "object",
                "properties": {
                    "arg": { "type": "string" }
                },
                "required": ["arg"]
            }
        }
    }]

    add_generation_prompt = True

    extra_context = { "enable_thinking": False }
    
    hf_full_history_str = hf_tokenizer.apply_chat_template(
        CONVERSATION_EXAMPLE, add_generation_prompt=add_generation_prompt, tokenize=False, tools=tools, **extra_context, **tokenizer_config
    )

    genai_tokenizer = load_genai_tokenizer_with_configs([(tokenizer_config, "tokenizer_config.json")], model_tmp_path[1])

    ov_full_history_str = genai_tokenizer.apply_chat_template(
        CONVERSATION_EXAMPLE, add_generation_prompt=add_generation_prompt, tools=tools, extra_context=extra_context
    )

    assert_hf_equals_genai(hf_full_history_str, ov_full_history_str)

    # Test tools and extra context set via chat history state
    chat_history = ChatHistory(CONVERSATION_EXAMPLE)
    chat_history.set_tools(tools)
    chat_history.set_extra_context(extra_context)
    genai_templated_chat_history = genai_tokenizer.apply_chat_template(
        chat_history, add_generation_prompt=add_generation_prompt
    )
    assert_hf_equals_genai(genai_templated_chat_history, ov_full_history_str)

    # Test apply_chat_template tools and extra_context arguments prioritized over chat history state
    chat_history.set_tools([])
    chat_history.set_extra_context({})
    genai_templated_chat_history = genai_tokenizer.apply_chat_template(
        chat_history, add_generation_prompt=add_generation_prompt, tools=tools, extra_context=extra_context
    )
    assert_hf_equals_genai(genai_templated_chat_history, ov_full_history_str)


@pytest.mark.parametrize(
    "hf_ov_genai_models", 
    [("Xenova/c4ai-command-r-v01-tokenizer", { "padding_side": None })],
    indirect=True
)
def test_non_string_chat_template(hf_ov_genai_models):
    hf_tokenizer, genai_tokenzier = hf_ov_genai_models
    
    hf_full_history_str = hf_tokenizer.apply_chat_template(
        CONVERSATION_EXAMPLE, add_generation_prompt=False, tokenize=False,
    )

    ov_full_history_str = genai_tokenzier.apply_chat_template(CONVERSATION_EXAMPLE, add_generation_prompt=False)

    assert_hf_equals_genai(hf_full_history_str, ov_full_history_str)


@pytest.mark.parametrize("ov_hf_tokenizers", get_models_list(), indirect=True)
def test_set_chat_template(ov_hf_tokenizers):
    ov_tokenizer, hf_tokenizer = ov_hf_tokenizers

    prompt = "how are you?"
    dummy_conversation = [
        {"role": "user", "content": prompt},
    ]
    identity_chat_template = "{% for message in messages %}{{ message['content'] }}{% endfor %}"

    templated_prompt_inline = ov_tokenizer.apply_chat_template(
        dummy_conversation,
        add_generation_prompt=False,
        chat_template=identity_chat_template,
    )

    ov_tokenizer.set_chat_template(identity_chat_template)
    templated_prompt = ov_tokenizer.apply_chat_template(dummy_conversation, add_generation_prompt=False)

    assert templated_prompt_inline == templated_prompt
    assert prompt == templated_prompt


@pytest.mark.parametrize(
    "ov_hf_tokenizers",
    [
        "optimum-intel-internal-testing/tiny-random-Phi3ForCausalLM",
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    ],
    indirect=True,
)
@pytest.mark.parametrize(
    "prompt",
    [
        "1+1=",
        "What is the previous answer?",
        "Why is the Sun yellow?",
        "What was my first question?",
        ["Why is the Sun yellow?"],
        "Multiline\nstring\nWow!",
        str.encode("如果您有任何疑问，请联系我们，我们将予以解答。", "unicode_escape"),
        str.encode("מחרוזת בדיקה", "unicode_escape"),
    ],
    ids=[
        "Sum",
        "Question 1",
        "Question 2",
        "Question 3",
        "Question 4",
        "Multiline string",
        "Unicode escape Chinese",
        "Unicode escape Hebrew",
    ]
)
def test_special_tokens(prompt, ov_hf_tokenizers):
    prompt = prompt.decode("unicode_escape") if isinstance(prompt, bytes) else prompt

    ov_tokenizer, hf_tokenizer = ov_hf_tokenizers

    # Calling encode with 'add_special_tokens' will set state flag.
    ov_res_add_spec = ov_tokenizer.encode(prompt, add_special_tokens=True).input_ids.data
    ov_res_no_spec = ov_tokenizer.encode(prompt, add_special_tokens=False).input_ids.data
    hf_res_add_spec = hf_tokenizer(prompt, return_tensors="np", add_special_tokens=True)["input_ids"]
    hf_res_no_spec = hf_tokenizer(prompt, return_tensors="np", add_special_tokens=False)["input_ids"]
    assert np.all(ov_res_add_spec == hf_res_add_spec)
    assert np.all(ov_res_no_spec == hf_res_no_spec)

    # Check that add_special_tokens flag indeed made any difference
    assert ov_res_add_spec.size != ov_res_no_spec.size
    assert hf_res_add_spec.size != hf_res_no_spec.size

    # Decode with 'skip_special_tokens'
    decoded_genai_skip_spec = ov_tokenizer.decode(hf_res_add_spec, skip_special_tokens=True)[0]
    decoded_genai_no_skip = ov_tokenizer.decode(hf_res_add_spec, skip_special_tokens=False)[0]
    decoded_hf_skip_spec = hf_tokenizer.decode(hf_res_add_spec[0], skip_special_tokens=True)
    decoded_hf_no_skip = hf_tokenizer.decode(hf_res_add_spec[0], skip_special_tokens=False)
    assert decoded_genai_skip_spec == decoded_hf_skip_spec
    assert decoded_genai_no_skip == decoded_hf_no_skip

    # Check that skip_special_tokens indeed made any difference
    assert decoded_genai_skip_spec != decoded_genai_no_skip
    assert decoded_hf_skip_spec != decoded_hf_no_skip


def test_multiple_infer_request_state(tmp_path):
    model_cached = snapshot_download("llamafactory/tiny-random-Llama-3")  # required to avoid HF rate limits
    hf_tokenizer = retry_request(lambda: AutoTokenizer.from_pretrained(model_cached))
    ov_tokenizer = convert_tokenizer(hf_tokenizer)
    openvino.save_model(ov_tokenizer, tmp_path / "openvino_tokenizer.xml")
    del ov_tokenizer, hf_tokenizer

    ov_tokenizer = Tokenizer(
        tmp_path,
        properties={hints.performance_mode: hints.PerformanceMode.THROUGHPUT} | get_disabled_mmap_ov_config(),
        )
    text = """<|begin_of_text|><|start_header_id|>system<|end_header_id|>

    You are a helpful assistant.<|eot_id|><|start_header_id|>user<|end_header_id|>

    What is OpenVINO?<|eot_id|><|start_header_id|>assistant<|end_header_id|>
    """
    result_tensors = [ov_tokenizer.encode(text, add_special_tokens=False).input_ids.data for _ in range(10)]
    gt_tensor = result_tensors.pop()
    assert all(((tensor.shape == gt_tensor.shape) and (tensor == gt_tensor).all()) for tensor in result_tensors)


@pytest.fixture(scope="module")
def hf_ov_genai_models(request, tmp_path_factory):
    model_id, args = request.param
    tok_load_properties = {"add_second_input": args.pop("add_second_input")} if "add_second_input" in args else {}
    
    hf_args = args.copy()  # to overcome mutable default argument side effects
    if "padding_side" in hf_args and hf_args["padding_side"] is None:
        # HF does not accept None.
        # Need to remove padding_side and let HF to choose default value,
        hf_args.pop("padding_side")
    else:
        hf_args["truncation_side"] = hf_args["padding_side"]
    model_dir = tmp_path_factory.getbasetemp() / model_id.replace("/", "_")
    model_dir.mkdir(exist_ok=True, parents=True)

    model_cached = snapshot_download(model_id)  # required to avoid HF rate limits
    hf_tokenizer = AutoTokenizer.from_pretrained(model_cached, **hf_args)
    convert_args = {"number_of_inputs": hf_args.pop("number_of_inputs")} if "number_of_inputs" in hf_args else {}
    convert_and_save_tokenizer(hf_tokenizer, model_dir, **convert_args)

    genai_tokenizer = Tokenizer(model_dir, tok_load_properties)
    return hf_tokenizer, genai_tokenizer


@pytest.mark.parametrize("add_special_tokens", [True, False])
@pytest.mark.parametrize("max_length", [None, 16, 103, 512, 1024])
@pytest.mark.parametrize("pad_to_max_length", [None, True, False])
# regardless of what side was set during conversion we should be able to set it at runtime
@pytest.mark.parametrize("padding_side", [None, "right", "left"])
@pytest.mark.parametrize(
    "prompt",
    [
        ["1+1=", "What is the previous answer?"],
        # long sentence exceeding max_length, check that is truncated
        "What is the previous answers? " * 1000,
        # check that short sentence is padded to long
        "what",
        # check that large batch with multilingual data is correctly padded
        [
            "1+1=",
            "What is the previous answer?",
            "Why is the Sun yellow?",
            "What was my first question?",
            "若我有一亿美元，在人工智能盛行的今天，我怎样投资才能收益最大化？",
            "מחרוזת בדיקה",
            "Multiline\nstring!\nWow!",
        ],
    ],
    ids=[
        "Sum and Question 1",
        "Long sentence",
        "Short sentence",
        "Multilingual data",
    ],
)
@pytest.mark.parametrize(
    "hf_ov_genai_models",
    [
        ("optimum-intel-internal-testing/tiny-random-Phi3ForCausalLM", {"padding_side": None}),
        ("TinyLlama/TinyLlama-1.1B-Chat-v1.0", {"padding_side": None}),
        ("optimum-intel-internal-testing/tiny-random-llava-next", {"padding_side": "right"}),
        ("optimum-intel-internal-testing/tiny-random-llava-next", {"padding_side": "left"}),
        (
            "BAAI/bge-small-en-v1.5",
            {"padding_side": None},
        ),  # model with 2 RaggedToDense ops
    ],
    ids=[
        "phi3",
        "TinyLlama-1.1B-Chat-v1.0",
        "llava-next-right",
        "llava-next-left",
        "bge-small-en-v1.5",
    ],
    indirect=True,
)
def test_padding(
    hf_ov_genai_models,
    add_special_tokens,
    max_length,
    pad_to_max_length,
    padding_side,
    prompt,
):
    hf_tokenizer, genai_tokenzier = hf_ov_genai_models

    # In openvino_tokenizers if sequences are of different length by default padding is applied
    # to the longest sequence in the batch since resulting tokenization is stored as a single  ov::Tensor
    # which cannot store irregular/ragged array.
    # Match HF truncating behavior explicitly. By default, GenAI tokenizers do not truncate.
    is_max_len_set = max_length is not None
    hf_pad_params_map = {
        None: {"padding": "longest", "truncation": is_max_len_set},
        False: {"padding": "longest", "truncation": is_max_len_set},
        True: {"padding": "max_length", "truncation": is_max_len_set},
    }
    hf_params = dict(
        add_special_tokens=add_special_tokens,
        max_length=max_length,
        **hf_pad_params_map[pad_to_max_length],
    )
    ov_params = {
        "add_special_tokens": add_special_tokens,
        "max_length": max_length,
        "pad_to_max_length": pad_to_max_length,
    }
    if is_max_len_set:
        ov_params["truncation"] = True
    if pad_to_max_length is None:
        ov_params.pop("pad_to_max_length")
    if max_length is None:
        hf_params.pop("max_length")
        ov_params.pop("max_length")

    if padding_side is not None:
        hf_params["padding_side"] = padding_side
        ov_params["padding_side"] = padding_side

    ov_res = genai_tokenzier.encode(prompt, **ov_params)
    hf_res = hf_tokenizer(prompt, return_tensors="np", **hf_params)

    assert np.all(ov_res.input_ids.data == hf_res["input_ids"])
    assert np.all(ov_res.attention_mask.data == hf_res["attention_mask"])


@pytest.mark.parametrize(
    "hf_ov_genai_models",
    [("optimum-intel-internal-testing/tiny-random-Phi3ForCausalLM", {"padding_side": None})],
    indirect=True,
)
def test_truncation_disabled_by_default(hf_ov_genai_models):
    hf_tokenizer, genai_tokenizer = hf_ov_genai_models
    prompt = "What is the previous answers? " * 100
    max_length = 16

    ov_res = genai_tokenizer.encode(prompt, max_length=max_length)
    hf_res = hf_tokenizer(prompt, return_tensors="np", truncation=False)

    assert ov_res.input_ids.data.shape == hf_res["input_ids"].shape
    assert ov_res.input_ids.data.shape[1] > max_length

    ov_truncated_res = genai_tokenizer.encode(prompt, max_length=max_length, truncation=True)
    hf_truncated_res = hf_tokenizer(prompt, return_tensors="np", max_length=max_length, truncation=True)

    assert np.all(ov_truncated_res.input_ids.data == hf_truncated_res["input_ids"])
    assert ov_truncated_res.input_ids.data.shape[1] == max_length


# Define model base configs
base_models_for_paired_input_test = [
    ("answerdotai/ModernBERT-base", {"padding_side": None}),
    ("TinyLlama/TinyLlama-1.1B-Chat-v1.0", {"padding_side": None}),
    ("optimum-intel-internal-testing/tiny-random-llava-next", {"padding_side": "right"}),
    ("optimum-intel-internal-testing/tiny-random-llava-next", {"padding_side": "left"}),
]

def make_model_params():
    # Parametrize over add_second_input and number_of_inputs
    params = []
    for model_id_and_params in base_models_for_paired_input_test:
        model_id, params_dict = model_id_and_params
        params.append((model_id, {**params_dict, "add_second_input": True}))
        params.append((model_id, {**params_dict, "number_of_inputs": 2}))

        # in this case even user requested add_second_input, since during conversion model will be ready for paired input
        # without calling the AddSecondInputPass.
        params.append((model_id, {**params_dict, "add_second_input": True, "number_of_inputs": 2}))
    return params

MODELS_WITH_PAIR_INPUT = make_model_params()

@pytest.mark.parametrize("hf_ov_genai_models", MODELS_WITH_PAIR_INPUT, indirect=True)
@pytest.mark.parametrize(
    "input_pair",
    [
        [
            ["hi", "sun in yellow"],
            ["Eng... test, string?!" * 100, "Multiline\nstring!\nWow!"],
            ["Eng... test, string?!", "Multiline\nstring!\nWow!" * 100],
            ["Eng... test, string?!" * 100, "Multiline\nstring!\nWow!" * 100],
            ["hi" * 20, "buy" * 90],
        ]
    ],
    ids=["batched_pairs_mixed_length"]
)
def test_two_inputs_string_list_of_lists_batched(hf_ov_genai_models, input_pair):
    # Check with batched inputs: list of [str, str] pairs, consistent with HF format.
    hf_tokenizer, genai_tokenizer = hf_ov_genai_models
    ov_encoded = genai_tokenizer.encode(input_pair).input_ids.data
    hf_encoded = hf_tokenizer(input_pair, return_tensors="np", padding=True)["input_ids"]
    assert np.all(ov_encoded == hf_encoded)

@pytest.mark.parametrize("hf_ov_genai_models", MODELS_WITH_PAIR_INPUT, indirect=True)
@pytest.mark.parametrize(
    "input_pair",
    [
        [["hi", "sun in yellow"]],
        [["Eng... test, string?!" * 100, "Multiline\nstring!\nWow!"]],
        [["Eng... test, string?!", "Multiline\nstring!\nWow!" * 100]],
        [["Eng... test, string?!" * 100, "Multiline\nstring!\nWow!" * 100]],
        [["hi" * 20, "buy" * 90]],
    ],
    ids=[
        "short_pair",
        "long_first_short_second",
        "short_first_long_second",
        "both_long",
        "repeated_tokens",
    ]
)
def test_two_inputs_string_list_of_lists(hf_ov_genai_models, input_pair):
    # Check with inputs consisted of lists of lists consistent with HF format.
    hf_tokenizer, genai_tokenzier = hf_ov_genai_models
    ov_encoded = genai_tokenzier.encode(input_pair).input_ids.data
    hf_encoded = hf_tokenizer(input_pair, return_tensors="np")["input_ids"]
    assert np.all(ov_encoded == hf_encoded)


@pytest.mark.parametrize("hf_ov_genai_models", MODELS_WITH_PAIR_INPUT, indirect=True)
@pytest.mark.parametrize(
    "input_pair",
    [
        [["Eng... test, string?!" * 100], ["Multiline\nstring!\nWow!"]],
        [["hi" * 20], ["buy" * 90]],
        [["What is the capital of Great Britain"] * 4, ["London is capital of Great Britain"]],
        [["What is the capital of Great Britain"], ["London is capital of Great Britain"] * 4],
    ],
    ids=[
        "broadcast_long_first_short_second",
        "broadcast_repeated_tokens",
        "broadcast_first_batch_4",
        "broadcast_second_batch_4",
    ]
)
def test_two_inputs_string(hf_ov_genai_models, input_pair):
    # Test when inputs are separate and they are broadcasted to the same length.
    # For HF we broadcast manually, but in GenAI this happens automatically.
    hf_tokenizer, genai_tokenzier = hf_ov_genai_models

    # broadcast ([N], [1]) and ([1], [N]) to ([N], [N]) for HF
    if len(input_pair[0]) > len(input_pair[1]):
        input_pair_hf = [[input_pair[0][i], input_pair[1][0]] for i in range(len(input_pair[0]))]
    else:
        input_pair_hf = [[input_pair[0][0], input_pair[1][i]] for i in range(len(input_pair[1]))]
    
    ov_encoded = genai_tokenzier.encode(*input_pair).input_ids.data
    hf_encoded = hf_tokenizer(input_pair_hf, return_tensors="np")["input_ids"]
    assert np.all(ov_encoded == hf_encoded)


def test_load_special_tokens_from_config_json(model_tmp_path):
    # test when there is an available config.json
    config_json = {
        "pad_token_id": 422,
        "bos_token_id": 42,
        "eos_token_id": 37,
    }
    tok = load_genai_tokenizer_with_configs([(config_json, "config.json")], model_tmp_path[1])
    assert tok.get_pad_token_id() == config_json["pad_token_id"]
    assert tok.get_bos_token_id() == config_json["bos_token_id"]
    assert tok.get_eos_token_id() == config_json["eos_token_id"]


def test_load_special_tokens_from_special_tokens_map_json(model_tmp_path):
    # test with special_tokens_map
    special_tokens_map_json = {
        "pad_token": {"content": "<custom_pad>"},
        "bos_token": {"content": "<custom_bos>"},
        "eos_token": {"content": "<custom_eos>"},
    }
    tok = load_genai_tokenizer_with_configs([(special_tokens_map_json, "special_tokens_map.json")], model_tmp_path[1])
    assert tok.get_pad_token() == special_tokens_map_json["pad_token"]["content"]
    assert tok.get_bos_token() == special_tokens_map_json["bos_token"]["content"]
    assert tok.get_eos_token() == special_tokens_map_json["eos_token"]["content"]


def test_load_special_tokens_from_tokenizer_config_json(model_tmp_path):
    # special_tokens_map is not available
    # but tokenize_config.json exists
    # will load both string and integer representations
    tok_config_json = {
        "added_tokens_decoder": {
            "422": {"content": "<pad>"},
            "37": {"content": "<s>"},
            "42": {"content": "</s>"},
        },
        "pad_token": "<pad>",
        "bos_token": "<s>",
        "eos_token": "</s>",
    }

    tok = load_genai_tokenizer_with_configs([(tok_config_json, "tokenizer_config.json")], model_tmp_path[1])
    assert tok.get_pad_token() == tok_config_json["pad_token"]
    assert tok.get_bos_token() == tok_config_json["bos_token"]
    assert tok.get_eos_token() == tok_config_json["eos_token"]

    assert tok.get_pad_token_id() == 422
    assert tok.get_bos_token_id() == 37
    assert tok.get_eos_token_id() == 42


def test_load_special_tokens_from_tokenizer_config_and_config_json(model_tmp_path):
    # both config.json is available and tokenizer_config.json available
    # check that it does not read int values from tokenizer_config.json if they are in config.json
    tok_config_json = {
        "added_tokens_decoder": {
            # integers differ from config.json to check they don't override config.json
            "777": {"content": "<pad>"},
            "888": {"content": "<s>"},
            "656": {"content": "</s>"},
        },
        "pad_token": "<pad>",
        "bos_token": "<s>",
        "eos_token": "</s>",
    }
    config_json = {
        "pad_token_id": 422,
        "bos_token_id": 42,
        "eos_token_id": 37,
    }
    configs = [(tok_config_json, "tokenizer_config.json"), (config_json, "config.json")]
    tok = load_genai_tokenizer_with_configs(configs, model_tmp_path[1])
    assert tok.get_pad_token_id() == config_json["pad_token_id"]
    assert tok.get_bos_token_id() == config_json["bos_token_id"]
    assert tok.get_eos_token_id() == config_json["eos_token_id"]

    assert tok.get_pad_token() == tok_config_json["pad_token"]
    assert tok.get_bos_token() == tok_config_json["bos_token"]
    assert tok.get_eos_token() == tok_config_json["eos_token"]


@pytest.mark.xfail(
    raises=AssertionError,
    reason="CVS-143410 ov tokenizer should be aligned with hf",
    strict=False,
)
def test_load_special_tokens_from_special_tokens_map_json_with_string_repr(
    model_tmp_path,
):
    # only string representation is provided, find token integers by inference
    model_id, temp_path = model_tmp_path
    model_cached = snapshot_download(model_id)  # required to avoid HF rate limits
    tokenizer = retry_request(lambda: AutoTokenizer.from_pretrained(model_cached, trust_remote_code=True))

    special_tokens_map_json = {}
    token_str_int_map = {}
    special_token_names = ["pad_token", "bos_token", "eos_token"]
    for token_str in special_token_names:
        if hasattr(tokenizer, token_str):
            token_val = getattr(tokenizer, token_str)
            special_tokens_map_json.update({token_str: {"content": token_val}})
            token_id = tokenizer(token_val, add_special_tokens=False)["input_ids"][0]
            token_str_int_map.update({token_str: token_id})

    # since only string representations are present in the json will try to get by inference
    tok = load_genai_tokenizer_with_configs([(special_tokens_map_json, "special_tokens_map.json")], temp_path)

    # check ids inferred correctly for special tokens existing if HF tokenizer
    if "pad_token" in token_str_int_map:
        assert tok.get_pad_token_id() == token_str_int_map["pad_token"]
    if "bos_token" in token_str_int_map:
        assert tok.get_bos_token_id() == token_str_int_map["bos_token"]
    if "eos_token" in token_str_int_map:
        assert tok.get_eos_token_id() == token_str_int_map["eos_token"]


@dataclasses.dataclass(frozen=True)
class ChatTemplates:
    reference: str | None
    rt_template: str | None
    chat_template_json: str | None
    processor_config_json: str | None
    tokenizer_config_json: str | None


def generate_tokenizer(tmp_path: Path, chat_templates: ChatTemplates) -> Tokenizer:
    input_ids = openvino.op.Constant(openvino.Type.i64, openvino.Shape([0, 0]), []).output(0)
    input_ids.get_tensor().set_names({"input_ids"})
    attention_mask = openvino.op.Constant(openvino.Type.i64, openvino.Shape([0, 0]), []).output(0)
    attention_mask.get_tensor().set_names({"attention_mask"})
    model = openvino.Model(
        [openvino.op.Result(input_ids), openvino.op.Result(attention_mask)],
        [openvino.op.Parameter(openvino.Type.string, openvino.Shape([1]))],
    )
    if chat_templates.rt_template is not None:
        model.set_rt_info(chat_templates.rt_template, "chat_template")
    if chat_templates.chat_template_json is not None:
        with (tmp_path / "chat_template.json").open("w", encoding="utf-8") as file:
            json.dump({"chat_template": chat_templates.chat_template_json}, file)
    if chat_templates.processor_config_json is not None:
        with (tmp_path / "processor_config.json").open("w", encoding="utf-8") as file:
            json.dump({"chat_template": chat_templates.processor_config_json}, file)
    if chat_templates.tokenizer_config_json is not None:
        with (tmp_path / "tokenizer_config.json").open("w", encoding="utf-8") as file:
            json.dump({"chat_template": chat_templates.tokenizer_config_json}, file)
    openvino.save_model(model, str(tmp_path / "openvino_tokenizer.xml"))
    return Tokenizer(tmp_path)


QWEN2_VL_2B = (
    "{% if messages is string %}{{ messages }}{% else %}{% for content in messages %}"
    "{% if content['type'] == 'image' or 'image' in content or 'image_url' in content %}"
    "<|vision_start|><|image_pad|><|vision_end|>{% elif content['type'] == 'video' or 'video' in content %}"
    "<|vision_start|><|video_pad|><|vision_end|>{% elif 'text' in content %}"
    "{{ content['text'] }}{% endif %}{% endfor %}{% endif %}"
)


SIMPLIFIED_QWEN2_VL_2B = "{% for message in messages %}{{ message['content'] }}{% endfor %}"


QWEN3_ASR_CHAT_TEMPLATE = """{%- set ns = namespace(system_text="") -%}
{%- for m in messages -%}
  {%- if m.role == 'system' -%}
    {%- if m.content is string -%}
      {%- set ns.system_text = ns.system_text + m.content -%}
    {%- else -%}
      {%- for c in m.content -%}
        {%- if c.type == 'text' and (c.text is defined) -%}
          {%- set ns.system_text = ns.system_text + c.text -%}
        {%- endif -%}
      {%- endfor -%}
    {%- endif -%}
  {%- endif -%}
{%- endfor -%}

{%- set ns2 = namespace(audio_tokens="") -%}
{%- for m in messages -%}
  {%- if m.content is not string -%}
    {%- for c in m.content -%}
      {%- if c.type == 'audio' or ('audio' in c) or ('audio_url' in c) -%}
        {%- set ns2.audio_tokens = ns2.audio_tokens + "<|audio_start|><|audio_pad|><|audio_end|>" -%}
      {%- endif -%}
    {%- endfor -%}
  {%- endif -%}
{%- endfor -%}

{{- '<|im_start|>system\\n' + (ns.system_text if ns.system_text is string else '') + '<|im_end|>\\n' -}}
{{- '<|im_start|>user\\n' + ns2.audio_tokens + '<|im_end|>\\n' -}}
{%- if add_generation_prompt -%}
{{- '<|im_start|>assistant\\n' -}}
{%- endif -%}"""


@pytest.mark.parametrize(
    "content,expected_content",
    [
        ([{"type": "audio"}], "<|audio_start|><|audio_pad|><|audio_end|>"),
        ("text without audio", ""),
    ],
)
def test_qwen3_asr_chat_template_fallback(tmp_path, capfd, content, expected_content):
    tokenizer = generate_tokenizer(tmp_path, ChatTemplates(None, QWEN3_ASR_CHAT_TEMPLATE, None, None, None))
    assert tokenizer.get_original_chat_template() == QWEN3_ASR_CHAT_TEMPLATE
    assert tokenizer.chat_template != QWEN3_ASR_CHAT_TEMPLATE

    history = ChatHistory([{"role": "system", "content": ""}, {"role": "user", "content": content}])
    expected = (
        f"<|im_start|>system\n<|im_end|>\n<|im_start|>user\n{expected_content}<|im_end|>\n<|im_start|>assistant\n"
    )
    assert tokenizer.apply_chat_template(history, add_generation_prompt=True) == expected
    assert "Failed to infer a tool call example" not in capfd.readouterr().err


def test_set_special_runtime_template(tmp_path):
    tokenizer = generate_tokenizer(tmp_path, ChatTemplates(None, None, None, None, None))
    tokenizer.chat_template = QWEN2_VL_2B
    assert tokenizer.chat_template == SIMPLIFIED_QWEN2_VL_2B


@pytest.mark.parametrize(
    "chat_templates",
    [
        ChatTemplates("correct template", "correct template", "", "", ""),
        ChatTemplates("correct template", None, "correct template", "", ""),
        ChatTemplates("correct template", None, None, "correct template", ""),
        ChatTemplates("correct template", None, None, None, "correct template"),
        # If the template is known to be not supported by GenAI, it's replaced with a simplified supported version:
        ChatTemplates(SIMPLIFIED_QWEN2_VL_2B, QWEN2_VL_2B, "", "", ""),
    ],
)
def test_template_priorities(tmp_path, chat_templates):
    tokenizer = generate_tokenizer(tmp_path, chat_templates)
    assert tokenizer.chat_template == chat_templates.reference


def test_chat_template_with_empty_output(tmp_path):
    tokenizer = generate_tokenizer(
        tmp_path, 
        ChatTemplates(None, None, None, None, None)
    )
    chat_template_with_empty_output = QWEN2_VL_2B + "\n"
    with pytest.raises(Exception):
        tokenizer.apply_chat_template(
            CONVERSATION_EXAMPLE, 
            add_generation_prompt=False, 
            chat_template=chat_template_with_empty_output
        )


def test_apply_chat_template_polyfills(tmp_path):
    tokenizer = generate_tokenizer(tmp_path, ChatTemplates(None, None, None, None, None))
    # The template supports neither the system role nor tool definitions.
    # Tool calls are rendered only for object arguments, in a <parameter name="..."> format that minja
    # doesn't recognize as native tool call support, so polyfills replace tool calls and tool responses with JSON.
    template = (
        "{% for m in messages %}{% if m['role'] != 'system' %}"
        "{{ m['role'] }}:{% if m['content'] %} {{ m['content'] }}{% endif %}\n"
        "{% if m['tool_calls'] %}{% for tc in m['tool_calls'] %}"
        "{% if tc['function']['arguments'] is mapping %}"
        "<tool_call><name>{{ tc['function']['name'] }}</name>"
        "{% for arg_name, arg_value in tc['function']['arguments'].items() %}"
        '<parameter name="{{ arg_name }}">{{ arg_value }}</parameter>'
        "{% endfor %}</tool_call>\n"
        "{% endif %}{% endfor %}{% endif %}"
        "{% endif %}{% endfor %}"
    )
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather in a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]

    def make_history(arguments):
        return [
            {"role": "system", "content": "SYSTEM_PROMPT"},
            {"role": "user", "content": "What is the weather in Paris?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": arguments},
                    }
                ],
            },
            {"role": "tool", "name": "get_weather", "tool_call_id": "call_1", "content": "TOOL_RESULT_22C"},
        ]

    string_args_history = make_history('{"city": "Paris", "unit": "celsius"}')
    object_args_history = make_history({"city": "Paris", "unit": "celsius"})

    expected_output_polyfills = """user: SYSTEM_PROMPT

You can call any of the following tools to satisfy the user's requests: [
  {
    "type": "function",
    "function": {
      "name": "get_weather",
      "description": "Get the current weather in a city",
      "parameters": {
        "type": "object",
        "properties": {
          "city": {
            "type": "string"
          }
        },
        "required": [
          "city"
        ]
      }
    }
  }
]

Example tool call syntax:

assistant: {
  "tool_calls": [
    {
      "name": "tool_name",
      "arguments": {
        "arg1": "some_value"
      },
      "id": "call_1___"
    }
  ]
}


What is the weather in Paris?assistant: {
  "tool_calls": [
    {
      "name": "get_weather",
      "arguments": {
        "city": "Paris",
        "unit": "celsius"
      },
      "id": "call_1"
    }
  ]
}user: {
  "tool_response": {
    "tool": "get_weather",
    "content": "TOOL_RESULT_22C",
    "tool_call_id": "call_1"
  }
}"""

    with_polyfills = tokenizer.apply_chat_template(
        string_args_history, add_generation_prompt=False, chat_template=template, tools=tools
    )

    assert expected_output_polyfills == with_polyfills

    object_args_with_polyfills = tokenizer.apply_chat_template(
        object_args_history, add_generation_prompt=False, chat_template=template, tools=tools
    )

    assert expected_output_polyfills == object_args_with_polyfills

    without_polyfills = tokenizer.apply_chat_template(
        string_args_history, add_generation_prompt=False, chat_template=template, tools=tools, apply_polyfills=False
    )
    print(without_polyfills)
    assert "user: What is the weather in Paris?assistant:tool: TOOL_RESULT_22C" == without_polyfills

    object_args_without_polyfills = tokenizer.apply_chat_template(
        make_history({"city": "Paris", "unit": "celsius"}),
        add_generation_prompt=False,
        chat_template=template,
        tools=tools,
        apply_polyfills=False,
    )
    assert (
        'user: What is the weather in Paris?assistant:<tool_call><name>get_weather</name><parameter name="city">Paris</parameter>'
        '<parameter name="unit">celsius</parameter></tool_call>\ntool: TOOL_RESULT_22C' == object_args_without_polyfills
    )


@pytest.mark.parametrize(
    "property_dict",
    [
        {props.num_streams: 2},
        {props.inference_num_threads: 2},
        {props.num_streams: 2, props.inference_num_threads: 2},
    ],
    ids=["num_streams", "inference_num_threads", "num_streams_and_inference_num_threads"],
)
def test_tokenizer_properties(tmp_path, property_dict):
    model_cached = snapshot_download("llamafactory/tiny-random-Llama-3")
    hf_tokenizer = retry_request(lambda: AutoTokenizer.from_pretrained(model_cached))
    ov_tokenizer = convert_tokenizer(hf_tokenizer)
    openvino.save_model(ov_tokenizer, tmp_path / "openvino_tokenizer.xml")
    del ov_tokenizer, hf_tokenizer

    ov_tokenizer = Tokenizer(
        tmp_path,
        properties=property_dict | get_disabled_mmap_ov_config(),
    )
    text = "What is OpenVINO?"
    result = ov_tokenizer.encode(text)
    assert result.input_ids.data.size > 0


PHI_4_CHAT_TEMPLATE = (
    "{% for message in messages %}{% if (message['role'] == 'system') %}"
    "{{'<|im_start|>system<|im_sep|>' + message['content'] + '<|im_end|>'}}"
    "{% elif (message['role'] == 'user') %}{{'<|im_start|>user<|im_sep|>' + message['content'] + '<|im_end|>'}}"
    "{% elif (message['role'] == 'assistant') %}"
    "{{'<|im_start|>assistant<|im_sep|>' + message['content'] + '<|im_end|>'}}"
    "{% endif %}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant<|im_sep|>' }}{% endif %}"
)

PHI_4_MINI_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{% if message['role'] == 'system' and 'tools' in message and message['tools'] is not none %}"
    "{{ '<|' + message['role'] + '|>' + message['content'] + '<|tool|>' + message['tools'] + '<|/tool|>' + '<|end|>' }}"
    "{% else %}{{ '<|' + message['role'] + '|>' + message['content'] + '<|end|>' }}{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|assistant|>' }}{% else %}{{ eos_token }}{% endif %}"
)


@pytest.mark.parametrize(
    "chat_template,end_of_turn,user_turn",
    [
        (PHI_4_CHAT_TEMPLATE, "<|im_end|>", "<|im_start|>user<|im_sep|>Hi"),
        (PHI_4_MINI_CHAT_TEMPLATE, "<|end|>", "<|user|>Hi"),
    ],
    ids=["phi-4", "phi-4-mini"],
)
def test_tool_call_example_polyfill_keeps_system_turn_open(tmp_path, chat_template, end_of_turn, user_turn):
    # The template has no native tool support, so the tools and an example tool call are added to the
    # system turn. The example must not carry the template's end-of-turn token, which would close the
    # system turn early and leave a stray end-of-turn token before the user turn.
    tokenizer = generate_tokenizer(tmp_path, ChatTemplates(None, None, None, None, None))
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]

    prompt = tokenizer.apply_chat_template(
        ChatHistory([{"role": "user", "content": "Hi"}]),
        add_generation_prompt=True,
        chat_template=chat_template,
        tools=tools,
    )

    example_start = prompt.index("Example tool call syntax:")
    user_start = prompt.index(user_turn)
    system_tail = prompt[example_start:user_start]

    assert '"tool_name"' in system_tail
    # Only the end-of-turn token that closes the system turn.
    assert system_tail.count(end_of_turn) == 1
    assert system_tail.endswith(end_of_turn)

# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import pytest
from transformers import AutoTokenizer
from huggingface_hub import snapshot_download
from openvino_genai import IncrementalParser, StreamingStatus, TextParserStreamer, TextStreamer, Tokenizer
from utils.hugging_face import convert_and_save_tokenizer
from utils.network import retry_request
from optimum.intel.utils.import_utils import is_transformers_version


def chunks(arr: list, n: int):
    for i in range(0, len(arr), n):
        yield arr[i:i + n]

tokenizer_model_ids = []
if is_transformers_version("<", "5.0"):
    # phi-1_5 fails with optimum-intel 423b423 and transformers>=5.0
    # TinyLlama fails because of accuracy drop with llama architecture
    # restore after fix of CVS-185559, CVS-185791
    tokenizer_model_ids = [
        "microsoft/phi-1_5",
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    ]
else:
    tokenizer_model_ids = [
        "openbmb/MiniCPM-o-2_6",
        "NousResearch/Meta-Llama-3-8B-Instruct",  # Open analog for gated "meta-llama/Meta-Llama-3-8B-Instruct",
    ]

# Check that fix for CVS-157216 works.
# String with apostrophe to check "meta-llama/Meta-Llama-3-8B-Instruct".
# If we decode without delay then we would get  "' " and then "'Set", note that space is removed.
# To fix this we introduced delay, this test checks that it works fine
str_with_apostrophe = """
Sub PrintFiles()
    Dim folder As Object
    Dim file As Object

'Set the folder to print from
    Set folder = Application.GetNamespace("Microsoft Office").PackagedInstance.GetFolder("Folder Name")
'Get all files in the folder
    folder.Files.Clear
"""
eng_prompts = [
    'What is the previous answer?',
    'Why is the Sun yellow?',
    'What was my first question?',
    "Multiline\nstring!\nWow!",
    "\n\n\n\t\t   A    lot\t\tof\twhitespaces\n!\n\n\n\t\n\n",
    str_with_apostrophe,
]

# tmp_path fixture is created with the use of prompt name.
# On win it causes issues, this is done to escape Win limitation on Unicode tmp path.
unicode_prompts = [*map(lambda x: str.encode(x, 'unicode_escape'), [
    "Multiline\nstring!\nWow!",
    "如果您有任何疑问，请联系我们，我们将予以解答。",
    "מחרוזת בדיקה",
    "Тестовая строка!",
    "Tester, la chaîne...",
    "سلسلة الاختبار",
    "Сынақ жолы á",
])]


@pytest.mark.transformers_dependent(
    reason="Some cases fails with optimum-intel 423b423 and transformers>=5.0, CVS-185559, CVS-185791"
)
@pytest.mark.parametrize("model_id", tokenizer_model_ids)
@pytest.mark.parametrize("prompt", [*eng_prompts, *unicode_prompts])
def test_text_prompts(tmp_path, prompt, model_id):
    prompt = prompt.decode('unicode_escape') if isinstance(prompt, bytes) else prompt

    if prompt == str_with_apostrophe and model_id == "TinyLlama/TinyLlama-1.1B-Chat-v1.0":
        pytest.skip(reason="This test is skipped because of the specific behaviour of TinyLlama CVS-162362. It's not a bug HF behaves the same.")
    
    model_id, hf_tok_load_params = (model_id[0], model_id[1]) if isinstance(model_id, tuple) else (model_id, {})

    model_cached = snapshot_download(model_id)  # required to avoid HF rate limits
    hf_tokenizer = retry_request(
        lambda: AutoTokenizer.from_pretrained(model_cached, **hf_tok_load_params, trust_remote_code=True)
    )
    convert_and_save_tokenizer(hf_tokenizer, tmp_path)
    ov_tokenizer = Tokenizer(tmp_path)
    tokens = ov_tokenizer.encode(prompt=prompt).input_ids.data[0].tolist()
    streamer = TextStreamer(ov_tokenizer, lambda x: accumulated.append(x))
    accumulated = []
    for token in tokens:
        streamer.write(token)
    streamer.end()

    assert ''.join(accumulated) == ov_tokenizer.decode(tokens)

    for chunk_size in [1,2,3,4,5]:
        accumulated.clear()
        for token_chunk in chunks(tokens, chunk_size):
            streamer.write(token_chunk)
        streamer.end()
        assert ''.join(accumulated) == ov_tokenizer.decode(tokens)


encoded_prompts = [
    # This tokens caused error in Meta-Llama-3-8B-Instruct
    [2, 3479, 990, 122, 254, 9, 70, 498, 655],

    # '\n\n# 利用re.sub()方法，�' with UTF8 invalid for "microsoft/phi-1_5"
    [198, 198, 2, 10263, 230, 102, 18796, 101, 260, 13],
    # '룅튜룅튜�' causes error on "openbmb/MiniCPM-o-2_6" / "optimum-intel-internal-testing/tiny-random-minicpmv-2_6"
    [167, 96, 227, 169, 232, 250, 167, 96, 227, 169, 232, 250, 167],
]


@pytest.mark.transformers_dependent(
    reason="Some cases fails with optimum-intel 423b423 and transformers>=5.0, CVS-185559, CVS-185791"
)
@pytest.mark.parametrize("model_id", tokenizer_model_ids)
@pytest.mark.parametrize("encoded_prompt", encoded_prompts)
def test_encoded_prompts(tmp_path, encoded_prompt, model_id):
    model_id, hf_tok_load_params = (model_id[0], model_id[1]) if isinstance(model_id, tuple) else (model_id, {})

    model_cached = snapshot_download(model_id)  # required to avoid HF rate limits
    hf_tokenizer = retry_request(
        lambda: AutoTokenizer.from_pretrained(model_cached, **hf_tok_load_params, trust_remote_code=True)
    )
    convert_and_save_tokenizer(hf_tokenizer, tmp_path)
    ov_tokenizer = Tokenizer(tmp_path)

    streamer = TextStreamer(ov_tokenizer, lambda x: accumulated.append(x))
    accumulated = []
    for token in encoded_prompt:
        streamer.write(token)
    streamer.end()

    assert ''.join(accumulated) == ov_tokenizer.decode(encoded_prompt)

    for chunk_size in [1,2,3,4,5]:
        accumulated.clear()
        for token_chunk in chunks(encoded_prompt, chunk_size):
            streamer.write(token_chunk)
        streamer.end()
        assert ''.join(accumulated) == ov_tokenizer.decode(encoded_prompt)


@pytest.fixture(scope="module")
def parser_tokenizer(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("parser_tokenizer")
    model_cached = snapshot_download("hf-internal-testing/tiny-random-gpt2", allow_patterns=["*.json", "*.txt"])
    hf_tokenizer = retry_request(lambda: AutoTokenizer.from_pretrained(model_cached))
    convert_and_save_tokenizer(hf_tokenizer, tmp_path)
    return Tokenizer(tmp_path)


@pytest.fixture
def recording_streamer(parser_tokenizer):
    calls = []

    class Recorder(IncrementalParser):
        def parse(self, delta_message, delta_text, delta_tokens=None):
            calls.append((delta_text, delta_tokens))
            return delta_text

        def reset(self):
            calls.clear()

    class Streamer(TextParserStreamer):
        def write(self, message):
            return StreamingStatus.RUNNING

    return Streamer(parser_tokenizer, [Recorder()]), calls


@pytest.mark.parametrize("chunk_size", [1, 3, 5])
def test_parser_delta_tokens(parser_tokenizer, recording_streamer, chunk_size):
    tokenizer = parser_tokenizer
    streamer, calls = recording_streamer
    for text in [
        "",
        "A",
        "ABCD\nEFG\nHI",
        "AB\nCD",
        "AB\u20acCD\n",
        "A\n<|endoftext|>",
        "<|endoftext|>",
        "A<|endoftext|><|endoftext|>",
        "BC",
    ]:
        calls.clear()
        tokens = tokenizer.encode(text, add_special_tokens=False).input_ids.data[0].tolist()
        for chunk in chunks(tokens, chunk_size):
            streamer._write(chunk)
        streamer.end()
        streamer.end()

        assert [token for _, ids in calls for token in ids] == tokens
        assert "".join(delta for delta, _ in calls) == tokenizer.decode(tokens)
        for delta, ids in calls:
            assert ids
            assert tokenizer.decode(ids) == delta


def test_parser_reset_discards_pending_tokens(parser_tokenizer, recording_streamer):
    streamer, calls = recording_streamer
    tokens = parser_tokenizer.encode("ABCD", add_special_tokens=False).input_ids.data[0].tolist()
    streamer._write(tokens)
    assert calls == [(parser_tokenizer.decode(tokens[:-2]), tokens[:-2])]
    streamer.reset()
    streamer._write(tokens[-1:])
    streamer.end()
    assert calls == [(parser_tokenizer.decode(tokens[-1:]), tokens[-1:])]

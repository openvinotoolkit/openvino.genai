# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import MagicMock

import openvino as ov
import openvino_genai
import pytest
from openvino_tokenizers import convert_tokenizer
from task import text_generation, text_generation_chat
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast

BOS, HI = 1, 3
ARGS = {
    "seed": 42,
    "batch_size": 1,
    "output_dir": None,
    "disable_prompt_permutation": True,
    "infer_count": 1,
    "end_token_stopping": False,
    "num_beams": 1,
    "empty_lora": False,
    "model_name": "test",
}


class InputCaptured(Exception):
    pass


@pytest.fixture(scope="module")
def hf_tokenizer():
    """A tokenizer that adds BOS to plain text, with a chat template that adds it too, as in Llama 3."""
    backend = Tokenizer(models.WordLevel({"<unk>": 0, "<s>": BOS, "</s>": 2, "hi": HI}, "<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    backend.post_processor = processors.TemplateProcessing(single="<s> $A", special_tokens=[("<s>", BOS)])
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", bos_token="<s>", eos_token="</s>")
    tokenizer.chat_template = "{{ bos_token }}{% for m in messages %}{{ m['content'] }}{% endfor %}"
    return tokenizer


@pytest.fixture(scope="module")
def genai_tokenizer(hf_tokenizer, tmp_path_factory):
    path = tmp_path_factory.mktemp("tokenizer")
    for model, name in zip(convert_tokenizer(hf_tokenizer, with_detokenizer=True), ("tokenizer", "detokenizer")):
        ov.save_model(model, path / f"openvino_{name}.xml")
    tokenizer = openvino_genai.Tokenizer(path)
    tokenizer.set_chat_template(hf_tokenizer.chat_template)
    return tokenizer


def make_model(tokenizer):
    model = MagicMock()
    model.get_tokenizer.return_value = tokenizer
    model.get_generation_config.return_value = openvino_genai.GenerationConfig()
    model.generate.side_effect = InputCaptured
    return model


@pytest.mark.parametrize("backend", ["optimum", "genai", "genai_with_stream"])
@pytest.mark.parametrize("apply_chat_template", [True, False], ids=["chat_template", "plain_text"])
def test_text_generation_input_has_one_bos(backend, apply_chat_template, hf_tokenizer, genai_tokenizer):
    run = {
        "optimum": text_generation.run_text_generation,
        "genai": text_generation.run_text_generation_genai,
        "genai_with_stream": text_generation.run_text_generation_genai_with_stream,
    }[backend]
    model = make_model(genai_tokenizer)
    unused = MagicMock()
    args = ARGS | {"apply_chat_template": apply_chat_template}

    with pytest.raises(InputCaptured):
        run("hi", 0, model, hf_tokenizer, args, [], {0: {}}, 0, unused, 1, False, "", 0, unused, "")

    call = model.generate.call_args
    input_ids = call.kwargs["input_ids"] if backend == "optimum" else call.args[0].input_ids.data
    assert input_ids.tolist() == [[BOS, HI]]


def test_optimum_chat_input_has_one_bos(hf_tokenizer):
    model = make_model(None)
    adapter = text_generation_chat.OptimumTextGenerationChatAdapter(model, hf_tokenizer, ARGS, 1, False)
    adapter.init_chat()

    with pytest.raises(InputCaptured):
        adapter.run_chat_iteration("hi", "", None)

    assert model.generate.call_args.kwargs["input_ids"].tolist() == [[BOS, HI]]

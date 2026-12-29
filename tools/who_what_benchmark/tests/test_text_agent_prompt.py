# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast

from whowhatbench.text_agent_evaluator import TextAgentEvaluator


@pytest.mark.parametrize(
    ("chat_template", "expected_prompt"),
    [
        (
            "{{ bos_token }}{% generation %}{{ tools | tojson }}{% endgeneration %}",
            '<s>[{"name": "f", "about": "\'<x>\'"}]',
        ),
        # The from_json filter is supported by WWB but not by transformers.
        ("{{ bos_token }}{{ ('[1]' | from_json)[0] }}{{ tools | tojson }}", '<s>1[{"name": "f", "about": "\'<x>\'"}]'),
    ],
    ids=["transformers", "from_json"],
)
def test_model_receives_expected_prompt(chat_template, expected_prompt):
    vocab = {token: i for i, token in enumerate(["<s>", *sorted(pre_tokenizers.ByteLevel.alphabet())])}
    backend = Tokenizer(models.BPE(vocab, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    # Like Llama, add BOS by default, so it is duplicated if the template adds it too.
    backend.post_processor = processors.TemplateProcessing(single="<s> $A", special_tokens=[("<s>", 0)])
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, bos_token="<s>", chat_template=chat_template)

    received = []
    model = SimpleNamespace(
        forward=lambda input_ids, attention_mask: None,
        generate=lambda input_ids, **kwargs: received.append(input_ids) or torch.cat([input_ids, input_ids], dim=-1),
    )
    evaluator = object.__new__(TextAgentEvaluator)
    evaluator.chat_template_source = None
    evaluator.max_new_tokens = 1
    record = {"messages": [{"role": "user", "content": "hi"}], "tools": [{"name": "f", "about": "'<x>'"}]}

    evaluator._generate_non_genai(model, tokenizer, record, chat_template)

    assert received[0].tolist() == [tokenizer(expected_prompt, add_special_tokens=False)["input_ids"]]

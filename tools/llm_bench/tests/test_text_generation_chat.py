# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from task.text_generation_chat import OptimumTextGenerationChatAdapter  # noqa: E402

EOS, HI, HELLO, BYE = 1, 2, 3, 4
ARGS = {"seed": 42, "infer_count": 8, "num_beams": 1, "end_token_stopping": False, "model_name": "test"}


class FakeModel:
    """Answers every prompt with the same tokens and keeps the inputs it got."""

    def __init__(self, answer):
        self.answer = answer
        self.inputs = []
        self.config = SimpleNamespace(is_encoder_decoder=False, eos_token_id=EOS)
        self.generation_config = SimpleNamespace(eos_token_id=EOS)

    def generate(self, input_ids, **kwargs):
        self.inputs.append(input_ids[0].tolist())
        return SimpleNamespace(sequences=torch.cat([input_ids, torch.tensor([self.answer])], dim=1))


@pytest.fixture
def tokenizer():
    backend = Tokenizer(models.WordLevel({"<unk>": 0, "</s>": EOS, "hi": HI, "hello": HELLO, "bye": BYE}, "<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", eos_token="</s>")
    # Like most chat templates, it ends every message itself.
    tokenizer.chat_template = "{% for m in messages %}{{ m['content'] }}{{ eos_token }}{% endfor %}"
    return tokenizer


@pytest.mark.parametrize("answer", [[HELLO, EOS], [HELLO]], ids=["stopped_at_eos", "stopped_at_max_tokens"])
def test_answer_in_chat_history_has_one_end_token(tokenizer, answer):
    model = FakeModel(answer)
    adapter = OptimumTextGenerationChatAdapter(model, tokenizer, ARGS, 1, False)
    adapter.init_chat()

    adapter.run_chat_iteration("hi", "", None)
    adapter.run_chat_iteration("bye", "", None)

    assert adapter.get_messages()[1] == {"role": "assistant", "content": "hello"}
    assert model.inputs == [[HI, EOS], [HI, EOS, HELLO, EOS, BYE, EOS]]

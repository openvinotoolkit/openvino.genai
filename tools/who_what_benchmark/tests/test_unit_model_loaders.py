# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import diffusers
import pytest
import torch
import transformers

from whowhatbench import model_loaders, speech_recognition_model_wrappers, wwb


@pytest.mark.parametrize(
    ("dtype_name", "expected_dtype"),
    [
        ("float32", torch.float32),
        ("bf16", torch.bfloat16),
    ],
)
# One model type per load_model() branch, with the HF entry point that receives torch_dtype.
@pytest.mark.parametrize(
    ("model_type", "hf_module", "hf_class", "hf_method"),
    [
        ("text", model_loaders, "AutoModelForCausalLM", "from_pretrained"),
        ("text-to-image", diffusers, "DiffusionPipeline", "from_pretrained"),
        ("visual-text", transformers, "AutoModelForImageTextToText", "from_pretrained"),
        ("image-to-image", diffusers, "AutoPipelineForImage2Image", "from_pretrained"),
        ("image-inpainting", diffusers, "AutoPipelineForInpainting", "from_pretrained"),
        ("text-embedding", transformers, "AutoModel", "from_pretrained"),
        ("text-reranking", transformers, "AutoModelForSequenceClassification", "from_pretrained"),
        ("text-to-video", diffusers, "DiffusionPipeline", "from_pretrained"),
        ("image-to-video", diffusers, "LTXImageToVideoPipeline", "from_pretrained"),
        ("speech-generation", transformers, "SpeechT5ForTextToSpeech", "from_pretrained"),
        ("speech-recognition", speech_recognition_model_wrappers, "ASRHFTranscriber", "create"),
    ],
)
def test_cli_dtype_reaches_hf_loader(
    monkeypatch, model_type, hf_module, hf_class, hf_method, dtype_name, expected_dtype
):
    monkeypatch.setattr(
        sys,
        "argv",
        ["wwb", "--gt-data", "gt.csv", "--model-type", model_type, "--hf", "--torch-dtype", dtype_name],
    )
    args = wwb.parse_args()
    wwb.check_args(args)
    model_class = Mock()
    # model.config.model_type is compared with strings after loading.
    getattr(model_class, hf_method).return_value.config.model_type = "dummy"
    monkeypatch.setattr(hf_module, hf_class, model_class)
    monkeypatch.setattr(
        model_loaders.AutoConfig,
        "from_pretrained",
        lambda *_, **__: SimpleNamespace(model_type="dummy", quantization_config=None),
    )
    monkeypatch.setattr(model_loaders, "read_model_json", lambda *_: None)
    monkeypatch.setattr(transformers, "SpeechT5Processor", Mock())
    monkeypatch.setattr(transformers, "SpeechT5HifiGan", Mock())
    monkeypatch.setattr(model_loaders.torch.cuda, "is_available", lambda: False)

    model_loaders.load_model(args.model_type, "dummy-model", use_hf=args.hf, torch_dtype=args.torch_dtype)
    assert getattr(model_class, hf_method).call_args.kwargs["torch_dtype"] is expected_dtype

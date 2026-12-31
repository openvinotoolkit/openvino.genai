# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import re
import sys
from pathlib import Path

import pytest

from conftest import run_wwb
from huggingface_hub import hf_hub_download
from whowhatbench import model_loaders, wwb


pytestmark = pytest.mark.skipif(sys.platform.startswith("win"), reason="llama.cpp tests run on Linux only")


@pytest.mark.parametrize(
    ("args", "expected_message"),
    [
        (["--model-type", "text", "--llamacpp-chat"], "--llamacpp-chat requires --llamacpp"),
        (
            ["--base-model", "dummy_base_model", "--model-type", "text", "--llamacpp", "--hf"],
            "Options --hf, --genai and --llamacpp are mutually exclusive",
        ),
        (["--model-type", "text-chat", "--llamacpp"], "--llamacpp is supported only with --model-type text"),
        (["--model-type", "text"], "Ground-truth data file"),
    ],
    ids=["llamacpp_chat", "mutually_exclusive", "text_chat", "default_n_ctx_not_blocking"],
)
def test_cli_rejects_invalid_args(tmp_path, monkeypatch, args, expected_message):
    monkeypatch.setattr(sys, "argv", ["wwb", "--gt-data", str(tmp_path / "missing.csv"), *args])

    with pytest.raises(ValueError, match=re.escape(expected_message)):
        wwb.main()


@pytest.mark.parametrize(
    ("use_hf", "use_llamacpp", "expected_message"),
    [
        (False, False, "--llamacpp-n-ctx requires --llamacpp"),
        (True, True, "--llamacpp-n-ctx is supported only when llama.cpp is the selected text backend"),
    ],
)
def test_loader_rejects_llamacpp_n_ctx(use_hf, use_llamacpp, expected_message):
    with pytest.raises(ValueError, match=re.escape(expected_message)):
        model_loaders.load_model(
            "text",
            "dummy_model",
            "CPU",
            None,
            use_hf,
            False,
            use_llamacpp,
            llamacpp_n_ctx=4096,
        )


@pytest.mark.parametrize(
    "extra_kwargs",
    [
        {"llamacpp_n_ctx": None},
        {},
    ],
    ids=["explicit_none", "key_omitted"],
)
def test_loader_sets_llamacpp_n_ctx_default_for_llamacpp_backend(monkeypatch, extra_kwargs):
    captured = {}

    def fake_load_text_llamacpp_pipeline(model_dir, **kwargs):
        captured["model_dir"] = model_dir
        captured["kwargs"] = kwargs
        return object()

    monkeypatch.setattr(model_loaders, "load_text_llamacpp_pipeline", fake_load_text_llamacpp_pipeline)

    model_loaders.load_model(
        "text",
        "dummy_model",
        "CPU",
        None,
        False,
        False,
        True,
        **extra_kwargs,
    )

    assert captured["kwargs"]["llamacpp_n_ctx"] == 8192


def _get_tiny_llamacpp_model() -> Path:
    return Path(
        hf_hub_download(
            repo_id="afrideva/Tinystories-gpt-0.1-3m-GGUF",
            filename="tinystories-gpt-0.1-3m.Q2_K.gguf",
        )
    )


def test_text_llamacpp_real_gguf_logs_backend_and_n_ctx(tmp_path):
    pytest.importorskip("llama_cpp")

    gguf_path = _get_tiny_llamacpp_model()
    gt_data = tmp_path / "llamacpp_gt.csv"
    n_ctx = 2048

    output = run_wwb(
        [
            "--base-model",
            str(gguf_path),
            "--llamacpp",
            "--llamacpp-n-ctx",
            str(n_ctx),
            "--model-type",
            "text",
            "--gt-data",
            str(gt_data),
            "--num-samples",
            "1",
            "--max_new_tokens",
            "8",
        ]
    )

    assert "Using llama.cpp API" in output
    assert f"Using llama.cpp API (n_ctx={n_ctx})" in output
    assert gt_data.exists()

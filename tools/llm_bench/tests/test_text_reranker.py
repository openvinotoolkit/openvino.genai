# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import importlib
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

LLM_BENCH_ROOT = Path(__file__).resolve().parents[1]
if str(LLM_BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(LLM_BENCH_ROOT))


def _load_text_reranker_module(monkeypatch):
    """Import task.text_reranker with optional heavy runtime deps stubbed if missing."""
    for mod_name in (
        "transformers",
        "transformers.image_utils",
        "librosa",
        "openvino",
        "openvino_genai",
        "optimum",
        "optimum.intel",
        "optimum.intel.openvino",
        "llm_bench_utils.ov_utils",
        "llm_bench_utils.pt_utils",
        "llm_bench_utils.model_utils",
        "llm_bench_utils.prompt_utils",
        "llm_bench_utils.config_class",
    ):
        if mod_name not in sys.modules:
            stub = types.ModuleType(mod_name)
            if mod_name == "transformers":
                stub.__path__ = []
                stub.AutoConfig = MagicMock()
                stub.set_seed = MagicMock()
            elif mod_name == "transformers.image_utils":
                stub.load_image = MagicMock()
            elif mod_name == "llm_bench_utils.prompt_utils":
                stub.get_text_prompt = MagicMock()
            elif mod_name == "llm_bench_utils.model_utils":
                stub.get_model_precision = MagicMock(return_value="FP32")
            elif mod_name == "llm_bench_utils.config_class":

                class UseCaseTextReranker:
                    DEFAULT_MAX_LENGTH = 200
                    DEFAULT_MAX_LENGTH_QWEN = 8192

                    @staticmethod
                    def is_qwen3(config):
                        return config.model_type == "qwen3"

                    @staticmethod
                    def is_qwen_causallm_arch(config):
                        return config.model_type == "qwen3" and "Qwen3ForCausalLM" in getattr(
                            config, "architectures", []
                        )

                    @staticmethod
                    def get_default_max_length(config):
                        return (
                            UseCaseTextReranker.DEFAULT_MAX_LENGTH_QWEN
                            if config.model_type == "qwen3"
                            else UseCaseTextReranker.DEFAULT_MAX_LENGTH
                        )

                stub.UseCaseTextReranker = UseCaseTextReranker
            monkeypatch.setitem(sys.modules, mod_name, stub)

    import llm_bench_utils

    for attr in ("ov_utils", "pt_utils", "model_utils", "prompt_utils", "config_class"):
        monkeypatch.setattr(llm_bench_utils, attr, sys.modules[f"llm_bench_utils.{attr}"], raising=False)

    sys.modules.pop("task.text_reranker", None)
    return importlib.import_module("task.text_reranker")


def _make_args(batch_size=1):
    return {
        "model_name": "test-reranker",
        "batch_size": batch_size,
        "output_dir": None,
        "infer_count": None,
        "seed": 42,
        "num_beams": 1,
        "rerank_texts_file": None,
        "rerank_texts": ["First English document.", "Second English document."],
        "rerank_top_n": 2,
        "rerank_max_length": 128,
    }


def _make_reranker(mod, *, model_type="bert", architectures=None, batch_size=1):
    args = _make_args(batch_size=batch_size)
    args["use_case"] = sys.modules["llm_bench_utils.config_class"].UseCaseTextReranker()

    model = MagicMock()
    model.config = SimpleNamespace(
        model_type=model_type,
        architectures=architectures or ["BertForSequenceClassification"],
    )

    class _FakeTokens:
        def numel(self):
            return 4

    def _tok(*_a, **_kw):
        return {"input_ids": [_FakeTokens(), _FakeTokens()]}

    tokenizer = MagicMock(side_effect=_tok)
    mem_meter = MagicMock()
    mem_meter.iter_stop_and_collect_data.return_value = (-1, -1, -1, -1)

    return mod.TextRerankerOptimum(model, tokenizer, args, Path("/models/test-reranker"), mem_meter)


def test_optimum_reranker_clamps_batch_size(monkeypatch):
    mod = _load_text_reranker_module(monkeypatch)
    pipeline = _make_reranker(mod, batch_size=4)
    assert pipeline.batch_size == 1


def test_optimum_reranker_total_time_in_seconds_and_rerank_metrics(monkeypatch):
    mod = _load_text_reranker_module(monkeypatch)
    pipeline = _make_reranker(mod)

    captured = {}
    monkeypatch.setattr(mod.metrics_print, "print_metrics", lambda *a, **kw: captured.update(kw))

    monkeypatch.setattr(
        pipeline, "tokenize", lambda *_a, **_kw: ({"input_ids": [MagicMock(numel=lambda: 5)] * 2}, 0.02)
    )
    monkeypatch.setattr(pipeline, "generate", lambda *_a, **_kw: ([(0, 0.9), (1, 0.1)], 0.5))

    bench_hook = MagicMock()
    bench_hook.get_time_list.return_value = [0.4]
    bench_hook.get_time_infer_list.return_value = [0.4]

    iter_data, _ = pipeline.run("English query", iter_num=1, prompt_index=0, proc_id=0, bench_hook=bench_hook)

    # generation_time is 0.5s, tokenization_time is 0.02s (20ms), so total must be 0.52s (not 20.5s).
    assert iter_data["generation_time"] == pytest.approx(0.52)
    assert captured.get("text_rerank") == {"texts_num": 2}
    assert captured.get("text_emb") is None


def test_optimum_reranker_qwen3_sequence_classification_uses_standard_tokenize(monkeypatch):
    mod = _load_text_reranker_module(monkeypatch)
    pipeline = _make_reranker(
        mod,
        model_type="qwen3",
        architectures=["Qwen3ForSequenceClassification"],
    )

    called = []
    monkeypatch.setattr(
        pipeline,
        "tokenize",
        lambda *a, **kw: called.append("std") or ({"input_ids": [MagicMock(numel=lambda: 3)] * 2}, 0.01),
    )
    monkeypatch.setattr(
        pipeline,
        "tokenize_qwen",
        lambda *a, **kw: called.append("qwen") or ({"input_ids": [MagicMock(numel=lambda: 3)] * 2}, 0.01),
    )
    monkeypatch.setattr(pipeline, "generate", lambda *_a, **_kw: ([(0, 0.8), (1, 0.2)], 0.1))

    pipeline.run("English query", iter_num=1, prompt_index=0, proc_id=0, bench_hook=None)
    assert called == ["std"]

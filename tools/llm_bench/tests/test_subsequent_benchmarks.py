# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

LLM_BENCH_ROOT = Path(__file__).resolve().parents[1]


def _load_task_module(monkeypatch, module_name: str, rel_path: str):
    """Load a task module with lightweight stubs for optional heavy dependencies."""
    stub_names = [
        "numpy",
        "torch",
        "openvino",
        "PIL",
        "PIL.Image",
        "transformers",
        "transformers.image_utils",
        "llm_bench_utils",
        "llm_bench_utils.ov_utils",
        "llm_bench_utils.pt_utils",
        "llm_bench_utils.model_utils",
        "llm_bench_utils.metrics_print",
        "llm_bench_utils.output_file",
        "llm_bench_utils.gen_output_data",
        "llm_bench_utils.prompt_utils",
        "llm_bench_utils.metrics_collection_utils",
        "llm_bench_utils.hook_forward",
    ]
    for name in stub_names:
        mod = types.ModuleType(name)
        monkeypatch.setitem(sys.modules, name, mod)
        if "." in name:
            parent_name, attr_name = name.rsplit(".", 1)
            setattr(sys.modules[parent_name], attr_name, mod)

    sys.modules["PIL"].Image = sys.modules["PIL.Image"]
    sys.modules["torch"].Tensor = object
    sys.modules["transformers"].set_seed = MagicMock()
    sys.modules["transformers.image_utils"].load_image = MagicMock()
    sys.modules["llm_bench_utils.ov_utils"].get_genai_chunk_streamer = MagicMock()
    sys.modules["llm_bench_utils.ov_utils"].OptimumChunkStreamer = MagicMock()
    sys.modules["llm_bench_utils.metrics_collection_utils"].get_sd_metrics = MagicMock()
    sys.modules["llm_bench_utils.hook_forward"].StableDiffusionHook = MagicMock()
    sys.modules["llm_bench_utils.prompt_utils"].BenchPrompter = MagicMock()

    metrics_print = sys.modules["llm_bench_utils.metrics_print"]
    metrics_print.MAX_INPUT_TXT_IN_LOG = 100
    metrics_print.print_unicode = MagicMock()
    metrics_print.print_average = MagicMock()

    model_utils = sys.modules["llm_bench_utils.model_utils"]
    model_utils.get_model_precision = MagicMock(return_value="FP16")
    model_utils.init_timestamp = lambda num_iters, items, prompt_idx_list: {
        num: {p_idx: {} for p_idx in prompt_idx_list} for num in range(num_iters + 1)
    }

    spec = importlib.util.spec_from_file_location(module_name, LLM_BENCH_ROOT / rel_path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, module)
    spec.loader.exec_module(module)
    return module


def _make_prompter(items, indices, subsequent):
    """Build a lightweight BenchPrompter stand-in with iter_schedule."""

    class _FakePrompt(dict):
        def introduce_in_stdout(self, num, prefix):
            return None

        def stamp_repr(self, iter_data_list, before):
            return None

    class _FakePrompter:
        def __init__(self, _args):
            self.active_indices = indices
            self.active_items = [_FakePrompt(item) for item in items]

        def get_prefix(self, num, p_idx):
            return f"[warm-up][P{p_idx}]" if num == 0 else f"[{num}][P{p_idx}]"

        def iter_schedule(self, num_iters):
            if not subsequent:
                for num in range(num_iters + 1):
                    for p_idx, prompt in zip(self.active_indices, self.active_items):
                        yield num, p_idx, prompt
            else:
                for p_idx, prompt in zip(self.active_indices, self.active_items):
                    for num in range(num_iters + 1):
                        yield num, p_idx, prompt

    return _FakePrompter


@pytest.mark.parametrize("subsequent", [False, True])
@pytest.mark.parametrize("use_genai,with_hook", [(False, False), (True, False), (True, True)])
def test_run_text_generation_benchmark_passes_all_args(monkeypatch, subsequent, use_genai, with_hook):
    text_gen = _load_task_module(monkeypatch, "task.text_generation", "task/text_generation.py")

    hook = MagicMock() if with_hook else None
    sys.modules["llm_bench_utils.ov_utils"].create_text_gen_model = MagicMock(
        return_value=(MagicMock(), MagicMock(), 0.1, hook, use_genai)
    )
    monkeypatch.setattr(
        text_gen,
        "BenchPrompter",
        _make_prompter([{"prompt": "p0"}, {"prompt": "p2"}], [0, 2], subsequent),
    )

    calls = []

    def fake_runner(
        input_text,
        num,
        model,
        tokenizer,
        args,
        iter_data_list,
        md5_list,
        prompt_index,
        bench_hook_or_streamer,
        tokens_len,
        streaming,
        model_precision,
        proc_id,
        mem_consumption,
        prefix,
    ):
        calls.append((input_text, num, prompt_index, tokens_len, streaming, prefix))

    target_name = (
        "run_text_generation"
        if not use_genai
        else ("run_text_generation_genai_with_stream" if with_hook else "run_text_generation_genai")
    )
    monkeypatch.setattr(text_gen, target_name, fake_runner)

    args = {
        "prompt_index": [0, 2],
        "num_beams": 1,
        "subsequent": subsequent,
        "batch_size": 1,
    }
    mem_consumption = MagicMock()

    text_gen.run_text_generation_benchmark(
        Path("model"),
        "ov",
        "CPU",
        tokens_len=4,
        streaming=True,
        args=args,
        num_iters=1,
        mem_consumption=mem_consumption,
    )

    assert len(calls) == 4
    for call in calls:
        assert call[3] == 4
        assert call[4] is True


@pytest.mark.parametrize("subsequent", [False, True])
def test_run_image_generation_benchmark_genai_passes_callback_and_prompt_idx(monkeypatch, subsequent):
    image_gen = _load_task_module(monkeypatch, "task.image_generation", "task/image_generation.py")

    callback = MagicMock()
    sys.modules["llm_bench_utils.ov_utils"].create_image_gen_model = MagicMock(
        return_value=(MagicMock(), 0.1, True, callback)
    )
    monkeypatch.setattr(
        image_gen,
        "BenchPrompter",
        _make_prompter([{"prompt": "a"}, {"prompt": "b"}], [1, 3], subsequent),
    )

    seen_callbacks = []
    monkeypatch.setattr(
        image_gen,
        "run_image_generation_genai",
        lambda image_param, num, image_id, pipe, args, iter_data_list, proc_id, mem_consumption, cb=None: (
            seen_callbacks.append((num, image_id, cb))
        ),
    )

    args = {
        "num_steps": 4,
        "batch_size": 1,
        "subsequent": subsequent,
        "static_reshape": False,
    }
    mem_consumption = MagicMock()

    image_gen.run_image_generation_benchmark(
        Path("model"),
        "ov",
        "CPU",
        args=args,
        num_iters=1,
        mem_consumption=mem_consumption,
    )

    assert len(seen_callbacks) == 4
    assert all(cb is callback for _, _, cb in seen_callbacks)

    marker_calls = [
        call.args[0] for call in mem_consumption.update_marker.call_args_list if call.args[0].startswith("step-")
    ]
    expected_markers = (
        ["step-0-1", "step-0-3", "step-1-1", "step-1-3"]
        if not subsequent
        else ["step-0-1", "step-1-1", "step-0-3", "step-1-3"]
    )
    assert marker_calls == expected_markers

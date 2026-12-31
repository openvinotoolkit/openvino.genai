# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Every pipeline, on every export shape, with every decoding strategy of the continuous batching backend, with the
prompt given as text and as token IDs.

The expectation of a cell comes from what the strategy needs of the main model, not from the pipeline: the rows of
REQUIREMENTS are the rows of STRATEGY_REQUIREMENTS in src/cpp/src/continuous_batching/strategy_factory.hpp.
"""

import json
import os
import re
import shutil
import subprocess  # nosec B404
import sys
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import openvino as ov
import pytest
from huggingface_hub import snapshot_download
from openvino_genai import (
    ChatHistory,
    ContinuousBatchingPipeline,
    GenerationConfig,
    GenerationStatus,
    LLMPipeline,
    SchedulerConfig,
    Tokenizer,
    VLMPipeline,
    draft_model,
)

from test_speculative_decoding import PARITY_PROPERTIES, QWEN3, QWEN35
from test_vlm_pipeline import MODEL_QWEN35_MTP, _get_ov_model
from utils.atomic_download import AtomicDownloadManager
from utils.constants import get_ov_cache_converted_models_dir
from utils.hugging_face import download_and_convert_model, export_with_optimum_cli, sanitize_model_id
from utils.les_predictor import write_les_predictor
from utils.network import retry_request

TOKEN_IDS = "token_ids"
EMBEDDINGS = "embeddings"

RUNS = None
# strategy: (the error for a main model that takes token IDs, the error for one that takes embeddings)
REQUIREMENTS = {
    "plain": (RUNS, RUNS),
    "prompt_lookup": (RUNS, RUNS),
    "standalone_draft": (RUNS, "Speculative decoding is not supported for models with embeddings"),
    "mtp": (RUNS, RUNS),
    "dflash": (RUNS, RUNS),
    "eagle3": (RUNS, RUNS),
}

PIPELINES = {"cb": (TOKEN_IDS, EMBEDDINGS), "llm": (TOKEN_IDS, EMBEDDINGS), "vlm": (EMBEDDINGS,)}

TEXT = "text"
TOKEN_IDS_PROMPT = "token_id_prompt"
PROMPT_INPUTS = {"cb": (TEXT, TOKEN_IDS_PROMPT), "llm": (TEXT, TOKEN_IDS_PROMPT), "vlm": (TEXT,)}
TEXT_AS_ENCODED = "text_as_encoded"

PROMPT = "Why is the Sun yellow?"

_TOKENIZER_AND_CONFIG_FILES = (
    "openvino_tokenizer.xml",
    "openvino_tokenizer.bin",
    "openvino_detokenizer.xml",
    "openvino_detokenizer.bin",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",
)


def _copy_existing(src_dir: Path, dst_dir: Path, filenames: Iterable[str]) -> None:
    for filename in filenames:
        src_file = src_dir / filename
        if src_file.exists():
            shutil.copy2(src_file, dst_dir / filename)


def _step_until_done(
    pipe: ContinuousBatchingPipeline, prompt, config: GenerationConfig, request_id: int = 0
) -> list[int]:
    handle = pipe.add_request(request_id, prompt, config)
    while pipe.has_non_finished_requests():
        pipe.step()
    assert handle.get_status() == GenerationStatus.FINISHED
    return [tok_id for out in handle.read_all() for tok_id in out.generated_ids]


def _text_export(model_id: str) -> Path:
    return download_and_convert_model(model_id).models_path


def _draft_export(model_id: str) -> Path:
    path = get_ov_cache_converted_models_dir() / sanitize_model_id(model_id)
    AtomicDownloadManager(path).execute(
        lambda temp_path: export_with_optimum_cli(
            retry_request(lambda: snapshot_download(model_id)),
            "text-generation-with-past",
            temp_path,
            trust_remote_code=True,
        )
    )
    return path


def _find_embedding_gather(model: ov.Model):
    input_ids_node = model.input("input_ids").get_node()
    for node in model.get_ordered_ops():
        if "Gather" not in node.get_type_name():
            continue
        pshape = node.get_output_partial_shape(0)
        if pshape.rank.is_static and pshape.rank.get_length() == 3 and pshape[2].is_static:
            idx_src = node.input_value(1).get_node()
            if idx_src == input_ids_node or (
                idx_src.get_input_size() > 0 and idx_src.input_value(0).get_node() == input_ids_node
            ):
                return node
    raise RuntimeError("Could not locate token embedding Gather node")


def _replace_input_ids_with_inputs_embeds(model: ov.Model) -> int:
    gather = _find_embedding_gather(model)
    hidden_size = int(gather.get_output_partial_shape(0)[2].get_length())
    elem_type = gather.get_output_element_type(0)
    input_ids_param = model.input("input_ids").get_node()

    inputs_embeds = ov.opset13.parameter([-1, -1, hidden_size], elem_type, name="inputs_embeds")
    inputs_embeds.output(0).set_names({"inputs_embeds"})

    for target_input in list(input_ids_param.output(0).get_target_inputs()):
        consumer = target_input.get_node()
        if consumer.get_type_name() == "ShapeOf":
            shape_3d = ov.opset13.shape_of(inputs_embeds, output_type=consumer.get_output_element_type(0))
            shape_2d = ov.opset13.slice(
                shape_3d,
                np.array([0], dtype=np.int64),
                np.array([2], dtype=np.int64),
                np.array([1], dtype=np.int64),
            )
            consumer.output(0).replace(shape_2d.output(0))

    gather.output(0).replace(inputs_embeds.output(0))
    param_idx = list(model.get_parameters()).index(input_ids_param)
    model.replace_parameter(param_idx, inputs_embeds)
    model.validate_nodes_and_infer_types()
    return hidden_size


def _vlm_eagle3_exports() -> tuple[Path, Path]:
    """Decomposes the cached Qwen3-layer10 + EAGLE3 IR pair into an embeddings-input VLM export and EAGLE3 draft."""
    text_main_dir = _text_export("optimum-intel-internal-testing/tiny-random-qwen3-layer10")
    text_draft_dir = _text_export("optimum-intel-internal-testing/tiny-random-qwen3-eagle3")

    vlm_main_dir = get_ov_cache_converted_models_dir() / "decomposed-tiny-random-qwen3-layer10-vlm"
    vlm_draft_dir = get_ov_cache_converted_models_dir() / "decomposed-tiny-random-qwen3-eagle3-vlm-draft"

    def _build_vlm_main(temp_dir: Path):
        core = ov.Core()
        src_xml = text_main_dir / "openvino_model.xml"

        emb_src = core.read_model(src_xml)
        emb_result = ov.opset13.result(_find_embedding_gather(emb_src).output(0))
        emb_result.output(0).set_names({"inputs_embeds"})
        emb_model = ov.Model([emb_result], [emb_src.input("input_ids").get_node()], "text_embeddings")
        ov.save_model(emb_model, temp_dir / "openvino_text_embeddings_model.xml", compress_to_fp16=False)

        lm_model = core.read_model(src_xml)
        hidden_size = _replace_input_ids_with_inputs_embeds(lm_model)
        ov.save_model(lm_model, temp_dir / "openvino_language_model.xml", compress_to_fp16=False)

        pixel_values = ov.opset13.parameter([-1, 3, 14, 14], ov.Type.f32, name="pixel_values")
        pixel_values.output(0).set_names({"pixel_values"})
        flat = ov.opset13.reshape(pixel_values, np.array([0, 1, 3 * 14 * 14], dtype=np.int64), special_zero=True)
        proj = ov.opset13.constant(np.full((3 * 14 * 14, hidden_size), 0.01, dtype=np.float32))
        vis_model = ov.Model(
            [ov.opset13.result(ov.opset13.matmul(flat, proj, False, False))], [pixel_values], "vision_embeddings"
        )
        ov.save_model(vis_model, temp_dir / "openvino_vision_embeddings_model.xml", compress_to_fp16=False)

        _copy_existing(text_main_dir, temp_dir, _TOKENIZER_AND_CONFIG_FILES)
        text_cfg = json.loads((text_main_dir / "config.json").read_text(encoding="utf-8"))
        vlm_cfg = {
            "model_type": "llava",
            "hidden_size": hidden_size,
            "num_hidden_layers": text_cfg["num_hidden_layers"],
            "bos_token_id": text_cfg.get("bos_token_id"),
            "eos_token_id": text_cfg.get("eos_token_id"),
            "text_config": text_cfg,
            "vision_config": {"patch_size": 14, "image_size": 14},
        }
        (temp_dir / "config.json").write_text(json.dumps(vlm_cfg, indent=2), encoding="utf-8")
        proc_cfg = {
            "patch_size": 14,
            "crop_size": {"height": 14, "width": 14},
            "size": {"shortest_edge": 14},
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
        }
        (temp_dir / "preprocessor_config.json").write_text(json.dumps(proc_cfg, indent=2), encoding="utf-8")

    def _build_vlm_draft(temp_dir: Path):
        draft_model_ir = ov.Core().read_model(text_draft_dir / "openvino_model.xml")
        _replace_input_ids_with_inputs_embeds(draft_model_ir)
        ov.save_model(draft_model_ir, temp_dir / "openvino_model.xml", compress_to_fp16=False)
        _copy_existing(text_draft_dir, temp_dir, ("config.json", "generation_config.json"))

    AtomicDownloadManager(vlm_main_dir).execute(_build_vlm_main)
    AtomicDownloadManager(vlm_draft_dir).execute(_build_vlm_draft)
    return vlm_main_dir, vlm_draft_dir


def _fused_mtp_token_export() -> Path:
    """Fuses the text embeddings model of tiny-random-qwen3.5-mtp into its language model to form a token-ID MTP export."""
    vlm_mtp_dir = Path(_get_ov_model(MODEL_QWEN35_MTP))
    fused_dir = get_ov_cache_converted_models_dir() / "fused-tiny-random-qwen3.5-mtp-token-ids-v2"

    def _build_fused(temp_dir: Path):
        core = ov.Core()
        emb_model = core.read_model(vlm_mtp_dir / "openvino_text_embeddings_model.xml")
        weight_data = next(
            (
                np.array(node.input_value(0).get_node().get_data(), copy=True)
                for node in emb_model.get_ordered_ops()
                if "Gather" in node.get_type_name()
            ),
            None,
        )
        if weight_data is None:
            raise RuntimeError("Could not locate embedding table Constant in openvino_text_embeddings_model.xml")

        lm_model = core.read_model(vlm_mtp_dir / "openvino_language_model.xml")
        inputs_embeds_param = lm_model.input("inputs_embeds").get_node()

        input_ids = ov.opset13.parameter([-1, -1], ov.Type.i64, name="input_ids")
        input_ids.output(0).set_names({"input_ids"})
        embed_const = ov.opset13.constant(weight_data, name="model.embed_tokens.weight")
        embed_const.set_friendly_name("model.embed_tokens.weight")
        gather = ov.opset13.gather(
            embed_const,
            ov.opset13.convert(input_ids, ov.Type.i32),
            ov.opset13.constant(0, dtype=np.int32),
        )
        if gather.get_output_element_type(0) != inputs_embeds_param.get_output_element_type(0):
            gather = ov.opset13.convert(gather, inputs_embeds_param.get_output_element_type(0))

        inputs_embeds_param.output(0).replace(gather.output(0))
        ordered_params = [input_ids] + [p for p in lm_model.get_parameters() if p != inputs_embeds_param]
        fused_lm = ov.Model(lm_model.get_results(), lm_model.get_sinks(), ordered_params, lm_model.get_friendly_name())
        for key, value in lm_model.get_rt_info().items():
            fused_lm.set_rt_info(value, key)
        fused_lm.validate_nodes_and_infer_types()
        ov.save_model(fused_lm, temp_dir / "openvino_model.xml", compress_to_fp16=False)
        _copy_existing(
            vlm_mtp_dir,
            temp_dir,
            (*_TOKENIZER_AND_CONFIG_FILES, "config.json", "openvino_mtp_model.xml", "openvino_mtp_model.bin"),
        )

    AtomicDownloadManager(fused_dir).execute(_build_fused)
    return fused_dir


def _models(input_mode: str, strategy: str) -> tuple[Path, Path | None]:
    """The main model of the input mode, and the draft that selects the strategy."""
    if strategy == "mtp":
        mtp_dir = Path(_get_ov_model(MODEL_QWEN35_MTP)) if input_mode == EMBEDDINGS else _fused_mtp_token_export()
        return mtp_dir, mtp_dir
    if strategy == "eagle3":
        if input_mode == EMBEDDINGS:
            return _vlm_eagle3_exports()
        return (
            _text_export("optimum-intel-internal-testing/tiny-random-qwen3-layer10"),
            _text_export("optimum-intel-internal-testing/tiny-random-qwen3-eagle3"),
        )
    main = Path(_get_ov_model(QWEN35)) if input_mode == EMBEDDINGS else _text_export(QWEN3)
    if strategy == "dflash":
        suffix = "qwen3.5-dflash" if input_mode == EMBEDDINGS else "qwen3-dflash"
        return main, _draft_export(f"optimum-intel-internal-testing/tiny-random-{suffix}")
    if strategy == "standalone_draft":
        return main, _text_export(QWEN3)
    return main, None


def _generation_config(strategy: str, apply_chat_template: bool) -> GenerationConfig:
    config = GenerationConfig(
        do_sample=False, max_new_tokens=20, ignore_eos=True, apply_chat_template=apply_chat_template
    )
    if strategy == "prompt_lookup":
        config.num_assistant_tokens = 3
        config.max_ngram_size = 3
    elif strategy == "eagle3":
        config.num_assistant_tokens = 6
        config.branching_factor = 2
        config.tree_depth = 3
    elif strategy != "plain":
        config.num_assistant_tokens = 3
    return config


def _create(pipeline: str, main: Path, strategy: str, draft: Path | None, extra_props: dict | None = None):
    properties = {**PARITY_PROPERTIES, **(extra_props or {})}
    if strategy == "prompt_lookup":
        properties["prompt_lookup"] = True
    elif draft is not None:
        properties["draft_model"] = draft_model(draft, "CPU", **PARITY_PROPERTIES)
    if pipeline == "cb":
        return ContinuousBatchingPipeline(main, SchedulerConfig(), "CPU", properties)
    if pipeline == "llm":
        return LLMPipeline(main, "CPU", scheduler_config=SchedulerConfig(), **properties)
    return VLMPipeline(main, "CPU", scheduler_config=SchedulerConfig(), **properties)


def _generate(pipeline: str, pipe, strategy: str, prompt_input: str):
    """Returns the generated text and the extended perf metrics."""
    config = _generation_config(strategy, apply_chat_template=prompt_input == TEXT)
    if prompt_input != TOKEN_IDS_PROMPT:
        if pipeline == "vlm":
            result = pipe.generate(PROMPT, generation_config=config)
            return result.texts[0], result.extended_perf_metrics
        if pipeline == "llm":
            result = pipe.generate([PROMPT], config)
            return result.texts[0], result.extended_perf_metrics
        result = pipe.generate([PROMPT], [config])[0]
        return result.m_generation_ids[0], result.extended_perf_metrics
    tokenizer = pipe.get_tokenizer()
    input_ids = tokenizer.encode(PROMPT).input_ids
    if pipeline == "llm":
        result = pipe.generate(input_ids, config)
        return tokenizer.decode(result.tokens[0]), result.extended_perf_metrics
    result = pipe.generate([input_ids], [config])[0]
    return tokenizer.decode(result.m_generation_ids[0]), result.extended_perf_metrics


def _error(input_mode: str, strategy: str) -> str | None:
    return REQUIREMENTS[strategy][input_mode == EMBEDDINGS]


CELLS = [
    pytest.param(pipeline, input_mode, strategy, prompt_input, id=f"{pipeline}-{input_mode}-{strategy}-{prompt_input}")
    for pipeline, input_modes in PIPELINES.items()
    for input_mode in input_modes
    for strategy in REQUIREMENTS
    for prompt_input in PROMPT_INPUTS[pipeline]
    if prompt_input == TEXT or _error(input_mode, strategy) is RUNS
]


@pytest.mark.parametrize("pipeline,input_mode,strategy,prompt_input", CELLS)
def test_pipeline_follows_strategy_requirements(pipeline, input_mode, strategy, prompt_input):
    main, draft = _models(input_mode, strategy)
    error = _error(input_mode, strategy)
    if error is not RUNS:
        with pytest.raises(RuntimeError, match=error):
            _generate(pipeline, _create(pipeline, main, strategy, draft), strategy, prompt_input)
        return

    text, metrics = _generate(pipeline, _create(pipeline, main, strategy, draft), strategy, prompt_input)
    expected, _ = _generate(
        pipeline, _create(pipeline, main, "plain", None), "plain", TEXT if prompt_input == TEXT else TEXT_AS_ENCODED
    )
    assert len(text) > 0
    assert text == expected
    if draft is not None:
        assert metrics.get_num_draft_tokens() > 0


def test_draft_marked_for_two_methods_is_rejected():
    main, draft = _models(TOKEN_IDS, "dflash")
    marked_twice = draft_model(draft, "CPU", mtp_mode=True, **PARITY_PROPERTIES)
    with pytest.raises(RuntimeError, match="more than one speculative decoding method: mtp_mode dflash_mode"):
        ContinuousBatchingPipeline(main, SchedulerConfig(), "CPU", {"draft_model": marked_twice})


def _models_map(model_dir: Path) -> dict:
    return {
        xml_path.stem.removeprefix("openvino_").removesuffix("_model"): (
            xml_path.read_text(encoding="utf-8"),
            ov.Tensor(np.fromfile(xml_path.with_suffix(".bin"), dtype=np.uint8)),
        )
        for xml_path in sorted(model_dir.glob("openvino_*_model.xml"))
        if "tokenizer" not in xml_path.name and xml_path.with_suffix(".bin").exists()
    }


def _run_constructor_batch(constructor: str, main: Path, prompts: list[str], strategy: str) -> list[str]:
    cfg = _generation_config(strategy, apply_chat_template=True)
    extra = {"prompt_lookup": True} if strategy == "prompt_lookup" else {}
    if constructor == "cb_directory_and_tokenizer":
        pipe = ContinuousBatchingPipeline(main, Tokenizer(main), SchedulerConfig(), "CPU", **extra, **PARITY_PROPERTIES)
        return [res.m_generation_ids[0] for res in pipe.generate(prompts, [cfg] * len(prompts))]
    if constructor == "vlm_models_map":
        pipe = VLMPipeline(
            _models_map(main),
            Tokenizer(main),
            main,
            "CPU",
            scheduler_config=SchedulerConfig(),
            **extra,
            **PARITY_PROPERTIES,
        )
        return [pipe.generate(prompt, generation_config=cfg).texts[0] for prompt in prompts]
    return _create("llm", main, strategy, None).generate(prompts, cfg).texts


@pytest.mark.parametrize("constructor", ["cb_directory_and_tokenizer", "vlm_models_map", "llm_batch"])
def test_prompt_lookup_on_vlm_export_through_the_other_constructors(constructor):
    main, _ = _models(EMBEDDINGS, "prompt_lookup")
    prompts = [
        "Explain in detail why the Sun appears yellow from Earth during the day, yellow during the day.",
        "Hi?",
    ]
    generated = _run_constructor_batch(constructor, main, prompts, "prompt_lookup")
    expected = _run_constructor_batch(constructor, main, prompts, "plain")
    assert all(len(text) > 0 for text in expected)
    assert generated == expected


def test_prompt_lookup_drafts_and_accepts_ngram_candidates_on_vlm_export():
    main, _ = _models(EMBEDDINGS, "prompt_lookup")
    pl_pipe = _create("cb", main, "prompt_lookup", None)
    plain_pipe = _create("cb", main, "plain", None)

    prompt = "one two three four five one two three four five"
    base_kwargs = dict(
        do_sample=False, max_new_tokens=16, ignore_eos=True, repetition_penalty=0.01, apply_chat_template=False
    )
    pl_res = pl_pipe.generate([prompt], [GenerationConfig(**base_kwargs, num_assistant_tokens=4, max_ngram_size=3)])[0]
    plain_res = plain_pipe.generate([prompt], [GenerationConfig(**base_kwargs)])[0]
    assert pl_res.m_generation_ids[0] == plain_res.m_generation_ids[0]
    assert len(pl_res.perf_metrics.raw_metrics.m_batch_sizes) < len(plain_res.perf_metrics.raw_metrics.m_batch_sizes)


def _parse_cpp_strategy_requirements(header_path: Path) -> dict[str, tuple[str | None, str | None]]:
    text = header_path.read_text(encoding="utf-8")
    table_match = re.search(
        r"constexpr\s+StrategyRequirements\s+STRATEGY_REQUIREMENTS\[\]\s*=\s*\{(.*?)\};",
        text,
        flags=re.DOTALL,
    )
    assert table_match is not None, f"Could not find STRATEGY_REQUIREMENTS in {header_path}"
    body = re.sub(r'"\s+"', "", re.sub(r"//[^\n]*", "", table_match.group(1)))

    def _unquote(val: str) -> str | None:
        return None if val == "nullptr" else val[1:-1]

    parsed: dict[str, tuple[str | None, str | None]] = {}
    for entry_match in re.finditer(r"\{([^{}]+)\}", body):
        fields = [f.strip() for f in re.findall(r'"(?:[^"\\]|\\.)*"|[^,\s][^,]*', entry_match.group(1))]
        assert len(fields) == 8, f"Unexpected STRATEGY_REQUIREMENTS row field count ({len(fields)}): {fields}"
        key = _unquote(fields[1])
        assert key is not None
        parsed[key] = (_unquote(fields[5]), _unquote(fields[6]))
    return parsed


def test_strategy_requirements_table_matches_cpp_header():
    header_path = Path(__file__).resolve().parents[3] / "src/cpp/src/continuous_batching/strategy_factory.hpp"
    if not header_path.exists():
        pytest.skip("C++ source tree is not present alongside python_tests")
    assert _parse_cpp_strategy_requirements(header_path) == REQUIREMENTS


@pytest.mark.parametrize("scope", ["global", "device", "language_model"])
def test_cb_properties_are_extracted_before_vlm_submodels_and_reach_main_pipeline(tmp_path, scope):
    main, _ = _models(EMBEDDINGS, "plain")
    predictor = write_les_predictor(tmp_path / "les_predictor.safetensors")
    options = {"sampler_num_threads": 2, "les_predictor": str(predictor)}
    extra = options
    if scope == "device":
        extra = {"DEVICE_PROPERTIES": {"CPU": options}}
    elif scope == "language_model":
        extra = {
            "DEVICE_PROPERTIES": {"CPU": {"les_predictor": str(tmp_path / "must-not-be-read.safetensors")}},
            "MODEL_PROPERTIES": {"language_model": options},
        }

    outputs = [
        _generate(kind, _create(kind, main, "plain", None, extra), "plain", TEXT)[0] for kind in ("cb", "llm", "vlm")
    ]
    assert len(outputs[0]) > 0
    assert outputs[0] == outputs[1] == outputs[2]

    # Retain the pathlib.Path overload for the global case.
    predictor_arg = f"les_predictor=Path({str(predictor)!r})" if scope == "global" else f"**{extra!r}"
    # CPU reports an unsupported predictor only if it reaches language-model compilation.
    for pipeline, backend in (("LLMPipeline", "PA"), ("VLMPipeline", "SDPA")):
        code = (
            "from pathlib import Path; "
            f"from openvino_genai import {pipeline}; "
            f"{pipeline}(Path({str(main)!r}), 'CPU', ATTENTION_BACKEND={backend!r}, {predictor_arg})"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "OPENVINO_LOG_LEVEL": "1"},
            capture_output=True,
            text=True,
            check=True,
        )
        assert "[WARNING] LES predictor: device CPU does not support" in (proc.stdout + proc.stderr), pipeline


def test_directory_draft_resolves_sampler_overrides_after_inheriting_device():
    main, draft = _models(TOKEN_IDS, "standalone_draft")
    inherited = draft_model(
        draft,
        "",
        DEVICE_PROPERTIES={"CPU": {"sampler_num_threads": 0}},
        MODEL_PROPERTIES={"language_model": {"sampler_num_threads": 2}},
    )
    pipe = LLMPipeline(main, "CPU", scheduler_config=SchedulerConfig(), draft_model=inherited)
    result = pipe.generate([PROMPT], _generation_config("standalone_draft", apply_chat_template=True))
    assert result.extended_perf_metrics.get_num_draft_tokens() > 0


def test_zero_sampler_threads_rejected_before_generation():
    main, _ = _models(TOKEN_IDS, "plain")
    with pytest.raises(RuntimeError, match="sampler_num_threads must be greater than zero"):
        LLMPipeline(main, "CPU", ATTENTION_BACKEND="PA", sampler_num_threads=0)
    with pytest.raises(RuntimeError, match="sampler_num_threads must be greater than zero"):
        draft_model(main, "CPU", sampler_num_threads=0)


def test_embeddings_batch_rejects_mixed_representations_before_admission():
    main, _ = _models(EMBEDDINGS, "plain")
    pipe = _create("cb", main, "plain", None)
    ids = pipe.get_tokenizer().encode(PROMPT).input_ids
    embeddings = ov.Tensor(np.zeros((1, 3, 8), dtype=np.float32))
    cfg = _generation_config("plain", apply_chat_template=False)
    for batch in ([ids, embeddings], [embeddings, ids]):
        with pytest.raises(RuntimeError, match="Cannot mix token IDs and embeddings"):
            pipe.generate(batch, [cfg, cfg])
        assert not pipe.has_non_finished_requests()
    assert len(pipe.generate([ids], [cfg])[0].m_generation_ids[0]) == cfg.max_new_tokens


def test_embeddings_prompt_penalties_are_independent_of_echo_and_input_form():
    main, _ = _models(EMBEDDINGS, "plain")
    pipe = _create("cb", main, "plain", None)
    prompt = "Why is the Sun yellow?"
    history = ChatHistory([{"role": "user", "content": prompt}])
    # Favor prompt tokens so that omitting them from the penalty changes the greedy result.
    cfg = GenerationConfig(
        do_sample=False, max_new_tokens=1, ignore_eos=True, apply_chat_template=True, repetition_penalty=0.01
    )
    expected = pipe.generate([prompt], [cfg])[0].m_generation_ids[0]
    assert pipe.generate([history], [cfg])[0].m_generation_ids[0] == expected
    assert pipe.get_tokenizer().decode(_step_until_done(pipe, prompt, cfg)) == expected
    cfg.echo = True
    assert pipe.generate([history], [cfg])[0].m_generation_ids[0].endswith(expected)


def test_dflash_cached_chat_batch_with_target_only_request():
    main, draft = _models(EMBEDDINGS, "dflash")
    scheduler = SchedulerConfig()
    scheduler.enable_prefix_caching = True
    pipe = ContinuousBatchingPipeline(
        main, scheduler, "CPU", {**PARITY_PROPERTIES, "draft_model": draft_model(draft, "CPU", **PARITY_PROPERTIES)}
    )
    prompts = (PROMPT, "What is the capital of France?")
    histories = [ChatHistory([{"role": "user", "content": text}]) for text in prompts]
    configs = [
        GenerationConfig(
            do_sample=False, max_new_tokens=4, ignore_eos=True, apply_chat_template=True, num_assistant_tokens=n
        )
        for n in (2, 0)
    ]
    results = pipe.generate(histories, configs)
    assert len(results) == 2
    assert all(result.m_status == GenerationStatus.FINISHED for result in results)


def test_embeddings_batch_prompt_ids_alignment_repetition_penalty_and_echo():
    main, _ = _models(EMBEDDINGS, "plain")
    pipe = _create("cb", main, "plain", None)
    tok = pipe.get_tokenizer()

    prompts = ["Alpha beta gamma delta epsilon zeta", "Omega?"]
    rep_cfg = GenerationConfig(
        do_sample=False, max_new_tokens=12, ignore_eos=True, repetition_penalty=2.0, apply_chat_template=True
    )
    assert [res.m_generation_ids[0] for res in pipe.generate(prompts, [rep_cfg, rep_cfg])] == [
        pipe.generate([p], [rep_cfg])[0].m_generation_ids[0] for p in prompts
    ]

    for apply_chat_template in (False, True):
        echo_cfg = GenerationConfig(
            do_sample=False,
            max_new_tokens=6,
            ignore_eos=True,
            echo=True,
            logprobs=1,
            apply_chat_template=apply_chat_template,
        )
        batch_echo = [res.m_generation_ids[0] for res in pipe.generate(prompts, [echo_cfg, echo_cfg])]
        single_echo = [pipe.generate([p], [echo_cfg])[0].m_generation_ids[0] for p in prompts]
        assert batch_echo == single_echo
        expected_prefix = (
            tok.decode(
                tok.encode(
                    tok.apply_chat_template([{"role": "user", "content": prompts[1]}], add_generation_prompt=True),
                    add_special_tokens=False,
                ).input_ids.data[0]
            )
            if apply_chat_template
            else prompts[1]
        )
        assert batch_echo[1].startswith(expected_prefix)


def test_token_id_shapes_dtypes_chat_isolation_and_dflash_prefix_caching():
    main, dflash_draft = _models(EMBEDDINGS, "dflash")
    tok = Tokenizer(main)
    base_ids_2d_i64 = tok.encode(PROMPT).input_ids
    raw_np = np.array(base_ids_2d_i64.data, copy=True)

    cfg = _generation_config("plain", apply_chat_template=False)
    cb_pipe = _create("cb", main, "plain", None)
    llm_pipe = _create("llm", main, "plain", None)

    ref_tokens = list(cb_pipe.generate([base_ids_2d_i64], [cfg])[0].m_generation_ids[0])
    for shape, dtype in (((-1,), np.int64), (raw_np.shape, np.int32), ((-1,), np.int32)):
        variant = ov.Tensor(raw_np.reshape(shape).astype(dtype))
        assert list(cb_pipe.generate([variant], [cfg])[0].m_generation_ids[0]) == ref_tokens
        assert list(llm_pipe.generate(variant, cfg).tokens[0]) == ref_tokens

    batch_res = llm_pipe.generate(ov.Tensor(np.vstack([raw_np, raw_np]).astype(np.int64)), cfg)
    assert [list(tokens) for tokens in batch_res.tokens] == [ref_tokens, ref_tokens]

    history = ChatHistory([{"role": "user", "content": "Hello!"}])
    llm_pipe.generate(history, _generation_config("plain", apply_chat_template=True))
    assert list(llm_pipe.generate(base_ids_2d_i64, cfg).tokens[0]) == ref_tokens

    pc_sched = SchedulerConfig()
    pc_sched.enable_prefix_caching = True
    dflash_cb = ContinuousBatchingPipeline(
        main,
        pc_sched,
        "CPU",
        {**PARITY_PROPERTIES, "draft_model": draft_model(dflash_draft, "CPU", **PARITY_PROPERTIES)},
    )
    ids_1d_i64 = ov.Tensor(raw_np.reshape(-1).astype(np.int64))
    streamed = _step_until_done(
        dflash_cb,
        ids_1d_i64,
        GenerationConfig(do_sample=False, max_new_tokens=8, ignore_eos=True, apply_chat_template=False),
    )
    assert streamed == ref_tokens[:8]


def test_eagle3_in_memory_main_model_and_explicit_hidden_layers():
    main_dir, draft_dir = _models(TOKEN_IDS, "eagle3")
    xml_str = (main_dir / "openvino_model.xml").read_text(encoding="utf-8")
    weights = ov.Tensor(np.fromfile(main_dir / "openvino_model.bin", dtype=np.uint8))
    tok = Tokenizer(main_dir)

    with pytest.raises(RuntimeError, match="needs the directory of the main model"):
        LLMPipeline(
            xml_str,
            weights,
            tok,
            "CPU",
            draft_model=draft_model(draft_dir, "CPU", **PARITY_PROPERTIES),
            scheduler_config=SchedulerConfig(),
            **PARITY_PROPERTIES,
        )

    eagle_pipe = LLMPipeline(
        xml_str,
        weights,
        tok,
        "CPU",
        draft_model=draft_model(draft_dir, "CPU", hidden_layers_list=[2, 5, 7], **PARITY_PROPERTIES),
        scheduler_config=SchedulerConfig(),
        **PARITY_PROPERTIES,
    )
    plain_pipe = LLMPipeline(xml_str, weights, tok, "CPU", scheduler_config=SchedulerConfig(), **PARITY_PROPERTIES)
    eagle_res = eagle_pipe.generate([PROMPT], _generation_config("eagle3", apply_chat_template=True))
    plain_res = plain_pipe.generate([PROMPT], _generation_config("plain", apply_chat_template=True))
    assert eagle_res.texts == plain_res.texts
    assert eagle_res.extended_perf_metrics.get_num_draft_tokens() > 0


def test_internal_result_unifies_cb_status_and_metrics_across_exports():
    token_dir, _ = _models(TOKEN_IDS, "plain")
    vlm_dir, _ = _models(EMBEDDINGS, "plain")
    cfg = _generation_config("plain", apply_chat_template=True)
    raw_cfg = _generation_config("plain", apply_chat_template=False)

    cb_vlm = _create("cb", vlm_dir, "plain", None)
    text_res = cb_vlm.generate([PROMPT], [cfg])
    assert text_res[0].m_status == GenerationStatus.FINISHED
    assert text_res[0].perf_metrics.get_generate_duration().mean > 0
    assert text_res[0].perf_metrics.get_detokenization_duration().mean >= 0

    hist_res = cb_vlm.generate([ChatHistory([{"role": "user", "content": PROMPT}])], [cfg])
    assert hist_res[0].m_status == GenerationStatus.FINISHED
    assert hist_res[0].m_generation_ids == text_res[0].m_generation_ids
    assert hist_res[0].perf_metrics.get_generate_duration().mean > 0

    tok_ids = Tokenizer(vlm_dir).encode(PROMPT, add_special_tokens=True).input_ids
    ids_res = cb_vlm.generate([tok_ids], [raw_cfg])
    assert len(ids_res[0].m_generation_ids) == 1 and len(ids_res[0].m_generation_ids[0]) > 0
    assert ids_res[0].perf_metrics.get_generate_duration().mean > 0

    tiny_sched = SchedulerConfig()
    tiny_sched.dynamic_split_fuse = False
    tiny_sched.max_num_batched_tokens = 256
    tiny_sched.num_kv_blocks = 1
    long_prompt = " ".join(["OpenVINO"] * 80)
    long_ids = Tokenizer(vlm_dir).encode(long_prompt, add_special_tokens=True).input_ids
    long_tok_ids = Tokenizer(token_dir).encode(long_prompt, add_special_tokens=True).input_ids

    cb_tok_tiny = ContinuousBatchingPipeline(token_dir, tiny_sched, "CPU", PARITY_PROPERTIES)
    cb_vlm_tiny = ContinuousBatchingPipeline(vlm_dir, tiny_sched, "CPU", PARITY_PROPERTIES)
    for pipe, req_inputs in (
        (cb_tok_tiny, [long_prompt]),
        (cb_vlm_tiny, [long_prompt]),
        (cb_vlm_tiny, [ChatHistory([{"role": "user", "content": long_prompt}])]),
    ):
        res = pipe.generate(req_inputs, [cfg])[0]
        assert res.m_status == GenerationStatus.IGNORED
        assert res.m_generation_ids == [""]

    for pipe, req_ids in ((cb_tok_tiny, [long_tok_ids]), (cb_vlm_tiny, [long_ids])):
        assert pipe.generate(req_ids, [raw_cfg])[0].m_generation_ids == [[]]

    # An ignored history must not consume the next request's limited cache budget.
    short_cfg = GenerationConfig(do_sample=False, max_new_tokens=2, ignore_eos=True, apply_chat_template=True)
    short_history = ChatHistory([{"role": "user", "content": "Hi"}])
    assert cb_vlm_tiny.generate([short_history], [short_cfg])[0].m_status == GenerationStatus.FINISHED

    llm_vlm_tiny = LLMPipeline(vlm_dir, "CPU", scheduler_config=tiny_sched, **PARITY_PROPERTIES)
    vlm_tiny = VLMPipeline(vlm_dir, "CPU", scheduler_config=tiny_sched, **PARITY_PROPERTIES)
    for call in (
        lambda: llm_vlm_tiny.generate([long_prompt], cfg),
        lambda: llm_vlm_tiny.generate(long_ids, raw_cfg),
        lambda: vlm_tiny.generate(long_prompt, generation_config=cfg),
    ):
        with pytest.raises(RuntimeError, match="was dropped by the scheduler"):
            call()


def test_vlm_eagle3_through_models_map_and_multimodal_prompt():
    """Exercises EAGLE3 on VLMPipeline's ModelsMap constructor across text and multimodal image prompts."""
    main_dir, draft_dir = _models(EMBEDDINGS, "eagle3")
    eagle_cfg = _generation_config("eagle3", apply_chat_template=False)
    plain_cfg = _generation_config("plain", apply_chat_template=False)

    models_map = _models_map(main_dir)
    common_kwargs = dict(scheduler_config=SchedulerConfig(), **PARITY_PROPERTIES)
    vlm_eagle_map = VLMPipeline(
        models_map,
        Tokenizer(main_dir),
        main_dir,
        "CPU",
        draft_model=draft_model(draft_dir, "CPU", hidden_layers_list=[2, 5, 7], **PARITY_PROPERTIES),
        **common_kwargs,
    )
    vlm_plain_map = VLMPipeline(models_map, Tokenizer(main_dir), main_dir, "CPU", **common_kwargs)

    image = ov.Tensor(np.full((1, 14, 14, 3), 128, dtype=np.uint8))
    for prompt, media_kwargs in ((PROMPT, {}), ("Describe this scene", {"images": [image]})):
        eagle_res = vlm_eagle_map.generate(prompt, **media_kwargs, generation_config=eagle_cfg)
        plain_res = vlm_plain_map.generate(prompt, **media_kwargs, generation_config=plain_cfg)
        assert eagle_res.texts == plain_res.texts
        assert eagle_res.extended_perf_metrics.get_num_draft_tokens() > 0


@pytest.mark.parametrize(
    "device,kwargs", [("CPU", {"ATTENTION_BACKEND": "SDPA"}), ("NPU", {})], ids=["cpu-sdpa", "npu"]
)
def test_llm_pipeline_on_vlm_export_rejects_stateful_backends(device, kwargs):
    main_dir, _ = _models(EMBEDDINGS, "plain")
    with pytest.raises(RuntimeError, match="requires the PagedAttention \\('PA'\\) continuous-batching backend"):
        LLMPipeline(main_dir, device, **kwargs)


def _hybrid_prefix_cache_sched(enable_prefix_caching: bool) -> SchedulerConfig:
    sched = SchedulerConfig()
    sched.cache_size = 1
    sched.cache_interval_multiplier = 1
    sched.max_num_seqs = 1
    sched.num_linear_attention_blocks = 32
    sched.enable_prefix_caching = enable_prefix_caching
    return sched


def test_mtp_token_frontend_parity_with_vlm_and_prefix_caching():
    """Verifies cross-frontend parity and hybrid prefix caching for MTP on a fused token-ID export."""
    fused_dir, _ = _models(TOKEN_IDS, "mtp")
    vlm_dir, _ = _models(EMBEDDINGS, "mtp")
    cfg = _generation_config("mtp", apply_chat_template=True)

    token_res = _create("llm", fused_dir, "mtp", fused_dir).generate([PROMPT], cfg)
    vlm_res = _create("vlm", vlm_dir, "mtp", vlm_dir).generate(PROMPT, generation_config=cfg)
    assert token_res.texts == vlm_res.texts
    assert token_res.extended_perf_metrics.get_num_draft_tokens() > 0

    ref_cb = ContinuousBatchingPipeline(fused_dir, _hybrid_prefix_cache_sched(False), "CPU", PARITY_PROPERTIES)
    draft_sched = SchedulerConfig()
    draft_sched.enable_prefix_caching = True
    draft_sched.num_kv_blocks = 128
    mtp_pc_cb = ContinuousBatchingPipeline(
        fused_dir,
        _hybrid_prefix_cache_sched(True),
        "CPU",
        {
            **PARITY_PROPERTIES,
            "draft_model": draft_model(fused_dir, "CPU", scheduler_config=draft_sched, **PARITY_PROPERTIES),
        },
    )

    long_prompt = "Repeat the following sequence exactly: " + "one two three four. " * 32
    expected_ids = _step_until_done(
        ref_cb, long_prompt, GenerationConfig(max_new_tokens=16, do_sample=False, ignore_eos=True)
    )
    mtp_cfg = GenerationConfig(max_new_tokens=16, do_sample=False, ignore_eos=True, num_assistant_tokens=3)
    for _ in range(2):
        assert _step_until_done(mtp_pc_cb, long_prompt, mtp_cfg) == expected_ids


def test_eagle3_inputs_embeds_draft_on_token_target_dflash_nested_threads_and_vlm_sdpa():
    """Covers inputs_embeds-native EAGLE3 draft on token target, nested sampler_num_threads on DFlash, and VLM SDPA."""
    token_target_dir, _ = _models(TOKEN_IDS, "eagle3")
    _, embeds_eagle_draft_dir = _vlm_eagle3_exports()
    eagle_cfg = _generation_config("eagle3", apply_chat_template=True)
    plain_cfg = _generation_config("plain", apply_chat_template=True)

    eagle_llm = LLMPipeline(
        token_target_dir,
        "CPU",
        scheduler_config=SchedulerConfig(),
        draft_model=draft_model(embeds_eagle_draft_dir, "CPU", hidden_layers_list=[2, 5, 7], **PARITY_PROPERTIES),
        **PARITY_PROPERTIES,
    )
    plain_llm = LLMPipeline(token_target_dir, "CPU", scheduler_config=SchedulerConfig(), **PARITY_PROPERTIES)
    eagle_res = eagle_llm.generate([PROMPT], eagle_cfg)
    assert eagle_res.texts == plain_llm.generate([PROMPT], plain_cfg).texts
    assert eagle_res.extended_perf_metrics.get_num_draft_tokens() > 0

    dflash_main, dflash_draft = _models(TOKEN_IDS, "dflash")
    dflash_llm = _create(
        "llm",
        dflash_main,
        "dflash",
        dflash_draft,
        extra_props={"MODEL_PROPERTIES": {"language_model": {"sampler_num_threads": 2}}},
    )
    assert dflash_llm.generate([PROMPT], _generation_config("dflash", apply_chat_template=True)).texts[0]

    vlm_dir, _ = _models(EMBEDDINGS, "plain")
    vlm_sdpa = VLMPipeline(vlm_dir, "CPU", ATTENTION_BACKEND="SDPA")
    assert vlm_sdpa.generate(PROMPT, generation_config=GenerationConfig(max_new_tokens=4, do_sample=False)).texts[0]

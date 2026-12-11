# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""GenAI integration regressions: pinned GGUF -> Optimum reference IR -> pipeline comparisons.

See README.md, "GGUF Frontend Tests", for the steps, CI runtime and model-coverage checklist.
"""

import ctypes
import gc
import json
import os
import re
import shutil
import subprocess  # nosec B404
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch
from huggingface_hub import snapshot_download
from optimum.intel import OVModelForCausalLM
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

import openvino as ov
import openvino_genai as genai

from test_gguf_generated import llama_reference_tools
from test_vlm_pipeline import (
    VlmModelInfo,
    run_vlm_pipeline as run_vlm_image_test,
)

from utils.comparation import compare_generation_results
from utils.atomic_download import AtomicDownloadManager
from utils.constants import extra_generate_kwargs, get_default_llm_properties, get_ov_cache_converted_models_dir
from utils.custom_op import get_extension_lib_path
from utils.hugging_face import (
    OVConvertedModelSchema,
    convert_models,
    generation_config_to_hf,
    run_hugging_face,
)
from utils.network import retry_request
from utils.ov_genai_pipelines import (
    GGUF_PIPELINE_TYPES,
    PipelineType,
    convert_decoded_results_to_generation_result,
    create_ov_pipeline,
)


pytestmark = [
    pytest.mark.skipif(sys.platform == "darwin", reason="CVS-168882: sporadic segmentation fault"),
    pytest.mark.skipif(sys.platform == "win32", reason="CVS-174065"),
]

# Pinned GGUFs (1.8 / 25.5 / 4.9 / 47.2 MB) and their source tokenizer/configuration.
# The HF model is reconstructed from the GGUF weights, not independently downloaded weights.
GGUF_EXTENSION_MODEL = (
    "aladar/llama-2-tiny-random-GGUF",
    "8d5321916486e1d33c46b16990e8da6567785769",
    "llama-2-tiny-random.gguf",
    "yujiepan/llama-2-tiny-random",
    "74bb065d6381fdf9fcde5896cb32267ba2c0ee0a",
)

TINY_GGUF_MODELS = [
    pytest.param(GGUF_EXTENSION_MODEL, id="llama"),
    pytest.param(
        (
            "mradermacher/tiny-random-qwen3-GGUF",
            "058102830a84bb976597f4d8462bafe0ea319358",
            "tiny-random-qwen3.f16.gguf",
            "snake7gun/tiny-random-qwen3",
            "add6406ed2f82988fd5194e343572194f71b6f61",
        ),
        id="qwen3",
    ),
    pytest.param(
        (
            "mradermacher/tiny-random-Phi3ForCausalLM-GGUF",
            "ff12230de1587e824688cc6afef2af22dc2b7807",
            "tiny-random-Phi3ForCausalLM.f16.gguf",
            "Xenova/tiny-random-Phi3ForCausalLM",
            "bac53a980e9402513e0a5f8433656b4f845c1b9b",
        ),
        id="phi3",
    ),
    pytest.param(
        (
            "ggml-org/tinygemma3-GGUF",
            "c287502cd9e278dac8eed805c112cce5d0081e0b",
            "tinygemma3-Q8_0.gguf",
            "ngxson/tinygemma3_cifar",
            "da67f59d2195a0095711f1494f8ee5823cf54591",
        ),
        id="gemma3",
    ),
]


TINY_GGUF_VLM_MODELS = {
    "llava": ("llava", "47d46b90eb00e2190d510b59ccd0b649e590d5be"),
    "internvl2": ("internvl2", "e86ef3972133e0a0a77c337c3bde74ad9726f2c2"),
    "gemma3": ("gemma3", "0cc4c5a822bbc68aeb312fd789046463ca301d14"),
    "gemma4": ("gemma4", "422d12880b72b92b1547ac7ce2e1a4865f6bec6c"),
    "gemma4-unified": ("gemma4-unified-it", "becd0eb532fcbccb96576e32eab0dd304e4e4c47"),
    "qwen3vl": ("qwen3-vl", "098dceb06fabbdbc1d4b9cecaf9aa4ee403d6bbb"),
    "qwen3vlmoe": ("qwen3-vl-moe", "f35222d37b2a017792b72ded29e90ae49341af6e"),
    "qwen35": ("qwen3.5", "aa8ac4a953c6081e0afaa34bd95cefd9c852ddbf"),
    "qwen35moe": ("qwen3.5-moe", "3061bafacf5a42fc57e620dc54ab19fae19ad594"),
    "muse-glimmer": ("muse-glimmer", "cb70af191bbbf704a47b7d24dd5287d97dd60103"),
    "lfm3": ("lfm3-vl", "f85d8efa6acad95eccc08cffd67775c4fb8e0fc8"),
}


def reference_properties():
    return {**get_default_llm_properties(), "DYNAMIC_QUANTIZATION_GROUP_SIZE": 0}


@dataclass
class TinyGGUFModel:
    gguf_path: Path
    reference: OVConvertedModelSchema


@pytest.fixture(scope="module", params=TINY_GGUF_MODELS)
def tiny_gguf_model(request, tmp_path_factory):
    gguf_repo, gguf_revision, filename, hf_repo, hf_revision = request.param
    gguf_dir = retry_request(
        lambda: snapshot_download(
            gguf_repo,
            revision=gguf_revision,
            allow_patterns=[filename],
        )
    )
    hf_dir = retry_request(
        lambda: snapshot_download(
            hf_repo,
            revision=hf_revision,
            allow_patterns=["*.json", "tokenizer.model", "*.txt"],
        )
    )
    # Use the source configuration/tokenizer: HF's GGUF loader omits some configuration
    # fields (e.g. Qwen3 head_dim) and does not reconstruct all SentencePiece tokenizers.
    config = AutoConfig.from_pretrained(hf_dir).get_text_config()
    hf_tokenizer = AutoTokenizer.from_pretrained(hf_dir)
    if hf_tokenizer.pad_token_id is None:
        hf_tokenizer.pad_token = hf_tokenizer.eos_token
    hf_model, loading_info = AutoModelForCausalLM.from_pretrained(
        gguf_dir,
        gguf_file=filename,
        config=config,
        torch_dtype=torch.float32,
        output_loading_info=True,
    )
    assert not loading_info["missing_keys"], loading_info
    assert not loading_info["unexpected_keys"], loading_info
    assert not loading_info["mismatched_keys"], loading_info
    hf_model.eval()
    hf_model.generation_config.pad_token_id = hf_tokenizer.pad_token_id
    reference_dir = tmp_path_factory.mktemp("gguf_optimum_reference")
    hf_model.save_pretrained(reference_dir)
    hf_tokenizer.save_pretrained(reference_dir)
    del hf_model
    gc.collect()

    opt_model = OVModelForCausalLM.from_pretrained(
        reference_dir,
        export=True,
        load_in_8bit=False,
        ov_config=reference_properties(),
    )
    convert_models(opt_model, hf_tokenizer, reference_dir)
    yield TinyGGUFModel(
        Path(gguf_dir) / filename,
        OVConvertedModelSchema(hf_repo, opt_model, hf_tokenizer, reference_dir),
    )
    del opt_model
    gc.collect()


@pytest.fixture(scope="module", params=(*GGUF_PIPELINE_TYPES, PipelineType.AUTO))
def pipeline_type(request):
    return request.param


@pytest.fixture(scope="module")
def gguf_pipeline(tiny_gguf_model, pipeline_type):
    return create_ov_pipeline(
        tiny_gguf_model.gguf_path,
        pipeline_type=pipeline_type,
        ov_config=reference_properties(),
        gguf_reader="FRONTEND",
    )


def _raise_on_gguf_conversion(_):
    raise RuntimeError("GGUF frontend extension was invoked")


@pytest.mark.parametrize(
    "build_pipeline",
    [
        pytest.param(
            lambda path, properties: genai.LLMPipeline(path, "CPU", **properties),
            id="llm-pipeline-without-tokenizer",
        ),
        pytest.param(
            lambda path, properties: genai.LLMPipeline(path, genai.Tokenizer(path), "CPU", **properties),
            id="llm-pipeline-with-tokenizer",
        ),
        pytest.param(
            lambda path, properties: genai.ContinuousBatchingPipeline(path, genai.SchedulerConfig(), "CPU", properties),
            id="continuous-batching-without-tokenizer",
        ),
        pytest.param(
            lambda path, properties: genai.ContinuousBatchingPipeline(
                path, genai.Tokenizer(path), genai.SchedulerConfig(), "CPU", **properties
            ),
            id="continuous-batching-with-tokenizer",
        ),
    ],
)
@pytest.mark.parametrize(
    "make_extension",
    [
        pytest.param(
            lambda: [get_extension_lib_path("openvino_gguf_test_extension")],
            id="library-extension",
        ),
        pytest.param(
            lambda: [ov.frontend.ConversionExtension("GGML_OP_MUL_MAT", _raise_on_gguf_conversion)],
            id="extension-object",
        ),
    ],
)
def test_gguf_frontend_extensions(gguf_extension_model, build_pipeline, make_extension):
    properties = {"GGUF_READER": "FRONTEND", "extensions": make_extension()}
    with pytest.raises(RuntimeError, match="GGUF frontend extension was invoked"):
        build_pipeline(str(gguf_extension_model), properties)


def test_gguf_frontend_extension_filename_in_working_directory(gguf_extension_model, monkeypatch):
    library = get_extension_lib_path("openvino_gguf_test_extension").resolve()
    monkeypatch.chdir(library.parent)
    with pytest.raises(RuntimeError, match="GGUF frontend extension was invoked"):
        genai.LLMPipeline(str(gguf_extension_model), "CPU", GGUF_READER="FRONTEND", extensions=[Path(library.name)])


def test_gguf_frontend_extension_filename_in_library_search_path(gguf_extension_model, tmp_path):
    library = get_extension_lib_path("openvino_gguf_test_extension").resolve()
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.pathsep.join([str(library.parent), env.get("LD_LIBRARY_PATH", "")])
    script = """
import sys
import openvino_genai as genai

try:
    genai.LLMPipeline(sys.argv[1], "CPU", GGUF_READER="FRONTEND", extensions=[sys.argv[2]])
except RuntimeError as error:
    assert "GGUF frontend extension was invoked" in str(error), error
else:
    raise AssertionError("GGUF frontend extension was not invoked")
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(gguf_extension_model), library.name],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "build_pipeline",
    [
        pytest.param(
            lambda path, properties: genai.LLMPipeline(path, "CPU", **properties, ATTENTION_BACKEND="SDPA"),
            id="llm-pipeline",
        ),
        pytest.param(
            lambda path, properties: genai.ContinuousBatchingPipeline(path, genai.SchedulerConfig(), "CPU", properties),
            id="continuous-batching-pipeline",
        ),
    ],
)
def test_gguf_frontend_extension_library_outlives_conversion(gguf_extension_model, build_pipeline):
    library = get_extension_lib_path("openvino_gguf_generation_extension").resolve()
    pipeline = build_pipeline(str(gguf_extension_model), {"GGUF_READER": "FRONTEND", "extensions": [library]})
    libdl = ctypes.CDLL("libdl.so.2")
    libdl.dlopen.argtypes = [ctypes.c_char_p, ctypes.c_int]
    libdl.dlopen.restype = ctypes.c_void_p
    libdl.dlclose.argtypes = [ctypes.c_void_p]
    handle = libdl.dlopen(os.fsencode(library), os.RTLD_NOLOAD | os.RTLD_LAZY)
    assert handle, "GGUF frontend extension library was unloaded while the pipeline is alive"
    assert libdl.dlclose(handle) == 0
    assert pipeline.get_tokenizer()


@pytest.mark.parametrize(
    "build_pipeline, generate",
    [
        pytest.param(
            lambda path, properties: genai.LLMPipeline(path, "CPU", **properties, ATTENTION_BACKEND="SDPA"),
            lambda pipeline, config: pipeline.generate(
                pipeline.get_tokenizer().encode("Hello").input_ids, config
            ).tokens[0],
            id="llm-pipeline-sdpa",
        ),
        pytest.param(
            lambda path, properties: genai.ContinuousBatchingPipeline(path, genai.SchedulerConfig(), "CPU", properties),
            lambda pipeline, config: pipeline.generate([pipeline.get_tokenizer().encode("Hello").input_ids], [config])[
                0
            ].m_generation_ids[0],
            id="continuous-batching-pipeline-pa",
        ),
    ],
)
def test_gguf_frontend_extensions_generation(gguf_extension_model, build_pipeline, generate):
    config = genai.GenerationConfig(max_new_tokens=3, ignore_eos=True, do_sample=False, apply_chat_template=False)
    outputs = []
    for extensions in ([], [get_extension_lib_path("openvino_gguf_generation_extension")]):
        properties = {**reference_properties(), "GGUF_READER": "FRONTEND", "extensions": extensions}
        pipeline = build_pipeline(str(gguf_extension_model), properties)
        outputs.append(generate(pipeline, config))
    assert len(outputs[0]) == config.max_new_tokens
    assert outputs[1] == outputs[0]


@pytest.fixture(scope="module")
def gguf_extension_model():
    repo, revision, filename, *_ = GGUF_EXTENSION_MODEL
    snapshot = retry_request(lambda: snapshot_download(repo, revision=revision, allow_patterns=[filename]))
    return Path(snapshot) / filename


@pytest.mark.parametrize(
    "prompts",
    [
        ["Why is the Sun yellow?"],
        ["Hello", "table is made of", "Difference between Jupiter and Mars is that"],
    ],
)
def test_tiny_gguf_string_inputs(tiny_gguf_model, gguf_pipeline, pipeline_type, prompts):
    if pipeline_type == PipelineType.STATEFUL and len(prompts) > 1:
        pytest.skip("Native GGUF SDPA attention masks support batch one; PA covers batched generation")
    reference = tiny_gguf_model.reference
    generation_config = genai.GenerationConfig(
        max_new_tokens=16,
        min_new_tokens=16,
        apply_chat_template=False,
    )
    for prompt in prompts:
        assert gguf_pipeline.get_tokenizer().encode(prompt).input_ids.data.tolist() == [
            reference.hf_tokenizer.encode(prompt)
        ]
    expected = run_hugging_face(reference.opt_model, reference.hf_tokenizer, prompts, generation_config)
    actual = gguf_pipeline.generate(prompts, generation_config)
    actual = convert_decoded_results_to_generation_result(
        actual,
        len(prompts),
        generation_config.num_return_sequences,
        generation_config.is_beam_search(),
    )
    # Supply a config per prompt so the shared comparison checks every batch element.
    compare_generation_results(prompts, expected, actual, [generation_config] * len(prompts))


@pytest.mark.parametrize("text", [" hello", "  hello"])
def test_tiny_gguf_detokenization(tiny_gguf_model, gguf_pipeline, text):
    tokenizer = tiny_gguf_model.reference.hf_tokenizer
    tokens = tokenizer.encode(text, add_special_tokens=False)
    assert gguf_pipeline.get_tokenizer().decode(tokens) == tokenizer.decode(tokens, skip_special_tokens=True)


def test_tiny_gguf_standalone_tokenizer(tiny_gguf_model):
    tokenizer = genai.GGUFTokenizer(tiny_gguf_model.gguf_path, GGUF_READER="FRONTEND")
    assert isinstance(tokenizer, genai.Tokenizer)
    reference = tiny_gguf_model.reference.hf_tokenizer
    prompt = "Why is the Sun yellow?"
    tokens = reference.encode(prompt)
    assert tokenizer.encode(prompt).input_ids.data.tolist() == [tokens]
    assert tokenizer.decode(tokens) == reference.decode(tokens, skip_special_tokens=True)


@pytest.mark.parametrize(
    "prompts",
    [
        ["Why is the Sun yellow?"],
        ["Hello", "table is made of", "Difference between Jupiter and Mars is that"],
    ],
)
def test_tiny_gguf_beam_search(tiny_gguf_model, gguf_pipeline, pipeline_type, prompts):
    if pipeline_type == PipelineType.STATEFUL:
        pytest.skip("Native GGUF SDPA attention masks support batch one; PA covers beam expansion")
    reference = tiny_gguf_model.reference
    inputs = reference.hf_tokenizer(prompts, padding=True, padding_side="left", return_tensors="pt")
    config = genai.GenerationConfig(max_new_tokens=16, min_new_tokens=16, num_beams=3, num_return_sequences=2)
    hf_config = generation_config_to_hf(reference.opt_model.generation_config, config)
    expected = reference.opt_model.generate(
        **inputs,
        generation_config=hf_config,
        **extra_generate_kwargs(hf_config),
    )
    actual = gguf_pipeline.generate(
        genai.TokenizedInputs(
            ov.Tensor(inputs.input_ids.numpy()),
            ov.Tensor(inputs.attention_mask.numpy()),
        ),
        config,
    )
    # Random fixtures can generate reserved tokens whose display policy differs across tokenizers.
    # Compare token IDs and beam scores directly, including every returned sequence in the batch.
    assert actual.tokens == expected.sequences[:, inputs.input_ids.shape[1] :].tolist()
    np.testing.assert_allclose(actual.scores, expected.sequences_scores.numpy(), atol=0.02, rtol=0)


@pytest.mark.parametrize("with_attention_mask", [False, True])
def test_tiny_gguf_encoded_inputs(tiny_gguf_model, gguf_pipeline, with_attention_mask):
    reference = tiny_gguf_model.reference
    input_ids = np.array([[1, 4, 42]], dtype=np.int64)
    attention_mask = np.ones_like(input_ids)
    generation_config = genai.GenerationConfig(max_new_tokens=16, min_new_tokens=16)
    hf_config = generation_config_to_hf(reference.opt_model.generation_config, generation_config)
    hf_inputs = {"input_ids": torch.from_numpy(input_ids)}
    ov_inputs = ov.Tensor(input_ids)
    if with_attention_mask:
        hf_inputs["attention_mask"] = torch.from_numpy(attention_mask)
        ov_inputs = genai.TokenizedInputs(ov_inputs, ov.Tensor(attention_mask))
    expected = (
        reference.opt_model.generate(
            **hf_inputs,
            generation_config=hf_config,
            **extra_generate_kwargs(hf_config),
        )
        .sequences[:, input_ids.shape[1] :]
        .tolist()
    )
    assert gguf_pipeline.generate(ov_inputs, generation_config).tokens == expected


def test_tiny_gguf_streaming(tiny_gguf_model, gguf_pipeline):
    prompt = "Why is the Sun yellow?"
    generation_config = genai.GenerationConfig(max_new_tokens=16, min_new_tokens=16, apply_chat_template=False)
    reference = tiny_gguf_model.reference
    expected = run_hugging_face(reference.opt_model, reference.hf_tokenizer, [prompt], generation_config)
    chunks = []
    actual = gguf_pipeline.generate(prompt, generation_config, streamer=lambda text: chunks.append(text))
    assert actual == expected[0].m_generation_ids[0]
    assert "".join(chunks) == actual


def test_tiny_gguf_continuous_batching(tiny_gguf_model):
    # Requests with different decoding parameters share one scheduler. Random fixtures can generate
    # partial UTF-8 tokens whose display differs across tokenizers, so compare token IDs and beam scores.
    prompts = ["Why is the Sun yellow?", "Hello", "table is made of"]
    generation_configs = [
        genai.GenerationConfig(max_new_tokens=16, min_new_tokens=16),
        genai.GenerationConfig(max_new_tokens=8, min_new_tokens=8),
        genai.GenerationConfig(max_new_tokens=12, min_new_tokens=12, num_beams=3, num_return_sequences=2),
    ]
    reference = tiny_gguf_model.reference
    pipeline = create_ov_pipeline(
        tiny_gguf_model.gguf_path,
        pipeline_type=PipelineType.CONTINUOUS_BATCHING,
        ov_config=reference_properties(),
        gguf_reader="FRONTEND",
    )
    inputs = [pipeline.get_tokenizer().encode(prompt).input_ids for prompt in prompts]
    actual = pipeline.generate(inputs, generation_configs)
    assert len(actual) == len(prompts)
    for prompt, input_ids, config, result in zip(prompts, inputs, generation_configs, actual):
        assert input_ids.data.tolist() == [reference.hf_tokenizer.encode(prompt)]
        hf_config = generation_config_to_hf(reference.opt_model.generation_config, config)
        expected = reference.opt_model.generate(
            torch.from_numpy(input_ids.data.copy()),
            generation_config=hf_config,
            **extra_generate_kwargs(hf_config),
        )
        assert result.m_generation_ids == expected.sequences[:, input_ids.shape[1] :].tolist(), prompt
        if config.is_beam_search():
            np.testing.assert_allclose(result.m_scores, expected.sequences_scores.numpy(), atol=0.02, rtol=0)


def test_tiny_gguf_saved_ir(tiny_gguf_model, pipeline_type, tmp_path):
    # Serialization writes beside the GGUF; never modify the shared Hub cache.
    gguf_path = tmp_path / tiny_gguf_model.gguf_path.name
    shutil.copyfile(tiny_gguf_model.gguf_path, gguf_path)
    pipeline = create_ov_pipeline(
        gguf_path,
        pipeline_type=pipeline_type,
        ov_config=reference_properties(),
        gguf_reader="FRONTEND",
        enable_save_ov_model=True,
    )
    prompt = "table is made of"
    config = genai.GenerationConfig(max_new_tokens=16, apply_chat_template=False, ignore_eos=True)
    expected = pipeline.generate(prompt, config)
    del pipeline
    reloaded = create_ov_pipeline(tmp_path, pipeline_type=pipeline_type, ov_config=reference_properties())
    assert reloaded.generate(prompt, config) == expected


@pytest.fixture(scope="module")
def tiny_gguf_vlm_model(request, llama_reference_tools, tmp_path_factory):
    from test_gguf_generated import run_reference_command

    family = getattr(request, "param", "gemma3")
    name, revision = TINY_GGUF_VLM_MODELS[family]
    repo = (
        "yujiepan/qwen3-vl-moe-tiny-random"
        if family == "qwen3vlmoe"
        else "optimum-intel-internal-testing/tiny-random-" + name
    )
    source = Path(retry_request(lambda: snapshot_download(repo, revision=revision)))
    build = llama_reference_tools[0].parent.parent
    converter_source = "llama_converter-src" if family == "lfm3" else "llama_cpp-src"
    converter = build / "_deps" / converter_source / "convert_hf_to_gguf.py"
    converter_revision = re.search(
        rf"FetchContent_Declare\({converter_source.removesuffix('-src')}\s+URL \S+/([0-9a-f]{{40}})",
        (Path(__file__).parent / "gguf_reference" / "CMakeLists.txt").read_text(encoding="utf-8"),
    ).group(1)
    cache = get_ov_cache_converted_models_dir() / "gguf_vlm" / f"{revision}_{converter_revision}" / family
    manager = AtomicDownloadManager(cache)
    if manager.is_complete():
        return cache / "model.gguf", cache / "mmproj.gguf"
    if family.startswith("qwen35") or family in ("gemma4-unified", "lfm3", "qwen3vl", "qwen3vlmoe"):
        fixture_source = tmp_path_factory.mktemp(family)
        config = json.loads((source / "config.json").read_text(encoding="utf-8"))
        if family.startswith("qwen35"):
            # The production mRoPE default exceeds the tiny model's rotary width.
            config["text_config"]["rope_parameters"]["mrope_section"] = [1, 1, 0]
        elif family in ("qwen3vl", "qwen3vlmoe"):
            # The frontend requires fewer DeepStack features than decoder layers.
            config["vision_config"]["deepstack_visual_indexes"] = config["vision_config"]["deepstack_visual_indexes"][
                :1
            ]
        elif family == "gemma4-unified":
            config["text_config"]["expert_intermediate_size"] = None
        else:
            # The tiny LFM3 checkpoint predates the converter's config and tensor naming.
            config["rope_parameters"] = {
                "full_attention": {
                    "rope_theta": config["full_attention_rope_theta"],
                    "partial_rotary_factor": config["partial_rotary_factor"],
                },
                "sliding_attention": {"rope_theta": config["sliding_attention_rope_theta"]},
            }
            vision = {key.removeprefix("vision_"): value for key, value in config.items() if key.startswith("vision_")}
            vision["in_channels"] = vision.pop("num_channels")
            vision["rope_parameters"] = {"rope_theta": vision["rope_theta"]}
            vision["norm_eps"] = config["rms_norm_eps"]
            vision["conv_kernel_size"] = 3
            config["vision_config"] = vision
            config["projector_hidden_act"] = "gelu"
            config["projector_bias"] = True
        for path in source.iterdir():
            if path.name != "config.json" and not (
                family in ("lfm3", "qwen3vl", "qwen3vlmoe")
                and path.name in ("model.safetensors", "model copy.safetensors")
            ):
                shutil.copy2(path, fixture_source / path.name)
        if family in ("qwen3vl", "qwen3vlmoe"):
            from safetensors.torch import load_file, save_file

            weights = load_file(source / "model.safetensors")
            prefix = "model.visual.deepstack_merger_list."
            save_file(
                {
                    name: weight
                    for name, weight in weights.items()
                    if not name.startswith(prefix) or name.startswith(prefix + "0.")
                },
                fixture_source / "model.safetensors",
            )
        elif family == "lfm3":
            from safetensors.torch import load_file, save_file

            weights = {}
            for name, value in load_file(source / "model.safetensors").items():
                for prefix, replacement in (
                    ("language_model.", "model."),
                    ("vision_encoder.", "model.vision_tower."),
                    ("vision_projector.", "model.multi_modal_projector."),
                ):
                    if name.startswith(prefix):
                        name = replacement + name.removeprefix(prefix)
                        break
                if name.endswith((".spatial_conv", ".conv.conv")):
                    name += ".weight"
                if name.endswith(".gate_up.weight"):
                    gate, up = value.chunk(2, dim=0)
                    weights[name.replace(".gate_up.", ".w1.")] = gate.contiguous()
                    weights[name.replace(".gate_up.", ".w3.")] = up.contiguous()
                elif name.endswith(".qkv.weight"):
                    q_width = config["num_attention_heads"] * config["head_dim"]
                    kv_width = config["num_key_value_heads"] * config["head_dim"]
                    for suffix, part in zip(
                        ("q_proj", "k_proj", "v_proj"), value.split((q_width, kv_width, kv_width), dim=0)
                    ):
                        weights[name.replace(".qkv.", "." + suffix + ".")] = part.contiguous()
                else:
                    weights[name] = value
            save_file(weights, fixture_source / "model.safetensors")
        (fixture_source / "config.json").write_text(json.dumps(config), encoding="utf-8")
        source = fixture_source

    def convert(directory):
        language, projector = directory / "model.gguf", directory / "mmproj.gguf"
        language_options = ["--no-mtp"] if family.startswith("qwen35") else []
        converter_env = os.environ.copy()
        converter_env["PYTHONPATH"] = os.pathsep.join([str(converter.parent / "gguf-py"), str(converter.parent)])
        for output, options in [(language, language_options), (projector, ["--mmproj"])]:
            if family == "llava" and output == projector:
                from safetensors.torch import load_file, save_file
                from transformers import CLIPVisionConfig

                fixture_source = tmp_path_factory.mktemp("llava_vision")
                config = json.loads((source / "config.json").read_text(encoding="utf-8"))
                vision_config = CLIPVisionConfig(**config["vision_config"]).to_dict()
                vision_config["vision_feature_layer"] = config["vision_feature_layer"]
                (fixture_source / "config.json").write_text(json.dumps(vision_config), encoding="utf-8")
                weights = load_file(source / "model.safetensors")
                vision_prefix = "vision_tower."
                save_file(
                    {
                        name.removeprefix(vision_prefix): weight
                        for name, weight in weights.items()
                        if name.startswith(vision_prefix)
                    },
                    fixture_source / "model.safetensors",
                )
                projector_weights = fixture_source / "projector.bin"
                torch.save(
                    {name: weight for name, weight in weights.items() if name.startswith("multi_modal_projector.")},
                    projector_weights,
                )
                del weights
                legacy_converter = converter.parent / "tools/mtmd/legacy-models/convert_image_encoder_to_gguf.py"
                run_reference_command(
                    [
                        sys.executable,
                        str(legacy_converter),
                        "--model-dir",
                        str(fixture_source),
                        "--clip-model-is-vision",
                        "--llava-projector",
                        str(projector_weights),
                        "--output-dir",
                        str(directory),
                        "--use-f32",
                    ],
                    timeout=300,
                    env=converter_env,
                )
                (directory / "mmproj-model-f32.gguf").replace(projector)
                continue
            command = [
                sys.executable,
                str(converter),
                str(source),
                "--outfile",
                str(output),
                "--outtype",
                "f32",
                *options,
            ]
            if family == "internvl2" and output == projector:
                # Tiny InternVL has two vision blocks, but its MLP uses stage 3.
                wrapper = tmp_path_factory.mktemp("internvl_converter") / "convert.py"
                wrapper.write_text(
                    "import gguf\n"
                    "import runpy\n"
                    "import sys\n\n"
                    "original = gguf.get_tensor_name_map\n"
                    "def tensor_name_map(arch, n_blocks):\n"
                    "    if arch == gguf.MODEL_ARCH.MMPROJ:\n"
                    "        n_blocks = max(n_blocks, 4)\n"
                    "    return original(arch, n_blocks)\n"
                    "gguf.get_tensor_name_map = tensor_name_map\n"
                    "converter = sys.argv.pop(1)\n"
                    "sys.argv[0] = converter\n"
                    "runpy.run_path(converter, run_name='__main__')\n",
                    encoding="utf-8",
                )
                command.insert(1, str(wrapper))
            run_reference_command(command, timeout=300, env=converter_env)
            if family == "llava" and output == language:
                from gguf import GGUFReader

                tokenizer = AutoTokenizer.from_pretrained(source)
                assert tokenizer.unk_token_id is not None
                reader = GGUFReader(language)
                assert reader.fields["tokenizer.ggml.unknown_token_id"].contents() == tokenizer.unk_token_id
                assert reader.fields["tokenizer.ggml.tokens"].contents(tokenizer.unk_token_id) == tokenizer.unk_token

    manager.execute(convert)
    return cache / "model.gguf", cache / "mmproj.gguf"


@pytest.fixture
def gguf_vlm_pipelines(tiny_gguf_vlm_model):
    language, projector = tiny_gguf_vlm_model
    name, _ = TINY_GGUF_VLM_MODELS[language.parent.name]
    model_id = "optimum-intel-internal-testing/tiny-random-" + name
    pipelines = []
    for backend in ["SDPA", "PA"]:
        pipeline = genai.VLMPipeline(
            language, "CPU", mmproj_path=str(projector), ATTENTION_BACKEND=backend, **reference_properties()
        )
        pipelines.append(VlmModelInfo(model_id, backend, lambda idx: "", lambda idx: "", 24, pipeline, False))
    return pipelines


@pytest.mark.parametrize(
    "tiny_gguf_vlm_model,media",
    [
        pytest.param(family, media, id=f"{family}-{media}")
        for family in TINY_GGUF_VLM_MODELS
        if family not in {"gemma3", "llava", "internvl2"}
        for media in (
            ["text", "image", "video"]
            if family in {"qwen3vl", "qwen3vlmoe"}
            else ["image", "video", "audio"]
            if family.startswith("gemma4")
            else ["image", "video"]
        )
    ],
    indirect=["tiny_gguf_vlm_model"],
)
@pytest.mark.parametrize("backend", ["SDPA", "PA"])
def test_gguf_vlm_projector_layouts(tiny_gguf_vlm_model, backend, media):
    language, projector = tiny_gguf_vlm_model
    pipeline = genai.VLMPipeline(
        language, "CPU", mmproj_path=str(projector), ATTENTION_BACKEND=backend, **reference_properties()
    )
    image = np.random.default_rng(0).integers(0, 256, (1, 48, 64, 3), dtype=np.uint8)
    inputs = {"images": [ov.Tensor(image)]}
    if media == "text":
        inputs = {}
    elif media == "video":
        metadata = genai.VideoMetadata()
        metadata.fps = 2.0
        inputs = {"videos": [ov.Tensor(np.repeat(image, 4, axis=0))], "videos_metadata": [metadata]}
    elif media == "audio":
        inputs = {"audios": [ov.Tensor(np.zeros(16000, dtype=np.float32))]}
    options = {"max_new_tokens": 2, "do_sample": False, "ignore_eos": True}
    text_only = pipeline.generate("Describe.", **options) if media != "text" else None
    result = pipeline.generate("Describe.", **inputs, **options)
    assert result.perf_metrics.get_num_generated_tokens() == 2
    if text_only is not None:
        assert result.perf_metrics.get_num_input_tokens() > text_only.perf_metrics.get_num_input_tokens(), (
            f"{media} preprocessing must expand the prompt"
        )
    if media == "audio":
        assert result.perf_metrics.vlm_raw_metrics.audio_encoding_durations
    assert pipeline.generate("Describe.", **inputs, **options).texts == result.texts


@pytest.mark.parametrize("tiny_gguf_vlm_model", ["gemma4"], indirect=True)
def test_gguf_gemma4_bidirectional_image_default_scheduler_matches_sdpa(tiny_gguf_vlm_model):
    language, projector = tiny_gguf_vlm_model
    # Compare scheduler behavior without reduced-precision KV cache rounding.
    properties = {**reference_properties(), "KV_CACHE_PRECISION": "f32"}
    paged = genai.VLMPipeline(language, "CPU", mmproj_path=str(projector), ATTENTION_BACKEND="PA", **properties)
    sdpa = genai.VLMPipeline(language, "CPU", mmproj_path=str(projector), ATTENTION_BACKEND="SDPA", **properties)
    first_image = ov.Tensor(np.zeros((1, 48, 64, 3), dtype=np.uint8))
    next_image = ov.Tensor(np.full((1, 48, 64, 3), 255, dtype=np.uint8))
    options = dict(max_new_tokens=2, do_sample=False, ignore_eos=True, logprobs=1)
    paged.generate("Describe.", images=[first_image], **options)
    actual = paged.generate("Describe.", images=[next_image], **options)
    expected = sdpa.generate("Describe.", images=[next_image], **options)
    assert actual.texts == expected.texts
    np.testing.assert_allclose(actual.scores, expected.scores, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("tiny_gguf_vlm_model", ["gemma3", "gemma4"], indirect=True)
def test_gguf_bidirectional_image_rejects_prefix_cache(tiny_gguf_vlm_model):
    language, projector = tiny_gguf_vlm_model
    scheduler = genai.SchedulerConfig()
    scheduler.enable_prefix_caching = True
    scheduler.dynamic_split_fuse = False
    with pytest.raises(RuntimeError, match="Prefix caching is not supported"):
        genai.VLMPipeline(
            language,
            "CPU",
            mmproj_path=str(projector),
            scheduler_config=scheduler,
            **reference_properties(),
        )


@pytest.mark.parametrize("tiny_gguf_vlm_model", ["gemma3", "gemma4"], indirect=True)
def test_gguf_bidirectional_image_rejects_chunked_prefill(tiny_gguf_vlm_model):
    language, projector = tiny_gguf_vlm_model
    scheduler = genai.SchedulerConfig()
    scheduler.max_num_batched_tokens = 16
    scheduler.dynamic_split_fuse = True
    with pytest.raises(RuntimeError, match="Chunked prefill is not supported"):
        genai.VLMPipeline(
            language,
            "CPU",
            mmproj_path=str(projector),
            scheduler_config=scheduler,
            **reference_properties(),
        )


@pytest.mark.parametrize("tiny_gguf_vlm_model", ["gemma3"], indirect=True)
def test_gguf_vlm_rejects_enable_save_ov_model(tiny_gguf_vlm_model):
    language, projector = tiny_gguf_vlm_model
    with pytest.raises(RuntimeError, match="enable_save_ov_model is not supported"):
        genai.VLMPipeline(
            language,
            "CPU",
            mmproj_path=str(projector),
            enable_save_ov_model=True,
            **reference_properties(),
        )


@pytest.mark.parametrize("tiny_gguf_vlm_model", ["lfm3"], indirect=True)
@pytest.mark.parametrize(
    "min_pixels,max_pixels,image_tokens",
    [
        (None, 4096, None),
        (16384, None, None),
        (16384, 16777216, 16),
        (1024, 4096, 4),
        (1024, 1024, 1),
        (0, 4096, None),
        (8192, 4096, None),
        (-1, -1, None),
    ],
)
def test_gguf_lfm3_image_pixel_limits(tiny_gguf_vlm_model, tmp_path, min_pixels, max_pixels, image_tokens):
    from gguf import GGUFReader, GGUFWriter

    language, projector = tiny_gguf_vlm_model
    reader = GGUFReader(projector)
    modified = tmp_path / f"mmproj-pixels-{min_pixels}-{max_pixels}.gguf"
    limits = {"clip.vision.image_min_pixels": min_pixels, "clip.vision.image_max_pixels": max_pixels}
    writer = GGUFWriter(modified, reader.fields["general.architecture"].contents(), endianess=reader.endianess)
    for name, field in reader.fields.items():
        if name.startswith("GGUF.") or name == "general.architecture" or name in limits:
            continue
        writer.add_key_value(name, field.contents(), field.types[0], field.types[1] if len(field.types) > 1 else None)
    for name, value in limits.items():
        if value is not None and value < 0:
            writer.add_int32(name, value)
        elif value is not None:
            writer.add_uint32(name, value)
    for tensor in reader.tensors:
        writer.add_tensor(tensor.name, tensor.data, raw_dtype=tensor.tensor_type, tensor_endianess=reader.endianess)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    properties = dict(mmproj_path=str(modified), ATTENTION_BACKEND="SDPA", **reference_properties())
    if image_tokens is None:
        if min_pixels is None or max_pixels is None:
            missing = "image_min_pixels" if min_pixels is None else "image_max_pixels"
            error = f"GGUF mmproj metadata has no clip.vision.{missing}"
        elif min_pixels < 0:
            error = "must be a non-negative integer"
        else:
            error = "GGUF LFM3 image pixel limits must be positive and ordered"
        with pytest.raises(RuntimeError, match=error):
            genai.VLMPipeline(language, "CPU", **properties)
        return
    pipeline = genai.VLMPipeline(language, "CPU", **properties)
    prompt = "<|vision_start|><|image|><|vision_end|>Describe."
    text_tokens = pipeline.get_tokenizer().encode(prompt.replace("<|image|>", "")).input_ids.data.size
    image = ov.Tensor(np.random.default_rng(0).integers(0, 256, (1, 64, 64, 3), dtype=np.uint8))
    result = pipeline.generate(
        prompt, images=[image], max_new_tokens=2, do_sample=False, ignore_eos=True, apply_chat_template=False
    )
    assert result.perf_metrics.get_num_input_tokens() == text_tokens + image_tokens
    assert result.perf_metrics.get_num_generated_tokens() == 2


@pytest.mark.parametrize("tiny_gguf_vlm_model", ["qwen3vl"], indirect=True)
def test_gguf_qwen3vl_rejects_min_pixels_above_max(tiny_gguf_vlm_model, tmp_path):
    from gguf import GGUFReader, GGUFWriter

    language, projector = tiny_gguf_vlm_model
    reader = GGUFReader(projector)
    key = "clip.vision.image_min_pixels"
    modified = tmp_path / "mmproj-invalid-min-pixels.gguf"
    writer = GGUFWriter(modified, reader.fields["general.architecture"].contents(), endianess=reader.endianess)
    for name, field in reader.fields.items():
        if name.startswith("GGUF.") or name == "general.architecture" or name == key:
            continue
        writer.add_key_value(name, field.contents(), field.types[0], field.types[1] if len(field.types) > 1 else None)
    writer.add_uint32(key, 1_000_000_000)
    for tensor in reader.tensors:
        writer.add_tensor(tensor.name, tensor.data, raw_dtype=tensor.tensor_type, tensor_endianess=reader.endianess)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    with pytest.raises(RuntimeError, match="0 < min_pixels <= max_pixels"):
        genai.VLMPipeline(language, "CPU", mmproj_path=str(modified), **reference_properties())


def test_gguf_vlm_attention_backends_and_images(gguf_vlm_pipelines):
    image = ov.Tensor(np.random.default_rng(0).integers(0, 256, (1, 48, 64, 3), dtype=np.uint8))
    config = genai.GenerationConfig(max_new_tokens=8, do_sample=False, ignore_eos=True)
    for images in [[image], [image, image]]:
        results = [run_vlm_image_test(info, images, generation_config=config) for info in gguf_vlm_pipelines]
        assert results[0].texts == results[1].texts
        assert [run_vlm_image_test(info, images, generation_config=config).texts for info in gguf_vlm_pipelines] == [
            r.texts for r in results
        ]


def test_gguf_vlm_language_frontend_extensions(tiny_gguf_vlm_model):
    language, projector = tiny_gguf_vlm_model
    with pytest.raises(RuntimeError, match="GGUF frontend extension was invoked"):
        genai.VLMPipeline(
            language,
            "CPU",
            mmproj_path=str(projector),
            extensions=[get_extension_lib_path()],
        )


def test_gguf_vlm_frontend_extension_filename_in_working_directory(tiny_gguf_vlm_model, monkeypatch):
    language, projector = tiny_gguf_vlm_model
    library = get_extension_lib_path().resolve()
    monkeypatch.chdir(library.parent)
    with pytest.raises(RuntimeError, match="GGUF frontend extension was invoked"):
        genai.VLMPipeline(
            language,
            "CPU",
            mmproj_path=str(projector),
            extensions=[Path(library.name)],
        )


def test_gguf_projector_frontend_extensions(tiny_gguf_vlm_model):
    language, projector = tiny_gguf_vlm_model
    with pytest.raises(RuntimeError, match="GGUF projector frontend extension was invoked"):
        genai.VLMPipeline(
            language,
            "CPU",
            mmproj_path=str(projector),
            extensions=[get_extension_lib_path("openvino_gguf_projector_test_extension")],
        )


@pytest.mark.parametrize("tiny_gguf_vlm_model", ["llava", "internvl2"], indirect=True)
def test_gguf_vlm_clip_attention_backends_and_images(gguf_vlm_pipelines):
    pixels = np.random.default_rng(0).integers(0, 256, (1, 24, 24, 3), dtype=np.uint8)
    images = [ov.Tensor(pixels), ov.Tensor(np.flip(pixels, axis=2).copy())]
    config = genai.GenerationConfig(max_new_tokens=4, do_sample=False, ignore_eos=True, apply_chat_template=False)
    previous_input_count = 0
    for media in [images[:1], images]:
        prompt = "Describe the images."
        if gguf_vlm_pipelines[0].model_id.endswith("/tiny-random-llava"):
            prompt = "USER: " + "<image>\n" * len(media) + "Describe the images. ASSISTANT:"
        results = [
            run_vlm_image_test(info, media, prompt=prompt, generation_config=config) for info in gguf_vlm_pipelines
        ]
        assert results[0].texts == results[1].texts
        input_count = results[0].perf_metrics.get_num_input_tokens()
        assert input_count == results[1].perf_metrics.get_num_input_tokens()
        assert input_count > previous_input_count
        previous_input_count = input_count
        for info, result in zip(gguf_vlm_pipelines, results):
            assert result.perf_metrics.get_num_generated_tokens() == 4
            repeated = run_vlm_image_test(info, media, prompt=prompt, generation_config=config)
            assert repeated.texts == result.texts
            assert repeated.perf_metrics.get_num_input_tokens() == input_count


@pytest.mark.parametrize("tiny_gguf_vlm_model", ["llava"], indirect=True)
@pytest.mark.parametrize("add_eos", [False, True])
def test_gguf_llava_preformatted_prompt(tiny_gguf_vlm_model, tmp_path, add_eos):
    language, projector = tiny_gguf_vlm_model
    if add_eos:
        from gguf import GGUFReader, GGUFWriter

        reader = GGUFReader(language)
        modified = tmp_path / "model-add-eos.gguf"
        writer = GGUFWriter(modified, reader.fields["general.architecture"].contents(), endianess=reader.endianess)
        for name, field in reader.fields.items():
            if name.startswith("GGUF.") or name in {"general.architecture", "tokenizer.ggml.add_eos_token"}:
                continue
            writer.add_key_value(
                name, field.contents(), field.types[0], field.types[1] if len(field.types) > 1 else None
            )
        writer.add_bool("tokenizer.ggml.add_eos_token", True)
        for tensor in reader.tensors:
            writer.add_tensor(tensor.name, tensor.data, raw_dtype=tensor.tensor_type, tensor_endianess=reader.endianess)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        language = modified
    pipelines = [
        genai.VLMPipeline(
            language,
            "CPU",
            mmproj_path=str(projector),
            GGUF_READER="FRONTEND",
            ATTENTION_BACKEND=backend,
            **reference_properties(),
        )
        for backend in ["SDPA", "PA"]
    ]
    name, revision = TINY_GGUF_VLM_MODELS["llava"]
    source = retry_request(
        lambda: snapshot_download(
            "optimum-intel-internal-testing/tiny-random-" + name,
            revision=revision,
            allow_patterns=["*.json", "tokenizer.model"],
        )
    )
    tokenizer = AutoTokenizer.from_pretrained(source)
    tokenizer.add_bos_token = True
    tokenizer.add_eos_token = add_eos
    config = json.loads((Path(source) / "config.json").read_text(encoding="utf-8"))
    prefix, suffix = "USER: ", "\nDescribe. ASSISTANT:"
    expected_count = (
        len(tokenizer.encode(prefix, add_special_tokens=True))
        + config["image_seq_length"]
        + len(tokenizer.encode(suffix, add_special_tokens=False))
    )
    image = ov.Tensor(np.random.default_rng(0).integers(0, 256, (1, 24, 24, 3), dtype=np.uint8))
    prompt = prefix + "<image>Describe. ASSISTANT:"
    options = {"max_new_tokens": 4, "do_sample": False, "ignore_eos": True, "apply_chat_template": False}
    results = [pipe.generate(prompt, images=[image], **options) for pipe in pipelines]
    assert results[0].texts == results[1].texts
    for pipe, result in zip(pipelines, results):
        assert result.perf_metrics.get_num_input_tokens() == expected_count
        assert result.perf_metrics.get_num_generated_tokens() == 4
        repeated = pipe.generate(prompt, images=[image], **options)
        assert repeated.texts == result.texts
        assert repeated.perf_metrics.get_num_input_tokens() == expected_count


@pytest.mark.parametrize("tiny_gguf_vlm_model", ["llava"], indirect=True)
@pytest.mark.parametrize("backend", ["SDPA", "PA"])
@pytest.mark.parametrize(
    "metadata_key,value,supported",
    [
        ("mm_patch_merge_type", "spatial_unpad", False),
        ("mm_patch_merge_type", "spatial", False),
        ("image_grid_pinpoints", [30, 60, 60, 30], False),
        ("image_crop_resolution", 30, False),
        ("image_split_resolution", 30, False),
        ("image_aspect_ratio", "anyres", False),
        ("image_aspect_ratio", "anyres_max_9", False),
        ("image_aspect_ratio", "unknown", False),
        ("mm_patch_merge_type", "flat", True),
        ("image_aspect_ratio", "square", True),
        ("image_aspect_ratio", "pad", False),
    ],
)
def test_gguf_llava_projector_variant(tiny_gguf_vlm_model, tmp_path, backend, metadata_key, value, supported):
    from gguf import GGUFReader, GGUFWriter

    language, projector = tiny_gguf_vlm_model
    reader = GGUFReader(projector)
    modified = tmp_path / f"mmproj-{backend}-{metadata_key}-{value if isinstance(value, str) else 'numeric'}.gguf"
    writer = GGUFWriter(modified, reader.fields["general.architecture"].contents(), endianess=reader.endianess)
    key = "clip.vision." + metadata_key
    for name, field in reader.fields.items():
        if name.startswith("GGUF.") or name in {"general.architecture", key}:
            continue
        writer.add_key_value(name, field.contents(), field.types[0], field.types[1] if len(field.types) > 1 else None)
    if isinstance(value, str):
        writer.add_string(key, value)
    elif isinstance(value, list):
        writer.add_array(key, value)
    else:
        writer.add_uint32(key, value)
    for tensor in reader.tensors:
        writer.add_tensor(tensor.name, tensor.data, raw_dtype=tensor.tensor_type, tensor_endianess=reader.endianess)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    options = dict(mmproj_path=str(modified), ATTENTION_BACKEND=backend, **reference_properties())
    if not supported:
        with pytest.raises(RuntimeError, match="Unsupported GGUF LLaVA variant.*LLaVA Next"):
            genai.VLMPipeline(language, "CPU", **options)
        return
    pipeline = genai.VLMPipeline(language, "CPU", **options)
    image = ov.Tensor(np.random.default_rng(0).integers(0, 256, (1, 24, 48, 3), dtype=np.uint8))
    result = pipeline.generate(
        "USER: <image>Describe. ASSISTANT:",
        images=[image],
        max_new_tokens=2,
        do_sample=False,
        ignore_eos=True,
        apply_chat_template=False,
    )
    assert result.perf_metrics.get_num_generated_tokens() == 2


@pytest.mark.parametrize("tiny_gguf_vlm_model", ["llava"], indirect=True)
@pytest.mark.parametrize(
    "image_std",
    [[0.0, 0.5, 0.5], [-0.5, 0.5, 0.5], [float("nan"), 0.5, 0.5], [0.5, 0.5]],
)
def test_gguf_rejects_invalid_image_std(tiny_gguf_vlm_model, tmp_path, image_std):
    from gguf import GGUFReader, GGUFWriter

    language, projector = tiny_gguf_vlm_model
    reader = GGUFReader(projector)
    key = "clip.vision.image_std"
    modified = tmp_path / f"mmproj-invalid-image-std-{len(image_std)}.gguf"
    writer = GGUFWriter(modified, reader.fields["general.architecture"].contents(), endianess=reader.endianess)
    for name, field in reader.fields.items():
        if name.startswith("GGUF.") or name == "general.architecture" or name == key:
            continue
        writer.add_key_value(name, field.contents(), field.types[0], field.types[1] if len(field.types) > 1 else None)
    writer.add_array(key, image_std)
    for tensor in reader.tensors:
        writer.add_tensor(tensor.name, tensor.data, raw_dtype=tensor.tensor_type, tensor_endianess=reader.endianess)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    with pytest.raises(RuntimeError, match="image_std must contain three finite positive values"):
        genai.VLMPipeline(language, "CPU", mmproj_path=str(modified), **reference_properties())


@pytest.mark.parametrize("tiny_gguf_vlm_model", ["llava"], indirect=True)
@pytest.mark.parametrize("metadata_case", ["fallback", "out-of-range", "missing"])
def test_gguf_llava_unknown_token_metadata(tiny_gguf_vlm_model, tmp_path, metadata_case):
    from gguf import GGUFReader, GGUFWriter, TokenType

    language, projector = tiny_gguf_vlm_model
    reader = GGUFReader(language)
    modified = tmp_path / f"model-unknown-{metadata_case}.gguf"
    writer = GGUFWriter(modified, reader.fields["general.architecture"].contents(), endianess=reader.endianess)
    for name, field in reader.fields.items():
        if name.startswith("GGUF.") or name in {"general.architecture", "tokenizer.ggml.unknown_token_id"}:
            continue
        value = field.contents()
        if name == "tokenizer.ggml.token_type" and metadata_case == "fallback":
            value[reader.fields["tokenizer.ggml.unknown_token_id"].contents()] = int(TokenType.UNKNOWN)
        writer.add_key_value(name, value, field.types[0], field.types[1] if len(field.types) > 1 else None)
    if metadata_case == "out-of-range":
        writer.add_unk_token_id(len(reader.fields["tokenizer.ggml.tokens"].contents()))
    for tensor in reader.tensors:
        writer.add_tensor(tensor.name, tensor.data, raw_dtype=tensor.tensor_type, tensor_endianess=reader.endianess)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    options = dict(
        mmproj_path=str(projector), GGUF_READER="FRONTEND", ATTENTION_BACKEND="SDPA", **reference_properties()
    )
    if metadata_case != "fallback":
        error = (
            "unknown_token_id is outside the vocabulary"
            if metadata_case == "out-of-range"
            else "requires an unknown token"
        )
        with pytest.raises(RuntimeError, match=error):
            genai.VLMPipeline(modified, "CPU", **options)
        return
    pipeline = genai.VLMPipeline(modified, "CPU", **options)
    image = ov.Tensor(np.random.default_rng(0).integers(0, 256, (1, 24, 24, 3), dtype=np.uint8))
    result = pipeline.generate(
        "USER: <image>Describe. ASSISTANT:",
        images=[image],
        max_new_tokens=2,
        do_sample=False,
        ignore_eos=True,
        apply_chat_template=False,
    )
    assert result.perf_metrics.get_num_input_tokens() > 225
    assert result.perf_metrics.get_num_generated_tokens() == 2


@pytest.mark.parametrize("tiny_gguf_vlm_model", ["internvl2"], indirect=True)
def test_gguf_internvl_missing_eos_metadata(tiny_gguf_vlm_model, tmp_path):
    from gguf import GGUFReader, GGUFWriter

    language, projector = tiny_gguf_vlm_model
    reader = GGUFReader(language)
    without_eos = tmp_path / "model-without-eos.gguf"
    writer = GGUFWriter(without_eos, reader.fields["general.architecture"].contents(), endianess=reader.endianess)
    for name, field in reader.fields.items():
        if name.startswith("GGUF.") or name in {"general.architecture", "tokenizer.ggml.eos_token_id"}:
            continue
        writer.add_key_value(name, field.contents(), field.types[0], field.types[1] if len(field.types) > 1 else None)
    for tensor in reader.tensors:
        writer.add_tensor(tensor.name, tensor.data, raw_dtype=tensor.tensor_type, tensor_endianess=reader.endianess)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    assert "tokenizer.ggml.eos_token_id" not in GGUFReader(without_eos).fields
    pipeline = genai.VLMPipeline(
        without_eos,
        "CPU",
        mmproj_path=str(projector),
        GGUF_READER="FRONTEND",
        ATTENTION_BACKEND="SDPA",
        **reference_properties(),
    )
    tokenizer = pipeline.get_tokenizer()
    eos_id = tokenizer.get_eos_token_id()
    assert eos_id in pipeline.get_generation_config().stop_token_ids
    assert tokenizer.get_eos_token() == reader.fields["tokenizer.ggml.tokens"].contents(eos_id)
    assert {151643, 151645}.issubset(pipeline.get_generation_config().stop_token_ids)
    image = ov.Tensor(np.random.default_rng(0).integers(0, 256, (1, 24, 24, 3), dtype=np.uint8))
    result = pipeline.generate("Describe.", images=[image], max_new_tokens=2, do_sample=False, ignore_eos=True)
    assert result.perf_metrics.get_num_input_tokens() > 49
    assert result.perf_metrics.get_num_generated_tokens() == 2


@pytest.mark.parametrize("reader", ["LEGACY", "INVALID"])
def test_gguf_vlm_rejects_incompatible_reader(tiny_gguf_vlm_model, reader):
    language, projector = tiny_gguf_vlm_model
    with pytest.raises(RuntimeError, match="GGUF.*reader|GGUF_READER"):
        genai.VLMPipeline(language, "CPU", mmproj_path=str(projector), GGUF_READER=reader)


def test_gguf_vlm_attention_backends_and_chat(gguf_vlm_pipelines):
    image = ov.Tensor(np.random.default_rng(0).integers(0, 256, (1, 48, 64, 3), dtype=np.uint8))
    config = genai.GenerationConfig(max_new_tokens=8, do_sample=False, ignore_eos=True)
    answers = []
    for info in gguf_vlm_pipelines:
        history = genai.ChatHistory()
        for prompt in ("Describe the image.", "Compare it with the previous image."):
            history.append({"role": "user", "content": prompt})
            messages = history.get_messages()
            answer = info.pipeline.generate(history, images=[image], generation_config=config).texts[0]
            assert history.get_messages() == messages
            history.append({"role": "assistant", "content": answer})
        answers.append(history.get_messages())
    assert answers[0] == answers[1]


def test_gguf_vlm_requires_projector(tiny_gguf_vlm_model):
    language, _ = tiny_gguf_vlm_model
    with pytest.raises(RuntimeError, match="mmproj_path"):
        genai.VLMPipeline(language, "CPU")


def test_gguf_vlm_accepts_pathlike_mmproj(tiny_gguf_vlm_model):
    language, projector = tiny_gguf_vlm_model
    pipe = genai.VLMPipeline(
        language,
        "CPU",
        mmproj_path=Path(projector),
        GGUF_READER="FRONTEND",
        **reference_properties(),
    )
    assert pipe is not None


@pytest.mark.parametrize("option", ["prompt_lookup", "adapters_sdpa", "adapters_pa"])
def test_gguf_vlm_language_properties(tiny_gguf_vlm_model, option):
    language, projector = tiny_gguf_vlm_model
    properties = reference_properties()
    properties["ATTENTION_BACKEND"] = "SDPA" if option == "adapters_sdpa" else "PA"
    baseline = genai.VLMPipeline(language, "CPU", mmproj_path=str(projector), **properties)
    properties["adapters"] = genai.AdapterConfig()
    if option == "prompt_lookup":
        properties["prompt_lookup"] = True
    pipe = genai.VLMPipeline(language, "CPU", mmproj_path=str(projector), **properties)
    defaults = pipe.get_generation_config()
    assert defaults.eos_token_id == baseline.get_generation_config().eos_token_id
    assert defaults.stop_token_ids == baseline.get_generation_config().stop_token_ids
    assert defaults.adapters is not None
    image = ov.Tensor(np.random.default_rng(0).integers(0, 256, (1, 48, 64, 3), dtype=np.uint8))
    config = {"max_new_tokens": 8, "do_sample": False, "ignore_eos": True}
    if option == "prompt_lookup":
        config["num_assistant_tokens"] = 3
        config["max_ngram_size"] = 3
    assert (
        pipe.generate("Describe the image.", images=[image], **config).texts
        == baseline.generate("Describe the image.", images=[image], **config).texts
    )


@pytest.mark.parametrize("prompt_lookup", [False, True])
@pytest.mark.parametrize("top_level", ["absent", "empty", "active"])
def test_gguf_vlm_language_adapter_overlay(tiny_gguf_vlm_model, tmp_path, prompt_lookup, top_level):
    from safetensors.numpy import save_file

    language, projector = tiny_gguf_vlm_model
    frontend = ov.frontend.FrontEndManager().load_by_framework("gguf")
    model = frontend.convert(frontend.load(str(language)))
    head = next(
        op for op in model.get_ops() if op.get_type_name() == "MatMul" and "result_output" in op.get_friendly_name()
    )
    vocab_size, hidden_size = head.input(1).get_shape()
    weights = np.zeros((vocab_size, 1), dtype=np.float32)
    weights[1000] = 1000
    weights[1001] = -1000
    adapter_path = tmp_path / "language_adapter.safetensors"
    save_file(
        {
            "base_model.model.logits.lora_A.weight": np.ones((1, hidden_size), dtype=np.float32),
            "base_model.model.logits.lora_B.weight": weights,
        },
        str(adapter_path),
    )
    adapter = genai.AdapterConfig(genai.Adapter(str(adapter_path)), 1.0, genai.AdapterConfig.Mode.MODE_DYNAMIC)
    empty_adapter = genai.AdapterConfig()
    properties = {
        **reference_properties(),
        "ATTENTION_BACKEND": "PA" if prompt_lookup else "SDPA",
        "prompt_lookup": prompt_lookup,
        "mmproj_path": str(projector),
    }
    baseline = genai.VLMPipeline(language, "CPU", **properties)
    active = genai.VLMPipeline(language, "CPU", adapters=adapter, **properties)
    role_adapter = empty_adapter if top_level == "active" else adapter
    if top_level != "absent":
        properties["adapters"] = adapter if top_level == "active" else empty_adapter
    properties["MODEL_PROPERTIES"] = {"language_model": {"adapters": role_adapter}}
    pipe = genai.VLMPipeline(language, "CPU", **properties)
    defaults = pipe.get_generation_config()
    assert defaults.adapters is not None
    assert len(defaults.adapters.get_adapters()) == (0 if top_level == "active" else 1)

    image = ov.Tensor(np.zeros((1, 48, 64, 3), dtype=np.uint8))
    config = {"max_new_tokens": 4, "do_sample": False, "ignore_eos": True}
    if prompt_lookup:
        config.update(num_assistant_tokens=3, max_ngram_size=3)
    without_adapter = baseline.generate("Describe.", images=[image], **config).texts
    with_adapter = active.generate("Describe.", images=[image], **config).texts
    assert with_adapter != without_adapter
    assert pipe.generate("Describe.", images=[image], **config).texts == (
        without_adapter if top_level == "active" else with_adapter
    )
    if top_level != "active":
        assert pipe.generate("Describe.", images=[image], adapters=empty_adapter, **config).texts == without_adapter
        assert pipe.generate("Describe.", images=[image], **config).texts == with_adapter


def test_gguf_vlm_gemma3_chat_cache_after_cancel(tiny_gguf_vlm_model, tmp_path):
    from gguf import GGUFReader, GGUFWriter

    language, projector = tiny_gguf_vlm_model
    test_projector = tmp_path / "projector.gguf"
    # Make the tiny projector image-sensitive.
    reader = GGUFReader(projector)
    writer = GGUFWriter(test_projector, reader.fields["general.architecture"].contents(), endianess=reader.endianess)
    for name, field in reader.fields.items():
        if name.startswith("GGUF.") or name == "general.architecture":
            continue
        writer.add_key_value(name, field.contents(), field.types[0], field.types[1] if len(field.types) > 1 else None)
    for tensor in reader.tensors:
        data = tensor.data
        if tensor.name == "mm.input_projection.weight":
            assert data.shape == (8, 8)
            data = np.eye(8, dtype=data.dtype)
        writer.add_tensor(tensor.name, data, raw_dtype=tensor.tensor_type, tensor_endianess=reader.endianess)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    pipe = genai.VLMPipeline(
        language,
        "CPU",
        mmproj_path=str(test_projector),
        GGUF_READER="FRONTEND",
        ATTENTION_BACKEND="SDPA",
        INFERENCE_NUM_THREADS=2,
        **reference_properties(),
    )
    prompt = "<start_of_image>Describe."
    image = ov.Tensor(np.random.default_rng(42).integers(0, 256, (1, 48, 64, 3), dtype=np.uint8))
    config = dict(max_new_tokens=1, do_sample=True, top_k=8, rng_seed=7, logprobs=1, ignore_eos=True)

    cancelled_image = ov.Tensor(np.zeros((1, 48, 64, 3), dtype=np.uint8))
    next_image = ov.Tensor(np.full((1, 48, 64, 3), 255, dtype=np.uint8))

    def generate_after_optional_cancel(cancel):
        history = genai.ChatHistory([{"role": "user", "content": prompt}])
        first = pipe.generate(history, images=[image], max_new_tokens=1, do_sample=False, ignore_eos=True)
        history.append({"role": "assistant", "content": first.texts[0]})
        if cancel:
            history.append({"role": "user", "content": "Discard."})
            cancelled = pipe.generate(
                history,
                images=[cancelled_image],
                max_new_tokens=8,
                ignore_eos=True,
                streamer=lambda _: genai.StreamingStatus.CANCEL,
            )
            assert cancelled.perf_metrics.get_num_generated_tokens() < 8
            history.pop()
        history.append({"role": "user", "content": "Next."})
        return pipe.generate(history, images=[next_image], **config)

    after_cancel = generate_after_optional_cancel(True)
    without_cancel = generate_after_optional_cancel(False)
    assert after_cancel.texts == without_cancel.texts
    np.testing.assert_allclose(after_cancel.scores, without_cancel.scores, rtol=1e-6, atol=1e-6)


def test_gguf_vlm_gemma3_chat_image_slice_metrics(tiny_gguf_vlm_model):
    language, projector = tiny_gguf_vlm_model
    pipe = genai.VLMPipeline(
        language, "CPU", mmproj_path=str(projector), ATTENTION_BACKEND="SDPA", **reference_properties()
    )
    image = ov.Tensor(np.zeros((1, 48, 64, 3), dtype=np.uint8))
    history = genai.ChatHistory([{"role": "user", "content": "Describe."}])
    config = dict(max_new_tokens=1, do_sample=False, ignore_eos=True)
    first = pipe.generate(history, images=[image], **config)
    assert first.perf_metrics.vlm_raw_metrics.per_image_slice_counts == [1]

    history.append({"role": "assistant", "content": first.texts[0]})
    history.append({"role": "user", "content": "Describe again."})
    second = pipe.generate(history, **config)
    assert second.perf_metrics.vlm_raw_metrics.per_image_slice_counts == []
    assert second.perf_metrics.get_total_image_slice_count() == 0

    history.append({"role": "assistant", "content": second.texts[0]})
    history.append({"role": "user", "content": "Describe the next image."})
    third = pipe.generate(history, images=[image], **config)
    assert third.perf_metrics.vlm_raw_metrics.per_image_slice_counts == [1]

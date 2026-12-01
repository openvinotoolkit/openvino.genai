# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import importlib
import importlib.util
import json
import sys
import types
from pathlib import Path
from unittest.mock import patch

import pytest

IMAGE_TASKS = ("text2img", "img2img", "inpainting", "text-to-image", "image-to-image")
VIDEO_TASKS = ("text2video", "image2video", "text-to-video", "image-to-video")

_OPTIONAL_MODULE_STUBS = {
    "torch": [],
    "numpy": [],
    "librosa": [],
    "soundfile": [],
    "transformers": [
        "AutoTokenizer",
        "AutoModelForCausalLM",
        "AutoProcessor",
        "T5ForConditionalGeneration",
        "BlenderbotForConditionalGeneration",
        "AutoModel",
        "SpeechT5ForTextToSpeech",
        "SpeechT5Processor",
        "SpeechT5HifiGan",
        "AutoModelForSequenceClassification",
    ],
    "diffusers": [],
    "diffusers.pipelines": [
        "DiffusionPipeline",
        "LDMSuperResolutionPipeline",
        "LTXImageToVideoPipeline",
    ],
    "optimum": [],
    "optimum.intel": [],
    "optimum.intel.openvino": [
        "OVModelForCausalLM",
        "OVModelForSeq2SeqLM",
        "OVDiffusionPipeline",
        "OVModelForSpeechSeq2Seq",
        "OVModelForVisualCausalLM",
        "OVPipelineForInpainting",
        "OVPipelineForImage2Image",
        "OVModelForFeatureExtraction",
        "OVModelForTextToSpeechSeq2Seq",
        "OVModelForSequenceClassification",
        "OVPipelineForText2Video",
        "OVModelForMultimodalLM",
        "OVPipelineForImage2Video",
    ],
}


def _make_stub_module(name: str, attrs: list[str]) -> types.ModuleType:
    mod = types.ModuleType(name)
    for attr in attrs:
        setattr(mod, attr, type(attr, (), {}))
    return mod


def _is_available(module_name: str) -> bool:
    top_pkg = module_name.split(".")[0]
    if top_pkg in sys.modules and getattr(sys.modules[top_pkg], "__spec__", None) is None:
        return module_name in sys.modules
    if importlib.util.find_spec(top_pkg) is None:
        return False
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


@pytest.fixture(scope="module")
def llm_bench_modules():
    """Import get_use_case and model_utils, stubbing only missing optional ML dependencies."""
    llm_bench_dir = str(Path(__file__).resolve().parents[1])
    added_to_path = llm_bench_dir not in sys.path
    if added_to_path:
        sys.path.insert(0, llm_bench_dir)

    try:
        if "llm_bench_utils.get_use_case" in sys.modules and "llm_bench_utils.model_utils" in sys.modules:
            yield sys.modules["llm_bench_utils.get_use_case"], sys.modules["llm_bench_utils.model_utils"]
            return

        stubs = {
            name: _make_stub_module(name, attrs)
            for name, attrs in _OPTIONAL_MODULE_STUBS.items()
            if not _is_available(name)
        }
        if stubs:
            # Avoid importing ov_model_classes / tts_utils when heavy runtime packages are absent.
            if "llm_bench_utils.ov_model_classes" not in sys.modules:
                stubs["llm_bench_utils.ov_model_classes"] = _make_stub_module(
                    "llm_bench_utils.ov_model_classes",
                    ["OVMPTModel", "OVLDMSuperResolutionPipeline", "OVChatGLMModel"],
                )
            if "llm_bench_utils.tts_utils" not in sys.modules:
                stubs["llm_bench_utils.tts_utils"] = _make_stub_module(
                    "llm_bench_utils.tts_utils",
                    [
                        "SPEECHT5_SPEAKER_EMB_SHAPE",
                        "KOKORO_SPEAKER_EMB_SHAPE",
                        "is_kokoro_model_id",
                        "get_qwen3_tts_variant",
                    ],
                )
            if "diffusers" in stubs and "diffusers.pipelines" in stubs:
                stubs["diffusers"].pipelines = stubs["diffusers.pipelines"]
            if "optimum" in stubs and "optimum.intel" in stubs:
                stubs["optimum"].intel = stubs["optimum.intel"]
            if "optimum.intel" in stubs and "optimum.intel.openvino" in stubs:
                stubs["optimum.intel"].openvino = stubs["optimum.intel.openvino"]

            with patch.dict(sys.modules, stubs):
                model_utils_mod = importlib.import_module("llm_bench_utils.model_utils")
                get_use_case_mod = importlib.import_module("llm_bench_utils.get_use_case")
        else:
            model_utils_mod = importlib.import_module("llm_bench_utils.model_utils")
            get_use_case_mod = importlib.import_module("llm_bench_utils.get_use_case")

        yield get_use_case_mod, model_utils_mod
    finally:
        if added_to_path and llm_bench_dir in sys.path:
            sys.path.remove(llm_bench_dir)


@pytest.mark.parametrize("task", IMAGE_TASKS)
@pytest.mark.parametrize(
    "model_id, expected_type",
    [
        ("stable-diffusion-v1-5", "stable-diffusion-"),
        ("stable-diffusion", "stable-diffusion"),
    ],
)
def test_get_use_case_by_model_id_image_tasks(llm_bench_modules, model_id, task, expected_type):
    get_use_case_mod, _ = llm_bench_modules
    use_case, model_type = get_use_case_mod.get_use_case_by_model_id(model_id, task=task)
    assert use_case is not None
    assert use_case.task == "image_gen"
    assert model_type == expected_type


@pytest.mark.parametrize("task", VIDEO_TASKS)
@pytest.mark.parametrize("model_id", ["ltx", "ltx-video"])
def test_get_use_case_by_model_id_video_tasks(llm_bench_modules, model_id, task):
    get_use_case_mod, _ = llm_bench_modules
    use_case, model_type = get_use_case_mod.get_use_case_by_model_id(model_id, task=task)
    assert use_case is not None
    assert use_case.task == "video_gen"
    assert model_type == "ltx"


@pytest.mark.parametrize("task", IMAGE_TASKS)
def test_get_model_name_image_tasks(llm_bench_modules, task):
    get_use_case_mod, _ = llm_bench_modules
    use_case, model_type, model_name = get_use_case_mod.get_model_name(Path("/models/stable-diffusion-xl"), task=task)
    assert use_case is not None
    assert use_case.task == "image_gen"
    assert model_type == "stable-diffusion-"
    assert model_name == "stable-diffusion-xl"


@pytest.mark.parametrize("task", VIDEO_TASKS)
def test_get_model_name_video_tasks(llm_bench_modules, task):
    get_use_case_mod, _ = llm_bench_modules
    use_case, model_type, model_name = get_use_case_mod.get_model_name(Path("/models/ltx-video"), task=task)
    assert use_case is not None
    assert use_case.task == "video_gen"
    assert model_type == "ltx"
    assert model_name == "ltx-video"


@pytest.mark.parametrize(
    "cfg_model_type, cli_model_type, expected_use_case",
    [
        ("sdxl", "text-to-image", "image_gen"),
        ("sdxl", "image-to-image", "image_gen"),
        ("sdxl", "image-inpainting", "image_gen"),
        ("ltx", "text-to-video", "video_gen"),
        ("ltx", "image-to-video", "video_gen"),
    ],
)
def test_get_use_case_from_config_json(llm_bench_modules, tmp_path, cfg_model_type, cli_model_type, expected_use_case):
    get_use_case_mod, model_utils_mod = llm_bench_modules
    mapped_task = model_utils_mod.MODEL_TYPE_ON_TASK_MAPPING.get(cli_model_type, cli_model_type)
    model_dir = tmp_path / f"local_{cfg_model_type}_model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({"model_type": cfg_model_type}), encoding="utf-8")

    use_case, model_type, model_name = get_use_case_mod.get_use_case(model_dir, task=mapped_task)
    assert use_case.task == expected_use_case
    assert model_type == cfg_model_type
    assert model_name == model_dir.name


@pytest.mark.parametrize(
    "class_name, task_arg, expected_use_case, expected_model_type",
    [
        ("LTXPipeline", "image-to-video", "video_gen", "LTX"),
        ("StableDiffusionPipeline", "text-to-image", "image_gen", "StableDiffusion"),
    ],
)
def test_get_use_case_from_model_index_json(
    llm_bench_modules, tmp_path, class_name, task_arg, expected_use_case, expected_model_type
):
    get_use_case_mod, _ = llm_bench_modules
    model_dir = tmp_path / f"diffusers_{expected_model_type.lower()}"
    model_dir.mkdir()
    (model_dir / "model_index.json").write_text(json.dumps({"_class_name": class_name}), encoding="utf-8")

    use_case, model_type, model_name = get_use_case_mod.get_use_case(model_dir, task=task_arg)
    assert use_case.task == expected_use_case
    assert model_type == expected_model_type
    assert model_name == model_dir.name


@pytest.mark.parametrize(
    "dir_name, task_arg, expected_use_case, expected_model_type",
    [
        ("stable-diffusion-xl", "text-to-image", "image_gen", "stable-diffusion-"),
        ("ltx-video", "image-to-video", "video_gen", "ltx"),
    ],
)
def test_get_use_case_folder_name_fallback_without_config(
    llm_bench_modules, tmp_path, dir_name, task_arg, expected_use_case, expected_model_type
):
    get_use_case_mod, _ = llm_bench_modules
    model_dir = tmp_path / dir_name
    model_dir.mkdir()

    use_case, model_type, model_name = get_use_case_mod.get_use_case(model_dir, task=task_arg)
    assert use_case.task == expected_use_case
    assert model_type == expected_model_type
    assert model_name == dir_name


@pytest.mark.parametrize(
    "model_id, task, expected_task, expected_type",
    [
        ("llama", "text_gen", "text_gen", "llama"),
        ("llama", "text_gen_chat", "text_gen_chat", "llama"),
        ("whisper", "speech_to_text", "speech_to_text", "whisper"),
        ("llama", None, "text_gen", "llama"),
        ("stable-diffusion-xl", None, "image_gen", "stable-diffusion-"),
        ("ltx", None, "video_gen", "ltx"),
    ],
)
def test_get_use_case_by_model_id_existing_tasks_and_none(
    llm_bench_modules, model_id, task, expected_task, expected_type
):
    get_use_case_mod, _ = llm_bench_modules
    use_case, model_type = get_use_case_mod.get_use_case_by_model_id(model_id, task=task)
    assert use_case is not None
    assert use_case.task == expected_task
    assert model_type == expected_type


def test_get_model_name_existing_task_and_none(llm_bench_modules):
    get_use_case_mod, _ = llm_bench_modules
    use_case, model_type, model_name = get_use_case_mod.get_model_name(
        Path("/models/whisper-tiny"), task="speech_to_text"
    )
    assert use_case is not None
    assert use_case.task == "speech_to_text"
    assert model_type == "whisper"
    assert model_name == "whisper-tiny"

    use_case_none, model_type_none, model_name_none = get_use_case_mod.get_model_name(
        Path("/models/llama-3"), task=None
    )
    assert use_case_none is not None
    assert use_case_none.task == "text_gen"
    assert model_type_none == "llama"
    assert model_name_none == "llama-3"


def test_unknown_task_handling(llm_bench_modules):
    get_use_case_mod, _ = llm_bench_modules
    use_case, model_type, model_name = get_use_case_mod.get_model_name(
        Path("/models/stable-diffusion-xl"), task="unknown-task"
    )
    assert use_case is None
    assert model_type is None
    assert model_name == "stable-diffusion-xl"

    with pytest.raises(KeyError):
        get_use_case_mod.get_use_case_by_model_id("stable-diffusion-v1-5", task="unknown-task")

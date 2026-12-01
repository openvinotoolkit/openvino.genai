# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import importlib
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch


def _make_dummy_module(name, attrs):
    mod = types.ModuleType(name)
    for attr in attrs:
        setattr(mod, attr, type(attr, (), {}))
    return mod


def _import_get_use_case():
    llm_bench_dir = str(Path(__file__).resolve().parents[2] / "tools" / "llm_bench")
    if llm_bench_dir not in sys.path:
        sys.path.insert(0, llm_bench_dir)

    stubs = {}
    optional_deps = {
        "torch": [],
        "numpy": [],
        "librosa": [],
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
        "llm_bench_utils.ov_model_classes": [
            "OVMPTModel",
            "OVLDMSuperResolutionPipeline",
            "OVChatGLMModel",
        ],
        "llm_bench_utils.tts_utils": [
            "SPEECHT5_SPEAKER_EMB_SHAPE",
            "KOKORO_SPEAKER_EMB_SHAPE",
            "is_kokoro_model_id",
            "get_qwen3_tts_variant",
        ],
    }

    for name, attrs in optional_deps.items():
        if name not in sys.modules:
            stubs[name] = _make_dummy_module(name, attrs)

    if "diffusers" in stubs and "diffusers.pipelines" in stubs:
        stubs["diffusers"].pipelines = stubs["diffusers.pipelines"]
    if "optimum" in stubs and "optimum.intel" in stubs:
        stubs["optimum"].intel = stubs["optimum.intel"]
    if "optimum.intel" in stubs and "optimum.intel.openvino" in stubs:
        stubs["optimum.intel"].openvino = stubs["optimum.intel.openvino"]

    with patch.dict(sys.modules, stubs):
        if "llm_bench_utils.get_use_case" in sys.modules:
            return sys.modules["llm_bench_utils.get_use_case"]
        return importlib.import_module("llm_bench_utils.get_use_case")


get_use_case_mod = _import_get_use_case()


class TestGetUseCaseImageAndVideoTasks(unittest.TestCase):
    def test_get_use_case_by_model_id_image_tasks(self):
        for task in ("text2img", "img2img", "inpainting", "text-to-image", "image-to-image"):
            with self.subTest(task=task):
                use_case, model_type = get_use_case_mod.get_use_case_by_model_id("stable-diffusion-v1-5", task=task)
                self.assertIsNotNone(use_case)
                self.assertEqual(use_case.task, "image_gen")
                self.assertEqual(model_type, "stable-diffusion-")

    def test_get_use_case_by_model_id_video_tasks(self):
        for task in ("text2video", "image2video", "text-to-video", "image-to-video"):
            with self.subTest(task=task):
                use_case, model_type = get_use_case_mod.get_use_case_by_model_id("ltx-video", task=task)
                self.assertIsNotNone(use_case)
                self.assertEqual(use_case.task, "video_gen")
                self.assertEqual(model_type, "ltx")

    def test_get_use_case_by_model_id_unknown_task_raises_key_error(self):
        with self.assertRaises(KeyError):
            get_use_case_mod.get_use_case_by_model_id("stable-diffusion-v1-5", task="unknown-task")

    def test_get_model_name_image_and_video_tasks(self):
        use_case, model_type, model_name = get_use_case_mod.get_model_name(
            Path("/models/stable-diffusion-v1-5"), task="text-to-image"
        )
        self.assertIsNotNone(use_case)
        self.assertEqual(use_case.task, "image_gen")
        self.assertEqual(model_type, "stable-diffusion-")
        self.assertEqual(model_name, "stable-diffusion-v1-5")

        for video_task in ("text-to-video", "image-to-video"):
            with self.subTest(task=video_task):
                use_case, model_type, model_name = get_use_case_mod.get_model_name(
                    Path("/models/ltx-video"), task=video_task
                )
                self.assertIsNotNone(use_case)
                self.assertEqual(use_case.task, "video_gen")
                self.assertEqual(model_type, "ltx")
                self.assertEqual(model_name, "ltx-video")


if __name__ == "__main__":
    unittest.main()

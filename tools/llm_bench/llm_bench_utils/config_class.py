# -*- coding: utf-8 -*-
# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
from transformers import AutoTokenizer
from transformers import (
    AutoModelForCausalLM,
    AutoProcessor,
    T5ForConditionalGeneration,
    BlenderbotForConditionalGeneration,
    AutoModel,
    SpeechT5ForTextToSpeech,
    SpeechT5Processor,
    SpeechT5HifiGan,
    AutoModelForSequenceClassification
)
from diffusers.pipelines import DiffusionPipeline, LDMSuperResolutionPipeline, LTXImageToVideoPipeline
from optimum.intel.openvino import (
    OVModelForCausalLM,
    OVModelForSeq2SeqLM,
    OVDiffusionPipeline,
    OVModelForSpeechSeq2Seq,
    OVModelForVisualCausalLM,
    OVPipelineForInpainting,
    OVPipelineForImage2Image,
    OVModelForFeatureExtraction,
    OVModelForTextToSpeechSeq2Seq,
    OVModelForSequenceClassification,
    OVPipelineForText2Video,
)

try:
    from optimum.intel.openvino import OVModelForMultimodalLM
except ImportError:
    OVModelForMultimodalLM = None

try:
    from optimum.intel.openvino import OVPipelineForImage2Video
except ImportError:
    OVPipelineForImage2Video = None
from llm_bench_utils.ov_model_classes import OVMPTModel, OVLDMSuperResolutionPipeline, OVChatGLMModel
from dataclasses import dataclass, field


@dataclass
class UseCase:
    task = ""
    supported_model_types: list[str] = field(default_factory=list)
    model_type: str | None = None
    ov_cls: type | None = None
    pt_cls: type | None = AutoModel
    tokenizer_cls: type = AutoTokenizer


@dataclass
class UseCaseImageGen(UseCase):
    task = "image_gen"
    ov_cls: type | None = OVDiffusionPipeline
    pt_cls: type | None = DiffusionPipeline

    TASK = {
        "text2img": {"name": "text-to-image", "ov_cls": OVDiffusionPipeline},
        "img2img": {"name": "image-to-image", "ov_cls": OVPipelineForImage2Image},
        "inpainting": {"name": "inpainting", "ov_cls": OVPipelineForInpainting},
    }


@dataclass
class UseCaseVideoGen(UseCase):
    task = "video_gen"
    ov_cls: type | None = OVPipelineForText2Video
    pt_cls: type | None = DiffusionPipeline

    TASK = {
        "text2video": {"name": "text-to-video", "ov_cls": OVPipelineForText2Video, "pt_cls": DiffusionPipeline},
        "image2video": {
            "name": "image-to-video",
            "ov_cls": OVPipelineForImage2Video,
            "pt_cls": LTXImageToVideoPipeline,
        },
    }


@dataclass
class UseCaseVLM(UseCase):
    task = "visual_text_gen"
    ov_cls: type | None = OVModelForVisualCausalLM
    pt_cls: type | None = None


@dataclass
class UseCaseVLMChat(UseCaseVLM):
    task = "visual_text_gen_chat"


@dataclass
class UseCaseVLMSpeech2Text(UseCaseVLM):
    task = "speech_to_text"


@dataclass
class UseCaseSpeech2Text(UseCase):
    task = "speech_to_text"
    ov_cls: type | None = OVModelForSpeechSeq2Seq
    pt_cls: type | None = None


@dataclass
class UseCaseForcedAlignment(UseCase):
    task = "forced_alignment"
    ov_cls: type | None = OVModelForSpeechSeq2Seq
    pt_cls: type | None = None


@dataclass
class UseCaseTextGen(UseCase):
    task = "text_gen"
    ov_cls: type | None = OVModelForCausalLM
    pt_cls: type | None = AutoModelForCausalLM


@dataclass
class UseCaseTextGenChat(UseCaseTextGen):
    task = "text_gen_chat"


@dataclass
class UseCaseCodeGen(UseCase):
    task = "code_gen"
    ov_cls: type | None = OVModelForCausalLM
    pt_cls: type | None = AutoModelForCausalLM


@dataclass
class UseCaseImageCls(UseCase):
    task = "image_cls"
    ov_cls: type | None = OVModelForCausalLM
    pt_cls: type | None = AutoModelForCausalLM


@dataclass
class UseCaseLDMSuperResolution(UseCase):
    task = "ldm_super_resolution"
    ov_cls: type | None = OVLDMSuperResolutionPipeline
    pt_cls: type | None = LDMSuperResolutionPipeline


@dataclass
class UseCaseTextEmbeddings(UseCase):
    task = "text_embed"
    ov_cls: type | None = OVModelForFeatureExtraction
    pt_cls: type | None = AutoModel


@dataclass
class UseCaseTextReranker(UseCase):
    task = "text_rerank"
    ov_cls: type | None = OVModelForSequenceClassification
    pt_cls: type | None = AutoModelForSequenceClassification

    DEFAULT_MAX_LENGTH = 200
    DEFAULT_MAX_LENGTH_QWEN = 8192

    def adjust_model_class_by_config(self, config):
        if self.is_qwen_causallm_arch(config):
            self.ov_cls = OVModelForCausalLM
            self.pt_cls = AutoModelForCausalLM

    @staticmethod
    def is_qwen3(config):
        return config.model_type == "qwen3"

    @staticmethod
    def is_qwen_causallm_arch(config):
        return UseCaseTextReranker.is_qwen3(config) and "Qwen3ForCausalLM" in config.architectures

    @staticmethod
    def get_default_max_length(config):
        if UseCaseTextReranker.is_qwen3(config):
            return UseCaseTextReranker.DEFAULT_MAX_LENGTH_QWEN

        return UseCaseTextReranker.DEFAULT_MAX_LENGTH


@dataclass
class UseCaseTextToSpeech(UseCase):
    task = "text_to_speech"
    ov_cls: type | None = OVModelForTextToSpeechSeq2Seq
    pt_cls: type | None = SpeechT5ForTextToSpeech
    tokenizer_cls: type = SpeechT5Processor
    vocoder_cls: type = SpeechT5HifiGan


USE_CASES = {
    "image_gen": [
        UseCaseImageGen(
            ["stable-diffusion-", "ssd-", "tiny-sd", "small-sd", "lcm-", "sdxl", "dreamlike", "flux", "z-image"]
        ),
        UseCaseImageGen(["qwenimage21"], tokenizer_cls=AutoProcessor),
    ],
    "video_gen": [UseCaseVideoGen(["ltx"])],
    "visual_text_gen": [
        UseCaseVLM(
            [
                "llava",
                "llava-next",
                "qwen2-vl",
                "llava-qwen2",
                "internvl-chat",
                "minicpmv",
                "minicpmv4-7",
                "phi3-v",
                "minicpm-v",
                "minicpmo",
                "maira2",
                "qwen2-5-vl",
                "smolvlm",
                "qwen3-vl",
                "qwen3-5",
                "qwen4",
                "qwen4-exp",
                "qwen4-moe",
                "videochat-flash-qwen",
                "gemma4",
                "mistral3",
            ]
        ),
        UseCaseVLM(["qwen3-omni"], ov_cls=OVModelForMultimodalLM),
    ],
    "speech_to_text": [
        UseCaseSpeech2Text(["whisper", "qwen3-asr", "fun-asr", "sense-voice"]),
        UseCaseVLMSpeech2Text(["gemma4"]),
        UseCaseVLMSpeech2Text(["qwen3-omni"], ov_cls=OVModelForMultimodalLM),
    ],
    "forced_alignment": [UseCaseForcedAlignment(["qwen3-forced-aligner"])],
    "image_cls": [UseCaseImageCls(["vit"])],
    "code_gen": [
        UseCaseCodeGen(["codegen", "codegen2", "stable-code"]),
        UseCaseCodeGen(["replit"], ov_cls=OVMPTModel),
        UseCaseCodeGen(["codet5"], ov_cls=OVModelForSeq2SeqLM),
    ],
    "text_gen": [
        UseCaseTextGen(
            [
                "exaone",
                "exaone4",
                "arcee",
                "decoder",
                "falcon",
                "glm",
                "aquila",
                "gpt",
                "gpt-",
                "gpt2",
                "open-llama",
                "openchat",
                "neural-chat",
                "llama",
                "tiny-llama",
                "tinyllama",
                "opt",
                "opt-",
                "pythia",
                "pythia-",
                "stablelm",
                "stablelm-",
                "stable-zephyr-",
                "rocket-",
                "vicuna",
                "dolly",
                "bloom",
                "red-pajama",
                "xgen",
                "longchat",
                "jais",
                "orca-mini",
                "baichuan",
                "qwen",
                "zephyr",
                "mistral",
                "mixtral",
                "phi",
                "phi2-",
                "minicpm",
                "gemma",
                "deci",
                "phi3",
                "internlm",
                "olmo",
                "starcoder",
                "instruct-gpt",
                "granite",
                "granitemoe",
                "gptj",
                "hunyuan",
                "yi-",
                "lfm2",
                "lfm2-moe",
                "afmoe",
            ]
        ),
        UseCaseTextGen(["t5"], ov_cls=OVModelForSeq2SeqLM, pt_cls=T5ForConditionalGeneration),
        UseCaseTextGen(["mpt"], ov_cls=OVMPTModel),
        UseCaseTextGen(["blenderbot"], ov_cls=OVModelForSeq2SeqLM, pt_cls=BlenderbotForConditionalGeneration),
        UseCaseTextGen(["chatglm"], ov_cls=OVChatGLMModel, pt_cls=AutoModel),
    ],
    "text_gen_chat": [
        UseCaseTextGenChat([]),
        UseCaseTextGenChat(["t5"], ov_cls=OVModelForSeq2SeqLM, pt_cls=T5ForConditionalGeneration),
        UseCaseTextGenChat(["mpt"], ov_cls=OVMPTModel),
        UseCaseTextGenChat(["blenderbot"], ov_cls=OVModelForSeq2SeqLM, pt_cls=BlenderbotForConditionalGeneration),
        UseCaseTextGenChat(["chatglm"], ov_cls=OVChatGLMModel, pt_cls=AutoModel),
    ],
    "visual_text_gen_chat": [
        UseCaseVLMChat([]),
        UseCaseVLMChat(["qwen3-omni"], ov_cls=OVModelForMultimodalLM),
    ],
    "ldm_super_resolution": [UseCaseLDMSuperResolution(["ldm-super-resolution"])],
    "text_embed": [UseCaseTextEmbeddings(["qwen3", "qwen3-vl", "bge", "bert", "albert", "roberta", "xlm-roberta"])],
    "text_rerank": [UseCaseTextReranker(["qwen3", "bge", "bert", "albert", "roberta", "xlm-roberta"])],
    "text_to_speech": [
        UseCaseTextToSpeech(["speecht5", "kokoro"]),
        UseCaseTextToSpeech(["qwen3-tts"], tokenizer_cls=AutoProcessor),
        UseCaseTextToSpeech(["qwen3-omni"], ov_cls=OVModelForMultimodalLM, tokenizer_cls=AutoProcessor),
    ],
}

PA_ATTENTION_BACKEND = "PA"

# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import logging

import numpy as np

from ..utils import AUDIO_SAMPLING_RATE, read_model_json

logger = logging.getLogger(__name__)


def is_qwen3_forced_aligner(model_id) -> bool:
    config = read_model_json(model_id, "config.json")
    return isinstance(config, dict) and config.get("model_type") == "qwen3_asr" and "timestamp_token_id" in config


def _import_qwen_asr_aligner():
    try:
        # Importing qwen_asr registers the qwen3_asr config, model and processor with the Auto classes.
        from qwen_asr.inference.qwen3_forced_aligner import Qwen3ForcedAligner, Qwen3ForceAlignProcessor
    except ImportError as error:
        raise ModuleNotFoundError(
            "The `qwen-asr` package is required to evaluate Qwen3-ForcedAligner models. "
            "Install its dependencies with `pip install whowhatbench[qwen3_forced_aligner]` and then the package "
            "itself without dependencies, because its gradio dependency conflicts with the pinned pillow: "
            "`pip install --no-deps qwen-asr==0.0.6`."
        ) from error
    return Qwen3ForcedAligner, Qwen3ForceAlignProcessor


def _check_model(model_id) -> None:
    if not is_qwen3_forced_aligner(model_id):
        raise ValueError(
            f"'{model_id}' is not a Qwen3-ForcedAligner model: --model-type forced-alignment supports "
            "Qwen/Qwen3-ForcedAligner-0.6B and its OpenVINO exports."
        )


def _torch_device(device: str) -> str:
    import torch

    if device.upper().startswith("GPU"):
        if not torch.cuda.is_available():
            raise ValueError("--hf with --device GPU requires a CUDA-enabled PyTorch build; use --device CPU.")
        return "cuda"
    return device.lower()


def _to_words(items):
    return [(item.text, item.start_time, item.end_time) for item in items]


class Qwen3ForcedAlignerHF:
    """Reference PyTorch forced aligner from the qwen-asr package."""

    def __init__(self, model_id, device="CPU", torch_dtype=None) -> None:
        import torch

        Qwen3ForcedAligner, _ = _import_qwen_asr_aligner()
        self.aligner = Qwen3ForcedAligner.from_pretrained(
            str(model_id), dtype=torch_dtype or torch.float32, device_map=_torch_device(device)
        )

    def align(self, audio, transcript: str, language: str):
        audio = np.asarray(audio, dtype=np.float32)
        return _to_words(self.aligner.align((audio, AUDIO_SAMPLING_RATE), transcript, language)[0])


# Keep in sync with tools/llm_bench/wrappers/forced_aligner.py: llm_bench and WWB are installed separately, so the
# Optimum adapter below is duplicated there. Both copies are pinned by a call-sequence test
# (test_optimum_thinker_prefill_call_sequence).
# The Optimum backend runs the split export through optimum-intel internals of _OVModelForQwen3ASR and duck-types the
# PyTorch model that qwen_asr.Qwen3ForcedAligner.align() calls. Checked with optimum-intel 2.3.0 and qwen-asr 0.0.6.
OPTIMUM_SPLIT_EXPORT_METHODS = ("_process_audio_inputs", "_merge_audio_embeddings", "_get_prefill_positions")


def check_optimum_split_export(model):
    if not hasattr(model, "audio_encoder"):
        raise ValueError(
            "Qwen3-ForcedAligner evaluation with Optimum Intel requires the split export "
            "(openvino_audio_encoder_model.xml, openvino_text_embeddings_model.xml, openvino_language_model.xml), "
            "produced by optimum-intel>=2.3.0."
        )
    missing = [name for name in OPTIMUM_SPLIT_EXPORT_METHODS if not callable(getattr(model, name, None))]
    if missing:
        raise ValueError(
            f"The installed optimum-intel {type(model).__name__} lacks {', '.join(missing)}; "
            "Qwen3-ForcedAligner evaluation with Optimum Intel is supported with optimum-intel>=2.3.0."
        )


class _OptimumThinker:
    """Single prefill pass of the Optimum split export (audio encoder, text embeddings, language model)."""

    def __init__(self, model) -> None:
        self.model = model

    def __call__(self, input_ids, attention_mask, input_features, feature_attention_mask, **kwargs):
        import torch

        model = self.model
        inputs_embeds = torch.as_tensor(model.language_model.embed_tokens(input_ids))
        audio_features, audio_feature_lens = model._process_audio_inputs(input_features, feature_attention_mask)
        inputs_embeds = model._merge_audio_embeddings(input_ids, inputs_embeds, audio_features, audio_feature_lens)
        position_ids, _ = model._get_prefill_positions(attention_mask)
        return model.forward(inputs_embeds=inputs_embeds, attention_mask=attention_mask, position_ids=position_ids)


class _OptimumAlignerModel:
    """Exposes the attributes Qwen3ForcedAligner reads from the PyTorch model."""

    def __init__(self, model) -> None:
        import torch

        self.thinker = _OptimumThinker(model)
        self.config = model.config
        self.device = torch.device("cpu")
        self.dtype = torch.float32


class Qwen3ForcedAlignerOptimum:
    def __init__(self, model_id, device="CPU", ov_config=None) -> None:
        from optimum.intel.openvino import OVModelForSpeechSeq2Seq
        from transformers import AutoProcessor

        Qwen3ForcedAligner, Qwen3ForceAlignProcessor = _import_qwen_asr_aligner()
        model = OVModelForSpeechSeq2Seq.from_pretrained(model_id, device=device, ov_config=ov_config)
        check_optimum_split_export(model)
        processor = AutoProcessor.from_pretrained(str(model_id), fix_mistral_regex=True)
        # Reuse the qwen-asr pre- and post-processing so only the inference backend differs from the reference.
        self.aligner = Qwen3ForcedAligner(_OptimumAlignerModel(model), processor, Qwen3ForceAlignProcessor())

    def align(self, audio, transcript: str, language: str):
        audio = np.asarray(audio, dtype=np.float32)
        return _to_words(self.aligner.align((audio, AUDIO_SAMPLING_RATE), transcript, language)[0])


class Qwen3ForcedAlignerGenAI:
    def __init__(self, model_id, device="CPU", ov_config=None) -> None:
        import openvino_genai

        self.aligner = openvino_genai.ASRForcedAligner(str(model_id), device.upper(), **(ov_config or {}))

    def align(self, audio, transcript: str, language: str):
        words = self.aligner.align(np.asarray(audio, dtype=np.float32).tolist(), transcript, language=language)
        return [(word.text, word.start_ts, word.end_ts) for word in words]


def load_forced_aligner(model_id, device="CPU", ov_config=None, use_hf=False, use_genai=False, torch_dtype=None):
    _check_model(model_id)
    if use_hf:
        logger.info("Using qwen-asr Qwen3ForcedAligner API")
        return Qwen3ForcedAlignerHF(model_id, device, torch_dtype)
    if use_genai:
        logger.info("Using OpenVINO GenAI ASRForcedAligner API")
        return Qwen3ForcedAlignerGenAI(model_id, device, ov_config)
    logger.info("Using Optimum Intel API")
    return Qwen3ForcedAlignerOptimum(model_id, device, ov_config)

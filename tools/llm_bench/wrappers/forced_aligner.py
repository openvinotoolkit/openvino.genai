# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000


def is_qwen3_forced_aligner_config(config: dict) -> bool:
    return isinstance(config, dict) and config.get("model_type") == "qwen3_asr" and "timestamp_token_id" in config


def check_qwen3_forced_aligner(model_path) -> None:
    config_path = Path(model_path) / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else None
    if not is_qwen3_forced_aligner_config(config):
        raise RuntimeError(f"==Failure ==: {model_path} is not a Qwen3-ForcedAligner model")


def import_qwen_asr_aligner():
    try:
        # Importing qwen_asr registers the qwen3_asr config, model and processor with the Auto classes.
        from qwen_asr.inference.qwen3_forced_aligner import Qwen3ForcedAligner, Qwen3ForceAlignProcessor
    except ImportError as exc:
        raise ImportError(
            "The 'qwen-asr' package is required for Qwen3-ForcedAligner inference. "
            "Install its dependencies and then the package itself without dependencies, because its gradio "
            "dependency conflicts with the pinned pillow: "
            "'pip install transformers==4.57.6 accelerate==1.12.0 nagisa==0.2.11 soynlp==0.0.493' "
            "and 'pip install --no-deps qwen-asr==0.0.6' (see the Forced Alignment models section of "
            "tools/llm_bench/README.md)."
        ) from exc
    return Qwen3ForcedAligner, Qwen3ForceAlignProcessor


# Keep in sync with tools/who_what_benchmark/whowhatbench/speech_recognition_model_wrappers/forced_aligner_wrappers.py:
# llm_bench and WWB are installed separately, so the Optimum adapter below is duplicated there. Both copies are pinned
# by a call-sequence test (test_optimum_thinker_prefill_call_sequence).
# The Optimum backend runs the split export through optimum-intel internals of _OVModelForQwen3ASR and duck-types the
# PyTorch model that qwen_asr.Qwen3ForcedAligner.align() calls. Checked with optimum-intel 2.3.0 and qwen-asr 0.0.6.
OPTIMUM_SPLIT_EXPORT_METHODS = ("_process_audio_inputs", "_merge_audio_embeddings", "_get_prefill_positions")


def check_optimum_split_export(model):
    if not hasattr(model, "audio_encoder"):
        raise RuntimeError(
            "Qwen3-ForcedAligner benchmarking with Optimum Intel requires the split export "
            "(openvino_audio_encoder_model.xml, openvino_text_embeddings_model.xml, openvino_language_model.xml), "
            "produced by optimum-intel>=2.3.0."
        )
    missing = [name for name in OPTIMUM_SPLIT_EXPORT_METHODS if not callable(getattr(model, name, None))]
    if missing:
        raise RuntimeError(
            f"The installed optimum-intel {type(model).__name__} lacks {', '.join(missing)}; "
            "Qwen3-ForcedAligner benchmarking with Optimum Intel is supported with optimum-intel>=2.3.0."
        )


class _OptimumThinker:
    """Single prefill pass of the Optimum split export (audio encoder, text embeddings, language model)."""

    def __init__(self, model):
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

    def __init__(self, model):
        import torch

        self.thinker = _OptimumThinker(model)
        self.config = model.config
        self.device = torch.device("cpu")
        self.dtype = torch.float32


class Qwen3ForcedAlignerQwenASR:
    """Runs qwen-asr Qwen3ForcedAligner pre- and post-processing around a PyTorch or Optimum Intel model."""

    def __init__(self, aligner):
        self.aligner = aligner

    @classmethod
    def from_optimum(cls, ov_model, model_path):
        from transformers import AutoProcessor

        check_optimum_split_export(ov_model)
        Qwen3ForcedAligner, Qwen3ForceAlignProcessor = import_qwen_asr_aligner()
        processor = AutoProcessor.from_pretrained(str(model_path), fix_mistral_regex=True)
        return cls(Qwen3ForcedAligner(_OptimumAlignerModel(ov_model), processor, Qwen3ForceAlignProcessor()))

    @classmethod
    def from_pretrained(cls, model_path, **kwargs):
        Qwen3ForcedAligner, _ = import_qwen_asr_aligner()
        return cls(Qwen3ForcedAligner.from_pretrained(str(model_path), **kwargs))

    @staticmethod
    def prepare_audio(audio):
        return np.asarray(audio, dtype=np.float32)

    def align(self, audio, transcript, language):
        items = self.aligner.align((audio, SAMPLE_RATE), transcript, language)[0]
        return [(item.text, item.start_time, item.end_time) for item in items]


class Qwen3ForcedAlignerGenAI:
    def __init__(self, aligner):
        self.aligner = aligner

    @staticmethod
    def prepare_audio(audio):
        return np.asarray(audio, dtype=np.float32).tolist()

    def align(self, audio, transcript, language):
        words = self.aligner.align(audio, transcript, language=language)
        return [(word.text, round(word.start_ts, 3), round(word.end_ts, 3)) for word in words]

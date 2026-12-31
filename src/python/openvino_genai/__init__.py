# Copyright (C) 2024-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""openvino genai module namespace, exposing pipelines and configs to create these pipelines."""

import os

import openvino  # add_dll_directory for openvino lib

if hasattr(os, "add_dll_directory"):
    os.add_dll_directory(os.path.dirname(__file__))

from .py_openvino_genai import (
    DecodedResults,
    EncodedResults,
    RawPerfMetrics,
    PerfMetrics,
    StreamerBase,
    OmniSpeechStreamerBase,
    get_version,
    StreamingStatus,
    TextStreamer,
    TokenLogprobs,
    TextParserStreamer,
)

from .py_openvino_genai import (
    Parser,
    VLLMParserWrapper,
    ReasoningParser,
    DeepSeekR1ReasoningParser,
    Phi4ReasoningParser,
    Llama3JsonToolParser,
    Llama3PythonicToolParser,
    IncrementalParser,
    ReasoningIncrementalParser,
    DeepSeekR1ReasoningIncrementalParser,
    Phi4ReasoningIncrementalParser,
)

__version__ = get_version()

# VLM pipeline

from .py_openvino_genai import (
    VLMPipeline,
    VLMPipelineBase,
    VLMDecodedResults,
    VideoMetadata,
)

# Omni pipeline (Qwen3-Omni, LFM3-Omni text + speech)

from .py_openvino_genai import (
    OmniDecodedResults,
    OmniPipeline,
    OmniStreamerBase,
    OmniTalkerSpeechConfig,
    OmniTextSourceBase,
    SpeechOutputMode,
    Talker,
    TalkerBase,
    TalkerPerfMetrics,
    TalkerResults,
)

# LLM pipeline
from .py_openvino_genai import (
    LLMPipeline,
    draft_model,
)

# Guard
from .py_openvino_genai import (
    GenerativeGuardSpec,
    Guard,
    GuardConfig,
    GuardPromptMode,
    GuardReport,
    GuardScope,
    GuardVerdict,
    GuardViolationAction,
    GuardViolationError,
)

# LoRA
from .py_openvino_genai import Adapter, AdapterConfig

# Lookahead expert scheduling for MoE models
from .py_openvino_genai import LESPredictor

# Generation config
from .py_openvino_genai import (
    GenerationConfig,
    ReasoningConfig,
    StructuralTagItem,
    StructuralTagsConfig,
    StructuredOutputConfig,
    StopCriteria,
)

# Chat history
from .py_openvino_genai import ChatHistory

# Tokenizers
from .py_openvino_genai import GGUFTokenizer, TokenizedInputs, Tokenizer

# ASR pipeline
from .py_openvino_genai import (
    ASRDecodedResultChunk,
    ASRDecodedResults,
    ASRForcedAligner,
    ASRGenerationConfig,
    ASRPerfMetrics,
    ASRPipeline,
    ASRRawPerfMetrics,
    ASRStreamingConfig,
    ASRStreamingResult,
    ASRStreamingSession,
    WhisperGenerationConfig,
    WhisperPipeline,
    WhisperRawPerfMetrics,
    WhisperPerfMetrics,
    WhisperWordTiming,
)

# Image generation
from .py_openvino_genai import (
    CLIPTextModel,
    CLIPTextModelWithProjection,
    Gemma3TextEncoder,
    Qwen3TextEncoder,
    Qwen2_5_VLForConditionalGeneration,
    Qwen3VLForConditionalGeneration,
    QwenImageTransformer2DModel,
    QwenImage21Transformer2DModel,
    T5EncoderModel,
    UNet2DConditionModel,
    Flux2Transformer2DModel,
    FluxTransformer2DModel,
    ZImageTransformer2DModel,
    SD3Transformer2DModel,
    AutoencoderKL,
    Text2ImagePipeline,
    Image2ImagePipeline,
    InpaintingPipeline,
    Scheduler,
    ImageGenerationConfig,
    Generator,
    CppStdGenerator,
    TorchGenerator,
    ImageGenerationPerfMetrics,
    RawImageGenerationPerfMetrics,
    TaylorSeerCacheConfig,
)

# Video generation
from .py_openvino_genai import (
    LTXVideoTransformer3DModel,
    AutoencoderKLLTXVideo,
    LTX2VideoTransformer3DModel,
    AutoencoderKLLTX2Video,
    AutoencoderKLLTX2Audio,
    LTX2TextConnectors,
    LTX2Vocoder,
    Image2VideoPipeline,
    Text2VideoPipeline,
    VideoGenerationConfig,
    VideoGenerationResult,
    VideoGenerationPerfMetrics,
)

# Continuous batching
from .py_openvino_genai import (
    ContinuousBatchingPipeline,
    GenerationFinishReason,
    GenerationHandle,
    GenerationResult,
    GenerationStatus,
    SchedulerConfig,
    CacheEvictionConfig,
    AggregationMode,
    SparseAttentionMode,
    SparseAttentionConfig,
    KVCrushAnchorPointMode,
    KVCrushConfig,
)

# RAG
from .py_openvino_genai import EmbedResult, EmbeddingPipeline, TextEmbeddingPipeline, TextRerankPipeline

# Classification pipeline
from .py_openvino_genai import (
    ClassificationActivation,
    ClassificationPipeline,
    ClassificationResult,
)

# Speech generation
from .py_openvino_genai import (
    SpeechGenerationConfig,
    SpeechGenerationPerfMetrics,
    Text2SpeechDecodedResults,
    Text2SpeechPipeline,
)

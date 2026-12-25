# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import argparse
import difflib
import io
import json
import numpy as np
import logging
import os
from pathlib import Path
from itertools import islice, zip_longest

from transformers import AutoTokenizer, AutoProcessor, AutoConfig, PretrainedConfig
import openvino as ov

import pandas as pd
from PIL import Image
from datasets import load_dataset
from typing import Any, Optional

from whowhatbench.model_loaders import TORCH_DTYPES, load_model
from whowhatbench import EVALUATOR_REGISTRY
from whowhatbench.utils import fix_phi3_v_eos_token_id, patch_transformers_gguf_support
from whowhatbench.chat_visualtext_evaluator import VisualTextChatInput
from whowhatbench.utils import (
    get_json_config,
    load_audio_dataset,
    load_reranking_csv,
    load_video_prompts,
    read_json_dataset,
    resolve_json_dataset_path,
)
from whowhatbench.artifacts_manager import Metrics

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Used when --base-model is given without --gt-data
DEFAULT_GT_DATA = "gt_data.csv"

# Supported keys for --sd-generation-config and their expected Python types.
# When updating this dict, also update the CLI help string for --sd-generation-config below to keep them consistent.
SD_GENERATION_CONFIG_SUPPORTED_KEYS = {
    "num_assistant_tokens": int,
    "assistant_confidence_threshold": float,
    "branching_factor": int,
    "tree_depth": int,
}


def _validate_sd_config_value(key, value, expected_type):
    """Validate a value from --sd-generation-config. Reject bool/str for numeric keys."""
    if isinstance(value, bool):
        raise ValueError(f"'{key}' in --sd-generation-config must be a {expected_type.__name__}, got bool")
    if not isinstance(value, (int, float)):
        raise ValueError(
            f"'{key}' in --sd-generation-config must be a {expected_type.__name__}, got {type(value).__name__}"
        )
    if expected_type is int and isinstance(value, float) and not value.is_integer():
        raise ValueError(f"'{key}' in --sd-generation-config must be an integer, got {value}")
    return expected_type(value)


def pruning_ratio_type(value: str) -> int:
    ivalue = int(value)
    if ivalue < 0 or ivalue > 100:
        raise argparse.ArgumentTypeError(f"pruning_ratio must be between 0 and 100, got {value}")
    return ivalue


def relevance_weight_type(value: str) -> float:
    fvalue = float(value)
    if not 0.0 <= fvalue <= 1.0:
        raise argparse.ArgumentTypeError(f"relevance_weight must be between 0 and 1, got {value}")
    return fvalue


def positive_integer(value: str) -> int:
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("Minimum input value is 1")
    return value


class NewlineHelpFormatter(argparse.HelpFormatter):
    def _split_lines(self, text, width):
        lines = []
        for line in text.splitlines():
            lines.extend(super()._split_lines(line, width))
        return lines


def parse_args():
    parser = argparse.ArgumentParser(
        prog="WWB CLI",
        description="This script generates answers for questions from csv file",
        formatter_class=NewlineHelpFormatter,
    )

    text_def_dataset_group = parser.add_mutually_exclusive_group()

    parser.add_argument(
        "--base-model",
        default=None,
        help="Model for ground truth generation.",
    )
    parser.add_argument(
        "--target-model",
        default=None,
        help="Model to compare against the base_model. Usually it is compressed, quantized version of base_model.",
    )
    parser.add_argument(
        "--tokenizer",
        default=None,
        help="Tokenizer for divergency metric. If not provided, it will be load from base_model or target_model.",
    )
    parser.add_argument(
        "--omit-chat-template",
        action="store_true",
        help="Do not apply the default chat template if it's present for LLMs."
        " The flag is ignored for VLMs because they depend on the chat template to merge images and text.",
    )
    parser.add_argument(
        "--chat-template-source",
        type=str,
        default=None,
        help=(
            "Optional per-model chat template override for text-agent/visual-text-agent. "
            "Supports: local .jinja file path, direct http(s) URL, or HuggingFace model id/tokenizer source."
        ),
    )
    parser.add_argument(
        "--gt-data",
        default=None,
        help=(
            "CSV file for ground truth outputs. If --base-model is provided, this file will be generated/"
            "overwritten with --base-model evaluation (default: gt_data.csv in the current directory). "
            "If --base-model is not provided, the file must exist."
        ),
    )
    parser.add_argument(
        "--target-data",
        default=None,
        help="CSV file containing outputs from target model. If defined and exists then --target-model will not used."
        " If the files does not exist, it will be generated by --target-model evaluation.",
    )
    parser.add_argument(
        "--model-type",
        type=str,
        choices=[
            "text",
            "text-agent",
            "text-chat",
            "text-to-image",
            "text-to-video",
            "image-to-video",
            "speech-generation",
            "visual-text",
            "visual-text-agent",
            "visual-text-chat",
            "visual-text-only",
            "visual-video-text",
            "image-to-image",
            "multi-image-to-image",
            "image-inpainting",
            "text-embedding",
            "image-embedding",
            "video-embedding",
            "text-reranking",
            "speech-recognition",
        ],
        default="text",
        help="Indicates the model type:\n"
        "text - for causal text generation, \n"
        "text-agent - for agent-style JSON messages/tools datasets, \n"
        "text-chat - for causal text generation in chat mode, \n"
        "visual-text - for Visual Language Models with image inputs, \n"
        "visual-text-agent - for agent-style JSON messages/tools datasets evaluated with VLM backends, \n"
        "visual-text-chat - for Visual Language Models with image inputs in chat mode, \n"
        "visual-text-only - for validating Visual Language Models with text-only prompts (no images/video), \n"
        "visual-video-text - for Visual Language Models with video inputs, \n"
        "text-to-image - for image generation, \n"
        "image-to-image - for image generation based on image and prompt, \n"
        "multi-image-to-image - for image generation based on multiple images and a prompt, \n"
        "image-inpainting - for image generation based on image, mask and prompt, \n"
        "text-to-video - for video generation, \n"
        "image-to-video - for video generation conditioned on an input image and prompt, \n"
        "text-reranking - for reranking a list of texts based on relevance to query, \n"
        "text-embedding - for creation of embedding for a list of texts, \n"
        "image-embedding - for creation of embedding for a list of texts and images, \n"
        "video-embedding - for creation of embedding for a list of texts and videos, \n"
        "speech-generation - for text to speech generation, \n"
        "speech-recognition - for speech to text generation, with native ASR models (FunASR, Whisper) "
        "or audio-capable multimodal models",
    )
    parser.add_argument(
        "--data-encoder",
        type=str,
        default="sentence-transformers/all-mpnet-base-v2",
        help="Model for measurement of similarity between base_model and target_model."
        " By default it is sentence-transformers/all-mpnet-base-v2,"
        " but for Chinese LLMs, better to use sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Dataset source. For non-agent model types, this is passed to datasets.load_dataset "
        "as path,name (for example wikitext,wikitext-2-v1) and must follow Hugging Face datasets semantics. "
        "Image-to-image, text-chat, and visual-text-chat model types also accept local .json/.jsonl or .csv files "
        "(multi-turn conversations in JSON/JSONL or tabular CSV with optional conversation_id/chat_id and images). "
        "For text-agent and visual-text-agent, this should be a local .json/.jsonl file with "
        "messages/tools records. For text-reranking, this can be a local .csv file with 'query' and 'passages' "
        "columns, where 'passages' is a JSON list of strings. If not provided, built-in defaults are used.",
    )
    parser.add_argument(
        "--dataset-field",
        type=str,
        default=None,
        help="Field name used as prompts for non-agent datasets loaded via datasets.load_dataset "
        "(for example question or context in squad). Defaults to 'text' for prompt-based tasks "
        "(falling back to standard conversation fields for text-chat/visual-text-chat) "
        "and to the audio column for speech-recognition. Will be used only if dataset is defined. "
        "Ignored for text-agent/visual-text-agent JSON datasets.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default=None,
        help="Dataset split for non-agent datasets (for example train, validation, train[:32]). "
        "Will be used only if dataset is defined. "
        "Ignored for text-agent/visual-text-agent local JSON/JSONL datasets.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="wwb_output",
        help="Directory name for saving the per sample comparison and metrics in CSV files. Defaults to 'wwb_output'.",
    )
    parser.add_argument(
        "--num-samples",
        type=positive_integer,
        default=None,
        help="Maximum number of prompts to use from dataset",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print results and their difference",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="CPU",
        help="Device to run the model, e.g. 'CPU', 'GPU'.",
    )
    parser.add_argument(
        "--ov-config",
        type=str,
        default=None,
        help="""Path to the JSON file that contains OpenVINO Runtime configuration. Or a JSON string of the configuration. \n
        Example for OpenVINO: {"INFERENCE_PRECISION_HINT": "f32", "KV_CACHE_PRECISION": "f32", "DYNAMIC_QUANTIZATION_GROUP_SIZE": 0} \n
        Additional option for OpenVINO GenAI: {"ATTENTION_BACKEND": "SDPA"} \n
        Example of setting option via string in Linux/Windows cmd: "{\\"ATTENTION_BACKEND\\": \\"SDPA\\"}" \n
        Example of setting option via string in PowerShell: '{\\"ATTENTION_BACKEND\\": \\"SDPA\\"}' """,
    )
    parser.add_argument(
        "--language",
        type=str,
        choices=["en", "cn"],
        default="en",
        help="Used to select default prompts based on the primary model language, e.g. 'en', 'cn'.",
    )
    parser.add_argument(
        "--hf",
        action="store_true",
        help="Use AutoModelForCausalLM from transformers library to instantiate the model.",
    )
    parser.add_argument(
        "--torch-dtype",
        choices=TORCH_DTYPES,
        help="PyTorch weight dtype with --hf. If omitted, the model-specific default is used.",
    )
    parser.add_argument(
        "--genai",
        action="store_true",
        help="Use LLMPipeline from transformers library to instantiate the model.",
    )
    parser.add_argument(
        "--cb-config",
        type=str,
        default=None,
        help="Path to the JSON file that contains SchedulerConfig for Continuous Batching Pipeline"
        "of OpenVINO GenAI API. Or a JSON string of SchedulerConfig.",
    )
    parser.add_argument(
        "--llamacpp",
        action="store_true",
        help="Use llama-cpp-python to instantiate the model.",
    )
    parser.add_argument(
        "--llamacpp-chat",
        action="store_true",
        help="Use llama.cpp chat-completions API for model-type 'text'.",
    )
    parser.add_argument(
        "--llamacpp-n-ctx",
        type=positive_integer,
        default=None,
        help="Context window size for llama.cpp backend in model-type 'text' (default: 8192 with --llamacpp).",
    )
    parser.add_argument(
        "--image-size",
        type=positive_integer,
        default=None,
        help="Defines a square image resolution for text-to-image and multi-image-to-image. "
        "For multi-image-to-image, it overrides the per-sample width and height; samples without them use "
        f"{EVALUATOR_REGISTRY['multi-image-to-image'].DEFAULT_IMAGE_SIZE}.",
    )
    parser.add_argument(
        "--num-inference-steps",
        type=int,
        default=None,
        help="Defines the number of denoising steps for image and video generation.",
    )
    parser.add_argument(
        "--decode-timestep",
        type=float,
        default=None,
        help="Text-to-video/image-to-video specific parameter that defines the timestep conditioning value passed to the VAE decoder.",
    )
    parser.add_argument(
        "--decode-noise-scale",
        type=float,
        default=None,
        help="Text-to-video/image-to-video specific parameter that defines the noise interpolation factor applied before VAE decoding.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Text-to-image specific parameter that defines the seed value.",
    )
    parser.add_argument(
        "--taylorseer-config",
        type=str,
        default=None,
        help="Path to a JSON file/string with TaylorSeer configuration for GenAI text-to-image/video pipelines. "
        "Supported keys: 'cache_interval', 'disable_cache_before_step', 'disable_cache_after_step'. "
        "All keys are optional; defaults are used if not provided. "
        "If the pipeline enables caching by default, pass '{\"disable_cache_after_step\": 0}' to disable it.",
    )
    parser.add_argument(
        "--from-onnx",
        action="store_true",
        help="If True, the model will be loaded from ONNX format. It's converted to OpenVINO format in runtime.",
    )
    parser.add_argument(
        "--adapters",
        type=str,
        nargs='*',
        default=None,
        help="LoRA adapters. Supported for Text Generation and Image Generation pipelines.",
    )
    parser.add_argument(
        "--alphas",
        type=float,
        nargs='*',
        default=None,
        help="Weights for LoRA adapters.",
    )
    text_def_dataset_group.add_argument(
        "--long-prompt",
        action='store_true',
        help="LLMPipeline specific parameter that defines the use of a long context prompt. \n"
        "Deprecated. Kept for backward compatibility, long prompts are used by default.",
    )
    text_def_dataset_group.add_argument(
        "--short-prompt",
        action="store_true",
        help="LLMPipeline specific parameter that defines the use of a short context prompt.",
    )
    parser.add_argument(
        "--empty_adapters",
        action="store_true",
        help="Inference with empty adapters. Applicable for GenAI only.",
    )
    parser.add_argument(
        "--embeds_pooling_type",
        choices=["cls", "mean", "last_token"],
        default=None,
        help="Pooling type CLS or MEAN for encoders, LAST_TOKEN for decoders. "
             "Different post-processing is applied depending on the padding side. Applicable only for text embeddings")
    parser.add_argument(
        "--embeds_normalize",
        action="store_true",
        help="Normalize embeddings. Applicable only for text embeddings")
    parser.add_argument(
        "--embeds_padding_side",
        choices=["left", "right"],
        default=None,
        help="Side to use for padding 'left' or 'right'. Applicable only for text embeddings")
    parser.add_argument(
        "--embeds_batch_size",
        type=int,
        default=None,
        help="Batch size value. Applicable only for text embeddings")
    parser.add_argument(
        "--rag-config",
        type=str,
        default=None,
        help="Path to the JSON file with config for Embedding/Reranker Pipeline")
    parser.add_argument(
        "--gguf-file",
        type=str,
        default=None,
        help="Path to GGUF model file for tokenizer loading. \n"
        "If the base/target model is a local path, gguf-file should be just the filename (e.g., 'model.gguf'). \n"
        "If the base/target model is a HuggingFace model ID, gguf-file should be a relative path.",
    )
    parser.add_argument(
        "--les-predictor",
        type=str,
        default=None,
        help="Path to the LES (lookahead expert scheduling) predictor file (.safetensors) of a Mixture-of-Experts "
        "model. GenAI text models only (--genai, model types text, text-agent, text-chat). The GPU uses it with MoE "
        "offloading (e.g. --ov-config with OFFLOAD_RATIO) to prefetch the experts of the next MoE "
        "layer; it does not change the generated text, and devices without LES support ignore it.",
    )
    parser.add_argument(
        "--draft-model",
        default=None,
        help="Path to draft model folder including IR files for Speculative decoding generation.",
    )
    parser.add_argument(
        "--draft-device",
        type=str,
        default=None,
        help="Inference device for Speculative decoding of draft model, e.g. 'CPU', 'GPU'.",
    )
    parser.add_argument(
        "--draft-cb-config",
        type=str,
        default=None,
        help="Path to file with Continuous Batching Scheduler settings or dict for Speculative decoding of draft model",
    )
    parser.add_argument(
        "--num-assistant-tokens",
        type=int,
        default=None,
        help="[DEPRECATED, will be removed soon. Please use --sd-generation-config instead.] "
        "Config option num_assistant_tokens for Speculative decoding and Prompt Lookup decoding.",
    )
    parser.add_argument(
        "--assistant-confidence-threshold",
        type=float,
        default=None,
        help="[DEPRECATED, will be removed soon. Please use --sd-generation-config instead.] "
        "Config option assistant_confidence_threshold for Speculative decoding.",
    )
    parser.add_argument(
        "--image-dir",
        type=str,
        default=None,
        help="Directory holding conditioning images for image-to-image or image-to-video generation. Relative filenames in the "
        "test data's 'images'/'image' column are resolved against it. Not needed for the default dataset.",
    )
    parser.add_argument(
        "--video-frames-num",
        type=int,
        default=None,
        help="For Visual Language Models with video inputs - the number of frames that will be taken from video for input, "
        "the frames will be taken evenly across the entire length. "
        "For Text-to-video - the number of frames, which will be generated by model.",
    )
    parser.add_argument(
        "--speaker_embeddings",
        type=str,
        default=None,
        help="Optional path to .bin or .npy float32 speaker embedding file for text-to-speech generation. \n"
        "If using SpeechT5 TTS model with HF/Optimum, WWB downloads "
        "Xenova/cmu-arctic-xvectors-extracted/cmu_us_slt_arctic-wav-arctic_a0508.bin automatically. "
        "For GenAI, this is the default speaker embedding that is compiled into the runtime. \n"
        "For Kokoro, when using optimum or genai modes, this parameter is supported for specifying path "
        "to a <voice>.bin file, but it is recommended to instead use --speech-voice parameter.",
    )
    parser.add_argument(
        "--speech-language",
        type=str,
        default="",
        help="Speech-generation language. For Qwen3 this can be values such as English, Chinese, or Auto. "
        "For Kokoro this can be values such as en-us, en-gb, es, fr-fr, hi, it, pt-br, ja, or zh."
        "For speech-recognition: the language forced during transcription, in the form the model expects. "
        "FunASR takes a code such as 'en', 'zh' or 'ja' and defaults to 'en'; Whisper takes a code such as 'en' "
        "and detects the language from the audio when unset; audio VLMs take a name such as "
        "'English' or 'Japanese' and default to 'English'.",
    )
    parser.add_argument(
        "--speech-voice",
        type=str,
        default="",
        help="Speech-generation voice name (for example, af_heart for Kokoro or Ethan for Qwen3-Omni). \n"
        "For SpeechT5, please use --speaker_embeddings parameter to specify the voice. "
        "If omitted, WWB uses the model-specific default speaker/voice.",
    )
    parser.add_argument(
        "--speech-instruct",
        type=str,
        default="",
        help="Optional natural-language style instruction for Qwen3 CustomVoice and VoiceDesign.",
    )
    parser.add_argument(
        "--speech-ref-audio",
        type=str,
        default="",
        help="Optional reference wav path for Qwen3 Base voice-clone generation.",
    )
    parser.add_argument(
        "--speech-ref-text",
        type=str,
        default="",
        help="Optional reference transcript text for Qwen3 Base voice-clone generation.",
    )
    parser.add_argument(
        "--tts-eval-whisper-model",
        type=str,
        default="base.en",
        help="whisper model name for TTS similarity content scoring.",
    )
    parser.add_argument(
        "--vocoder_path",
        type=str,
        default=None,
        help="Path to vocoder for text-to-speech scenarios.",
    )
    parser.add_argument(
        "--pruning_ratio",
        type=pruning_ratio_type,
        default=None,
        required=False,
        help="Percentage of visual tokens to prune (valid range: 0-100). If this option is not provided, pruning is disabled.",
    )
    parser.add_argument(
        "--relevance_weight",
        type=relevance_weight_type,
        default=None,
        required=False,
        help="Float value from 0 to 1, control the trade-off between diversity and relevance for visual tokens pruning, "
        "a value of 0 disables relevance weighting, while higher values (up to 1.0) emphasize relevance, "
        "making pruning more conservative on borderline tokens.",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=positive_integer,
        default=128,
        required=False,
        help="Max numbers of tokens to generate, excluding the number of tokens in the prompt; the value must be greater than 0.",
    )
    parser.add_argument(
        "--sd-generation-config",
        type=str,
        default=None,
        help="Path to JSON file or JSON string with speculative decoding generation config parameters. "
        "Supported keys:\n"
        "  - num_assistant_tokens (int): number of draft candidate tokens submitted to the target model per step.\n"
        "  - assistant_confidence_threshold (float): draft-model confidence threshold for dynamic SD (0.0 disables).\n"
        "  - branching_factor (int): EAGLE3 Top-K number of branches at each level of the candidate tree.\n"
        "  - tree_depth (int): EAGLE3 Top-K lookahead depth of the candidate tree.\n"
        "Any other keys will be ignored with a warning. "
        'Example: \'{"num_assistant_tokens": 10, "branching_factor": 4, "tree_depth": 3}\'',
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        choices=[
            Metrics.SIMILARITY.value,
            Metrics.DIVERGENCY.value,
            Metrics.KL_DIVERGENCY.value,
            Metrics.TOKEN_SIMILARITY.value,
        ],
        required=False,
        default=[Metrics.SIMILARITY.value],
        help="List of metrics to compute. It applicable for text generation now.\n"
        "similarity: Compute the similarity between generated and reference text. Default. \n"
        "divergency: Compute the FDT, FDT norm, SDT, SDT norm between generated and reference encoded answer. \n"
        "kl_divergency: Compute the KL divergence for the prompt tokens. Prompt is divided into two parts: prefix and scored tail. "
        "Scored tail is used for the actual KL divergence computation. Context/scoring range may be adjasted with --kld-ctx, --kld-chunk. \n"
        "token_similarity: Collect the tokenized prompt and generated results, no checks are performed at that moment.",
    )
    parser.add_argument(
        "--kld-ctx",
        dest="kld_ctx",
        type=positive_integer,
        default=None,
        help="Applicable with `--metrics kl_divergency`. "
        "KL divergence is calculated based on prompt tokens. This parameter specifies the number of tokens for KL divergence which "
        "will be used for evaluation. Context will be split it into prefix and scored tail.",
    )
    parser.add_argument(
        "--kld-chunk",
        dest="kld_chunk",
        type=positive_integer,
        default=None,
        help="Chunk size for KL divergence scoring loop. The selected context is still scored on its second half.",
    )

    return parser.parse_args()


def check_args(args):
    if args.base_model is None and args.gt_data is None:
        raise ValueError("Whether --base-model or --gt-data should be provided")
    if args.target_model is None and args.gt_data is None and args.target_data:
        raise ValueError(
            "Whether --target-model, --target-data or --gt-data should be provided")
    if (
        args.genai
        and args.model_type == "text-to-image"
        and args.device.upper().startswith("NPU")
        and (args.image_size is None or args.image_size <= 0)
    ):
        raise ValueError(
            "A positive --image-size must be provided for text-to-image GenAI evaluation on NPU "
            "because the pipeline must be reshaped to static dimensions before compilation"
        )
    if args.adapters is not None and args.alphas is not None and len(args.adapters) != len(args.alphas):
        raise ValueError(
            "If --adapters is provided and --alphas is provided, they should have the same length."
        )
    if args.hf and args.empty_adapters:
        raise ValueError("'empty_adapters' mode is not supported for HF Transformers.")
    if args.les_predictor is not None:
        if not args.genai or args.model_type not in ("text", "text-agent", "text-chat"):
            raise ValueError("--les-predictor requires --genai and model type text, text-agent or text-chat")
        if not os.path.isfile(args.les_predictor):
            raise ValueError(f"LES predictor file does not exist: {args.les_predictor}")
    if args.torch_dtype is not None and not args.hf:
        raise ValueError("--torch-dtype requires --hf")
    if args.speaker_embeddings is not None and not os.path.exists(args.speaker_embeddings):
        raise ValueError(f"Speaker embedding file does not exist: {args.speaker_embeddings}")
    if args.gt_data is not None and os.path.isdir(args.gt_data):
        raise ValueError(f"--gt-data must be a file path, not a directory: '{args.gt_data}'")
    if args.output is not None and os.path.isfile(args.output):
        raise ValueError(f"--output must be a directory path, not a file: '{args.output}'")

    backend_flags = [args.hf, args.genai, args.llamacpp]
    if sum(bool(flag) for flag in backend_flags) > 1:
        raise ValueError("Options --hf, --genai and --llamacpp are mutually exclusive")

    if args.llamacpp and args.model_type != "text":
        raise ValueError("--llamacpp is supported only with --model-type text")

    if args.llamacpp_n_ctx is not None and not args.llamacpp:
        raise ValueError("--llamacpp-n-ctx requires --llamacpp")

    if args.llamacpp_chat and not args.llamacpp:
        raise ValueError("--llamacpp-chat requires --llamacpp")

    if args.dataset_field is None and args.model_type != "speech-recognition":
        args.dataset_field = "text"

    if args.metrics != [Metrics.SIMILARITY.value] and args.model_type != "text":
        raise ValueError(f"For --model-type {args.model_type}, only --metrics={Metrics.SIMILARITY.value} is supported.")


def load_prompts_reranking(args):
    if args.dataset is None:
        return None
    # For text-reranking, --dataset is only supported as a local CSV file with "query" and
    # "passages" columns (see load_reranking_csv).
    dataset_path = Path(args.dataset)
    if dataset_path.suffix.lower() == ".csv" and dataset_path.is_file():
        return load_reranking_csv(dataset_path)
    raise ValueError(
        f"--dataset '{args.dataset}' is not supported for --model-type text-reranking for now. "
        "Only a local .csv file with 'query' and 'passages' columns is supported."
    )


def load_prompts(args):
    if args.dataset is None:
        return None
    if getattr(args, "model_type", None) in ("text-to-video", "image-to-video"):
        return load_video_prompts(args, load_dataset_fn=load_dataset)
    # Allow passing a local CSV file through the same --dataset interface.
    # This keeps VLM evaluation deterministic and independent of remote dataset
    # availability. The CSV must contain a "prompts" column and may optionally
    # contain "images" and "videos" columns (paths or None). Image paths are
    # resolved relative to the CSV file location when not absolute.
    dataset_path = Path(args.dataset)
    model_type = getattr(args, "model_type", None)
    is_chat = model_type in ("text-chat", "visual-text-chat")
    if dataset_path.suffix.lower() == ".csv" and dataset_path.is_file():
        if is_chat:
            return _load_chat_csv_prompts(dataset_path, args)

        from transformers.image_utils import load_image

        base_dir = dataset_path.resolve().parent
        df = pd.read_csv(dataset_path)
        if "prompts" not in df.columns:
            raise ValueError(
                f"Local dataset CSV '{dataset_path}' must contain a 'prompts' column, got columns: {list(df.columns)}."
            )

        def _resolve_media(value):
            if value is None:
                return None
            # pandas represents empty cells as NaN (float)
            if isinstance(value, float) and pd.isna(value):
                return None
            text = str(value).strip()
            if text == "" or text.lower() == "none":
                return None
            path = Path(text)
            if not path.is_absolute():
                path = base_dir / path
            return str(path)

        prompts = list(df["prompts"])
        if "videos" in df.columns:
            videos = [_resolve_media(v) for v in df["videos"]]
        else:
            videos = [None] * len(prompts)

        if "images" in df.columns:
            images = [
                load_image(resolved) if (resolved := _resolve_media(v)) is not None else None for v in df["images"]
            ]
        else:
            images = [None] * len(prompts)

        return {"prompts": prompts, "images": images, "videos": videos}

    dataset_split = "validation"
    if args.split is not None:
        dataset_split = args.split

    path, separator, name = args.dataset.partition(",")
    candidate_path = Path(path).expanduser()
    is_json_dataset_file = path.lower().endswith((".json", ".jsonl"))
    looks_like_local_path = (
        candidate_path.is_absolute() or path.startswith(("./", "../", "~/")) or candidate_path.exists()
    )
    is_image_to_image = model_type in ("image-to-image", "multi-image-to-image")
    if is_json_dataset_file and looks_like_local_path:
        if is_chat:
            resolved_json_path = candidate_path.resolve()
            return _prepare_chat_prompts(
                read_json_dataset(str(resolved_json_path)),
                args,
                base_dir=resolved_json_path.parent,
            )
        if not is_image_to_image:
            raise ValueError(
                "--dataset points to a local .json/.jsonl file, which is supported only for "
                "--model-type text-agent or --model-type visual-text-agent. "
                "For non-agent model types, pass a Hugging Face dataset id/path[,name] instead."
            )
        dataset_split = args.split if args.split is not None else "train"
        data = load_dataset("json", data_files=str(candidate_path), split=dataset_split)
    else:
        if not separator:
            name = None
        data = load_dataset(path=path, name=name, split=dataset_split)

    if is_image_to_image:
        return prepare_image_to_image_prompts(data, args)

    if is_chat:
        return _prepare_chat_hf_prompts(data, args)

    res = data[args.dataset_field]
    prompts = {"prompts": list(res)}
    logger.info("Prompts source path %s name %s split %s: count=%d", path, name, dataset_split, len(res))
    return prompts


_CHAT_PROMPT_FIELD_ALIASES = ("prompts", "prompt", "conversation", "conversations", "messages", "turns")
_CHAT_IMAGE_FIELD_ALIASES = ("input_images", "images", "image", "media")
_CHAT_GROUP_ID_COLUMNS = ("conversation_id", "chat_id")
_USER_CHAT_ROLES = ("user", "human")


def _resolve_chat_field(fields, requested_field, aliases):
    field_set = set(fields)
    if requested_field in field_set:
        return requested_field
    if requested_field in (None, "text"):
        return next((alias for alias in aliases if alias in field_set), None)
    return None


def _parse_json_list_cell(value, *, strict=True):
    if isinstance(value, list):
        return value
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    if not stripped.startswith("["):
        return None
    if not strict and not stripped.endswith("]"):
        return None
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError as exc:
        if not strict:
            return None
        raise ValueError(f"Expected a valid JSON list for chat dataset field, got {value!r}") from exc
    if not isinstance(parsed, list):
        if not strict:
            return None
        raise ValueError(f"Expected a JSON list for chat dataset field, got {type(parsed).__name__}")
    return parsed


def _resolve_chat_images(raw_images, load_image_fn, base_dir=None, image_dir=None):
    if raw_images is None:
        return None
    if isinstance(raw_images, float) and pd.isna(raw_images):
        return None
    parsed = _parse_json_list_cell(raw_images)
    items = parsed if parsed is not None else (raw_images if isinstance(raw_images, list) else [raw_images])

    resolved = []
    for item in items:
        if item is None or (isinstance(item, float) and pd.isna(item)):
            continue
        if isinstance(item, Image.Image):
            resolved.append(item)
        elif isinstance(item, dict):
            if item.get("bytes") is not None:
                resolved.append(Image.open(io.BytesIO(item["bytes"])).convert("RGB"))
            elif item.get("path"):
                resolved.extend(_resolve_chat_images(item["path"], load_image_fn, base_dir, image_dir) or [])
            elif item.get("url"):
                resolved.append(load_image_fn(item["url"]))
        elif isinstance(item, str):
            text = item.strip()
            if not text or text.lower() == "none":
                continue
            if not text.startswith(("http://", "https://")):
                path = Path(text)
                if not path.is_absolute():
                    root = Path(image_dir) if image_dir else base_dir
                    if root is not None:
                        text = str(root / path)
            resolved.append(load_image_fn(text))
        else:
            resolved.append(load_image_fn(item))

    return resolved or None


def _extract_turn_content(raw_content):
    if not isinstance(raw_content, list):
        return str(raw_content), None
    text_parts = []
    block_images = []
    for block in raw_content:
        if isinstance(block, str):
            text_parts.append(block)
        elif isinstance(block, dict):
            block_type = block.get("type")
            if block_type == "text" and block.get("text") is not None:
                text_parts.append(str(block["text"]))
            elif block_type in ("image", "image_url"):
                img = block.get("image") or block.get("image_url")
                if isinstance(img, dict):
                    img = img.get("url")
                if img is not None:
                    block_images.append(img)
    return "\n".join(text_parts), block_images or None


def _extract_chat_turns(raw_turns, prompt_field=None):
    if isinstance(raw_turns, str):
        parsed = _parse_json_list_cell(raw_turns, strict=False)
        if parsed is not None:
            raw_turns = parsed
        elif raw_turns:
            return [(raw_turns, None)]
        else:
            raise ValueError("Conversation entry must contain at least one non-empty turn")

    if not isinstance(raw_turns, (list, tuple)):
        raise ValueError(f"Expected conversation turns as a list or string, got {type(raw_turns).__name__}")

    prompt_keys = (prompt_field, "text", "prompt", "value", "content")
    image_keys = ("input_images", "images", "image", "media")
    turns = []
    for turn in raw_turns:
        if isinstance(turn, str):
            turns.append((turn, None))
            continue
        if not isinstance(turn, dict):
            raise ValueError(f"Unsupported chat turn type: {type(turn).__name__}")

        role = turn.get("role", turn.get("from"))
        if role is not None and str(role).strip().lower() not in _USER_CHAT_ROLES:
            continue

        raw_val = next((turn[k] for k in prompt_keys if k and k in turn and turn[k] is not None), None)
        if raw_val is None:
            raise ValueError(f"Chat turn dict is missing prompt text field (keys: {list(turn.keys())})")
        prompt_text, content_images = _extract_turn_content(raw_val)

        turn_images = next((turn[k] for k in image_keys if k in turn and turn[k] not in (None, [], "")), None)
        if turn_images is None:
            turn_images = content_images
        turns.append((prompt_text, turn_images))

    if not turns:
        raise ValueError("Conversation entry must contain at least one user turn")
    return turns


def _prepare_chat_prompts(records, args, base_dir=None):
    is_visual = getattr(args, "model_type", None) == "visual-text-chat"
    num_samples = getattr(args, "num_samples", None)
    if num_samples is not None:
        records = records[:num_samples]

    load_image_fn = None
    image_dir = getattr(args, "image_dir", None)
    if is_visual:
        from transformers.image_utils import load_image as load_image_fn

    conversations = []
    for record in records:
        row_images = None
        if isinstance(record, list):
            turns = _extract_chat_turns(record, prompt_field=args.dataset_field)
        elif isinstance(record, dict):
            col = _resolve_chat_field(record.keys(), args.dataset_field, _CHAT_PROMPT_FIELD_ALIASES)
            if col is None:
                raise ValueError(
                    f"Chat dataset record does not contain field '{args.dataset_field}', got keys: {list(record.keys())}"
                )
            turns = _extract_chat_turns(record[col], prompt_field=args.dataset_field)
            img_col = next((f for f in _CHAT_IMAGE_FIELD_ALIASES if f in record), None)
            row_images = record[img_col] if img_col is not None else None
        else:
            raise ValueError(f"Unsupported chat dataset record type: {type(record).__name__}")

        if not is_visual:
            conversations.append([text for text, _ in turns])
            continue

        has_turn_images = any(bool(turn_imgs) for _, turn_imgs in turns)
        per_turn_row_images = [None] * len(turns)
        if not has_turn_images and row_images is not None:
            parsed_imgs = _parse_json_list_cell(row_images)
            candidate_imgs = parsed_imgs if parsed_imgs is not None else row_images
            if (
                isinstance(candidate_imgs, list)
                and len(candidate_imgs) == len(turns)
                and all(item is None or isinstance(item, list) for item in candidate_imgs)
            ):
                per_turn_row_images = candidate_imgs
            else:
                per_turn_row_images[0] = candidate_imgs

        chat_inputs: list[VisualTextChatInput] = []
        for idx, (prompt_text, turn_imgs) in enumerate(turns):
            raw_imgs = turn_imgs if has_turn_images else per_turn_row_images[idx]
            chat_inputs.append(
                {
                    "prompt": prompt_text,
                    "images": _resolve_chat_images(raw_imgs, load_image_fn, base_dir=base_dir, image_dir=image_dir),
                    "videos": None,
                }
            )
        conversations.append(chat_inputs)

    if not conversations:
        raise ValueError("Chat dataset contains no conversations")

    if is_visual:
        return conversations
    return {"prompts": conversations}


def _load_chat_csv_prompts(dataset_path: Path, args):
    df = pd.read_csv(dataset_path, dtype=str, keep_default_na=False)
    prompt_col = _resolve_chat_field(df.columns, args.dataset_field, _CHAT_PROMPT_FIELD_ALIASES)
    if prompt_col is None:
        raise ValueError(
            f"Local dataset CSV '{dataset_path}' must contain '{args.dataset_field}' "
            f"or a chat prompt column, got columns: {list(df.columns)}."
        )
    img_col = next((f for f in _CHAT_IMAGE_FIELD_ALIASES if f in df.columns), None)
    group_col = next((f for f in _CHAT_GROUP_ID_COLUMNS if f in df.columns), None)

    if group_col is not None:
        records = []
        for _, group in df.groupby(group_col, sort=False):
            conv = []
            for _, row in group.iterrows():
                turn = {"text": row[prompt_col]}
                if img_col is not None and row[img_col] != "":
                    turn["images"] = row[img_col]
                conv.append(turn)
            records.append(conv)
    else:
        records = [
            {prompt_col: row[prompt_col], **({img_col: row[img_col]} if img_col is not None else {})}
            for _, row in df.iterrows()
        ]

    return _prepare_chat_prompts(records, args, base_dir=dataset_path.resolve().parent)


def _prepare_chat_hf_prompts(data, args):
    num_samples = getattr(args, "num_samples", None)
    if isinstance(data, dict):
        columns = list(data.keys())
        if _resolve_chat_field(columns, args.dataset_field, _CHAT_PROMPT_FIELD_ALIASES) is None:
            raise ValueError(f"Dataset does not contain field '{args.dataset_field}', got columns: {columns}")
        num_rows = len(next(iter(data.values()), []))
        limit = min(num_samples, num_rows) if num_samples is not None else num_rows
        records = [{col: data[col][i] for col in columns} for i in range(limit)]
    else:
        if (
            hasattr(data, "column_names")
            and _resolve_chat_field(data.column_names, args.dataset_field, _CHAT_PROMPT_FIELD_ALIASES) is None
        ):
            raise ValueError(
                f"Dataset does not contain field '{args.dataset_field}', got columns: {list(data.column_names)}"
            )
        if num_samples is not None and hasattr(data, "select"):
            data = data.select(range(min(num_samples, len(data))))
        records = list(islice(data, num_samples)) if num_samples is not None else list(data)
    return _prepare_chat_prompts(records, args)


def prepare_image_to_image_prompts(data, args):
    column_names = set(data.column_names)
    prompt_field = next((field for field in (args.dataset_field, "prompts") if field in column_names), None)
    image_field = next(
        (field for field in ("input_images", "images", "image") if field in column_names),
        None,
    )
    if prompt_field is None or image_field is None:
        raise ValueError(
            "Image-to-image datasets must contain a prompt column and one of 'input_images', 'images', or 'image'"
        )
    if args.num_samples is not None:
        data = data.select(range(min(args.num_samples, len(data))))
    prompts = {
        "prompts": list(data[prompt_field]),
        "images": list(data[image_field]),
        **{
            key: list(data[key])
            for key in ("negative_prompt", "guidance_scale", "width", "height")
            if key in column_names
        },
    }
    logger.info(
        "Prompts source path %s split %s: prompt field %s, image field %s, count=%d",
        args.dataset,
        data.split,
        prompt_field,
        image_field,
        len(prompts["prompts"]),
    )
    return prompts


def load_agent_dataset(args):
    if args.dataset is not None:
        resolved_path = resolve_json_dataset_path(args.dataset)
        logger.info("Text-agent dataset selected from --dataset: %s", resolved_path)
    else:
        dataset_name = "agent_short.jsonl" if args.short_prompt else "agent_long.jsonl"
        resolved_path = resolve_json_dataset_path(dataset_name)
        logger.info(
            "Text-agent dataset selected by default (%s): %s",
            "--short-prompt" if args.short_prompt else "default/--long-prompt",
            resolved_path,
        )

    data = read_json_dataset(resolved_path)
    return data


def load_tokenizer(args):
    # Define kwargs based on args attributes
    kwargs = {}
    if args.gguf_file:
        patch_transformers_gguf_support()
        kwargs['gguf_file'] = args.gguf_file

    tokenizer = None
    if args.tokenizer is not None:
        if args.llamacpp:
            from llama_cpp.llama_tokenizer import LlamaHFTokenizer
            tokenizer = LlamaHFTokenizer.from_pretrained(args.tokenizer, **kwargs)
        else:
            try:
                tokenizer = AutoTokenizer.from_pretrained(
                    args.tokenizer, trust_remote_code=False, **kwargs
                )
            except Exception:
                try:
                    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True, **kwargs)
                except Exception:
                    # For a GenAI .gguf target the pipeline carries its own tokenizer built from
                    # the gguf, so an external HF tokenizer is optional. transformers can't read
                    # every gguf tokenizer (e.g. gemma's), so degrade gracefully instead of failing.
                    if args.genai and args.gguf_file:
                        logger.warning(
                            "Could not load an external tokenizer for %s (gguf-file %s); "
                            "relying on the GenAI pipeline's built-in gguf tokenizer.",
                            args.tokenizer,
                            args.gguf_file,
                        )
                    else:
                        raise
    elif args.base_model is not None:
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                args.base_model, trust_remote_code=False, **kwargs
            )
        except Exception:
            tokenizer = AutoTokenizer.from_pretrained(
                args.base_model, trust_remote_code=True, **kwargs
            )
    elif args.target_model is not None:
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                args.target_model, trust_remote_code=False, **kwargs
            )
        except Exception:
            try:
                tokenizer = AutoTokenizer.from_pretrained(
                    args.target_model, trust_remote_code=True, **kwargs
                )
            except Exception:
                logger.error(f"Cannot load the tokenizer for model type \"{args.model_type}\" from {args.target_model}")
                raise

    return tokenizer


def load_processor(args):
    model_id = args.base_model if args.base_model is not None else args.target_model
    if model_id is None:
        return None, None

    if args.gguf_file:
        patch_transformers_gguf_support()

    config_path = Path(model_id) / "config.json"
    if (
        getattr(args, "genai", False)
        and config_path.is_file()
        and get_json_config(config_path).get("model_type") == "minicpmv4_7"
    ):
        # MiniCPM-V 4.7 preprocessing is performed inside GenAI's VLMPipeline.
        return None, PretrainedConfig.from_json_file(config_path)

    try:
        config = AutoConfig.from_pretrained(model_id, trust_remote_code=False)
    except Exception:
        config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    if "llava-qwen" in config.model_type:
        preprocessor_id = config.mm_vision_tower
    else:
        preprocessor_id = model_id

    try:
        if config.model_type == 'llava-qwen2':
            class NanollavaProcessorWrapper:
                def __init__(self, processor, config, model_dtype, tokenizer):
                    self.processor = processor
                    self.config = config
                    self.model_dtype = model_dtype
                    self.tokenizer = tokenizer

                def __call__(self, images, return_tensors):
                    return {"pixel_values": self.processor(images, self.config).to(dtype=self.model_dtype)}

            model_id = "qnguyen3/nanoLLaVA"
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                device_map='auto',
                trust_remote_code=True)
            tokenizer = AutoTokenizer.from_pretrained(
                model_id,
                trust_remote_code=True)
            preprocessor = NanollavaProcessorWrapper(model.process_images, model.config, model.dtype, tokenizer)
            config = model.config
        elif config.model_type in ("videochat_flash_qwen", "internvl_chat"):
            # Remote-code InternVL (internvl_chat) checkpoints are preprocessed with the tokenizer and config only
            # (see inputs_preprocessors/internvl.py). Their processor_config.json may still reference the native
            # transformers InternVLProcessor, which requires tokenizer attributes (e.g. start_image_token)
            # that the remote-code tokenizer does not define, so the processor must not be instantiated.
            preprocessor = None
        else:
            preprocessor = AutoProcessor.from_pretrained(preprocessor_id, trust_remote_code=False)
    except Exception:
        if config.model_type == "minicpmv4_7":
            preprocessor = load_minicpmv4_7_processor(preprocessor_id)
        else:
            preprocessor = AutoProcessor.from_pretrained(preprocessor_id, trust_remote_code=True)
    return preprocessor, config


def load_minicpmv4_7_processor(model_id):
    # Original MiniCPM-V 4.7 checkpoints point to remote processor code written for an older transformers version.
    # Assemble the processor from native classes instead (MiniCPM-V 4.7 reuses the 4.6 image and video processors).
    from transformers import MiniCPMV4_6ImageProcessor, MiniCPMV4_6VideoProcessor, MiniCPMV4_7Processor

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    return MiniCPMV4_7Processor(
        image_processor=MiniCPMV4_6ImageProcessor.from_pretrained(model_id),
        video_processor=MiniCPMV4_6VideoProcessor.from_pretrained(model_id),
        tokenizer=tokenizer,
        chat_template=tokenizer.chat_template,
    )


def diff_strings(a: str, b: str, *, use_loguru_colors: bool = False) -> str:
    output = []
    matcher = difflib.SequenceMatcher(None, a, b)
    if use_loguru_colors:
        green = "<GREEN><black>"
        red = "<RED><black>"
        endgreen = "</black></GREEN>"
        endred = "</black></RED>"
    else:
        green = "\x1b[38;5;16;48;5;2m"
        red = "\x1b[38;5;16;48;5;1m"
        endgreen = "\x1b[0m"
        endred = "\x1b[0m"

    for opcode, a0, a1, b0, b1 in matcher.get_opcodes():
        if opcode == "equal":
            output.append(a[a0:a1])
        elif opcode == "insert":
            output.append(f"{green}{b[b0:b1]}{endgreen}")
        elif opcode == "delete":
            output.append(f"{red}{a[a0:a1]}{endred}")
        elif opcode == "replace":
            output.append(f"{green}{b[b0:b1]}{endgreen}")
            output.append(f"{red}{a[a0:a1]}{endred}")
    return "".join(output)


def genai_gen_text(
    model,
    tokenizer,
    question,
    max_new_tokens,
    skip_question,
    use_chat_template=False,
    empty_adapters=False,
    num_assistant_tokens=0,
    assistant_confidence_threshold=0.0,
    generation_config_extra=None,
):
    kwargs = {}
    if empty_adapters:
        import openvino_genai

        kwargs["adapters"] = openvino_genai.AdapterConfig()
    if generation_config_extra:
        kwargs.update(generation_config_extra)

    return model.generate(
        question,
        do_sample=False,
        max_new_tokens=max_new_tokens,
        apply_chat_template=use_chat_template,
        num_assistant_tokens=num_assistant_tokens,
        assistant_confidence_threshold=assistant_confidence_threshold,
        **kwargs,
    )


def genai_gen_chat_text(
    model,
    _tokenizer,
    prompts,
    max_new_tokens,
    empty_adapters=False,
    num_assistant_tokens=0,
    assistant_confidence_threshold=0.0,
    _full_chat=False,
    _kv_axes_pos=2,
    generation_config_extra=None,
):
    import openvino_genai

    kwargs = {}
    if empty_adapters:
        kwargs["adapters"] = openvino_genai.AdapterConfig()
    if generation_config_extra:
        kwargs.update(generation_config_extra)

    answers = []
    chat_history = openvino_genai.ChatHistory()
    for prompt in prompts:
        chat_history.append({"role": "user", "content": prompt})
        decode_res = model.generate(
            chat_history,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            num_assistant_tokens=num_assistant_tokens,
            assistant_confidence_threshold=assistant_confidence_threshold,
            **kwargs,
        )
        answers.append(decode_res.texts[0])
        chat_history.append({"role": "assistant", "content": decode_res.texts[0]})

    return answers


def genai_gen_image(model, prompt, num_inference_steps, generator=None, empty_adapters=False):
    kwargs = {}
    adapter_config = getattr(model, "adapter_config", None)
    if adapter_config is not None:
        kwargs["adapters"] = adapter_config
    if empty_adapters:
        import openvino_genai
        kwargs["adapters"] = openvino_genai.AdapterConfig()

    if model.resolution is not None and model.resolution[0] is not None:
        image_tensor = model.generate(
            prompt,
            width=model.resolution[0],
            height=model.resolution[1],
            num_inference_steps=num_inference_steps,
            generator=generator,
            **kwargs,
        )
    else:
        image_tensor = model.generate(
            prompt,
            num_inference_steps=num_inference_steps,
            generator=generator,
            **kwargs,
        )
    return Image.fromarray(image_tensor.data[0])


def genai_gen_image2image(model, prompt, image, num_inference_steps, generator=None, **generation_kwargs):
    multiple_images = isinstance(image, (list, tuple))
    images = list(image) if multiple_images else [image]
    image_data = [ov.Tensor(np.array(item)[None]) for item in images]
    kwargs = {
        "image": image_data if multiple_images else image_data[0],
        "num_inference_steps": num_inference_steps,
        "generator": generator,
        **generation_kwargs,
    }
    if not multiple_images:
        # Qwen Image 2.1 conditions on image tokens and only accepts strength=1.0.
        kwargs["strength"] = 1.0 if getattr(model, "class_name", None) == "QwenImage21Pipeline" else 0.8
    image_tensor = model.generate(prompt, **kwargs)
    return Image.fromarray(image_tensor.data[0])


def genai_gen_text2video(
    model,
    prompt,
    negative_prompt,
    num_inference_steps,
    width=704,
    height=480,
    num_frames=25,
    frame_rate=25,
    guidance_scale=3,
    guidance_rescale=0,
    decode_timestep=None,
    decode_noise_scale=None,
    generator=None,
    empty_adapters=False,
):
    kwargs = {"negative_prompt": negative_prompt} if guidance_scale > 1 else {}
    if decode_timestep is not None:
        kwargs["decode_timestep"] = decode_timestep
    if decode_noise_scale is not None:
        kwargs["decode_noise_scale"] = decode_noise_scale
    if empty_adapters:
        import openvino_genai

        kwargs["adapters"] = openvino_genai.AdapterConfig()
    result = model.generate(
        prompt,
        num_inference_steps=num_inference_steps,
        width=width,
        height=height,
        num_frames=num_frames,
        frame_rate=frame_rate,
        guidance_scale=guidance_scale,
        guidance_rescale=guidance_rescale,
        max_sequence_length=256,
        generator=generator,
        **kwargs,
    )
    return [Image.fromarray(frame) for frame in result.video.data[0]]


def genai_gen_image2video(
    model,
    prompt,
    image,
    negative_prompt,
    num_inference_steps,
    width=704,
    height=480,
    num_frames=25,
    frame_rate=25,
    guidance_scale=3,
    guidance_rescale=0,
    decode_timestep=None,
    decode_noise_scale=None,
    generator=None,
    empty_adapters=False,
):
    kwargs = {"negative_prompt": negative_prompt} if guidance_scale > 1 else {}
    if decode_timestep is not None:
        kwargs["decode_timestep"] = decode_timestep
    if decode_noise_scale is not None:
        kwargs["decode_noise_scale"] = decode_noise_scale
    if empty_adapters:
        import openvino_genai

        kwargs["adapters"] = openvino_genai.AdapterConfig()
    if isinstance(image, Image.Image) and image.size != (width, height):
        image = image.resize((width, height), Image.Resampling.LANCZOS)
    image_data = ov.Tensor(np.array(image))
    result = model.generate(
        image_data,
        prompt,
        num_inference_steps=num_inference_steps,
        width=width,
        height=height,
        num_frames=num_frames,
        frame_rate=frame_rate,
        guidance_scale=guidance_scale,
        guidance_rescale=guidance_rescale,
        max_sequence_length=256,
        generator=generator,
        **kwargs,
    )
    return [Image.fromarray(frame) for frame in result.video.data[0]]


def _is_voice_pack_enabled_model(model):
    if not hasattr(model, "model_dir"):
        return False

    voices_dir = Path(model.model_dir) / "voices"
    return voices_dir.is_dir()


def genai_gen_speech(
    model,
    prompt,
    speaker_embedding=None,
    language="",
    voice="",
    instruct="",
    max_new_tokens=None,
    ref_audio="",
    ref_text="",
):
    from whowhatbench.speech_generation_evaluator import GenAIOmniSpeechWrapper

    if isinstance(model, GenAIOmniSpeechWrapper):
        # Omni takes a named voice — skip voice-pack .bin lookup and ov.Tensor coercion.
        result = model.generate(prompt, speaker_embedding, language=language, voice=voice)
    else:
        if speaker_embedding is not None and not isinstance(speaker_embedding, ov.Tensor):
            speaker_embedding = ov.Tensor(np.array(speaker_embedding, dtype=np.float32).reshape(1, -1))

        generation_properties = {}
        if isinstance(language, str) and language.strip():
            generation_properties["language"] = language.strip()

        if isinstance(instruct, str) and instruct.strip():
            generation_properties["instruct"] = instruct.strip()

        if max_new_tokens is not None:
            generation_properties["max_new_tokens"] = int(max_new_tokens)

        selected_voice = voice.strip() if isinstance(voice, str) else ""
        generation_properties["voice"] = selected_voice

        selected_ref_text = ref_text.strip() if isinstance(ref_text, str) else ""
        if selected_ref_text:
            generation_properties["ref_text"] = selected_ref_text

        selected_ref_audio = ref_audio.strip() if isinstance(ref_audio, str) else ""
        if selected_ref_audio:
            generation_properties["ref_audio"] = selected_ref_audio

        # Kokoro voice-pack exports select the voice by loading <model_dir>/voices/<voice>.bin
        # and forwarding it as the speaker embedding.
        if _is_voice_pack_enabled_model(model) and speaker_embedding is None:
            selected_voice = voice.strip() if isinstance(voice, str) and voice.strip() else "af_heart"
            voice_path = Path(model.model_dir) / "voices" / f"{selected_voice}.bin"
            if not voice_path.exists():
                raise ValueError(f"Voice embedding file does not exist: {voice_path}")
            speaker_data = np.fromfile(voice_path, dtype=np.float32)
            expected_shape = tuple(int(dim) for dim in model.get_speaker_embedding_shape())
            expected_flat_size = int(np.prod(expected_shape))
            if speaker_data.size != expected_flat_size:
                raise ValueError(
                    f"Voice embedding file {voice_path} has {speaker_data.size} values; expected {expected_flat_size}."
                )
            speaker_embedding = ov.Tensor(speaker_data.reshape(expected_shape))

        result = model.generate(prompt, speaker_embedding, **generation_properties)

    if len(result.speeches) != 1:
        raise ValueError(f"Expected exactly one generated waveform per prompt, got {len(result.speeches)}")

    speech = np.array(result.speeches[0].data).reshape(-1)
    sample_rate = int(getattr(result, "output_sample_rate", 16000))
    text = getattr(result, "text", "") or ""
    return speech, sample_rate, text


def genai_gen_inpainting(model, prompt, image, mask, num_inference_steps, generator=None):
    image_data = ov.Tensor(np.array(image)[None])
    mask_data = ov.Tensor(np.array(mask)[None])
    image_tensor = model.generate(
        prompt,
        image=image_data,
        mask_image=mask_data,
        num_inference_steps=num_inference_steps,
        generator=generator,
    )
    return Image.fromarray(image_tensor.data[0])


def genai_gen_visual_text(
    model,
    prompt,
    image,
    video,
    processor,
    tokenizer,
    max_new_tokens,
    crop_question,
    pruning_ratio,
    relevance_weight,
    generation_config_extra=None,
):
    kwargs = {"do_sample": False, "max_new_tokens": max_new_tokens}
    if image is not None:
        kwargs['image'] = ov.Tensor(np.array(image)[None])
    if video is not None:
        kwargs['videos'] = [ov.Tensor(np.array(video))]
    if pruning_ratio is not None:
        kwargs["pruning_ratio"] = pruning_ratio
    if relevance_weight is not None:
        kwargs["relevance_weight"] = relevance_weight
    if generation_config_extra is not None:
        kwargs.update(generation_config_extra)

    out = model.generate(
        prompt,
        **fix_phi3_v_eos_token_id(model.config.model_type, tokenizer),
        **kwargs
    )

    return out.texts[0]


def genai_gen_visual_text_chat(
    model: Any,
    inputs: list[VisualTextChatInput],
    processor: Optional[Any],
    tokenizer: Optional[Any],
    max_new_tokens: int,
    pruning_ratio: Optional[float],
    relevance_weight: Optional[float],
    _kv_axes_pos=None,
    _crop_question=None,
    _full_chat=None,
    generation_config_extra=None,
):
    kwargs = {"do_sample": False, "max_new_tokens": max_new_tokens}
    if pruning_ratio is not None:
        kwargs["pruning_ratio"] = pruning_ratio
    if relevance_weight is not None:
        kwargs["relevance_weight"] = relevance_weight
    if generation_config_extra is not None:
        kwargs.update(generation_config_extra)

    import openvino_genai

    chat_history = openvino_genai.ChatHistory()
    answers: list[str] = []
    chat_input: VisualTextChatInput
    for chat_input in inputs:
        chat_history.append({"role": "user", "content": chat_input["prompt"]})
        media_kwargs = {}
        if chat_input["images"]:
            media_kwargs["images"] = [ov.Tensor(np.array(image)) for image in chat_input["images"]]
        if chat_input["videos"]:
            media_kwargs["videos"] = [ov.Tensor(np.array(video)) for video in chat_input["videos"]]

        decode_res = model.generate(
            chat_history, **media_kwargs, **fix_phi3_v_eos_token_id(model.config.model_type, tokenizer), **kwargs
        )
        answers.append(decode_res.texts[0])
        chat_history.append({"role": "assistant", "content": decode_res.texts[0]})

    return answers


def genai_gen_embedding(model, tokenizer, processor, texts, images, videos, prompt, **kwargs):
    text_input = []
    if texts is not None:
        text_input.append(texts)

    media_inputs = {}

    if prompt:
        media_inputs["embedding_prompt"] = prompt

    if images is not None:
        media_inputs["images"] = []
        for im in images:
            media_inputs["images"].append(ov.Tensor(np.array(im)))

    if videos is not None:
        media_inputs["videos"] = []
        for video in videos:
            media_inputs["videos"].append(ov.Tensor(np.stack(video, axis=0)))

    if "TextEmbeddingPipeline" in str(type(model.model)):
        return np.asarray(model.embed_documents(*text_input), dtype=np.float32)
    else:
        return np.asarray(model.embed(*text_input, **media_inputs).embeddings.data, dtype=np.float32)


def genai_gen_reranking(model, tokenizer, query, documents):
    return model.rerank(query, documents)


def is_model_with_automatic_crop(config):
    return (
        "internvl" in config.model_type
        # remote-code MiniCPM-V only: the native transformers ones (e.g. minicpmv4_7) return the prompt with the answer
        or config.model_type == "minicpmv"
        or "minicpmo" in config.model_type
        or "videochat_flash_qwen" in config.model_type
    )


def create_evaluator(base_model, args):
    # config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    # task = TasksManager.infer_task_from_model(config._name_or_path)
    # TODO: Add logic to auto detect task based on model_id (TaskManager does not work for locally saved models)
    task = args.model_type

    try:
        EvaluatorCLS = EVALUATOR_REGISTRY[task]
        prompts = None

        def get_prompts():
            nonlocal prompts
            if prompts is None:
                prompts = load_prompts(args) if task != "speech-recognition" else None
            return prompts

        if task == "text":
            tokenizer = load_tokenizer(args) if not args.llamacpp else None

            if args.llamacpp:
                use_chat_template = args.llamacpp_chat and not args.omit_chat_template
            else:
                use_chat_template = (
                    tokenizer is not None and tokenizer.chat_template is not None and not args.omit_chat_template
                )

            return EvaluatorCLS(
                base_model=base_model,
                gt_data=args.gt_data,
                test_data=get_prompts(),
                tokenizer=tokenizer,
                similarity_model_id=args.data_encoder,
                max_new_tokens=args.max_new_tokens,
                num_samples=args.num_samples,
                language=args.language,
                use_chat_template=use_chat_template,
                long_prompt=(not args.short_prompt),
                num_assistant_tokens=(
                    int(args.num_assistant_tokens)
                    if args.num_assistant_tokens is not None else 0
                ),
                assistant_confidence_threshold=(
                    float(args.assistant_confidence_threshold)
                    if args.assistant_confidence_threshold is not None else 0.0
                ),
                generation_config_extra=args.generation_config_extra,
                kld_ctx=args.kld_ctx,
                kld_chunk=args.kld_chunk,
                metrics_list=args.metrics,
                is_genai=args.genai,
                is_llamacpp=args.llamacpp,
            )
        elif task == "text-agent" or task == "visual-text-agent":
            tokenizer = load_tokenizer(args)
            dataset_records = load_agent_dataset(args)

            return EvaluatorCLS(
                base_model=base_model,
                gt_data=args.gt_data,
                test_data=dataset_records,
                tokenizer=tokenizer,
                similarity_model_id=args.data_encoder,
                max_new_tokens=args.max_new_tokens,
                num_samples=args.num_samples,
                gen_answer_fn=None,
                empty_adapters=args.empty_adapters,
                num_assistant_tokens=(int(args.num_assistant_tokens) if args.num_assistant_tokens is not None else 0),
                assistant_confidence_threshold=(
                    float(args.assistant_confidence_threshold)
                    if args.assistant_confidence_threshold is not None
                    else 0.0
                ),
                is_genai_backend=args.genai,
                chat_template_source=args.chat_template_source,
            )
        elif task == "text-to-image":
            return EvaluatorCLS(
                base_model=base_model,
                gt_data=args.gt_data,
                test_data=get_prompts(),
                num_samples=args.num_samples,
                resolution=(args.image_size, args.image_size),
                num_inference_steps=args.num_inference_steps,
                empty_adapters=args.empty_adapters,
                gen_image_fn=genai_gen_image if args.genai else None,
                is_genai=args.genai,
                seed=args.seed,
            )
        elif task == "text-to-video":
            return EvaluatorCLS(
                base_model=base_model,
                gt_data=args.gt_data,
                test_data=get_prompts(),
                num_samples=args.num_samples,
                num_inference_steps=args.num_inference_steps,
                num_frames=args.video_frames_num,
                decode_timestep=args.decode_timestep,
                decode_noise_scale=args.decode_noise_scale,
                gen_video_fn=genai_gen_text2video if args.genai else None,
                is_genai=args.genai,
                seed=args.seed,
                empty_adapters=args.empty_adapters,
            )
        elif task == "image-to-video":
            return EvaluatorCLS(
                base_model=base_model,
                gt_data=args.gt_data,
                test_data=get_prompts(),
                num_samples=args.num_samples,
                num_inference_steps=args.num_inference_steps,
                num_frames=args.video_frames_num,
                decode_timestep=args.decode_timestep,
                decode_noise_scale=args.decode_noise_scale,
                gen_video_fn=genai_gen_image2video if args.genai else None,
                is_genai=args.genai,
                seed=args.seed,
                empty_adapters=args.empty_adapters,
                image_dir=args.image_dir,
            )
        elif task == "speech-generation":
            return EvaluatorCLS(
                base_model=base_model,
                gt_data=args.gt_data,
                test_data=get_prompts(),
                num_samples=args.num_samples,
                gen_speech_fn=genai_gen_speech if args.genai else None,
                speaker_embedding_file_path=args.speaker_embeddings,
                whisper_model=args.tts_eval_whisper_model,
                vocoder_path=args.vocoder_path,
                speech_language=args.speech_language,
                speech_voice=args.speech_voice,
                speech_instruct=args.speech_instruct,
                speech_ref_audio=args.speech_ref_audio,
                speech_ref_text=args.speech_ref_text,
                max_new_tokens=args.max_new_tokens,
            )
        elif task == "visual-text" or task == "visual-video-text" or task == "visual-text-only":
            processor, config = load_processor(args)
            tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else load_tokenizer(args)
            if config and is_model_with_automatic_crop(config) and args.hf:
                crop_question = False
            else:
                crop_question = True
            return EvaluatorCLS(
                base_model=base_model,
                gt_data=args.gt_data,
                test_data=get_prompts(),
                tokenizer=tokenizer,
                num_samples=args.num_samples,
                similarity_model_id=args.data_encoder,
                max_new_tokens=args.max_new_tokens,
                gen_answer_fn=genai_gen_visual_text if args.genai else None,
                processor=processor,
                config=config,
                crop_question=crop_question,
                task_type=task,
                frames_num=args.video_frames_num,
                pruning_ratio=args.pruning_ratio,
                relevance_weight=args.relevance_weight,
                generation_config_extra=args.generation_config_extra,
                language=args.language,
                long_prompt=(not args.short_prompt),
            )
        elif task in ("image-to-image", "multi-image-to-image"):
            resolution = None
            if task == "multi-image-to-image" and args.image_size is not None:
                resolution = (args.image_size, args.image_size)
            return EvaluatorCLS(
                base_model=base_model,
                gt_data=args.gt_data,
                test_data=get_prompts(),
                num_samples=args.num_samples,
                num_inference_steps=args.num_inference_steps,
                gen_image_fn=genai_gen_image2image if args.genai else None,
                is_genai=args.genai,
                seed=args.seed,
                image_dir=args.image_dir,
                resolution=resolution,
            )
        elif task == "image-inpainting":
            return EvaluatorCLS(
                base_model=base_model,
                gt_data=args.gt_data,
                test_data=get_prompts(),
                num_samples=args.num_samples,
                num_inference_steps=args.num_inference_steps,
                gen_image_fn=genai_gen_inpainting if args.genai else None,
                is_genai=args.genai,
                seed=args.seed,
            )
        elif task == "text-embedding" or task == "image-embedding" or task == "video-embedding":
            if task == "image-embedding" or task == "video-embedding":
                processor, config = load_processor(args)
                tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else load_tokenizer(args)
            else:
                processor = None
                tokenizer = load_tokenizer(args)

            return EvaluatorCLS(
                base_model=base_model,
                processor=processor,
                tokenizer=tokenizer,
                gt_data=args.gt_data,
                test_data={"passages": prompts["prompts"]} if (prompts := get_prompts()) else None,
                num_samples=args.num_samples,
                gen_embeds_fn=genai_gen_embedding if args.genai else None,
                pooling_type=args.embeds_pooling_type,
                normalize=args.embeds_normalize,
                padding_side=args.embeds_padding_side,
                batch_size=args.embeds_batch_size,
                pipeline_type=args.model_type,
            )
        elif task == "text-reranking":
            return EvaluatorCLS(
                base_model=base_model,
                tokenizer=load_tokenizer(args),
                gt_data=args.gt_data,
                test_data=load_prompts_reranking(args),
                num_samples=args.num_samples,
                gen_rerank_fn=genai_gen_reranking if args.genai else None
            )
        elif task == "text-chat":
            tokenizer = load_tokenizer(args)

            if tokenizer is not None and tokenizer.chat_template is None:
                raise ValueError(
                    "Tokenizer for model type 'text-chat' has no 'chat_template' defined. "
                    "WWB can't start an evaluation in text-chat mode, "
                    "please, specify chat_template or use --model-type text. "
                )

            if args.genai:
                gen_answer_fn = genai_gen_chat_text
            else:
                gen_answer_fn = None

            return EvaluatorCLS(
                base_model=base_model,
                gt_data=args.gt_data,
                test_data=get_prompts(),
                tokenizer=tokenizer,
                similarity_model_id=args.data_encoder,
                num_samples=args.num_samples,
                max_new_tokens=args.max_new_tokens,
                empty_adapters=args.empty_adapters,
                gen_answer_fn=gen_answer_fn,
                num_assistant_tokens=(int(args.num_assistant_tokens) if args.num_assistant_tokens is not None else 0),
                assistant_confidence_threshold=(
                    float(args.assistant_confidence_threshold)
                    if args.assistant_confidence_threshold is not None
                    else 0.0
                ),
                device=args.device,
                generation_config_extra=args.generation_config_extra,
            )
        elif task == "visual-text-chat":
            processor, config = load_processor(args)
            tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else load_tokenizer(args)
            # If base_model/target_model is provided, wwb will generate data and the chat_template should be defined.
            # If test_data only is provided, wwb will not generate data and the chat_template is not necessary.
            if (
                (args.base_model is not None or args.target_model is not None)
                and getattr(processor, "chat_template", None) is None
                and getattr(tokenizer, "chat_template", None) is None
            ):
                raise ValueError(
                    "Model has no 'chat_template' defined, but was run with model-type 'visual-text-chat'. "
                    "WWB can't start an evaluation in visual-text-chat mode, "
                    "please, specify chat_template or use --model-type visual-text. "
                )

            if config and is_model_with_automatic_crop(config) and args.hf:
                crop_question = False
            else:
                crop_question = True

            return EvaluatorCLS(
                base_model=base_model,
                gt_data=args.gt_data,
                test_data=get_prompts(),
                tokenizer=tokenizer,
                num_samples=args.num_samples,
                similarity_model_id=args.data_encoder,
                max_new_tokens=args.max_new_tokens,
                gen_answer_fn=genai_gen_visual_text_chat if args.genai else None,
                processor=processor,
                pruning_ratio=args.pruning_ratio,
                relevance_weight=args.relevance_weight,
                crop_question=crop_question,
                device=args.device,
                generation_config_extra=args.generation_config_extra,
            )
        elif task == "speech-recognition":
            needs_audio = args.base_model is not None or args.target_model is not None
            return EvaluatorCLS(
                base_model=base_model,
                gt_data=args.gt_data,
                test_data=load_audio_dataset(args) if needs_audio else None,
                max_new_tokens=args.max_new_tokens,
                num_samples=args.num_samples,
                speech_language=args.speech_language,
            )
        else:
            raise ValueError(f"Unsupported task: {task}")
    except KeyError as e:
        # A registered task means the KeyError came from the evaluator body, not this lookup.
        if task in EVALUATOR_REGISTRY:
            raise
        raise ValueError(
            f"Attempted to load evaluator for '{task}', but no evaluator for this model type found! "
            f"Supported model types: {', '.join(EVALUATOR_REGISTRY.keys())}. Details:\n",
            e
        )


def print_text_results(evaluator):
    metric_of_interest = "similarity"
    worst_examples = evaluator.worst_examples(
        top_k=5, metric=metric_of_interest)
    for i, e in enumerate(worst_examples):
        ref_text = ""
        actual_text = ""
        diff = ""
        for l1, l2 in zip_longest(e["source_model"].splitlines(), e["optimized_model"].splitlines(), fillvalue=""):
            if l1 == "" and l2 == "":
                continue
            ref_text += l1 + "\n"
            actual_text += l2 + "\n"
            diff += diff_strings(l1, l2) + "\n"

        logger.info(
            "======================================================================================================="
        )
        logger.info("## Prompt %d:\n%s\n", i + 1, e["prompt"])
        logger.info("## Metric value:%.4f\n", e[metric_of_interest])
        logger.info("## Reference text:\n%s\n", ref_text)
        logger.info("## Actual text:\n%s\n", actual_text)
        logger.info("## Diff:\n%s\n", diff)


def print_text_results_metrics_list(evaluator, metric_of_interest=None):
    worst_examples = evaluator.worst_examples(top_k=5, metric=metric_of_interest)
    for i, e in enumerate(worst_examples):
        logger.info(
            "======================================================================================================="
        )
        logger.info("## Prompt %d:\n%s\n", i + 1, e["prompt"])
        logger.info("## %s value:%.4f\n", metric_of_interest, e[metric_of_interest])

        if metric_of_interest in [Metrics.DIVERGENCY.value, Metrics.SIMILARITY.value]:
            ref_text = ""
            actual_text = ""
            diff = ""
            for l1, l2 in zip_longest(e["source_model"].splitlines(), e["optimized_model"].splitlines(), fillvalue=""):
                if l1 == "" and l2 == "":
                    continue
                ref_text += l1 + "\n"
                actual_text += l2 + "\n"
                diff += diff_strings(l1, l2) + "\n"

            logger.info("## Reference text:\n%s\n", ref_text)
            logger.info("## Actual text:\n%s\n", actual_text)
            logger.info("## Diff:\n%s\n", diff)


def print_image_results(evaluator):
    metric_of_interest = "similarity"
    pd.set_option('display.max_colwidth', None)
    worst_examples = evaluator.worst_examples(
        top_k=5, metric=metric_of_interest)
    logger.info("TOP WORST RESULTS")
    for i, e in enumerate(worst_examples):
        logger.info(
            "======================================================================================================="
        )
        logger.info(f"Top-{i + 1} example:")
        logger.info(f"\n{e}")


def print_embeds_results(evaluator):
    metric_of_interest = "similarity"
    worst_examples = evaluator.worst_examples(
        top_k=5, metric=metric_of_interest)
    logger.info("TOP WORST RESULTS")
    for i, e in enumerate(worst_examples):
        logger.info(
            "======================================================================================================="
        )
        logger.info(f"Top-{i + 1} example:")
        logger.info("## Passages num:\n%s\n", len(e["passages"]))
        logger.info(f"## Similarity:\n{e['similarity']:.5}\n")
        logger.info("## Source:\n%s\n", e["source_model"])
        logger.info("## Optimized:\n%s\n", e["optimized_model"])


def print_rag_results(evaluator):
    metric_of_interest = "similarity"
    worst_examples = evaluator.worst_examples(
        top_k=5, metric=metric_of_interest)
    logger.info("TOP WORST RESULTS")
    for i, e in enumerate(worst_examples):
        logger.info(
            "======================================================================================================="
        )
        logger.info(f"Top-{i + 1} example:")
        logger.info("## Query:\n%s\n", e["query"])
        logger.info("## Passages num:\n%s\n", len(e["passages"]))
        logger.info(f"## Similarity:\n{e['similarity']:.5}\n")
        logger.info("## Difference in scores pre texts:\n%s\n", e["per_text_scores_diff"])


def _format_score(score):
    if pd.isna(score):
        return "N/A"
    return f"{score:.5f}"


def _log_speech_metrics_summary(all_metrics: pd.DataFrame) -> None:
    if all_metrics is None or all_metrics.empty:
        logger.info(all_metrics)
        return

    row = all_metrics.iloc[[0]]
    overall_col = "overall similarity"
    component_cols = ["speaker score", "content score", "duration score", "acoustic score"]

    if overall_col not in row.columns:
        logger.info(all_metrics)
        return

    overall_df = row[[overall_col]]
    present_component_cols = [column for column in component_cols if column in row.columns]
    component_df = row[present_component_cols]
    logger.info("%s\n%s", overall_df.to_string(index=True), component_df.to_string(index=True))


def _format_metrics_summary(all_metrics: pd.DataFrame) -> str:
    return all_metrics.to_string(index=True, float_format=lambda value: f"{value:.7f}")


def print_speech_results(evaluator):
    metric_of_interest = "overall similarity"
    worst_examples = evaluator.worst_examples(top_k=5, metric=metric_of_interest)
    logger.info("TOP WORST RESULTS")
    for i, e in enumerate(worst_examples):
        logger.info(
            "======================================================================================================="
        )
        logger.info(f"Top-{i + 1} example:")
        logger.info("## Prompt:\n%s\n", e["prompt"])
        logger.info("## overall similarity: %s", _format_score(e["overall similarity"]))
        logger.info("## speaker score: %s", _format_score(e["speaker score"]))
        logger.info("## content score: %s", _format_score(e["content score"]))
        logger.info("## duration score: %s", _format_score(e["duration score"]))
        logger.info("## acoustic score: %s", _format_score(e.get("acoustic score")))
        logger.info("## Reference audio path:\n%s\n", e["source_model"])
        logger.info("## Target audio path:\n%s\n", e["optimized_model"])


def main():
    args = parse_args()
    check_args(args)

    if args.base_model is not None and args.gt_data is None:
        args.gt_data = DEFAULT_GT_DATA
        logger.warning(
            f"--gt-data was not provided, ground truth data will be saved to '{os.path.abspath(args.gt_data)}'"
        )

    if args.num_assistant_tokens is not None:
        logger.warning(
            "--num-assistant-tokens is DEPRECATED and will be removed soon. "
            "Please use --sd-generation-config '{\"num_assistant_tokens\": N}' instead."
        )
    if args.assistant_confidence_threshold is not None:
        logger.warning(
            "--assistant-confidence-threshold is DEPRECATED and will be removed soon. "
            "Please use --sd-generation-config '{\"assistant_confidence_threshold\": X}' instead."
        )

    # Parse --sd-generation-config and override cmdline params if specified
    if args.sd_generation_config is not None:
        gen_cfg = get_json_config(args.sd_generation_config)
        if not isinstance(gen_cfg, dict):
            raise ValueError(f"--sd-generation-config must be a JSON object, got {type(gen_cfg).__name__}")
        logger.info(f"sd_generation_config: {gen_cfg}")
        validated = {}
        for k, v in gen_cfg.items():
            if k not in SD_GENERATION_CONFIG_SUPPORTED_KEYS:
                logger.warning(f"Key '{k}' in --sd-generation-config is not supported, skipping")
                continue
            validated[k] = _validate_sd_config_value(k, v, SD_GENERATION_CONFIG_SUPPORTED_KEYS[k])
        if "num_assistant_tokens" in validated:
            args.num_assistant_tokens = validated["num_assistant_tokens"]
            logger.info(f"num_assistant_tokens (final): {args.num_assistant_tokens}")
        if "assistant_confidence_threshold" in validated:
            args.assistant_confidence_threshold = validated["assistant_confidence_threshold"]
            logger.info(f"assistant_confidence_threshold (final): {args.assistant_confidence_threshold}")
        if validated.get("num_assistant_tokens", 0) and validated.get("assistant_confidence_threshold", 0.0):
            raise ValueError(
                "Parameters 'assistant_confidence_threshold' and 'num_assistant_tokens' are mutually exclusive in --sd-generation-config"
            )
        if ("branching_factor" in validated or "tree_depth" in validated) and validated.get(
            "assistant_confidence_threshold", 0.0
        ):
            raise ValueError(
                "EAGLE3 mode (branching_factor/tree_depth) does not support assistant_confidence_threshold; set it to 0.0"
            )
        if args.model_type in ("text", "text-chat"):
            args.generation_config_extra = {
                k: v
                for k, v in validated.items()
                if k not in ("num_assistant_tokens", "assistant_confidence_threshold")
            }
        else:
            args.generation_config_extra = dict(validated)
    else:
        args.generation_config_extra = {}

    version_str = f'openvino runtime version: {ov.get_version()}'
    if args.genai:
        try:
            import openvino_genai
        except ImportError:
            logger.error(
                "Failed to import openvino_genai package. Please install it.")
            exit(-1)
        version_str += f', genai version: {openvino_genai.__version__}'
    logger.info(version_str)

    kwargs = {}
    if args.cb_config:
        kwargs["cb_config"] = get_json_config(args.cb_config)
        logger.info(f"cb_config: {kwargs['cb_config']}")
    if args.from_onnx:
        kwargs["from_onnx"] = args.from_onnx
    if args.gguf_file:
        kwargs["gguf_file"] = args.gguf_file
    if args.torch_dtype is not None:
        kwargs["torch_dtype"] = args.torch_dtype
    if args.adapters is not None:
        kwargs["adapters"] = args.adapters
        if args.alphas is not None:
            kwargs["alphas"] = args.alphas
        else:
            kwargs["alphas"] = [1.0] * len(args.adapters)
    kwargs["empty_adapters"] = args.empty_adapters
    if args.les_predictor is not None:
        kwargs["les_predictor"] = args.les_predictor
    if args.model_type in ("text-embedding", "image-embedding", "video-embedding"):
        kwargs["embeds_pooling"] = args.embeds_pooling_type
        kwargs["embeds_normalize"] = args.embeds_normalize
        kwargs["embeds_padding_side"] = args.embeds_padding_side
        kwargs["embeds_batch_size"] = args.embeds_batch_size
    if args.model_type == "text-to-image":
        kwargs["image_size"] = args.image_size

    if args.draft_model is not None:
        kwargs["draft_model"] = args.draft_model
        kwargs["draft_device"] = args.draft_device
        draft_cb_config = None
        if args.draft_cb_config is not None:
            draft_cb_config = get_json_config(args.draft_cb_config)
            logger.info(f"draft_cb_config: {draft_cb_config}")
        kwargs["draft_cb_config"] = draft_cb_config

    # Create TaylorSeerCacheConfig for text-to-image, text-to-video, and image-to-video pipelines
    taylorseer_config = None
    if (
        args.taylorseer_config
        and args.genai
        and args.model_type in ["text-to-image", "text-to-video", "image-to-video"]
    ):
        ts_cfg = get_json_config(args.taylorseer_config)
        if not isinstance(ts_cfg, dict):
            raise ValueError(f"--taylorseer-config must be a JSON object, got {type(ts_cfg).__name__}")
        taylorseer_config = openvino_genai.TaylorSeerCacheConfig()
        taylorseer_config.cache_interval = ts_cfg.get("cache_interval", 3)
        taylorseer_config.disable_cache_before_step = ts_cfg.get("disable_cache_before_step", 6)
        taylorseer_config.disable_cache_after_step = ts_cfg.get("disable_cache_after_step", -2)
        logger.info(f"TaylorSeer config: {taylorseer_config}")

    if args.model_type == "speech-generation" and args.vocoder_path is not None:
        kwargs["vocoder_path"] = args.vocoder_path

    if args.model_type == "speech-recognition":
        kwargs["speech_language"] = args.speech_language

    kwargs["llamacpp_n_ctx"] = args.llamacpp_n_ctx
    if args.llamacpp and args.metrics and Metrics.KL_DIVERGENCY.value in args.metrics:
        kwargs["llamacpp_logits_all"] = True

    if args.base_model is not None:
        base_model = load_model(
            args.model_type,
            args.base_model,
            args.device,
            args.ov_config,
            args.hf,
            args.genai,
            args.llamacpp,
            **kwargs,
        )

        # Set TaylorSeer config via generation config if applicable
        if taylorseer_config is not None and base_model is not None:
            generation_config = base_model.get_generation_config()
            generation_config.taylorseer_config = taylorseer_config
            base_model.set_generation_config(generation_config)

        evaluator = create_evaluator(base_model, args)

        if args.gt_data:
            evaluator.dump_gt(args.gt_data)
        del base_model
    elif args.gt_data and os.path.exists(args.gt_data):
        evaluator = create_evaluator(None, args)
    else:
        raise ValueError(
            f"Ground-truth data file '{args.gt_data}' does not exist and no base model "
            "was provided. Please supply a valid --gt-data path or set --base-model."
        )

    if args.target_data or args.target_model:
        if args.target_data and os.path.exists(args.target_data):
            all_metrics_per_question, all_metrics = evaluator.score(
                args.target_data,
                None,
                output_dir=args.output,
                verbose=args.verbose,
            )
        else:
            target_model = load_model(
                args.model_type,
                args.target_model,
                args.device,
                args.ov_config,
                args.hf,
                args.genai,
                args.llamacpp,
                **kwargs
            )

            # Set TaylorSeer config via generation config if applicable
            if taylorseer_config is not None and target_model is not None:
                generation_config = target_model.get_generation_config()
                generation_config.taylorseer_config = taylorseer_config
                target_model.set_generation_config(generation_config)

            all_metrics_per_question, all_metrics = evaluator.score(
                target_model,
                evaluator.get_generation_fn()
                if args.genai or args.llamacpp or args.model_type == "speech-generation"
                else None,
                output_dir=args.output,
                verbose=args.verbose,
            )
        logger.info("Metrics for model: %s", args.target_model)
        if args.model_type == "speech-generation":
            _log_speech_metrics_summary(all_metrics)
        else:
            logger.info("%s", _format_metrics_summary(all_metrics))

        if args.output:
            os.makedirs(args.output, exist_ok=True)
            df = pd.DataFrame(all_metrics_per_question)
            df.to_csv(os.path.join(args.output, "metrics_per_question.csv"))
            df = pd.DataFrame(all_metrics)
            df.to_csv(os.path.join(args.output, "metrics.csv"))
            evaluator.dump_predictions(os.path.join(args.output, "target.csv"))

    if args.verbose and (args.target_model or args.target_data):
        if args.model_type in [
            "text-agent",
            "text-chat",
            "visual-text",
            "visual-text-agent",
            "visual-video-text",
            "visual-text-chat",
            "speech-recognition",
            "visual-text-only",
        ]:
            print_text_results(evaluator)
        elif args.model_type in ["text"]:
            for metrcis in args.metrics:
                print_text_results_metrics_list(evaluator, metrcis)
        elif (
            "text-to-image" in args.model_type
            or "image-to-image" in args.model_type
            or "text-to-video" in args.model_type
            or "image-to-video" in args.model_type
        ):
            print_image_results(evaluator)
        elif args.model_type in ["speech-generation"]:
            print_speech_results(evaluator)
        elif args.model_type in ["text-embedding", "video-embedding", "image-embedding"]:
            print_embeds_results(evaluator)
        elif args.model_type in ['text-reranking']:
            print_rag_results(evaluator)


if __name__ == "__main__":
    main()

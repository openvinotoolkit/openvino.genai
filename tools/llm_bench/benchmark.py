# -*- coding: utf-8 -*-
# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
import os
import sys
import argparse
import logging as log
from openvino import get_version
import torch
import traceback
import llm_bench_utils.output_csv
import llm_bench_utils.output_json
import task.visual_language_generation as bench_vlm
import task.visual_language_generation_chat as bench_vlm_chat
import task.text_generation as bench_text
import task.text_generation_chat as bench_text_chat
import task.image_generation as bench_image
import task.video_generation as bench_video
import task.super_resolution_generation as bench_ldm_sr
import task.speech_to_text_generation as bench_speech
import task.embedding as bench_text_embed
import task.text_to_speech_generation as bench_text_to_speech
import task.text_reranker as bench_text_rerank
from llm_bench_utils.model_utils import analyze_args, get_ir_conversion_frontend, get_model_precision
from llm_bench_utils.memory_monitor import MemoryMonitorHandler


DEFAULT_TORCH_THREAD_NUMS = 16


def positive_integer(x):
    x = int(x)
    if x < 0:
        raise argparse.ArgumentTypeError("Minimum input value is 0")
    return x


def greater_than_zero(x):
    x = int(x)
    if x < 1:
        raise argparse.ArgumentTypeError("Minimum input value is 1")
    return x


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


class NewlineHelpFormatter(argparse.ArgumentDefaultsHelpFormatter):
    def _split_lines(self, text, width):
        lines = []
        for line in text.splitlines():
            lines.extend(super()._split_lines(line, width))
        return lines


def get_argparser():
    parser = argparse.ArgumentParser("LLM benchmarking tool", add_help=True, formatter_class=NewlineHelpFormatter)
    parser.add_argument(
        "-m",
        "--model",
        help="model folder including IR files or PyTorch files or path to GGUF model",
        required=True,
        default=argparse.SUPPRESS,
    )
    parser.add_argument("-d", "--device", default="cpu", help="inference device")
    parser.add_argument("-r", "--report", help="report csv")
    parser.add_argument("-rj", "--report_json", help="report json")
    parser.add_argument(
        "-f", "--framework", default="ov", choices={"ov", "pt"}, help="inference framework, ov: OpenVINO, pt: PyTorch"
    )
    parser.add_argument("-p", "--prompt", default=None, help="one prompt")
    parser.add_argument(
        "-pf",
        "--prompt_file",
        nargs="+",
        default=None,
        help="Prompt file(s) in jsonl format. Multiple prompt files should be separated with space(s).",
    )
    parser.add_argument(
        "-pi",
        "--prompt_index",
        nargs="+",
        type=positive_integer,
        default=None,
        help="Run the specified prompt index. You can specify multiple prompt indexes, separated by spaces.",
    )
    parser.add_argument("--media", default=None, help="Media file path for speech or visual models.")
    parser.add_argument(
        "-ic",
        "--infer_count",
        default=None,
        type=greater_than_zero,
        help="set the output token size, the value must be greater than 0.",
    )
    parser.add_argument(
        "-n",
        "--num_iters",
        default=0,
        type=positive_integer,
        help="number of benchmarking iterations, "
        "if the value is greater than 0, the average numbers exclude the first(0th) iteration,\n"
        "if the value equals 0 (default), execute the warm-up iteration(0th iteration).",
    )
    parser.add_argument(
        "-i", "--images", default=None, help="test images for vision tasks. Can be directory or path to single image"
    )
    parser.add_argument(
        "-v", "--video", default=None, help="test video for vision tasks. Can be directory or path to single video"
    )
    parser.add_argument(
        "-s",
        "--seed",
        type=int,
        default=42,
        required=False,
        help="specific random seed to generate fix result. Default 42.",
    )
    parser.add_argument(
        "-lc",
        "--load_config",
        default=None,
        required=False,
        help="""[DEPRECATED] please, use --ov-config \n
        Path to JSON file or string in JSON format to load customized OpenVINO Runtime configurations.\n """,
    )
    parser.add_argument(
        "-ov-c",
        "--ov-config",
        default=None,
        required=False,
        help="""Path to JSON file or string in JSON format to load customized OpenVINO Runtime configurations.\n
        Example for OpenVINO: {"INFERENCE_PRECISION_HINT": "f32", "KV_CACHE_PRECISION": "f32", "DYNAMIC_QUANTIZATION_GROUP_SIZE": 0}\n
        Additional option for OpenVINO GenAI: {"ATTENTION_BACKEND": "SDPA"}\n
        Example for PyTorch: {"PREC_BF16":true}. PyTorch currently only supports bf16 settings.\n
        Example of setting option via string in Linux/Windows cmd: "{\\"ATTENTION_BACKEND\\": \\"SDPA\\"}" \n
        Example of setting option via string in PowerShell: '{\\"ATTENTION_BACKEND\\": \\"SDPA\\"}' """,
    )
    parser.add_argument(
        "-mc",
        "--memory_consumption",
        default=0,
        required=False,
        type=int,
        help="Enables memory usage monitoring mode. \n"
        "0 = off (default). \n"
        "1 = thread, compilation and warm-up(creats on compilation and on warm-up separately); \n"
        "2 = thread, compilation and all iterations(creats on compilation and on each iteration separately); \n"
        "3 = separate process, compilation and warm-up; \n"
        "4 = separate process, compilation and all iterations. \n"
        "Warning: concurrent memory and performance benchmarking is not recommended. \n"
        "Performance impact can be reduced with longer --memory_consumption_cooldown "
        "and --memory_consumption_interval values, though some degradation is unavoidable.",
    )
    parser.add_argument(
        "--memory_consumption_cooldown",
        default=None,
        type=int,
        help="Sleep interval in seconds before start of execution of each prompt (cooldown).",
    )
    parser.add_argument(
        "--memory_consumption_interval",
        default=0.01,
        required=False,
        type=float,
        help="Sampling interval (in s.) for monitoring memory consumption. Lower values increase measurement precision"
        "but may degrade performance/latency. Avoid running memory consumption and performance benchmarks concurrently.",
    )
    parser.add_argument(
        "-mc_dir",
        "--memory_consumption_dir",
        default=None,
        required=False,
        type=str,
        help="Path to store memory consumption logs and chart. "
        "Defaults to ./memory_consumption for process-based monitoring (--memory_consumption 3 or 4).",
    )
    parser.add_argument(
        "--memory_sampler",
        default="base",
        choices=["base", "win-gpu", "full", "mac"],
        type=str.lower,  # normalise e.g. 'WIN-GPU'/'Full' -> 'win-gpu'/'full' before choices validation
        required=False,
        help="Memory sampler implementation to use when process-based monitoring is active.\n"
        "(--memory_consumption 3 or 4).\n"
        "Possible values:\n"
        "  base (default) — MemorySamplerBase: cross-platform sampler built on\n"
        "                   psutil.memory_info(). Collects RSS, VMS, Private and\n"
        "                   system-wide RAM. Works on Linux, macOS and Windows.\n"
        "  win-gpu        — MemorySamplerWinGPU: same RAM metrics as base plus, when\n"
        "                   the optional *wmi* package is installed (pip install wmi),\n"
        "                   two per-GPU-adapter metrics: gpu_<index>_ded (dedicated\n"
        "                   VRAM) and gpu_<index>_shr (shared system RAM). Sourced\n"
        "                   from GPUAdapterMemory perf counters (Windows 10 1709+),\n"
        "                   so integrated GPUs report real usage via the shared pool\n"
        "                   instead of a constant 0. Windows only; falls back to\n"
        "                   MemorySamplerBase on other platforms.\n"
        "  full           — MemorySamplerFull: same RAM metrics as base plus uss, pss\n"
        "                   and swap from psutil.memory_full_info() (reads /proc smaps).\n"
        "                   More accurate 'real' footprint but slower. Linux only;\n"
        "                   on macOS falls back to mac, elsewhere to base.\n"
        "  mac            — MemorySamplerMac: same RAM metrics as base plus foot, the\n"
        "                   physical footprint from libproc proc_pid_rusage (what\n"
        "                   Activity Monitor shows: incl. compressed and GPU/Metal\n"
        "                   memory). macOS only; falls back to base on other platforms.",
    )
    parser.add_argument(
        "-bs", "--batch_size", type=greater_than_zero, default=1, required=False, help="Batch size value"
    )
    parser.add_argument(
        "--num_videos_per_prompt",
        type=greater_than_zero,
        default=1,
        required=False,
        help="Number of videos generated per prompt for video generation; multiplies the number of outputs.",
    )
    parser.add_argument(
        "--num_beams",
        type=int,
        default=1,
        help="Number of beams in the decoding strategy, activates beam_search if greater than 1",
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
        required=False,
        help="Float value from 0 to 1, control the trade-off between diversity and relevance for visual tokens pruning, "
        "a value of 0 disables relevance weighting, while higher values (up to 1.0) emphasize relevance, "
        "making pruning more conservative on borderline tokens.",
    )
    parser.add_argument(
        "--torch_compile_backend",
        default=None,
        required=False,
        help="Enables running the torch.compile() with specified backend: pytorch or openvino (default)",
    )
    parser.add_argument(
        "--torch_compile_dynamic",
        action="store_true",
        help="Enables dynamic shape tracking for torch.compile()",
    )
    parser.add_argument(
        "--torch_compile_options",
        default=None,
        required=False,
        help="Options for torch.compile() in JSON format",
    )
    parser.add_argument(
        "--torch_compile_input_module",
        default=None,
        required=False,
        help="Specifies the module to decorate with torch.compile(). By default, parent module will be decorated.",
    )
    parser.add_argument("--convert_tokenizer", action="store_true", help="Convert tokenizer to OpenVINO format")
    parser.add_argument(
        "--subsequent",
        action="store_true",
        help="Run all iterations of one prompt before moving to the next (prompt-major).\n"
        "When absent (default), every prompt is run once per iteration (interleaved).\n"
        "Applies to all tasks; see 'Iteration order' in README.md — video generation\n"
        "and super-resolution did not follow this before and their ordering changed.",
    )
    parser.add_argument("-od", "--output_dir", help="Save the input text and generated text, images to files")
    parser.add_argument(
        "--genai",
        action="store_true",
        help="[DEPRECATED] Use OpenVINO GenAI optimized pipelines for benchmarking. Enabled by default",
    )
    parser.add_argument("--optimum", action="store_true", help="Use Optimum Intel pipelines for benchmarking")
    parser.add_argument("--from_onnx", action="store_true", help="Allow initialize Optimum OpenVINO model using ONNX")
    parser.add_argument(
        "--lora",
        nargs="*",
        required=False,
        default=None,
        help="Path to LoRA adapters for using OpenVINO GenAI optimized pipelines with LoRA for benchmarking",
    )
    parser.add_argument("--lora_alphas", nargs="*", help="Alphas params for LoRA adapters.", required=False, default=[])
    parser.add_argument(
        "--lora_mode", choices=["auto", "fuse", "static", "static_rank", "dynamic"], help="LoRA adapters loading mode"
    )
    parser.add_argument("--empty_lora", action="store_true", help="Inference with empty LoRA config")
    parser.add_argument(
        "--les_predictor",
        required=False,
        default=None,
        help="Path to the LES (lookahead expert scheduling) predictor file (.safetensors) of a Mixture-of-Experts model "
        "for OpenVINO GenAI text generation. The GPU uses it with MoE offloading "
        '(e.g. --load_config with {"OFFLOAD_RATIO": 50}) '
        "to prefetch the experts of the next MoE layer; devices without LES support ignore it.",
    )
    parser.add_argument(
        "--taylorseer_config",
        required=False,
        default=None,
        help="Path to JSON file or JSON string with TaylorSeer cache configuration for GenAI video/image pipelines. "
        "Supported keys: 'cache_interval', 'disable_cache_before_step', 'disable_cache_after_step'. "
        "Pass '{\"disable_cache_after_step\": 0}' to disable TaylorSeer caching when it is enabled by default.",
    )
    parser.add_argument(
        "--use_cb",
        action="store_true",
        help="Deprecated, will be removed soon! Continues batching mode is used by default. "
        'To switch to SPDA mode, please, set up {"ATTENTION_BACKEND": "SDPA"} in --ov-config.',
    )
    parser.add_argument(
        "--cb_config",
        required=False,
        default=None,
        help="Path to file with Continuous Batching Scheduler settings or dict",
    )
    parser.add_argument(
        "--draft_model",
        required=False,
        default=None,
        help="Path to draft model folder including IR files for Speculative decoding generation",
    )
    parser.add_argument(
        "--draft_device", required=False, default=None, help="Inference device for Speculative decoding of draft model"
    )
    parser.add_argument(
        "--draft_cb_config",
        required=False,
        default=None,
        help="Path to file with Continuous Batching Scheduler settings or dict for Speculative decoding of draft model",
    )
    parser.add_argument(
        "--draft-ov-config",
        default=None,
        required=False,
        help="""Path to JSON file or string in JSON format to load customized OpenVINO Runtime configurations for draft model """,
    )
    parser.add_argument(
        "--num_assistant_tokens",
        required=False,
        default=None,
        help="[DEPRECATED, will be removed soon. Please use --sd_generation_config instead.] "
        "Config option num_assistant_tokens for Speculative decoding and Prompt Lookup decoding",
        type=int,
    )
    parser.add_argument(
        "--assistant_confidence_threshold",
        required=False,
        default=None,
        help="[DEPRECATED, will be removed soon. Please use --sd_generation_config instead.] "
        "Config option assistant_confidence_threshold for Speculative decoding",
        type=float,
    )
    parser.add_argument(
        "--sd_generation_config",
        required=False,
        default=None,
        help="Path to JSON file or JSON string with speculative decoding generation config parameters (e.g. branching_factor, tree_depth for EAGLE3 Top-K).",
    )
    parser.add_argument(
        "--max_ngram_size",
        required=False,
        default=None,
        help="Config option max_ngram_size for Prompt Lookup decoding",
        type=int,
    )
    parser.add_argument(
        "--end_token_stopping",
        action="store_true",
        help="Stop the generation even if output token size does not achieve infer_count or max token size ({DEFAULT_OUTPUT_TOKEN_SIZE}}).",
    )
    parser.add_argument(
        "--set_torch_thread", default=0, type=greater_than_zero, help="Set the number of Torch thread. "
    )
    parser.add_argument(
        "-tl",
        "--tokens_len",
        type=int,
        required=False,
        help="The length of tokens print each time in streaming mode, chunk streaming.",
    )
    parser.add_argument(
        "--streaming", action="store_true", help="Set whether to use streaming mode, only applicable to LLM."
    )
    parser.add_argument(
        "--num_steps",
        type=greater_than_zero,
        required=False,
        help="Number of inference steps for Image and Video Generation.",
    )
    parser.add_argument(
        "--height",
        type=greater_than_zero,
        required=False,
        help="Generated image height. Applicable only for Image and Video Generation.",
    )
    parser.add_argument(
        "--width",
        type=greater_than_zero,
        required=False,
        help="Generated image width. Applicable only for Image and Video Generation.",
    )
    parser.add_argument(
        "--static_reshape",
        action="store_true",
        help="Reshape image generation pipeline to specific width & height at pipeline creation time. Applicable for Image and Video Generation.",
    )
    parser.add_argument(
        "--frame_rate",
        type=float,
        required=False,
        help="Frame rate for video generation and saving. Applicable only for Video Generation.",
    )
    parser.add_argument(
        "--num_frames",
        type=greater_than_zero,
        required=False,
        help="Number of frames in generated video. Applicable only for Video Generation.",
    )
    parser.add_argument("--negative_prompt", type=str, required=False, help="Negative prompts for Video Generation.")
    parser.add_argument(
        "-mi",
        "--mask_image",
        default=None,
        help="Mask image for Inpainting pipelines. Can be directory or path to single image. Applicable for Image Generation.",
    )
    parser.add_argument(
        "-t",
        "--task",
        default=None,
        choices=[
            "text_gen",
            "text_gen_chat",
            "image_gen",
            "visual_text_gen",
            "visual_text_gen_chat",
            "speech_to_text",
            "image_cls",
            "code_gen",
            "ldm_super_resolution",
            "embed",
            "text_embed",
            "text_rerank",
            "text_to_speech",
            "text-to-image",
            "image-to-image",
            "text-to-video",
            "image-to-video",
            "inpainting",
        ],
        help="[DEPRECATED] please, use --model-type. The --task to setup the pipeline type",
    )
    parser.add_argument(
        "--model-type",
        default=None,
        choices=[
            "text",
            "text-chat",
            "visual-text",
            "visual-text-chat",
            "speech-recognition",
            "image_cls",
            "code_gen",
            "ldm_super_resolution",
            "embedding",
            "embedding",
            "text-reranking",
            "speech-generation",
            "text-to-image",
            "image-to-image",
            "text-to-video",
            "image-to-video",
            "image-inpainting",
        ],
        help=(
            "The type of model to use for the pipeline. This replaces the deprecated --task argument.\n"
            "text (prev text_gen) - for causal text generation, \n"
            "text-chat (prev text_gen_chat) - for causal text generation in chat mode, \n"
            "visual-text (prev visual_text_gen)- for Visual Language Models with image inputs, \n"
            "visual-text-chat (prev visual_text_gen_chat) - for Visual Language Models with image inputs in chat mode, \n"  #
            "text-to-image - for image generation, \n"
            "image-to-image - for image generation based on image and prompt, \n"
            "image-inpainting (prev inpainting) - for image generation based on image, mask and prompt, \n"
            "text-to-video - for video generation, \n"
            "image-to-video - for video generation conditioned on an input image and prompt, \n"
            "text-reranking (prev text_rerank) - for reranking a list of texts based on relevance to query, \n"
            "embedding (prev text_embed/embed) - for creation of embedding for a list of texts, \n"
            "speech-generation (prev text-to-speech) - for text to speech generation, \n"
            "speech-recognition (prev speech_to_text) - for speech to text generation, with native ASR models (FunASR) "
            "or audio-capable multimodal models"
        ),
    )
    parser.add_argument(
        "--strength",
        type=float,
        default=None,
        help="Applicable for Image to image/Inpainting pipelines. Indicates extent to transform the reference `image`. Must be between 0 and 1.",
    )
    parser.add_argument(
        "--disable_prompt_permutation",
        action="store_true",
        help="Disable modification prompt from run to run to allow prefix caching",
    )
    parser.add_argument(
        "--embedding_pooling",
        choices=["cls", "mean", "last_token"],
        default=None,
        help="Pooling type CLS or MEAN for encoders, LAST_TOKEN for decoders. "
        "Different post-processing is applied depending on the padding side. Applicable only for text embeddings",
    )
    parser.add_argument(
        "--embedding_normalize", action="store_true", help="Normalize embeddings. Applicable only for text embeddings"
    )
    parser.add_argument(
        "--embedding_pad_to_max_length",
        action="store_true",
        help="Pad embeddings. Applicable only for text embeddings",
    )
    parser.add_argument(
        "--embedding_max_length",
        type=int,
        default=None,
        help="Max length for text embeddings. Input text will be padded or truncated to specified value",
    )
    parser.add_argument(
        "--embedding_padding_side",
        choices=["left", "right"],
        default=None,
        help="Side to use for padding 'left' or 'right'. Applicable only for text embeddings",
    )
    parser.add_argument(
        "--embedding_prompt",
        type=str,
        default=None,
        help="Instruction/system prompt used to guide embedding generation for Qwen3-VL-Embedding "
        "(distinct from -p/--prompt, which is the content being embedded). Ignored by non-Qwen3-VL "
        'embedding models. Defaults to "Represent the user\'s input."',
    )
    parser.add_argument(
        "--reranking_max_length",
        type=int,
        default=None,
        help="Max length for text reranking. Input text will be padded or truncated to specified value",
    )
    parser.add_argument(
        "--reranking_top_n", type=int, default=3, help="Number of top results to return for text reranking"
    )
    parser.add_argument(
        "--texts",
        nargs="+",
        default=None,
        help="List of candidates for reranking based on their relevance to a prompt(query). Applicable for Text Rerank pipeline.",
    )
    parser.add_argument(
        "--texts_file",
        nargs="+",
        default=None,
        help="Texts file(s) in jsonl format with candidates for reranking based on relevance to a prompt(query). "
        "Multiple files should be separated with space(s). Applicable for Text Rerank pipeline.",
    )
    parser.add_argument(
        "--apply_chat_template",
        action="store_true",
        help="Apply chat template for LLM. By default chat template is not applied. It's better to use with --disable_prompt_permutation,"
        " otherwise the prompt will be modified after applying the chat template, so the structure of chat template will not be kept.",
    )
    parser.add_argument(
        "--speaker_embeddings",
        type=str,
        default=None,
        help="Path to .bin or .pt file with speaker embeddings for text to speech scenarios",
    )
    parser.add_argument("--vocoder_path", type=str, default=None, help="Path to vocoder  for text to speech scenarios")
    parser.add_argument(
        "--speech_language",
        type=str,
        default="",
        help="Speech language for text-to-speech models. For Kokoro this can be one of en-us, en-gb, es, fr-fr, hi, it, pt-br, ja, zh",
    )
    parser.add_argument(
        "--speech_voice",
        type=str,
        default="",
        help=(
            "Speech voice for text-to-speech models. For Kokoro defaults to af_heart. For Qwen3-Omni defaults to Ethan."
        ),
    )
    parser.add_argument(
        "--speech_instruct",
        type=str,
        default="",
        help="Instruction text for Qwen3-TTS VoiceDesign/CustomVoice models.",
    )
    parser.add_argument(
        "--speech_ref_audio",
        dest="speech_ref_audio",
        type=str,
        default="",
        help="Reference WAV file path for Qwen3-TTS Base voice cloning (required for Base models).",
    )
    parser.add_argument(
        "--speech_ref_text",
        dest="speech_ref_text",
        type=str,
        default="",
        help="Optional reference transcript for Qwen3-TTS Base ICL mode.",
    )
    parser.add_argument(
        "-vf",
        "--video_frames",
        type=int,
        default=None,
        help="controller of video frames to process (required frame number if positive or decimation factor if negative)",
    )
    parser.add_argument(
        "--chat_iter",
        type=greater_than_zero,
        default=None,
        help="Use with --task text_gen_chat. The chat will run chat-iter iterations with the one prompt."
        " Alternative option is setup prompts list in JSONL via -pf option."
        " The parameter specifies the amount of the chat iterations.",
    )
    parser.add_argument(
        "--full_chat",
        action="store_true",
        help="Use with --task text_gen_chat and optimum-intel/PyTorch backends. "
        "Benchmark will send the full chat history as input for generation on each turn. By default, only the new prompt is used.",
    )
    parser.add_argument(
        "-np",
        "--num_prefill_tokens",
        type=greater_than_zero,
        default=None,
        help="Use with --task text_gen/visual_text_gen. "
        "Specifies the number of prefill tokens to use for generation. \n"
        "If this number is not specified or is greater than the tokens in the prompt, the entire prompt is used for generation.\n"
        "If this number is less than the tokens in the prompt, llm_bench trims prompt and takes only the first prefill tokens.\n",
    )
    dataset_group = parser.add_argument_group(
        "Hugging Face dataset",
        "Read prompts and image from a Hugging Face dataset. Dataset is loading in streaming mode. "
        "Applicable for --model-type text and visual-text (--task text_gen and visual_text_gen).",
    )
    dataset_group.add_argument(
        "--dataset",
        default=None,
        help="Hugging Face dataset name, e.g. lmms-lab/VQAv2.",
    )
    dataset_group.add_argument(
        "--dataset_subset",
        default=None,
        help="Dataset subset (config name), if applicable.",
    )
    dataset_group.add_argument(
        "--dataset_split", default="test", help="Dataset split, e.g. 'train', 'validation', 'test'."
    )
    dataset_group.add_argument(
        "--dataset_column",
        nargs="+",
        default=[],
        help="Dataset column(s) with inputs. Positional order: text, image, "
        "e.g. '--dataset_column question image'. Columns can also be set by role: "
        "'--dataset_column text=question'. Image columns are applicable "
        "only for  --model-type visual-text (--task visual_text_gen).",
    )
    dataset_group.add_argument(
        "--dataset_samples",
        default=10,
        type=greater_than_zero,
        help="Number of samples to read from the dataset.",
    )
    dataset_group.add_argument(
        "--dataset_seed",
        default=None,
        type=int,
        help="Seed to shuffle the dataset before reading samples. The same seed gives the same samples. "
        "If not set, the first --dataset_samples samples are read without shuffling.",
    )

    return parser.parse_args()


CASE_TO_BENCH = {
    "text_gen": bench_text.run_text_generation_benchmark,
    "text_gen_chat": bench_text_chat.run_text_generation_benchmark,
    "image_gen": bench_image.run_image_generation_benchmark,
    "video_gen": bench_video.run_video_generation_benchmark,
    "code_gen": bench_text.run_text_generation_benchmark,
    "ldm_super_resolution": bench_ldm_sr.run_ldm_super_resolution_benchmark,
    "speech_to_text": bench_speech.run_speech_2_txt_benchmark,
    "visual_text_gen": bench_vlm.run_visual_language_generation_benchmark,
    "visual_text_gen_chat": bench_vlm_chat.run_visual_language_generation_benchmark,
    "text_embed": bench_text_embed.run_text_embddings_benchmark,
    "text_to_speech": bench_text_to_speech.run_text_2_speech_benchmark,
    "text_rerank": bench_text_rerank.run_text_reranker_benchmark,
}


def main():
    logging_kwargs = {"encoding": "utf-8"} if sys.version_info[1] > 8 else {}
    log.basicConfig(
        format="[ %(levelname)s ] %(message)s",
        level=os.environ.get("LOGLEVEL", log.INFO),
        stream=sys.stdout,
        **logging_kwargs,
    )
    args = get_argparser()
    memory_data_collector = MemoryMonitorHandler(args)

    if args.num_assistant_tokens is not None:
        log.warning(
            "--num_assistant_tokens is DEPRECATED and will be removed soon. "
            "Please use --sd_generation_config '{\"num_assistant_tokens\": N}' instead."
        )
    if args.assistant_confidence_threshold is not None:
        log.warning(
            "--assistant_confidence_threshold is DEPRECATED and will be removed soon. "
            "Please use --sd_generation_config '{\"assistant_confidence_threshold\": X}' instead."
        )

    if args.tokens_len is not None and not args.streaming:
        log.error("--tokens_len requires --streaming to be set.")
        exit(1)
    if args.streaming and args.tokens_len is None:
        log.error("--streaming requires --tokens_len to be set.")
        exit(1)
    model_path, framework, model_args = analyze_args(args)
    # Set the device for running OpenVINO backend for torch.compile()
    if model_args["torch_compile_backend"]:
        ov_torch_backend_device = str(args.device)
        os.putenv("OPENVINO_TORCH_BACKEND_DEVICE", ov_torch_backend_device.upper())
        os.system("echo [ INFO ] OPENVINO_TORCH_BACKEND_DEVICE=$OPENVINO_TORCH_BACKEND_DEVICE")

    out_str = "Model path={}".format(model_path)
    if framework == "ov":
        out_str += ", openvino runtime version: {}".format(get_version())
        if not model_args["optimum"]:
            import openvino_genai

            out_str += ", genai version: {}".format(openvino_genai.__version__)
        if model_args["config"].get("PREC_BF16") and model_args["config"]["PREC_BF16"] is True:
            log.warning("[Warning] Param bf16/prec_bf16 only work for framework pt. It will be disabled.")
        if "cpu" in args.device.lower():
            env_omp = os.getenv("OMP_WAIT_POLICY")
            if env_omp is None or env_omp != "PASSIVE":
                log.warning(
                    "It is recommended to set the environment variable OMP_WAIT_POLICY to PASSIVE, "
                    "so that OpenVINO inference can use all CPU resources without waiting."
                )
            original_torch_thread_nums = torch.get_num_threads()
            if args.set_torch_thread > 0:
                torch.set_num_threads(int(args.set_torch_thread))
            else:
                half_nums_of_torch_threads = original_torch_thread_nums / 2
                if model_args["num_beams"] > 1:
                    torch.set_num_threads(int(half_nums_of_torch_threads))
                else:
                    if half_nums_of_torch_threads > DEFAULT_TORCH_THREAD_NUMS:
                        torch.set_num_threads(DEFAULT_TORCH_THREAD_NUMS)
                    else:
                        half_nums_of_torch_threads = (
                            int(half_nums_of_torch_threads) if int(half_nums_of_torch_threads) else 1
                        )
                        torch.set_num_threads(int(half_nums_of_torch_threads))
            log.info(
                f"The num_beams is {model_args['num_beams']}, update Torch thread num from {original_torch_thread_nums}"
                f" to {torch.get_num_threads()}, avoid to use the CPU cores for OpenVINO inference."
            )
    log.info(out_str)

    try:
        if model_args["use_case"].task in ["text_gen", "text_gen_chat", "code_gen"]:
            iter_data_list, pretrain_time, iter_timestamp = CASE_TO_BENCH[model_args["use_case"].task](
                model_path,
                framework,
                args.device,
                args.tokens_len,
                args.streaming,
                model_args,
                args.num_iters,
                memory_data_collector,
            )
        else:
            iter_data_list, pretrain_time, iter_timestamp = CASE_TO_BENCH[model_args["use_case"].task](
                model_path, framework, args.device, model_args, args.num_iters, memory_data_collector
            )
        memory_data_collector.update_marker("stop")

        if args.report is not None or args.report_json is not None:
            model_precision = ""
            if framework == "ov":
                ir_conversion_frontend = get_ir_conversion_frontend(model_args["model_name"], model_path.parts)
                if ir_conversion_frontend != "":
                    framework = framework + "(" + ir_conversion_frontend + ")"
                model_precision = get_model_precision(model_path.parts)
            if args.report is not None:
                llm_bench_utils.output_csv.write_result(
                    args.report,
                    model_args["model_name"],
                    framework,
                    args.device,
                    model_args,
                    iter_data_list,
                    pretrain_time,
                    model_precision,
                    iter_timestamp,
                    memory_data_collector,
                )
            if args.report_json is not None:
                llm_bench_utils.output_json.write_result(
                    args.report_json,
                    model_args["model_name"],
                    framework,
                    args.device,
                    model_args,
                    iter_data_list,
                    pretrain_time,
                    model_precision,
                    iter_timestamp,
                    memory_data_collector,
                )
    except Exception:
        log.error("An exception occurred")
        log.info(traceback.format_exc())
        exit(1)
    finally:
        memory_data_collector.stop()


if __name__ == "__main__":
    main()

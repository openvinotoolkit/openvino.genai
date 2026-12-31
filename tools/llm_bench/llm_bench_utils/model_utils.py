# -*- coding: utf-8 -*-
# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
import os
import io
import json
import platform
import torch
import librosa
import numpy as np
import urllib.request
import logging as log
from pathlib import Path
from llm_bench_utils.config_class import PA_ATTENTION_BACKEND
from llm_bench_utils.tts_utils import (
    SPEECHT5_SPEAKER_EMB_SHAPE,
    KOKORO_SPEAKER_EMB_SHAPE,
    is_kokoro_model_id,
    get_qwen3_tts_variant,
)
from urllib.parse import urlparse

KNOWN_PRECISIONS = [
    'FP32', 'FP16',
    'FP16-INT8', 'INT8', 'INT8_compressed_weights', 'INT8_quantized', 'PT_compressed_weights',
    'OV_FP32-INT8', 'OV_FP16-INT8',
    'OV_FP32-INT8_ASYM', 'OV_FP32-INT8_SYM', 'OV_FP16-INT8_ASYM', 'OV_FP16-INT8_SYM', 'OV_FP16-INT8_ASYM_HYBRID',
    'PT_FP32-INT8', 'PT_FP16-INT8', 'PT_FP32-INT8_ASYM', 'PT_FP32-INT8_SYM', 'PT_FP16-INT8_ASYM', 'PT_FP16-INT8_SYM',
    'GPTQ_INT4-FP32', 'GPTQ_INT4-FP16', 'INT4',
    'OV_FP16-INT4_SYM', 'OV_FP16-INT4_ASYM', 'OV_FP32-INT4_SYM', 'OV_FP32-INT4_ASYM',
    'OV_FP32-4BIT_DEFAULT', 'OV_FP16-4BIT_DEFAULT', 'OV_FP32-4BIT_MAXIMUM', 'OV_FP16-4BIT_MAXIMUM']


def get_param_from_file(args, input_key):
    """Read the input data from args or from the --prompt_file(s).

    A third value is returned too: for each entry of the data list the prompt file
    it was read from (None when it comes from the command line). Media paths in a prompt file are
    relative to that file, so they must be resolved against it, not against the first prompt file.
    """
    is_json_data = False
    data_list = []
    sources = []
    if args['prompt_file'] is None:
        if not isinstance(input_key, (list, tuple)):
            if args[input_key] is None:
                if args["use_case"].task in ["text_gen", "text_gen_chat", "text_embed", "text2speech"]:
                    data_list.append("What is OpenVINO?")
                elif args["use_case"].task in ["text_rerank"]:
                    data_list.append("What are the main features of Intel Core Ultra processors?")
                elif args["use_case"].task == "code_gen":
                    data_list.append("def print_hello_world():")
                elif args["use_case"].task == "image_gen":
                    data_list.append("sailing ship in storm by Leonardo da Vinci")
                elif args["use_case"].task == "video_gen":
                    data_list.append({"prompt": "cat plays with ball on the christmas tree"})
                else:
                    raise RuntimeError(f'== {input_key} and prompt file is empty ==')
            elif args[input_key] is not None and args['prompt_file'] is not None:
                raise RuntimeError(f'== {input_key} and prompt file should not exist together ==')
            else:
                if args[input_key] is not None:
                    if args[input_key] != '':
                        data_list.append(args[input_key])
                    else:
                        raise RuntimeError(f'== {input_key} path should not be empty string ==')
        else:
            if args["use_case"].task not in [
                "visual_text_gen",
                "visual_text_gen_chat",
                "image_gen",
                "video_gen",
                "text_embed",
            ]:
                raise RuntimeError(
                    "Multiple sources for benchmarking supported for Visual Language Models / Image To Image Models / Inpainting Models / Multimodal Embeddings"
                )
            data_dict = {}
            if "media" in input_key:
                if args["media"] is None and args["images"] is None:
                    if args["use_case"].task in ["visual_text_gen", "visual_text_gen_chat"]:
                        if args["video"] is None and args["media"] is None:
                            log.warn("Input image/video is not provided. Only text generation part will be evaluated")
                    elif args["use_case"].task == "text_embed":
                        pass
                    elif args["use_case"].task != "image_gen":
                        raise RuntimeError("No input image. ImageToImage/Inpainting Models cannot start generation without one. Please, provide an image.")
                else:
                    data_dict["media"] = args["media"] if args["media"] is not None else args["images"]
            if "video" in input_key and args["video"] is not None:
                data_dict["video"] = args["video"]

            if args["prompt"] is None:
                if args["use_case"].task in ["visual_text_gen", "visual_text_gen_chat"]:
                    data_dict["prompt"] = "What is OpenVINO?" if data_dict.get("media") is None else "Describe image"
                elif args["use_case"].task == "image_gen":
                    data_dict["prompt"] = "sailing ship in storm by Leonardo da Vinci"
                elif args["use_case"].task == "video_gen":
                    data_dict["prompt"] = "A cat plays with ball on the christmas tree"
                elif args["use_case"].task == "text_embed":
                    # media-only embedding is valid, no text is added in that case
                    has_media = data_dict.get("media") is not None or data_dict.get("video") is not None
                    data_dict["prompt"] = "" if has_media else "What is OpenVINO?"
            else:
                data_dict["prompt"] = args["prompt"]
            if "negative_prompt" in input_key:
                if args.get("negative_prompt"):
                    data_dict["negative_prompt"] = args["negative_prompt"]
                else:
                    data_dict["negative_prompt"] = "worst quality, inconsistent motion, blurry, jittery, distorted"
            if "mask_image" in input_key:
                if args.get("mask_image"):
                    data_dict["mask_image"] = args["mask_image"]
                else:
                    raise RuntimeError("Mask image is not provided. Inpainting Models cannot start of generation without it. Please, provide a mask image.")
            data_list.append(data_dict)
    else:
        input_prompt_list = args['prompt_file']
        is_json_data = True
        for input_prompt in input_prompt_list:
            if input_prompt.endswith('.jsonl'):
                if os.path.exists(input_prompt):
                    log.info(f'Read prompts from {input_prompt}')
                    with open(input_prompt, 'r', encoding='utf-8') as f:
                        for line in f:
                            data = json.loads(line)
                            data_list.append(data)
                            sources.append(input_prompt)
                else:
                    raise RuntimeError(f'== The prompt file:{input_prompt} does not exist ==')
            else:
                raise RuntimeError(f'== The prompt file:{input_prompt} should be ended with .jsonl ==')
    return data_list, is_json_data, sources or [None] * len(data_list)


def with_prompt_files(items, sources):
    """Pair parsed prompt entries with the prompt file each was read from.

    The parse_*_json_data helpers return one entry per prompt file line, in order, so *items*
    and *sources* (get_param_from_file's third value) match one to one.
    """
    if len(items) != len(sources):
        raise RuntimeError(f"== {len(items)} parsed prompts for {len(sources)} prompt file lines ==")
    return zip(items, sources)


def read_wav(filepath, sampling_rate):
    filepath_str = str(filepath)

    parsed = urlparse(filepath_str)
    if parsed.scheme in {"http", "https"}:
        with urllib.request.urlopen(filepath_str) as response:  # nosec B310 check exists above
            raw_speech = librosa.load(io.BytesIO(response.read()), sr=sampling_rate)
            return raw_speech[0]

    raw_speech = librosa.load(filepath_str, sr=sampling_rate)
    return raw_speech[0]


def resolve_model_dir(model_path: str | Path) -> Path:
    # Accepts a model dir or a path to an OpenVINO .xml; returns the dir holding the model.
    p = Path(model_path)
    if p.name.endswith("xml"):
        # The IR file sits in the model directory (openvino_model.xml next to config.json).
        return p.parent
    return p


def is_pa_supported():
    # same rule as is_paged_attention_available() in src/cpp/src/utils.cpp
    machine = platform.machine().lower()
    if machine in ("x86_64", "amd64"):
        return True
    if machine in ("aarch64", "arm64") and platform.system() == "Linux":
        try:
            with open("/proc/cpuinfo") as f:
                return any(line.startswith("Features") and "sve" in line.split() for line in f)
        except OSError:
            return False
    return False


def set_default_param_for_ov_config(ov_config):
    # With this PR https://github.com/huggingface/optimum-intel/pull/362, we are able to disable model cache
    if 'CACHE_DIR' not in ov_config:
        ov_config['CACHE_DIR'] = ''


TASK_ALIASES = {"embed": "text_embed"}

# Role in --dataset_column -> key in the prompt dict used by llm_bench (see parse_vlm_json_data)
DATASET_COLUMN_ROLES = {"text": "prompt", "image": "media"}


def parse_dataset_columns(columns):
    # Plain names are assigned by position (text, image), 'role=name' items are assigned by role.
    roles = list(DATASET_COLUMN_ROLES)
    if len(columns) > len(roles):
        raise RuntimeError(f"--dataset_column accepts up to {len(roles)} columns ({', '.join(roles)}), got {columns}")
    parsed = {}
    for position, item in enumerate(columns):
        role, sep, name = item.partition("=")
        if not sep:
            role, name = roles[position], item
        if role not in DATASET_COLUMN_ROLES:
            raise RuntimeError(
                f"Unknown role '{role}' in --dataset_column '{item}', expected one of: {', '.join(roles)}"
            )
        if not name:
            raise RuntimeError(f"Empty column name in --dataset_column '{item}'")
        if DATASET_COLUMN_ROLES[role] in parsed:
            raise RuntimeError(f"--dataset_column sets the {role} column more than once, got {columns}")
        parsed[DATASET_COLUMN_ROLES[role]] = name
    if "prompt" not in parsed:
        raise RuntimeError(f"--dataset_column must contain a text column, got {columns}")
    return parsed


MODEL_TYPE_ON_TASK_MAPPING = {
    "text": "text_gen",
    "text-chat": "text_gen_chat",
    "visual-text": "visual_text_gen",
    "text-to-image": "text-to-image",
    "text-to-video": "text-to-video",
    "image-to-video": "image-to-video",
    "speech-generation": "text_to_speech",
    "visual-text-chat": "visual_text_gen_chat",
    "image-inpainting": "inpainting",
    "embedding": "text_embed",
    "text-reranking": "text_rerank",
    "speech-recognition": "speech_to_text",
}


def analyze_args(args):
    args.task = TASK_ALIASES.get(args.task, args.task)
    model_args = {}
    model_args['prompt'] = args.prompt
    model_args['prompt_file'] = args.prompt_file
    model_args["dataset"] = args.dataset
    model_args["dataset_subset"] = args.dataset_subset
    model_args["dataset_split"] = args.dataset_split
    model_args["dataset_columns"] = parse_dataset_columns(args.dataset_column) if args.dataset is not None else None
    model_args["dataset_samples"] = args.dataset_samples
    model_args["dataset_seed"] = args.dataset_seed
    model_args['infer_count'] = args.infer_count
    model_args["num_steps"] = args.num_steps
    model_args["height"] = args.height
    model_args["width"] = args.width
    model_args['images'] = args.images
    model_args['video'] = args.video
    model_args['seed'] = args.seed
    model_args['mem_consumption'] = args.memory_consumption
    model_args['batch_size'] = args.batch_size
    model_args['num_beams'] = args.num_beams
    model_args['torch_compile_backend'] = args.torch_compile_backend
    model_args['torch_compile_dynamic'] = args.torch_compile_dynamic
    model_args['torch_compile_options'] = args.torch_compile_options
    model_args['torch_compile_input_module'] = args.torch_compile_input_module
    model_args['media'] = args.media
    model_args["static_reshape"] = args.static_reshape
    model_args["num_frames"] = args.num_frames
    model_args["frame_rate"] = args.frame_rate
    model_args["negative_prompt"] = args.negative_prompt
    model_args["mask_image"] = args.mask_image
    model_args["task"] = (
        MODEL_TYPE_ON_TASK_MAPPING.get(args.model_type, args.model_type) if args.model_type else args.task
    )
    model_args["speech_language"] = args.speech_language
    model_args["speech_voice"] = args.speech_voice
    model_args["speech_instruct"] = args.speech_instruct
    model_args["speech_ref_audio"] = args.speech_ref_audio
    model_args["speech_ref_text"] = args.speech_ref_text
    model_args["strength"] = args.strength
    model_args["emb_pooling_type"] = args.embedding_pooling
    model_args["emb_normalize"] = args.embedding_normalize
    model_args["emb_max_length"] = args.embedding_max_length
    model_args["emb_padding_side"] = args.embedding_padding_side
    model_args["emb_pad_to_max_length"] = args.embedding_pad_to_max_length
    model_args["emb_prompt"] = args.embedding_prompt
    model_args['rerank_max_length'] = args.reranking_max_length
    model_args["rerank_top_n"] = args.reranking_top_n
    model_args["rerank_texts"] = args.texts
    model_args["rerank_texts_file"] = args.texts_file
    model_args["apply_chat_template"] = args.apply_chat_template
    model_args["video_frames"] = args.video_frames
    model_args["pruning_ratio"] = args.pruning_ratio
    model_args["relevance_weight"] = args.relevance_weight
    model_args["num_prefill_tokens"] = args.num_prefill_tokens
    optimum = args.optimum

    if optimum and args.genai:
        raise RuntimeError("`--genai` and `--optimum` can not be selected in the same time")
    if args.from_onnx and not optimum:
        log.warning("ONNX model initialization supported only using Optimum. Benchmarking will be switched to this backend")
        optimum = True
    model_args["optimum"] = optimum
    model_args["genai"] = not optimum
    model_args["from_onnx"] = args.from_onnx

    has_torch_compile_options = any(
        [
            args.torch_compile_options is not None,
            args.torch_compile_input_module is not None,
            args.torch_compile_dynamic,
        ]
    )
    if model_args["torch_compile_backend"] is None and has_torch_compile_options:
        log.warning("torch.compile configuration options provided, but backend is not selected, openvino backend will be used")
        model_args["torch_compile_backend"] = "openvino"
    model_args['convert_tokenizer'] = args.convert_tokenizer
    model_args['subsequent'] = args.subsequent
    model_args['output_dir'] = args.output_dir
    model_args['lora'] = args.lora
    model_args['lora_alphas'] = args.lora_alphas
    model_args['lora_mode'] = args.lora_mode
    model_args["empty_lora"] = args.empty_lora
    model_args["les_predictor"] = args.les_predictor
    model_args["taylorseer_config"] = get_config(args.taylorseer_config) if args.taylorseer_config else None
    model_args["devices"] = args.device
    model_args["prompt_index"] = [] if args.prompt_index is not None else None
    if model_args["prompt_index"] is not None:
        # Deduplication
        [model_args["prompt_index"].append(i) for i in args.prompt_index if i not in model_args["prompt_index"]]
    model_args["end_token_stopping"] = args.end_token_stopping

    model_framework = args.framework
    model_path = Path(args.model)
    if model_args["torch_compile_backend"]:
        log.info("Setting Framework to PyTorch Since torch_compile_backend is provided.")
        model_framework = 'pt'
    if not model_path.exists():
        raise RuntimeError(f'==Failure FOUND==: Incorrect model path:{model_path}')
    use_case = None
    model_name = None
    model_type = None
    if model_framework in ('ov', 'pt'):
        from llm_bench_utils.get_use_case import get_use_case

        use_case, model_type, model_name = get_use_case(Path(args.model), model_args["task"])
        use_case.model_type = model_type
    model_args["use_case"] = use_case
    model_args["model_type"] = model_type
    model_args["is_kokoro_model"] = use_case.task == "text_to_speech" and is_kokoro_model_id(model_path)
    model_args["is_omni_model"] = isinstance(model_type, str) and model_type.startswith("qwen3-omni")
    model_args["qwen3_tts_variant"] = get_qwen3_tts_variant(model_path) if use_case.task == "text_to_speech" else None
    model_args["is_qwen3_tts_model"] = (
        use_case.task == "text_to_speech" and isinstance(model_type, str) and model_type.startswith("qwen3-tts")
    )
    if args.dataset is not None:
        if use_case.task not in ["text_gen", "visual_text_gen"]:
            raise RuntimeError(
                f"--dataset is supported only for text_gen and visual_text_gen tasks, got {use_case.task}"
            )
        if use_case.task == "text_gen" and len(model_args["dataset_columns"]) > 1:
            raise RuntimeError(
                f"Image dataset columns are supported only for visual_text_gen task, got {args.dataset_column}"
            )
        conflicting_args = [
            name for name in ["prompt", "prompt_file", "media", "images", "video"] if getattr(args, name) is not None
        ]
        if conflicting_args:
            raise RuntimeError(f"--dataset can not be used together with: {', '.join(conflicting_args)}")
    if use_case.task == "code_gen" and not model_args["prompt"] and not model_args["prompt_file"]:
        model_args["prompt"] = "def print_hello_world():"
    model_args["config"] = {}
    # load_config was used previously, as part of the argument alignment moving to --ov_config
    # support both for now
    ov_config = args.ov_config if args.ov_config is not None else args.load_config
    if ov_config is not None:
        config = get_config(ov_config)
        if type(config) is dict and len(config) > 0:
            model_args["config"] = config
    if model_framework == "ov":
        set_default_param_for_ov_config(model_args["config"])
        if "ATTENTION_BACKEND" not in model_args["config"] and not optimum and args.device.upper() != "NPU":
            if (
                use_case.task in ["text_gen", "text_gen_chat", "visual_text_gen", "visual_text_gen_chat"]
                and is_pa_supported()
            ):
                model_args["config"]["ATTENTION_BACKEND"] = PA_ATTENTION_BACKEND
        log.info(f"OV Config={model_args['config']}")
    elif model_framework == 'pt':
        log.info(f"PT Config={model_args['config']}")
    model_args['model_name'] = model_name

    model_args["disable_prompt_permutation"] = args.disable_prompt_permutation
    # prompt_permutation is designed to bypass the prefix-caching optimization in PA mode
    # NPU does not support PA
    if args.device.upper() == "NPU":
        model_args["disable_prompt_permutation"] = True

    cb_config = None
    if args.cb_config:
        cb_config = get_config(args.cb_config)
    model_args["cb_config"] = cb_config
    model_args['draft_model'] = args.draft_model
    model_args['draft_device'] = args.draft_device
    model_args["draft_ov_config"] = {}
    if args.draft_ov_config is not None:
        draft_ov_config = get_config(args.draft_ov_config)
        if type(draft_ov_config) is dict and len(draft_ov_config) > 0:
            set_default_param_for_ov_config(draft_ov_config)
            model_args["draft_ov_config"] = draft_ov_config
    draft_cb_config = None
    if args.draft_cb_config:
        draft_cb_config = get_config(args.draft_cb_config)
    model_args["draft_cb_config"] = draft_cb_config
    model_args["num_assistant_tokens"] = args.num_assistant_tokens
    model_args["assistant_confidence_threshold"] = args.assistant_confidence_threshold
    model_args["max_ngram_size"] = args.max_ngram_size
    sd_generation_config = None
    if args.sd_generation_config:
        sd_generation_config = get_config(args.sd_generation_config)
        if not isinstance(sd_generation_config, dict):
            raise ValueError(f"--sd_generation_config must be a JSON object, got {type(sd_generation_config).__name__}")
    model_args["sd_generation_config"] = sd_generation_config

    model_args['speaker_embeddings'] = None
    if args.speaker_embeddings:
        expected_shape = KOKORO_SPEAKER_EMB_SHAPE if model_args["is_kokoro_model"] else SPEECHT5_SPEAKER_EMB_SHAPE
        model_args["speaker_embeddings"] = get_speaker_embeddings(
            args.speaker_embeddings, expected_shape=expected_shape
        )
    model_args["vocoder_path"] = args.vocoder_path
    if model_args["vocoder_path"] and not Path(model_args["vocoder_path"]).exists():
        raise RuntimeError(f"==Failure FOUND==: Incorrect vocoder path:{model_args['vocoder_path']}")

    model_args["chat_iter"] = args.chat_iter
    if model_args["use_case"].task == "text_gen_chat":
        if args.chat_iter is not None and args.prompt_file is not None:
            log.warning(
                "`--chat_iter` can't be combined with `--prompt_file`, llm_bench will ignore `--chat_iter` and take prompts from prompt_file for generation"
            )
            model_args["chat_iter"] = None
        elif args.chat_iter is None and args.prompt_file is None:
            model_args["chat_iter"] = 1

    model_args["full_chat"] = args.full_chat
    if args.device.upper() == "NPU" and not model_args["full_chat"]:
        log.warning("NPU requires full chat history; enabling --full_chat.")
        model_args["full_chat"] = True

    return model_path, model_framework, model_args


def get_config(config):
    if Path(config).is_file():
        with open(config, 'r') as f:
            try:
                ov_config = json.load(f)
            except Exception:
                raise RuntimeError(f'==Parse file:{config} failure, json format is incorrect ==')
    else:
        try:
            ov_config = json.loads(config)
        except Exception:
            raise RuntimeError(f'==Parse config:{config} failure, json format is incorrect ==')
    return ov_config


def get_ir_conversion_frontend(cur_model_name, model_name_list):
    ir_conversion_frontend = ''
    idx = 0
    for model_name in model_name_list:
        # idx+1 < len(model_name_list) to avoid out of bounds index of model_name_list
        if model_name == cur_model_name and idx + 1 < len(model_name_list):
            ir_conversion_frontend = model_name_list[idx + 1]
            break
        idx = idx + 1
    return ir_conversion_frontend


def get_model_precision(model_name_list):
    model_precision = 'unknown'
    # Search from right to left of model path
    for i in range(len(model_name_list) - 1, -1, -1):
        for precision in KNOWN_PRECISIONS:
            if model_name_list[i] == precision:
                model_precision = precision
                break
        if model_precision != 'unknown':
            break
    return '' if model_precision == 'unknown' else model_precision


def init_timestamp(num_iters, prompt_list, prompt_idx_list):
    iter_timestamp = {}
    for num in range(num_iters + 1):
        iter_timestamp[num] = {}
        for idx, input_text in enumerate(prompt_list):
            p_idx = prompt_idx_list[idx]
            iter_timestamp[num][p_idx] = {}
    return iter_timestamp


def resolve_media_file_path(file_path, prompt_file_path):
    if not file_path:
        return file_path
    if not (file_path.startswith("http://") or file_path.startswith("https://")):
        media_file_path = Path(file_path)
        if media_file_path.is_absolute():
            return str(media_file_path.resolve())
        return str((Path(prompt_file_path).parent / media_file_path).resolve())
    return file_path


def get_version_in_format_to_pars(version):
    processed_version = version
    if "-" in processed_version:
        ov_major_version, dev_info = version.split("-", 1)
        commit_id = dev_info.split("-")[0]
        processed_version = f"{ov_major_version}-{commit_id}"
    return processed_version


def get_speaker_embeddings(speaker_embeddings_file, expected_shape=(1, 512)):
    speaker_embeddings = None
    if Path(speaker_embeddings_file).is_file():
        if ('.pt' in speaker_embeddings_file):
            try:
                speaker_embeddings = torch.load(speaker_embeddings_file)
            except Exception:
                raise RuntimeError(f'==Parse file with torch: {speaker_embeddings_file} failure, format is incorrect ==')
        else:
            try:
                speaker_embeddings = np.fromfile(speaker_embeddings_file, dtype=np.float32)
                speaker_embeddings = torch.from_numpy(speaker_embeddings)
            except Exception:
                raise RuntimeError(f'==Parse config: {speaker_embeddings_file} failure, format is incorrect ==')
        if speaker_embeddings.numel() != np.prod(expected_shape):
            raise RuntimeError(f"==Expected {np.prod(expected_shape)} elements, but got {speaker_embeddings.numel()} in {speaker_embeddings_file}==")
        speaker_embeddings = speaker_embeddings.reshape(expected_shape)
    else:
        raise RuntimeError(f'==Failure FOUND==: Incorrect speaker embeddings file path:{speaker_embeddings_file}')

    return speaker_embeddings


def setup_gen_config_use_custom_args():
    from optimum.intel.utils.import_utils import is_transformers_version

    additional_args = {}
    if is_transformers_version(">=", "4.51") and is_transformers_version("<", "5.0"):
        additional_args["use_model_defaults"] = False
    return additional_args

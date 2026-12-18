# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import os
import json
import logging as log
from pathlib import Path
from typing import Optional, Tuple
import llm_bench_utils.model_utils as model_utils
from llm_bench_utils.config_class import (
    USE_CASES,
    UseCaseImageGen,
    UseCaseVideoGen,
)
from wrappers.forced_aligner import is_qwen3_forced_aligner_config

KNOWN_FRAMEWORKS = ['pytorch', 'ov', 'dldt']

OTHER_IGNORE_MODEL_PATH_PARTS = ['compressed_weights']

IGNORE_MODEL_PATH_PARTS_SET = {
    x.lower() for x in (KNOWN_FRAMEWORKS + model_utils.KNOWN_PRECISIONS + OTHER_IGNORE_MODEL_PATH_PARTS)
}

# --- 1. Constants for maintainability ---
# Use a set for efficient 'in' checks.
DIFFUSERS_PIPELINE_TYPES = {
    "StableDiffusionPipeline",
    "StableDiffusionXLPipeline",
    "StableDiffusion3Pipeline",
    "StableDiffusionInpaintPipeline",
    "StableDiffusionXLInpaintPipeline",
    "FluxPipeline",
    "Flux2KleinPipeline",
    "LatentConsistencyModelPipeline",
    "QwenImagePipeline",
    "QwenImage21Pipeline",
    "ZImagePipeline",
}

IMAGE_GEN_TASKS = {v["name"] for v in UseCaseImageGen.TASK.values()}
VIDEO_GEN_TASKS = {v["name"] for v in UseCaseVideoGen.TASK.values()}


# --- 2. Helper function to reduce repetition (DRY Principle) ---
def log_and_return(case, model_type: str, model_name: str):
    """A helper to standardize success logging and returning."""
    log.info(f'==SUCCESS FOUND==: use_case: {case.task}, model_type: {model_type}, model_Name: {model_name}')
    return case, model_type, model_name


def get_possible_use_cases(task: Optional[str], strict: bool = False):
    """Return candidate use cases for a task, mapping image/video sub-tasks to USE_CASES keys."""
    if not task:
        return sum(USE_CASES.values(), [])
    if task in IMAGE_GEN_TASKS:
        task_key = "image_gen"
    elif task in VIDEO_GEN_TASKS:
        task_key = "video_gen"
    else:
        task_key = task
    return USE_CASES[task_key] if strict else USE_CASES.get(task_key, [])


def safe_json_load(file_path: Path) -> Optional[dict]:
    """Safely loads a JSON file, returning None on failure."""
    try:
        if file_path.is_file():
            return json.loads(file_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as e:
        log.warning(f"Could not read or parse JSON file at {file_path}: {e}")
    return None


def get_model_name(model_path: Path, task: Optional[str] = None) -> Tuple[Optional[object], Optional[str], Optional[str]]:
    """
    Attempts to extract the model name and its use case/type from the given path.
    Falls back to extracting a name from the path if no match is found.
    """
    path = os.path.abspath(model_path)
    model_parts = path.split(os.sep)

    # Determine possible use cases based on task
    possible_use_cases = get_possible_use_cases(task)

    # Search for matching model type in path parts; prefer the longest matching prefix
    # so that e.g. "qwen3-vl" wins over "qwen3" and "llava-next" wins over "llava".
    for part in reversed(model_parts):
        best_match = None
        for use_case in possible_use_cases:
            for model_type in use_case.supported_model_types:
                if part.lower().startswith(model_type):
                    if best_match is None or len(model_type) > len(best_match[1]):
                        best_match = (use_case, model_type, part)
        if best_match is not None:
            return best_match

    # Fallback to extracting model name from path
    model_name = get_model_name_with_path_part(model_path)
    return None, None, model_name


def get_model_name_with_path_part(model_name_or_path: Path) -> Optional[str]:
    """
    Extracts a model name from the path, ignoring known framework/precision keywords.
    """
    model_path = Path(model_name_or_path)
    for part in reversed(model_path.parts):
        if part.lower() not in IGNORE_MODEL_PATH_PARTS_SET:
            return part
    return None


def normalize_model_ids(model_ids_list):
    return [m_id[:-1] if m_id.endswith('_') else m_id for m_id in model_ids_list]


def get_use_case_by_model_id(model_id, task=None):
    possible_use_cases = get_possible_use_cases(task, strict=True)
    model_use_case, model_type = None, None
    for use_case in possible_use_cases:
        for m_type in normalize_model_ids(use_case.supported_model_types):
            # TODO go to equality and raise error if use_cases is already found, as it will mean that
            # model with that task can be applicable to execute with different pipelines and user doesn't specify one
            if not model_id.lower().startswith(m_type.lower()):
                continue

            if model_use_case is not None and model_use_case.task != use_case.task:
                log.warning(
                    f"Model id `{model_id}` matches multiple use cases: "
                    f"`{model_use_case.task}` and `{use_case.task}`. "
                    f"Use case `{model_use_case.task}` will be used. "
                    f"To select a specific task, set `-t`/`--task`."
                )
            else:
                model_use_case = use_case
                model_type = m_type

    if model_use_case is None and task:
        # first use case is the default/most common, the following ones reflect specific cases
        model_use_case = possible_use_cases[0]
        model_type = model_id

    return model_use_case, model_type


def get_use_case(model_path: Path, task: Optional[str] = None):
    """
    Determines the use case, model type, and name for a given model.

    It tries several strategies in order:
    1. Diffusers: Checks for a 'model_index.json'.
    2. Transformers: Checks for a 'config.json'.
    3. GGUF: Inspects metadata if the file has a '.gguf' extension.
    4. Fallback: Uses an initial guess based on the model name.
    """
    # --- 3. Normalize input to a Path object once ---
    cur_case, cur_model_type, cur_model_name = get_model_name(model_path, task)
    model_dir = model_utils.resolve_model_dir(model_path)

    # Strategy 1: Check for a Diffusers model via 'model_index.json'
    if diffusers_config := safe_json_load(model_dir / "model_index.json"):
        if (pipe_type := diffusers_config.get("_class_name")) in DIFFUSERS_PIPELINE_TYPES:
            model_type = pipe_type.replace("Pipeline", "")
            use_case, _ = get_use_case_by_model_id(model_type, "image_gen")
            return log_and_return(use_case, model_type, cur_model_name)
        if (pipe_type := diffusers_config.get("_class_name")) in ["LTXPipeline", "LTX2Pipeline"]:
            model_type = pipe_type.replace("Pipeline", "")
            return log_and_return(USE_CASES["video_gen"][0], model_type, cur_model_name)

    # Strategy 2 & 3: Determine a 'model_id' from config or GGUF metadata
    model_id = None
    if config := safe_json_load(model_dir / "config.json"):
        # Fallback to simple 'model_type' key
        if model_type_val := config.get("model_type"):
            model_id = str(model_type_val).lower().replace('_', '-')
        # Qwen3-ForcedAligner shares model_type qwen3_asr with Qwen3-ASR.
        if is_qwen3_forced_aligner_config(config):
            model_id = "qwen3-forced-aligner"

    elif model_path.suffix == '.gguf' and model_path.is_file():
        # --- 4. Robustness: Handle missing dependency and parsing errors ---
        try:
            import gguf_parser
            parser = gguf_parser.GGUFParser(str(model_path))
            parser.parse()
            if arch := parser.metadata.get('general.architecture'):
                model_id = arch.lower()
        except ImportError:
            log.warning("Module 'gguf_parser' not found. Cannot inspect .gguf file.")
        except Exception as e:
            log.error(f"Failed to parse GGUF file {model_path}: {e}")

    # Use the derived model_id to find the use case
    if model_id:
        case, model_type = get_use_case_by_model_id(model_id, task)
        if case:
            # The original code used case.task, adjust if `case` is an object
            return log_and_return(case, model_type, cur_model_name)

    # Fallback Strategy: Use the initial guess if it was valid
    if cur_case:
        return log_and_return(cur_case, cur_model_type, cur_model_name)

    # --- 5. Simplified final error ---
    raise RuntimeError('==Failure FOUND==: no use_case found after checking all strategies.')

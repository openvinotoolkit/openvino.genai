# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from math import isfinite
from typing import Union, Optional
from packaging.version import Version

import os
import sys
import json
import torch
import random
import re
import string
import logging
import tarfile
import datasets
import itertools
import transformers

import numpy as np
import pandas as pd
import pyarrow as pa
import importlib.metadata
import pyarrow.parquet as pq

from pathlib import Path
from PIL import Image
from transformers import set_seed, PreTrainedTokenizer
from contextlib import contextmanager
from datasets.packaged_modules.parquet.parquet import Parquet
from datasets.utils.file_utils import xopen
from transformers.image_utils import load_image

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


OMNI_MODEL_TYPES = {
    "qwen3_omni_moe": "Qwen3OmniMoeForConditionalGeneration",
    "qwen3_omni": "Qwen3OmniForConditionalGeneration",
}


def fix_phi3_v_eos_token_id(model_type: str, tokenizer: PreTrainedTokenizer) -> dict:
    """
    phi3_v configs aren't consistent. Override the default
    eos_token_id with the one from a tokenizer similar to
    an example in
    https://huggingface.co/microsoft/Phi-3.5-vision-instruct
    """
    if "phi3_v" == model_type:
        return {"eos_token_id": tokenizer.eos_token_id}
    else:
        return dict()


def new_randn_tensor(
    shape: Union[tuple, list],
    generator: Optional[Union[list["torch.Generator"], "torch.Generator"]] = None,
    device: Optional["torch.device"] = None,
    dtype: Optional["torch.dtype"] = None,
    layout: Optional["torch.layout"] = None,
):
    latents = torch.zeros(shape).view(-1)
    for i in range(latents.shape[0]):
        latents[i] = torch.randn(1, generator=generator, dtype=torch.float32).item()

    return latents.view(shape)


def patch_diffusers():
    from diffusers.utils import torch_utils

    torch_utils.randn_tensor = new_randn_tensor


def patch_speechbrain_lazy_import_guard_for_windows() -> None:
    """Make SpeechBrain's lazy-import guard skip ``inspect.py`` callers on Windows too.

    Its guard uses ``endswith("/inspect.py")`` (POSIX only), so on Windows an ``inspect``
    scan of ``sys.modules`` imports optional integrations (``k2_fsa``, ``flair``, ...) and
    crashes on the first missing one.
    """
    if sys.platform != "win32":
        return

    from speechbrain.utils import importutils

    original_ensure_module = importutils.LazyModule.ensure_module
    if getattr(original_ensure_module, "_win_inspect_guard_fix", False):
        return

    def ensure_module(self, stacklevel: int):
        try:
            filename = sys._getframe(stacklevel + 1).f_code.co_filename
        except ValueError:
            filename = ""
        if os.path.basename(filename) == "inspect.py":
            raise AttributeError()
        return original_ensure_module(self, stacklevel)

    ensure_module._win_inspect_guard_fix = True
    importutils.LazyModule.ensure_module = ensure_module


@contextmanager
def mock_AwqQuantizer_validate_environment(to_patch):
    original_fun = transformers.quantizers.quantizer_awq.AwqQuantizer.validate_environment
    if to_patch:
        transformers.quantizers.quantizer_awq.AwqQuantizer.validate_environment = (
            lambda self, device_map, **kwargs: None
        )
    try:
        yield
    finally:
        if to_patch:
            transformers.quantizers.quantizer_awq.AwqQuantizer.validate_environment = original_fun


@contextmanager
def mock_torch_cuda_is_available(to_patch):
    try:
        # import bnb before patching for avoid attempt to load cuda extension during first import
        import bitsandbytes as bnb  # noqa: F401
    except ImportError:
        pass
    original_is_available = torch.cuda.is_available
    if to_patch:
        torch.cuda.is_available = lambda: True
    try:
        yield
    finally:
        if to_patch:
            torch.cuda.is_available = original_is_available


@contextmanager
def patch_awq_for_inference(to_patch):
    orig_gemm_forward = None
    if to_patch:
        # patch GEMM module to allow inference without CUDA GPU
        from awq.modules.linear.gemm import WQLinearMMFunction
        from awq.utils.packing_utils import dequantize_gemm

        def new_forward(
            ctx,
            x,
            qweight,
            qzeros,
            scales,
            w_bit=4,
            group_size=128,
            bias=None,
            out_features=0,
        ):
            ctx.out_features = out_features

            out_shape = x.shape[:-1] + (out_features,)
            x = x.to(torch.float16)
            out = dequantize_gemm(qweight.to(torch.int32), qzeros.to(torch.int32), scales, w_bit, group_size)
            out = torch.matmul(x, out.to(x.dtype))

            out = out + bias if bias is not None else out
            out = out.reshape(out_shape)

            if len(out.shape) == 2:
                out = out.unsqueeze(0)
            return out

        orig_gemm_forward = WQLinearMMFunction.forward
        WQLinearMMFunction.forward = new_forward
    try:
        yield
    finally:
        if orig_gemm_forward is not None:
            WQLinearMMFunction.forward = orig_gemm_forward


def get_ignore_parameters_flag():
    from transformers import __version__

    transformers_version = Version(__version__)

    if transformers_version >= Version("4.51.0") and transformers_version < Version("5.0.0"):
        return {"use_model_defaults": False}
    return {}


def get_json_config(config):
    if config is None or (isinstance(config, str) and config.strip() == ""):
        raise ValueError("Config must be a non-empty string or path to a JSON file.")
    json_config = {}
    if Path(config).is_file():
        with open(config, "r") as f:
            try:
                json_config = json.load(f)
            except json.JSONDecodeError:
                raise RuntimeError(f"Failed to parse JSON from file: {config}")
    else:
        try:
            json_config = json.loads(config)
        except json.JSONDecodeError:
            raise RuntimeError(f"Failed to parse JSON config: {config}")

    return json_config


def normalize_lora_adapters_and_alphas(adapters, alphas):
    if adapters is None:
        return None, None

    if isinstance(adapters, (str, Path, os.PathLike)):
        adapters = [adapters]
    elif not isinstance(adapters, (list, tuple)):
        raise ValueError("`adapters` must be a non-empty list/tuple, or a single adapter path")

    if len(adapters) == 0:
        raise ValueError("`adapters` must be a non-empty list/tuple")

    if alphas is None:
        raise ValueError("`alphas` must be provided and match the number of adapters")

    if isinstance(alphas, (int, float)):
        alphas = [alphas]
    elif not isinstance(alphas, (list, tuple)):
        raise ValueError("`alphas` must be a list/tuple with one value per adapter, or a single float")

    if len(alphas) != len(adapters):
        raise ValueError("`alphas` must be the same length as `adapters`")

    return list(adapters), list(alphas)


def apply_peft_adapters(model, adapters, alphas, merged_adapter_name="merged_lora"):
    adapters, alphas = normalize_lora_adapters_and_alphas(adapters, alphas)

    from peft import PeftModel

    adapter_names = ["adapter_0"]
    model = PeftModel.from_pretrained(model, adapters[0], adapter_name=adapter_names[0])

    for idx, adapter in enumerate(adapters[1:], start=1):
        adapter_name = f"adapter_{idx}"
        model.load_adapter(adapter, adapter_name=adapter_name)
        adapter_names.append(adapter_name)

    model.add_weighted_adapter(adapter_names, alphas, merged_adapter_name)
    model.set_adapter(merged_adapter_name)

    return model


def normalize_text(text: str) -> str:
    """Normalize text for forgiving transcript comparison."""
    text = text.lower().strip()
    text = re.sub(r"[-‐-‒–—]+", " ", text)  # treat hyphens/dashes as separators
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text)
    return text.strip()


@contextmanager
def no_double_bos(processor):
    """Disable add_bos_token while a Gemma chat template that already emits bos is applied."""
    tokenizer = getattr(processor, "tokenizer", None)
    orig_add_bos_token = getattr(tokenizer, "add_bos_token", None)
    if (
        orig_add_bos_token is not None
        and getattr(tokenizer, "chat_template", None)
        and "bos_token" in tokenizer.chat_template
    ):
        tokenizer.add_bos_token = False
    try:
        yield
    finally:
        if orig_add_bos_token is not None:
            tokenizer.add_bos_token = orig_add_bos_token


# preapre default dataset for visualtext(VLM) evalutor
def preprocess_fn(example):
    return {
        "prompts": example["question"],
        "images": load_image(example["image"]),
        "videos": None,
    }


def prepare_default_data_image(num_samples=None):
    DATASET_NAME = "lmms-lab-encoder/VQAv2"
    NUM_SAMPLES = 24 if num_samples is None else num_samples
    set_seed(42)
    default_dataset = datasets.load_dataset(DATASET_NAME, split="test", streaming=True).shuffle(42).take(NUM_SAMPLES)
    return default_dataset.map(lambda x: preprocess_fn(x), remove_columns=default_dataset.column_names)


def prepare_default_data_video(num_samples=None, num_frames=10):
    from huggingface_hub import hf_hub_download
    from transformers.video_utils import load_video

    DATASET_NAME = "lmms-lab/LLaVA-Video-178K"
    SUBSET = "30_60_s_academic_v0_1"
    NUM_SAMPLES = 24 if num_samples is None else num_samples

    questions_per_video_set = datasets.load_dataset(
        DATASET_NAME,
        SUBSET,
        split="open_ended",
        data_files={"open_ended": f"{SUBSET}/30_60_s_academic_oe_v0_1_qa_processed.json"},
    )
    questions_per_video = {val["video"]: val for val in questions_per_video_set}

    # 30_60_s_academic_v0_1_videos_10.tar.gz - just the most lightweight chunk among subset
    # https://huggingface.co/datasets/lmms-lab/LLaVA-Video-178K/tree/main/30_60_s_academic_v0_1
    # the archive contains 56 videos
    videos_arc_path = hf_hub_download(
        repo_id="lmms-lab/LLaVA-Video-178K", filename=f"{SUBSET}/{SUBSET}_videos_10.tar.gz", repo_type="dataset"
    )

    # max resolution 1280x720, max size 6MB
    max_video_size_bytes = 6 * 1024 * 1024
    video_samples = []
    extract_dir = "./videos"
    os.makedirs(extract_dir, exist_ok=True)
    with tarfile.open(videos_arc_path, "r:gz") as tar:
        all_videos = []
        for member in tar.getmembers():
            if member.size < max_video_size_bytes:
                all_videos.append(member.name)

        if len(all_videos) < NUM_SAMPLES:
            logger.warning(
                f"The required number of samples {NUM_SAMPLES} exceeds the available amount of data {len(all_videos)}."
                f"num-samples will be updated to max available: {len(all_videos)}."
            )
            NUM_SAMPLES = len(all_videos)

        video_samples = random.Random(43).sample(all_videos, NUM_SAMPLES)  # nosec
        for sample in video_samples:
            tar.extract(sample, path=extract_dir)

    # if num_frames < total_num_frames, sample each total_num_frames/num_frames frames or sample all frames
    def default_sample_indices_fn(metadata, **kwargs):
        total_num_frames = metadata.total_num_frames
        if num_frames < total_num_frames:
            return np.arange(0, total_num_frames, total_num_frames / num_frames, dtype=int)
        return np.arange(0, total_num_frames, dtype=int)

    data = []
    for video_rel_path in video_samples:
        video_tensor = load_video(
            os.path.join(extract_dir, video_rel_path), backend="opencv", sample_indices_fn=default_sample_indices_fn
        )
        prompt = questions_per_video[video_rel_path]["conversations"][0]["value"].replace("<image>\n", "")
        data.append({"prompts": prompt, "images": None, "videos": video_tensor[0]})

    return data


# for patching function datasets.packaged_modules.parquet.parquet.Parquet._generate_tables
# according to code: https://github.com/huggingface/datasets/issues/7357#issuecomment-3354047772
def parquet_generate_tables(self, files, *args, **kwargs):
    if self.config.features is not None and self.config.columns is not None:
        if sorted(field.name for field in self.info.features.arrow_schema) != sorted(self.config.columns):
            raise ValueError(
                f"Tried to load parquet data with columns '{self.config.columns}' with mismatching features '{self.info.features}'"
            )

    files_list = files if files and isinstance(files[0], str) else itertools.chain.from_iterable(files)
    for file_idx, file in enumerate(files_list):
        try:
            with xopen(file, "rb") as f:
                parquet_file = pq.ParquetFile(f)
                if parquet_file.metadata.num_row_groups > 0:
                    batch_size = self.config.batch_size or parquet_file.metadata.row_group(0).num_rows
                try:
                    for batch_idx, record_batch in enumerate(
                        parquet_file.iter_batches(batch_size=batch_size, columns=self.config.columns)
                    ):
                        pa_table = pa.Table.from_batches([record_batch])
                        # Uncomment for debugging (will print the Arrow table size and elements)
                        # logger.warning(f"pa_table: {pa_table} num rows: {pa_table.num_rows}")
                        # logger.warning('\n'.join(str(pa_table.slice(i, 1).to_pydict()) for i in range(pa_table.num_rows)))
                        yield f"{file_idx}_{batch_idx}", self._cast_table(pa_table)
                except ValueError as e:
                    logger.error(f"Failed to read file '{file}' with error {type(e)}: {e}")
                    raise
        except (pa.ArrowInvalid, ValueError) as e:
            if self.config.on_bad_files == "error":
                logger.warning(f"Failed to read file '{file}' with error {type(e).__name__}: {e}")
                raise
            elif self.config.on_bad_files == "warn":
                logger.warning(f"Skipping bad file '{file}'. {type(e).__name__}: {e}`")
            else:
                logger.warning(f"Skipping bad file '{file}'. {type(e).__name__}: {e}`")


# monkey patch of Parquet._generate_tables to avoid issue https://github.com/huggingface/datasets/issues/7357
@contextmanager
def patched_parquet(_custom_generate_tables):
    orig = Parquet._generate_tables
    Parquet._generate_tables = _custom_generate_tables
    try:
        yield
    finally:
        Parquet._generate_tables = orig


def disable_diffusers_model_progress_bar(model):
    if hasattr(model, "set_progress_bar_config"):
        model.set_progress_bar_config(disable=True)


class SDMetricsCollector:
    """Collects per-prompt SD counters, or one explicitly marked total per CB batch."""

    COLUMNS = (
        "draft_processed_tokens",
        "draft_candidate_tokens",
        "num_accepted",
        "rejected_tokens",
        "acceptance_rate",
        "miss_rate",
    )
    BATCH_COLUMNS = ("sd_metrics_scope", "sd_batch_size")

    def __init__(self):
        self.token_numbers = []

    def collect(self, answer):
        self.token_numbers.append(self._get_token_numbers(answer))

    def collect_batch(self, answers):
        if not answers:
            return
        # Native CB results repeat the same batch totals for every prompt. Store them
        # only on the first row, marking their scope and keeping the other rows aligned.
        numbers = self._get_token_numbers(answers[0])
        if numbers is not None:
            numbers.update(sd_metrics_scope="batch", sd_batch_size=len(answers))
        self.token_numbers.append(numbers)
        self.token_numbers.extend([None] * (len(answers) - 1))

    def add_columns(self, df):
        for column in self.COLUMNS + self.BATCH_COLUMNS:
            if any(numbers and column in numbers for numbers in self.token_numbers):
                df[column] = [numbers.get(column) if numbers else None for numbers in self.token_numbers]

    @staticmethod
    def _get_token_numbers(answer):
        # SDPerModelsPerfMetrics is set as extended_perf_metrics only for speculative decoding pipelines
        extended_perf_metrics = getattr(answer, "extended_perf_metrics", None)
        if not hasattr(extended_perf_metrics, "get_num_accepted_tokens"):
            return None

        token_numbers = {
            "draft_processed_tokens": extended_perf_metrics.draft_model_metrics.get_num_generated_tokens(),
            "num_accepted": extended_perf_metrics.get_num_accepted_tokens(),
        }

        if not all(
            hasattr(extended_perf_metrics, getter) for getter in ("get_num_draft_tokens", "get_num_rejected_tokens")
        ):
            return token_numbers
        candidates = extended_perf_metrics.get_num_draft_tokens()
        rejected = extended_perf_metrics.get_num_rejected_tokens()
        if candidates < 0 or rejected < 0 or rejected > candidates:
            return token_numbers
        token_numbers["draft_candidate_tokens"] = candidates
        token_numbers["rejected_tokens"] = rejected
        if candidates == 0 and token_numbers["num_accepted"] > 0:
            token_numbers.update(acceptance_rate=None, miss_rate=None)
            return token_numbers
        token_numbers["miss_rate"] = rejected / candidates * 100 if candidates > 0 else 0.0
        acceptance_rate = 0.0
        if candidates > 0:
            acceptance_rate = float("nan")
            if hasattr(extended_perf_metrics, "get_draft_acceptance_rate"):
                acceptance_rate = extended_perf_metrics.get_draft_acceptance_rate()
            if not isfinite(acceptance_rate):
                acceptance_rate = (candidates - rejected) / candidates
        token_numbers["acceptance_rate"] = acceptance_rate * 100
        return token_numbers


AUDIO_SAMPLING_RATE = 16000
# The 24th FLEURS sample is a duplicate, while dataset shuffling is unstable across versions.
# Keep 23 because the preceding samples are already sufficiently varied.
DEFAULT_NUM_SAMPLES = 23


def to_mono_16k(audio, sampling_rate):
    """Downmix to mono and resample to 16 kHz float32."""
    from math import gcd
    from scipy.signal import resample_poly

    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sampling_rate != AUDIO_SAMPLING_RATE:
        common = gcd(int(sampling_rate), AUDIO_SAMPLING_RATE)
        audio = resample_poly(audio, AUDIO_SAMPLING_RATE // common, int(sampling_rate) // common)
    return np.asarray(audio, dtype=np.float32)


def load_audio_dataset(args):
    """Stream an ASR dataset as columns: id and 16 kHz mono float32 waveform."""
    import io
    import soundfile as sf
    from datasets import Audio, load_dataset

    dataset = args.dataset or "google/fleurs,en_us"
    split = args.split if args.split is not None else "validation"
    if "," in dataset:
        path, name = dataset.split(",", 1)
    else:
        path, name = dataset, None
    audio_field = args.dataset_field if args.dataset_field not in (None, "text") else "audio"
    num_samples = args.num_samples if args.num_samples is not None else DEFAULT_NUM_SAMPLES

    data = load_dataset(path=path, name=name, split=split, streaming=True)
    # datasets>=5 needs torchcodec to decode Audio; decode with soundfile instead.
    data = data.cast_column(audio_field, Audio(decode=False))
    data = data.take(num_samples)

    audios, ids = [], []
    for idx, row in enumerate(data):
        raw = row[audio_field]
        if raw.get("bytes"):
            audio, sampling_rate = sf.read(io.BytesIO(raw["bytes"]), dtype="float32")
        else:
            audio, sampling_rate = sf.read(raw["path"], dtype="float32")
        audios.append(to_mono_16k(audio, sampling_rate))
        ids.append(os.path.basename(raw["path"]) if raw.get("path") else str(idx))

    return {"prompts": ids, "audio": audios}


def load_video_prompts(args, load_dataset_fn=None):
    """Load prompts and metadata columns for text-to-video and image-to-video evaluation."""
    import pandas as pd

    if args.dataset is None:
        return None

    dataset_path = Path(args.dataset)
    if dataset_path.suffix.lower() == ".csv" and dataset_path.is_file():
        base_dir = dataset_path.resolve().parent
        df = pd.read_csv(dataset_path)
        if "prompts" not in df.columns:
            raise ValueError(
                f"Local dataset CSV '{dataset_path}' must contain a 'prompts' column, got columns: {list(df.columns)}."
            )

        def _resolve_video_path(value):
            if value is None or (isinstance(value, float) and pd.isna(value)):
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
            videos = [_resolve_video_path(v) for v in df["videos"]]
        else:
            videos = [None] * len(prompts)

        if "negative_prompt" in df.columns:
            df["negative_prompt"] = df["negative_prompt"].fillna("")
        # Image paths stay unresolved: Image2VideoEvaluator resolves them against --image-dir
        data = df.to_dict(orient="list")
        data["prompt"] = data.pop("prompts")
        data["videos"] = videos
        return data

    dataset_split = args.split if args.split is not None else "validation"
    path, separator, name = args.dataset.partition(",")
    candidate_path = Path(path).expanduser()
    is_json_dataset_file = path.lower().endswith((".json", ".jsonl"))
    looks_like_local_path = (
        candidate_path.is_absolute() or path.startswith(("./", "../", "~/")) or candidate_path.exists()
    )
    if is_json_dataset_file and looks_like_local_path:
        raise ValueError(
            "--dataset points to a local .json/.jsonl file, which is supported only for "
            "--model-type text-agent or --model-type visual-text-agent. "
            "For non-agent model types, pass a Hugging Face dataset id/path[,name] instead."
        )
    if not separator:
        name = None
    loader = load_dataset_fn or datasets.load_dataset
    data = loader(path=path, name=name, split=dataset_split)
    res = data.to_dict()
    res["prompt"] = res.pop(args.dataset_field)
    return res


def read_model_json(model_id, filename):
    model_path = Path(model_id)
    if model_path.is_dir():
        json_path = model_path / filename
        if not json_path.is_file():
            return None
    else:
        from huggingface_hub import hf_hub_download

        try:
            json_path = hf_hub_download(repo_id=str(model_id), filename=filename)
        except Exception:
            return None

    try:
        with open(json_path, "r", encoding="utf-8") as json_file:
            return json.load(json_file)
    except Exception:
        return None


def get_model_type(model_id):
    config = read_model_json(model_id, "config.json")
    if isinstance(config, dict) and config.get("model_type"):
        return config["model_type"]

    metadata = read_model_json(model_id, "configuration.json")
    if isinstance(metadata, dict):
        model = metadata.get("model")
        if isinstance(model, dict) and model.get("type"):
            return model["type"]

    return None


def resolve_json_dataset_path(dataset_path: str) -> str:
    """Resolve JSON dataset path, checking local filesystem first, then whowhatbench.prompts resources."""
    if dataset_path is None or not dataset_path.lower().endswith((".json", ".jsonl")):
        raise ValueError("Dataset path must be a .json or .jsonl file")

    expanded_dataset_path = Path(dataset_path).expanduser().resolve()
    if expanded_dataset_path.exists() and expanded_dataset_path.is_file():
        logger.info(f"JSON dataset found at local path: {expanded_dataset_path}")
        return str(expanded_dataset_path)

    from importlib.resources import files

    resource_path = files("whowhatbench").joinpath("prompts", dataset_path)
    if resource_path.is_file():
        logger.info(f"JSON dataset found in whowhatbench.prompts resources: {resource_path}")
        return str(resource_path)

    error_message = (
        f"JSON dataset file '{dataset_path}' was not found as a local file or in whowhatbench.prompts resources"
    )
    logger.error(error_message)
    raise FileNotFoundError(error_message)


def read_json_dataset(dataset_path: str):
    """Read JSON dataset from file. Supports both JSON array and JSONL (line-delimited JSON) formats."""
    logger.info(f"Reading JSON dataset from: {dataset_path}")
    items = []
    suffix = Path(dataset_path).suffix.lower()
    with open(dataset_path, "r", encoding="utf-8") as input_file:
        if suffix == ".json":
            items = json.load(input_file)
            if not isinstance(items, list):
                raise ValueError("Top-level JSON value is not an array")
        else:
            # Parse as JSONL (line-delimited JSON) in a streaming manner.
            for line in input_file:
                line = line.strip()
                if line:
                    items.append(json.loads(line))

    logger.info(f"Loaded {len(items)} records from JSON dataset")
    return items


def load_reranking_csv(dataset_path):
    # A text-reranking CSV has one row per query: a "query" column and a "passages"
    # column holding a JSON list of strings, e.g. ["first passage", "second passage"].
    df = pd.read_csv(dataset_path, keep_default_na=False)
    if not {"query", "passages"} <= set(df.columns):
        raise ValueError(
            f"Local dataset CSV '{dataset_path}' for text-reranking must contain 'query' and 'passages' columns, "
            f"got columns: {list(df.columns)}."
        )

    passages = []
    for row, value in enumerate(df["passages"], start=1):
        try:
            docs = json.loads(value)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"Row {row} of '{dataset_path}': 'passages' must be a JSON list of strings, got {value!r}."
            ) from e
        if not isinstance(docs, list) or not docs or not all(isinstance(doc, str) for doc in docs):
            raise ValueError(
                f"Row {row} of '{dataset_path}': 'passages' must be a non-empty JSON list of strings, got {value!r}."
            )
        passages.append(docs)

    logger.info("Reranking dataset loaded from %s: count=%d", dataset_path, len(df))
    return {"query": [str(query) for query in df["query"]], "passages": passages}


def load_inpainting_dataset(args):
    """Load prompts, source images, and masks for image-inpainting evaluation."""
    if args.dataset is None:
        return None

    path, separator, name = args.dataset.partition(",")
    candidate_path = Path(path).expanduser()
    suffix = candidate_path.suffix.lower()
    if not separator and suffix in (".csv", ".json", ".jsonl"):
        if not candidate_path.is_file():
            raise FileNotFoundError(f"Local dataset file not found: '{candidate_path}'")
        data = datasets.load_dataset(
            "csv" if suffix == ".csv" else "json",
            data_files=str(candidate_path),
            split=args.split or "train",
        )
        base_dir = candidate_path.resolve().parent
    else:
        data = datasets.load_dataset(path=path, name=name or None, split=args.split or "validation")
        base_dir = None

    column_names = list(data.column_names)
    image_field = mask_field = None
    if args.dataset_field:
        fields = [part.strip() for part in args.dataset_field.split(",")]
        if len(fields) not in (1, 3) or any(not field for field in fields):
            raise ValueError(
                f"Invalid --dataset-field '{args.dataset_field}' for image-inpainting: "
                "expected 1 field ('prompt') or 3 comma-separated fields ('prompt,image,mask')."
            )
        prompt_field = fields[0]
        if len(fields) == 3:
            image_field, mask_field = fields[1], fields[2]
        missing = [f for f in (prompt_field, image_field, mask_field) if f and f not in column_names]
        if missing:
            raise ValueError(
                f"Inpainting dataset '{args.dataset}' is missing requested field(s) {missing}, "
                f"got columns: {column_names}."
            )
    else:
        prompt_field = next(
            (f for f in ("prompts", "prompt", "text", "inpaint_caption", "caption") if f in column_names),
            None,
        )
        if prompt_field is None:
            raise ValueError(
                f"Inpainting dataset '{args.dataset}' must contain a prompt column "
                f"('prompts', 'prompt', 'text', 'inpaint_caption', or 'caption'), got columns: {column_names}. "
                "Use --dataset-field to specify the prompt column."
            )

    if image_field is None:
        image_field = next((f for f in ("images", "image", "source_image", "coco_image") if f in column_names), None)
        if image_field is None:
            raise ValueError(
                f"Inpainting dataset '{args.dataset}' must contain an image column "
                f"('images', 'image', 'source_image', or 'coco_image'), got columns: {column_names}. "
                "Use --dataset-field 'prompt,image,mask' to specify custom columns."
            )

    if mask_field is None:
        mask_field = next((f for f in ("masks", "mask", "mask_image") if f in column_names), None)
        if mask_field is None:
            raise ValueError(
                f"Inpainting dataset '{args.dataset}' must contain a mask column "
                f"('masks', 'mask', or 'mask_image'), got columns: {column_names}. "
                "Use --dataset-field 'prompt,image,mask' to specify custom columns."
            )

    if len(data) == 0:
        raise ValueError(f"Inpainting dataset '{args.dataset}' contains no records.")
    if args.num_samples is not None:
        data = data.select(range(min(args.num_samples, len(data))))

    def _resolve_image(value, field, row_idx):
        if isinstance(value, Image.Image):
            return load_image(value)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"Row {row_idx} of '{args.dataset}': field '{field}' must be an image or non-empty path, got {value!r}."
            )
        raw = value.strip()
        if raw.startswith(("http://", "https://")):
            return load_image(raw)
        media_path = Path(raw).expanduser()
        if base_dir is not None and not media_path.is_absolute():
            media_path = base_dir / media_path
        if not media_path.is_file():
            raise FileNotFoundError(f"Inpainting '{field}' file not found at row {row_idx}: '{media_path}'")
        return load_image(str(media_path))

    prompts, images, masks = [], [], []
    for idx, row in enumerate(data, start=1):
        prompt = row[prompt_field]
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(
                f"Row {idx} of '{args.dataset}': field '{prompt_field}' must be a non-empty string, got {prompt!r}."
            )
        prompts.append(prompt)
        images.append(_resolve_image(row[image_field], image_field, idx))
        masks.append(_resolve_image(row[mask_field], mask_field, idx))

    logger.info(
        "Inpainting dataset loaded from %s: prompt=%s, image=%s, mask=%s, count=%d",
        args.dataset,
        prompt_field,
        image_field,
        mask_field,
        len(prompts),
    )
    return {"prompts": prompts, "images": images, "masks": masks}


def patch_transformers_gguf_support():
    try:
        gguf_version = importlib.metadata.version("gguf")
    except importlib.metadata.PackageNotFoundError as exc:
        raise ModuleNotFoundError(
            "Failed to resolve the gguf package metadata required by transformers GGUF loading. "
            "Install a valid gguf distribution or use --llamacpp for GGUF models."
        ) from exc

    from transformers.utils import import_utils as transformers_import_utils

    distributions = transformers_import_utils.PACKAGE_DISTRIBUTION_MAPPING.setdefault("gguf", [])
    normalized_distributions = [distribution.replace("_", "-") for distribution in distributions]
    if "gguf" not in normalized_distributions:
        distributions.insert(0, "gguf")

    transformers_import_utils.is_gguf_available.cache_clear()
    if not transformers_import_utils.is_gguf_available():
        raise ModuleNotFoundError(
            f"transformers requires gguf>={transformers_import_utils.GGUF_MIN_VERSION}, found {gguf_version}."
        )

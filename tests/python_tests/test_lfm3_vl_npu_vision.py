# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
LFM3-VL vision encoder on static patch grids, the path VLMPipeline takes when the vision model runs on NPU.

STATIC_VISION_GRIDS turns the same path on for CPU, so the graph rewrite, the padding, the output slicing and the
downscale of images larger than every grid are compared with the dynamic vision model by exact greedy tokens.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import openvino as ov
import openvino_tokenizers
import pytest
import transformers
from huggingface_hub import snapshot_download
from optimum.utils.import_utils import is_transformers_version

import openvino_genai as ov_genai
from utils.atomic_download import AtomicDownloadManager
from utils.constants import get_ov_cache_converted_models_dir
from utils.network import retry_request

pytestmark = pytest.mark.vlm

MODEL_ID = "optimum-intel-internal-testing/tiny-random-lfm3-vl"
EXPORT_SKIP_REASON = (
    "CVS-197646: exporting LFM3-VL needs transformers >= 5.20.2 and an optimum-intel with the lfm3_vl export"
)
PROMPT = "Describe what you get."
MAX_NEW_TOKENS = 8
F32 = {"INFERENCE_PRECISION_HINT": "f32"}
# 240x320 resizes to 256x320, a 16x20 patch grid.
IMAGE_GRID = "16x20"
# The 8x8 grid holds 128x128 pixels, so 240x320 is resized to 96x128: the processor's own result for max_pixels 12288.
CAPPED_GRID = "8x8"
CAPPED_MAX_PIXELS = 12288


def _lfm3_vl_export_supported() -> bool:
    if not is_transformers_version(">=", "5.20.2"):
        return False
    import optimum.exporters.openvino  # noqa: F401  registers the OpenVINO export configs
    from optimum.exporters.tasks import TasksManager

    return "lfm3_vl" in TasksManager._SUPPORTED_MODEL_TYPE


def _export(target_dir: Path) -> None:
    from optimum.intel import OVModelForVisualCausalLM

    model_cached = retry_request(lambda: snapshot_download(MODEL_ID))
    processor = transformers.AutoProcessor.from_pretrained(model_cached, trust_remote_code=True)
    model = OVModelForVisualCausalLM.from_pretrained(
        model_cached, export=True, trust_remote_code=True, compile=False, load_in_8bit=False
    )
    ov_tokenizer, ov_detokenizer = openvino_tokenizers.convert_tokenizer(processor.tokenizer, with_detokenizer=True)
    ov.save_model(ov_tokenizer, target_dir / "openvino_tokenizer.xml")
    ov.save_model(ov_detokenizer, target_dir / "openvino_detokenizer.xml")
    processor.save_pretrained(target_dir)
    model.save_pretrained(target_dir)


@pytest.fixture(scope="module")
def model_path() -> Path:
    if not _lfm3_vl_export_supported():
        pytest.skip(EXPORT_SKIP_REASON)
    model_dir = get_ov_cache_converted_models_dir() / MODEL_ID.replace("/", "_")
    manager = AtomicDownloadManager(model_dir)
    if not manager.is_complete() and not (model_dir / "openvino_language_model.xml").exists():
        manager.execute(_export)
    return model_dir


@pytest.fixture(scope="module")
def dynamic_pipe(model_path: Path) -> ov_genai.VLMPipeline:
    return ov_genai.VLMPipeline(model_path, "CPU", **F32)


@pytest.fixture(scope="module")
def media() -> dict[str, dict]:
    rng = np.random.default_rng(0)
    metadata = ov_genai.VideoMetadata()
    metadata.fps = 2.0
    return {
        "image": {"images": [ov.Tensor(rng.integers(0, 256, (1, 240, 320, 3), dtype=np.uint8))]},
        "video": {
            "videos": [ov.Tensor(rng.integers(0, 256, (8, 64, 96, 3), dtype=np.uint8))],
            "videos_metadata": [metadata],
        },
    }


def _static_pipe(model_path: Path, grids: str) -> ov_genai.VLMPipeline:
    return ov_genai.VLMPipeline(
        model_path, "CPU", MODEL_PROPERTIES={"vision_embeddings": {"STATIC_VISION_GRIDS": grids}}, **F32
    )


class TokenCollector(ov_genai.StreamerBase):
    def __init__(self) -> None:
        super().__init__()
        self.tokens: list[int] = []

    def write(self, token: int | list[int]) -> ov_genai.StreamingStatus:
        self.tokens.extend(token if isinstance(token, list) else [token])
        return ov_genai.StreamingStatus.RUNNING

    def end(self) -> None:
        pass


def _tokens(pipe: ov_genai.VLMPipeline, inputs: dict) -> list[int]:
    config = ov_genai.GenerationConfig()
    config.max_new_tokens = MAX_NEW_TOKENS
    collector = TokenCollector()
    pipe.generate(PROMPT, generation_config=config, streamer=collector, **inputs)
    return collector.tokens


@pytest.mark.parametrize(
    "grids, case",
    [
        (IMAGE_GRID, "image"),  # the image fills the grid
        ("32x32", "image"),  # padded
        (f"{CAPPED_GRID},32x32", "image"),  # the smallest grid that holds it
        ("32x32", "video"),  # one inference per temporal group
    ],
)
def test_static_grids_match_dynamic(
    model_path: Path, dynamic_pipe: ov_genai.VLMPipeline, media: dict[str, dict], grids: str, case: str
) -> None:
    assert _tokens(_static_pipe(model_path, grids), media[case]) == _tokens(dynamic_pipe, media[case])


@pytest.mark.parametrize("case", ["image", "video"])
def test_on_demand_grid_matches_dynamic(
    model_path: Path, tmp_path: Path, dynamic_pipe: ov_genai.VLMPipeline, media: dict[str, dict], case: str
) -> None:
    vision = {"STATIC_VISION_GRIDS": "32x32", "ON_DEMAND_VISION_GRIDS": "32x32"}
    pipe = ov_genai.VLMPipeline(
        model_path, "CPU", CACHE_DIR=str(tmp_path), MODEL_PROPERTIES={"vision_embeddings": vision}, **F32
    )
    assert _tokens(pipe, media[case]) == _tokens(dynamic_pipe, media[case])


def test_on_demand_grids_need_a_cache_dir(model_path: Path) -> None:
    vision = {"STATIC_VISION_GRIDS": "32x32", "ON_DEMAND_VISION_GRIDS": "32x32"}
    with pytest.raises(RuntimeError, match="ON_DEMAND_VISION_GRIDS needs CACHE_DIR"):
        ov_genai.VLMPipeline(model_path, "CPU", MODEL_PROPERTIES={"vision_embeddings": vision}, **F32)


def test_image_larger_than_every_grid_is_downscaled(model_path: Path, tmp_path: Path, media: dict[str, dict]) -> None:
    reference_path = tmp_path / "model"
    shutil.copytree(model_path, reference_path)
    for name in ("processor_config.json", "preprocessor_config.json"):
        path = reference_path / name
        if path.exists():
            config = json.loads(path.read_text())
            image_config = config.get("image_processor", config)
            if "size" in image_config:
                image_config["size"] = {"shortest_edge": 1, "longest_edge": CAPPED_MAX_PIXELS}
                path.write_text(json.dumps(config))
    reference = ov_genai.VLMPipeline(reference_path, "CPU", **F32)
    assert _tokens(_static_pipe(model_path, CAPPED_GRID), media["image"]) == _tokens(reference, media["image"])


@pytest.mark.parametrize("grids", ["64", "63x64"])
def test_bad_static_grids_are_rejected(model_path: Path, grids: str) -> None:
    with pytest.raises(RuntimeError, match="STATIC_VISION_GRIDS"):
        _static_pipe(model_path, grids)

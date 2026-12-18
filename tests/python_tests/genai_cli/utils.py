# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from typing import NamedTuple

import openvino as ov
from huggingface_hub import snapshot_download
from openvino_genai import VLMPipeline
from openvino_genai._cli.exporters import get_native_exporter

from utils.export import export_with_genai_cli, native_genai_cli_model_type
from utils.network import retry_request


class Checkpoint(NamedTuple):
    repo_id: str
    revision: str | None = None


# Checkpoints of the native exporters; a revision is pinned where tests compare against its reference values.
SUPPORTED_ARCHITECTURES = {
    "molmo2": Checkpoint("optimum-intel-internal-testing/tiny-random-molmo2"),
    "fsmn_vad": Checkpoint("funasr/fsmn-vad", "df20e6b30c653645fa4ff125cacfcabd1020a669"),
}

# Tasks with a GenAI pipeline: the pipeline class and its IRs.
TASK_PIPELINES = {
    "image-text-to-text": VLMPipeline,
}
TASK_SUBMODELS = {
    "image-text-to-text": (
        "openvino_language_model.xml",
        "openvino_text_embeddings_model.xml",
        "openvino_vision_embeddings_model.xml",
    ),
}
VAD_TASK = "voice-activity-detection"

EXPORTS = [
    (model_type, task)
    for model_type in SUPPORTED_ARCHITECTURES
    for task in get_native_exporter(model_type, None).TASKS
    if task in TASK_PIPELINES
]
PIPELINE_ARCHITECTURES = sorted({model_type for model_type, _ in EXPORTS})
SUPPORTED_VAD_ARCHITECTURES = [
    model_type for model_type in SUPPORTED_ARCHITECTURES if VAD_TASK in get_native_exporter(model_type, None).TASKS
]


def download(model_type: str) -> Path:
    checkpoint = SUPPORTED_ARCHITECTURES[model_type]
    return Path(retry_request(lambda: snapshot_download(checkpoint.repo_id, revision=checkpoint.revision)))


def export(model_dir: Path, output: Path, model_type: str, options: list[str] = ()) -> str:
    """Exports with genai-cli and returns its output."""
    # The checkpoint must go through the native exporter, not through the optimum-intel fallback.
    assert native_genai_cli_model_type(str(model_dir)) == model_type
    remote_code = ["--trust-remote-code"] if get_native_exporter(model_type, None).REQUIRES_REMOTE_CODE else []
    return export_with_genai_cli(model_dir, output, [*remote_code, *options])


_COMPRESSED_ELEMENT_TYPES = {
    "i8": "int8",
    "u8": "int8",
    "i4": "int4",
    "u4": "int4",
    "nf4": "nf4",
    "f4e2m1": "f4e2m1",
    "f8e8m0": "f8e8m0",
    "f8e4m3": "f8e4m3",
}


def num_compressed_weight_nodes(ov_model: ov.Model) -> dict[str, int]:
    """Counts nodes with low-precision outputs per type, as optimum-intel's
    tests/openvino/utils_tests.get_num_quantized_nodes."""
    counts = {}
    for op in ov_model.get_ops():
        for output in op.outputs():
            element_type = _COMPRESSED_ELEMENT_TYPES.get(output.get_element_type().get_type_name())
            if element_type is not None:
                counts[element_type] = counts.get(element_type, 0) + 1
    return counts


def generates_text(output: Path, task: str) -> bool:
    result = TASK_PIPELINES[task](output, "CPU").generate("Hello", max_new_tokens=3, do_sample=False)
    return len(result.texts) == 1

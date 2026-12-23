#!/usr/bin/env python3
# Copyright (C) 2024-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""End-to-end validation of a HuggingFace model with OpenVINO GenAI."""

import argparse
from dataclasses import dataclass, field
import importlib.metadata
import logging
import os
import re
import shlex
import subprocess  # nosec B404
import sys
import time
from pathlib import Path

from detect_model_kind import VLM_VIDEO, detect_model_kind, fetch_config_files

logger = logging.getLogger(__name__)

FAIL_TAIL_LINES = 10  # Lines of output to show on failure (full output goes to per-step log file)

# Embedded task mapping: export task (optimum-cli names, genai-cli takes the same) → (llm_bench --task, wwb --model-type)
# wwb_type=None means WWB step is skipped for that task.
TASK_MAPPING = {
    "text-generation-with-past": ("text_gen", "text"),
    "image-text-to-text": ("visual_text_gen", "visual-text"),
    "text-to-image": ("text-to-image", "text-to-image"),
    "image-to-image": ("image-to-image", "image-to-image"),
    "feature-extraction": ("text_embed", "text-embedding"),
    "text-classification": ("text_rerank", "text-reranking"),
    "text-to-video": ("text-to-video", "text-to-video"),
    "automatic-speech-recognition": ("speech_to_text", None),
}

VLM_TASK = "image-text-to-text"
WWB_VIDEO_MODEL_TYPE = "visual-video-text"

WWB_SIMILARITY_THRESHOLD = 0.95
# llm_bench cannot start these tasks without an input image, so pass a prompt file that provides one.
LLM_BENCH_PROMPT_FILES = {
    "image-to-image": Path("tools/llm_bench/prompts/stable-diffusion-i2i.jsonl"),
}
OV_RUNTIME_CONFIG_JSON = (
    '{"INFERENCE_PRECISION_HINT": "f32", "KV_CACHE_PRECISION": "f32", "DYNAMIC_QUANTIZATION_GROUP_SIZE": 0}'
)
HF_MODEL_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+$")


def _is_huggingface_model_id(model_id: str) -> bool:
    return HF_MODEL_ID_PATTERN.match(model_id) is not None


def _contains_openvino_ir(directory: Path) -> bool:
    """Whether a local directory holds exported OpenVINO IRs rather than a PyTorch checkpoint."""
    return any(directory.rglob("openvino*.xml"))


def _installed_version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _native_genai_cli_exporter(model: str) -> tuple[str, str] | None:
    """``(model_type, transformers version)`` when genai-cli converts ``model`` with a native exporter, else None.
    genai-cli exports every other model through optimum-intel."""
    from openvino_genai._cli.main import native_exporter_for_model

    model_type, exporter = native_exporter_for_model(model)
    return None if exporter is None else (model_type, exporter.TRANSFORMERS_VERSION)


def log_header(args: argparse.Namespace, bench_task: str, wwb_task: str, work_dir: str, log_file: str) -> None:
    logger.info("GenAI Model Checker")
    logger.info("  model_id:    %s", args.model_id)
    logger.info("  task:        %s", args.task)
    logger.info("  exporter:    %s", args.exporter)
    logger.info("  hf_model:    %s", args.hf_model)
    logger.info("  device:      %s", args.device)
    logger.info("  bench_task:  %s", bench_task)
    logger.info("  wwb_type:    %s", wwb_task)
    logger.info("  work_dir:    %s", work_dir)
    logger.info("  log_file:    %s", log_file)
    logger.info("Python: %s", sys.version)
    logger.info("Executable: %s", sys.executable)
    for pkg in ["openvino", "openvino_genai", "openvino_tokenizers", "optimum-intel", "transformers", "diffusers"]:
        logger.info("  %-25s %s", pkg, _installed_version(pkg) or "NOT INSTALLED")


@dataclass
class ToolResult:
    name: str
    success: bool
    err_msg: str | None = None

    def raise_if_failed(self) -> None:
        if not self.success and self.err_msg:
            raise RuntimeError(self.err_msg)


@dataclass
class ToolResultCollector:
    results: list[ToolResult] = field(default_factory=list)
    failures: list[ToolResult] = field(default_factory=list)

    def add_result(self, new_result: ToolResult) -> None:
        self.results.append(new_result)
        if not new_result.success:
            self.failures.append(new_result)

    def raise_if_any_failed(self) -> None:
        if not self.failures:
            return

        full_err_msg = ""
        for result in self.failures:
            full_err_msg += f"FAILED: {result.name} "
            full_err_msg += f"\n{result.err_msg}\n" if result.err_msg else "\n"

        raise RuntimeError(full_err_msg)


class ToolWrapper:
    """Utility to run a command-line tool and capture output for logging."""

    def __init__(self, name: str, commands_list: list, work_dir: Path):
        self.name = name
        self.commands_list = commands_list
        self.work_dir = work_dir
        self.work_dir.mkdir(parents=True, exist_ok=True)

        self.logger_prefix = f"[{self.name}]"
        self.log_path = self.work_dir / f"{self.name}.log"
        self.log_path.touch(exist_ok=True)

    def _post_run_hook(self, result: subprocess.CompletedProcess) -> ToolResult:
        """Process results"""
        if result.returncode == 0:
            return ToolResult(name=self.name, success=True)

        err_messages = []
        err_messages.append(f"{self.logger_prefix}: failed with exit code {result.returncode}")
        err_messages.append(f"{self.logger_prefix}: Last lines from {self.log_path}:")
        for line in result.stdout[-FAIL_TAIL_LINES:]:
            err_messages.append(f"  {line}")
        err_msg = "\n".join(err_messages)
        return ToolResult(name=self.name, success=False, err_msg=err_msg)

    def run(self) -> ToolResult:
        command = shlex.join(self.commands_list)
        logger.info(f"{self.logger_prefix}: {command}")
        logger.info(f"{self.logger_prefix}: Log path: {self.log_path.resolve()}")

        with open(self.log_path, "w") as lf:
            lf.write(f"Command: {command}\n")
            lf.write(f"work_dir: {self.work_dir.resolve() if self.work_dir else Path(os.getcwd()).resolve()}\n")
            lf.write("Tool output:\n")
            lf.flush()

            start = time.perf_counter()
            # Using Popen directly to stream output line-by-line to log file
            proc = subprocess.Popen(
                self.commands_list,
                cwd=os.getcwd(),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=10,
            )

            tool_logs: list[str] = []
            for line in proc.stdout:
                lf.write(line)
                lf.flush()
                tool_logs.append(line.rstrip("\n"))
            proc.wait()

            elapsed = time.perf_counter() - start

        result = subprocess.CompletedProcess(self.commands_list, returncode=proc.returncode, stdout=tool_logs)
        logger.info(f"{self.logger_prefix}: took {elapsed:.2f} seconds")

        return self._post_run_hook(result)


def _export_options(task: str, trust_remote_code: bool) -> list[str]:
    options = ["--task", task, "--weight-format", "fp32"]
    return [*options, "--trust-remote-code"] if trust_remote_code else options


class GenAICliExportTool(ToolWrapper):
    """genai-cli takes the options of optimum-cli. It converts the models it has a native exporter for itself, with the
    transformers version that exporter pins, and every other model through optimum-intel."""

    NAME = "genai_cli_export"

    def __init__(self, model_id: str, task: str, model_dir: Path, work_dir: Path, trust_remote_code: bool = False):
        cmd = [
            sys.executable,
            "-m",
            "openvino_genai._cli",
            "export",
            "-m",
            model_id,
            str(model_dir),
            *_export_options(task, trust_remote_code),
        ]
        super().__init__(name=self.NAME, commands_list=cmd, work_dir=work_dir)


class OptimumExportTool(ToolWrapper):
    NAME = "optimum_export"

    def __init__(self, model_id: str, task: str, model_dir: Path, work_dir: Path, trust_remote_code: bool = False):
        cmd = [
            "optimum-cli",
            "export",
            "openvino",
            "-m",
            model_id,
            str(model_dir),
            *_export_options(task, trust_remote_code),
        ]
        super().__init__(name=self.NAME, commands_list=cmd, work_dir=work_dir)


EXPORT_TOOLS = {"genai-cli": GenAICliExportTool, "optimum-cli": OptimumExportTool}


def _llm_bench_input_args(task: str) -> list[str]:
    prompt_file = LLM_BENCH_PROMPT_FILES.get(task)
    if prompt_file is None:
        return []
    if not prompt_file.is_file():
        raise FileNotFoundError(f"llm_bench prompt file not found: {prompt_file}")
    return ["-pf", str(prompt_file)]


class GenAILlmBenchTool(ToolWrapper):
    def __init__(self, model_dir: Path, task: str, device: str, work_dir: Path):
        llm_bench_script_path = Path("tools/llm_bench/benchmark.py")

        if not llm_bench_script_path.is_file():
            raise FileNotFoundError(f"llm_bench script not found: {llm_bench_script_path}")
        cmd = [
            sys.executable,
            str(llm_bench_script_path),
            "-m",
            str(model_dir),
            "-d",
            device,
            "-n",
            "1",
            "--task",
            task,
            *_llm_bench_input_args(task),
            "--load_config",
            OV_RUNTIME_CONFIG_JSON,
        ]
        super().__init__(name="llm_bench_genai", commands_list=cmd, work_dir=work_dir)

    def _post_run_hook(self, result):
        if result.returncode != 0:
            return super()._post_run_hook(result)
        last_llm_bench_line = result.stdout[-1]
        logger.info(f"{self.logger_prefix}: llm_bench metrics: {last_llm_bench_line}")
        return ToolResult(name=self.name, success=True)


class OptimumLlmBenchTool(ToolWrapper):
    def __init__(self, model_dir: Path, task: str, device: str, work_dir: Path):
        llm_bench_script_path = Path("tools/llm_bench/benchmark.py")

        if not llm_bench_script_path.is_file():
            raise FileNotFoundError(f"llm_bench script not found: {llm_bench_script_path}")
        cmd = [
            sys.executable,
            str(llm_bench_script_path),
            "-m",
            str(model_dir),
            "-d",
            device,
            "-n",
            "1",
            "--task",
            task,
            *_llm_bench_input_args(task),
            "--optimum",
            "--load_config",
            OV_RUNTIME_CONFIG_JSON,
        ]
        super().__init__(name="llm_bench_optimum", commands_list=cmd, work_dir=work_dir)

    def _post_run_hook(self, result):
        if result.returncode != 0:
            return super()._post_run_hook(result)
        last_llm_bench_line = result.stdout[-1]
        logger.info(f"{self.logger_prefix}: llm_bench metrics: {last_llm_bench_line}")
        return ToolResult(name=self.name, success=True)


def _log_csv_listing(logger_prefix: str, directory: Path) -> None:
    """Log CSV files in directory so the agent can inspect them."""
    csv_files = sorted(directory.glob("*.csv")) if directory.is_dir() else []
    if csv_files:
        logger.info("%s: CSV files in %s:", logger_prefix, directory)
        for f in csv_files:
            logger.info("%s:   %s (%d bytes)", logger_prefix, f.name, f.stat().st_size)
    else:
        logger.info("%s: No CSV files found in %s", logger_prefix, directory)


def _validate_wwb_ground_truth_file(gt_data_path: Path) -> None:
    if not gt_data_path.is_file():
        raise FileNotFoundError(
            f"Cannot reuse WWB ground truth: {gt_data_path} does not exist. Run without --skip-wwb-ground-truth first."
        )
    if gt_data_path.stat().st_size == 0:
        raise RuntimeError(
            f"Cannot reuse WWB ground truth: {gt_data_path} is empty. Run without --skip-wwb-ground-truth first."
        )


class HFWWBGroundTruthTool(ToolWrapper):
    def __init__(
        self, model_id: str, task: str, work_dir: Path, num_samples: int, device: str, name_suffix: str = ""
    ):
        cmd = [
            "wwb",
            "--base-model",
            model_id,
            "--gt-data",
            str(work_dir / "gt.csv"),
            "--model-type",
            task,
            "--device",
            device,
            "--num-samples",
            str(num_samples),
            "--hf",  # Use HuggingFace backend for ground truth generation
            "--torch-dtype",
            "fp32",  # Force f32 HF reference, to avoid precision related discrepancies
        ]
        super().__init__(name=f"wwb_hf_ground_truth{name_suffix}", commands_list=cmd, work_dir=work_dir)

    def _post_run_hook(self, result: subprocess.CompletedProcess) -> ToolResult:
        tool_result = super()._post_run_hook(result)
        _log_csv_listing(self.logger_prefix, self.work_dir)
        return tool_result


def parse_wwb_metrics_value(stdout: list[str]) -> float | None:
    # example output, parse similarity
    # INFO:whowhatbench.wwb:Metrics for model: model-check/model_ir
    # INFO:whowhatbench.wwb:   similarity
    # 0    0.957204
    if len(stdout) < 1:
        return None
    metric_value_str = stdout[-1].strip().split()[1]
    return float(metric_value_str)


class OptimumWWBTargetEvaluationTool(ToolWrapper):
    def __init__(
        self, model_dir: Path, task: str, work_dir: Path, num_samples: int, device: str, name_suffix: str = ""
    ):
        cmd = [
            "wwb",
            "--target-model",
            str(model_dir),
            "--gt-data",
            str(work_dir / "gt.csv"),
            "--model-type",
            task,
            "--device",
            device,
            "--num-samples",
            str(num_samples),
            "--ov-config",
            OV_RUNTIME_CONFIG_JSON,
            "--output",
            str(work_dir / "optimum"),
        ]
        super().__init__(name=f"wwb_optimum_target_eval{name_suffix}", commands_list=cmd, work_dir=work_dir)

    def _post_run_hook(self, result: subprocess.CompletedProcess) -> ToolResult:
        _log_csv_listing(self.logger_prefix, self.work_dir / "optimum")
        if result.returncode != 0:
            return super()._post_run_hook(result)

        metrics_value = parse_wwb_metrics_value(result.stdout)
        if metrics_value is None:
            return ToolResult(
                name=self.name,
                success=False,
                err_msg=f"{self.logger_prefix}: Failed to parse WWB metrics value from output.",
            )

        if metrics_value < WWB_SIMILARITY_THRESHOLD:
            return ToolResult(
                name=self.name,
                success=False,
                err_msg=(
                    f"{self.logger_prefix}: WWB similarity {metrics_value:.4f} is below threshold of "
                    f"{WWB_SIMILARITY_THRESHOLD:.2f}."
                ),
            )
        logger.info(
            f"{self.logger_prefix}: optimum similarity {metrics_value:.4f} meets threshold of {WWB_SIMILARITY_THRESHOLD:.2f}."
        )
        return ToolResult(name=self.name, success=True)


class GenAIWWBTargetEvaluationTool(ToolWrapper):
    def __init__(
        self, model_dir: Path, task: str, work_dir: Path, num_samples: int, device: str, name_suffix: str = ""
    ):
        cmd = [
            "wwb",
            "--target-model",
            str(model_dir),
            "--gt-data",
            str(work_dir / "gt.csv"),
            "--model-type",
            task,
            "--device",
            device,
            "--num-samples",
            str(num_samples),
            "--genai",  # Use GenAI backend for target evaluation
            "--ov-config",
            OV_RUNTIME_CONFIG_JSON,
            "--output",
            str(work_dir / "genai"),
        ]
        super().__init__(name=f"wwb_genai_target_eval{name_suffix}", commands_list=cmd, work_dir=work_dir)

    def _post_run_hook(self, result: subprocess.CompletedProcess) -> ToolResult:
        _log_csv_listing(self.logger_prefix, self.work_dir / "genai")
        if result.returncode != 0:
            return super()._post_run_hook(result)

        metrics_value = parse_wwb_metrics_value(result.stdout)
        if metrics_value is None:
            return ToolResult(
                name=self.name,
                success=False,
                err_msg=f"{self.logger_prefix}: Failed to parse WWB metrics value from output.",
            )

        if metrics_value < WWB_SIMILARITY_THRESHOLD:
            return ToolResult(
                name=self.name,
                success=False,
                err_msg=(
                    f"{self.logger_prefix}: WWB similarity {metrics_value:.4f} is below threshold of "
                    f"{WWB_SIMILARITY_THRESHOLD:.2f}."
                ),
            )
        logger.info(
            f"{self.logger_prefix}: genai similarity {metrics_value:.4f} meets threshold of {WWB_SIMILARITY_THRESHOLD:.2f}."
        )
        return ToolResult(name=self.name, success=True)


def _setup_exception_logging() -> None:
    def handle_exception(exc_type, exc_value, exc_traceback):
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_traceback)
            return
        logger.critical("Unhandled exception", exc_info=(exc_type, exc_value, exc_traceback))

    sys.excepthook = handle_exception


def _setup_logging(log_file: Path) -> None:
    file_handler = logging.FileHandler(log_file, mode="w")
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s: %(message)s"))
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(logging.Formatter("%(message)s"))
    logging.basicConfig(level=logging.INFO, handlers=[console_handler, file_handler])
    _setup_exception_logging()


def _get_arguments() -> argparse.Namespace:
    def model_id_validator(model_id: str) -> str:
        if _is_huggingface_model_id(model_id):
            return model_id
        # Accept a path to an existing directory with OpenVINO IR model
        if Path(model_id).is_dir():
            return model_id
        raise argparse.ArgumentTypeError(
            f"Invalid model_id format: {model_id}\n"
            "Expected: HuggingFace model ID (org/model) or path to existing OpenVINO IR directory"
        )

    def positive_integer(value: str) -> int:
        ivalue = int(value)
        if ivalue < 1:
            raise argparse.ArgumentTypeError("Minimum input value is 1")
        return ivalue

    class _HelpFormatter(argparse.RawDescriptionHelpFormatter, argparse.ArgumentDefaultsHelpFormatter):
        pass

    parser = argparse.ArgumentParser(
        description=(
            "End-to-end validation of a HuggingFace model with OpenVINO GenAI.\n\n"
            "Steps:\n"
            "  1. Export model to OpenVINO IR via genai-cli (default) or optimum-cli (--exporter).\n"
            "  2. Inference test via llm_bench (1 iteration), with GenAI and Optimum backends.\n"
            f"  3. Accuracy check via who-what-benchmark (similarity threshold: {WWB_SIMILARITY_THRESHOLD}):\n"
            "       a. Generate ground truth with HuggingFace backend.\n"
            "       b. Evaluate with Optimum backend.\n"
            "       c. Evaluate with GenAI backend.\n"
            f"     For {VLM_TASK} models with video input, WWB also runs with video inputs\n"
            f"     (wwb --model-type {WWB_VIDEO_MODEL_TYPE}).\n\n"
            "genai-cli converts a model with its native exporter when the model type has one, and through optimum-intel\n"
            "otherwise. The Optimum backend steps are skipped for a native export: optimum-intel cannot load those IRs."
        ),
        epilog=(
            "Examples:\n"
            "  python check_model.py \\\n"
            "      --model-id tencent/HY-MT1.5-1.8B \\\n"
            "      --task text-generation-with-past \\\n"
            "      --work-dir /tmp/genai-model-check\n\n"
            "  # Use a pre-converted local model (export is skipped automatically):\n"
            "  python check_model.py \\\n"
            "      --model-id /path/to/model_ir \\\n"
            "      --task text-generation-with-past\n\n"
            "  # Local paths shaped like org/model must be passed as ./org/model or absolute paths.\n\n"
            "  # Export a local PyTorch checkpoint (a directory without OpenVINO IRs):\n"
            "  python check_model.py \\\n"
            "      --model-id /path/to/checkpoint \\\n"
            "      --task text-generation-with-past\n\n"
            "  # Validate an existing IR directory against the checkpoint it was exported from:\n"
            "  python check_model.py \\\n"
            "      --model-id /path/to/model_ir \\\n"
            "      --hf-model /path/to/checkpoint \\\n"
            "      --task text-generation-with-past\n\n"
            "  # Export with optimum-cli instead of genai-cli:\n"
            "  python check_model.py \\\n"
            "      --model-id tencent/HY-MT1.5-1.8B \\\n"
            "      --task text-generation-with-past \\\n"
            "      --exporter optimum-cli\n\n"
            "  # Reuse existing IR, skip accuracy check:\n"
            "  python check_model.py \\\n"
            "      --model-id tencent/HY-MT1.5-1.8B \\\n"
            "      --task text-generation-with-past \\\n"
            "      --skip-export --skip-wwb\n\n"
            "  # Reuse existing IR and WWB ground truth, rerun target evaluation:\n"
            "  python check_model.py \\\n"
            "      --model-id tencent/HY-MT1.5-1.8B \\\n"
            "      --task text-generation-with-past \\\n"
            "      --skip-export --skip-llm-bench --skip-wwb-ground-truth"
        ),
        formatter_class=_HelpFormatter,
    )
    parser.add_argument(
        "--model-id",
        type=model_id_validator,
        required=True,
        help=(
            "HuggingFace model identifier (e.g. tencent/HY-MT1.5-1.8B), path to existing OpenVINO IR directory, "
            "or path to a local checkpoint directory (no OpenVINO IRs inside), which is exported"
        ),
    )
    parser.add_argument(
        "--task",
        required=True,
        choices=sorted(TASK_MAPPING.keys()),
        help="export task, as named by optimum-cli (e.g. text-generation-with-past)",
    )

    parser.add_argument(
        "--exporter",
        choices=list(EXPORT_TOOLS),
        default="genai-cli",
        help="Tool that exports the model. genai-cli uses optimum-intel for models without a native exporter.",
    )
    parser.add_argument(
        "--hf-model",
        help=(
            "HuggingFace model identifier or local checkpoint for the WWB ground truth. Default: --model-id. "
            "Needed when --model-id is an OpenVINO IR directory without the PyTorch weights."
        ),
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Pass --trust-remote-code to the export (models whose code is in the checkpoint repository)",
    )
    parser.add_argument("--work-dir", default="/tmp/genai-model-check", help="Working directory for outputs")
    parser.add_argument("--device", default="CPU", help="Inference device")
    parser.add_argument(
        "--skip-export", action="store_true", help="Skip model export (reuse existing IR in work-dir/model_ir)"
    )
    parser.add_argument("--skip-llm-bench", action="store_true", help="Skip llm_bench inference test")
    parser.add_argument("--skip-wwb", action="store_true", help="Skip who-what-benchmark accuracy check")
    parser.add_argument(
        "--skip-wwb-ground-truth",
        action="store_true",
        help="Skip WWB ground-truth generation and reuse <work-dir>/wwb/gt.csv "
        "(and <work-dir>/wwb_video/gt.csv for the video pass)",
    )
    parser.add_argument("--num-samples", type=positive_integer, default=4, help="Number of WWB samples")
    parser.add_argument(
        "--video-input",
        choices=["auto", "on", "off"],
        default="auto",
        help=f"Run the additional WWB pass with video inputs for {VLM_TASK} models. "
        "auto: detect video input support from the model config files",
    )
    args = parser.parse_args()
    if args.video_input != "auto" and args.task != VLM_TASK:
        parser.error(f"--video-input {args.video_input} is supported for --task {VLM_TASK} only")
    return args


def _has_video_input(args: argparse.Namespace, config_dir: Path | None) -> bool:
    """config_dir is None when the config files have to be fetched for the Hugging Face model ID."""
    if args.task != VLM_TASK:
        return False
    if args.video_input != "auto":
        logger.info("Video input: %s (set by --video-input)", args.video_input)
        return args.video_input == "on"
    model_kind = detect_model_kind(config_dir or fetch_config_files(args.model_id))
    logger.info("Detected model kind: %s (%s)", model_kind.kind, "; ".join(model_kind.evidence))
    return model_kind.kind == VLM_VIDEO


def main():
    args = _get_arguments()
    if args.hf_model is None:
        args.hf_model = args.model_id

    bench_task, wwb_task = TASK_MAPPING[args.task]

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    log_file = work_dir / "check_model.log"
    _setup_logging(log_file)

    # Detect local model path: a directory with OpenVINO IRs is used as model_dir and export is skipped, any other
    # directory is a checkpoint to export.
    model_path = Path(args.model_id)
    is_local_model = model_path.is_dir() and not _is_huggingface_model_id(args.model_id)
    if is_local_model and _contains_openvino_ir(model_path):
        model_dir = model_path.resolve()
        args.skip_export = True
        logger.info("Local model path detected: %s. Skipping export.", model_dir)
        if args.hf_model == args.model_id and not (args.skip_wwb or args.skip_wwb_ground_truth or wwb_task is None):
            logger.warning(
                "WWB ground truth is generated from the IR directory itself. Pass --hf-model <checkpoint> when the "
                "directory does not contain the PyTorch weights."
            )
    else:
        model_dir = work_dir / "model_ir"

    log_header(args, bench_task, wwb_task, work_dir, log_file)

    has_video_input = False
    if not args.skip_wwb and wwb_task is not None:
        config_dir = model_dir if args.skip_export else model_path if is_local_model else None
        has_video_input = _has_video_input(args, config_dir)

    # The Optimum backend cannot load the IRs of a native genai-cli exporter, and those IRs are exported with the
    # transformers version the exporter pins.
    native_exporter_source = str(model_dir) if args.skip_export else args.model_id
    native_exporter = _native_genai_cli_exporter(native_exporter_source) if args.exporter == "genai-cli" else None
    if native_exporter is not None:
        model_type, transformers_version = native_exporter
        logger.info(
            "genai-cli converts `%s` natively with transformers %s. Skipping the Optimum backend steps.",
            model_type,
            transformers_version,
        )
        installed_transformers = _installed_version("transformers")
        if installed_transformers != transformers_version:
            logger.warning(
                "The HF ground truth runs with the installed transformers %s, not %s. Use an environment with "
                "transformers %s if the HF reference differs.",
                installed_transformers,
                transformers_version,
                transformers_version,
            )

    # Step 1: Export
    if args.skip_export:
        logger.info("Skipping model export. Reusing existing IR: %s", model_dir)
    else:
        export_tool = EXPORT_TOOLS[args.exporter]
        export_work_dir = work_dir / export_tool.NAME
        result = export_tool(args.model_id, args.task, model_dir, export_work_dir, args.trust_remote_code).run()
        result.raise_if_failed()

    tools_results = ToolResultCollector()

    # Step 2: Inference test
    if args.skip_llm_bench:
        logger.info("Skipping llm_bench test")
    else:
        llm_bench_work_dir = work_dir / "llm_bench"
        genai_llm_bench_result = GenAILlmBenchTool(model_dir, bench_task, args.device, llm_bench_work_dir).run()
        tools_results.add_result(genai_llm_bench_result)

        if native_exporter is None:
            optimum_llm_bench_result = OptimumLlmBenchTool(model_dir, bench_task, args.device, llm_bench_work_dir).run()
            tools_results.add_result(optimum_llm_bench_result)

    # Step 3: WWB accuracy
    wwb_passes = []  # (wwb --model-type, work sub-directory, tool name suffix)
    if args.skip_wwb or wwb_task is None:
        logger.info("Skipping wwb accuracy check")
    else:
        wwb_passes.append((wwb_task, "wwb", ""))
        if has_video_input:
            wwb_passes.append((WWB_VIDEO_MODEL_TYPE, "wwb_video", "_video"))

    for wwb_model_type, wwb_subdir, name_suffix in wwb_passes:
        wwb_work_dir = work_dir / wwb_subdir
        wwb_gt_data_path = wwb_work_dir / "gt.csv"
        if args.skip_wwb_ground_truth:
            _validate_wwb_ground_truth_file(wwb_gt_data_path)
            logger.info("Skipping WWB ground-truth generation. Reusing existing GT data: %s", wwb_gt_data_path)
            _log_csv_listing(f"[wwb_hf_ground_truth{name_suffix}]", wwb_work_dir)
        else:
            hf_gt_result = HFWWBGroundTruthTool(
                args.hf_model, wwb_model_type, wwb_work_dir, args.num_samples, args.device, name_suffix
            ).run()
            tools_results.add_result(hf_gt_result)

        if native_exporter is None:
            optimum_result = OptimumWWBTargetEvaluationTool(
                model_dir, wwb_model_type, wwb_work_dir, args.num_samples, args.device, name_suffix
            ).run()
            tools_results.add_result(optimum_result)

        genai_result = GenAIWWBTargetEvaluationTool(
            model_dir, wwb_model_type, wwb_work_dir, args.num_samples, args.device, name_suffix
        ).run()
        tools_results.add_result(genai_result)

    tools_results.raise_if_any_failed()


if __name__ == "__main__":
    main()

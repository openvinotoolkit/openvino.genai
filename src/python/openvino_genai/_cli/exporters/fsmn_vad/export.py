# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Native export of the FunASR FSMN-VAD model (funasr/fsmn-vad).

``openvino_model`` computes the frame posteriors of T consecutive feature frames of one recording and keeps no state
between calls:

* ``speech`` [1, T, 400]: the 80-bin fbank features stacked by 5 frames (LFR) and normalized with am.mvn.
* ``in_cache0`` ... ``in_cache3`` [1, 128, 19, 1]: the cache of each FSMN layer, zeros at the start of a recording.
* ``probabilities`` [1, T, 248]: the softmax posteriors of each frame, class 0 is silence.
* ``out_cache0`` ... ``out_cache3`` [1, 128, 19, 1]: the caches to pass as ``in_cache0`` ... with the next frames.

The output directory holds openvino_model.xml, openvino_model.bin, am.mvn, the checkpoint's config.yaml and
configuration.json (unchanged, when present) and a config.json that identifies the model type and keeps the fields of
the checkpoint config.json, if any. No other checkpoint file is copied.
"""

import json
import logging
import shutil
from argparse import Namespace
from collections.abc import Callable
from pathlib import Path

from openvino_genai._cli.exporters.base import NativeExporter, register_exporter
from openvino_genai._cli.exporters.common import (
    config_mismatches,
    convert_exported_program,
    load_yaml_config,
    resolve_model_dir,
    save_submodel,
    torch_export,
    weight_compression_config_from_args,
)

logger = logging.getLogger(__name__)

_CHECKPOINT_FILE = "model.pt"
_CMVN_FILE = "am.mvn"
_CONFIG_FILE = "config.yaml"
_SUPPORTING_FILES = (_CMVN_FILE, _CONFIG_FILE, "configuration.json")
_ALLOW_PATTERNS = [_CHECKPOINT_FILE, *_SUPPORTING_FILES, "config.json"]

_FUNASR_MODEL = "FsmnVADStreaming"
_FUNASR_FRONTEND = "WavFrontendOnline"
_FUNASR_ENCODER = "FSMN"
# `speech` is defined as the features of this frontend, so checkpoints with another feature extraction are rejected.
_FRONTEND_CONF = {
    "fs": 16000,
    "window": "hamming",
    "n_mels": 80,
    "frame_length": 25,
    "frame_shift": 10,
    "dither": 0.0,
    "lfr_m": 5,
    "lfr_n": 1,
}
# Segmentation settings of funasr/fsmn-vad, which applications of this export may rely on. A checkpoint may omit any of
# them: these are also FunASR's defaults.
_MODEL_CONF = {
    "sample_rate": 16000,
    "detect_mode": 1,
    "window_size_ms": 200,
    "sil_to_speech_time_thres": 150,
    "speech_to_sil_time_thres": 150,
    "speech_2_noise_ratio": 1.0,
    "do_extend": 1,
    "lookback_time_start_point": 200,
    "lookahead_time_end_point": 100,
    "snr_thres": -100.0,
    "noise_frame_num_used_for_snr": 100,
    "decibel_thres": -100.0,
    "fe_prior_thres": 1e-4,
    "silence_pdf_num": 1,
    "sil_pdf_ids": [0],
    "frame_in_ms": 10,
    "frame_length_ms": 25,
}
# Segmentation settings a checkpoint may change, with their funasr/fsmn-vad values. The encoder does not use them.
_SEGMENTER_SETTINGS = {
    "max_end_silence_time": 800,
    "max_single_segment_time": 60000,
    "speech_noise_thres": 0.6,
}

_INPUT_NAMES = ["speech", *(f"in_cache{i}" for i in range(4))]
_OUTPUT_NAMES = ["probabilities", *(f"out_cache{i}" for i in range(4))]


@register_exporter
class FSMNVADExporter(NativeExporter):
    MODEL_TYPE = "fsmn_vad"
    TASKS = ("voice-activity-detection",)
    TRANSFORMERS_VERSION = None
    STATEFUL = False

    @classmethod
    def recognizes(cls, find_file: Callable[[str], Path | None]) -> bool:
        config_path = find_file(_CONFIG_FILE)
        if config_path is None:
            return False
        try:
            config = load_yaml_config(config_path)
        except ValueError as error:
            logger.debug(error)
            return False
        return isinstance(config, dict) and config.get("model") == _FUNASR_MODEL

    @classmethod
    def validate_args(cls, args: Namespace) -> None:
        super().validate_args(args)
        if args.variant is not None:
            raise ValueError(f"--variant is not supported for `{cls.MODEL_TYPE}` models.")
        from huggingface_hub.errors import HfHubHTTPError

        try:
            model_dir = resolve_model_dir(args.model, args.cache_dir, _ALLOW_PATTERNS)
        except (HfHubHTTPError, OSError) as error:
            raise ValueError(
                f"Cannot download the `{cls.MODEL_TYPE}` checkpoint {args.model}: {type(error).__name__}: {error}"
            ) from error
        model_conf = cls._validate_checkpoint(model_dir)
        for key, reference in _SEGMENTER_SETTINGS.items():
            if model_conf.get(key, reference) != reference:
                logger.warning(
                    f"{model_dir / _CONFIG_FILE} sets model_conf.{key} to {model_conf[key]!r} (funasr/fsmn-vad: "
                    f"{reference}). The encoder does not use segmentation settings; configure this value in the "
                    "application's segmenter."
                )

    @classmethod
    def _validate_checkpoint(cls, model_dir: Path) -> dict:
        """Checks the checkpoint files and the FunASR settings the exported model depends on; returns model_conf."""
        missing = [name for name in (_CHECKPOINT_FILE, _CMVN_FILE, _CONFIG_FILE) if not (model_dir / name).is_file()]
        if missing:
            raise ValueError(
                f"`{cls.MODEL_TYPE}` models are exported from the FunASR checkpoint files {_CHECKPOINT_FILE}, "
                f"{_CMVN_FILE} and {_CONFIG_FILE}; {model_dir} has no {', '.join(missing)}"
            )
        from openvino_genai._cli.exporters.fsmn_vad.model import ENCODER_CONF

        config_path = model_dir / _CONFIG_FILE
        config = load_yaml_config(config_path)
        if not isinstance(config, dict):
            raise ValueError(f"{config_path} is not a FunASR model configuration")
        mismatches = [
            f"{key} is {config.get(key)!r}, expected {expected!r}"
            for key, expected in (
                ("model", _FUNASR_MODEL),
                ("frontend", _FUNASR_FRONTEND),
                ("encoder", _FUNASR_ENCODER),
            )
            if config.get(key) != expected
        ]
        mismatches += config_mismatches("frontend_conf", config.get("frontend_conf"), _FRONTEND_CONF)
        mismatches += config_mismatches("encoder_conf", config.get("encoder_conf"), ENCODER_CONF)
        model_conf = config.get("model_conf")
        if model_conf is None:
            model_conf = {}
        if isinstance(model_conf, dict):
            mismatches += [
                f"model_conf.{key} is {model_conf[key]!r}, expected {expected!r}"
                for key, expected in _MODEL_CONF.items()
                if key in model_conf and model_conf[key] != expected
            ]
        else:
            mismatches.append(f"model_conf is {model_conf!r}, expected a mapping")
        if mismatches:
            raise ValueError(f"{config_path} is not a supported FSMN-VAD configuration: {'; '.join(mismatches)}")
        return model_conf

    def export(self) -> None:
        import torch
        from torch.export import Dim

        from openvino_genai._cli.exporters.fsmn_vad import model as fsmn_vad

        args = self.args
        model_dir = resolve_model_dir(args.model, args.cache_dir, _ALLOW_PATTERNS)
        self._validate_checkpoint(model_dir)
        output = Path(args.output)

        logger.info(f"Loading {model_dir / _CHECKPOINT_FILE}")
        encoder = fsmn_vad.load_encoder(model_dir / _CHECKPOINT_FILE)
        speech = torch.zeros(1, 30, fsmn_vad.ENCODER_CONF["input_dim"])
        caches = [torch.zeros(fsmn_vad.CACHE_SHAPE) for _ in range(4)]
        # torch 2.6 cannot solve the shape guards of an unbounded frame dimension. The bound only applies to tracing:
        # the frame dimension of the OpenVINO model is unbounded.
        frames = Dim("frames", max=1_000_000)
        ep = torch_export(encoder, args=(speech, *caches), dynamic_shapes=({1: frames}, None, None, None, None))
        ov_model = convert_exported_program(ep, _INPUT_NAMES, _OUTPUT_NAMES)
        output.mkdir(parents=True, exist_ok=True)
        save_submodel(
            ov_model, output / "openvino_model.xml", args.weight_format, weight_compression_config_from_args(args)
        )

        for name in _SUPPORTING_FILES:
            src, dst = model_dir / name, output / name
            if not src.is_file() or (dst.exists() and dst.samefile(src)):
                continue
            # Replace instead of overwriting: the destination may be a link to another file, such as a Hub cache blob.
            dst.unlink(missing_ok=True)
            shutil.copyfile(src, dst)
        source_config = model_dir / "config.json"
        config = json.loads(source_config.read_text(encoding="utf-8")) if source_config.is_file() else {}
        config["model_type"] = self.MODEL_TYPE
        output_config = output / "config.json"
        output_config.unlink(missing_ok=True)
        output_config.write_text(json.dumps(config, indent=2) + "\n")
        logger.info(f"Model exported to {output}")

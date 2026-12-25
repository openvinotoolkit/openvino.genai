# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Native export of FunASR FSMN-VAD models (funasr/fsmn-vad), with the architecture read from ``encoder_conf``.

``openvino_model`` processes T feature frames from one recording. The cache of each FSMN layer is model state
(ReadValue/Assign, f32, zeros when an infer request starts): an infer request holds the encoder state of one
recording, and a new infer request or ``reset_state()`` starts the next one.

Input:

* ``speech`` [1, T, 400]: the 80-bin fbank features stacked by 5 frames (LFR) and normalized with am.mvn.

Output:

* ``probabilities`` [1, T, output_dim]: the softmax posteriors of each frame, class 0 is silence.

The output directory holds openvino_model.xml, openvino_model.bin, the checkpoint's am.mvn and config.json. The exported
config.json keeps the fields of the checkpoint's own config.json, if it has one, and sets ``model_type``,
``frontend_conf`` and ``model_conf``. ``model_conf`` holds the effective segmentation settings: the FunASR 1.4.16
defaults, overridden by the ``model_conf`` of the checkpoint's config.yaml, which its top-level settings override in
turn.
"""

import json
import logging
import shutil
from argparse import Namespace
from collections.abc import Callable, Collection
from pathlib import Path

from openvino_genai._cli.exporters.base import NativeExporter, register_exporter
from openvino_genai._cli.exporters.common import (
    config_mismatches,
    convert_exported_program,
    is_finite_number,
    is_integer_value,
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
_ALLOW_PATTERNS = [_CHECKPOINT_FILE, _CMVN_FILE, _CONFIG_FILE, "config.json"]

_FUNASR_MODEL = "FsmnVADStreaming"
_FUNASR_FRONTEND = "WavFrontendOnline"
_FUNASR_ENCODER = "FSMN"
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
_INT64_MAX = 2**63 - 1
# FSMN constructor parameters of FunASR 1.4.16 (funasr/models/fsmn_vad_streaming/encoder.py) besides use_softmax.
_ENCODER_PARAMS = {
    "input_dim": (_FRONTEND_CONF["n_mels"] * _FRONTEND_CONF["lfr_m"],) * 2,
    "input_affine_dim": (1, _INT64_MAX),
    "fsmn_layers": (1, _INT64_MAX),
    "linear_dim": (1, _INT64_MAX),
    "proj_dim": (1, _INT64_MAX),
    # lorder 1 caches no past frames: FunASR's streaming cache then holds the whole chunk and fails on the next call.
    "lorder": (2, _INT64_MAX),
    # A right context looks ahead of each call: FunASR pads it with zeros, so results would depend on the chunking.
    "rorder": (0, 0),
    "lstride": (1, _INT64_MAX),
    "rstride": (0, _INT64_MAX),
    "output_affine_dim": (1, _INT64_MAX),
    "output_dim": (1, _INT64_MAX),
}
# VADXOptions defaults of FunASR 1.4.16 (funasr/models/fsmn_vad_streaming/model.py); checkpoint values override them.
_SEGMENTATION_DEFAULTS = {
    "window_size_ms": 200,
    "sil_to_speech_time_thres": 150,
    "speech_to_sil_time_thres": 150,
    "lookback_time_start_point": 200,
    "lookahead_time_end_point": 100,
    "max_end_silence_time": 800,
    "max_single_segment_time": 60000,
    "noise_frame_num_used_for_snr": 100,
    "speech_2_noise_ratio": 1.0,
    "speech_noise_thres": 0.6,
    "snr_thres": -100.0,
    "decibel_thres": -100.0,
}
_VALIDATED_DEFAULTS = {
    "sample_rate": 16000,
    "frame_in_ms": 10,
    "frame_length_ms": 25,
    "detect_mode": 1,
    "do_extend": 1,
    "silence_pdf_num": 1,
    "sil_pdf_ids": [0],
    "fe_prior_thres": 1e-4,
}
_MODEL_CONF_RANGES = {
    "sample_rate": (_FRONTEND_CONF["fs"],) * 2,
    "frame_in_ms": (_FRONTEND_CONF["frame_shift"],) * 2,
    "frame_length_ms": (_FRONTEND_CONF["frame_length"],) * 2,
    "detect_mode": (1, 1),
    "do_extend": (1, 1),
    "silence_pdf_num": (1, 1),
    "window_size_ms": (_FRONTEND_CONF["frame_shift"], _INT64_MAX),
    "sil_to_speech_time_thres": (0, _INT64_MAX),
    "speech_to_sil_time_thres": (0, _INT64_MAX),
    "lookback_time_start_point": (0, _INT64_MAX),
    "lookahead_time_end_point": (0, _INT64_MAX),
    "max_end_silence_time": (0, _INT64_MAX),
    "max_single_segment_time": (0, _INT64_MAX),
    "noise_frame_num_used_for_snr": (1, _INT64_MAX),
}


def _integer_mismatches(
    section: str, values: dict, ranges: dict[str, tuple[int, int]], *, top_level: Collection[str] = ()
) -> list[str]:
    mismatches = []
    for key, (low, high) in ranges.items():
        value = values.get(key, "<missing>")
        if not (is_integer_value(value) and low <= value <= high):
            expected = repr(low) if low == high else f"an integer from {low} to {high}"
            name = key if key in top_level else f"{section}.{key}"
            mismatches.append(f"{name} is {value!r}, expected {expected}")
    return mismatches


def _encoder_conf_mismatches(encoder_conf: object) -> list[str]:
    if not isinstance(encoder_conf, dict):
        return [f"encoder_conf is {encoder_conf!r}, expected a mapping"]
    mismatches = _integer_mismatches("encoder_conf", encoder_conf, _ENCODER_PARAMS)
    if encoder_conf.get("use_softmax", True) is not True:
        mismatches.append(f"encoder_conf.use_softmax is {encoder_conf['use_softmax']!r}, expected True")
    unknown = sorted(encoder_conf.keys() - _ENCODER_PARAMS.keys() - {"use_softmax"}, key=str)
    mismatches += [f"encoder_conf.{key} is {encoder_conf[key]!r}, expected <absent>" for key in unknown]
    return mismatches


def _resolve_model_conf(model_conf: dict, top_level: dict) -> tuple[dict, list[str]]:
    """Resolves the settings like FunASR: top-level config.yaml values override model_conf, which overrides the FunASR
    defaults. Returns the settings for config.json and the mismatches."""
    conf = {**_SEGMENTATION_DEFAULTS, **_VALIDATED_DEFAULTS, **model_conf, **top_level}
    mismatches = _integer_mismatches("model_conf", conf, _MODEL_CONF_RANGES, top_level=top_level)
    checks = (
        ("sil_pdf_ids", conf["sil_pdf_ids"] == [0] and is_integer_value(conf["sil_pdf_ids"][0]), "[0]"),
        (
            "fe_prior_thres",
            is_finite_number(conf["fe_prior_thres"]) and conf["fe_prior_thres"] < 1,
            "a finite number below 1",
        ),
        (
            "speech_2_noise_ratio",
            is_finite_number(conf["speech_2_noise_ratio"]) and conf["speech_2_noise_ratio"] >= 0,
            "a finite number of at least 0",
        ),
        ("speech_noise_thres", is_finite_number(conf["speech_noise_thres"]), "a finite number"),
        ("snr_thres", is_finite_number(conf["snr_thres"]), "a finite number"),
        ("decibel_thres", is_finite_number(conf["decibel_thres"]), "a finite number"),
    )
    mismatches += [
        f"{key if key in top_level else 'model_conf.' + key} is {conf[key]!r}, expected {expected}"
        for key, valid, expected in checks
        if not valid
    ]
    if mismatches:
        return {}, mismatches
    resolved = {
        key: float(conf[key]) if isinstance(default, float) else conf[key]
        for key, default in _SEGMENTATION_DEFAULTS.items()
    }
    return resolved, mismatches


@register_exporter
class FSMNVADExporter(NativeExporter):
    MODEL_TYPE = "fsmn_vad"
    TASKS = ("voice-activity-detection",)
    TRANSFORMERS_VERSION = None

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
        cls._validate_checkpoint(model_dir)

    @classmethod
    def _validate_checkpoint(cls, model_dir: Path) -> tuple[dict, dict]:
        """Validates checkpoint files and configuration; returns encoder_conf and the settings for config.json."""
        missing = [name for name in (_CHECKPOINT_FILE, _CMVN_FILE, _CONFIG_FILE) if not (model_dir / name).is_file()]
        if missing:
            raise ValueError(
                f"`{cls.MODEL_TYPE}` models are exported from the FunASR checkpoint files {_CHECKPOINT_FILE}, "
                f"{_CMVN_FILE} and {_CONFIG_FILE}; {model_dir} has no {', '.join(missing)}"
            )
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
        mismatches += _encoder_conf_mismatches(config.get("encoder_conf"))
        model_conf = config.get("model_conf")
        if model_conf is None:
            model_conf = {}
        # FunASR's AutoModel updates model_conf with every top-level key before building the model (auto_model.py).
        top_level = {key: config[key] for key in (*_SEGMENTATION_DEFAULTS, *_VALIDATED_DEFAULTS) if key in config}
        resolved = {}
        if isinstance(model_conf, dict):
            resolved, model_conf_mismatches = _resolve_model_conf(model_conf, top_level)
            mismatches += model_conf_mismatches
        else:
            mismatches.append(f"model_conf is {model_conf!r}, expected a mapping")
        if mismatches:
            raise ValueError(f"{config_path} is not a supported FSMN-VAD configuration: {'; '.join(mismatches)}")
        return config["encoder_conf"], {"frontend_conf": dict(_FRONTEND_CONF), "model_conf": resolved}

    def export(self) -> None:
        import torch
        from openvino._offline_transformations import apply_make_stateful_transformation
        from torch.export import Dim

        from openvino_genai._cli.exporters.fsmn_vad import model as fsmn_vad

        args = self.args
        model_dir = resolve_model_dir(args.model, args.cache_dir, _ALLOW_PATTERNS)
        encoder_conf, settings = self._validate_checkpoint(model_dir)
        output = Path(args.output)

        logger.info(f"Loading {model_dir / _CHECKPOINT_FILE}")
        encoder = fsmn_vad.load_encoder(model_dir / _CHECKPOINT_FILE, encoder_conf)
        layers = encoder_conf["fsmn_layers"]
        speech = torch.zeros(1, 30, encoder_conf["input_dim"])
        caches = [torch.zeros(fsmn_vad.cache_shape(encoder_conf)) for _ in range(layers)]
        input_names = ["speech", *(f"in_cache{i}" for i in range(layers))]
        output_names = ["probabilities", *(f"out_cache{i}" for i in range(layers))]
        # torch 2.6 cannot solve the shape guards of an unbounded frame dimension. The bound only applies to tracing:
        # the frame dimension of the OpenVINO model is unbounded.
        frames = Dim("frames", max=1_000_000)
        ep = torch_export(encoder, args=(speech, *caches), dynamic_shapes=({1: frames}, (None,) * layers))
        ov_model = convert_exported_program(ep, input_names, output_names)
        apply_make_stateful_transformation(ov_model, dict(zip(input_names[1:], output_names[1:])))
        output.mkdir(parents=True, exist_ok=True)
        save_submodel(
            ov_model, output / "openvino_model.xml", args.weight_format, weight_compression_config_from_args(args)
        )

        cmvn, output_cmvn = model_dir / _CMVN_FILE, output / _CMVN_FILE
        if not (output_cmvn.exists() and output_cmvn.samefile(cmvn)):
            # Replace instead of overwriting: the destination may be a link to another file, such as a Hub cache blob.
            output_cmvn.unlink(missing_ok=True)
            shutil.copyfile(cmvn, output_cmvn)
        source_config = model_dir / "config.json"
        config = json.loads(source_config.read_text(encoding="utf-8")) if source_config.is_file() else {}
        config.update(model_type=self.MODEL_TYPE, **settings)
        output_config = output / "config.json"
        output_config.unlink(missing_ok=True)
        output_config.write_text(json.dumps(config, indent=2) + "\n")
        logger.info(f"Model exported to {output}")

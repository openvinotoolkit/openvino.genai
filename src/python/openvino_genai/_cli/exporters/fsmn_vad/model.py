# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Load FSMN-VAD checkpoint weights into FunASR's encoder with explicit cache inputs and outputs."""

import contextlib
import io
import logging
import pickle  # nosec B403
import warnings
from pathlib import Path

import torch

from openvino_genai._cli.uv_env import provide_packages

FUNASR_REQUIREMENT = "funasr==1.4.16"

_CHECKPOINT_PREFIX = "encoder."


def _import_funasr_encoder() -> tuple[type[torch.nn.Module], type[torch.nn.Module]]:
    # FunASR's package initialization prints messages and changes warning filters and root logging.
    root_handlers, root_level = list(logging.root.handlers), logging.root.level
    try:
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            from funasr.models.fsmn_vad_streaming import encoder
    finally:
        logging.root.handlers[:] = root_handlers
        logging.root.setLevel(root_level)
    return encoder.FSMN, encoder.FSMNExport


def cache_shape(encoder_conf: dict) -> tuple[int, int, int, int]:
    """Shape of the cache of each FSMN layer: the past ``(lorder - 1) * lstride`` projected frames."""
    return 1, encoder_conf["proj_dim"], (encoder_conf["lorder"] - 1) * encoder_conf["lstride"], 1


def load_encoder(checkpoint: Path, encoder_conf: dict) -> torch.nn.Module:
    """Loads the encoder weights of a FunASR ``model.pt`` into ``FSMN(**encoder_conf)``; every tensor must match.

    The returned FSMNExport maps ``speech`` [1, T, input_dim] and one cache of ``cache_shape(encoder_conf)`` per FSMN
    layer to the frame posteriors [1, T, output_dim] and the list of updated caches.
    """
    try:
        state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, RuntimeError, EOFError) as error:
        raise ValueError(f"Cannot read {checkpoint} as a PyTorch state dict: {error}") from error
    if not isinstance(state_dict, dict) or not all(isinstance(key, str) for key in state_dict):
        raise ValueError(f"{checkpoint} does not hold a state dict")

    provide_packages([FUNASR_REQUIREMENT])
    FSMN, FSMNExport = _import_funasr_encoder()

    encoder = FSMN(**encoder_conf)
    stripped = {key.removeprefix(_CHECKPOINT_PREFIX): value for key, value in state_dict.items()}
    if len(stripped) != len(state_dict):
        raise ValueError(f"{checkpoint} holds tensors whose names differ only by the {_CHECKPOINT_PREFIX!r} prefix")
    try:
        encoder.load_state_dict(stripped, strict=True)
    except RuntimeError as error:
        raise ValueError(
            f"{checkpoint} does not match the FunASR FSMN-VAD encoder; expected the encoder state dict, with or "
            f"without the {_CHECKPOINT_PREFIX!r} key prefix: {error}"
        ) from error
    return FSMNExport(encoder).eval()

# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Load official FSMN-VAD weights into FunASR's encoder with explicit cache inputs and outputs."""

import contextlib
import io
import logging
import pickle  # nosec B403
import warnings
from pathlib import Path

import torch

from openvino_genai._cli.uv_env import provide_packages

FUNASR_REQUIREMENT = "funasr==1.4.16"

ENCODER_CONF = {
    "input_dim": 400,
    "input_affine_dim": 140,
    "fsmn_layers": 4,
    "linear_dim": 250,
    "proj_dim": 128,
    "lorder": 20,
    "rorder": 0,
    "lstride": 1,
    "rstride": 0,
    "output_affine_dim": 140,
    "output_dim": 248,
}
CACHE_SHAPE = (1, ENCODER_CONF["proj_dim"], ENCODER_CONF["lorder"] - 1, 1)

_CHECKPOINT_PREFIX = "encoder."


def _import_funasr_encoder():
    # FunASR's package initialization prints messages and changes warning filters and root logging.
    root_handlers, root_level = list(logging.root.handlers), logging.root.level
    try:
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            from funasr.models.fsmn_vad_streaming import encoder
    finally:
        logging.root.handlers[:] = root_handlers
        logging.root.setLevel(root_level)
    return encoder.FSMN, encoder.FSMNExport


def load_encoder(checkpoint: Path) -> torch.nn.Module:
    """Loads the encoder weights of the official FunASR ``model.pt``; every tensor must match the architecture.

    The returned FSMNExport maps ``speech`` [1, T, 400] and the four layer caches [1, 128, 19, 1] to the frame
    posteriors [1, T, 248] and the list of updated caches.
    """
    try:
        state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, RuntimeError, EOFError) as error:
        raise ValueError(f"Cannot read {checkpoint} as a PyTorch state dict: {error}") from error
    if not isinstance(state_dict, dict):
        raise ValueError(f"{checkpoint} does not hold a state dict")

    provide_packages([FUNASR_REQUIREMENT])
    FSMN, FSMNExport = _import_funasr_encoder()

    encoder = FSMN(**ENCODER_CONF)
    state_dict = {key.removeprefix(_CHECKPOINT_PREFIX): value for key, value in state_dict.items()}
    try:
        encoder.load_state_dict(state_dict, strict=True)
    except RuntimeError as error:
        raise ValueError(
            f"{checkpoint} does not match the FunASR FSMN-VAD encoder; wrapped or modified state dicts are not "
            f"supported: {error}"
        ) from error
    return FSMNExport(encoder.eval()).eval()

# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import numpy as np
import openvino as ov


def load_models_map(model_dir: Path) -> dict[str, tuple[str, ov.Tensor]]:
    """Read every exported IR in ``model_dir`` into the ModelsMap form the blob ctors accept.

    Key convention is the one samples/python/visual_language_chat/encrypted_model_vlm.py uses:
    ``openvino_<name>_model.xml`` -> ``<name>``. Pipelines ignore the keys they do not know.
    """
    models_map: dict[str, tuple[str, ov.Tensor]] = {}
    for xml_path in sorted(Path(model_dir).glob("*.xml")):
        weights_path = xml_path.with_suffix(".bin")
        if "tokenizer" in xml_path.name or not weights_path.exists():
            continue
        name = xml_path.stem.removeprefix("openvino_").removesuffix("_model")
        models_map[name] = (
            xml_path.read_text(encoding="utf-8"),
            ov.Tensor(np.fromfile(weights_path, dtype=np.uint8)),
        )
    return models_map

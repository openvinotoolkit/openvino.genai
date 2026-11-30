# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess  # nosec B404
import sys

import numpy as np
import pytest
from conftest import SAMPLES_CPP_DIR, SAMPLES_PY_DIR
from PIL import Image
from test_utils import run_sample


@pytest.mark.classification
@pytest.mark.samples
@pytest.mark.parametrize("convert_model", ["tiny-random-minicpm-ocr-jev"], indirect=True)
@pytest.mark.parametrize("generate_test_content", ["images/lines.png"], indirect=True)
def test_sample_minicpm_ocr_jev(convert_model, generate_test_content, tmp_path):
    # The rendered text image is wide and short unlike the original image
    rendered_image = tmp_path / "rendered.png"
    Image.fromarray(np.full((32, 96, 3), 255, dtype=np.uint8)).save(rendered_image)
    args = [convert_model, "Classify the input.", generate_test_content, rendered_image]

    py_script = SAMPLES_PY_DIR / "classification/minicpm_ocr_jev.py"
    py_result = run_sample([sys.executable, py_script, *args])

    cpp_sample = SAMPLES_CPP_DIR / "minicpm_ocr_jev"
    # DIAG (temporary, do not merge): the runs with diagnostics are logged by run_sample and not asserted.
    # The asserted run below reports a crash of the sample.
    for extra_env in ({}, {"CLS_DIAG_IMAGE_3D": "1"}):
        try:
            run_sample([cpp_sample, *args], env={**os.environ, "CLS_DIAG": "1", **extra_env})
        except subprocess.CalledProcessError:
            pass
    cpp_result = run_sample([cpp_sample, *args])

    assert py_result.stdout.startswith("OCR consistency probability: "), "The sample must print the probability"
    assert py_result.stdout == cpp_result.stdout, "Python and C++ results should match"

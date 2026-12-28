# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from argparse import Namespace

import pytest
from PIL import Image
from whowhatbench.wwb import load_prompts


def load_csv(tmp_path, text):
    dataset = tmp_path / "prompts.csv"
    dataset.write_text(text, encoding="utf-8")
    return load_prompts(Namespace(dataset=str(dataset), model_type="visual-text"))


@pytest.mark.parametrize("prompt", ["None", "NA", "null", "nan", ""])
def test_csv_prompt_is_kept_as_text(tmp_path, prompt):
    data = load_csv(tmp_path, f"prompts,images\n{prompt},\n")

    assert data["prompts"] == [prompt]


@pytest.mark.parametrize("cell", ["", "None", "NA", "#NA", "null"])
def test_csv_empty_media_cell_means_no_media(tmp_path, cell):
    Image.new("RGB", (2, 2)).save(tmp_path / "image.png")

    data = load_csv(tmp_path, f"prompts,images,videos\nfirst,image.png,video.mp4\nsecond,{cell},{cell}\n")

    assert data["images"][0].size == (2, 2)
    assert data["images"][1] is None
    assert data["videos"] == [str(tmp_path / "video.mp4"), None]


def test_csv_without_prompts_column_raises(tmp_path):
    with pytest.raises(ValueError, match="must contain a 'prompts' column"):
        load_csv(tmp_path, "question\nWhat is OpenVINO?\n")

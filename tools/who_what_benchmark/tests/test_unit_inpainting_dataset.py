# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import json
import sys
from types import SimpleNamespace

import datasets
import numpy as np
import pytest
from PIL import Image
from whowhatbench import wwb
from whowhatbench.utils import load_inpainting_dataset


def _make_sample_files(root):
    img_dir = root / "images"
    mask_dir = root / "masks"
    img_dir.mkdir(exist_ok=True)
    mask_dir.mkdir(exist_ok=True)

    img = Image.new("RGB", (8, 8), color=(12, 34, 56))
    mask = Image.new("L", (8, 8), color=0)
    mask.paste(255, (2, 2, 6, 6))

    img_path = img_dir / "sample.png"
    mask_path = mask_dir / "mask.png"
    img.save(img_path)
    mask.save(mask_path)
    return img, mask, img_path, mask_path


def _args(dataset, split=None, dataset_field=None, num_samples=None):
    return SimpleNamespace(dataset=dataset, split=split, dataset_field=dataset_field, num_samples=num_samples)


@pytest.mark.parametrize(
    ("header", "dataset_field"),
    [
        ("prompts,images,masks", None),
        ("caption_col,images,masks", "caption_col"),
        ("caption_col,src_img,inpaint_mask", "caption_col, src_img, inpaint_mask"),
    ],
    ids=["default-fields", "custom-prompt-field", "custom-three-fields"],
)
def test_load_inpainting_csv(tmp_path, header, dataset_field):
    img, _, _, _ = _make_sample_files(tmp_path)
    csv_path = tmp_path / "data.csv"
    csv_path.write_text(
        f"{header}\nreplace sky,images/sample.png,masks/mask.png\nadd hat,images/sample.png,masks/mask.png\n",
        encoding="utf-8",
    )

    loaded = load_inpainting_dataset(_args(str(csv_path), dataset_field=dataset_field, num_samples=1))

    assert loaded["prompts"] == ["replace sky"]
    assert len(loaded["images"]) == 1
    assert len(loaded["masks"]) == 1
    assert loaded["images"][0].mode == "RGB"
    assert loaded["images"][0].tobytes() == img.tobytes()
    assert loaded["masks"][0].mode == "RGB"
    assert loaded["masks"][0].size == (8, 8)
    assert loaded["masks"][0].getpixel((0, 0)) == (0, 0, 0)
    assert loaded["masks"][0].getpixel((4, 4)) == (255, 255, 255)


@pytest.mark.parametrize("ext", [".json", ".jsonl"])
def test_load_inpainting_json_and_jsonl_relative_paths(tmp_path, ext):
    img, _, _, _ = _make_sample_files(tmp_path)
    records = [{"prompt": "paint a dog", "image": "images/sample.png", "mask": "masks/mask.png"}]
    manifest = tmp_path / f"data{ext}"
    if ext == ".json":
        manifest.write_text(json.dumps(records), encoding="utf-8")
    else:
        manifest.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    loaded = load_inpainting_dataset(_args(str(manifest)))

    assert loaded["prompts"] == ["paint a dog"]
    assert loaded["images"][0].tobytes() == img.tobytes()
    assert loaded["masks"][0].getpixel((4, 4)) == (255, 255, 255)


def test_load_inpainting_hf_hub_dataset(monkeypatch):
    rgba_img = Image.new("RGBA", (8, 8), color=(90, 20, 10, 255))
    gray_mask = Image.new("L", (8, 8), color=255)
    hf_ds = datasets.Dataset.from_dict(
        {"inpaint_caption": ["edit background"], "coco_image": [rgba_img], "mask": [gray_mask]}
    )
    calls = []

    def fake_load_dataset(**kwargs):
        calls.append(kwargs)
        return hf_ds

    monkeypatch.setattr(datasets, "load_dataset", fake_load_dataset)
    loaded = load_inpainting_dataset(_args("org/inpaint-ds,subset", split="test"))

    assert calls == [{"path": "org/inpaint-ds", "name": "subset", "split": "test"}]
    assert loaded["prompts"] == ["edit background"]
    assert loaded["images"][0].mode == "RGB"
    assert loaded["masks"][0].mode == "RGB"
    assert np.array(loaded["images"][0])[None].shape == (1, 8, 8, 3)
    assert np.array(loaded["masks"][0])[None].shape == (1, 8, 8, 3)


@pytest.mark.parametrize(
    ("csv_content", "dataset_field", "exc_type", "match"),
    [
        ("images,masks\na.png,b.png\n", None, ValueError, "prompt column"),
        ("prompts,images,masks\nhi,a.png,b.png\n", "missing_col", ValueError, "missing_col"),
        ("prompts,images,masks\nhi,a.png,b.png\n", "prompts,images", ValueError, "1 field .* or 3 comma-separated"),
        ("prompts,images,masks\nhi,a.png,b.png\n", "prompts,images,no_mask", ValueError, "no_mask"),
        ("prompts,masks\nhi,b.png\n", None, ValueError, "image column"),
        ("prompts,images\nhi,a.png\n", None, ValueError, "mask column"),
        ("prompts,images,masks\nhi,missing.png,masks/mask.png\n", None, FileNotFoundError, "missing.png"),
        ("prompts,images,masks\n,images/sample.png,masks/mask.png\n", None, ValueError, "non-empty string"),
        ("prompts,images,masks\nhi,,masks/mask.png\n", None, ValueError, "non-empty path"),
    ],
    ids=[
        "missing-prompt-col",
        "bad-dataset-field",
        "bad-dataset-field-arity",
        "bad-three-field-missing",
        "missing-image-col",
        "missing-mask-col",
        "missing-media-file",
        "empty-prompt",
        "empty-image-path",
    ],
)
def test_load_inpainting_validation_errors(tmp_path, csv_content, dataset_field, exc_type, match):
    _make_sample_files(tmp_path)
    csv_path = tmp_path / "invalid.csv"
    csv_path.write_text(csv_content, encoding="utf-8")

    with pytest.raises(exc_type, match=match):
        load_inpainting_dataset(_args(str(csv_path), dataset_field=dataset_field))


def test_load_inpainting_missing_local_file_and_none(tmp_path):
    assert load_inpainting_dataset(_args(None)) is None
    with pytest.raises(FileNotFoundError, match="Local dataset file not found"):
        load_inpainting_dataset(_args(str(tmp_path / "does_not_exist.csv")))


def test_wwb_inpainting_dispatch_passes_dataset_to_evaluator(monkeypatch, tmp_path):
    img, _, _, _ = _make_sample_files(tmp_path)
    csv_path = tmp_path / "inpaint.csv"
    csv_path.write_text("desc,src,msk\nfill chair,images/sample.png,masks/mask.png\n", encoding="utf-8")

    received = []

    def fake_model(prompt, image, mask_image, **_kwargs):
        received.append((prompt, image, mask_image))
        return SimpleNamespace(images=[Image.new("RGB", (8, 8))])

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "wwb",
            "--model-type",
            "image-inpainting",
            "--dataset",
            str(csv_path),
            "--dataset-field",
            "desc,src,msk",
            "--gt-data",
            str(tmp_path / "gt.csv"),
        ],
    )
    monkeypatch.setattr("whowhatbench.inpaint_evaluator.ImageSimilarity", lambda _model_id: None)

    args = wwb.parse_args()
    wwb.check_args(args)
    evaluator = wwb.create_evaluator(fake_model, args)

    assert len(received) == 1
    assert received[0][0] == "fill chair"
    assert received[0][1].tobytes() == img.tobytes()
    assert received[0][2].getpixel((4, 4)) == (255, 255, 255)
    assert evaluator.gt_data["prompts"].tolist() == ["fill chair"]

# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from whowhatbench import wwb
from whowhatbench.image2video_evaluator import Image2VideoEvaluator


def _make_dummy_image(path, color=(12, 34, 56)):
    img = Image.new("RGB", (8, 8), color=color)
    img.save(path)


def _make_args(dataset, image_dir=None, **kwargs):
    return SimpleNamespace(
        model_type="image-to-video", dataset=dataset, dataset_field="text", split=None, image_dir=image_dir, **kwargs
    )


def test_create_evaluator_image2video_forwards_csv_dataset(monkeypatch, tmp_path):
    _make_dummy_image(tmp_path / "0.png")
    csv_path = tmp_path / "i2v.csv"
    pd.DataFrame({"prompt": ["a cat walking"], "image": ["0.png"]}).to_csv(csv_path, index=False)

    captured = {}

    class DummyEvaluator:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setitem(wwb.EVALUATOR_REGISTRY, "image-to-video", DummyEvaluator)

    args = _make_args(
        str(csv_path),
        gt_data=str(tmp_path / "gt.csv"),
        num_samples=1,
        num_inference_steps=2,
        video_frames_num=5,
        genai=False,
        seed=42,
        empty_adapters=False,
        decode_timestep=None,
        decode_noise_scale=None,
    )
    wwb.create_evaluator(base_model="dummy_model", args=args)

    assert captured["test_data"] == {"prompt": ["a cat walking"], "images": [str(tmp_path / "0.png")]}


def test_load_prompts_image2video_jsonl(tmp_path):
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    _make_dummy_image(img_dir / "a.png")
    _make_dummy_image(img_dir / "b.png")
    jsonl_path = tmp_path / "i2v.jsonl"
    samples = [
        {"prompt": "p1", "image": "a.png", "width": 512, "height": 320, "guidance_scale": 3},
        {"prompt": "p2", "image": "b.png", "width": 704, "height": 480, "guidance_scale": 4.5},
    ]
    jsonl_path.write_text("\n".join(json.dumps(sample) for sample in samples))

    prompts = wwb.load_prompts_image2video(_make_args(str(jsonl_path), image_dir=str(img_dir)))

    assert prompts == {
        "prompt": ["p1", "p2"],
        "images": [str(img_dir / "a.png"), str(img_dir / "b.png")],
        "width": [512, 704],
        "height": [320, 480],
        "guidance_scale": [3.0, 4.5],
    }


@pytest.mark.parametrize(
    "columns, message",
    [
        ({"prompt": ["p1"]}, "must set 'prompt' and 'image'"),
        ({"prompt": ["p1"], "image": [""]}, "must set 'prompt' and 'image'"),
        ({"prompt": ["p1"], "image": ["missing.png"]}, "not found"),
        ({"prompt": ["p1", "p2"], "image": ["0.png", "0.png"], "width": [512, ""]}, "every sample or in none"),
    ],
)
def test_load_prompts_image2video_rejects_invalid_csv(tmp_path, columns, message):
    _make_dummy_image(tmp_path / "0.png")
    csv_path = tmp_path / "i2v.csv"
    pd.DataFrame(columns).to_csv(csv_path, index=False)

    with pytest.raises(ValueError, match=message):
        wwb.load_prompts_image2video(_make_args(str(csv_path)))


def test_load_prompts_image2video_hf_dataset(monkeypatch):
    class DummyHFDataset:
        def __init__(self):
            self.column_names = ["text", "negative_prompt", "width", "image", "unused"]
            self._cols = {
                "text": ["p1", "p2"],
                "negative_prompt": ["neg1", "neg2"],
                "width": [512, 704],
                "image": ["a.png", "b.png"],
                "unused": [0, 1],
            }

        def __getitem__(self, key):
            return self._cols[key]

    monkeypatch.setattr(wwb, "load_dataset", lambda path, name, split: DummyHFDataset())

    prompts = wwb.load_prompts_image2video(_make_args("dummy/hf_i2v_dataset"))

    assert prompts == {
        "prompt": ["p1", "p2"],
        "images": ["a.png", "b.png"],
        "negative_prompt": ["neg1", "neg2"],
        "width": [512, 704],
    }


def test_image2video_evaluator_uses_dataset_images_and_settings(monkeypatch, tmp_path):
    monkeypatch.setattr("whowhatbench.text2video_evaluator.VideoSimilarity", lambda: None)
    monkeypatch.setattr("whowhatbench.image2video_evaluator.export_to_video", lambda frames, video_path, fps: None)

    _make_dummy_image(tmp_path / "red.png", color=(200, 10, 20))
    _make_dummy_image(tmp_path / "green.png", color=(10, 200, 20))
    csv_path = tmp_path / "i2v.csv"
    pd.DataFrame(
        {"prompt": ["first", "second"], "image": ["red.png", "green.png"], "width": [320, 320], "height": [240, 240]}
    ).to_csv(csv_path, index=False)

    calls = []

    def fake_gen_video_fn(model, prompt, image, **kwargs):
        calls.append((prompt, np.array(image)[0, 0].tolist(), kwargs["width"], kwargs["height"]))
        return [image]

    evaluator = Image2VideoEvaluator(
        base_model=object(),
        gt_data=str(tmp_path / "gt.csv"),
        test_data=wwb.load_prompts_image2video(_make_args(str(csv_path))),
        gen_video_fn=fake_gen_video_fn,
    )

    assert evaluator.gt_data["prompt"].tolist() == ["first", "second"]
    assert calls == [("first", [200, 10, 20], 320, 240), ("second", [10, 200, 20], 320, 240)]

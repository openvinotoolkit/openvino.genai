# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import pandas as pd
import pytest

from whowhatbench.text2video_evaluator import Text2VideoEvaluator

# Same string as whowhatbench/prompts/text_to_video_prompts.json and image-to-video.
_DEFAULT_NEGATIVE_PROMPT = "worst quality, inconsistent motion, blurry, jittery, distorted"


class _Generator:
    def __init__(self, device=None):
        self.device = device

    def manual_seed(self, seed):
        return self


def _evaluator(test_data, num_samples=None, resolution=None):
    # Skip __init__: it builds VideoSimilarity, which downloads a model.
    evaluator = Text2VideoEvaluator.__new__(Text2VideoEvaluator)
    evaluator.test_data = test_data
    evaluator.num_samples = num_samples
    evaluator.num_inference_steps = 2
    evaluator.num_frames = 9
    evaluator.frame_rate = 8
    evaluator.seed = 1
    evaluator.is_genai = False
    evaluator.empty_adapters = False
    evaluator.resolution = resolution
    evaluator.decode_timestep = None
    evaluator.decode_noise_scale = None
    return evaluator


def _generate(evaluator, tmp_path, monkeypatch):
    calls = []

    def gen_video_fn(model, **kwargs):
        calls.append(kwargs)
        return ["frame"]

    monkeypatch.setattr("whowhatbench.text2video_evaluator.torch.Generator", _Generator)
    monkeypatch.setattr("whowhatbench.text2video_evaluator.set_seed", lambda seed: None)
    monkeypatch.setattr("whowhatbench.text2video_evaluator.export_to_video", lambda *args, **kwargs: None)
    frame = evaluator._generate_data(object(), gen_video_fn, str(tmp_path))
    return calls, frame


def test_prompt_list_uses_generation_defaults(tmp_path, monkeypatch):
    calls, frame = _generate(_evaluator(["a cat stretches"]), tmp_path, monkeypatch)

    assert len(calls) == 1
    assert calls[0]["prompt"] == "a cat stretches"
    assert calls[0]["negative_prompt"] == _DEFAULT_NEGATIVE_PROMPT
    assert calls[0]["width"] == Text2VideoEvaluator.DEF_WIDTH
    assert calls[0]["height"] == Text2VideoEvaluator.DEF_HEIGHT
    assert calls[0]["guidance_scale"] == Text2VideoEvaluator.DEF_GUIDANCE_SCALE
    assert calls[0]["guidance_rescale"] == Text2VideoEvaluator.DEF_GUIDANCE_RESCALE
    assert calls[0]["num_inference_steps"] == 2
    assert calls[0]["num_frames"] == 9
    assert frame["prompt"].tolist() == ["a cat stretches"]
    assert frame["width"].tolist() == [Text2VideoEvaluator.DEF_WIDTH]


def test_prompts_column_from_dataset_loader(tmp_path, monkeypatch):
    # load_prompts() returns "prompts" (plural), which --dataset passes through.
    calls, _ = _generate(_evaluator({"prompts": ["first", "second"], "images": [None, None]}), tmp_path, monkeypatch)

    assert [call["prompt"] for call in calls] == ["first", "second"]
    assert calls[0]["width"] == Text2VideoEvaluator.DEF_WIDTH


def test_reordered_columns_keep_their_names(tmp_path, monkeypatch):
    calls, _ = _generate(
        _evaluator(
            {
                "width": [256],
                "height": [128],
                "prompt": ["city"],
                "negative_prompt": ["blurry"],
                "guidance_scale": [5],
            }
        ),
        tmp_path,
        monkeypatch,
    )

    assert calls[0]["prompt"] == "city"
    assert calls[0]["negative_prompt"] == "blurry"
    assert calls[0]["width"] == 256
    assert calls[0]["height"] == 128
    assert calls[0]["guidance_scale"] == 5


def test_list_of_records_keeps_explicit_settings(tmp_path, monkeypatch):
    calls, _ = _generate(
        _evaluator(
            [
                {
                    "prompt": "city",
                    "negative_prompt": "blurry",
                    "width": 256,
                    "height": 128,
                    "guidance_scale": 5,
                }
            ]
        ),
        tmp_path,
        monkeypatch,
    )

    assert calls[0]["prompt"] == "city"
    assert calls[0]["width"] == 256
    assert calls[0]["guidance_scale"] == 5


def test_prompt_only_csv(tmp_path, monkeypatch):
    csv_path = tmp_path / "prompts.csv"
    csv_path.write_text("prompts\na cat\n", encoding="utf-8")
    calls, _ = _generate(_evaluator(str(csv_path)), tmp_path / "out", monkeypatch)

    assert calls[0]["prompt"] == "a cat"
    assert calls[0]["negative_prompt"] == _DEFAULT_NEGATIVE_PROMPT


def test_num_samples_limits_rows(tmp_path, monkeypatch):
    calls, _ = _generate(_evaluator(["one", "two", "three"], num_samples=2), tmp_path, monkeypatch)

    assert [call["prompt"] for call in calls] == ["one", "two"]


def test_missing_prompt_column_raises(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="prompt"):
        _generate(_evaluator({"images": [None]}), tmp_path, monkeypatch)


def test_builtin_prompts_keep_recorded_width(tmp_path, monkeypatch):
    calls, frame = _generate(_evaluator(None), tmp_path, monkeypatch)

    assert calls[0]["width"] == 256
    assert calls[0]["height"] == 128
    assert calls[0]["negative_prompt"] == _DEFAULT_NEGATIVE_PROMPT
    assert frame["prompt"].tolist() == [call["prompt"] for call in calls]
    assert len(calls) == 10


@pytest.mark.parametrize(
    "test_data, prompt, negative_prompt, guidance_scale",
    [
        (["a cat stretches"], "a cat stretches", _DEFAULT_NEGATIVE_PROMPT, Text2VideoEvaluator.DEF_GUIDANCE_SCALE),
        (
            {"prompts": ["from dataset"]},
            "from dataset",
            _DEFAULT_NEGATIVE_PROMPT,
            Text2VideoEvaluator.DEF_GUIDANCE_SCALE,
        ),
        (
            {
                "width": [111],
                "height": [222],
                "prompt": ["reordered"],
                "negative_prompt": ["blurry"],
                "guidance_scale": [5],
            },
            "reordered",
            "blurry",
            5,
        ),
    ],
)
def test_resolution_overrides_row_size(test_data, prompt, negative_prompt, guidance_scale, tmp_path, monkeypatch):
    # resolution is (height, width), and it replaces both missing and explicit per-row sizes
    calls, frame = _generate(_evaluator(test_data, resolution=(64, 96)), tmp_path, monkeypatch)

    assert calls[0]["prompt"] == prompt
    assert calls[0]["negative_prompt"] == negative_prompt
    assert calls[0]["guidance_scale"] == guidance_scale
    assert calls[0]["width"] == 96
    assert calls[0]["height"] == 64
    assert frame["width"].tolist() == [96] * len(calls)
    assert frame["height"].tolist() == [64] * len(calls)


def test_partial_row_does_not_reuse_width_as_negative_prompt(tmp_path, monkeypatch):
    table = pd.DataFrame({"prompt": ["city"], "width": [256]})
    calls, _ = _generate(_evaluator(table.to_dict(orient="list")), tmp_path, monkeypatch)

    assert calls[0]["prompt"] == "city"
    assert calls[0]["width"] == 256
    assert calls[0]["negative_prompt"] == _DEFAULT_NEGATIVE_PROMPT

import inspect
import os
from typing import Any, Union

import json
import pandas as pd
from tqdm import tqdm
from transformers import set_seed
from diffusers.utils import export_to_video
import torch
import openvino_genai

from .registry import register_evaluator, BaseEvaluator

from .whowhat_metrics import VideoSimilarity


# Generation options that change the result unless they hold their neutral value: a pipeline that does not accept such
# an option can only drop the neutral value, any other value is an error. Options outside this table (e.g.
# ``frame_rate``, which Wan only needs to save the video) are dropped whatever their value.
_NEUTRAL_VALUE_CHECKS = {
    "guidance_rescale": lambda value: value is None or pd.isna(value) or value == 0,
    "decode_timestep": lambda value: value is None or pd.isna(value),
    "decode_noise_scale": lambda value: value is None or pd.isna(value),
}


def _drop_unsupported_kwargs(pipeline, kwargs: dict, params) -> dict:
    supported = {}
    for name, value in kwargs.items():
        if name in params:
            supported[name] = value
        elif name in _NEUTRAL_VALUE_CHECKS and not _NEUTRAL_VALUE_CHECKS[name](value):
            raise ValueError(f"{type(pipeline).__name__} does not support {name}={value}")
    return supported


def filter_supported_call_kwargs(pipeline, kwargs: dict) -> dict:
    """Keep only the generation kwargs accepted by the pipeline ``__call__``.

    Video pipelines expose different generation parameters (e.g. LTX-Video accepts
    ``frame_rate``/``guidance_rescale`` while Wan does not). Unsupported optional
    parameters are dropped so the same evaluator can drive any diffusers/Optimum
    video pipeline, unless they hold a value that would change the generation (e.g.
    ``guidance_rescale=0.7`` for Wan): then a ``ValueError`` names the option.
    Pipelines accepting ``**kwargs`` receive everything unchanged.
    """
    # Optimum-Intel pipelines wrap ``__call__(*args, **kwargs)`` and forward the call to the
    # underlying diffusers pipeline exposed as ``auto_model_class``; inspect that signature too.
    candidates = [pipeline.__call__]
    auto_model_class = getattr(pipeline, "auto_model_class", None)
    if auto_model_class is not None and callable(getattr(auto_model_class, "__call__", None)):
        candidates.append(auto_model_class.__call__)

    for call in candidates:
        try:
            params = inspect.signature(call).parameters
        except (TypeError, ValueError):
            return kwargs
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            continue
        return _drop_unsupported_kwargs(pipeline, kwargs, params)
    return kwargs


@register_evaluator("text-to-video")
class Text2VideoEvaluator(BaseEvaluator):
    DEF_NUM_FRAMES = 33
    DEF_NUM_INF_STEPS = 25
    DEF_FRAME_RATE = 25
    DEF_WIDTH = 704
    DEF_HEIGHT = 480
    DEF_GUIDANCE_SCALE = 3
    DEF_GUIDANCE_RESCALE = 0
    DEF_DECODE_TIMESTEP = None
    DEF_DECODE_NOISE_SCALE = None

    @staticmethod
    def _get_optional_data_value(row, key, default):
        value = row.get(key, default)
        return default if pd.isna(value) else value

    def __init__(
        self,
        base_model: Any = None,
        gt_data: str = None,
        test_data: Union[str, list] = None,
        metrics="similarity",
        num_inference_steps=25,
        num_frames=33,
        crop_prompts=True,
        num_samples=None,
        gen_video_fn=None,
        seed=42,
        is_genai=False,
        empty_adapters=False,
        decode_timestep=DEF_DECODE_TIMESTEP,
        decode_noise_scale=DEF_DECODE_NOISE_SCALE,
    ) -> None:
        assert base_model is not None or gt_data is not None, (
            "Video generation pipeline for evaluation or ground truth data must be defined"
        )

        self.test_data = test_data
        self.metrics = metrics
        self.crop_prompt = crop_prompts
        self.num_samples = num_samples
        self.num_inference_steps = num_inference_steps or self.DEF_NUM_INF_STEPS
        self.seed = seed
        self.similarity = VideoSimilarity()
        self.last_cmp = None
        self.gt_dir = os.path.dirname(gt_data or "")
        self.generation_fn = gen_video_fn
        self.is_genai = is_genai
        self.empty_adapters = empty_adapters
        self.num_frames = num_frames or self.DEF_NUM_FRAMES
        self.frame_rate = self.DEF_FRAME_RATE
        self.decode_timestep = decode_timestep
        self.decode_noise_scale = decode_noise_scale

        if base_model:
            self.gt_data = self._generate_data(base_model, gen_video_fn, os.path.join(self.gt_dir, "reference"))
        else:
            self.gt_data = pd.read_csv(gt_data, keep_default_na=False)

    def get_generation_fn(self):
        return self.generation_fn

    def score(self, model_or_data, gen_video_fn=None, output_dir=None, **kwargs):
        if output_dir is None:
            video_folder = os.path.join(self.gt_dir, "target")
        else:
            video_folder = os.path.join(output_dir, "target")

        if isinstance(model_or_data, str) and os.path.exists(model_or_data):
            predictions = pd.read_csv(model_or_data, keep_default_na=False)
        else:
            predictions = self._generate_data(model_or_data, gen_video_fn, video_folder)
        self.predictions = predictions

        all_metrics_per_prompt = {}
        all_metrics = {}

        if self.similarity:
            metric_dict, metric_per_frame = self.similarity.evaluate(self.gt_data, predictions)
            all_metrics.update(metric_dict)
            all_metrics_per_prompt.update(metric_per_frame)

        n = min(len(self.gt_data), len(predictions))
        self.last_cmp = all_metrics_per_prompt
        self.last_cmp["prompts"] = predictions["prompt"].values[:n]
        self.last_cmp["source_model"] = self.gt_data["videos"].values[:n]
        self.last_cmp["optimized_model"] = predictions["videos"].values[:n]
        self.last_cmp = pd.DataFrame(self.last_cmp)

        return pd.DataFrame(all_metrics_per_prompt), pd.DataFrame([all_metrics])

    def worst_examples(self, top_k: int = 5, metric="similarity"):
        assert self.last_cmp is not None

        res = self.last_cmp.nsmallest(top_k, metric)
        formatted_res = []
        for _, row in res.iterrows():
            formatted_res.append("\n".join(f"{col:<40} {val}" for col, val in row.items()))

        return formatted_res

    def collect_default_data(self):
        from importlib.resources import files

        data_path = files("whowhatbench.prompts").joinpath("text_to_video_prompts.json")
        with open(data_path, encoding="utf-8") as input_file:
            data = json.load(input_file)

        return data

    def _generate_data(self, model, gen_video_fn=None, videos_dir="reference"):
        def default_gen_video_fn(
            model,
            prompt,
            negative_prompt,
            num_inference_steps,
            width=self.DEF_WIDTH,
            height=self.DEF_HEIGHT,
            num_frames=self.DEF_NUM_FRAMES,
            frame_rate=self.DEF_FRAME_RATE,
            guidance_scale=self.DEF_GUIDANCE_SCALE,
            guidance_rescale=self.DEF_GUIDANCE_RESCALE,
            decode_timestep=None,
            decode_noise_scale=None,
            generator=None,
            empty_adapters=False,
        ):
            kwargs = {
                "prompt": prompt,
                "num_inference_steps": num_inference_steps,
                "width": width,
                "height": height,
                "num_frames": num_frames,
                "frame_rate": frame_rate,
                "guidance_scale": guidance_scale,
                "guidance_rescale": guidance_rescale,
                "generator": generator,
                "max_sequence_length": 256,
            }
            if guidance_scale > 1:
                kwargs["negative_prompt"] = negative_prompt
            if decode_timestep is not None:
                kwargs["decode_timestep"] = decode_timestep
            if decode_noise_scale is not None:
                kwargs["decode_noise_scale"] = decode_noise_scale
            kwargs = filter_supported_call_kwargs(model, kwargs)
            with torch.no_grad():
                output = model(**kwargs)
            return output.frames[0]

        generation_fn = gen_video_fn or default_gen_video_fn

        data_keys = ["prompt", "negative_prompt", "width", "height", "guidance_scale"]
        if self.test_data:
            if isinstance(self.test_data, str):
                data = pd.read_csv(self.test_data)
            else:
                if isinstance(self.test_data, dict):
                    assert "prompt" in self.test_data
                    data = dict(self.test_data)
                else:
                    data = {"prompt": list(self.test_data)}
                data = pd.DataFrame.from_dict(data)
        else:
            data = pd.DataFrame.from_dict(self.collect_default_data())

        optional_data_defaults = {
            "negative_prompt": "",
            "width": self.DEF_WIDTH,
            "height": self.DEF_HEIGHT,
            "guidance_scale": self.DEF_GUIDANCE_SCALE,
        }
        for key, default_value in optional_data_defaults.items():
            if key not in data:
                data[key] = default_value

        if self.num_samples is not None:
            data = data.iloc[: self.num_samples]

        res_data = {key: data[key].tolist() for key in data_keys}
        decode_timesteps = []
        decode_noise_scales = []
        videos = []

        rng = torch.Generator(device="cpu")

        if not os.path.exists(videos_dir):
            os.makedirs(videos_dir)

        for i, (_, row) in tqdm(enumerate(data.iterrows()), total=len(data), desc="Evaluate pipeline"):
            set_seed(self.seed)
            rng = rng.manual_seed(self.seed)
            decode_timestep = self._get_optional_data_value(row, "decode_timestep", self.decode_timestep)
            decode_noise_scale = self._get_optional_data_value(row, "decode_noise_scale", self.decode_noise_scale)
            decode_kwargs = {}
            if decode_timestep is not None:
                decode_kwargs["decode_timestep"] = decode_timestep
            if decode_noise_scale is not None:
                decode_kwargs["decode_noise_scale"] = decode_noise_scale
            frames = generation_fn(
                model,
                prompt=row["prompt"],
                negative_prompt=row["negative_prompt"],
                num_inference_steps=self.num_inference_steps,
                width=row["width"],
                height=row["height"],
                num_frames=self.num_frames,
                frame_rate=self.frame_rate,
                guidance_scale=row["guidance_scale"],
                guidance_rescale=row.get("guidance_rescale", self.DEF_GUIDANCE_RESCALE),
                generator=openvino_genai.TorchGenerator(self.seed) if self.is_genai else rng,
                empty_adapters=self.empty_adapters,
                **decode_kwargs,
            )
            decode_timesteps.append(decode_timestep)
            decode_noise_scales.append(decode_noise_scale)
            video_path = os.path.join(videos_dir, f"video_{i}.mp4")
            export_to_video(frames, video_path, self.frame_rate)
            videos.append(video_path)

        if any(value is not None for value in decode_timesteps):
            res_data["decode_timestep"] = decode_timesteps
        if any(value is not None for value in decode_noise_scales):
            res_data["decode_noise_scale"] = decode_noise_scales
        res_data["videos"] = videos
        df = pd.DataFrame(res_data)

        return df

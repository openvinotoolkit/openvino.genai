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


def ltx2_distilled_kwargs():
    """Pipeline arguments of the distilled LTX-2.x transformer (e.g. Lightricks/LTX-2.5-Diffusers), as on the model
    card: the fixed sigma schedule it was distilled for and no CFG, STG or modality guidance. A guidance scale left
    out would fall back to LTX2Pipeline's defaults, which are tuned for the full (non-distilled) transformer."""
    try:
        from diffusers.pipelines.ltx2.utils import DISTILLED_SIGMA_VALUES
    except ImportError as exc:
        raise ImportError(f"The distilled LTX-2 recipe needs diffusers with LTX-2 support: {exc}") from exc
    return {
        "sigmas": list(DISTILLED_SIGMA_VALUES),
        "guidance_scale": 1.0,
        "audio_guidance_scale": 1.0,
        "stg_scale": 0.0,
        "audio_stg_scale": 0.0,
        "modality_scale": 1.0,
        "audio_modality_scale": 1.0,
    }


def ltx2_distilled_gen_video_fn(model, prompt, width, height, num_frames, frame_rate, generator=None, **_ignored):
    """Generation function for a distilled LTX-2.x transformer with Diffusers or Optimum Intel.

    The recipe fixes the schedule and the guidance, so the evaluator's negative_prompt, num_inference_steps,
    guidance_scale and guidance_rescale are ignored. max_sequence_length is left at the pipeline default too.
    """
    with torch.no_grad():
        output = model(
            prompt=prompt,
            width=int(width),
            height=int(height),
            num_frames=int(num_frames),
            frame_rate=float(frame_rate),
            generator=generator,
            **ltx2_distilled_kwargs(),
        )
    return output.frames[0]


def _is_missing(value):
    # A prompt string is never missing. pd.isna on a list or dict returns an array, which is not a cell.
    if isinstance(value, (str, bytes, list, tuple, dict)):
        return False
    return bool(pd.isna(value))


def _cell(row, key):
    if key not in row.index:
        return None
    value = row[key]
    if _is_missing(value):
        return None
    return value


def _text2video_table(test_data):
    """Build a prompt table from a CSV path, a column dict, or a list of prompts or records.

    ``load_prompts()`` uses the column name ``prompts``. Image-to-video already reads columns by
    name; this does the same so a prompt-only table does not index off the end of the row.
    """
    if isinstance(test_data, str):
        table = pd.read_csv(test_data)
    elif isinstance(test_data, dict):
        table = pd.DataFrame.from_dict(dict(test_data))
    elif isinstance(test_data, list):
        if test_data and isinstance(test_data[0], dict):
            table = pd.DataFrame(test_data)
        else:
            table = pd.DataFrame({"prompt": list(test_data)})
    else:
        raise TypeError(
            "text-to-video test_data must be a CSV path, a column dict, or a list of prompts, "
            f"got {type(test_data).__name__}"
        )
    if "prompt" not in table.columns and "prompts" in table.columns:
        table = table.rename(columns={"prompts": "prompt"})
    if "prompt" not in table.columns:
        raise ValueError(
            f"text-to-video test_data must include a 'prompt' or 'prompts' column, got columns: {list(table.columns)}"
        )
    return table


@register_evaluator("text-to-video")
class Text2VideoEvaluator(BaseEvaluator):
    DEF_NUM_FRAMES = 33
    DEF_NUM_INF_STEPS = 25
    DEF_FRAME_RATE = 25
    DEF_WIDTH = 704
    DEF_HEIGHT = 480
    DEF_GUIDANCE_SCALE = 3
    DEF_GUIDANCE_RESCALE = 0
    # Same default as whowhatbench/prompts/text_to_video_prompts.json.
    DEF_NEGATIVE_PROMPT = "worst quality, inconsistent motion, blurry, jittery, distorted"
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
        test_data: Union[str, list, dict] = None,
        metrics="similarity",
        num_inference_steps=25,
        num_frames=33,
        crop_prompts=True,
        num_samples=None,
        gen_video_fn=None,
        seed=42,
        is_genai=False,
        empty_adapters=False,
        resolution=None,
        decode_timestep=DEF_DECODE_TIMESTEP,
        decode_noise_scale=DEF_DECODE_NOISE_SCALE,
    ) -> None:
        """
        :param resolution: (height, width) of every generated video, in the same order as the image evaluators.
            By default each prompt's "width" and "height" columns are used, falling back to DEF_WIDTH x DEF_HEIGHT.
        """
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
        self.resolution = resolution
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
            kwargs = {"negative_prompt": negative_prompt} if guidance_scale > 1 else {}
            if decode_timestep is not None:
                kwargs["decode_timestep"] = decode_timestep
            if decode_noise_scale is not None:
                kwargs["decode_noise_scale"] = decode_noise_scale
            with torch.no_grad():
                output = model(
                    prompt=prompt,
                    num_inference_steps=num_inference_steps,
                    width=width,
                    height=height,
                    num_frames=num_frames,
                    frame_rate=frame_rate,
                    guidance_scale=guidance_scale,
                    guidance_rescale=guidance_rescale,
                    generator=generator,
                    max_sequence_length=256,
                    **kwargs,
                )
            return output.frames[0]

        generation_fn = gen_video_fn or default_gen_video_fn

        if self.test_data:
            data = _text2video_table(self.test_data)
        else:
            # DataFrame.from_dict(list) is deprecated; the constructor reads records directly.
            data = pd.DataFrame(self.collect_default_data())
        if self.num_samples is not None:
            data = data.iloc[: self.num_samples]

        res_data = {key: [] for key in ("prompt", "negative_prompt", "width", "height", "guidance_scale")}
        decode_timesteps = []
        decode_noise_scales = []
        videos = []

        rng = torch.Generator(device="cpu")

        if not os.path.exists(videos_dir):
            os.makedirs(videos_dir)

        for i, (_, row) in tqdm(enumerate(data.iterrows()), total=len(data), desc="Evaluate pipeline"):
            set_seed(self.seed)
            rng = rng.manual_seed(self.seed)
            prompt = _cell(row, "prompt")
            if prompt is None:
                raise ValueError(f"text-to-video row {i} has no prompt")
            negative_prompt = _cell(row, "negative_prompt")
            if negative_prompt is None:
                negative_prompt = self.DEF_NEGATIVE_PROMPT
            width = _cell(row, "width")
            height = _cell(row, "height")
            guidance_scale = _cell(row, "guidance_scale")
            guidance_rescale = _cell(row, "guidance_rescale")
            width = self.DEF_WIDTH if width is None else int(width)
            height = self.DEF_HEIGHT if height is None else int(height)
            if self.resolution is not None:
                # one size for every video in place of the per-prompt one, also recorded in the output .csv
                height, width = self.resolution
                width = int(width)
                height = int(height)
            if guidance_scale is None:
                guidance_scale = self.DEF_GUIDANCE_SCALE
            if guidance_rescale is None:
                guidance_rescale = self.DEF_GUIDANCE_RESCALE
            decode_timestep = self._get_optional_data_value(row, "decode_timestep", self.decode_timestep)
            decode_noise_scale = self._get_optional_data_value(row, "decode_noise_scale", self.decode_noise_scale)
            decode_kwargs = {}
            if decode_timestep is not None:
                decode_kwargs["decode_timestep"] = decode_timestep
            if decode_noise_scale is not None:
                decode_kwargs["decode_noise_scale"] = decode_noise_scale
            frames = generation_fn(
                model,
                prompt=prompt,
                negative_prompt=negative_prompt,
                num_inference_steps=self.num_inference_steps,
                width=width,
                height=height,
                num_frames=self.num_frames,
                frame_rate=self.frame_rate,
                guidance_scale=guidance_scale,
                guidance_rescale=guidance_rescale,
                generator=openvino_genai.TorchGenerator(self.seed) if self.is_genai else rng,
                empty_adapters=self.empty_adapters,
                **decode_kwargs,
            )
            res_data["prompt"].append(prompt)
            res_data["negative_prompt"].append(negative_prompt)
            res_data["width"].append(width)
            res_data["height"].append(height)
            res_data["guidance_scale"].append(guidance_scale)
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

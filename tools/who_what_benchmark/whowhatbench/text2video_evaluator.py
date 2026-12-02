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


@register_evaluator("text-to-video")
class Text2VideoEvaluator(BaseEvaluator):
    DEF_NUM_FRAMES = 33
    DEF_NUM_INF_STEPS = 25
    DEF_FRAME_RATE = 25
    DEF_WIDTH = 704
    DEF_HEIGHT = 480
    DEF_GUIDANCE_SCALE = 3
    DEF_GUIDANCE_RESCALE = 0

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
        resolution=None,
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
        with open(data_path) as input_file:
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
            generator=None,
            empty_adapters=False,
        ):
            kwargs = {"negative_prompt": negative_prompt} if guidance_scale > 1 else {}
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

        inputs = data.values if self.num_samples is None else data.values[: self.num_samples]
        res_data = dict(zip(data_keys, map(list, zip(*inputs))))
        if self.resolution is not None:
            # one size for every video in place of the per-prompt one, also recorded in the output .csv
            height, width = self.resolution
            res_data["width"] = [int(width)] * len(inputs)
            res_data["height"] = [int(height)] * len(inputs)
        videos = []

        rng = torch.Generator(device="cpu")

        if not os.path.exists(videos_dir):
            os.makedirs(videos_dir)

        for i, input in tqdm(enumerate(inputs), total=len(inputs), desc="Evaluate pipeline"):
            set_seed(self.seed)
            rng = rng.manual_seed(self.seed)
            guidance_rescale = input[5] if len(input) > 5 else self.DEF_GUIDANCE_RESCALE
            frames = generation_fn(
                model,
                prompt=input[0],
                negative_prompt=input[1],
                num_inference_steps=self.num_inference_steps,
                width=res_data["width"][i],
                height=res_data["height"][i],
                num_frames=self.num_frames,
                frame_rate=self.frame_rate,
                guidance_scale=input[4],
                guidance_rescale=guidance_rescale,
                generator=openvino_genai.TorchGenerator(self.seed) if self.is_genai else rng,
                empty_adapters=self.empty_adapters,
            )
            video_path = os.path.join(videos_dir, f"video_{i}.mp4")
            export_to_video(frames, video_path, self.frame_rate)
            videos.append(video_path)

        res_data["videos"] = videos
        df = pd.DataFrame(res_data)

        return df

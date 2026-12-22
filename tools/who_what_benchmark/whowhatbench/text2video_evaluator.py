import os
import logging
from pathlib import Path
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

logger = logging.getLogger(__name__)

# The prompts of LTX-2.5 pipelines: the default prompts, at one size and frame count that the ViViT views of
# VideoSimilarity tile without overlap (1024x512 is 448x224 after resizing: 2 crops; 129 frames: 4 clips).
LTX2_5_PROMPTS_FILE = "text_to_video_ltx2_5_prompts.json"


def _transformer_config_value(model, key: str):
    """`key` of the transformer config of a Diffusers or Optimum Intel pipeline, or of the model directory of a
    GenAI pipeline (GenAIModelWrapper); None when it is not set."""
    config = getattr(getattr(model, "transformer", None), "config", None)
    if config is None and getattr(model, "model_dir", None) is not None:
        config_path = Path(model.model_dir) / "transformer" / "config.json"
        config = json.loads(config_path.read_text()) if config_path.is_file() else None
    if isinstance(config, dict):
        return config.get(key)
    return getattr(config, key, None)


def is_ltx2_5_pipeline(model) -> bool:
    """Whether `model` is an LTX-2.5 pipeline, from Diffusers, Optimum Intel or GenAI (GenAIModelWrapper).

    Diffusers tells LTX-2.5 checkpoints apart by their transformer config: `use_keyframes_abs_pos_embedding`
    ("LTX-2.5 and later"), which LTX-Video and LTX-2.0/2.3 do not set.
    """
    return bool(_transformer_config_value(model, "use_keyframes_abs_pos_embedding"))


def is_ltx2_5_distilled(model) -> bool | None:
    """Whether the transformer of an LTX-2.5 pipeline is the distilled one; None when that is not known.

    Lightricks/LTX-2.5-Diffusers ships the distilled transformer in `transformer/` and the full one in
    `transformer_full/`, with configs that do not tell them apart. A pipeline loaded by Diffusers records the folder
    its transformer comes from in the transformer config (`_name_or_path`), and an Optimum Intel export keeps it.
    A transformer loaded on its own records only the repository, so it is not known.
    """
    source = str(_transformer_config_value(model, "_name_or_path") or "").replace("\\", "/").rstrip("/")
    return {"transformer": True, "transformer_full": False}.get(source.rsplit("/", 1)[-1])


def check_ltx2_5_distilled(model) -> None:
    """Raises unless the transformer of an LTX-2.5 pipeline is known to be the distilled one (see
    is_ltx2_5_distilled): LTX-2.5 is sampled only with the recipe of that transformer (ltx2_distilled_gen_video_fn)."""
    if not is_ltx2_5_distilled(model):
        raise ValueError(
            "LTX-2.5 is supported only with its distilled transformer, from the `transformer/` folder of "
            "Lightricks/LTX-2.5-Diffusers, but the transformer config of this pipeline records "
            f"{_transformer_config_value(model, '_name_or_path')!r}, not that folder. The full transformer "
            "(`transformer_full/`) is not supported, and a transformer loaded on its own records only the repository."
        )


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


def ltx2_distilled_gen_video_fn(
    model,
    prompt,
    width,
    height,
    num_frames,
    frame_rate,
    generator=None,
    decode_timestep=None,
    decode_noise_scale=None,
    **_ignored,
):
    """Generation function of LTX-2.5 pipelines (Diffusers or Optimum Intel), whose transformer is distilled.

    The recipe fixes the schedule and the guidance, so the evaluator's negative_prompt, num_inference_steps,
    guidance_scale and guidance_rescale are ignored. max_sequence_length is left at the pipeline default too.
    decode_timestep and decode_noise_scale are passed when given.
    """
    decode_kwargs = {"decode_timestep": decode_timestep, "decode_noise_scale": decode_noise_scale}
    with torch.no_grad():
        output = model(
            prompt=prompt,
            width=int(width),
            height=int(height),
            num_frames=int(num_frames),
            frame_rate=float(frame_rate),
            generator=generator,
            **ltx2_distilled_kwargs(),
            **{key: value for key, value in decode_kwargs.items() if value is not None},
        )
    return output.frames[0]


@register_evaluator("text-to-video")
class Text2VideoEvaluator(BaseEvaluator):
    PROMPTS_FILE = "text_to_video_prompts.json"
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
        num_inference_steps=None,
        num_frames=None,
        crop_prompts=True,
        num_samples=None,
        gen_video_fn=None,
        seed=42,
        is_genai=False,
        empty_adapters=False,
        decode_timestep=DEF_DECODE_TIMESTEP,
        decode_noise_scale=DEF_DECODE_NOISE_SCALE,
    ) -> None:
        """
        An LTX-2.5 pipeline (see is_ltx2_5_pipeline) must have the distilled transformer (see check_ltx2_5_distilled).
        It is sampled with the recipe of that transformer (ltx2_distilled_gen_video_fn) and, without test_data, with
        the prompts of LTX2_5_PROMPTS_FILE.

        :param num_inference_steps: DEF_NUM_INF_STEPS by default. Cannot be given for LTX-2.5.
        :param num_frames: The frame count of every video. By default a "num_frames" column of the prompts is used,
            as in LTX2_5_PROMPTS_FILE, falling back to DEF_NUM_FRAMES.
        """
        assert base_model is not None or gt_data is not None, (
            "Video generation pipeline for evaluation or ground truth data must be defined"
        )

        self.test_data = test_data
        self.metrics = metrics
        self.crop_prompt = crop_prompts
        self.num_samples = num_samples
        self.num_inference_steps = num_inference_steps or self.DEF_NUM_INF_STEPS
        self.num_inference_steps_given = num_inference_steps is not None
        self.seed = seed
        self.similarity = VideoSimilarity()
        self.last_cmp = None
        self.gt_dir = os.path.dirname(gt_data or "")
        self.generation_fn = gen_video_fn
        self.is_genai = is_genai
        self.empty_adapters = empty_adapters
        self.num_frames = num_frames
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

    def collect_default_data(self, prompts_file=None):
        from importlib.resources import files

        data_path = files("whowhatbench.prompts").joinpath(prompts_file or self.PROMPTS_FILE)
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

        ltx2_5 = is_ltx2_5_pipeline(model)
        if ltx2_5:
            check_ltx2_5_distilled(model)
            if self.is_genai:
                raise ValueError(
                    "LTX-2.5 is sampled with the fixed sigma schedule its distilled transformer was trained for, "
                    "which the GenAI Text2VideoPipeline does not take. Use Optimum Intel (the default) or Diffusers "
                    "(--hf)."
                )
            if self.num_inference_steps_given:
                raise ValueError(
                    "--num-inference-steps cannot be used with LTX-2.5: the sigma schedule of its distilled "
                    "transformer (diffusers' DISTILLED_SIGMA_VALUES) fixes the steps."
                )
        if gen_video_fn is not None:
            generation_fn = gen_video_fn
        elif ltx2_5:
            logger.info("LTX-2.5 pipeline: sampling with the distilled sigma schedule and no guidance")
            generation_fn = ltx2_distilled_gen_video_fn
        else:
            generation_fn = default_gen_video_fn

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
            prompts_file = LTX2_5_PROMPTS_FILE if ltx2_5 else self.PROMPTS_FILE
            if ltx2_5:
                logger.info(f"LTX-2.5 pipeline: using the prompts, sizes and frame counts of {prompts_file}")
            data = pd.DataFrame.from_dict(self.collect_default_data(prompts_file))

        if generation_fn is ltx2_distilled_gen_video_fn:
            if "guidance_scale" in data and (data["guidance_scale"] != 1.0).any():
                raise ValueError("LTX-2.5 distilled generation requires guidance_scale=1.0.")
            data["guidance_scale"] = 1.0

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
        if self.num_frames is None and "num_frames" in data.columns:
            num_frames = [int(frames) for frames in data["num_frames"]]
        else:
            num_frames = [self.num_frames or self.DEF_NUM_FRAMES] * len(data)

        res_data = {key: data[key].tolist() for key in data_keys}
        if "num_frames" in data.columns:
            res_data["num_frames"] = num_frames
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
                num_frames=num_frames[i],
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

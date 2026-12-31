# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import os
import re

import pandas as pd
import yaml

from tqdm import tqdm
from itertools import zip_longest
from typing import Literal, Any, Union
from importlib.resources import files

from .registry import register_evaluator
from .text_evaluator import TextEvaluator, PROMPTS_FILE, LONG_PROMPTS_FILE
from .utils import (
    OMNI_MODEL_TYPES,
    get_ignore_parameters_flag,
    parquet_generate_tables,
    patched_parquet,
    prepare_default_data_image,
    prepare_default_data_video,
    fix_phi3_v_eos_token_id,
)
from .inputs_preprocessors import MODEL_TYPE_TO_CLS_MAPPING

DEF_VIDEO_FRAMES_AMOUNT = 10
DEF_VIDEO_FRAMES_AMOUNT_GEMMA4 = 32
# Path produced by ArtifactsManager.store() for prompts stored as MetricStorageKind.TEXT_FILE
PROMPT_FILE_PATH_PATTERN = re.compile(r"(?:^|[/\\])sample_(\d{5,})[/\\]prompts_\d+\.txt\Z")


@register_evaluator("visual-text", "visual-video-text", "visual-text-only")
class VisualTextEvaluator(TextEvaluator):
    def __init__(
        self,
        base_model: Any = None,
        tokenizer: Any = None,
        processor: Any = None,
        config: Any = None,
        gt_data: str = None,
        test_data: Union[str, list] = None,
        similarity_model_id: str = "sentence-transformers/all-mpnet-base-v2",
        max_new_tokens=128,
        crop_question=True,
        num_samples=None,
        gen_answer_fn=None,
        generation_config=None,
        seqs_per_request=None,
        pruning_ratio=None,
        relevance_weight=None,
        task_type: Literal["visual-text", "visual-video-text", "visual-text-only"] = "visual-text",
        frames_num: int | None = None,
        generation_config_extra=None,
        language="en",
        long_prompt=True,
    ) -> None:
        self.processor = processor
        self.is_image_input = task_type == "visual-text"
        self.is_text_only = task_type == "visual-text-only"
        self.frames_num = self._resolve_frames_num(frames_num, config)
        self.pruning_ratio = pruning_ratio
        self.relevance_weight = relevance_weight
        self.generation_config_extra = generation_config_extra or {}
        self.generation_fn = gen_answer_fn

        super().__init__(
            base_model=base_model,
            tokenizer=tokenizer,
            gt_data=gt_data,
            test_data=test_data,
            metrics="similarity",
            similarity_model_id=similarity_model_id,
            max_new_tokens=max_new_tokens,
            crop_question=crop_question,
            num_samples=num_samples,
            generation_config=generation_config,
            seqs_per_request=seqs_per_request,
            generation_config_extra=self.generation_config_extra,
            language=language,
            long_prompt=long_prompt,
        )

    def _align_gt_data_to_predictions(self, predictions: pd.DataFrame, by_sample_id: bool = False) -> pd.DataFrame:
        """Return ground-truth rows aligned to the prediction prompt order.

        Target CSVs may skip prompts or use a different row order than the
        ground-truth file. Duplicate prompts are paired by occurrence: the first
        unused ground-truth row for a prompt is matched with the next prediction
        of that prompt. Unreferenced ground-truth rows are treated as skipped.
        Prediction prompts that cannot be matched raise ``ValueError``.
        ``self.gt_data`` is left unchanged so later ``score()`` calls still see
        the original reference set.
        """
        gt_prompts = self.gt_data["prompts"].tolist()
        pred_prompts = predictions["prompts"].tolist()
        gt_keys, pred_keys = gt_prompts, pred_prompts
        if by_sample_id:
            gt_keys = self.gt_data["prompts"].str.extract(PROMPT_FILE_PATH_PATTERN, expand=False).tolist()
            pred_keys = predictions["prompts"].str.extract(PROMPT_FILE_PATH_PATTERN, expand=False).tolist()

        unused_positions = {}
        for position, key in enumerate(gt_keys):
            unused_positions.setdefault(key, []).append(position)

        aligned_positions = []
        unmatched_prompts = []
        for prompt, key in zip(pred_prompts, pred_keys):
            candidates = unused_positions.get(key)
            if not candidates:
                unmatched_prompts.append(prompt)
                continue
            aligned_positions.append(candidates.pop(0))

        if unmatched_prompts:
            raise ValueError(
                "Could not align ground-truth data with predictions. "
                "No remaining ground-truth rows for prompt(s): "
                + ", ".join(repr(prompt) for prompt in unmatched_prompts)
            )

        return self.gt_data.iloc[aligned_positions].reset_index(drop=True)

    def score(self, model_or_data, gen_answer_fn=None, **kwargs):
        if isinstance(model_or_data, str) and os.path.exists(model_or_data):
            predictions = pd.read_csv(model_or_data, keep_default_na=False)
        else:
            predictions = self._generate_data(model_or_data, gen_answer_fn, self.generation_config)

        def has_file_prompts(prompts):
            if len(prompts) == 0 or not isinstance(prompts.iloc[0], str):
                return False
            prompt = prompts.iloc[0]
            return PROMPT_FILE_PATH_PATTERN.search(prompt) is not None

        # Align ground truth with predictions (handles skipped prompts)
        gt_is_file = has_file_prompts(self.gt_data["prompts"])
        pred_is_file = has_file_prompts(predictions["prompts"])
        if gt_is_file and pred_is_file:
            gt_ids = self.gt_data["prompts"].str.extract(PROMPT_FILE_PATH_PATTERN, expand=False)
            pred_ids = predictions["prompts"].str.extract(PROMPT_FILE_PATH_PATTERN, expand=False)
            predictions = predictions[pred_ids.isin(gt_ids)]
            gt_data = self._align_gt_data_to_predictions(predictions, by_sample_id=True)
        elif gt_is_file or pred_is_file:
            # Text and path prompts can't be matched, so compare by position
            num_rows = min(len(self.gt_data), len(predictions))
            gt_data = self.gt_data.iloc[:num_rows]
            predictions = predictions.iloc[:num_rows]
        else:
            gt_data = self._align_gt_data_to_predictions(predictions)
        self.predictions = predictions

        all_metrics_per_prompt = {}
        all_metrics = {}

        if self.similarity:
            metric_dict, metric_per_question = self.similarity.evaluate(
                gt_data, predictions
            )
            all_metrics.update(metric_dict)
            all_metrics_per_prompt.update(metric_per_question)

        if self.divergency:
            metric_dict, metric_per_question = self.divergency.evaluate(
                gt_data, predictions
            )
            all_metrics.update(metric_dict)
            all_metrics_per_prompt.update(metric_per_question)

        self.last_cmp = all_metrics_per_prompt
        self.last_cmp["prompts"] = predictions["prompts"].values
        self.last_cmp["source_model"] = gt_data["answers"].values
        self.last_cmp["optimized_model"] = predictions["answers"].values
        self.last_cmp = pd.DataFrame(self.last_cmp)
        self.last_cmp.rename(columns={"prompts": "prompt"}, inplace=True)

        return pd.DataFrame(all_metrics_per_prompt), pd.DataFrame([all_metrics])

    def worst_examples(self, top_k: int = 5, metric="similarity"):
        assert self.last_cmp is not None

        if metric in ["SDT", "SDT norm"]:
            res = self.last_cmp.nlargest(top_k, metric)
        else:
            res = self.last_cmp.nsmallest(top_k, metric)

        res = list(row for idx, row in res.iterrows())

        return res

    def _generate_data(self, model, gen_answer_fn=None, generation_config=None, output_dir=None):
        def default_gen_answer(
            model,
            prompt,
            image,
            video,
            processor,
            tokenizer,
            max_new_tokens,
            crop_question,
            pruning_ratio,
            relevance_weight,
            generation_config_extra=None,
        ):
            # Optimum exports OpenVINO models (OVModelFor*). Everything else reaching
            # this path is a native torch/HF model, possibly wrapped (e.g. by peft.PeftModel).
            is_optimum_ov = "openvino" in str(type(model)).lower()
            if model.config.model_type in MODEL_TYPE_TO_CLS_MAPPING and (
                not is_optimum_ov or model.config.model_type == "muse_glimmer"
            ):
                inputs_processor = MODEL_TYPE_TO_CLS_MAPPING[model.config.model_type]()
                preprocess_inputs = inputs_processor.preprocess_inputs
            else:
                from optimum.intel.openvino.modeling_visual_language import (
                    MODEL_TYPE_TO_CLS_MAPPING as MODEL_TYPE_TO_CLS_MAPPING_OPT,
                )

                preprocess_inputs = MODEL_TYPE_TO_CLS_MAPPING_OPT[model.config.model_type].preprocess_inputs
            inputs = preprocess_inputs(prompt, image, processor, tokenizer, config=model.config, video=video)
            input_ids_len = inputs["input_ids"].shape[-1]

            # generate() rejects unknown kwargs that the model doesn't use (such as video_metadata).
            # Removing this from inputs, as remote-code Qwen4VLProcessor returns `video_metadata` by default.
            # HF discussion: https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/205
            inputs.pop("video_metadata", None)

            # videochat_flash_qwen expects "inputs" instead of "input_ids" and requires "modalities" field to be set
            if model.config.model_type == "videochat_flash_qwen":
                inputs["inputs"] = inputs.pop("input_ids")
            generate_kwargs = dict(
                **inputs,
                **fix_phi3_v_eos_token_id(model.config.model_type, tokenizer),
                do_sample=False,
                tokenizer=tokenizer,
                **get_ignore_parameters_flag()
            )

            is_hf_omni = model.config.model_type in OMNI_MODEL_TYPES and not is_optimum_ov
            if is_hf_omni:
                # Qwen3-Omni's generate() bounds text output via thinker_max_new_tokens
                # and would synthesize audio unless return_audio is disabled.
                generate_kwargs["thinker_max_new_tokens"] = max_new_tokens
                generate_kwargs["return_audio"] = False
            else:
                generate_kwargs["max_new_tokens"] = max_new_tokens
            tokens = model.generate(**generate_kwargs)
            if is_hf_omni and isinstance(tokens, tuple):
                # (text_ids, audio) is returned when return_audio=False on transformers < 4.58
                tokens = tokens[0]
            if isinstance(tokens, tuple) and isinstance(tokens[0], list) and isinstance(tokens[0][0], str):
                # Some models return a decoded output, like miniCPM-o
                # The output tuple has format (<list of decoded outputs without question/prompt>, <GenerateDecoderOnlyOutput>)
                return tokens[0][0]
            if crop_question:
                tokens = tokens[:, input_ids_len:]

            answer = self.tokenizer.batch_decode(tokens, skip_special_tokens=True)[0]
            return answer

        gen_answer_fn = gen_answer_fn or default_gen_answer

        if self.test_data:
            if isinstance(self.test_data, str):
                data = pd.read_csv(self.test_data)
            else:
                if isinstance(self.test_data, dict):
                    assert "prompts" in self.test_data
                    assert "images" in self.test_data
                    assert "videos" in self.test_data
                    data = dict(self.test_data)
                data = pd.DataFrame.from_dict(data)
        else:
            if self.is_text_only:
                prompts_file_path = LONG_PROMPTS_FILE if self.long_prompt else PROMPTS_FILE
                data_path = files("whowhatbench.prompts").joinpath(prompts_file_path)
                lang_prompt_data = yaml.safe_load(data_path.read_text(encoding="utf-8"))
                prompts_list = list(lang_prompt_data[self.language]["prompts"])
                if self.num_samples is not None:
                    prompts_list = prompts_list[: self.num_samples]
                input_data = {
                    "prompts": prompts_list,
                    "images": [None] * len(prompts_list),
                    "videos": [None] * len(prompts_list),
                }
            elif self.is_image_input:
                with patched_parquet(parquet_generate_tables):
                    input_data = list(prepare_default_data_image(self.num_samples))
            else:
                input_data = prepare_default_data_video(self.num_samples, self.frames_num)
            data = pd.DataFrame.from_dict(input_data)

        if self.num_samples is not None:
            data = data.iloc[: self.num_samples]

        # Skip prompts that cause issues for specific models
        self._skip_prompts_for_model(data, model)

        prompt_data = data["prompts"]
        image_data = data["images"]
        videos_data = data["videos"]

        answers = []
        prompts = prompt_data.values
        images = image_data.values
        videos = videos_data.values

        extra_kwargs = {"generation_config_extra": self.generation_config_extra} if self.generation_config_extra else {}

        for p, i, v in tqdm(
            zip_longest(prompts, images, videos),
            total=max(len(prompts), len(images), len(videos)),
            desc="Evaluate pipeline",
        ):
            answers.append(
                gen_answer_fn(
                    model,
                    p,
                    i,
                    v,
                    self.processor,
                    self.tokenizer,
                    self.max_new_tokens,
                    self._crop_question,
                    self.pruning_ratio,
                    self.relevance_weight,
                    **extra_kwargs,
                )
            )

        res_data = {"prompts": list(prompts), "answers": answers}
        df = pd.DataFrame(res_data)

        return df

    def _skip_prompts_for_model(self, data: pd.DataFrame, model):
        """
        Skip prompts that cause issues for specific models by mutating the input data.
        """
        # Relates to Qwen/Qwen3.5-0.8B
        if model.config.model_type == "qwen3_5" and model.config.text_config.hidden_size == 1024:
            # This prompt and corresponding image cause the original model to output incoherent answer,
            # likely due to image complexity and small model size.
            prompt_to_skip = 'Extract the letters in the words "Bus Stop" that fall between the wheels of the bus logo drawn above it.'
            data.drop(data[data["prompts"] == prompt_to_skip].index, inplace=True)

    def _resolve_frames_num(self, frames_num: int | None, config: Any | None) -> int:
        """
        Resolve the number of frames to use for video input based on the model config.
        """
        if frames_num is not None:
            return frames_num

        if getattr(config, "model_type", None) in ("gemma4", "gemma4_unified"):
            return DEF_VIDEO_FRAMES_AMOUNT_GEMMA4

        return DEF_VIDEO_FRAMES_AMOUNT

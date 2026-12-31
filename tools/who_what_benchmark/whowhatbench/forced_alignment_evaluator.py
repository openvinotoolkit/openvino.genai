# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import json
import logging
import os
from typing import Any, Union

import pandas as pd
from tqdm import tqdm

from .registry import register_evaluator, BaseEvaluator
from .whowhat_metrics import AlignmentSimilarity

logger = logging.getLogger(__name__)

DEFAULT_ALIGNMENT_LANGUAGE = "English"
LANGUAGE_COLUMN = "speech_language"
CSV_DTYPES = {"prompts": str, "transcripts": str, LANGUAGE_COLUMN: str}


def format_alignment(words) -> str:
    """Serialize [(text, start_s, end_s), ...] for the CSV answers column."""
    return json.dumps([[str(text), round(float(start), 3), round(float(end), 3)] for text, start, end in words])


@register_evaluator("forced-alignment")
class ForcedAlignmentEvaluator(BaseEvaluator):
    def __init__(
        self,
        base_model: Any = None,
        gt_data: str = None,
        test_data: Union[str, dict] = None,
        num_samples: int = None,
        speech_language: str = "",
    ) -> None:
        if base_model is None and gt_data is None:
            raise ValueError("Forced aligner for evaluation or ground truth data must be defined")

        self.test_data = test_data
        self.num_samples = num_samples
        self.language = speech_language
        self.similarity = AlignmentSimilarity()
        self.last_cmp = None

        if base_model:
            self.gt_data = self._generate_data(base_model)
        else:
            self.gt_data = pd.read_csv(gt_data, keep_default_na=False, dtype=CSV_DTYPES)
            if num_samples is not None:
                self.gt_data = self.gt_data.iloc[:num_samples]

    def get_generation_fn(self):
        return None

    def _languages(self, data, fallback=None):
        """Per row: --speech-language, else the dataset language, else the ground-truth language, else English."""
        if self.language:
            return [self.language] * len(data)
        columns = [
            list(source[LANGUAGE_COLUMN].values)
            for source in (data, fallback)
            if source is not None and LANGUAGE_COLUMN in source.columns
        ]
        languages = []
        for idx in range(len(data)):
            candidates = (str(column[idx]) for column in columns if idx < len(column))
            languages.append(next((lang for lang in candidates if lang), DEFAULT_ALIGNMENT_LANGUAGE))
        return languages

    def _generate_data(self, model, fallback_languages=None):
        if not isinstance(self.test_data, dict) or "transcripts" not in self.test_data:
            raise ValueError("Forced alignment requires audio and transcript test data (provide --dataset).")
        data = pd.DataFrame.from_dict(self.test_data)
        if self.num_samples is not None:
            data = data.iloc[: self.num_samples]
        languages = self._languages(data, fallback_languages)

        answers = [
            format_alignment(model.align(audio, transcript, language))
            for audio, transcript, language in tqdm(
                zip(data["audio"].values, data["transcripts"].values, languages),
                total=len(data),
                desc="Evaluate pipeline",
            )
        ]
        return pd.DataFrame(
            {
                "prompts": list(data["prompts"].values),
                "transcripts": list(data["transcripts"].values),
                LANGUAGE_COLUMN: languages,
                "answers": answers,
            }
        )

    def score(self, model_or_data, gen_answer_fn=None, output_dir=None, verbose=False, **kwargs):
        if isinstance(model_or_data, str) and os.path.exists(model_or_data):
            predictions = pd.read_csv(model_or_data, keep_default_na=False, dtype=CSV_DTYPES)
        else:
            predictions = self._generate_data(model_or_data, fallback_languages=self.gt_data)
        if self.num_samples is not None:
            predictions = predictions.iloc[: self.num_samples]
        gt_data = self.gt_data
        if len(gt_data) != len(predictions):
            num_rows = min(len(gt_data), len(predictions))
            logger.warning(
                f"Ground truth ({len(gt_data)} rows) and predictions ({len(predictions)} rows) differ in length; "
                f"comparing the first {num_rows} rows"
            )
            gt_data, predictions = gt_data.iloc[:num_rows], predictions.iloc[:num_rows]
        self.predictions = predictions

        self._validate_columns(gt_data, "Ground truth")
        self._validate_columns(predictions, "Prediction")
        if not (gt_data["prompts"].astype(str).values == predictions["prompts"].astype(str).values).all():
            raise ValueError("Ground truth and prediction audio ids ('prompts') do not match")
        # The transcript is an alignment input, so different transcripts would be reported as accuracy differences.
        if "transcripts" in gt_data.columns and "transcripts" in predictions.columns:
            mismatched = gt_data["transcripts"].astype(str).values != predictions["transcripts"].astype(str).values
            if mismatched.any():
                ids = list(gt_data["prompts"].astype(str).values[mismatched])
                raise ValueError(f"Ground truth and prediction transcripts do not match for audio ids: {ids}")
        # The language selects the transcript word splitting; qwen-asr compares it case-insensitively.
        if LANGUAGE_COLUMN in gt_data.columns and LANGUAGE_COLUMN in predictions.columns:
            mismatched = (
                gt_data[LANGUAGE_COLUMN].astype(str).str.casefold().values
                != predictions[LANGUAGE_COLUMN].astype(str).str.casefold().values
            )
            if mismatched.any():
                ids = list(gt_data["prompts"].astype(str).values[mismatched])
                raise ValueError(f"Ground truth and prediction languages do not match for audio ids: {ids}")

        metric, per_prompt_metric = self.similarity.evaluate(gt_data, predictions)
        self.last_cmp = pd.DataFrame(
            {
                "prompt": gt_data["prompts"].values,
                "source_model": gt_data["answers"].values,
                "optimized_model": predictions["answers"].values,
                **per_prompt_metric,
            }
        )
        return pd.DataFrame(per_prompt_metric), pd.DataFrame([metric])

    @staticmethod
    def _validate_columns(data, name):
        for column in ("prompts", "answers"):
            if column not in data.columns:
                raise ValueError(f"{name} data is missing required column '{column}'")

    def worst_examples(self, top_k: int = 5, metric="similarity"):
        assert self.last_cmp is not None
        res = self.last_cmp.nsmallest(top_k, metric)
        return [row for _, row in res.iterrows()]

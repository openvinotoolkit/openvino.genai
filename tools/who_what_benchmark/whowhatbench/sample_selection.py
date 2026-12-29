# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import argparse
import logging
from typing import Optional, Sequence

import pandas as pd

logger = logging.getLogger(__name__)

SAMPLE_ID_COLUMN = "sample_id"
DATASET_COLUMN = "dataset"
DEFAULT_DATASET_NAME = "default"


def parse_slice(value: str) -> slice:
    """Parse 'start:stop:step' with every part optional, for example '4:100:4' or '4::'."""
    parts = value.split(":")
    if len(parts) < 2 or len(parts) > 3:
        raise argparse.ArgumentTypeError(
            f"Slice must look like start:stop:step, for example 4:100:4 or 4::, got '{value}'"
        )
    try:
        numbers = [int(part) if part.strip() else None for part in parts]
    except ValueError:
        raise argparse.ArgumentTypeError(f"Slice parts must be integers, got '{value}'")
    sample_slice = slice(*numbers)
    if (sample_slice.start or 0) < 0 or (sample_slice.stop or 0) < 0:
        raise argparse.ArgumentTypeError(f"Negative slice bounds are not supported, got '{value}'")
    if sample_slice.step is not None and sample_slice.step < 1:
        raise argparse.ArgumentTypeError(f"Slice step must be positive, got '{value}'")
    return sample_slice


def required_samples(num_samples: Optional[int], sample_slice: Optional[slice]) -> Optional[int]:
    """Return how many leading dataset items must be loaded, or None if the loader default is enough."""
    if sample_slice is None:
        return num_samples
    start = sample_slice.start or 0
    step = sample_slice.step or 1
    limit = sample_slice.stop
    if num_samples is not None:
        needed = start + (num_samples - 1) * step + 1
        limit = needed if limit is None else min(limit, needed)
    return limit


def select_indices(total: int, num_samples: Optional[int], sample_slice: Optional[slice]) -> list[int]:
    """Indices of the dataset items to use: the slice is applied first, then at most num_samples are kept."""
    indices = list(range(total))
    if sample_slice is not None:
        indices = indices[sample_slice]
    if num_samples is not None:
        indices = indices[:num_samples]
    return indices


def add_sample_columns(df: pd.DataFrame, sample_ids: Sequence[int], dataset_name: Optional[str]) -> pd.DataFrame:
    if len(sample_ids) != len(df):
        raise ValueError(f"Got {len(sample_ids)} sample ids for {len(df)} rows")
    df[SAMPLE_ID_COLUMN] = list(sample_ids)
    df[DATASET_COLUMN] = dataset_name or DEFAULT_DATASET_NAME
    return df


def get_sample_ids(df: pd.DataFrame) -> list:
    # Data without the id column was generated from the first sample up to the last row
    return df[SAMPLE_ID_COLUMN].tolist() if SAMPLE_ID_COLUMN in df.columns else list(range(len(df)))


def _sample_keys(df: pd.DataFrame, with_dataset: bool) -> list:
    ids = get_sample_ids(df)
    if with_dataset:
        return list(zip(df[DATASET_COLUMN].tolist(), ids))
    return ids


def align_samples(gt_data: pd.DataFrame, predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep only the samples present in both frames, in the ground truth order, with a fresh row index."""
    with_dataset = DATASET_COLUMN in gt_data.columns and DATASET_COLUMN in predictions.columns
    gt_keys = _sample_keys(gt_data, with_dataset)
    pred_keys = _sample_keys(predictions, with_dataset)
    if len(set(gt_keys)) != len(gt_keys) or len(set(pred_keys)) != len(pred_keys):
        raise ValueError("Sample ids must be unique within the ground truth and within the predictions")

    pred_position = {key: position for position, key in enumerate(pred_keys)}
    common = [(gt_position, pred_position[key]) for gt_position, key in enumerate(gt_keys) if key in pred_position]
    if not common:
        raise ValueError(
            "Ground truth and predictions have no common samples: "
            f"ground truth ids {_describe(gt_keys)}, predictions ids {_describe(pred_keys)}"
        )
    if len(common) != len(gt_keys) or len(common) != len(pred_keys):
        logger.warning(
            "Ground truth ids %s and predictions ids %s differ, only %d common samples are compared.",
            _describe(gt_keys),
            _describe(pred_keys),
            len(common),
        )

    gt_aligned = gt_data.iloc[[gt_position for gt_position, _ in common]].reset_index(drop=True)
    pred_aligned = predictions.iloc[[pred_position for _, pred_position in common]].reset_index(drop=True)
    return gt_aligned, pred_aligned


def _describe(keys: list) -> str:
    shown = ", ".join(str(key) for key in keys[:5])
    return f"[{shown}{', ...' if len(keys) > 5 else ''}] ({len(keys)} samples)"

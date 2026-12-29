# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from abc import ABC, abstractmethod
from pathlib import Path

from .sample_selection import (
    DEFAULT_DATASET_NAME,
    add_sample_columns,
    align_samples,
    required_samples,
    select_indices,
)


# Registry for evaluators
EVALUATOR_REGISTRY = {}


def register_evaluator(*names):
    def decorate(cls):
        for name in names:
            assert (
                name not in EVALUATOR_REGISTRY
            ), f"Evaluator named '{name}' conflicts with existing evaluators! Please register with a non-conflicting alias instead."

            EVALUATOR_REGISTRY[name] = cls
        return cls

    return decorate


class Evaluator(ABC):
    @abstractmethod
    def dump_gt(self, csv_name: str):
        pass

    @abstractmethod
    def dump_predictions(self, csv_name: str):
        pass

    @abstractmethod
    def score(self, model_or_data, **kwargs):
        pass

    @abstractmethod
    def worst_examples(self, top_k: int = 5, metric="similarity"):
        pass

    @abstractmethod
    def get_generation_fn(self):
        raise NotImplementedError("generation_fn should be returned")


class BaseEvaluator(Evaluator):
    num_samples = None
    sample_slice = None
    dataset_name = DEFAULT_DATASET_NAME

    def _init_sampling(self, num_samples=None, sample_slice=None, dataset_name=None):
        self.num_samples = num_samples
        self.sample_slice = sample_slice
        self.dataset_name = dataset_name or DEFAULT_DATASET_NAME

    def _samples_to_load(self):
        """Number of leading dataset items a default dataset loader has to provide, None for its default size."""
        return required_samples(self.num_samples, self.sample_slice)

    def _select_sample_ids(self, total):
        return select_indices(total, self.num_samples, self.sample_slice)

    def _select_samples(self, data):
        """Apply --num-samples and --slice_samples to a DataFrame, return the rows and their dataset indices."""
        sample_ids = self._select_sample_ids(len(data))
        return data.iloc[sample_ids], sample_ids

    def _tag_samples(self, df, sample_ids):
        return add_sample_columns(df, sample_ids, self.dataset_name)

    @staticmethod
    def _align_samples(gt_data, predictions):
        return align_samples(gt_data, predictions)

    def dump_gt(self, csv_name: str):
        Path(csv_name).parent.mkdir(parents=True, exist_ok=True)
        self.gt_data.to_csv(csv_name)

    def dump_predictions(self, csv_name: str):
        Path(csv_name).parent.mkdir(parents=True, exist_ok=True)
        self.predictions.to_csv(csv_name)

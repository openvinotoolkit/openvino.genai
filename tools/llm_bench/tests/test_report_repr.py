# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for how ``prompt_repr`` / ``output_repr`` reach the reports."""

import numpy as np
from PIL import Image

from llm_bench_utils.gen_output_data import gen_iterate_data, video_output_repr
from llm_bench_utils.output_csv import output_avg_min_median


def _records(output_reprs):
    return [
        gen_iterate_data(iter_idx=num, in_size=8, out_size=4, gen_time=1.0, prompt_idx=0, output_repr=output_repr)
        for num, output_repr in enumerate(output_reprs)
    ]


def test_summary_rows_keep_an_output_repr_shared_by_all_iterations():
    # the warm-up (iteration 0) is excluded from the summary rows
    rows = output_avg_min_median(_records(["text:9w/12t", "text:5w/7t", "text:5w/7t"]))[("", 0)]
    assert [row["output_repr"] for row in rows] == ["text:5w/7t"] * 3


def test_summary_rows_blank_an_output_repr_that_differs_between_iterations():
    rows = output_avg_min_median(_records(["text:5w/7t", "text:5w/7t", "text:6w/8t"]))[("", 0)]
    assert [row["output_repr"] for row in rows] == [""] * 3


def test_video_output_repr_reads_the_generated_frames():
    pil_frames = [Image.new("RGB", (64, 32))] * 5
    assert video_output_repr(pil_frames) == "video:64x32@5f"
    assert video_output_repr(np.zeros((9, 48, 80, 3), dtype=np.uint8)) == "video:80x48@9f"
    assert video_output_repr([]) == "video:0x0@0f"

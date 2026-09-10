# -*- coding: utf-8 -*-
# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import os
import datetime
import torch

from PIL import Image
import logging as log
from typing import Any
from pathlib import Path
from transformers import set_seed

import llm_bench_utils
import llm_bench_utils.metrics_print as metrics_print
import llm_bench_utils.gen_output_data as gen_output_data
import llm_bench_utils.model_utils as model_utils

from llm_bench_utils.hook_forward import StableDiffusionHook
from llm_bench_utils.prompt_utils import BenchPrompter
from task.image_generation import read_image
from task.pipeline_utils import CommonPipeline, execution_time_in_sec

FW_UTILS = {"pt": llm_bench_utils.pt_utils, "ov": llm_bench_utils.ov_utils}

MS_PER_SEC = 1000
DEFAULT_FRAME_RATE = 25
DEFAULT_NUM_INF_STEPS = 25
DEFAULT_NUM_FRAMES = 9
DEFAULT_WIDTH = 704
DEFAULT_HEIGHT = 480
DEFAULT_MAX_SEQUENCE_LENGTH = 128


def collect_input_args(
    input_param: dict,
    width: int | None,
    height: int | None,
    num_steps: int | None,
    num_frames: int | None,
    frame_rate: float | None,
    image_as_ov_tensor: bool | None = None,
):
    input_args = {}
    if "width" in input_param or width is not None:
        input_args["width"] = input_param.get("width", width)
    if "height" in input_param or height is not None:
        input_args["height"] = input_param.get("height", height)
    if "num_steps" in input_param or num_steps is not None:
        input_args["num_inference_steps"] = input_param.get("num_steps", num_steps)
    if "num_frames" in input_param or num_frames is not None:
        input_args["num_frames"] = input_param.get("num_frames", num_frames)
    if "frame_rate" in input_param or frame_rate is not None:
        input_args["frame_rate"] = input_param.get("frame_rate", frame_rate)

    guidance_scale = input_param.get("guidance_scale")
    if guidance_scale is not None:
        input_args["guidance_scale"] = guidance_scale
    guidance_rescale = input_param.get("guidance_rescale")
    if guidance_rescale is not None:
        input_args["guidance_rescale"] = guidance_rescale
    if "negative_prompt" in input_param:
        input_args["negative_prompt"] = input_param["negative_prompt"]

    if image_as_ov_tensor is not None and input_param.get("media"):
        input_args["image"] = read_image(input_param["media"], ov_tensor=image_as_ov_tensor)

    input_args["max_sequence_length"] = DEFAULT_MAX_SEQUENCE_LENGTH
    return input_args


class TextToVideoOptimum(CommonPipeline):
    def __init__(
        self,
        model: object,
        tokenizer: object | None,
        args: dict,
        model_path: Path,
        mem_consumption_meter,
        time_collection_hook: StableDiffusionHook,
    ):
        super().__init__(model, tokenizer, args, model_path, mem_consumption_meter)
        self.genai = False

        self.use_case = args.get("use_case")
        self.num_steps = args.get("num_steps") or DEFAULT_NUM_INF_STEPS
        self.num_frames = args.get("num_frames") or DEFAULT_NUM_FRAMES
        self.frame_rate = args.get("frame_rate") or DEFAULT_FRAME_RATE
        self.height = args.get("height") or DEFAULT_HEIGHT
        self.width = args.get("width") or DEFAULT_WIDTH

        self.time_collection_hook = time_collection_hook

        model_device = getattr(self.model, "device", None)
        try:
            rng_device = torch.device(model_device) if model_device is not None else torch.device("cpu")
        except Exception:
            rng_device = torch.device("cpu")
        self.rng = torch.Generator(device=rng_device)

    @execution_time_in_sec
    def generate(self, input_data: Any, **kwargs):
        return self.model(prompt=input_data, **kwargs).frames

    def get_input_tokens_num(self, prompt: str):
        input_text_list = [prompt] * self.batch_size
        tokenized_input, _ = self.tokenize(input_text_list)
        input_tokens = tokenized_input["input_ids"] if "input_ids" in tokenized_input else tokenized_input
        return input_tokens[0].numel()

    def print_batch_size_info(self, iter_num: int, input_args: dict):
        iter_prefix = "[warm-up]" if iter_num == 0 else "[{}]".format(iter_num)
        out_str = f"{iter_prefix} Input params: Batch_size={self.batch_size}, steps={self.num_steps}"
        if input_args.get("width") is not None:
            out_str += f", width={input_args['width']}"
        if input_args.get("height") is not None:
            out_str += f", height={input_args['height']}"
        if input_args.get("num_frames") is not None:
            out_str += f", frame number={input_args['num_frames']}"
        if input_args.get("guidance_scale"):
            out_str += f", guidance_scale={input_args['guidance_scale']}"
        if input_args.get("guidance_rescale"):
            out_str += f", guidance_rescale={input_args['guidance_rescale']}"
        log.info(out_str)

    def gen_iterate_data(
        self,
        input_token_size: int,
        iter_num: int,
        infer_count: int,
        gen_time_list: list,
        infer_duration_list: list,
        max_rss_mem_consumption: float,
        rss_mem_increase: float,
        max_sys_mem_consumption: float,
        sys_mem_increase: float,
        prompt_index: int,
        tokenization_time: list,
    ):
        return gen_output_data.gen_iterate_data(
            iter_idx=iter_num,
            in_size=input_token_size * self.batch_size,
            infer_count=infer_count,
            gen_time=gen_time_list[0] if gen_time_list else 0,
            max_rss_mem=max_rss_mem_consumption,
            max_rss_mem_increase=rss_mem_increase,
            max_sys_mem=max_sys_mem_consumption,
            max_sys_mem_increase=sys_mem_increase,
            prompt_idx=prompt_index,
        )

    def postprocess_output_info(
        self,
        generation_result: Any,
        generation_time: float,
        iter_num: int,
        input_tokens: list,
        num_input_tokens: int,
        max_rss_mem_consumption: float,
        rss_mem_increase: float,
        max_sys_mem_consumption: float,
        sys_mem_increase: float,
        prompt_index: int,
        tokenization_time: list,
        prev_md5: int,
        proc_id: int,
        bench_hook: object | None,
    ):
        result_md5_list = []
        for bs_idx in range(self.batch_size):
            llm_bench_utils.output_file.output_gen_video(
                generation_result[bs_idx],
                {"batch_size": self.batch_size, "model_name": self.model_name, "output_dir": self.output_dir},
                prompt_index,
                iter_num,
                bs_idx,
                proc_id,
                ".mp4",
                fps=self.frame_rate or DEFAULT_FRAME_RATE,
            )

        iter_data = gen_output_data.gen_iterate_data(
            iter_idx=iter_num,
            in_size=num_input_tokens * self.batch_size,
            infer_count=self.num_steps,
            gen_time=generation_time,
            res_md5=result_md5_list,
            max_rss_mem=max_rss_mem_consumption,
            max_rss_mem_increase=rss_mem_increase,
            max_sys_mem=max_sys_mem_consumption,
            max_sys_mem_increase=sys_mem_increase,
            prompt_idx=prompt_index,
            output_repr=f"video:{self.width}x{self.height}@{self.num_frames}f",
        )
        metrics_print.print_metrics(
            iter_num,
            iter_data,
            warm_up=(iter_num == 0),
            batch_size=self.batch_size,
            stable_diffusion=self.time_collection_hook,
            prompt_idx=prompt_index,
        )

        return iter_data, result_md5_list

    def run(
        self, input_param: dict, iter_num: int, prompt_index: int, proc_id: int, bench_hook: object | None
    ) -> tuple[dict, list]:
        set_seed(self.seed)

        input_args = collect_input_args(
            input_param,
            self.width,
            self.height,
            self.num_steps,
            self.num_frames,
            self.frame_rate,
            image_as_ov_tensor=self.genai,
        )
        input_token_size = self.get_input_tokens_num(input_param["prompt"])
        if input_param.get("negative_prompt"):
            input_token_size += self.get_input_tokens_num(input_param["negative_prompt"])
        org_num_steps = self.num_steps
        self.num_steps = input_args["num_inference_steps"]
        org_frame_rate = self.frame_rate
        self.frame_rate = input_args["frame_rate"]
        self.print_batch_size_info(iter_num, input_args)

        self.mem_consumption_meter.start(iter_num)
        generation_result, generation_time = self.generate(
            input_param["prompt"], generator=self.rng.manual_seed(self.seed), **input_args
        )
        memory_metrics = self.mem_consumption_meter.iter_stop_and_collect_data(iter_num, dict_format=False)

        iter_data = {}
        iter_data, _ = self.postprocess_output_info(
            generation_result,
            generation_time,
            iter_num,
            [],
            input_token_size,
            *memory_metrics,
            prompt_index,
            None,
            None,
            proc_id,
            bench_hook,
        )
        self.num_steps = org_num_steps
        self.frame_rate = org_frame_rate
        self.time_collection_hook.clear_statistics()
        return iter_data, []


class TextToVideoGenAI(CommonPipeline):
    def __init__(
        self,
        model,
        tokenizer,
        args: dict,
        model_path: Path,
        mem_consumption_meter,
    ):
        super().__init__(model, tokenizer, args, model_path, mem_consumption_meter)
        self.genai = True

        self.use_case = args.get("use_case")
        self.num_steps = args.get("num_steps") or DEFAULT_NUM_INF_STEPS
        self.num_frames = args.get("num_frames") or DEFAULT_NUM_FRAMES
        self.frame_rate = args.get("frame_rate") or DEFAULT_FRAME_RATE
        self.height = args.get("height") or DEFAULT_HEIGHT
        self.width = args.get("width") or DEFAULT_WIDTH

    def generate(self, input_data: Any, **kwargs):
        return self.model.generate(prompt=input_data, **kwargs)

    def get_input_tokens_num(self, prompt: str):
        return self.tokenizer(prompt, return_tensors="pt").input_ids.numel()

    def print_batch_size_info(self, iter_num: int, input_args: dict):
        iter_prefix = "[warm-up]" if iter_num == 0 else "[{}]".format(iter_num)
        out_str = f"{iter_prefix} Input params: Batch_size={self.batch_size}, steps={self.num_steps}"
        if input_args.get("width") is not None:
            out_str += f", width={input_args['width']}"
        if input_args.get("height") is not None:
            out_str += f", height={input_args['height']}"
        if input_args.get("num_frames") is not None:
            out_str += f", frame number={input_args['num_frames']}"
        if input_args.get("guidance_scale"):
            out_str += f", guidance_scale={input_args['guidance_scale']}"
        if input_args.get("guidance_rescale"):
            out_str += f", guidance_rescale={input_args['guidance_rescale']}"
        log.info(out_str)

    def gen_iterate_data(
        self,
        input_token_size: int,
        iter_num: int,
        infer_count: int,
        gen_time_list: list,
        infer_duration_list: list,
        max_rss_mem_consumption: float,
        rss_mem_increase: float,
        max_sys_mem_consumption: float,
        sys_mem_increase: float,
        prompt_index: int,
        tokenization_time: list,
    ):
        return gen_output_data.gen_iterate_data(
            iter_idx=iter_num,
            in_size=input_token_size * self.batch_size,
            infer_count=infer_count,
            gen_time=gen_time_list[0] if gen_time_list else 0,
            max_rss_mem=max_rss_mem_consumption,
            max_rss_mem_increase=rss_mem_increase,
            max_sys_mem=max_sys_mem_consumption,
            max_sys_mem_increase=sys_mem_increase,
            prompt_idx=prompt_index,
        )

    def postprocess_output_info(
        self,
        generation_result: Any,
        iter_num: int,
        num_input_tokens: int,
        max_rss_mem_consumption: float,
        rss_mem_increase: float,
        max_sys_mem_consumption: float,
        sys_mem_increase: float,
        prompt_index: int,
        proc_id: int,
    ):
        result_md5_list = []
        video_data = generation_result.video.data
        for bs_idx in range(self.batch_size):
            frames = [Image.fromarray(frame) for frame in video_data[bs_idx]]
            llm_bench_utils.output_file.output_gen_video(
                frames,
                {"batch_size": self.batch_size, "model_name": self.model_name, "output_dir": self.output_dir},
                prompt_index,
                iter_num,
                bs_idx,
                proc_id,
                ".mp4",
                fps=self.frame_rate or DEFAULT_FRAME_RATE,
            )

        perf_metrics = generation_result.perf_metrics
        iter_data = gen_output_data.gen_iterate_data(
            iter_idx=iter_num,
            in_size=num_input_tokens * self.batch_size,
            infer_count=self.num_steps,
            gen_time=perf_metrics.get_generate_duration() / MS_PER_SEC,
            res_md5=result_md5_list,
            max_rss_mem=max_rss_mem_consumption,
            max_rss_mem_increase=rss_mem_increase,
            max_sys_mem=max_sys_mem_consumption,
            max_sys_mem_increase=sys_mem_increase,
            prompt_idx=prompt_index,
            output_repr=f"video:{self.width}x{self.height}@{self.num_frames}f",
        )

        metrics_print.print_metrics(
            iter_num,
            iter_data,
            warm_up=(iter_num == 0),
            batch_size=self.batch_size,
            stable_diffusion=perf_metrics,
            prompt_idx=prompt_index,
        )

        return iter_data, result_md5_list

    def run(self, input_param: dict, iter_num: int, prompt_index: int, proc_id: int, bench_hook) -> tuple[dict, list]:
        import openvino_genai

        set_seed(self.seed)

        input_args = collect_input_args(
            input_param,
            self.width,
            self.height,
            self.num_steps,
            self.num_frames,
            self.frame_rate,
            image_as_ov_tensor=self.genai,
        )
        input_token_size = self.get_input_tokens_num(input_param["prompt"])
        if input_param.get("negative_prompt"):
            input_token_size += self.get_input_tokens_num(input_param["negative_prompt"])

        org_num_steps = self.num_steps
        self.num_steps = input_args["num_inference_steps"]
        org_frame_rate = self.frame_rate
        self.frame_rate = input_args["frame_rate"]
        self.print_batch_size_info(iter_num, input_args)

        self.mem_consumption_meter.start(iter_num)
        generation_result = self.generate(
            input_param["prompt"], generator=openvino_genai.TorchGenerator(self.seed), **input_args
        )
        memory_metrics = self.mem_consumption_meter.iter_stop_and_collect_data(iter_num, dict_format=False)

        iter_data, _ = self.postprocess_output_info(
            generation_result,
            iter_num,
            input_token_size,
            *memory_metrics,
            prompt_index,
            proc_id,
        )

        self.num_steps = org_num_steps
        self.frame_rate = org_frame_rate
        return iter_data, []


def run_video_generation_benchmark(model_path, framework, device, args, num_iters, mem_consumption):
    # Build the prompt schedule via BenchPrompter, which:
    #   - reads and parses the video-generation prompt file (JSON or plain text)
    #   - honours args['prompt_index'] for selective benchmarking
    #   - handles both subsequent=False (iter-major) and subsequent=True
    #     (prompt-major) scheduling via a single unified iter_schedule() loop,
    #     replacing the previous collect_prompts_step + iteration_step pair.
    #
    # BEHAVIOUR FIX vs. previous releases: video generation used to schedule
    # through pipeline_utils.iteration_step, which interpreted --subsequent
    # INVERTED relative to its documentation and to every other task
    # (iteration_step ran subsequent=False as prompt-major). It was the only
    # task using iteration_step. Routing through iter_schedule() aligns video
    # generation with the documented flag semantics and all other tasks:
    #   --subsequent absent (False, default) -> interleave / iter-major
    #   --subsequent present (True)           -> subsequent / prompt-major
    # Per-(iteration, prompt) results are unchanged; only the run ORDER (and
    # thus report row order and any warm-up / cooldown / cache-state effects)
    # differs from older releases. Pass --subsequent to restore the previous
    # default video-generation ordering.
    prompter = BenchPrompter(args)
    prompt_idx_list = prompter.active_indices
    text_list = prompter.active_items

    mem_consumption.update_marker("model")

    if args.get("static_reshape", False):
        input_args = collect_input_args(
            text_list[0], args["width"], args["height"], args["num_steps"], args["num_frames"], args["frame_rate"]
        )
        args |= input_args

    pipe, tokenizer, pretrain_time, _, use_genai = FW_UTILS[framework].create_video_gen_model(
        model_path, device, mem_consumption, **args
    )
    iter_data_list = []

    log.info(
        f"Benchmarking iter nums(exclude warm-up): {num_iters}, "
        f"prompt nums: {len(text_list)}, prompt idx: {prompt_idx_list}"
    )

    if use_genai:
        video_gen_pipeline = TextToVideoGenAI(pipe, tokenizer, args, model_path, mem_consumption)
    else:
        stable_diffusion_hook = StableDiffusionHook()
        if framework == "ov":
            stable_diffusion_hook.init_custom_pipe(pipe)
        video_gen_pipeline = TextToVideoOptimum(
            pipe, tokenizer, args, model_path, mem_consumption, stable_diffusion_hook
        )

    mem_consumption.activate_cooldown("after model compilation")
    proc_id = os.getpid()
    iter_timestamp = model_utils.init_timestamp(num_iters, text_list, prompt_idx_list)
    for num, p_idx, prompt in prompter.iter_schedule(num_iters):
        mem_consumption.update_marker(f"step-{num}-{p_idx}")
        prefix = prompter.get_prefix(num, p_idx)
        prompt.introduce_in_stdout(num, prefix)
        iter_timestamp[num][p_idx]["start"] = datetime.datetime.now().isoformat()
        before = len(iter_data_list)
        iter_data, _ = video_gen_pipeline.run(prompt, num, p_idx, proc_id, None)
        iter_data_list.append(iter_data)
        prompt.stamp_repr(iter_data_list, before, args["batch_size"])
        iter_timestamp[num][p_idx]["end"] = datetime.datetime.now().isoformat()
        log.info(f"{prefix} start: {iter_timestamp[num][p_idx]['start']}, end: {iter_timestamp[num][p_idx]['end']}")

    metrics_print.print_average(iter_data_list, prompt_idx_list, args["batch_size"], False)
    return iter_data_list, pretrain_time, iter_timestamp

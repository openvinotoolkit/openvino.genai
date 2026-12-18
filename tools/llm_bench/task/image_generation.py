# -*- coding: utf-8 -*-
# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
import os
import time
import datetime
from PIL import Image
import hashlib
import logging as log
from transformers import set_seed
from llm_bench_utils.hook_forward import StableDiffusionHook
import llm_bench_utils
import llm_bench_utils.model_utils as model_utils
import llm_bench_utils.metrics_print as metrics_print
import llm_bench_utils.gen_output_data as gen_output_data
from llm_bench_utils.prompt_utils import get_image_prompt
from .pipeline_utils import collect_prompts_step
from transformers.image_utils import load_image
import openvino as ov
import numpy as np

FW_UTILS = {'pt': llm_bench_utils.pt_utils, 'ov': llm_bench_utils.ov_utils}

DEFAULT_INFERENCE_STEPS = 20
LCM_DEFAULT_INFERENCE_STEPS = 4
DEFAULT_IMAGE_WIDTH = 512
DEFAULT_IMAGE_HEIGHT = 512

stable_diffusion_hook = StableDiffusionHook()


def read_image(image_path: str, ov_tensor=True):
    pil_image = load_image(image_path).convert("RGB")
    if ov_tensor:
        image_data = np.array(pil_image)[None]
        return ov.Tensor(image_data)
    return pil_image


def collects_input_args(
    image_param,
    model_name,
    infer_count=None,
    height=None,
    width=None,
    callback=None,
    image_as_ov_tensor=True,
    multi_image=False,
):
    input_args = {}
    input_args["width"] = image_param.get('width', width or DEFAULT_IMAGE_WIDTH)
    input_args["height"] = image_param.get('height', height or DEFAULT_IMAGE_HEIGHT)
    if infer_count is None:
        input_args["num_inference_steps"] = image_param.get('steps', DEFAULT_INFERENCE_STEPS if 'lcm' not in model_name else LCM_DEFAULT_INFERENCE_STEPS)
    else:
        input_args["num_inference_steps"] = infer_count
    guidance_scale = image_param.get('guidance_scale', None)

    if guidance_scale is not None:
        input_args["guidance_scale"] = guidance_scale
    else:
        if 'turbo' in model_name:
            input_args["guidance_scale"] = 0.0
    if callback is not None:
        from openvino import get_version
        from packaging.version import parse

        version = model_utils.get_version_in_format_to_pars(get_version())
        is_callback_supported = parse(version) >= parse("2025.0.0")
        if is_callback_supported:
            input_args["callback"] = callback

    if image_param.get('media'):
        images = image_param['media'] if isinstance(image_param['media'], (list, tuple)) else [image_param['media']]
        initial_images_list = []
        for img in images:
            initial_images_list.append(read_image(img, image_as_ov_tensor))
        # BAGEL generates the frames that follow several input images
        input_args["image"] = (
            initial_images_list if multi_image and len(initial_images_list) > 1 else initial_images_list[0]
        )

    if image_param.get('mask_image', None):
        input_args["mask_image"] = read_image(image_param.get('mask_image'), image_as_ov_tensor)

    if image_param.get('strength'):
        input_args["strength"] = image_param['strength']

    if "num_frames" in image_param:
        input_args["num_frames"] = image_param["num_frames"]
    if "frame_labels" in image_param:
        input_args["frame_labels"] = image_param["frame_labels"]

    return input_args


def run_image_generation(image_param, num, image_id, pipe, args, iter_data_list, proc_id, mem_consumption, callback=None):
    set_seed(args['seed'])
    input_text = image_param['prompt']
    input_args = collects_input_args(image_param, args['model_name'], args["num_steps"],
                                     args.get("height"), args.get("width"), image_as_ov_tensor=False)
    out_str = f"Input params: Batch_size={args['batch_size']}, " \
              f"steps={input_args['num_inference_steps']}, width={input_args['width']}, height={input_args['height']}"
    if 'guidance_scale' in input_args:
        out_str += f", guidance_scale={input_args['guidance_scale']}"
    log.info(f"[{'warm-up' if num == 0 else num}][P{image_id}]{out_str}")

    result_md5_list = []
    mem_consumption.start(num)
    input_text_list = [input_text] * args['batch_size']
    if args.get("model_type") == "QwenImage21":
        tokenizer = pipe.processor.tokenizer
        if input_args.pop("strength", None) is not None:
            log.warning("Qwen-Image-2.1 does not support strength; ignoring it.")
        if "guidance_scale" in input_args:
            input_args["true_cfg_scale"] = input_args.pop("guidance_scale")
            input_args["negative_prompt"] = [""] * args["batch_size"]
    else:
        tokenizer = pipe.tokenizer
    input_data = tokenizer(input_text, return_tensors="pt")
    input_data.pop("token_type_ids", None)
    # Remove `token_type_ids` from inputs
    input_tokens = input_data['input_ids'] if 'input_ids' in input_data else input_data
    input_token_size = input_tokens[0].numel()
    if num == 0 and args["output_dir"] is not None:
        for bs_idx, in_text in enumerate(input_text_list):
            llm_bench_utils.output_file.output_image_input_text(in_text, args, image_id, bs_idx, proc_id)
    start = time.perf_counter()
    res = pipe(prompt=input_text_list, **input_args, num_images_per_prompt=args["batch_size"]).images
    end = time.perf_counter()
    generation_time = end - start
    memory_metrics = mem_consumption.iter_stop_and_collect_data(num)
    for bs_idx in range(args['batch_size']):
        rslt_img_fn = llm_bench_utils.output_file.output_gen_image(res[bs_idx], args, image_id, num, bs_idx, proc_id, '.png')
        result_md5_list.append(hashlib.md5(Image.open(rslt_img_fn).tobytes(), usedforsecurity=False).hexdigest())
    iter_data = gen_output_data.gen_iterate_data(
        iter_idx=num,
        in_size=input_token_size * args['batch_size'],
        infer_count=input_args["num_inference_steps"],
        gen_time=generation_time,
        res_md5=result_md5_list,
        prompt_idx=image_id,
        **memory_metrics,
    )
    iter_data_list.append(iter_data)
    metrics_print.print_metrics(
        num,
        iter_data,
        warm_up=(num == 0),
        stable_diffusion=stable_diffusion_hook,
        prompt_idx=image_id
    )
    metrics_print.print_generated(num, warm_up=(num == 0), generated=rslt_img_fn, prompt_idx=image_id)
    stable_diffusion_hook.clear_statistics()


def run_image_generation_genai(image_param, num, image_id, pipe, args, iter_data_list, proc_id, mem_consumption, callback=None):
    set_seed(args['seed'])
    input_text = image_param['prompt']
    input_token_size = callback.orig_tokenizer(input_text, return_tensors="pt").input_ids.numel()
    input_args = collects_input_args(
        image_param,
        args["model_name"],
        args["num_steps"],
        args.get("height"),
        args.get("width"),
        callback,
        multi_image=args.get("model_type") == "bagel",
    )
    if args.get("model_type") == "bagel" and "image" in input_args:
        # an edit or the next frames take the size of the input images
        if image_param.get("width") or image_param.get("height") or args.get("width") or args.get("height"):
            raise ValueError("BAGEL edits and frames take the size of the input images, width and height can't be set")
        input_args.pop("width")
        input_args.pop("height")
    if args.get("model_type") == "bagel":
        # BAGEL draws its noise from its own RandomState(rng_seed), set_seed() does not reach it
        input_args["rng_seed"] = args["seed"]
    size_str = (
        f"width={input_args['width']}, height={input_args['height']}"
        if "width" in input_args
        else "size of the input images"
    )
    out_str = f"Input params: Batch_size={args['batch_size']}, steps={input_args['num_inference_steps']}, {size_str}"
    if "guidance_scale" in input_args:
        out_str += f", guidance_scale={input_args['guidance_scale']}"
    log.info(f"[{'warm-up' if num == 0 else num}][P{image_id}] {out_str}")

    if args.get("static_reshape", False) and 'guidance_scale' in input_args:
        reshaped_gs = pipe.get_generation_config().guidance_scale
        new_gs = input_args['guidance_scale']
        if new_gs != reshaped_gs:
            log.warning(f"image generation pipeline was reshaped with guidance_scale={reshaped_gs}, but is being passed into generate() as {new_gs}")

    result_md5_list = []
    mem_consumption.start(num)
    input_text_list = [input_text] * args['batch_size']
    if num == 0 and args["output_dir"] is not None:
        for bs_idx, in_text in enumerate(input_text_list):
            llm_bench_utils.output_file.output_image_input_text(in_text, args, image_id, bs_idx, proc_id)
    callback.reset()

    if args.get("model_type") == "QwenImage21":
        if input_args.pop("strength", None) is not None:
            log.warning("The model does not support strength; ignoring it.")
        if input_args.get("guidance_scale", 1.0) > 1:
            input_args["negative_prompt"] = ""

    if (args['empty_lora'] and (pipe.get_generation_config().adapters is not None)):
        import openvino_genai
        input_args['adapters'] = openvino_genai.AdapterConfig()

    start = time.perf_counter()
    res = pipe.generate(input_text, **input_args, num_images_per_prompt=args['batch_size']).data
    end = time.perf_counter()
    callback.duration = end - start

    performance_metrics = None
    if hasattr(pipe, 'get_performance_metrics'):
        performance_metrics = pipe.get_performance_metrics()
    elif "callback" in input_args:
        performance_metrics = callback

    memory_metrics = mem_consumption.iter_stop_and_collect_data(num)
    # generated frames are told apart by their index in the file name, as the images of a batch
    name_args = {**args, "batch_size": res.shape[0]} if res.shape[0] > args["batch_size"] else args
    for bs_idx in range(res.shape[0]):
        image = Image.fromarray(res[bs_idx])
        rslt_img_fn = llm_bench_utils.output_file.output_gen_image(
            image, name_args, image_id, num, bs_idx, proc_id, ".png"
        )
        result_md5_list.append(hashlib.md5(Image.open(rslt_img_fn).tobytes(), usedforsecurity=False).hexdigest())
    generation_time = end - start
    iter_data = gen_output_data.gen_iterate_data(
        iter_idx=num,
        in_size=input_token_size * args['batch_size'],
        infer_count=input_args["num_inference_steps"],
        gen_time=generation_time,
        res_md5=result_md5_list,
        prompt_idx=image_id,
        **memory_metrics,
    )
    iter_data_list.append(iter_data)
    metrics_print.print_metrics(
        num,
        iter_data,
        warm_up=(num == 0),
        stable_diffusion=performance_metrics,
        prompt_idx=image_id
    )
    metrics_print.print_generated(num, warm_up=(num == 0), generated=rslt_img_fn, prompt_idx=image_id)
    stable_diffusion_hook.clear_statistics()


def run_image_generation_benchmark(model_path, framework, device, args, num_iters, mem_consumption):
    image_list, prompt_idx_list = collect_prompts_step(args, get_image_prompt)

    # If --static_reshape is specified, we need to get width, height, and guidance scale to drop into args
    # as genai's create_image_gen_model implementation will need those to reshape the pipeline before compile().
    if args.get("static_reshape", False):
        static_input_args = collects_input_args(image_list[0], args['model_name'], args["num_steps"],
                                                args.get("height"), args.get("width"), image_as_ov_tensor=False)
        args["height"] = static_input_args["height"]
        args["width"] = static_input_args["width"]
        if "guidance_scale" in static_input_args:
            args["guidance_scale"] = static_input_args["guidance_scale"]

    mem_consumption.update_marker("model")
    pipe, pretrain_time, use_genai, callback = FW_UTILS[framework].create_image_gen_model(model_path, device, mem_consumption, **args)
    iter_data_list = []

    if framework == "ov" and not use_genai:
        stable_diffusion_hook.new_text_encoder(pipe)
        stable_diffusion_hook.new_main_model(pipe)
        stable_diffusion_hook.new_vae_decoder(pipe)

    log.info(f'Benchmarking iter nums(exclude warm-up): {num_iters}, prompt nums: {len(image_list)}, prompt idx: {prompt_idx_list}')

    if use_genai:
        image_gen_fn = run_image_generation_genai
    else:
        image_gen_fn = run_image_generation

    # if num_iters == 0, just output warm-up data
    proc_id = os.getpid()
    mem_consumption.activate_cooldown("after model compilation")
    iter_timestamp = model_utils.init_timestamp(num_iters, image_list, prompt_idx_list)
    if args['subsequent'] is False:
        for num in range(num_iters + 1):
            for image_id, image_param in enumerate(image_list):
                p_idx = prompt_idx_list[image_id]
                mem_consumption.update_marker(f"step-{num}-{p_idx}")
                iter_timestamp[num][p_idx]['start'] = datetime.datetime.now().isoformat()
                image_gen_fn(image_param, num, prompt_idx_list[image_id], pipe, args, iter_data_list, proc_id, mem_consumption, callback)
                iter_timestamp[num][p_idx]['end'] = datetime.datetime.now().isoformat()
                prefix = '[warm-up]' if num == 0 else '[{}]'.format(num)
                log.info(f"{prefix}[P{p_idx}] start: {iter_timestamp[num][p_idx]['start']}, end: {iter_timestamp[num][p_idx]['end']}")
    else:
        for image_id, image_param in enumerate(image_list):
            p_idx = prompt_idx_list[image_id]
            for num in range(num_iters + 1):
                mem_consumption.update_marker(f"step-{num}-{image_id}")
                iter_timestamp[num][p_idx]['start'] = datetime.datetime.now().isoformat()
                image_gen_fn(image_param, num, p_idx, pipe, args, iter_data_list, proc_id, mem_consumption)
                iter_timestamp[num][p_idx]['end'] = datetime.datetime.now().isoformat()
                prefix = '[warm-up]' if num == 0 else '[{}]'.format(num)
                log.info(f"{prefix}[P{p_idx}] start: {iter_timestamp[num][p_idx]['start']}, end: {iter_timestamp[num][p_idx]['end']}")

    metrics_print.print_average(iter_data_list, prompt_idx_list, args['batch_size'], False)
    return iter_data_list, pretrain_time, iter_timestamp

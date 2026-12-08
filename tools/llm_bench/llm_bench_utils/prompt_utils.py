# -*- coding: utf-8 -*-
# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0


import io
import os
import numpy as np
from PIL import Image
import logging as log
import librosa
from transformers.image_utils import load_image
from .model_utils import get_param_from_file, resolve_media_file_path
from .parse_json_data import parse_text_json_data, parse_vlm_json_data, parse_image_json_data, parse_video_json_data
from pathlib import Path
import openvino as ov
import math
import cv2


def _get_text_to_speech_prompts_from_json(output_data_list, prompt_file_list):
    text_list = []
    for json_data in output_data_list:
        if not isinstance(json_data, dict):
            raise RuntimeError("== text_to_speech prompt data must be a JSON object ==")
        if "prompt" not in json_data or json_data["prompt"] == "":
            raise RuntimeError("== key word 'prompt' does not exist or should not be empty string ==")

        prompt_data = {"prompt": json_data["prompt"]}
        for param in [
            "speech_language",
            "speech_voice",
            "speech_instruct",
            "speech_ref_audio",
            "speech_ref_text",
        ]:
            if param in json_data:
                prompt_data[param] = json_data[param]

        if "speech_ref_audio" in prompt_data and prompt_file_list:
            prompt_data["speech_ref_audio"] = resolve_media_file_path(
                prompt_data["speech_ref_audio"], prompt_file_list[0]
            )
        text_list.append(prompt_data)
    return text_list


def _dataset_image(value):
    if isinstance(value, dict):
        # Not decoded datasets.Image value: {"bytes": ..., "path": ...}
        if value.get("bytes"):
            return Image.open(io.BytesIO(value["bytes"]))
        return value["path"]
    if isinstance(value, (str, Image.Image)):
        return value
    raise RuntimeError(f"== Unsupported image value type in dataset: {type(value)} ==")


def get_dataset_samples(args):
    from datasets import load_dataset

    columns = args["dataset_columns"]
    log.info(
        f"Read {args['dataset_samples']} samples from dataset {args['dataset']} "
        f"(subset: {args['dataset_subset']}, split: {args['dataset_split']}, columns: {columns}, "
        f"seed: {args['dataset_seed']}) in streaming mode"
    )
    dataset = load_dataset(args["dataset"], name=args["dataset_subset"], split=args["dataset_split"], streaming=True)
    if args["dataset_seed"] is not None:
        dataset = dataset.shuffle(seed=args["dataset_seed"])

    samples = []
    for sample in dataset.take(args["dataset_samples"]):
        missing = [column for column in columns.values() if column not in sample]
        if missing:
            raise RuntimeError(f"== Column(s) {missing} do not exist in dataset {args['dataset']}: {list(sample)} ==")
        data = {"prompt": sample[columns["prompt"]]}
        if sample.get(columns.get("media")) is not None:
            data["media"] = _dataset_image(sample[columns["media"]])
        samples.append(data)
    return samples


def get_text_prompt(args):
    if args.get("dataset"):
        return [sample["prompt"] for sample in get_dataset_samples(args)]
    text_list = []
    output_data_list, is_json_data = get_param_from_file(args, 'prompt')
    if is_json_data is True:
        if args.get("task") == "text_to_speech":
            text_list.extend(_get_text_to_speech_prompts_from_json(output_data_list, args.get("prompt_file")))
        else:
            text_param_list = parse_text_json_data(output_data_list)
            if len(text_param_list) > 0:
                for text in text_param_list:
                    text_list.append(text)
    else:
        text_list.append(output_data_list[0])
    return text_list


def print_video_frames_number_and_convert_to_tensor(func):
    def inner(video_path, decim_frames, genai_flag):
        log.info(f"Input video file: {video_path}")
        if decim_frames is not None:
            log.info(f"Requested to reduce into {decim_frames} frames")
        out_frames = func(video_path, decim_frames)
        log.info(f"Final frames number: {len(out_frames)}")
        log.info(f"First frame shape: {out_frames[0].shape}")
        log.info(f"First frame dtype: {out_frames[0].dtype}")
        if genai_flag:
            return ov.Tensor(out_frames)
        return np.array(out_frames)
    return inner


@print_video_frames_number_and_convert_to_tensor
def make_video_tensor(video_path, decim_frames=None):
    assert os.path.exists(video_path), f"no input video file: {video_path}"
    cap = cv2.VideoCapture(str(video_path))

    output_frames = []
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(frame_rgb)

            np_img_array = np.array(pil_image)
            log.debug(f"Video shape: {np_img_array.shape}")
            log.debug(f"Video dtype: {np_img_array.dtype}")
            output_frames.append(np_img_array)
    finally:
        cap.release()

    if not output_frames:
        raise ValueError(f"No decodable frames in video: {video_path}")

    if not decim_frames:
        log.info(f"Video decim: no-set: {decim_frames}: skip")
        return output_frames

    # decimation procedure
    # decim_frames is required max frame number if positive
    # or decimation factor if negative
    # e.g. if input frames number is 100 and decim_fames = 5:
    #         then number of processed frames are: 0, 20, 40, 60, 80
    #      if input frames number is 100 and decim_fames = -5:
    #         then number of processed frames are: 0, 5, 10, 15, 20, ...

    decim_frames = int(decim_frames)
    if decim_frames > 0:
        if len(output_frames) <= decim_frames:
            log.info(f"Video decim: too short to decim: crop: {decim_frames}")
            return list(output_frames[:decim_frames])
        decim_factor_f = float(len(output_frames)) / decim_frames
        decim_factor = int(math.ceil(decim_factor_f))
    else:
        decim_factor = -decim_frames
    log.info(f"Video decim factor: {decim_factor}")
    if decim_factor >= 2:
        return list(output_frames[::decim_factor])
    log.info("Video decim: too large decim factor: skip")
    return output_frames


def load_image_genai(image_path):
    pil_image = load_image(image_path)
    image_data = np.array(pil_image)[None]
    return ov.Tensor(image_data)


def load_audio_genai(audio_path):
    # GenAI pipelines expect a 16 kHz mono waveform tensor.
    audio_data, _ = librosa.load(audio_path, sr=16000, mono=True)
    return ov.Tensor(audio_data.astype(np.float32))


def load_audio_optimum(audio_path):
    # Preserve the native rate and pass it to processors that accept sampling-rate metadata.
    return librosa.load(audio_path, sr=None, mono=True)


def extract_prompt_data(inputs, required_frames, genai_flag):
    prompts, images, videos, audios = [], [], [], []

    def _normalize_to_list(value):
        if value is None:
            return []
        if isinstance(value, (list, tuple)):
            return list(value)
        return [value]

    if not isinstance(inputs, (list, tuple, set)):
        inputs = [inputs]
    for input_data in inputs:
        for video_item in _normalize_to_list(input_data.get("video")):
            entry = Path(video_item)
            if entry.is_dir():
                for filename in sorted(entry.iterdir()):
                    video_tensor = make_video_tensor(filename, required_frames, genai_flag)
                    videos.append(video_tensor)
            else:
                video_tensor = make_video_tensor(entry, required_frames, genai_flag)
                videos.append(video_tensor)

        func_load_image = load_image_genai if genai_flag else load_image
        for media_item in _normalize_to_list(input_data.get("media")):
            if isinstance(media_item, Image.Image):
                # Images decoded by Hugging Face datasets
                images.append(func_load_image(media_item))
                continue
            entry = Path(media_item)
            if entry.is_dir():
                for file in sorted(entry.iterdir()):
                    img = func_load_image(str(file))
                    images.append(img)
            else:
                img = func_load_image(media_item)
                images.append(img)

        if input_data.get("audio") is not None:
            func_load_audio = load_audio_genai if genai_flag else load_audio_optimum
            for audio_item in _normalize_to_list(input_data.get("audio")):
                audios.append(func_load_audio(str(audio_item)))
        prompts.append(input_data.get("prompt", ""))
    return prompts, images, videos, audios


def get_vlm_prompt(args):
    if args.get("dataset"):
        return get_dataset_samples(args)
    vlm_file_list = []

    def _resolve_media_path(vlm_input_item, prompt_file_path):
        for media_key in ["media", "video", "audio"]:
            if media_key in vlm_input_item and vlm_input_item[media_key] is not None:
                if isinstance(vlm_input_item[media_key], list):
                    vlm_input_item[media_key] = [
                        resolve_media_file_path(item, prompt_file_path) for item in vlm_input_item[media_key]
                    ]
                elif vlm_input_item[media_key] is not None:
                    vlm_input_item[media_key] = resolve_media_file_path(vlm_input_item[media_key], prompt_file_path)

    output_data_list, is_json_data = get_param_from_file(args, ["video", "media", "prompt"])
    if is_json_data:
        vlm_param_list = parse_vlm_json_data(output_data_list)
        if len(vlm_param_list) > 0:
            for vlm_file in vlm_param_list:
                if isinstance(vlm_file, list):
                    for chat_iter in vlm_file:
                        _resolve_media_path(chat_iter, args["prompt_file"][0])
                else:
                    _resolve_media_path(vlm_file, args["prompt_file"][0])
                vlm_file_list.append(vlm_file)
    else:
        vlm_file_list.append(output_data_list)
    return vlm_file_list


def get_text_embed_prompt(args):
    output_data_list, is_json_data = get_param_from_file(args, ["video", "media", "prompt"])
    if not is_json_data:
        return [output_data_list[0]]

    result = []
    for vlm_file in parse_vlm_json_data(output_data_list, optional_prompt=True):
        if args["prompt_file"] and "media" in vlm_file:
            vlm_file["media"] = resolve_media_file_path(vlm_file.get("media"), args["prompt_file"][0])
        if args["prompt_file"] and "video" in vlm_file:
            vlm_file["video"] = resolve_media_file_path(vlm_file.get("video"), args["prompt_file"][0])
        result.append(vlm_file)
    return result


def get_image_prompt(args):
    input_image_list = []

    input_key = ["prompt"]
    if args.get("task") == args["use_case"].TASK["inpainting"]["name"] or (
        (args.get("media") or args.get("images")) and args.get("mask_image")
    ):
        input_key = ["media", "mask_image", "prompt"]
    elif args.get("task") == args["use_case"].TASK["img2img"]["name"] or args.get("media") or args.get("images"):
        input_key = ["media", "prompt"]

    output_data_list, is_json_data = get_param_from_file(args, input_key)
    if is_json_data is True:
        image_param_list = parse_image_json_data(output_data_list)
        if len(image_param_list) > 0:
            for image_data in image_param_list:
                if args["prompt_file"] is not None and len(args["prompt_file"]) > 0:
                    image_data["media"] = resolve_media_file_path(image_data.get("media"), args["prompt_file"][0])
                    image_data["mask_image"] = resolve_media_file_path(
                        image_data.get("mask_image"), args["prompt_file"][0]
                    )
                input_image_list.append(image_data)
    else:
        input_image_list.append(output_data_list[0])
    if args.get("strength") is not None:
        for image_data in input_image_list:
            image_data.setdefault("strength", args["strength"])
    return input_image_list


def get_video_gen_prompt(args):
    input_list = []
    input_key = ["prompt", "negative_prompt"]
    if args.get("task") == "image-to-video":
        input_key = ["media", "prompt", "negative_prompt"]
    output_data_list, is_json_data = get_param_from_file(args, input_key)
    if is_json_data is True:
        media_param_list = parse_video_json_data(output_data_list)
        if len(media_param_list) > 0:
            for text in media_param_list:
                if args["prompt_file"] is not None and len(args["prompt_file"]) > 0 and "media" in text:
                    text["media"] = resolve_media_file_path(text.get("media"), args["prompt_file"][0])
                input_list.append(text)
    else:
        input_list.append(output_data_list[0])
    return input_list

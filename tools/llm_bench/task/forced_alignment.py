# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
import datetime
import hashlib
import json
import logging as log
import time
from pathlib import Path

import llm_bench_utils
import llm_bench_utils.gen_output_data as gen_output_data
import llm_bench_utils.metrics_print as metrics_print
import llm_bench_utils.model_utils as model_utils
from wrappers.forced_aligner import SAMPLE_RATE

FW_UTILS = {"pt": llm_bench_utils.pt_utils, "ov": llm_bench_utils.ov_utils}
DEFAULT_LANGUAGE = "English"


def get_alignment_inputs(args):
    """Read [{"media": audio, "text": transcript, "language": language}, ...] from --prompt_file or --media/--prompt."""
    if args.get("prompt_file"):
        prompt_files = args["prompt_file"]
        if args.get("media") is not None or args.get("prompt") is not None:
            raise RuntimeError("== --media/--prompt and --prompt_file should not exist together ==")
    elif args.get("media") is None and args.get("prompt") is None:
        prompt_files = [str(Path(__file__).resolve().parents[1] / "prompts" / "forced_alignment_default.jsonl")]
        log.info(f"Default forced alignment prompt file is used: {prompt_files[0]}")
    else:
        if not args.get("media") or not args.get("prompt"):
            raise RuntimeError("== Forced alignment requires both --media (audio) and --prompt (transcript) ==")
        return [{"media": args["media"], "text": args["prompt"], "language": args.get("speech_language")}]

    inputs = []
    for prompt_file in prompt_files:
        if not prompt_file.endswith(".jsonl"):
            raise RuntimeError(f"== The prompt file: {prompt_file} is not a .jsonl file ==")
        with open(prompt_file, "r", encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue
                data = json.loads(line)
                for key in ("media", "text"):
                    if not data.get(key):
                        raise RuntimeError(f"== key word '{key}' does not exist or is empty in {prompt_file} ==")
                media = model_utils.resolve_media_file_path(data["media"], prompt_file)
                inputs.append({"media": media, "text": data["text"], "language": data.get("language")})
    return inputs


def run_forced_alignment(input_param, args, md5_list, iter_data_list):
    aligner = input_param["aligner"]
    num = input_param["iter_idx"]
    prompt_idx = input_param["prompt_idx"]
    audio = input_param["audio"]
    audio_duration = input_param["audio_duration"]
    transcript = input_param["transcript"]
    language = input_param["language"]
    mem_consumption = input_param["mem_consumption"]

    mem_consumption.start(num)
    start = time.perf_counter()
    words = aligner.align(audio, transcript, language)
    generation_time = time.perf_counter() - start
    memory_metrics = mem_consumption.iter_stop_and_collect_data(num)

    result = json.dumps(words, ensure_ascii=False)
    result_md5_list = [hashlib.new("md5", result.encode(), usedforsecurity=False).hexdigest()]
    md5_list[num][prompt_idx] = result_md5_list

    rtf = generation_time / audio_duration if audio_duration > 0 else -1
    iter_data = gen_output_data.gen_iterate_data(
        iter_idx=num,
        out_size=len(words),
        gen_time=generation_time,
        res_md5=result_md5_list,
        prompt_idx=prompt_idx,
        **memory_metrics,
    )
    iter_data["audio_duration_s"] = audio_duration
    iter_data["rtf"] = rtf
    iter_data_list.append(iter_data)

    prefix = f"[{'warm-up' if num == 0 else num}][P{prompt_idx}]"
    log.info(
        f"{prefix} Audio duration: {audio_duration:.2f}s, Output size: {len(words)} words, "
        f"Alignment Time: {generation_time * 1000:.2f}ms, RTF: {rtf:.4f}"
    )
    metrics_print.print_memory_info(num, iter_data, prompt_idx=prompt_idx)
    log.info(f"{prefix} Result MD5:{result_md5_list}")

    if num == 0 or (num > 0 and md5_list[num - 1][prompt_idx] != result_md5_list):
        if num > 0:
            log.warning(
                f"{prefix}'s md5 {result_md5_list} is different from md5 of the {num - 1} iteration "
                f"{md5_list[num - 1][prompt_idx]}"
            )
        metrics_print.print_unicode(
            f"{prefix} Alignment: " + ", ".join(f"{text} [{start:.2f}s-{end:.2f}s]" for text, start, end in words)
        )
        if num > 0 and args["devices"].lower().startswith("cpu"):
            assert result_md5_list == md5_list[num - 1][prompt_idx]


def print_average(iter_data_list, prompt_idx_list):
    measured = [data for data in iter_data_list if data["iteration"] > 0]
    if not measured:
        return
    log.info("<<< Warm-up iteration is excluded. >>>")
    log.info(f"[Total] Iterations: {len({data['iteration'] for data in measured})}")
    for prompt_idx in prompt_idx_list:
        prompt_iters = [data for data in measured if data["prompt_idx"] == prompt_idx]
        if not prompt_iters:
            continue
        avg_time = sum(data["generation_time"] for data in prompt_iters) / len(prompt_iters)
        audio_duration = prompt_iters[0]["audio_duration_s"]
        rtf = sum(data["rtf"] for data in prompt_iters) / len(prompt_iters)
        log.info(
            f"[Average] P[{prompt_idx}] Audio duration: {audio_duration:.2f}s, "
            f"Output size: {prompt_iters[0]['output_size']} words, "
            f"Alignment Time: {avg_time * 1000:.2f}ms, RTF: {rtf:.4f}"
        )


def run_forced_alignment_benchmark(model_path, framework, device, args, num_iters, mem_consumption):
    if args["batch_size"] != 1:
        raise RuntimeError("== Forced alignment supports only --batch_size 1 ==")
    inputs = get_alignment_inputs(args)
    if args["prompt_index"] is None:
        prompt_idx_list = list(range(len(inputs)))
    else:
        invalid = [i for i in args["prompt_index"] if not 0 <= i < len(inputs)]
        if invalid:
            raise RuntimeError(f"== --prompt_index {invalid} out of range for {len(inputs)} forced alignment inputs ==")
        prompt_idx_list = list(args["prompt_index"])
    if len(prompt_idx_list) == 0:
        raise RuntimeError("==Failure forced alignment input list is empty ==")
    log.info(
        f"Benchmarking iter nums(exclude warm-up): {num_iters}, input nums: {len(inputs)}, input idx: {prompt_idx_list}"
    )

    mem_consumption.update_marker("model")
    aligner, pretrain_time, _ = FW_UTILS[framework].create_forced_alignment_model(
        model_path, device, mem_consumption, **args
    )
    audios = {idx: model_utils.read_wav(inputs[idx]["media"], SAMPLE_RATE) for idx in prompt_idx_list}
    # Convert to the backend input type outside of the timed region.
    durations = {idx: len(audio) / SAMPLE_RATE for idx, audio in audios.items()}
    audios = {idx: aligner.prepare_audio(audio) for idx, audio in audios.items()}
    md5_list = {num: {} for num in range(num_iters + 1)}
    iter_timestamp = model_utils.init_timestamp(num_iters, [inputs[idx] for idx in prompt_idx_list], prompt_idx_list)
    input_param = {"aligner": aligner, "mem_consumption": mem_consumption}
    iter_data_list = []

    mem_consumption.activate_cooldown("after model compilation")
    for num in range(num_iters + 1):
        for prompt_idx in prompt_idx_list:
            mem_consumption.update_marker(f"step-{num}-{prompt_idx}")
            input_param.update(
                iter_idx=num,
                prompt_idx=prompt_idx,
                audio=audios[prompt_idx],
                audio_duration=durations[prompt_idx],
                transcript=inputs[prompt_idx]["text"],
                language=inputs[prompt_idx]["language"] or args.get("speech_language") or DEFAULT_LANGUAGE,
            )
            iter_timestamp[num][prompt_idx]["start"] = datetime.datetime.now().isoformat()
            run_forced_alignment(input_param, args, md5_list, iter_data_list)
            iter_timestamp[num][prompt_idx]["end"] = datetime.datetime.now().isoformat()
            prefix = "[warm-up]" if num == 0 else f"[{num}]"
            log.info(
                f"{prefix}[P{prompt_idx}] start: {iter_timestamp[num][prompt_idx]['start']}, "
                f"end: {iter_timestamp[num][prompt_idx]['end']}"
            )
    print_average(iter_data_list, prompt_idx_list)

    return iter_data_list, pretrain_time, iter_timestamp

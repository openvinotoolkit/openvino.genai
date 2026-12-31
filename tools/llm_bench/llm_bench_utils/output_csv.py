# -*- coding: utf-8 -*-
# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
import csv
import numpy as np
import copy
from pathlib import Path
import llm_bench_utils.output_json as output_json
from llm_bench_utils.gen_output_data import (
    SD_ITER_DATA_KEYS,
    SD_MODELS,
    get_end_to_end_token_throughput,
    get_sd_throughput,
    get_latency_samples,
)
from llm_bench_utils.memory_monitor import MemThreadHandler, MemoryUnit

SD_CSV_COLUMNS = {
    "sd_acceptance_rate": "sd_acceptance_rate(%)",
    "sd_miss_rate": "sd_miss_rate(%)",
    "sd_draft_processed_tokens": "sd_draft_processed_tokens",
    "sd_draft_candidate_tokens": "sd_draft_candidate_tokens",
    "sd_accepted_tokens": "sd_accepted_tokens",
    "sd_rejected_tokens": "sd_rejected_tokens",
    "sd_draft_to_main_duration_ratio": "sd_draft_to_main_duration_ratio",
    "sd_main_first_token_latency": "sd_main_1st_latency(ms)",
    "sd_main_other_tokens_avg_latency": "sd_main_2nd_avg_latency(ms)",
    "sd_draft_first_token_latency": "sd_draft_1st_latency(ms)",
    "sd_draft_other_tokens_avg_latency": "sd_draft_2nd_avg_latency(ms)",
}
SD_THROUGHPUT_CSV_COLUMNS = {model: f"sd_{model}_2nd_token_throughput(tokens/s)" for model in SD_MODELS}


def output_comments(result, use_case, writer, include_sd_metrics=False):
    for key in result.keys():
        result[key] = ""
    writer.writerow(result)

    comment_list = []
    if use_case == "text_gen" or use_case == "code_gen" or use_case == "text_gen_chat":
        comment_list.append("input_size: Input token size")
        comment_list.append("output_size: Text/Code generation models: generated text token size")
        comment_list.append("infer_count: Limit the Text/Code generation models' output token size")
        comment_list.append("latency: Text/Code generation models: ms/token. Output token size / generation time")
        comment_list.append(
            "1st_latency: Text/Code generation models: First token latency (ms). "
            "For Text generation in chat mode it is normalized by input_size (ms/input_token)."
        )
        comment_list.append("2nd_avg_latency: Text/Code generation models: Other tokens (exclude first token) latency")
        comment_list.append(
            "1st_infer_latency: Text/Code generation models: First inference latency i.e. prefill time (ms). "
            "For Text generation in chat mode it is normalized by input_size (ms/input_token)."
        )
        comment_list.append(
            "2nd_infer_avg_latency: Text/Code generation models: Other inferences (exclude first inference) latency"
        )
        comment_list.append("result_md5: MD5 of generated text")
        comment_list.append("prompt_idx: Index of prompts")
        comment_list.append("chat_idx: Index of chats")
    elif use_case == "image_gen":
        comment_list.append("infer_count: Tex2Image models' Inference(or Sampling) step size")
        comment_list.append("1st_latency: First step latency of unet")
        comment_list.append("2nd_avg_latency: Other steps latency of unet(exclude first step)")
        comment_list.append("1st_infer_latency: Same as 1st_latency")
        comment_list.append("2nd_infer_avg_latency: Same as 2nd_avg_latency")
        comment_list.append("prompt_idx: Index of prompts")
    elif use_case == "ldm_super_resolution":
        comment_list.append("infer_count: Tex2Image models' Inference(or Sampling) step size")
        comment_list.append("1st_latency: First step latency of unet")
        comment_list.append("2nd_avg_latency: Other steps latency of unet(exclude first step)")
        comment_list.append("1st_infer_latency: Same as 1st_latency")
        comment_list.append("2nd_infer_avg_latency: Same as 2nd_avg_latency")
        comment_list.append("prompt_idx: Image Index")
    comment_list.append("tokenization_time: Tokenizer encode time")
    comment_list.append("detokenization_time: Tokenizer decode time")
    if use_case == "text_to_speech":
        comment_list.append(
            "tts_output_duration(s): Generated audio duration in seconds (output_size / tts_sample_rate(hz))"
        )
        comment_list.append("tts_sample_rate(hz): Generated audio sample rate in Hz")
        comment_list.append("tts_rtf: Real-time factor for TTS (generation_time / tts_output_duration(s))")
    if include_sd_metrics:
        comment_list.append(
            "sd_acceptance_rate(%)/sd_miss_rate(%): Speculative decoding: share of draft candidate tokens "
            "accepted/rejected by the main model"
        )
        comment_list.append("sd_draft_processed_tokens: Speculative decoding: tokens processed by the draft model")
        comment_list.append(
            "sd_draft_candidate_tokens/sd_accepted_tokens/sd_rejected_tokens: Speculative decoding: "
            "draft candidate tokens and tokens accepted/rejected by the main model"
        )
        comment_list.append(
            "sd_draft_to_main_duration_ratio: Speculative decoding: draft to main model inference duration ratio"
        )
        comment_list.append(
            "sd_main_1st_latency/sd_main_2nd_avg_latency/sd_main_2nd_token_throughput: Speculative decoding: "
            "main model first token latency (TTFT), other tokens latency (TPOT) and its throughput"
        )
        comment_list.append(
            "sd_draft_1st_latency/sd_draft_2nd_avg_latency/sd_draft_2nd_token_throughput: Speculative decoding: "
            "draft model first token latency (TTFT), other tokens latency (TPOT) and its throughput"
        )
    comment_list.append("pretrain_time: Total time of load model and compile model")
    comment_list.append(
        "generation_time: Time for one interaction. (e.g. The duration of  answering one question or generating one picture)"
    )
    comment_list.append(
        "iteration=0: warm-up; iteration=avg: average (exclude warm-up);iteration=mini: minimum value (exclude warm-up);"
        "iteration=median: median value (exclude warm-up);"
    )
    comment_list.append("max_rss_mem/max_sys_mem: max rss/system memory consumption during iteration;")
    comment_list.append(
        "max_increase_rss_mem/max_increase_sys_mem: max increase of rss/system memory during iteration;"
    )
    comment_list.append("initial_rss_mem/initial_sys_mem: rss/system memory state at start;")
    comment_list.append(
        "compile_max_rss_mem/compile_max_sys_mem: max rss/system memory consumption on compilation phase;"
    )
    comment_list.append(
        "compile_max_increase_rss_mem/compile_max_increase_sys_mem: max increase of rss/system memory on compilation phase;"
    )

    for comments in comment_list:
        result["iteration"] = comments
        writer.writerow(result)


def output_avg_min_median(iter_data_list, include_tts_metrics=False, include_sd_metrics=False):
    latency_keys = (
        "first_token_latency",
        "other_tokens_avg_latency",
        "first_token_infer_latency",
        "other_tokens_infer_avg_latency",
    )
    # In chat mode prompt_idx is the turn inside a chat, so the same prompt_idx
    # appears in every chat. Group by (chat_idx, prompt_idx) to keep chats apart.
    input_keys = list(dict.fromkeys((data.get("chat_idx", ""), data["prompt_idx"]) for data in iter_data_list))
    result = {}
    for input_key in input_keys:
        chat_idx, prompt_idx = input_key
        same_prompt_datas = []
        for iter_data in iter_data_list:
            if (
                iter_data.get("chat_idx", "") == chat_idx
                and iter_data["prompt_idx"] == prompt_idx
                and iter_data["iteration"] > 0
            ):
                same_prompt_datas.append(iter_data)
        key_word = [
            "input_size",
            "infer_count",
            "generation_time",
            "output_size",
            "latency",
            *latency_keys,
            "tokenization_time",
            "detokenization_time",
            "throughput_token_count",
        ]
        if include_tts_metrics:
            key_word.extend(["tts_output_duration_s", "tts_sample_rate", "tts_rtf"])
        if include_sd_metrics:
            key_word.extend(SD_ITER_DATA_KEYS)
        if len(same_prompt_datas) > 0:
            iters_idx = ["avg", "mini", "median"]
            result[input_key] = [copy.deepcopy(same_prompt_datas[0]) for i in range(3)]
            for i in range(len(iters_idx)):
                result[input_key][i]["iteration"] = iters_idx[i]
            # output_repr describes one generated output: kept in the summary rows
            # only when every iteration produced the same one
            if len({data.get("output_repr", "") for data in same_prompt_datas}) > 1:
                for data in result[input_key]:
                    data["output_repr"] = ""
            for key in key_word:
                values = []
                for prompt in same_prompt_datas:
                    if key in prompt and prompt[key] != "":
                        values.append(prompt[key])
                if key in latency_keys:
                    values = get_latency_samples(values)
                if len(values) > 0:
                    result[input_key][0][key] = np.mean(values)
                    result[input_key][1][key] = np.min(values)
                    result[input_key][2][key] = np.median(values)
            rates = [
                data["end_to_end_token_throughput"]
                for data in same_prompt_datas
                if "end_to_end_token_throughput" in data
            ]
            for data in result[input_key]:
                data.pop("end_to_end_token_throughput", None)
            if len(rates) > 0:
                result[input_key][0]["end_to_end_token_throughput"] = get_end_to_end_token_throughput(same_prompt_datas)
                result[input_key][1]["end_to_end_token_throughput"] = np.min(rates)
                result[input_key][2]["end_to_end_token_throughput"] = np.median(rates)
    return result


def gen_data_to_csv(
    result: dict,
    iter_data: dict,
    pretrain_time: int,
    iter_timestamp: dict,
    memory_data_collector: MemThreadHandler | None,
    mem_unit: MemoryUnit,
    include_tts_metrics: bool = False,
    include_e2e_throughput: bool = False,
    first_latency_unit: str = "ms",
    include_sd_metrics: bool = False,
):
    generation_time = iter_data["generation_time"]
    latency = iter_data["latency"]
    first_latency = iter_data["first_token_latency"]
    other_latency = iter_data["other_tokens_avg_latency"]
    first_token_infer_latency = iter_data["first_token_infer_latency"]
    other_token_infer_latency = iter_data["other_tokens_infer_avg_latency"]
    rss_mem = iter_data["max_rss_mem_consumption"]
    sys_mem = iter_data["max_sys_mem_consumption"]
    rss_mem_increase = iter_data["max_rss_mem_increase"]
    sys_mem_increase = iter_data["max_sys_mem_increase"]
    token_time = iter_data["tokenization_time"]
    detoken_time = iter_data["detokenization_time"]
    tts_output_duration = iter_data.get("tts_output_duration_s", "")
    tts_sample_rate = iter_data.get("tts_sample_rate", "")
    tts_rtf = iter_data.get("tts_rtf", "")
    result["iteration"] = str(iter_data["iteration"])
    result["pretrain_time(s)"] = pretrain_time
    result["input_size"] = iter_data["input_size"]
    result["infer_count"] = iter_data["infer_count"]
    result["generation_time(s)"] = round(generation_time, 5) if generation_time != "" else generation_time
    result["output_size"] = iter_data["output_size"]
    result["output_repr"] = iter_data.get("output_repr", "")  # symmetric with prompt_repr
    result["latency(ms)"] = round(latency, 5) if latency != "" else latency
    result["result_md5"] = iter_data["result_md5"]
    if first_latency < 0:
        result[f"1st_latency({first_latency_unit})"] = "NA"
    else:
        result[f"1st_latency({first_latency_unit})"] = round(first_latency, 5) if first_latency != "" else first_latency
    if other_latency < 0:
        result["2nd_avg_latency(ms)"] = "NA"
    else:
        result["2nd_avg_latency(ms)"] = round(other_latency, 5) if other_latency != "" else other_latency
    if first_token_infer_latency < 0:
        result[f"1st_infer_latency({first_latency_unit})"] = "NA"
    else:
        result[f"1st_infer_latency({first_latency_unit})"] = (
            round(first_token_infer_latency, 5) if first_token_infer_latency != "" else first_token_infer_latency
        )
    if other_token_infer_latency < 0:
        result["2nd_infer_avg_latency(ms)"] = "NA"
    else:
        result["2nd_infer_avg_latency(ms)"] = (
            round(other_token_infer_latency, 5) if other_token_infer_latency != "" else other_token_infer_latency
        )
    result[f"max_rss_mem({mem_unit.value})"] = round(rss_mem, 5) if rss_mem != "" else rss_mem
    result[f"max_sys_mem({mem_unit.value})"] = round(sys_mem, 5) if sys_mem != "" else sys_mem
    result[f"max_increase_rss_mem({mem_unit.value})"] = (
        round(rss_mem_increase, 5) if rss_mem_increase != "" else rss_mem_increase
    )
    result[f"max_increase_sys_mem({mem_unit.value})"] = (
        round(sys_mem_increase, 5) if sys_mem_increase != "" else sys_mem_increase
    )
    result["prompt_idx"] = iter_data["prompt_idx"]
    chat_idx = iter_data.get("chat_idx", "")
    result["chat_idx"] = chat_idx
    result["prompt_repr"] = iter_data.get("prompt_repr", "")
    result["tokenization_time"] = round(token_time, 5) if token_time != "" else token_time
    result["detokenization_time"] = round(detoken_time, 5) if detoken_time != "" else detoken_time
    if include_tts_metrics:
        result["tts_output_duration(s)"] = (
            round(tts_output_duration, 5) if tts_output_duration != "" else tts_output_duration
        )
        result["tts_sample_rate(hz)"] = int(tts_sample_rate) if tts_sample_rate != "" else tts_sample_rate
        result["tts_rtf"] = round(tts_rtf, 5) if tts_rtf != "" else tts_rtf
    if include_e2e_throughput:
        result["throughput_token_count"] = iter_data.get("throughput_token_count", "")
        e2e_throughput = iter_data.get("end_to_end_token_throughput")
        result["end_to_end_token_throughput(tokens/s)"] = (
            round(e2e_throughput, 5) if e2e_throughput is not None else "NA"
        )
    if include_sd_metrics:
        for key, column in SD_CSV_COLUMNS.items():
            value = iter_data.get(key, "")
            result[column] = round(value, 5) if value != "" else value
        # Throughput is derived from the row latency so avg/mini/median rows stay consistent with it
        for model, column in SD_THROUGHPUT_CSV_COLUMNS.items():
            sd_throughput = get_sd_throughput(iter_data.get(f"sd_{model}_other_tokens_avg_latency"))
            result[column] = round(sd_throughput, 5) if sd_throughput is not None else ""
    input_idx = chat_idx if chat_idx != "" else iter_data["prompt_idx"]
    result["start"], result["end"] = output_json.get_timestamp(iter_data["iteration"], input_idx, iter_timestamp)
    result |= output_json.get_pre_gen_memory_data(memory_data_collector, print_unit=mem_unit)
    result.pop("compile_max_share_rss_mem", None)
    result.pop("compile_max_share_sys_mem", None)


def write_result(
    report_file,
    model,
    framework,
    device,
    model_args,
    iter_data_list,
    pretrain_time,
    model_precision,
    iter_timestamp,
    memory_data_collector,
):
    mem_unit = MemThreadHandler.DEF_MEM_UNIT
    if memory_data_collector.mth:
        mem_unit = memory_data_collector.mth.memory_unit
    include_tts_metrics = model_args["use_case"].task == "text_to_speech"
    include_e2e_throughput = any("throughput_token_count" in iter_data for iter_data in iter_data_list)
    include_sd_metrics = any("sd_accepted_tokens" in iter_data for iter_data in iter_data_list)
    first_latenct_unit = (
        "ms/token" if model_args["use_case"].task in ["text_gen_chat", "visual_text_gen_chat"] else "ms"
    )
    header = [
        "iteration",
        "model",
        "framework",
        "device",
        "pretrain_time(s)",
        f"initial_sys_mem({mem_unit.value})",
        f"initial_rss_mem({mem_unit.value})",
        f"compile_max_rss_mem({mem_unit.value})",
        f"compile_max_sys_mem({mem_unit.value})",
        f"compile_max_increase_rss_mem({mem_unit.value})",
        f"compile_max_increase_sys_mem({mem_unit.value})",
        "input_size",
        "infer_count",
        "generation_time(s)",
        "output_size",
        "latency(ms)",
        f"1st_latency({first_latenct_unit})",
        "2nd_avg_latency(ms)",
        "precision",
        f"max_rss_mem({mem_unit.value})",
        f"max_sys_mem({mem_unit.value})",
        f"max_increase_rss_mem({mem_unit.value})",
        f"max_increase_sys_mem({mem_unit.value})",
        "prompt_idx",
        "chat_idx",
        f"1st_infer_latency({first_latenct_unit})",
        "2nd_infer_avg_latency(ms)",
        "num_beams",
        "batch_size",
        "tokenization_time",
        "detokenization_time",
        "result_md5",
        "start",
        "end",
    ]
    if include_tts_metrics:
        header.extend(
            [
                "tts_output_duration(s)",
                "tts_sample_rate(hz)",
                "tts_rtf",
            ]
        )
    if include_e2e_throughput:
        header.extend(["throughput_token_count", "end_to_end_token_throughput(tokens/s)"])
    # appended last, so the positions of all the columns before them are unchanged
    header.extend(["prompt_repr", "output_repr"])
    if include_sd_metrics:
        header.extend([*SD_CSV_COLUMNS.values(), *SD_THROUGHPUT_CSV_COLUMNS.values()])
    out_file = Path(report_file)

    if len(iter_data_list) > 0:
        with open(out_file, "w+", newline="") as f:
            writer = csv.DictWriter(f, header)
            writer.writeheader()
            result = {}
            result["model"] = model
            result["framework"] = framework
            result["device"] = device
            result["pretrain_time(s)"] = round(pretrain_time, 5)
            result["precision"] = model_precision
            result["num_beams"] = model_args["num_beams"]
            result["batch_size"] = model_args["batch_size"]
            for i in range(len(iter_data_list)):
                iter_data = iter_data_list[i]
                pre_time = "" if i > 0 else result["pretrain_time(s)"]
                mem_data_collector = None if i > 0 else memory_data_collector
                gen_data_to_csv(
                    result,
                    iter_data,
                    pre_time,
                    iter_timestamp,
                    mem_data_collector,
                    mem_unit,
                    include_tts_metrics,
                    include_e2e_throughput,
                    first_latency_unit=first_latenct_unit,
                    include_sd_metrics=include_sd_metrics,
                )
                writer.writerow(result)

            res_data = output_avg_min_median(iter_data_list, include_tts_metrics, include_sd_metrics)

            for key in res_data.keys():
                for data in res_data[key]:
                    gen_data_to_csv(
                        result,
                        data,
                        "",
                        iter_timestamp,
                        None,
                        mem_unit,
                        include_tts_metrics,
                        include_e2e_throughput,
                        first_latency_unit=first_latenct_unit,
                        include_sd_metrics=include_sd_metrics,
                    )
                    writer.writerow(result)
            output_comments(result, model_args["use_case"].task, writer, include_sd_metrics)

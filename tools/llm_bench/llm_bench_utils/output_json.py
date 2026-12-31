# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import json
from llm_bench_utils.gen_output_data import (
    SD_ITER_DATA_KEYS,
    SD_MODELS,
    get_end_to_end_token_throughput,
    get_sd_throughput,
    get_latency_samples,
)
from llm_bench_utils.memory_monitor import MemoryUnit, MemThreadHandler


def estimate_throughput(latency, bs, ms=True):
    try:
        if latency > 0:
            factor = 1000.0 if ms else 1.0
            return round(int(bs) * factor / latency, 5)
    except ValueError:
        return None
    return None


def write_result(report_file, model, framework, device, model_args, iter_data_list, pretrain_time, model_precision, iter_timestamp, memory_data_collector):
    metadata = {'model': model, 'framework': framework, 'device': device, 'precision': model_precision,
                'num_beams': model_args['num_beams'], 'batch_size': model_args['batch_size']}
    result = []
    total_iters = len(iter_data_list)
    for i in range(total_iters):
        iter_data = iter_data_list[i]
        latency = iter_data["latency"]
        generation_time = iter_data["generation_time"]
        first_latency = iter_data["first_token_latency"]
        other_latency = iter_data["other_tokens_avg_latency"]
        first_token_infer_latency = iter_data["first_token_infer_latency"]
        other_token_infer_latency = iter_data["other_tokens_infer_avg_latency"]

        # optional metrics
        tokenization_time = iter_data.get("tokenization_time")
        detokenization_time = iter_data.get("detokenization_time")
        tts_output_duration = iter_data.get("tts_output_duration_s")
        tts_sample_rate = iter_data.get("tts_sample_rate")
        tts_rtf = iter_data.get("tts_rtf")
        max_rss_mem = iter_data.get("max_rss_mem_consumption")
        max_sys_mem = iter_data.get("max_sys_mem_consumption")
        rss_mem_increase = iter_data.get("max_rss_mem_increase")
        sys_mem_increase = iter_data.get("max_sys_mem_increase")
        rss_mem_share = iter_data.get("max_rss_mem_share")
        sys_mem_share = iter_data.get("max_sys_mem_share")

        result_md5 = []
        for idx_md5 in range(len(iter_data["result_md5"])):
            result_md5.append(iter_data["result_md5"][idx_md5])

        prompt_idx = iter_data.get("prompt_idx", "")
        chat_idx = iter_data.get("chat_idx", "")

        input_idx = chat_idx if chat_idx != "" else prompt_idx
        timestamp_start, timestamp_end = get_timestamp(iter_data["iteration"], input_idx, iter_timestamp)

        if first_token_infer_latency:
            first_token_infer_latency = round(first_token_infer_latency, 5)
        if other_token_infer_latency:
            other_token_infer_latency = round(other_token_infer_latency, 5)
        if tokenization_time:
            tokenization_time = round(tokenization_time, 5)
        if detokenization_time:
            detokenization_time = round(detokenization_time, 5)
        if generation_time:
            generation_time = round(generation_time, 5)
        res_data = {
            "iteration": iter_data["iteration"],
            "input_size": iter_data["input_size"],
            "infer_count": iter_data["infer_count"],
            "output_size": iter_data["output_size"],
            # output_repr: compact output summary, symmetric with prompt_repr
            # ("text:<N>w" for text outputs, media dimensions for
            # image/video/audio).
            "output_repr": iter_data.get("output_repr", ""),
            "generation_time": generation_time,
            "latency": round(latency, 5) if latency != "" else latency,
            "first_latency": round(first_latency, 5) if first_latency != "" else first_latency,
            "second_avg_latency": round(other_latency, 5) if other_latency != "" else other_latency,
            "first_infer_latency": first_token_infer_latency,
            "second_infer_avg_latency": other_token_infer_latency,
            "tokenization_time": tokenization_time,
            "detokenization_time": detokenization_time,
            "prompt_idx": prompt_idx,
            "chat_idx": chat_idx,
            "prompt_repr": iter_data.get("prompt_repr", ""),
            "result_md5": result_md5,
            "start": timestamp_start,
            "end": timestamp_end,
        }

        if tts_output_duration is not None and tts_output_duration != "":
            res_data["tts_output_duration"] = round(tts_output_duration, 5)
        if tts_sample_rate is not None and tts_sample_rate != "":
            res_data["tts_sample_rate"] = int(tts_sample_rate)
        if tts_rtf is not None and tts_rtf != "":
            res_data["tts_rtf"] = round(tts_rtf, 5)
        if "throughput_token_count" in iter_data:
            res_data["throughput_token_count"] = iter_data["throughput_token_count"]
        if "end_to_end_token_throughput" in iter_data:
            res_data["end_to_end_token_throughput"] = round(iter_data["end_to_end_token_throughput"], 5)

        if max_rss_mem:
            res_data["max_rss_mem"] = round(max_rss_mem, 5)
        if max_sys_mem:
            res_data["max_sys_mem"] = round(max_sys_mem, 5)
        if rss_mem_increase:
            res_data["max_increase_rss_mem"] = round(rss_mem_increase, 5)
        if sys_mem_increase:
            res_data["max_increase_sys_mem"] = round(sys_mem_increase, 5)
        if rss_mem_share:
            res_data["max_share_rss_mem"] = round(rss_mem_share, 3)
        if sys_mem_share:
            res_data["max_share_sys_mem"] = round(sys_mem_share, 3)

        second_token_throughput = estimate_throughput(other_latency, model_args["batch_size"])
        if second_token_throughput:
            res_data["second_token_throughput"] = second_token_throughput

        for key in SD_ITER_DATA_KEYS:
            value = iter_data.get(key, "")
            if value != "":
                res_data[key] = round(value, 5)
        for model in SD_MODELS:
            sd_throughput = get_sd_throughput(res_data.get(f"sd_{model}_other_tokens_avg_latency"))
            if sd_throughput is not None:
                res_data[f"sd_{model}_second_token_throughput"] = round(sd_throughput, 5)
        result.append(res_data)

    latency_keys = (
        "first_latency",
        "second_avg_latency",
        "first_infer_latency",
        "second_infer_avg_latency",
    )
    keys_to_average = [
        "generation_time",
        "latency",
        *latency_keys,
        "tokenization_time",
        "detokenization_time",
        "tts_output_duration",
        "tts_rtf",
        "sd_acceptance_rate",
        "sd_miss_rate",
        "sd_draft_to_main_duration_ratio",
        "sd_main_first_token_latency",
        "sd_main_other_tokens_avg_latency",
        "sd_draft_first_token_latency",
        "sd_draft_other_tokens_avg_latency",
    ]
    results_averaged = {}
    for key in keys_to_average:
        values = []
        for entry in result:
            if entry["iteration"] == 0:
                continue
            value = entry.get(key, "")
            if value != "" and value is not None:
                values.append(value)
        if len(values) > 0:
            if key in latency_keys:
                values = get_latency_samples(values) or values
            results_averaged[key] = round(sum(values) / len(values), 5)

    if "second_avg_latency" in results_averaged:
        avg_2nd_tokens_latency = results_averaged.get("second_avg_latency")
        second_token_throughput = estimate_throughput(avg_2nd_tokens_latency, model_args["batch_size"])
        if second_token_throughput:
            results_averaged["second_token_throughput"] = second_token_throughput

    for model in SD_MODELS:
        sd_throughput = get_sd_throughput(results_averaged.get(f"sd_{model}_other_tokens_avg_latency"))
        if sd_throughput is not None:
            results_averaged[f"sd_{model}_second_token_throughput"] = round(sd_throughput, 5)

    end_to_end_token_throughput = get_end_to_end_token_throughput(iter_data_list)
    if end_to_end_token_throughput is not None:
        results_averaged["end_to_end_token_throughput"] = round(end_to_end_token_throughput, 5)

    output_result = {'metadata': metadata,
                     'perfdata': {'compile_time': pretrain_time,
                                  'results': result} | get_pre_gen_memory_data(memory_data_collector)}
    if len(results_averaged) > 0:
        output_result['perfdata']['results_averaged'] = results_averaged

    with open(report_file, 'w') as outfile:
        json.dump(output_result, outfile, indent=4)


def get_pre_gen_memory_data(memory_data_collector: MemThreadHandler | None, print_unit: MemoryUnit | None = None):
    no_info = MemThreadHandler.MEMORY_NOT_COLLECTED
    suffix = f"({MemThreadHandler.DEF_MEM_UNIT.value})"
    if print_unit is not None:
        suffix = f"({print_unit.value})"
    data = {
        f"initial_sys_mem{suffix}": no_info,
        f"initial_rss_mem{suffix}": no_info,
        f"compile_max_rss_mem{suffix}": no_info,
        f"compile_max_sys_mem{suffix}": no_info,
        f"compile_max_increase_rss_mem{suffix}": no_info,
        f"compile_max_increase_sys_mem{suffix}": no_info,
    }
    if not memory_data_collector:
        return data

    data = data | memory_data_collector.get_initial_mem_data(print_unit)
    data = data | memory_data_collector.get_compilation_mem_data(print_unit)
    return data


def get_timestamp(iter_idx, prompt_idx, iter_timestamp):
    timestamp_start = ''
    timestamp_end = ''
    if iter_idx in iter_timestamp.keys():
        if prompt_idx in iter_timestamp[iter_idx].keys():
            timestamp_start = iter_timestamp[iter_idx][prompt_idx]['start']
            timestamp_end = iter_timestamp[iter_idx][prompt_idx]['end']

    return timestamp_start, timestamp_end

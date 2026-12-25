# -*- coding: utf-8 -*-
# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Speculative decoding metrics stored in iter_data, they are present only for speculative decoding pipelines
SD_ITER_DATA_KEYS = (
    "sd_acceptance_rate",
    "sd_miss_rate",
    "sd_draft_processed_tokens",
    "sd_draft_candidate_tokens",
    "sd_accepted_tokens",
    "sd_rejected_tokens",
    "sd_draft_to_main_duration_ratio",
    "sd_main_first_token_latency",
    "sd_main_other_tokens_avg_latency",
    "sd_draft_first_token_latency",
    "sd_draft_other_tokens_avg_latency",
)
# Models of speculative decoding pipeline, their latencies are stored in iter_data as sd_<model>_* keys
SD_MODELS = ("main", "draft")


def get_sd_throughput(other_tokens_latency):
    """Speculative decoding model 2nd tokens throughput (tokens/s) from its average other tokens latency (ms/token)."""
    if other_tokens_latency == "" or other_tokens_latency is None or other_tokens_latency <= 0:
        return None
    return 1000 / other_tokens_latency


def gen_sd_iterate_data(sd_metric):
    # None and -1 mark values which can not be calculated, iter_data uses "" for them
    def available(value):
        return "" if value is None or value < 0 else value

    main_metric = sd_metric["main_model"]
    draft_metric = sd_metric["draft_model"]
    return {
        "sd_acceptance_rate": available(sd_metric["acceptance_rate"]),
        "sd_miss_rate": available(sd_metric["miss_rate"]),
        "sd_draft_processed_tokens": sd_metric["draft_processed_tokens"],
        "sd_draft_candidate_tokens": available(sd_metric["draft_candidate_tokens"]),
        "sd_accepted_tokens": sd_metric["num_accepted"],
        "sd_rejected_tokens": available(sd_metric["rejected_tokens"]),
        "sd_draft_to_main_duration_ratio": available(sd_metric["draft_to_main_inference_duration_ratio"]),
        "sd_main_first_token_latency": available(main_metric["ttft"]),
        "sd_main_other_tokens_avg_latency": available(main_metric["tpot"]),
        "sd_draft_first_token_latency": available(draft_metric["ttft"]),
        "sd_draft_other_tokens_avg_latency": available(draft_metric["tpot"]),
    }


def gen_iterate_data(
    iter_idx="",
    in_size="",
    infer_count="",
    out_size="",
    gen_time="",
    latency="",
    res_md5="",
    max_rss_mem="",
    max_rss_mem_increase="",
    max_rss_mem_share="",
    max_sys_mem="",
    max_sys_mem_increase="",
    max_sys_mem_share="",
    prompt_idx="",
    tokenization_time=[],
    mm_embeddings_preparation_time="",
    chat_idx="",
    sd_metric=None,
):
    iter_data = {}
    iter_data["iteration"] = iter_idx
    iter_data["input_size"] = in_size
    iter_data["infer_count"] = infer_count
    iter_data["output_size"] = out_size
    iter_data["generation_time"] = gen_time
    iter_data["latency"] = latency
    iter_data["result_md5"] = res_md5
    iter_data["first_token_latency"] = -1
    iter_data["other_tokens_avg_latency"] = -1
    iter_data["first_token_infer_latency"] = -1
    iter_data["other_tokens_infer_avg_latency"] = -1
    iter_data["max_rss_mem_consumption"] = max_rss_mem
    iter_data["max_rss_mem_increase"] = max_rss_mem_increase
    iter_data["max_rss_mem_share"] = max_rss_mem_share
    iter_data["max_sys_mem_consumption"] = max_sys_mem
    iter_data["max_sys_mem_increase"] = max_sys_mem_increase
    iter_data["max_sys_mem_share"] = max_sys_mem_share
    iter_data["prompt_idx"] = prompt_idx
    iter_data["tokenization_time"] = tokenization_time[0] if len(tokenization_time) > 0 else ""
    iter_data["detokenization_time"] = tokenization_time[1] if len(tokenization_time) > 1 else ""
    iter_data["mm_embeddings_preparation_time"] = mm_embeddings_preparation_time
    iter_data["chat_idx"] = chat_idx
    if sd_metric is not None:
        iter_data.update(gen_sd_iterate_data(sd_metric))
    return iter_data


def get_latency_samples(values):
    # Negative values indicate that no latency was measured.
    return [value for value in values if value is not None and value != "" and value >= 0]


def get_end_to_end_token_throughput(iter_data_list):
    measured = [data for data in iter_data_list if data["iteration"] != 0 and "end_to_end_token_throughput" in data]
    total_time = sum(data["generation_time"] for data in measured)
    if total_time > 0:
        return sum(data["throughput_token_count"] for data in measured) / total_time
    return None


def embed_iterate_data(
    iter_idx="",
    in_size="",
    infer_count="",
    total_time="",
    latency="",
    available_mem="",
    max_rss_mem="",
    max_rss_mem_increase="",
    max_rss_mem_share="",
    max_sys_mem="",
    max_sys_mem_increase="",
    max_sys_mem_share="",
    prompt_idx="",
    tokenization_time=[],
):
    iter_data = {}
    iter_data["iteration"] = iter_idx
    iter_data["input_size"] = in_size
    iter_data["infer_count"] = infer_count
    iter_data["generation_time"] = total_time
    iter_data["latency"] = latency
    iter_data["first_token_latency"] = -1
    iter_data["other_tokens_avg_latency"] = -1
    iter_data["first_token_infer_latency"] = -1
    iter_data["other_tokens_infer_avg_latency"] = -1
    iter_data["available_mem"] = available_mem
    iter_data["max_rss_mem_consumption"] = max_rss_mem
    iter_data["max_rss_mem_increase"] = max_rss_mem_increase
    iter_data["max_rss_mem_share"] = max_rss_mem_share
    iter_data["max_sys_mem_consumption"] = max_sys_mem
    iter_data["max_sys_mem_increase"] = max_sys_mem_increase
    iter_data["max_sys_mem_share"] = max_sys_mem_share
    iter_data["prompt_idx"] = prompt_idx
    iter_data["tokenization_time"] = tokenization_time[0] if len(tokenization_time) > 0 else ""
    iter_data["detokenization_time"] = ""
    iter_data["result_md5"] = ""
    iter_data["output_size"] = ""
    return iter_data

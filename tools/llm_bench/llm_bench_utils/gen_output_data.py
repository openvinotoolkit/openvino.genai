# -*- coding: utf-8 -*-
# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import re

# CJK / kana characters: one word each (these languages don't separate words with spaces).
_CJK = r"\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
# A word: letters/digits (Unicode-aware, no underscore, no CJK), optionally joined
# by an apostrophe or hyphen ("don't", "state-of-the-art" -> 1 word).
_WORD_RE = re.compile(rf"[{_CJK}]|[^\W_{_CJK}]+(?:['’\-][^\W_{_CJK}]+)*")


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


def count_words(text):
    """Number of words in *text*, as shown by the ``text:<N>w`` reprs.

    Punctuation is not a word, whether attached ("Hello,") or standalone
    (" - "), and every CJK / kana character counts as one word.
    """
    return len(_WORD_RE.findall(text)) if text else 0


def text_output_repr(text, text_tokens=None):
    """Size summary of a generated *text* output, e.g. ``"text:42w/57t"``.

    Mirrors the input-side text repr produced by ``BenchPrompt._repr``
    (``prompt_repr``) so ``output_repr`` and ``prompt_repr`` read the same way:
    text as a word count (``w`` suffix, see :func:`count_words`) plus, when
    known, its token count (``/<M>t`` suffix); media as dimensions (the
    media-generating tasks pass their own ``output_repr`` such as
    ``"image:512x512"``). *text_tokens* is the number of tokens the pipeline
    generated for *text*, reused from the generation result so the output is
    not tokenized again; ``None`` drops the suffix. Returns ``"empty"`` when the
    output decodes to an empty string — e.g. a broken model whose generated
    tokens all decode to nothing — so it is not mistaken for missing data.
    Text with no words but some characters (``"..."``, whitespace only) is
    ``"text:0w/<M>t"``.

    Callers pass the single generated string they also report elsewhere (the
    first batch element) with its own token count, matching ``prompt_repr``,
    which likewise describes one item rather than the whole batch — so the
    token count is not comparable with ``output_size``, which is batch-total.
    """
    if not text:
        return "empty"
    n = count_words(text)
    return f"text:{n}w/{text_tokens}t" if text_tokens is not None else f"text:{n}w"


def video_output_repr(frames):
    """Size summary of one generated video, e.g. ``"video:640x480@16f"``.

    Read from the frames themselves (PIL images, or an ``(N, H, W, C)`` array):
    a prompt file entry may set its own width / height / num_frames, so the
    CLI values are not the size of every video.
    """
    if len(frames) == 0:
        return "video:0x0@0f"
    first = frames[0]
    height, width = first.shape[:2] if hasattr(first, "shape") else first.size[::-1]
    return f"video:{width}x{height}@{len(frames)}f"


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
    output_repr="",
    in_text_tokens="",
    sd_metric=None,
):
    iter_data = {}
    iter_data["iteration"] = iter_idx
    iter_data["input_size"] = in_size
    # input_text_tokens: tokenized length of a prompt without multiplication on batch_size
    iter_data["input_text_tokens"] = in_text_tokens if in_text_tokens is not None else ""
    iter_data["infer_count"] = infer_count
    iter_data["output_size"] = out_size
    # output_repr: compact summary of the generated output, symmetric with
    # prompt_repr. Text tasks pass "text:<N>w/<M>t" words and tokens (via
    # text_output_repr); media tasks pass their own dimensions string
    # (e.g. "image:512x512"). "empty" for a generated text with nothing in it;
    # "" when no output applies.
    iter_data["output_repr"] = output_repr or ""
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
    output_repr="",
    in_text_tokens="",
):
    iter_data = {}
    iter_data["iteration"] = iter_idx
    iter_data["input_size"] = in_size
    # input_text_tokens: tokenized length of one query-document pair, rendered
    # into prompt_repr as "text:<N>w/<M>t" (rerankers; empty for embeddings).
    iter_data["input_text_tokens"] = in_text_tokens if in_text_tokens is not None else ""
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
    # Empty for embeddings (no generated output); rerankers pass the number of
    # ranked documents returned, e.g. "docs:2" (the input document count is in
    # prompt_repr).
    iter_data["output_repr"] = output_repr or ""
    return iter_data

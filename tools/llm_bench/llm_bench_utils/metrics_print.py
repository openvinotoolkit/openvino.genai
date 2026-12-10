# -*- coding: utf-8 -*-
# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
import logging as log
import sys
from llm_bench_utils.gen_output_data import SD_MODELS, get_end_to_end_token_throughput, get_sd_throughput

MAX_INPUT_TXT_IN_LOG = 1024


def print_metrics(
    iter_num,
    iter_data,
    tms=None,
    tms_infer=None,
    warm_up=False,
    stable_diffusion=None,
    tokenization_time=None,
    batch_size=1,
    prompt_idx=-1,
    whisper=None,
    text_emb=None,
    latency_unit=None,
    tts=None,
    cb_metric=None,
    text_rerank=None,
    whisper_genai=None,
    chat_idx=None,
    prefill_time=None,
    sd_metric=None,
    tts_audio=None,
):
    iter_str = str(iter_num)
    if warm_up:
        iter_str = 'warm-up'
    output_str = ''
    latency_unit = 'token' if latency_unit is None else latency_unit
    is_chat_mode = chat_idx is not None
    chat_str = f"[C{chat_idx}]" if is_chat_mode else ""
    prefix = f"[{iter_str}]{chat_str}[P{prompt_idx}]"
    if batch_size > 1:
        latency_unit = '{}{}s'.format(batch_size, latency_unit)
    if iter_data['input_size'] != '':
        output_str += 'Input token size: {}, '.format(iter_data['input_size'])
    if iter_data.get('output_size', '') != '':
        if tts_audio is not None:
            output_str += "Output size: {} samples ({:.2f}s @ {}Hz), ".format(
                tts_audio["samples"],
                tts_audio["duration_s"],
                tts_audio["sample_rate"],
            )
        else:
            output_str += "Output size: {}, ".format(iter_data["output_size"])
    if iter_data["infer_count"] != "":
        output_str += "Infer count: {}, ".format(iter_data["infer_count"])
    if tokenization_time:
        output_str += 'Tokenization Time: {:.2f}ms, '.format(tokenization_time[0])
        if len(tokenization_time) > 1:
            output_str += 'Detokenization Time: {:.2f}ms, '.format(tokenization_time[1])
    if iter_data.get('mm_embeddings_preparation_time', '') != '':
        output_str += ' Multimodal Embeddings Preparation Time: {:.2f}ms, '.format(iter_data['mm_embeddings_preparation_time'])
    if iter_data.get('generation_time', '') != '':
        output_str += 'Generation Time: {:.2f}s, '.format(iter_data['generation_time'])
    if "end_to_end_token_throughput" in iter_data:
        output_str += "End-to-end token throughput: {:.2f} tokens/s, ".format(iter_data["end_to_end_token_throughput"])
    if tts_audio is not None:
        output_str += "RTF: {}, ".format(f"{tts_audio['rtf']:.4f}" if tts_audio["rtf"] >= 0 else "N/A")
    if prefill_time and prefill_time != "":
        output_str += "Prefill Time: {:.2f}ms, ".format(prefill_time)
    if iter_data.get("total_time", "") != "":
        output_str += "Total Time: {:.4f}s, ".format(iter_data["total_time"])
    if iter_data["latency"] != "":
        output_str += "Latency: {:.4f} ms/{}".format(iter_data["latency"], latency_unit)
    if output_str != "":
        output_str = " ".join([prefix, output_str])
        log.info(output_str)
    if tms is not None:
        iter_data["first_token_latency"] = tms[0] * 1000 if len(tms) > 0 else -1
        if is_chat_mode and len(tms) > 0 and iter_data["input_size"] != "" and int(iter_data["input_size"]) > 0:
            iter_data["first_token_latency"] /= iter_data["input_size"]
        iter_data["other_tokens_avg_latency"] = sum(tms[1:]) / (len(tms) - 1) * 1000 if len(tms) > 1 else -1
        first_token_latency = (
            "NA" if iter_data["first_token_latency"] == -1 else f"{iter_data['first_token_latency']:.2f}"
        )
        # in chat model prompts can be different from iteration to iteration, so we need to calculate latency per token
        first_token_latency += f" ms/{latency_unit}" if is_chat_mode else " ms"
        other_token_latency = 'NA' if iter_data['other_tokens_avg_latency'] == -1 else f"{iter_data['other_tokens_avg_latency']:.2f} ms/{latency_unit}"
        if text_emb is not None:
            log.info(
                f"{prefix} First iteration latency: {first_token_latency}, "
                f'other iterations latency: {other_token_latency}, len of input tokens: {iter_data["input_size"]} * {batch_size}',
            )
        elif text_rerank is not None:
            log.info(
                f"{prefix} First iteration latency: {first_token_latency}, "
                f'other iteration latency: {other_token_latency}, len of input tokens: {iter_data["input_size"]}, '
                f'texts number: {text_rerank.get("texts_num", -1)}',
            )
        else:
            log.info(
                f"{prefix} First token latency: {first_token_latency}, "
                f'other tokens latency: {other_token_latency}, len of input tokens: {iter_data["input_size"]} * {batch_size}',
            )
        if len(tms) == 0:
            log.warning(f'{prefix} No hook data output for first token latency and other tokens latency')
    if tms_infer is not None:
        iter_data["first_token_infer_latency"] = tms_infer[0] * 1000 if len(tms_infer) > 0 else -1
        if is_chat_mode and len(tms_infer) > 0 and iter_data["input_size"] != "" and int(iter_data["input_size"]) > 0:
            iter_data["first_token_infer_latency"] /= iter_data["input_size"]
        iter_data["other_tokens_infer_avg_latency"] = (
            sum(tms_infer[1:]) / (len(tms_infer) - 1) * 1000 if len(tms_infer) > 1 else -1
        )
        first_infer_latency = (
            "NA" if iter_data["first_token_infer_latency"] == -1 else f"{iter_data['first_token_infer_latency']:.2f}"
        )
        # in chat model prompts can be different from iteration to iteration, so we need to calculate latency per token
        first_infer_latency += f" ms/{latency_unit}" if is_chat_mode else " ms"
        other_infer_latency = 'NA' if iter_data['other_tokens_infer_avg_latency'] == -1 else f"{iter_data['other_tokens_infer_avg_latency']:.2f} ms/infer"
        log.info(
            f'{prefix} First infer latency: {first_infer_latency}, '
            f'other infers latency: {other_infer_latency}, inference count: {len(tms_infer)}',
        )
        if len(tms_infer) == 0:
            log.warning(f'{prefix} No hook data output for first infer latency and other infers latency')
    if cb_metric and "avg_cache_usage" in cb_metric and "max_cache_usage" in cb_metric:
        log.info(
            f'Running average of the KV cache usage {cb_metric["avg_cache_usage"]:.2f}%, '
            f'max KV cache usage: {cb_metric["max_cache_usage"]:.2f}%',
        )
    if sd_metric:
        sd_str = f"{prefix} Speculative decoding: draft tokens processed: {sd_metric['draft_processed_tokens']}, "
        if sd_metric["draft_candidate_tokens"] is not None:
            sd_str += f"draft candidate tokens: {sd_metric['draft_candidate_tokens']}, "
        sd_str += f"accepted by main model: {sd_metric['num_accepted']}, "
        if sd_metric["rejected_tokens"] is not None:
            sd_str += f"rejected by main model: {sd_metric['rejected_tokens']}, "
        acceptance = "NA" if sd_metric["acceptance_rate"] is None else f"{sd_metric['acceptance_rate']:.2f}%"
        miss = "NA" if sd_metric["miss_rate"] is None else f"{sd_metric['miss_rate']:.2f}%"
        sd_str += f"acceptance rate: {acceptance}, miss rate: {miss}"
        if sd_metric["draft_to_main_inference_duration_ratio"] is not None:
            sd_str += (
                f", draft to main inference duration ratio: {sd_metric['draft_to_main_inference_duration_ratio']:.2f}"
            )
        log.info(sd_str)
        print_sd_per_model_metrics(prefix, "main model", sd_metric["main_model"])
        print_sd_per_model_metrics(prefix, "draft model", sd_metric["draft_model"])
    if stable_diffusion is not None:
        print_stable_diffusion_infer_latency(iter_str, iter_data, stable_diffusion, prompt_idx)
    if whisper is not None:
        print_whisper_infer_latency(iter_str, whisper, prompt_idx)
    if whisper_genai is not None:
        print_asr_genai_latency(iter_str, whisper_genai, prompt_idx)
    if tts is not None:
        print_tts_latency(iter_str, tts, prompt_idx)
    print_memory_info(iter_num, iter_data, chat_idx, prompt_idx)
    if iter_data.get('result_md5', '') != '':
        log.info(f"{prefix} Result MD5:{iter_data['result_md5']}")


def print_sd_per_model_metrics(prefix, model_name, model_metric):
    # -1 marks a value that cannot be calculated, for example TTST of a single iteration generation
    def format_value(key, unit):
        return "NA" if model_metric[key] == -1 else f"{model_metric[key]:.2f} {unit}"

    log.info(
        f"{prefix} Speculative decoding {model_name}: "
        f"generate duration: {model_metric['generate_duration']:.2f} ms, "
        f"First token latency: {format_value('ttft', 'ms')}, "
        f"second token latency: {format_value('ttst', 'ms')}, "
        f"other token latency: {format_value('tpot', 'ms/token')}, "
        f"first infer latency: {format_value('first_infer_latency', 'ms')}, "
        f"other infers latency: {format_value('other_infers_avg_latency', 'ms/infer')}, "
        f"throughput: {format_value('throughput', 'tokens/s')}, "
        f"generated tokens: {model_metric['num_generated_tokens']}, "
        f"inference count: {model_metric['infer_count']}",
    )


def print_average_tts(iter_data_list, prompt_idx_list):
    if len(iter_data_list) <= 1:
        # 1st iteration is the warm-up iteration
        return

    measured_iterations = {
        data.get("iteration") for data in iter_data_list if data.get("iteration") not in ("", None, 0)
    }
    total_iters = len(measured_iterations)
    if total_iters <= 0:
        return

    avg_lines = []
    for prompt_idx in prompt_idx_list:
        prompt_iters = [
            data for data in iter_data_list if data["iteration"] > 0 and data.get("prompt_idx") == prompt_idx
        ]
        if len(prompt_iters) == 0:
            continue

        generation_times = [data["generation_time"] for data in prompt_iters if data.get("generation_time", "") != ""]
        output_samples = [data["output_size"] for data in prompt_iters if data.get("output_size", "") != ""]
        output_durations = [
            data["tts_output_duration_s"] for data in prompt_iters if data.get("tts_output_duration_s", "") != ""
        ]

        avg_gen_time = sum(generation_times) / len(generation_times) if len(generation_times) > 0 else -1
        avg_samples = int(sum(output_samples) / len(output_samples)) if len(output_samples) > 0 else -1
        avg_duration = sum(output_durations) / len(output_durations) if len(output_durations) > 0 else -1

        avg_rtf = -1
        if avg_gen_time >= 0 and avg_duration > 0:
            avg_rtf = avg_gen_time / avg_duration

        prefix = f"[Average] P[{prompt_idx}]"
        gen_time_str = f"{avg_gen_time:.2f}s" if avg_gen_time >= 0 else "NA"
        output_size_str = f"{avg_samples} samples" if avg_samples >= 0 else "NA"
        output_duration_str = f"{avg_duration:.2f}s" if avg_duration >= 0 else "NA"
        rtf_str = f"{avg_rtf:.4f}" if avg_rtf >= 0 else "NA"
        avg_lines.append(
            f"{prefix} Generation Time: {gen_time_str}, "
            f"Output size: {output_size_str} ({output_duration_str}), "
            f"RTF: {rtf_str}"
        )

    log.info("<<< Warm-up iteration is excluded. >>>")
    log.info("[Total] Iterations: {}".format(total_iters))
    for line in avg_lines:
        log.info(line)


def print_memory_info(
    iter_num,
    iter_data: dict,
    chat_idx: int = None,
    prompt_idx: int = None,
):
    output_str = ""

    if iter_data["max_rss_mem_consumption"] != "" and iter_data["max_rss_mem_consumption"] > -1:
        output_str += f"Max rss memory cost: {iter_data['max_rss_mem_consumption']:.2f}MBytes, "
    if iter_data["max_rss_mem_increase"] != "" and iter_data["max_rss_mem_increase"] > -1:
        output_str += f"rss memory increase: {iter_data['max_rss_mem_increase']:.2f}MBytes, "
    if iter_data["max_sys_mem_consumption"] != "" and iter_data["max_sys_mem_consumption"] > -1:
        output_str += f"max system memory cost: {iter_data['max_sys_mem_consumption']:.2f}MBytes, "
    if iter_data["max_sys_mem_increase"] != "" and iter_data["max_sys_mem_increase"] > -1:
        output_str += f"system memory increase: {iter_data['max_sys_mem_increase']:.2f}MBytes "

    if output_str != "":
        iter_str = str(iter_num)
        if iter_num == 0:
            iter_str = "warm-up"
        chat_str = f"[C{chat_idx}]" if chat_idx is not None else ""
        prompt_idx = f"[P{prompt_idx}]" if prompt_idx is not None else ""
        prefix = f"[{iter_str}]{chat_str}{prompt_idx}"
        output_str = " ".join([prefix, output_str])
        log.info(output_str)


def print_generated(iter_num, warm_up=False, generated=None, prompt_idx=-1, chat_idx=None):
    iter_str = str(iter_num)
    if warm_up:
        iter_str = "warm-up"
    prefix = f"[{iter_str}]"
    prefix += f"[C{chat_idx}]" if chat_idx is not None else ""
    prefix += f"[P{prompt_idx}]" if prompt_idx != -1 else ""
    if generated is not None:
        print_unicode(f"{prefix} Generated: {generated}", f"{prefix} Unable print generated")


def print_unicode(text, on_error="Unable print", loglevel="info", max_output=sys.maxsize):
    log_fn = getattr(log, loglevel)
    try:
        if len(text) > max_output:
            output_text = text[:max_output] + f" ... [truncated to {max_output}]"
        else:
            output_text = text
        log_fn(output_text)
    except (UnicodeError, UnicodeEncodeError, UnicodeDecodeError):
        try:
            text = text.encode("ascii", errors="backslashreplace").decode("ascii")
            if len(text) > max_output:
                output_text = text[:max_output] + f" ... [truncated to {max_output}]"
            else:
                output_text = text
            log_fn(output_text)
        except Exception:
            log.warning(on_error)


def print_stable_diffusion_infer_latency(iter_str, iter_data, stable_diffusion=None, prompt_idx=-1):
    if (len(stable_diffusion.raw_metrics.unet_inference_durations) != 0):
        main_model_name = "unet"
        first_token_latency, other_tokens_latency = stable_diffusion.get_first_and_other_unet_infer_duration()
    else:
        main_model_name = "transformer"
        first_token_latency, other_tokens_latency = stable_diffusion.get_first_and_other_trans_infer_duration()
    iter_data['first_token_latency'] = first_token_latency
    iter_data['other_tokens_avg_latency'] = other_tokens_latency
    iter_data['first_token_infer_latency'] = iter_data['first_token_latency']
    iter_data['other_tokens_infer_avg_latency'] = iter_data['other_tokens_avg_latency']

    prefix = f'[{iter_str}][P{prompt_idx}]'
    log.info(f"{prefix} First step of {main_model_name} latency: {iter_data['first_token_latency']:.2f} ms, "
             f"other steps of {main_model_name} latency: {iter_data['other_tokens_avg_latency']:.2f} ms/step, "
             f"{main_model_name} step count: {len(stable_diffusion.raw_metrics.unet_inference_durations)}")

    log_str = f"{prefix} "
    if (len(stable_diffusion.get_text_encoder_infer_duration().keys())):
        log_str += "Text encoder latency: "
        for text_enc_name, duration in stable_diffusion.get_text_encoder_infer_duration().items():
            log_str += f"{text_enc_name} {duration:.2f} ms/step, "
    else:
        log_str += "Text encoder latency: N/A "

    log_str += (f"vae decoder latency: {stable_diffusion.get_vae_decoder_infer_duration():.2f} ms/step, ")

    log_str += f"vae encoder latency: {stable_diffusion.get_vae_encoder_infer_duration():.2f} ms/step, "

    if hasattr(stable_diffusion, 'get_text_encoder_step_count'):
        log_str += f"text encoder step count: {stable_diffusion.get_text_encoder_step_count()}, "

    if hasattr(stable_diffusion, 'get_vae_decoder_step_count'):
        log_str += f"vae decoder step count: {stable_diffusion.get_vae_decoder_step_count()}, "
    else:
        log_str += "vae decoder step count: 1 "

    if hasattr(stable_diffusion, "get_vae_encoder_step_count"):
        log_str += f"vae encoder step count: {stable_diffusion.get_vae_encoder_step_count()}, "
    else:
        log_str += "vae encoder step count: 1 "

    log.info(log_str)


def print_ldm_unet_vqvae_infer_latency(iter_num, iter_data, tms=None, warm_up=False, prompt_idx=-1):
    iter_str = str(iter_num)
    if warm_up:
        iter_str = 'warm-up'
    len_tms = len(tms)
    iter_data['first_token_latency'] = tms[0] * 1000 if len_tms > 0 else -1
    iter_data['other_tokens_avg_latency'] = sum(tms[1:(len_tms - 1)]) / (len_tms - 2) * 1000 if len_tms > 2 else 0
    iter_data['first_token_infer_latency'] = iter_data['first_token_latency']
    iter_data['other_tokens_infer_avg_latency'] = iter_data['other_tokens_avg_latency']

    first_token_latency = 'NA' if iter_data['first_token_latency'] == -1 else f"{iter_data['first_token_latency']:.2f} ms"
    other_token_latency = 'NA' if iter_data['other_tokens_avg_latency'] == -1 else f"{iter_data['other_tokens_avg_latency']:.2f} ms/step"
    prefix = f'[{iter_str}][P{prompt_idx}]'
    log.info(f"{prefix} First step of unet latency: {first_token_latency}, "
             f"other steps of unet latency: {other_token_latency}",)
    if len_tms > 1:
        log.info(f"{prefix} Unet latency: {(sum(tms[0:(len_tms - 1)]) / (len_tms - 1)) * 1000:.2f} ms/step, "
                 f"vqvae decoder latency: {tms[len_tms - 1] * 1000:.2f} ms/step, "
                 f"unet step count: {len_tms - 1}, "
                 f"vqvae decoder step count: 1",)


def output_avg_statis_tokens(
    inputs_dict,
    inputs_idx_list,
    iter_data_list,
    batch_size,
    is_text_gen,
    is_embed,
    loop_idx,
    latency_unit=None,
    chat_mode=False,
):
    iter_alias = "C" if chat_mode else "P"
    for iter_idx in inputs_idx_list:
        avg_1st_token_latency = 0
        avg_2nd_tokens_latency = 0
        avg_2nd_token_tput = 0
        avg_input_size = 0
        input_sizes = []
        index_num = 0
        input_iter_data_list = []

        if latency_unit is None:
            latency_unit = 'token' if is_text_gen else 'step'
        for iter_data in iter_data_list:
            # Exclude the warm-up iteration
            if iter_data['iteration'] == 0:
                continue
            if (chat_mode and iter_data["chat_idx"] == iter_idx) or (
                not chat_mode and iter_data["prompt_idx"] == iter_idx
            ):
                avg_1st_token_latency += (
                    iter_data["first_token_latency"] if iter_data["first_token_latency"] != "" else 0
                )
                avg_2nd_tokens_latency += (
                    iter_data["other_tokens_avg_latency"] if iter_data["other_tokens_avg_latency"] != "" else 0
                )
                # chat includes several different inputs, but they are same on all interation
                # let's collect it once
                if chat_mode:
                    if iter_data["iteration"] == 1:
                        input_sizes.append(iter_data["input_size"] if iter_data["input_size"] != "" else 0)
                else:
                    avg_input_size += iter_data["input_size"] if iter_data["input_size"] != "" else 0
                index_num = index_num + 1
                input_iter_data_list.append(iter_data)
        if index_num > 0:
            avg_1st_token_latency = avg_1st_token_latency / index_num
            avg_2nd_tokens_latency = avg_2nd_tokens_latency / index_num
            if avg_2nd_tokens_latency > 0:
                avg_2nd_token_tput = (1 / avg_2nd_tokens_latency) * batch_size * 1000
            # in chat mode we need just last input size, because it increase with every iteration
            # in non-chat mode we need to calculate average input size
            if not chat_mode:
                avg_input_size = int(avg_input_size / index_num)
            tput_unit = latency_unit
            display_unit = latency_unit
            if batch_size > 1:
                display_unit = "{}{}s".format(batch_size, latency_unit)
            if avg_1st_token_latency >= 0:
                avg_1st_token_latency = (
                    f"{avg_1st_token_latency:.2f} ms/{display_unit}" if chat_mode else f"{avg_1st_token_latency:.2f} ms"
                )
            else:
                avg_1st_token_latency = "NA"
            avg_2nd_tokens_latency = (
                "NA" if avg_2nd_tokens_latency < 0 else f"{avg_2nd_tokens_latency:.2f} ms/{display_unit}"
            )
            avg_2nd_token_tput = "NA" if avg_2nd_tokens_latency == "NA" else f"{avg_2nd_token_tput:.2f} {tput_unit}s/s"
            prefix = (
                f"[ INFO ] [Average] {iter_alias}[{iter_idx}]L[{loop_idx}]"
                if loop_idx != -1
                else f"[ INFO ] [Average] {iter_alias}[{iter_idx}]"
            )
            if is_text_gen:
                output_info = ''
                if avg_input_size > 0:
                    output_info = f" Input token size: {avg_input_size},"
                elif len(input_sizes) > 0:
                    output_info = (
                        f" Input token sizes: {sum(input_sizes)}({', '.join(str(in_s) for in_s in input_sizes)}),"
                    )
                inputs_dict[iter_idx] = (
                    "\n{}{} 1st token latency: {}, 2nd token latency: {}, 2nd tokens throughput: {}".format(
                        prefix, output_info, avg_1st_token_latency, avg_2nd_tokens_latency, avg_2nd_token_tput
                    )
                )
            elif is_embed:
                output_info = ''
                if avg_input_size > 0:
                    output_info += f" Input token size: {avg_input_size},"
                inputs_dict[iter_idx] = (
                    "\n{}{} 1st iteration latency: {}, 2nd iteration latency: {}, 2nd iteration throughput: {}".format(
                        prefix, output_info, avg_1st_token_latency, avg_2nd_tokens_latency, avg_2nd_token_tput
                    )
                )
            else:
                inputs_dict[iter_idx] = (
                    "\n{} 1st step of unet/transformer latency: {}, "
                    "2nd steps of unet/transformer latency: {}, 2nd steps throughput: {}".format(
                        prefix, avg_1st_token_latency, avg_2nd_tokens_latency, avg_2nd_token_tput
                    )
                )
            end_to_end_token_throughput = get_end_to_end_token_throughput(input_iter_data_list)
            if end_to_end_token_throughput is not None:
                inputs_dict[iter_idx] += f", End-to-end token throughput: {end_to_end_token_throughput:.2f} tokens/s"
            inputs_dict[iter_idx] += get_sd_average_str(prefix, input_iter_data_list)


def get_sd_average_str(prefix, iter_data_list):
    sd_iter_data_list = [data for data in iter_data_list if "sd_accepted_tokens" in data]
    if len(sd_iter_data_list) == 0:
        return ""

    def average(key):
        values = [data[key] for data in sd_iter_data_list if data.get(key, "") != ""]
        return sum(values) / len(values) if len(values) > 0 else None

    def format_value(value, unit):
        return "NA" if value is None else f"{value:.2f}{unit}"

    sd_str = (
        f"\n{prefix} Speculative decoding: acceptance rate: {format_value(average('sd_acceptance_rate'), '%')}, "
        f"miss rate: {format_value(average('sd_miss_rate'), '%')}"
    )
    for model in SD_MODELS:
        other_tokens_latency = average(f"sd_{model}_other_tokens_avg_latency")
        sd_str += (
            f"\n{prefix} Speculative decoding {model} model: "
            f"1st token latency: {format_value(average(f'sd_{model}_first_token_latency'), ' ms')}, "
            f"2nd token latency: {format_value(other_tokens_latency, ' ms/token')}, "
            f"2nd tokens throughput: {format_value(get_sd_throughput(other_tokens_latency), ' tokens/s')}"
        )
    return sd_str


def print_average(
    iter_data_list,
    inputs_idx_list,
    batch_size,
    is_text_gen=False,
    is_embed=False,
    loop_idx=-1,
    latency_unit=None,
    chat_mode=False,
):
    if len(iter_data_list) <= 1:
        # 1st iteration is the warm-up iteration
        return
    warm_up_iters = 0
    for iter_data in iter_data_list:
        if iter_data['iteration'] == 0:
            # Exclude the warm-up iteration
            warm_up_iters = warm_up_iters + 1
            continue
    total_iters = len(iter_data_list) - warm_up_iters

    if total_iters > 0:
        inputs_dict = {}
        output_avg_statis_tokens(
            inputs_dict,
            inputs_idx_list,
            iter_data_list,
            batch_size,
            is_text_gen,
            is_embed,
            loop_idx,
            latency_unit,
            chat_mode,
        )
        log.info("<<< Warm-up iteration is excluded. >>>")
        out_str = "[Total] Iterations: {}".format(total_iters)
        for input_key in inputs_dict:
            out_str += inputs_dict[input_key]
        log.info(out_str)


def print_whisper_infer_latency(iter_str, whisper, prompt_idx=-1):
    log.debug(f"{whisper.print_whisper_latency(iter_str, prompt_idx)}")


def print_asr_genai_latency(iter_str, metrics, prompt_idx=-1):
    prefix = f"[{iter_str}][P{prompt_idx}]"

    def _fmt(val):
        return f"{val:.2f} ms" if val >= 0 else "N/A"

    log.info(
        f"{prefix} ASR stage latencies | "
        f"Tokenization={_fmt(metrics['tokenization_ms'])}, "
        f"First token: "
        f"features_extraction={_fmt(metrics['features_extraction_ms'])}, "
        f"encode={_fmt(metrics['encode_first_ms'])}, "
        f"decode={_fmt(metrics['decode_first_ms'])} | "
        f"Other tokens: decode={_fmt(metrics['decode_other_avg_ms'])}/token | "
        f"Sampling avg={_fmt(metrics['sampling_avg_ms'])}/token | "
        f"Detokenization={_fmt(metrics['detokenization_ms'])}"
    )


def print_tts_latency(iter_str, tts_hook, prompt_idx=-1):
    log.debug(tts_hook.print_tts_latency(iter_str, prompt_idx))

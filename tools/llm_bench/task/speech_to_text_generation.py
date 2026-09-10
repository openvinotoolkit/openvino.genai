# -*- coding: utf-8 -*-
# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
import time
import datetime
import json
import numpy as np
from pathlib import Path
import hashlib
import logging as log
import llm_bench_utils
import llm_bench_utils.model_utils as model_utils
import llm_bench_utils.metrics_print as metrics_print
import llm_bench_utils.gen_output_data as gen_output_data
from llm_bench_utils.config_class import UseCaseVLM
from llm_bench_utils.prompt_utils import BenchPrompter
from llm_bench_utils.hook_forward_whisper import ASRHook

FW_UTILS = {"pt": llm_bench_utils.pt_utils, "ov": llm_bench_utils.ov_utils}
asr_hook = ASRHook()

DEFAULT_OUTPUT_TOKEN_SIZE = 1000
DEFAULT_WHISPER_OUTPUT_TOKEN_SIZE = 400
DEFAULT_SPEECH_PROMPT = "Transcribe this audio."


def run_speech_2_txt_generation(input_param, args, md5_list, iter_data_list):
    result_md5_list = []
    pipe = input_param["pipe"]
    raw_speech = input_param["raw_speech"]
    num = input_param["iter_idx"]
    speech_id = input_param["speech_idx"]
    processor = input_param["processor"]
    use_genai = input_param["use_genai"]
    use_case = args["use_case"]

    default_language = {"qwen3-asr": "English", "fun-asr": "English", "sense-voice": "auto"}.get(
        use_case.model_type, "en"
    )
    speech_language = input_param["speech_param"].get("language", default_language)
    ret_timestamps = input_param["speech_param"].get("timestamp", True)
    max_gen_tokens = args["infer_count"]
    if max_gen_tokens is None:
        max_gen_tokens = (
            DEFAULT_WHISPER_OUTPUT_TOKEN_SIZE if use_case.model_type in ["whisper"] else DEFAULT_OUTPUT_TOKEN_SIZE
        )

    perf_kwargs = {}
    mem_consumption = input_param["mem_consumption"]
    mem_consumption.start(num)
    if use_genai:
        generation_config = pipe.get_generation_config()
        generation_config.max_new_tokens = max_gen_tokens
        generation_config.language = speech_language
        generation_config.return_timestamps = ret_timestamps
        if use_case.model_type in ["whisper"]:
            generation_config.task = "translate"

        start = time.perf_counter()
        result_text = pipe.generate(raw_speech, generation_config)
        end = time.perf_counter()
        generation_time = end - start

        perf_metrics = result_text.perf_metrics
        first_token_time = perf_metrics.get_ttft().mean
        second_tokens_durations = (
            np.array(perf_metrics.raw_metrics.m_new_token_times[1:])
            - np.array(perf_metrics.raw_metrics.m_new_token_times[:-1])
        ).tolist()
        tm_list = (np.array([first_token_time] + second_tokens_durations) / 1000).tolist()
        tm_infer_list = (np.array(perf_metrics.raw_metrics.token_infer_durations) / 1000 / 1000).tolist()

        wm = getattr(perf_metrics, "asr_raw_metrics", None)
        if wm is None:
            wm = getattr(perf_metrics, "whisper_raw_metrics", None)
        enc_ms = (
            [v / 1000 for v in wm.encode_inference_durations]
            if wm is not None and getattr(wm, "encode_inference_durations", None) is not None
            else []
        )
        dec_ms = (
            [v / 1000 for v in wm.decode_inference_durations]
            if wm is not None and getattr(wm, "decode_inference_durations", None) is not None
            else []
        )
        if use_case.model_type == "sense-voice":
            tm_infer_list = [encoder_inference_ms / 1000 for encoder_inference_ms in enc_ms]
        smp_ms = (
            [v / 1000 for v in perf_metrics.raw_metrics.sampling_durations]
            if getattr(perf_metrics, "raw_metrics", None) is not None
            and getattr(perf_metrics.raw_metrics, "sampling_durations", None) is not None
            else []
        )
        asr_genai_metrics = {
            "tokenization_ms": perf_metrics.get_tokenization_duration().mean,
            "features_extraction_ms": perf_metrics.get_features_extraction_duration().mean
            if getattr(perf_metrics, "get_features_extraction_duration", None) is not None
            else -1,
            "encode_first_ms": enc_ms[0] if enc_ms else -1,
            "decode_first_ms": dec_ms[0] if dec_ms else -1,
            "decode_other_avg_ms": (sum(dec_ms[1:]) / len(dec_ms[1:])) if len(dec_ms) > 1 else -1,
            "sampling_avg_ms": (sum(smp_ms) / len(smp_ms)) if smp_ms else -1,
            "detokenization_ms": perf_metrics.get_detokenization_duration().mean,
        }
        num_generated_tokens = perf_metrics.get_num_generated_tokens()
        result_text = result_text.texts[0]
    else:
        asr_genai_metrics = None
        additional_args = model_utils.setup_gen_config_use_custom_args()
        generate_kwargs = {
            "max_new_tokens": max_gen_tokens,
            **additional_args,
        }
        if use_case.model_type == "whisper":
            generate_kwargs.update({"task": "translate", "language": speech_language})
        else:
            generate_kwargs["language"] = speech_language

        start = time.perf_counter()
        output = pipe(raw_speech, generate_kwargs=generate_kwargs, return_timestamps=ret_timestamps)
        end = time.perf_counter()

        if isinstance(output, dict) and "perf_metrics" in output:
            perf_kwargs["tokenization_time"] = (
                output["perf_metrics"]["preprocess_time"],
                output["perf_metrics"]["detokenization_time"],
            )
            generation_time = output["perf_metrics"]["generation_time"]
        else:
            generation_time = end - start

        result_text = output["text"]
        num_generated_tokens = output.get("num_generated_tokens")
        if use_case.model_type == "sense-voice":
            tm_list = [end - start]
            tm_infer_list = [output["perf_metrics"]["infer_time"]]
        else:
            tm_list = asr_hook.get_time_list()
            tm_infer_list = asr_hook.get_time_infer_list()

    log.debug('latency of all tokens:')
    [log.debug('[{}]{:.4f}'.format(idx, tm)) for idx, tm in enumerate(tm_list)]
    if tm_infer_list is not None:
        log.debug('latency of all infers:')
        [log.debug('[{}]{:.4f}'.format(idx, tm)) for idx, tm in enumerate(tm_infer_list)]

    if processor is None:
        out_token_size = num_generated_tokens
    else:
        tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
        out_data = tokenizer(result_text, return_tensors="pt")
        out_tokens = out_data["input_ids"] if "input_ids" in out_data else out_data
        out_token_size = out_tokens[0].numel()

    result_md5_list.append(hashlib.new("md5", result_text.encode(), usedforsecurity=False).hexdigest())
    if len(md5_list[num]) == 0:
        md5_list[num] = {speech_id : result_md5_list}
    else:
        md5_list[num][speech_id] = result_md5_list
    memory_metrics = mem_consumption.iter_stop_and_collect_data(num)

    iter_data = gen_output_data.gen_iterate_data(
        iter_idx=num,
        out_size=out_token_size,
        output_repr=gen_output_data.text_output_repr(result_text),
        gen_time=generation_time,
        res_md5=result_md5_list,
        prompt_idx=speech_id,
        **perf_kwargs,
        **memory_metrics,
    )
    if use_case.model_type == "sense-voice":
        iter_data["throughput_token_count"] = out_token_size
        if generation_time > 0:
            iter_data["end_to_end_token_throughput"] = out_token_size / generation_time
    iter_data_list.append(iter_data)
    metrics_print.print_metrics(
        iter_num=num,
        iter_data=iter_data,
        tms=tm_list,
        tms_infer=tm_infer_list,
        warm_up=(num == 0),
        prompt_idx=speech_id,
        whisper=asr_hook,
        whisper_genai=asr_genai_metrics,
        **perf_kwargs,
    )
    if num > 0:
        prev_md5 = md5_list[num - 1][speech_id]
        if result_md5_list != prev_md5:
            log.warning(f"[{num}] Prompt[{speech_id}]'s md5 {result_md5_list} "
                        f"is different from md5 of the {num - 1} iteration {prev_md5}")
            metrics_print.print_generated(num, warm_up=(num == 0), generated=result_text, prompt_idx=speech_id)
            if use_case.model_type != "sense-voice" or input_param["dither"] == 0:
                if num == 1:
                    # if the device is CPU, throw exception
                    if args["devices"].lower().startswith("cpu") is True:
                        assert result_md5_list == prev_md5
                else:
                    # throw exception
                    assert (result_md5_list == prev_md5)
    else:
        metrics_print.print_generated(num, warm_up=(num == 0), generated=result_text, prompt_idx=speech_id)

    if asr_hook is not None:
        asr_hook.clear_statistics()


def run_vlm_speech_2_txt_benchmark(model_path, framework, device, args, num_iters, mem_consumption, prompter):
    # Multimodal models treat audio as another VLM modality; reuse the visual-language path.
    from task.visual_language_generation import run_visual_language_generation_benchmark

    # Keep the speech default; the VLM path would otherwise cap output at 512 tokens.
    args["infer_count"] = args.get("infer_count") or DEFAULT_OUTPUT_TOKEN_SIZE

    vlm_input_list = [
        {
            "prompt": speech_file.get("prompt") or args.get("prompt") or DEFAULT_SPEECH_PROMPT,
            "audio": speech_file["audio"],
        }
        for speech_file in prompter
    ]
    return run_visual_language_generation_benchmark(
        model_path, framework, device, args, num_iters, mem_consumption, input_list=vlm_input_list
    )


def run_speech_2_txt_benchmark(model_path, framework, device, args, num_iters, mem_consumption):
    # Build the prompt schedule via BenchPrompter, which:
    #   - reads and parses the speech prompt file (JSON or plain path), falling
    #     back to prompts/speech_to_text_default.jsonl when none was given
    #   - resolves media paths relative to the prompt file and stores them
    #     under the 'audio' key
    #   - honours args['prompt_index'] for selective benchmarking
    #   - handles both subsequent=False (iter-major) and subsequent=True
    #     (prompt-major) scheduling in a single unified iter_schedule() loop
    # NOTE: the raw waveform is loaded lazily inside the loop (not at
    #       prompt-construction time) because decoding depends on the model's
    #       feature-extractor sampling rate, which is only known after the
    #       model has been loaded.
    prompter = BenchPrompter(args)

    if isinstance(args["use_case"], UseCaseVLM):
        return run_vlm_speech_2_txt_benchmark(
            model_path, framework, device, args, num_iters, mem_consumption, prompter
        )

    speech_idx_list = prompter.active_indices
    speech_list = prompter.active_items

    log.info(
        f"Benchmarking iter nums(exclude warm-up): {num_iters}, "
        f"speech file nums: {len(speech_list)}, speech idx: {speech_idx_list}"
    )
    mem_consumption.update_marker("model")
    pipe, processor, pretrain_time, use_genai = FW_UTILS[framework].create_speech_2_txt_model(
        model_path, device, mem_consumption, **args
    )
    md5_list = {num: {} for num in range(num_iters + 1)}
    iter_timestamp = model_utils.init_timestamp(num_iters, speech_list, speech_idx_list)
    input_param = {
        "pipe": pipe,
        "mem_consumption": mem_consumption,
        "processor": processor,
        "use_genai": use_genai,
    }
    if args["use_case"].model_type == "sense-voice":
        input_param["dither"] = json.loads((Path(model_path) / "config.json").read_text(encoding="utf-8")).get(
            "dither", 1.0
        )

    if framework == "ov" and use_genai is False and args["use_case"].model_type != "sense-voice":
        asr_hook.new_text_encoder(pipe)
        asr_hook.new_text_encoder_request(pipe)
        asr_hook.new_generate(pipe)
        asr_hook.new_text_sample(pipe)

    sampling_rate = processor.feature_extractor.sampling_rate if hasattr(processor, "feature_extractor") else 16000
    mem_consumption.activate_cooldown("after model compilation")
    iter_data_list = []
    for num, p_idx, prompt in prompter.iter_schedule(num_iters):
        mem_consumption.update_marker(f"step-{num}-{p_idx}")
        prefix = prompter.get_prefix(num, p_idx)
        prompt.introduce_in_stdout(num, prefix)
        # Load audio waveform here (inside the loop) so that a fresh array is
        # used for every iteration, and because read_wav requires the model's
        # sampling rate which is only available after model creation.
        raw_speech = model_utils.read_wav(prompt["audio"], sampling_rate)
        input_param["speech_idx"] = p_idx
        input_param["speech_param"] = prompt  # BenchPrompt dict carries language/timestamp
        input_param["iter_idx"] = num
        input_param["raw_speech"] = raw_speech
        iter_timestamp[num][p_idx]["start"] = datetime.datetime.now().isoformat()
        before = len(iter_data_list)
        run_speech_2_txt_generation(input_param, args, md5_list, iter_data_list)
        prompt.stamp_repr(iter_data_list, before, args["batch_size"])
        iter_timestamp[num][p_idx]["end"] = datetime.datetime.now().isoformat()
        log.info(f"{prefix} start: {iter_timestamp[num][p_idx]['start']}, end: {iter_timestamp[num][p_idx]['end']}")
    metrics_print.print_average(iter_data_list, speech_idx_list, 1, True)
    return iter_data_list, pretrain_time, iter_timestamp

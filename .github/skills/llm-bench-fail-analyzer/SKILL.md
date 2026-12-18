---
name: llm-bench-fail-analyzer
description: "Analyze failed llm_bench execution results for a model. Use when: checking llm_bench log, troubleshooting llm_bench fails."
argument-hint: "model_dir and log_info (e.g. /path/to/tencent_HY-MT1.5-1.8B /path/to/logs/for/llm_bench)"
---

# LLM Bench Fail Analyzer

Analyzes failed llm bench results for models, which were run with transformers, optimum-intel or GenAI backends; Provides fixes or insights for troubleshooting.

## When to Use

- llm_bench fails during execution pipeline with the model

## Inputs

The user must provide:

- **model_dir**: path to the directory with the model (e.g. `/path/to/tencent_HY-MT1.5-1.8B`)
- **log_info**: path to the folder containing the failed llm_bench log files or llm_bench log file or execution output

## Code Structure Reference

When analyzing failures and implementing fixes, refer to the following key locations in the codebase:

**Main benchmark script**:
- `tools/llm_bench/benchmark.py` - Entry point for benchmarking, command-line argument parsing, and task orchestration

**Model execution pipeline implementations**:
- `tools/llm_bench/task/text_generation.py` - Text generation benchmarking for LLMs
- `tools/llm_bench/task/image_generation.py` - Image generation(text to image, image to image, inpainting) benchmarking
- `tools/llm_bench/task/visual_language_generation.py` - VLM benchmarking for multimodal models
- `tools/llm_bench/task/video_generation.py` - Video generation benchmarking
- `tools/llm_bench/task/super_resolution_generation.py` - Super resolution benchmarking
- `tools/llm_bench/task/speech_to_text_generation.py` - Speech-to-text (ASR) benchmarking
- `tools/llm_bench/task/text_to_speech_generation.py` - Text-to-speech (TTS) benchmarking
- `tools/llm_bench/task/text_embeddings.py` - Text embedding model benchmarking
- `tools/llm_bench/task/text_reranker.py` - Text reranking model benchmarking
- `tools/llm_bench/task/pipeline_utils.py` - Common pipeline utilities and base classes for all tasks

**Core utilities**:
- `tools/llm_bench/llm_bench_utils/config_class.py` - Configuration classes, model class definitions, attention backend settings
- `tools/llm_bench/llm_bench_utils/model_utils.py` - Model utility functions: parameter loading, config parsing, precision handling
- `tools/llm_bench/llm_bench_utils/ov_utils.py` - OpenVINO model creation and management (GenAI, optimum-intel)
- `tools/llm_bench/llm_bench_utils/pt_utils.py` - PyTorch model creation and torch.compile support
- `tools/llm_bench/llm_bench_utils/ov_model_classes.py` - Custom OpenVINO model classes (OVMPTModel, OVChatGLMModel, etc.)
- `tools/llm_bench/llm_bench_utils/prompt_utils.py` - Prompt loading, preprocessing for text/image/video inputs
- `tools/llm_bench/llm_bench_utils/parse_json_data.py` - JSON data parsing for prompts and configurations
- `tools/llm_bench/llm_bench_utils/get_use_case.py` - Use case detection and configuration

**Model wrappers for performance measurement with transformers/optimum-intel**:
- `tools/llm_bench/llm_bench_utils/hook_forward.py` - hooks for image generation, RAG and TTS pipelines
- `tools/llm_bench/llm_bench_utils/hook_greedy_search.py` - Greedy sampling hooks
- `tools/llm_bench/llm_bench_utils/hook_beam_search.py` - Beam search sampling hooks
- `tools/llm_bench/llm_bench_utils/hook_common.py` - determination of the required hook
- `tools/llm_bench/llm_bench_utils/hook_forward_whisper.py` - ASR forward hook
- `tools/llm_bench/llm_bench_utils/llm_hook_sample/*.py` - version-specific greedy hook implementations for different transformers versions (v4_43, v4_45, v4_51, v4_52, v4_55, v4_57, v5, v5_3)
- `tools/llm_bench/llm_bench_utils/llm_hook_beam_search/*.py` - version-specific beam search hook implementations for different transformers versions (v4_43, v4_45, v4_51, v4_52, v4_55, v4_57, v5, v5_3)

**Output and reporting**:
- `tools/llm_bench/llm_bench_utils/metrics_print.py` - Metrics printing and logging to console
- `tools/llm_bench/llm_bench_utils/output_json.py` - JSON output generation
- `tools/llm_bench/llm_bench_utils/output_csv.py` - CSV output generation
- `tools/llm_bench/llm_bench_utils/output_file.py` - construct file name and save output to file
- `tools/llm_bench/llm_bench_utils/gen_output_data.py` - convert output data to dict format

**Use this reference throughout Steps 1-3 when analyzing logs and identifying where to implement fixes.**


## Procedure


### Step 1: Analyze the logs

If the logs for llm_bench don't contain failures, proceed to Step 2. Otherwise, follow the next steps:
  - Read the corresponding log for the full traceback and context.
  - Analyze the failure root cause from the log.
  - Define whether fail relates to llm_bench or backend/model.
  - If it's a llm_bench bug/limitation, implement necessary fixes to llm_bench tool. Use the Code Structure Reference to locate the exact functions to modify. Follow OpenVINO GenAI coding guidelines from `.github/copilot-instructions.md`. Ensure changes don't break existing functionality. Add appropriate error messages and logging. Test changes by re-running llm_bench tool with corresponding cmd parameters.
  - If it's a model issue or backend limitation, provide description in the report.

**Omni models (any-to-any)**:

llm_bench registers the `qwen3-omni` prefix in four `USE_CASES` entries (`UseCaseVLM`, `UseCaseVLMChat`, `UseCaseVLMSpeech2Text`, `UseCaseTextToSpeech`), all with `ov_cls=OVModelForMultimodalLM` (`llm_bench_utils/config_class.py`, #4112). Omni detection is a prefix check, `is_omni_model = model_type.startswith("qwen3-omni")` in `analyze_args()` (`llm_bench_utils/model_utils.py`). Commands: [model-checker/omni.md](../model-checker/omni.md). Environment rule (one venv per model, exporter pin, never install): [omni.md Environment notes](../model-checker/omni.md#environment-notes).

| Symptom | Cause | Owner / fix |
|---|---|---|
| Wrong runner or pipeline mismatch when `--model-type` is omitted | `qwen3-omni` matches four use cases, and `--task` in `get_argparser()` (`benchmark.py`) is deprecated | Rerun with `--model-type visual-text`, `speech-recognition` or `speech-generation` |
| PT backend ignores `max_new_tokens`/EOS, or synthesizes audio | Omni `generate` takes `thinker_*` kwargs and needs `return_audio=False` (#4015) | llm_bench: translate kwargs in `Qwen3OmniPTWrapper` (`llm_bench_utils/pt_utils.py`, #4112) |
| `AttributeError` or shape error on a tuple output, transformers < 4.58 | `generate` returns `(text_ids, audio)` (#4015, #4112) | llm_bench: unwrap the tuple in the PT wrapper |
| CPU matmul dtype error (bf16 vs f32) on the dense model or `audio_tower` (`-f pt`) | Mixed thinker/talker dtypes | `_load_qwen3_omni_hf_model()` forces fp32 (`llm_bench_utils/pt_utils.py`, #4112), so check that path is taken |
| Different voice per backend, or unknown-speaker error | Speaker fallback diverged between Optimum and GenAI runners (#4112) | Resolve once through `resolve_omni_speaker()` (`llm_bench_utils/tts_utils.py`), and pass the same explicit `--speech_voice <voice>` to every run |
| ASR transcript truncated around 512 tokens | Omni ASR runs through the VLM benchmark, whose old default was 512 (#4112) | `run_omni_speech_2_txt_benchmark()` now defaults to `DEFAULT_OUTPUT_TOKEN_SIZE = 1000` (`task/speech_to_text_generation.py`). On older builds pass `-ic` |
| Talker config load fails on `use_sliding_window` | transformers 5.0.x (#4575) | Environment: needs transformers >= 5.1, tests use the `transformers_higher_v5_1` marker. Do not install packages, report it |
| "model type `qwen3_omni` ... does not recognize this architecture" | Dense Qwen3-Omni is not in transformers 5.1.0 ([omni.md Known gaps](../model-checker/omni.md#known-gaps)) | Known gap: report it, no workaround, do not edit `config.json` |
| `ImportError: libopenvino_*.so.<ver>` at `import openvino_genai` | Editable GenAI build cannot find the OpenVINO runtime it was built against | Environment issue, not omni-specific, report it |

TTS output to check: per-iteration `RTF: <x>` (`print_metrics()`) and `[Average] P[<i>] Generation Time: <t>s, Output size: <n> samples (<d>s), RTF: <x>` (`print_average_tts()`), both in `llm_bench_utils/metrics_print.py`. RTF is generation time divided by audio duration at 24 kHz (`_build_tts_audio_metrics()` in `task/text_to_speech_generation.py`, `OMNI_TTS_SAMPLE_RATE` in `llm_bench_utils/tts_utils.py`). Report `Output size` with every RTF. RTF across backends with different output durations is not comparable.

A model whose `model_type` matches no `USE_CASES` prefix, such as a class B in-stream speech model, is not registered yet and is not matched by `is_omni_model`: that is enablement work, not an llm_bench bug ([omni.md Verdict](../model-checker/omni.md#verdict)).


### Step 2: Report Results

Add the results for each llm_bench run to the logs.
Results format:

## Model Information
- **Model dir**: `<model_dir>`
- **Task**: `<task>`
- **Status**: PASSED / FAILED
- **Log**: <log_dir or log_file if provided>
- **Issue**: <description if failed>
- **Error message**: <short and relevant error messages if failed>
- **Possible fix**: <description of fix if failed>
- **LLM Bench modification**: modified / nothing changed
- **After fix status**: <PASSED / FAILED if failed>

### Security

- **NEVER** install any packages. Assume the environment is pre-configured.
- **NEVER** modify `model_dir` — pass it exactly as provided by the user.

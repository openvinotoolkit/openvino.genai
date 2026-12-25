---
name: model-checker
description: "Validate a newly supported genai-cli or optimum-intel model with OpenVINO GenAI. Use when: checking new model support, verifying model export to OpenVINO IR with genai-cli or optimum-cli, running GenAI inference test with llm_bench, benchmarking model accuracy with who-what-benchmark."
argument-hint: "model_id and task (e.g. tencent/HY-MT1.5-1.8B text-generation-with-past)"
---

# Model Checker

Validates that a HuggingFace model exported via genai-cli (default) or optimum-cli works correctly with OpenVINO GenAI pipelines and passes accuracy benchmarks. genai-cli converts a model with its native exporter when the model type has one, and through optimum-intel otherwise.

## When to Use

- A new model was added to genai-cli or optimum-intel and needs GenAI validation
- Verify a HuggingFace model exports to OpenVINO IR and runs inference
- Check model accuracy after conversion using who-what-benchmark

## Inputs

The user must provide:

- **model_id**: HuggingFace model identifier (e.g. `tencent/HY-MT1.5-1.8B`), path to an existing OpenVINO IR directory (e.g. `/tmp/my_model_ir`), **or** path to a local checkpoint directory. A directory with OpenVINO IRs (`openvino*.xml`) skips the export; any other directory is exported as a checkpoint.
- **task**: export task, as named by optimum-cli (genai-cli takes the same). Supported values:
  - `text-generation-with-past`
  - `image-text-to-text`
  - `text-to-image`
  - `image-to-image`
  - `feature-extraction`
  - `text-classification`
  - `text-to-video`
  - `automatic-speech-recognition`
- Optional **exporter**: `genai-cli` (default) or `optimum-cli`.
- Optional **hf_model**: HuggingFace model identifier or local checkpoint used as the WWB reference when **model_id** is an IR directory without the PyTorch weights.

Use `image-text-to-text` for every VLM, including VLMs with video input. The
checker detects video input support from the model config files before export
(see **Model kind**).

## Model kind

`scripts/detect_model_kind.py` classifies a model from its config files. It
needs no exported IR, so run it on the HuggingFace model ID before export to
learn the kind and the export task:

```
python3 .github/skills/model-checker/scripts/detect_model_kind.py <model_id_or_path>
```

For a HuggingFace model ID it downloads `config.json`,
`preprocessor_config.json`, `processor_config.json` and
`video_preprocessor_config.json` only, not the weights. A path to a local
HuggingFace checkpoint or exported IR directory works too, since the export
copies these files.

| Kind        | Export task                 | Meaning                        | Detected from                                                                                                                                                                                                   |
| ----------- | --------------------------- | ------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `llm`       | `text-generation-with-past` | No vision input                | None of the evidence below                                                                                                                                                                                      |
| `vlm-image` | `image-text-to-text`        | VLM with image input only      | `vision_config`, `mm_vision_tower`, `image_token_id` or `image_token_index` in `config.json`, `image_processor_type` in `preprocessor_config.json`, or an `image_processor` section in `processor_config.json` |
| `vlm-video` | `image-text-to-text`        | VLM with image and video input | `video_token_id` or `video_token_index` in `config.json`, `video_preprocessor_config.json`, or a `video_processor` section in `processor_config.json`                                                          |

The script prints the kind, the export task and the evidence it is based on. It
reads config files only and does not load the model.

Limits of the detection:

- A model without vision input is reported as `llm`. The config files checked
  do not tell text generation from embedding, reranking or speech models; use
  the task the user gave for those.
- A VLM with remote code may name its vision settings with keys the detector
  does not know and be reported as `llm`. Check `config.json` before trusting
  an `llm` result for a model the user calls a VLM.
- A VLM whose processor feeds video frames through the image processor has no
  video config files and is reported as `vlm-image`. If the upstream processor
  accepts video, pass `--video-input on` to `check_model.py`.
- `vlm-video` means the upstream model accepts video. GenAI may not implement
  video input for it yet; then the WWB video pass fails at GenAI target
  evaluation.

## Prerequisites

Ensure the Python virtual environment is activated before running any commands.

1. **Locate the virtual environment** — check for common directories at the repository root: `.venv/`, `venv/`, `env/`. Use `list_dir` to find it. If none is found, ask the user for its location.
2. **Check if already activated**: if `which python` or `where python` points inside the virtual environment, it's already activated. If not, proceed to activate it.
3. **Activate** based on the current platform:
   - **Linux/macOS**: `source <venv_path>/bin/activate`
   - **Windows (cmd)**: `<venv_path>\Scripts\activate.bat`
   - **Windows (PowerShell)**: `<venv_path>\Scripts\Activate.ps1`
4. The background terminal doesn't inherit the venv activation. Run it with the venv activated in the same command.

## Procedure

### Step 1: Run check_model.py

Run the checker script from the repository root:

```
python3 .github/skills/model-checker/scripts/check_model.py \
    --model-id <model_id_or_path> \
    --task <export_task> \
    --work-dir .model_enabler/<model_type>/model_checker
```

Determine `<model_type>` from the model's `config.json`. When `--model-id` is a
path to a directory with OpenVINO IRs, the script uses it as the pre-converted
model and automatically skips the export step. Add `--exporter optimum-cli` to export
with optimum-cli instead of genai-cli, `--hf-model <checkpoint>` to give an IR directory
its HF reference, and `--trust-remote-code` only when the user agreed to run the
model's remote code. Keep each model type in its
own work directory so parallel or resumed enablement runs do not overwrite one
another's artifacts.

Run `python3 .github/skills/model-checker/scripts/check_model.py --help` for the full argument reference including defaults. The `--work-dir` is where all intermediate files, logs, and outputs will be stored. Do not pipe with any additional logging or redirection — the script handles its own logging.

#### Skip flags (for re-runs after a fix)

When a previous run already passed some steps (e.g. export succeeded but inference test failed), use skip flags to avoid repeating expensive passed steps:

- `--skip-export` — reuse existing IR in `<work-dir>/model_ir` instead of re-exporting (avoids re-downloading weights). When `--model-id` is a local IR directory, export is bypassed automatically and that directory is used directly instead of `<work-dir>/model_ir`.
- `--skip-llm-bench` — skip the llm_bench inference test
- `--skip-wwb` — skip the who-what-benchmark accuracy check
- `--skip-wwb-ground-truth` — skip WWB ground-truth collection and reuse `<work-dir>/wwb/gt.csv` (and `<work-dir>/wwb_video/gt.csv` for the video pass); useful when iterating on GenAI target evaluation after ground truth was already collected

Do **not** use skip flags on the first run. Only use them when retrying after a targeted fix.

#### Video input (`image-text-to-text` only)

When WWB is enabled for `image-text-to-text`, the script detects the model kind
from the source checkpoint's config files, or from the local IR config files
when reusing an export, and logs `Detected model kind: ...`. For `vlm-video`
it runs the WWB accuracy check twice:

| Pass  | `wwb --model-type`  | Work directory         | Tool names (log file names)                                                          |
| ----- | ------------------- | ---------------------- | ------------------------------------------------------------------------------------ |
| image | `visual-text`       | `<work-dir>/wwb`       | `wwb_hf_ground_truth`, `wwb_optimum_target_eval`, `wwb_genai_target_eval`            |
| video | `visual-video-text` | `<work-dir>/wwb_video` | `wwb_hf_ground_truth_video`, `wwb_optimum_target_eval_video`, `wwb_genai_target_eval_video` |

`--video-input` overrides the detection: `on` always runs the video pass, `off`
never runs it, `auto` (default) follows the detected kind. Use `on` / `off` only
when the analysis of the upstream processor contradicts the detected kind, and
report that you did.

The WWB video pass extracts dataset videos into `./videos` in the current
directory. Do not commit that directory.

### Step 2: Interpret Results

The script logs progress for each step and exits with code 0 (pass) or non-zero (fail).

**Pass criteria:**

- Export (`genai_cli_export` or `optimum_export`): exit code 0
- Inference test (llm_bench, GenAI and Optimum backends): exit code 0, metrics line logged
- WWB accuracy:
  1. HF ground truth generation: exit code 0
  2. Optimum target evaluation: similarity ≥ `WWB_SIMILARITY_THRESHOLD`
  3. GenAI target evaluation: similarity ≥ `WWB_SIMILARITY_THRESHOLD`

  Note: the WWB step is skipped automatically for `automatic-speech-recognition` (no WWB support).

  For a `vlm-video` model both the image pass and the video pass must meet the
  criteria above. A model is not validated for video when only the image pass
  passed.

  With genai-cli, a model that genai-cli converts natively skips the Optimum backend steps (`llm_bench_optimum`, `wwb_optimum_target_eval`): optimum-intel cannot load those IRs. The log names the transformers version of the native exporter and warns when the installed one differs, because the HF ground truth runs with the installed one. genai-cli exports every other model through optimum-intel, and all steps run.

**Log files:** each tool writes its own dedicated log; paths are printed during execution. When a step fails, read the corresponding log for the full traceback and context before drawing any conclusions.

**work-dir:** work-dir is in current workspace, prefer to use tool calls to access logs and outputs instead of custom bash commands.

### Step 3: Report Results

Results format:

- **Model**: `<model_id>` (`<task>`)
- **Model kind** (`image-text-to-text` only): `vlm-image` / `vlm-video`, and whether it was detected or set by `--video-input`
- **Validation**: PASSED / FAILED
- **Performance** (if passed):
  - 1st token latency, 2nd token latency, throughput
  - Optimum similarity / GenAI similarity (if applicable); for `vlm-video` report image and video similarities separately
- **Logs**: paths to export log, llm_bench log, WWB logs
- **Failed step analysis** (if failed): summary of the failure and relevant log path for details

### Security

- **NEVER** invoke `optimum-cli`, `wwb`, or `llm_bench` directly. Always go through `check_model.py`.
- **NEVER** pass `--trust-remote-code` on your own. It makes `optimum-cli export` execute Python code from the model repository. Use it only when the export fails because the model needs custom code and the user has approved it for that model.
- **NEVER** modify `model_id` — pass it exactly as provided by the user.

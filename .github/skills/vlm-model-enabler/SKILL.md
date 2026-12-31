---
name: vlm-model-enabler
description: "Enables VLM models with image and video inputs for GenAI VLM pipelines."
argument-hint: "HuggingFace model_id and task (e.g. google/gemma-3n-E2B-it image-text-to-text), or a path to an already converted OpenVINO IR model directory (model_dir)."
---

# VLM Model Enabler

Enables a new VLM model in the GenAI VLM pipeline, or adds video input to a VLM that GenAI already supports for images. Follows a strict 4-step workflow with checkpoints. Image and video input share one implementation path (Step 3); video adds its own preprocessing to it.

## Input

- HuggingFace `model_id` and `task` (e.g. `google/gemma-3n-E2B-it image-text-to-text`), or path to an already exported OpenVINO IR directory.
- **Recommended prerequisite**: `.model_analysis/<model_type>_analysis.md` produced by the `model-analysis` agent. If absent, the caller (or the user, if running this skill standalone) should invoke `model-analysis` first to avoid duplicating upstream inspection here. This skill does not invoke other agents itself.

## Working Directory

All intermediate assets for one model go in
`.model_enabler/<model_type>/`. Determine `<model_type>` from `config.json` and
create the directory if it does not exist. Never share this directory between
different model types; this keeps parallel and resumed enablement runs isolated.

## Model Kind

Detect the model kind before Step 1. No exported IR is needed; for a HuggingFace model ID the script downloads the config files only:

```bash
python .github/skills/model-checker/scripts/detect_model_kind.py <model_id_or_path>
```

| Kind        | Steps to follow                                                   |
| ----------- | ----------------------------------------------------------------- |
| `llm`       | None. The model is not a VLM; stop and report this to the caller. |
| `vlm-image` | 1 – 4, skipping the parts marked **Video**.                       |
| `vlm-video` | 1 – 4, including the parts marked **Video**.                      |

The detector reads config files only; its limits are listed in the
**model-checker** skill ("Model kind"). The analysis report is the second
source: if its `Transformers` section shows that the upstream processor accepts
video while the detector printed `vlm-image`, treat the model as `vlm-video`
and pass `--video-input on` to `check_model.py` in Step 3.4.

If GenAI already supports the model for images and only video input is
missing, complete Step 1, confirm the Step 2 checkpoint and the image part of
the Step 3 checkpoint still pass without source changes, then do the **Video**
parts of Step 3 and Step 4.

## Rules

- Create `.py` files for all experiments — avoid inline multi-line Python snippets; keep shell commands minimal and only for build/run steps.
- After each step, verify **all checkpoint files** exist before proceeding. If any are missing, create them.
- Use the todo list tool to track step progress.

## Reference

- [genai-vlm-architecture.md](genai-vlm-architecture.md) — GenAI VLM pipeline interfaces and new-model checklist. Read the "Adding a New Model — Checklist" section before Step 2.
- [model-inference-text-to-text.md](model-inference-text-to-text.md) — Supplementary test templates and debugging tips for text-only mode (Step 2).
- [model-inference-image-text.md](model-inference-image-text.md) — Supplementary test templates, preprocessing utilities list, and debugging tips for image-text and video-text mode (Step 3).

---

## Step 1 — GenAI Enablement Design

**Goal:** Map the model into the GenAI VLM pipeline using the upstream analysis report.

### 1.1 Obtain the analysis report

Read `.model_analysis/<model_type>_analysis.md`.

If it does not exist, prefer asking the caller to invoke the `model-analysis` agent first (it is the canonical source for upstream facts). If that is not possible — e.g. running this skill standalone without the agent available — produce an equivalent report yourself by following the procedure in [`.github/agents/model-analysis.agent.md`](../../agents/model-analysis.agent.md) and write the result to the same path. Do not skip this artifact; later steps depend on it.

### 1.2 Design the mapping

Using the report, decide:

- **Model kind**: `vlm-image` or `vlm-video`, with the detector evidence (see **Model Kind**).
- **Closest GenAI model**: compare the report's sub-model layout, preprocessing, and special tokens against existing implementations in `src/cpp/src/visual_language/*/classes.hpp`. Pick the closest one as the reference. For `vlm-video`, prefer a reference whose `VisionEncoder` subclass overrides `encode_frames()`.
- **Required changes**: list files to create or modify (enum in `vlm_config.hpp`, new `<model_type>/classes.{hpp,cpp}`, factory registrations, etc.). Use [genai-vlm-architecture.md](genai-vlm-architecture.md) "Adding a New Model — Checklist" as the structure.
- **Video path** (`vlm-video` only): what the upstream processor does for video on top of the image path — frame sampling, video processor parameters, grouping of frames, tokens per frame, the video placeholder and per-frame text (timestamps, separators). Also record any module the model runs for video features only (see Step 3).
- **Gaps**: anything in the report that existing GenAI infrastructure does not cover (custom position IDs, extra LM inputs, dynamic image tiling, etc.).

### Checkpoint

Append a `## GenAI Enablement Design` section to `.model_analysis/<model_type>_analysis.md`:

```
## GenAI Enablement Design
- Model kind: <vlm-image | vlm-video> — <detector evidence, or the upstream source that overrides it>
- Closest GenAI model: <name> — because <reason>
- Required changes:
  - <file>: <what changes>
- Video path: <frame sampling, video processor params, frame grouping, tokens per frame, prompt placeholder; video-only modules> (vlm-video only)
- Gaps: <items needing new infrastructure>
```

**Do not proceed to Step 2 until this section exists.**

---

## Step 2 — Text-Only Inference

**Goal:** VLMPipeline generates correct text with text-only input, matching optimum-intel exactly.

### 2.1 Implement C++ changes

Follow the checklist in [genai-vlm-architecture.md](genai-vlm-architecture.md) "Adding a New Model":

1. Add enum to `vlm_config.hpp`, string mapping to `vlm_config.cpp`
2. Create `<model_type>/classes.hpp` and `<model_type>/classes.cpp`
3. Register in `vision_encoder.cpp` and `inputs_embedder.cpp` factories
4. Add `friend class` to `inputs_embedder.hpp`
5. Implement stubs: `VisionEncoder::encode()` throws, `get_inputs_embeds()` handles text-only path
6. Handle any model-specific requirements (custom position IDs, extra LM inputs, etc.)

### 2.2 Build

For normal local development, install the current checkout with nightly
OpenVINO packages:

```bash
pip install --pre -U . --extra-index-url https://storage.openvinotoolkit.org/simple/wheels/nightly
```

This is the default validation path. Do not validate edited source through a
previously installed OpenVINO GenAI wheel.

After building, verify:

```bash
python -c "import openvino, openvino_genai; print(openvino.__version__); print(openvino_genai.__file__)"
```

Confirm the imported module comes from this checkout's build/install output.

Use an OpenVINO source build only when the change requires it or a native
loading/ABI mismatch cannot be resolved with the installed runtime. In that
case, build OpenVINO and OpenVINO GenAI from source in the same environment as
described in `src/docs/BUILD.md`; do not treat adding an arbitrary library
directory to `LD_LIBRARY_PATH` as proof of compatibility.

Fix all compilation errors.

### 2.3 Verify

Create and run `.model_enabler/<model_type>/test_text_only_compare.py` — compare GenAI vs optimum-intel with `do_sample=False` on 3 prompts.

### Checkpoint

- [ ] Build succeeds
- [ ] `.model_enabler/<model_type>/test_text_only_compare.py` shows exact match on all prompts

**Do not proceed to Step 3 until text-only output matches optimum-intel exactly.**

---

## Step 3 — Image-Text and Video-Text Inference

**Goal:** VLMPipeline generates correct text with image input, semantically close to optimum-intel. For `vlm-video`, it also generates correct text with video input, and WWB similarity with video inputs meets the model-checker threshold.

Image and video input share one implementation path. Video adds frame sampling, video preprocessing parameters and prompt placeholders, and can exercise different branches in shared stages.

| Stage                                             | Image and video                                         | Video only                                                             |
| ------------------------------------------------- | ------------------------------------------------------- | ---------------------------------------------------------------------- |
| Input preparation                                 | —                                                       | Frame sampling and `VideoMetadata` in `encode_videos()`                |
| Pixel preprocessing                               | One function, parameterized by the processor config     | `VideoProcessorConfig` values; grouping of frames                      |
| Vision encoder, projector / merger / resampler    | Same IR sub-models, same inference code                 | —                                                                      |
| Prompt placeholder expansion                      | One routine                                             | Video token, tokens per frame, per-frame text (timestamps, separators) |
| Embedding merge                                   | One function, parameterized by the placeholder token ID | —                                                                      |
| Position IDs, LM inputs, chat history, generation | Shared code; verify video-dependent branches            | —                                                                      |

Rules that follow from the table:

- Implement and verify image input first. Then validate video inputs in both video-specific and shared stages; image tests do not cover branches that depend on video shapes or temporal grids.
- Do not copy image code for video. Call the shared function with video parameters.
- The parts marked **Video** below apply to `vlm-video` only.
- Exception: if the analysis report shows that upstream runs a module for video features only (for example pooling or a resampler that image features skip), implement it as a video-only stage and list it under Gaps in Step 1.

### 3.1 Implement vision preprocessing + encoding

Replace the VisionEncoder stub. Key references:

- `preprocessor_config.json` for resize/normalization params
- `clip.hpp`/`clip.cpp` for available resize utilities (`bilinear_resize`, `bicubic_resize`, etc.)
- The closest model implementation identified in Step 1

**Video.** Keep preprocessing and vision encoder inference in one function that takes the processor config as a parameter. Call it from `encode()` with `m_processor_config` and from `encode_frames()` with `m_video_processor_config`. Add only what the upstream video processor does differently:

- Parameters from `video_preprocessor_config.json`, or from the `video_processor` section of `processor_config.json`. Add fields the model needs to `VideoProcessorConfig`.
- Grouping of frames (temporal patches, or one encoder call per frame) and packing the result into `EncodedVideo`.
- `IInputsEmbedder::encode_videos()`: sample frames and fill `VideoMetadata` the way the upstream video processor does, then call `encode_frames()`. Reuse `sample_video_if_needed()` and `to_single_image_tensors()` of `IInputsEmbedder`.

### 3.2 Implement embedding merge

Update `get_inputs_embeds()` to handle the non-empty images case: insert vision embeddings at placeholder token positions.

Before reporting a tokenizer/export blocker, compare Hugging Face and OpenVINO
tokenization for every required image/chat special token. If the OpenVINO
tokenizer drops or splits added tokens, recover only the configured special
token IDs in the model-specific GenAI input embedder. This is needed because
`get_inputs_embeds()` uses image-placeholder IDs to locate where vision
embeddings must be merged:

1. Read `tokenizer.json` added tokens and the relevant token IDs from model and
   processor configuration.
2. Split the normalized prompt around required added-token strings.
3. Tokenize ordinary text spans with the OpenVINO tokenizer and splice the
   exact added-token IDs back into `input_ids`.
4. Verify image-placeholder positions exist and their count matches the vision
   embedding rows before merging.
5. Validate the recovery with real image-text generation and the Optimum
   comparison.

Do not hard-code a Hub repository ID or silently replace missing tokens.
For models exposing `image_pad_token_id`, assert or explicitly check that the
final tokenized `input_ids` contains that ID and that its occurrence count
equals the number of image-embedding rows inserted by the model-specific
embedder. A prompt containing only the textual placeholder is not sufficient.

**Video.** Implement prompt normalization and merge once, in the image/video overloads of `normalize_prompt()` and `get_inputs_embeds()`, and make the image-only overloads call them with an empty video list. Merge image and video embeddings with the same function; only the placeholder token ID it looks for differs. The video-specific work is the placeholder expansion: the video token, the number of tokens per frame or per group of frames, and the per-frame text upstream produces. Keep the order of images and videos within one prompt (`image_sequence`, `video_sequence`). The rules above on tokenizer recovery, hard-coded IDs and placeholder counts apply to the video placeholder token as well.

### 3.3 Build and verify image input

Rebuild, then create and run:

- `.model_enabler/<model_type>/test_image_text_compare.py` — compare GenAI vs optimum-intel on 3 image prompts

If output differs, locate the first divergent component rather than judging
only decoded text. Compare, in order:

1. chat template and token IDs;
2. processor outputs, shapes, value ranges, layouts, masks, and spatial grids;
3. vision embeddings and projector/merger outputs;
4. image-token insertion positions and counts;
5. language-model inputs, logits, and generated token IDs.

Also inspect effective precision at every stage. Models may use `dtype`,
`torch_dtype`, nested vision/text precision fields, or cast inputs inside
`forward()`. Verify actual tensor and parameter dtypes; do not assume an fp32
export merely because the command requested fp32.

### 3.4 Build and verify video input (**Video**)

Do this after 3.3 passes. Rebuild, then create and run:

- `.model_enabler/<model_type>/test_video_text_compare.py` — compare GenAI vs optimum-intel on 3 video prompts

Compare shared-stage inputs and outputs on video prompts through the position IDs and language-model inputs. Include a multi-frame input that exercises temporal-grid handling when the model uses it.

Re-run `test_text_only_compare.py` and `test_image_text_compare.py`. Video support must not change text-only or image results.

Then measure accuracy with who-what-benchmark (`--model-type visual-video-text`). Run it through the **model-checker** skill; do not call `wwb` directly:

```bash
python3 .github/skills/model-checker/scripts/check_model.py \
    --model-id <model_id_or_path> \
    --task image-text-to-text \
    --work-dir .model_enabler/<model_type>/model_checker \
   --skip-llm-bench
```

To reuse a local IR, pass its directory as `--model-id` and the reference checkpoint as `--hf-model`. With a Hugging Face model ID, add `--skip-export` only if `<work-dir>/model_ir` already contains the exported IR.

For a `vlm-video` model the script runs the image pass (`visual-text`, `<work-dir>/wwb`) and the video pass (`visual-video-text`, `<work-dir>/wwb_video`). Add `--skip-wwb-ground-truth` on later runs to reuse both ground-truth files.

If video output differs while image output is correct, start by comparing the video-specific stages, in order:

1. number of frames and their indices after sampling (WWB passes already sampled frames; GenAI must not resample them differently from the upstream processor);
2. video processor outputs: parameters taken from the video config, shapes, value ranges, grouping of frames, spatial grids;
3. video placeholder count, positions and per-frame text in the prompt.

If those match, use the list in 3.3 with video inputs, including position IDs, temporal grids and other language-model inputs. For WWB, read `<work-dir>/wwb_video/*.log` and the per-sample CSV files in `<work-dir>/wwb_video/genai`.

If the Optimum target evaluation of the video pass fails or is below the threshold, the gap is in optimum-intel, not in GenAI. Report it to the caller instead of changing GenAI.

### Checkpoint

- [ ] Build succeeds
- [ ] `.model_enabler/<model_type>/test_image_text_compare.py` shows semantically similar outputs
- [ ] **Video**: `.model_enabler/<model_type>/test_video_text_compare.py` shows semantically similar outputs
- [ ] **Video**: text-only and image-text comparison scripts still pass after the video changes
- [ ] **Video**: WWB image pass and video pass both meet the similarity threshold (`check_model.py` exits with code 0)

---

## Step 4 — Repository Test Coverage

Every newly enabled model must add repository tests:

1. **Find the tiny-random model id**:
   - First infer it from the optimum-intel model description, tests, or release notes when available.
   - If it is not documented there, look it up directly on HuggingFace Hub.
   - Matching the `optimum-intel-internal-testing/tiny-random-*` prefix, for example `optimum-intel-internal-testing/tiny-random-gemma4-unified-it`.
2. **Add the model to VLM Python tests**:
   - Prefer extending `tests/python_tests/test_vlm_pipeline.py` with the tiny-random model id, prompt image tag, resolution, and any targeted skip/xfail entry required by an already-tracked issue.
   - For `vlm-video`, also add the model to `VIDEO_MODEL_IDS` and its native video tag to `VIDEO_TAG_GENERATOR_BY_MODEL` in the same file (and to `RESOLUTION_BY_VIDEO_MODEL` if the default resolution does not fit), so the video tests run for it. Add the model with `visual-video-text` to `VISUAL_VIDEO_TEXT_MODELS` in `tools/who_what_benchmark/tests/test_cli_vlm.py`.
   - Add a dedicated `tests/python_tests/test_<model_type>_*.py` only when the new model requires behavior that does not fit the shared VLM pipeline suite.
   - Use the existing VLM fixtures and converted-model cache helpers; do not use the full-size model in repository tests.
3. **Validate locally**:
   - Run the narrow pytest target for the added or modified tests from the activated virtual environment.
   - If the test cannot run locally, document the exact command, blocker, and expected CI coverage.

Apply model-specific dependency entries consistently to the relevant Linux,
manylinux, and Windows VLM workflows. Do not update a shared dependency for all
models when only the newly enabled architecture requires it.

Before adding a tiny-model ID to a test matrix, verify that it exists, is
accessible without a developer's private cache, preserves the real
architecture identity, and can execute the requested generation path. Never
add a guessed or not-yet-published Hub ID and then treat HTTP 401/403/404 as a
passing test. If repository policy requires a hosted fixture and publication
is unavailable, report a test-fixture blocker and leave enablement incomplete.
If the test infrastructure supports a deterministic local constructor, prefer
that over a newly uploaded model and cache it using repository conventions.

Do not report successful enablement after GenAI source changes unless the test
is added and its exact pytest result is recorded. If local execution is
blocked, add the test and report the exact blocker and expected CI coverage.
Confirm that the narrow pytest command collected at least one test; a passing
command with every test deselected is not validation. For `vlm-video`, the
collected tests must include video tests for the new model.

---

## Final Deliverables

Before declaring the model enabled:

- [ ] `.model_analysis/<model_type>_analysis.md` exists with the `## GenAI Enablement Design` section, including the model kind
- [ ] All test scripts exist and pass in `.model_enabler/<model_type>/`
- [ ] For `vlm-video`: WWB video pass (`visual-video-text`) meets the similarity threshold, and image and video similarities are recorded
- [ ] Tiny-random repository coverage is added under `tests/python_tests/`
- [ ] Narrow pytest command/result, or the exact local blocker, is recorded
- [ ] `git diff --name-only` contains the intended source, test, and docs files only
- [ ] No debug prints, scratch artifacts, local absolute paths, or unrelated edits remain

---
name: image-generation-model-enabler
description: "Enables diffusion models for GenAI image generation pipelines (Text2ImagePipeline, Image2ImagePipeline). Use when: enabling a new text-to-image or image-to-image model, adding a diffusion architecture, transformer/UNet/VAE/text encoder or scheduler to GenAI, fixing GenAI image generation for a new model."
argument-hint: "HuggingFace model_id and task (e.g. stabilityai/stable-diffusion-xl-base-1.0 text-to-image), or a path to an already converted OpenVINO IR model directory (model_dir)."
---

# Image Generation Model Enabler

Enables a new diffusion model in the GenAI image generation pipelines. Follows a strict 4-step workflow with checkpoints.

Supported tasks:

- `text-to-image` → `ov::genai::Text2ImagePipeline`
- `image-to-image` → `ov::genai::Image2ImagePipeline`

## Input

- HuggingFace `model_id` and `task` (e.g. `stabilityai/stable-diffusion-xl-base-1.0 text-to-image`), or path to an already exported OpenVINO IR directory.
- **Recommended prerequisite**: `.model_analysis/<model_type>_analysis.md` produced by the `model-analysis` agent. If absent, the caller (or the user, if running this skill standalone) should invoke `model-analysis` first to avoid duplicating upstream inspection here. This skill does not invoke other agents itself.

## Working Directory

All intermediate assets for one model go in
`.model_enabler/<model_type>/`. Determine `<model_type>` from the `_class_name`
in the exported `model_index.json` (e.g. `FluxPipeline` → `flux`) and create the
directory if it does not exist. Never share this directory between different
model types.

## Rules

- Create `.py` files for all experiments — avoid inline multi-line Python snippets; keep shell commands minimal and only for build/run steps.
- Use a fixed seed (`generator=ov_genai.TorchGenerator(42)` in GenAI, `torch.Generator("cpu").manual_seed(42)` in diffusers/optimum) and identical `width`, `height`, `num_inference_steps`, `guidance_scale` and `strength` for every comparison.
- Use small sizes for debugging (e.g. `width=256`, `height=256`, `num_inference_steps=4`); use the model defaults only for the final check.
- After each step, verify **all checkpoint files** exist before proceeding. If any are missing, create them.
- Use the todo list tool to track step progress.
- **NEVER** invoke `optimum-cli`, `wwb`, or `llm_bench` directly for validation. Use the [model-checker](../model-checker/SKILL.md) skill.

## Reference

- [genai-image-gen-architecture.md](genai-image-gen-architecture.md) — GenAI image generation pipeline interfaces and new-model checklist. Read the "Adding a New Model — Checklist" section before Step 2.
- [text2image.md](text2image.md) — Test templates and debugging tips for `text-to-image` (Step 2).
- [image2image.md](image2image.md) — Test templates and debugging tips for `image-to-image` (Step 3).

---

## Step 1 — GenAI Enablement Design

**Goal:** Map the model into the GenAI image generation pipeline using the upstream analysis report.

### 1.1 Obtain the analysis report

Read `.model_analysis/<model_type>_analysis.md`.

If it does not exist, prefer asking the caller to invoke the `model-analysis` agent first. If that is not possible, produce an equivalent report yourself by following [`.github/agents/model-analysis.agent.md`](../../agents/model-analysis.agent.md) and write the result to the same path. Do not skip this artifact; later steps depend on it.

### 1.2 Check the exported IR layout

Inspect the exported IR directory:

- `model_index.json`: pipeline `_class_name` and the class of every component.
- Sub-model folders: `text_encoder*`, `tokenizer*`, `unet` or `transformer`, `vae_encoder`, `vae_decoder`, `scheduler`.
- `scheduler/scheduler_config.json`: scheduler `_class_name` and its parameters.

### 1.3 Design the mapping

Using the report and the IR layout, decide:

- **Closest GenAI pipeline**: compare component classes, latent layout (4D UNet latents vs packed transformer latents), text encoders and scheduler against existing implementations in `src/cpp/src/image_generation/*_pipeline.hpp`. Pick the closest one as the reference.
- **Required changes**: list files to create or modify (pipeline class, component models, scheduler, dispatch in `text2image_pipeline.cpp` / `image2image_pipeline.cpp`, Python bindings). Use the checklist in [genai-image-gen-architecture.md](genai-image-gen-architecture.md).
- **Gaps**: anything not covered by existing infrastructure (new text encoder, new positional embeddings, new latent packing, unsupported scheduler, extra conditioning inputs).
- **Image-to-image applicability**: whether the diffusers pipeline family has an image-to-image variant and the model ships a `vae_encoder`.

### Checkpoint

Append a `## GenAI Enablement Design` section to `.model_analysis/<model_type>_analysis.md`:

```
## GenAI Enablement Design
- Pipeline class_name: <class_name>
- Closest GenAI pipeline: <name> — because <reason>
- Scheduler: <scheduler class> — supported / needs implementation
- Required changes:
  - <file>: <what changes>
- Gaps: <items needing new infrastructure>
- Image-to-image: applicable / not applicable — <reason>
```

**Do not proceed to Step 2 until this section exists.**

---

## Step 2 — Text-to-Image Inference

**Goal:** `Text2ImagePipeline` generates an image that matches optimum-intel (`OVPipelineForText2Image`) for the same prompt, seed and parameters.

### 2.1 Implement C++ changes

Follow the "Adding a New Model — Checklist" in [genai-image-gen-architecture.md](genai-image-gen-architecture.md).

### 2.2 Build

Build and install GenAI into the active virtual environment as described in `src/docs/BUILD.md`.

### 2.3 Verify

Use the templates in [text2image.md](text2image.md):

1. GenAI generates an image without errors.
2. The image is not blank, not a single color, and contains no NaN/Inf.
3. The GenAI image is close to the optimum-intel image for the same inputs.

### Checkpoint

- `.model_enabler/<model_type>/t2i_genai.py`, `.model_enabler/<model_type>/t2i_optimum.py`
- `.model_enabler/<model_type>/t2i_genai.png`, `.model_enabler/<model_type>/t2i_optimum.png`
- `.model_enabler/<model_type>/t2i_compare.txt` with the comparison metric and verdict

**Do not proceed to Step 3 until all checkpoint files exist and the comparison passes.**

---

## Step 3 — Image-to-Image Inference

Run this step for `image-to-image`. For `text-to-image`, run it only if Step 1 marked image-to-image as applicable; otherwise record the reason and go to Step 4.

**Goal:** `Image2ImagePipeline` generates an image that matches optimum-intel (`OVPipelineForImage2Image`) for the same input image, prompt, `strength` and seed.

### 3.1 Implement C++ changes

- Add the pipeline to the dispatch in `src/cpp/src/image_generation/image2image_pipeline.cpp`.
- Implement the image-conditioned path in the pipeline class: `prepare_latents()` must encode `initial_image` with the VAE encoder and add noise according to `strength`.
- Check `check_inputs()` accepts `initial_image` and `strength`.

### 3.2 Build and verify

Rebuild, then use the templates in [image2image.md](image2image.md).

### Checkpoint

- `.model_enabler/<model_type>/i2i_genai.py`, `.model_enabler/<model_type>/i2i_optimum.py`
- `.model_enabler/<model_type>/i2i_genai.png`, `.model_enabler/<model_type>/i2i_optimum.png`
- `.model_enabler/<model_type>/i2i_compare.txt` with the comparison metric and verdict

---

## Step 4 — Repository Test Coverage

**Goal:** The new architecture is covered by `tests/python_tests`.

1. Find a tiny-random model for the architecture: the one referenced by optimum-intel tests for this model type, or one on the Hugging Face Hub (`optimum-intel-internal-testing/tiny-random-*`).
2. Register it in `IMAGE_GEN_MODELS` in `tests/python_tests/conftest.py`. If the Hub does not provide `pipeline_tag`, also add the export task to `IMAGE_GEN_MODEL_EXPORT_TASKS`.
3. Add the model ID constant and parametrize the relevant tests in `tests/python_tests/test_image_generation.py` (`Text2ImagePipeline`, and `Image2ImagePipeline` if supported). Use small sizes and `num_inference_steps=2`.
4. Run the tests:

```
python -m pytest tests/python_tests/test_image_generation.py -k <model_id_constant_or_name> -v
```

5. Re-run the [model-checker](../model-checker/SKILL.md) skill with `--skip-export` to validate llm_bench and WWB on the real model.

---

## Final Deliverables

- [ ] `.model_analysis/<model_type>_analysis.md` exists with the `## GenAI Enablement Design` section
- [ ] Step 2 checkpoint files exist and the text-to-image comparison passes
- [ ] Step 3 checkpoint files exist and the image-to-image comparison passes, or the reason it is not applicable is recorded
- [ ] Tiny-random model registered in `tests/python_tests/conftest.py` and tests pass
- [ ] model-checker passes with `--skip-export`
- [ ] Summary of changed files and design decisions for the final report

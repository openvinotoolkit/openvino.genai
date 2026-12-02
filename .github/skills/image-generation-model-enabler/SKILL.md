---
name: image-generation-model-enabler
description: "Enables diffusion models for GenAI image generation pipelines (Text2ImagePipeline, Image2ImagePipeline)."
argument-hint: "HuggingFace model_id and task (e.g. stabilityai/stable-diffusion-xl-base-1.0 image-generation, or text-to-image / image-to-image to enable only that mode), or a path to an already converted OpenVINO IR model directory (model_dir)."
---

# Image Generation Model Enabler

Enables a new diffusion model in the GenAI image generation pipelines. Follows a strict 4-step workflow with checkpoints.

## Input

- HuggingFace `model_id` and `task`, or path to an already exported OpenVINO IR directory. The task selects the **modes** to enable:

  | Task | Modes to enable |
  | --- | --- |
  | `image-generation` | Every mode the model supports, decided in Step 1.1 |
  | `text-to-image` | Only `text-to-image` (`Text2ImagePipeline`) |
  | `image-to-image` | Only `image-to-image` (`Image2ImagePipeline`) |

- **Recommended prerequisite**: `.model_analysis/<model_type>_analysis.md` produced by the `model-analysis` agent. If absent, the caller (or the user, if running this skill standalone) should invoke `model-analysis` first to avoid duplicating upstream inspection here. This skill does not invoke other agents itself.

## Working Directory

All intermediate assets for one model go in
`.model_enabler/<model_type>/`. Diffusion models have no top-level
`config.json`: determine `<model_type>` from the pipeline `_class_name` in
`model_index.json`, in lower snake case without the `Pipeline` suffix (e.g.
`FluxPipeline` → `flux`, `QwenImage21Pipeline` → `qwen_image21`), and create
the directory if it does not exist. Never share this directory between
different model types; this keeps parallel and resumed enablement runs isolated.

## Rules

- Create `.py` files for all experiments — avoid inline multi-line Python snippets; keep shell commands minimal and only for build/run steps.
- After each step, verify **all checkpoint files** exist before proceeding. If any are missing, create them.
- Use the todo list tool to track step progress.
- Enable only the modes selected in Step 1.1. Skip the step of a mode that is not selected.

## Reference

- [genai-image-gen-architecture.md](genai-image-gen-architecture.md) — GenAI image generation pipeline data flow, interfaces, and new-model checklist. Read the "Adding a New Model — Checklist" section before Step 2.

---

## Step 1 — GenAI Enablement Design

**Goal:** Select the modes and map the model into the GenAI image generation pipelines using the upstream analysis report.

### 1.1 Select the modes

If the task is `text-to-image` or `image-to-image`, the only mode is that task. Confirm the model supports it with the script below; if it does not, stop and report that the requested mode is not supported by the model.

If the task is `image-generation`, create and run `.model_enabler/<model_type>/detect_modes.py` with a diffusers version that provides the model's pipeline class:

```python
import inspect
import json
import sys

import diffusers
from diffusers.pipelines.auto_pipeline import (
    AUTO_IMAGE2IMAGE_PIPELINES_MAPPING,
    AUTO_TEXT2IMAGE_PIPELINES_MAPPING,
    _get_task_class,
)
from huggingface_hub import hf_hub_download

model_id = sys.argv[1]
class_name = json.load(open(hf_hub_download(model_id, "model_index.json")))["_class_name"]
call = inspect.signature(getattr(diffusers, class_name).__call__).parameters
modes = []
if _get_task_class(AUTO_TEXT2IMAGE_PIPELINES_MAPPING, class_name, False):
    modes.append("text-to-image")
if _get_task_class(AUTO_IMAGE2IMAGE_PIPELINES_MAPPING, class_name, False) or "image" in call:
    modes.append("image-to-image")
print(json.dumps({"class_name": class_name, "modes": modes or ["text-to-image"]}))
```

A mode is supported when diffusers maps the pipeline family to an AutoPipeline for that mode, or when the pipeline itself takes an `image` input (for example `QwenImage21Pipeline`). An unmapped family without an `image` input is a text-to-image pipeline.

When `image-to-image` is selected, also decide whether the model supports **multiple input images**: one prompt and several reference images that are combined into one output image (already supported in GenAI for `QwenImage21Pipeline`). The model supports it when:

1. the `image` argument of the diffusers pipeline `__call__` accepts a list (for example `list[PIL.Image.Image]`), and
2. the diffusers source treats that list as several condition images for one prompt (for example per-image condition latents or reference tokens), not as a batch of independent inputs.

Record the evidence (annotation and the relevant source lines). Step 3 confirms it with a reference run: one prompt with two images must produce a single image that differs from the single-image result.

### 1.2 Obtain the analysis report

Read `.model_analysis/<model_type>_analysis.md`.

If it does not exist, prefer asking the caller to invoke the `model-analysis` agent first (it is the canonical source for upstream facts). If that is not possible — e.g. running this skill standalone without the agent available — produce an equivalent report yourself by following the procedure in [`.github/agents/model-analysis.agent.md`](../../agents/model-analysis.agent.md) and write the result to the same path. Do not skip this artifact; later steps depend on it.

### 1.3 Design the mapping

Using the report and the exported IR (`model_index.json`, the component folders `text_encoder*`, `unet` or `transformer`, `vae_encoder`, `vae_decoder`, and `scheduler/scheduler_config.json`), decide:

- **Closest GenAI pipeline**: compare component classes, latent layout (4D UNet latents vs packed transformer latents), text encoders and scheduler against existing implementations in `src/cpp/src/image_generation/*_pipeline.hpp`. Pick the closest one as the reference.
- **Required changes**: list files to create or modify (pipeline class, component models, scheduler, dispatch in `text2image_pipeline.cpp` and/or `image2image_pipeline.cpp`, Python bindings). Use [genai-image-gen-architecture.md](genai-image-gen-architecture.md) "Adding a New Model — Checklist" as the structure.
- **Gaps**: anything in the report that existing GenAI infrastructure does not cover (new text encoder, positional ids, latent packing, unsupported scheduler, extra conditioning inputs). `image-to-image` additionally requires `vae_encoder` in the export.

### Checkpoint

Append a `## GenAI Enablement Design` section to `.model_analysis/<model_type>_analysis.md`:

```
## GenAI Enablement Design
- Pipeline class_name: <class_name>
- Modes: <selected modes> — <requested task, or detect_modes.py output>
- Multiple input images: supported / not supported / not applicable — <evidence>
- Closest GenAI pipeline: <name> — because <reason>
- Required changes:
  - <file>: <what changes>
- Gaps: <items needing new infrastructure>
```

**Do not proceed to Step 2 until this section exists.**

---

## Step 2 — Text-to-Image Inference

Run this step only if `text-to-image` is a selected mode.

**Goal:** `Text2ImagePipeline` generates an image that matches optimum-intel for the same prompt, seed, and parameters.

### 2.1 Implement C++ changes

Follow the checklist in [genai-image-gen-architecture.md](genai-image-gen-architecture.md) "Adding a New Model":

1. Add component model classes (header in `src/cpp/include/openvino/genai/image_generation/`, implementation in `src/cpp/src/image_generation/models/`) only when existing ones do not match the IR inputs/outputs
2. Create or extend the `<model>_pipeline.hpp` class deriving from `DiffusionPipeline`
3. Register the `_class_name` in both constructors and in the copy constructors in `text2image_pipeline.cpp`
4. Register the scheduler in `schedulers/types.cpp` and `scheduler.cpp` if it is missing
5. Set model defaults in `initialize_generation_config()`
6. Add Python bindings in `src/python/py_image_generation_models.cpp` and the stub in `src/python/openvino_genai/py_openvino_genai.pyi` for new public classes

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

Create and run `.model_enabler/<model_type>/test_text_to_image_compare.py` — compare GenAI vs optimum-intel on 3 prompts with a fixed seed:

```python
import numpy as np
import openvino_genai
import torch
from optimum.intel import OVPipelineForText2Image

model_dir = "<model_dir>"
out_dir = ".model_enabler/<model_type>"
width, height, steps, seed = 256, 256, 4, 42
prompts = ["a photo of a cat sitting on a sofa", "a red car on a mountain road", "a bowl of fruit on a table"]

ov_pipe = OVPipelineForText2Image.from_pretrained(model_dir, device="CPU")
pipe = openvino_genai.Text2ImagePipeline(model_dir, "CPU")

all_match = True
for index, prompt in enumerate(prompts):
    oi_image = ov_pipe(
        prompt,
        width=width,
        height=height,
        num_inference_steps=steps,
        generator=torch.Generator("cpu").manual_seed(seed),
    ).images[0]
    oi = np.asarray(oi_image.convert("RGB"), dtype=np.float32)

    result = pipe.generate(
        prompt,
        width=width,
        height=height,
        num_inference_steps=steps,
        generator=openvino_genai.TorchGenerator(seed),
    )
    genai = result.data[0].astype(np.float32)

    finite = np.isfinite(genai).all()
    not_constant = genai.std() > 1.0
    mean_abs_diff = np.abs(oi - genai).mean() if oi.shape == genai.shape else float("inf")
    match = finite and not_constant and mean_abs_diff < 2.0
    all_match = all_match and match

    oi_image.save(f"{out_dir}/t2i_{index}_optimum.png")
    np.save(f"{out_dir}/t2i_{index}_genai.npy", result.data[0])
    print(f"[{'MATCH' if match else 'MISMATCH'}] {prompt[:50]}")
    print(f"  shape OI={oi.shape} GenAI={genai.shape} mean_abs_diff={mean_abs_diff:.3f} std={genai.std():.2f}")

print(f"\nAll match: {all_match}")
```

Pass `guidance_scale` explicitly to both pipelines if the model defaults differ. The `mean_abs_diff < 2.0` bound (pixel scale 0-255) tolerates kernel-level f32 differences; the authoritative accuracy check is WWB run by the model-checker skill.

If outputs differ, compare tensors in the order of the "Pipeline Data Flow" in [genai-image-gen-architecture.md](genai-image-gen-architecture.md) and fix the first diverging stage:

1. **Text embeddings** — tokenizer `max_length`, padding side, which hidden state the denoiser consumes, `max_sequence_length` default
2. **Initial latents** — latent shape (channels, packing), `TorchGenerator` usage, scheduler `init_noise_sigma` / sigma scaling
3. **Timesteps** — compare the timestep list and the sigma shift of flow-matching schedulers
4. **First denoising step** — guidance (classifier-free with a doubled batch vs embedded guidance), extra denoiser inputs (pooled embeddings, time ids, positional ids)
5. **Decoded image** — VAE `scaling_factor` / `shift_factor` and latent unpacking before decode
6. **Shape errors** — width and height must be divisible by `vae_scale_factor * patch_size`; check `check_image_size()`

### Checkpoint

- [ ] Build succeeds
- [ ] `.model_enabler/<model_type>/test_text_to_image_compare.py` shows matching images for all prompts

**Do not proceed to Step 3 until text-to-image output matches optimum-intel.**

---

## Step 3 — Image-to-Image Inference

Run this step only if `image-to-image` is a selected mode.

**Goal:** `Image2ImagePipeline` generates an image that matches optimum-intel for the same input image, prompt, `strength`, and seed — and, when the model supports multiple input images, for the same list of input images.

### 3.1 Implement the image-conditioned path

If Step 2 was skipped, first apply 2.1 for the shared pipeline class and components. Then:

1. Register the `_class_name` in both constructors in `image2image_pipeline.cpp`
2. `prepare_latents()` must encode `initial_image` with the VAE encoder, apply the VAE `scaling_factor` / `shift_factor` and latent packing, and add noise at the first timestep kept by `strength`
3. `check_inputs()` must accept `initial_image` and `strength`

Key references:

- The closest model implementation identified in Step 1
- `image_processor.cpp` for resize and normalization utilities
- The diffusers image-to-image pipeline for the timestep truncation by `strength`

### 3.2 Implement multiple input images

Run this sub-step only if Step 1 marked multiple input images as supported.

`Image2ImagePipeline::generate(prompt, const std::vector<ov::Tensor>& images, ...)` is the entry point. The default `DiffusionPipeline::generate(prompt, initial_images, properties)` accepts exactly one image and rejects more. Use `qwen_image21_pipeline.hpp` as the reference implementation:

1. Override `generate(const std::string&, const std::vector<ov::Tensor>&, const ov::AnyMap&)` in the pipeline class and route the single-image `generate()` through it
2. Validate every image (`[1, H, W, 3]`, non-empty) and preprocess and resize each one independently, following the diffusers reference (per-image target size, aspect ratio, VAE scale factor)
3. Build the per-image conditioning exactly like diffusers: VAE-encoded condition latents, their positions/blocks, and the text-encoder image tokens when the text encoder is multimodal
4. Keep the single-image result unchanged: a list with one image must produce the same image as the single-image call
5. Update the error message in `diffusion_pipeline.hpp` and the `image` argument docstring in `src/python/py_image_generation_pipelines.cpp` that list which models accept several images

### 3.3 Build and verify

Rebuild as in 2.2, then create and run:

- `.model_enabler/<model_type>/test_image_to_image_compare.py` — compare GenAI vs optimum-intel on 3 prompts with the same input image, and, when multiple input images are supported, on 3 prompts with the same two input images

Set `MULTI_IMAGE = True` when Step 1 marked multiple input images as supported. Set `STRENGTH = None` for pipelines whose `__call__` has no `strength` argument (edit-style pipelines such as `QwenImage21Pipeline`).

```python
import numpy as np
import openvino_genai
import requests
import torch
from openvino import Tensor
from optimum.intel.openvino import OVPipelineForImage2Image
from PIL import Image

model_dir = "<model_dir>"
out_dir = ".model_enabler/<model_type>"
MULTI_IMAGE = False
STRENGTH = 0.8
width, height, steps, seed = 256, 256, 4, 42
# The first image is the one used by tools/llm_bench/prompts/stable-diffusion-i2i.jsonl.
image_urls = [
    "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/diffusers/cat.png",
    "http://images.cocodataset.org/val2017/000000152740.jpg",
]
prompts = ["a cat wearing a wizard hat", "a cat in the style of a watercolor painting", "a robot cat"]


def load(url: str) -> Image.Image:
    return Image.open(requests.get(url, stream=True).raw).convert("RGB")


sources = [load(url) for url in image_urls]
cases = [("single", sources[:1])] + ([("multi", sources)] if MULTI_IMAGE else [])
extra = {"width": width, "height": height, "num_inference_steps": steps}
if STRENGTH is not None:
    extra["strength"] = STRENGTH

ov_pipe = OVPipelineForImage2Image.from_pretrained(model_dir, device="CPU")
pipe = openvino_genai.Image2ImagePipeline(model_dir, "CPU")

all_match = True
single_results = {}
for case, images in cases:
    tensors = [Tensor(np.asarray(image, dtype=np.uint8)[None]) for image in images]
    for index, prompt in enumerate(prompts):
        oi_image = ov_pipe(
            prompt,
            image=images if len(images) > 1 else images[0],
            generator=torch.Generator("cpu").manual_seed(seed),
            **extra,
        ).images[0]
        oi = np.asarray(oi_image.convert("RGB"), dtype=np.float32)

        result = pipe.generate(
            prompt,
            tensors if len(tensors) > 1 else tensors[0],
            generator=openvino_genai.TorchGenerator(seed),
            **extra,
        )
        genai = result.data[0].astype(np.float32)

        one_output = result.data.shape[0] == 1
        finite = np.isfinite(genai).all()
        not_constant = genai.std() > 1.0
        mean_abs_diff = np.abs(oi - genai).mean() if oi.shape == genai.shape else float("inf")
        if case == "single":
            single_results[index] = genai
            differs = True
        else:
            # Several reference images must change the result, not only the first one.
            differs = np.abs(genai - single_results[index]).mean() > 1.0
        match = one_output and finite and not_constant and differs and mean_abs_diff < 2.0
        all_match = all_match and match

        oi_image.save(f"{out_dir}/i2i_{case}_{index}_optimum.png")
        Image.fromarray(result.data[0]).save(f"{out_dir}/i2i_{case}_{index}_genai.png")
        print(f"[{'MATCH' if match else 'MISMATCH'}] {case}: {prompt[:50]}")
        print(f"  mean_abs_diff={mean_abs_diff:.3f} std={genai.std():.2f} differs_from_single={differs}")

print(f"\nAll match: {all_match}")
```

When `STRENGTH` is set, keep `STRENGTH * steps` at least 1, otherwise no denoising step runs and the output is just the reconstructed input. Also check visually that the single-image outputs follow the input image.

If output differs, locate the first divergent stage rather than judging only
the final image. Compare, in order:

1. text encoder outputs;
2. preprocessed input image and VAE encoder latents;
3. timesteps after `strength` truncation and the noised initial latents;
4. the first denoiser output and the latents after the first scheduler step;
5. the VAE decoder input and the decoded image.

Also inspect effective precision at every stage. Verify actual tensor and
parameter dtypes; do not assume an fp32 export merely because the command
requested fp32.

Common causes:

1. **Preprocessing** — preprocessed image shape, value range (`[-1, 1]`), RGB order, and NHWC → NCHW layout against diffusers
2. **VAE encoding** — `initial_image` must be VAE-encoded and the latents scaled/shifted and packed like text-to-image latents
3. **Strength** — the timestep schedule must be truncated to `int(num_inference_steps * strength)` steps; compare the timestep lists
4. **Noise injection** — noise must be added to the image latents at the first kept timestep with `Scheduler::add_noise()`
5. **Output equals input** — `strength` is not applied or no denoising step ran

For multiple input images:

1. **Entry point** — the pipeline must override `generate(prompt, const std::vector<ov::Tensor>&, properties)`; the `DiffusionPipeline` default rejects more than one image
2. **Per-image preprocessing** — each image is resized to its own target size from its aspect ratio; compare the per-image sizes with diffusers
3. **Condition latents** — compare the VAE-encoded latents and their positions/blocks for every image, in input order
4. **Text-encoder image tokens** — for multimodal text encoders, compare the image placeholders and vision tokens for every image in the prompt
5. **Single image as a list** — a one-element list must reproduce the single-image result exactly
6. **Static shapes** — `reshape()` fixes the VAE encoder input size; images with a different aspect ratio are rejected, see `qwen_image21_pipeline.hpp`

### Checkpoint

- [ ] Build succeeds
- [ ] `.model_enabler/<model_type>/test_image_to_image_compare.py` shows matching images for all prompts
- [ ] When multiple input images are supported: the multi-image cases match, produce one image, and differ from the single-image result

WWB (`--model-type image-to-image`) and llm_bench pass a single input image per sample, so they do not cover multiple input images. The comparison script and the repository test are the validation for that use case; state this in the final report.

---

## Step 4 — Repository Test Coverage

Every newly enabled model must add repository tests for every selected mode:

1. **Find the tiny-random model id**:
   - First infer it from the optimum-intel model description, tests, or release notes when available.
   - If it is not documented there, look it up directly on HuggingFace Hub.
   - Matching the `optimum-intel-internal-testing/tiny-random-*` prefix, for example `optimum-intel-internal-testing/tiny-random-flux`.
2. **Add the model to image generation Python tests**:
   - Register the tiny-random model in `IMAGE_GEN_MODELS` in `tests/python_tests/conftest.py`. If the Hub does not provide `pipeline_tag`, also add the export task to `IMAGE_GEN_MODEL_EXPORT_TASKS`.
   - Add the model ID constant and parametrize the tests in `tests/python_tests/test_image_generation.py` for `Text2ImagePipeline` and/or `Image2ImagePipeline`, matching the selected modes. Use small sizes and `num_inference_steps=2`.
   - For multiple input images, add the model to `test_image2image_with_several_images`; otherwise add it to `test_image2image_rejects_several_images` so the single-image restriction stays covered.
   - Use the existing `image_generation_model` fixture and converted-model cache helpers; do not use the full-size model in repository tests.
3. **Validate locally**:
   - Run the narrow pytest target for the added or modified tests from the activated virtual environment.
   - If the test cannot run locally, document the exact command, blocker, and expected CI coverage.

Before adding a tiny-model ID to a test matrix, verify that it exists, is
accessible without a developer's private cache, preserves the real
architecture identity, and can execute every selected mode. Never add a
guessed or not-yet-published Hub ID and then treat HTTP 401/403/404 as a
passing test. If repository policy requires a hosted fixture and publication
is unavailable, report a test-fixture blocker and leave enablement incomplete.

Do not report successful enablement after GenAI source changes unless the test
is added and its exact pytest result is recorded. If local execution is
blocked, add the test and report the exact blocker and expected CI coverage.
Confirm that the narrow pytest command collected at least one test; a passing
command with every test deselected is not validation.

---

## Final Deliverables

Before declaring the model enabled:

- [ ] `.model_analysis/<model_type>_analysis.md` exists with the `## GenAI Enablement Design` section listing the selected modes and multiple-input-image support
- [ ] All test scripts for the selected modes, including the multi-image cases when supported, exist and pass in `.model_enabler/<model_type>/`
- [ ] Tiny-random repository coverage is added under `tests/python_tests/` for every selected mode
- [ ] Narrow pytest command/result, or the exact local blocker, is recorded
- [ ] `git diff --name-only` contains the intended source, test, and docs files only
- [ ] No debug prints, scratch artifacts, local absolute paths, or unrelated edits remain

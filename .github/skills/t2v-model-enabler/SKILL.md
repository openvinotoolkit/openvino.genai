---
name: t2v-model-enabler
description: "Enables a text-to-video (and image-/video-conditioned) diffusion model in the GenAI video generation pipelines (Text2VideoPipeline, Image2VideoPipeline). Use when: adding a new video model family or a new version of a supported one (e.g. LTX-Video, LTX-2, LTX-2.3, Wan2.2), porting a diffusers video pipeline to C++, or debugging a GenAI-vs-optimum-intel/diffusers mismatch in a video pipeline."
argument-hint: "HuggingFace model_id of the diffusers pipeline (e.g. diffusers/LTX-2.3-Diffusers), or a path to an OpenVINO export made by optimum-intel or genai-cli."
---

# Text-to-Video Model Enabler

Enables a diffusers video pipeline in GenAI. The GenAI pipeline is a C++ port of the diffusers `__call__`: the
models run as OpenVINO IRs exported by optimum-intel or by a native genai-cli exporter, and everything between them
(noise, schedule, guidance math, positions, packing, post-processing) is host code that must reproduce the reference
exactly. The workflow is built around proving that, stage by stage.

## Input

- The diffusers repo id (e.g. `diffusers/LTX-2.3-Diffusers`) and its tiny test fixture if one exists
  (`optimum-intel-internal-testing/tiny-random-<model>`), or a path to an existing OpenVINO export.
- The export path, one of:
  - **optimum-intel**: the optimum-intel version that exports the model.
  - **genai-cli**: the model type has a native exporter (`get_native_exporter(<model_type>, None)` in
    `openvino_genai._cli.exporters` returns one). The exporter pins the transformers version the export and the
    reference run with (`TRANSFORMERS_VERSION`). genai-cli has no native diffusers exporter yet: a diffusers
    repository goes to optimum-intel. A native export of a video pipeline first needs the capabilities the
    `update-genai-cli` skill lists as missing (recognising a diffusers repository by the `_class_name` of
    `model_index.json`, overlaying a pinned diffusers version, `TRANSFORMERS_VERSION = None`).

  GenAI cannot run what neither exports. If optimum-intel cannot export the model and there is no native exporter,
  the export is a prerequisite: write the exporter with the `update-genai-cli` skill first
  (`.github/skills/update-genai-cli/SKILL.md`), designing its IR contract together with the pipeline (Step 1).

## Working Directory

Keep all scripts, reference dumps and notes for one model in `.model_enabler/<model_type>/`, where `<model_type>` is
the transformer's `_class_name` family or the pipeline `_class_name` from `model_index.json`. Never share it between
models.

## Rules

- Write every experiment as a `.py` file in the working directory; keep shell commands to build/run steps.
- Validate on the tiny fixture first (seconds per run), on the full model last (tens of minutes per video on CPU).
- Choose the reference by the export path:
  - **optimum-intel export**: compare against **optimum-intel's OpenVINO pipeline on the same export**, not against
    diffusers directly: both then run the same IRs, so any difference is host code. Compare optimum-intel against
    diffusers separately.
  - **genai-cli export**: skip the optimum-intel comparison, optimum-intel has no pipeline for the model or cannot
    load the export. Compare against the **diffusers pipeline on the original checkpoint**, run in fp32 with the
    library versions the exporter pins. A difference is then either host code or the export:
    bisect it with the components step (see [video-validation.md](video-validation.md)).
- Never reason about a mismatch from end results alone. Bisect it: tokens → text embeddings → per-step latents →
  decoded video (see [video-validation.md](video-validation.md)).
- After each step, check the checkpoint exists before moving on. Track steps with the todo list.

## Reference

- [genai-t2v-architecture.md](genai-t2v-architecture.md): how the video pipelines are put together, the interfaces a
  new model implements, the export contracts, and the checklist of files to touch. Read it before Step 2.
- [video-validation.md](video-validation.md): exporting, generating references, comparing videos and audio, bisecting
  mismatches, full-size wwb runs. Read it before Step 3.
- [scripts/make_reference.py](scripts/make_reference.py) and [scripts/compare_genai.py](scripts/compare_genai.py): the
  reference video (diffusers or optimum-intel) and the GenAI comparison against it.
- `.github/skills/update-genai-cli/SKILL.md`: writing or changing a native genai-cli exporter, its tests and docs.
- `.github/skills/tests-and-cache/SKILL.md`: how the Python tests find and cache exported models.

---

## Step 1 — Analyze the reference pipeline and the export

**Goal:** know exactly what the diffusers pipeline computes and what the OpenVINO export provides.

1. Export the tiny fixture with optimum-intel or genai-cli, tokenizer included (`optimum-cli export openvino --model <id>
   --task text-to-video <dir>` or `genai-cli export -m <id> --task text-to-video <dir>`; see
   [video-validation.md](video-validation.md), "Export").
2. Inventory the export: `model_index.json` (component class names; `[null, null]` entries are absent components),
   every `*.xml` IR (a component may have several, e.g. a VAE decoder with a separate per-frame step) with its
   input/output names, element types and partial shapes, its `rt_info`, every component `config.json`, the scheduler
   config. Write a script that prints this; do not read XML by hand.
   Diff it against the original diffusers `model_index.json`: every non-null component there must be exported,
   including optional ones the text-to-video path does not use (VAE encoders, prompt enhancer, processor). Report
   missing ones as an optimum-intel or genai-cli prerequisite.
3. Read the diffusers pipeline `__call__` end to end and list, in order:
   - text encoding: tokenizer settings (padding side, max length, BOS), which hidden states are used and how they
     are packed (Wan zeroes the embeddings of padding tokens);
   - every model call with its exact inputs, including host-computed ones (positions, RoPE, masks, timesteps; Wan2.2
     TI2V passes a timestep per latent token with `expand_timesteps`);
   - the noise: shape and layout at the moment `randn_tensor` is called, and the order of all random draws;
   - the schedule: `set_timesteps` arguments, dynamic shifting, `mu`, custom `sigmas`, `flow_shift`;
   - guidance: which passes run (batched or separate calls), in which space (velocity or x0) the terms are combined,
     rescaling;
   - decoding and post-processing (chunked VAE decoding with a feature cache, as Wan's), audio if any;
   - `check_inputs` and the size adjustments: what raises, what is rounded with a warning;
   - every default of `__call__`, and which of them the model card says to override (distilled checkpoints).
4. Read how the export was made:
   - **optimum-intel**: its OpenVINO pipeline for the model (`optimum/intel/openvino/modeling_diffusion.py`): what it
     computes on the host, which flags it **baked into the IR at trace time** (anything the patcher fixed rather than
     exposed as an input), and which IR inputs it feeds.
   - **genai-cli**: the exporter, `src/python/openvino_genai/_cli/exporters/<model_type>/export.py` (the reference
     exporter is `molmo2/`). There is no OpenVINO Python pipeline: diffusers `__call__` is the host-side reference.
     Read the traced wrapper modules (their `forward` signature is the IR interface), every patched forward (what it
     rewrites for tracing or for OpenVINO and why it stays equal to diffusers), what is baked in at trace time (for
     Wan2.2: the first-chunk flag of the whole-video VAE decoder, one timestep embedding per latent frame), the
     `rt_info` it sets (runtime options such as `ACTIVATIONS_SCALE_FACTOR`), the dynamic dimensions it keeps, and the
     IRs it adds for GenAI only (for Wan2.2: a VAE decoder step with a cache, for frame-by-frame decoding).
   - **No exporter yet**: design the IR contract with the pipeline. Prefer the layout and IR names of an optimum-intel
     export of the same or a similar model, so optimum-intel can load it too; add what GenAI needs on top (inputs the
     host computes, extra IRs for bounded memory). Then implement it with the `update-genai-cli` skill.
5. Find the closest existing GenAI pipeline (`ltx_pipeline.hpp` for LTX-Video, `ltx2_pipeline.hpp` for LTX-2.x) and
   diff the reference against it.

### Checkpoint

`.model_enabler/<model_type>/design.md` with:

```
## Reference
- Export path: <optimum-intel version | genai-cli exporter, pinned transformers / diffusers>
- Components and IR interfaces: <table>
- Host-side computations: <list, with the diffusers code they port>
- Random draws: <shape, layout, order>
- Input checks and size adjustments: <what raises, what is rounded>
- Defaults: <__call__ defaults, and the recommended overrides>
- Baked-in export choices: <flags and rewrites fixed at trace time>
## GenAI design
- Closest pipeline: <file> — differences: <list>
- New or changed files: <list, per the architecture checklist>
- Version detection: <how the pipeline tells this model/version apart, from config keys or model_index>
```

---

## Step 2 — Implement the components

**Goal:** every model wrapper produces the reference's outputs for identical inputs. The reference is optimum-intel's
wrapper for an optimum-intel export, and the PyTorch module the exporter traced (in fp32) for a genai-cli export.

1. For each IR without a GenAI wrapper, add a class following an existing one (`ltx2_vocoder` is the smallest):
   constructor reading the model and `config.json`, `compile`, `clone`, `reshape`, `infer`. Return owned tensors where
   the next call would overwrite the request's output. Decide whether the wrapper is public: a header in
   `src/cpp/include/openvino/genai/video_generation/` with `OPENVINO_GENAI_EXPORTS` is API and needs Python bindings,
   stubs and docs (the LTX wrappers). A wrapper only the pipeline uses can stay private: header and source in
   `src/cpp/src/video_generation/models/`, without the export macro (reviewers asked for this when Wan2.2 was
   enabled).
2. Port host-side computations next to the wrapper that consumes them (e.g. RoPE in the transformer wrapper).
   Reproduce the reference's precision exactly (fp64 where it uses fp64, Python's round-half-to-even where it
   rounds). Validate every config value the wrapper divides by, casts to an integer or reads into `size_t` (patch
   sizes, scale factors, `latents_std`).
3. Compare each component with identical inputs:
   - a public wrapper: through its binding in `src/python/py_video_generation_models.cpp`;
   - a private wrapper, or any IR: run the IR with `ov.Core().compile_model(xml, "CPU",
     {"INFERENCE_PRECISION_HINT": "f32"})` and feed the same inputs to the reference. For a genai-cli export, build
     the exporter's wrapper modules on the fp32 diffusers model, with the exporter's patches applied.

### Checkpoint

`.model_enabler/<model_type>/components.md`: per component, the max abs diff against the reference with identical
inputs. Expect ~1e-6 at f32 against optimum-intel (same IR), ~1e-5 against PyTorch.

---

## Step 3 — Implement the pipeline

**Goal:** `Text2VideoPipeline` reproduces the reference's video and audio for the same seed.

1. Dispatch: add the `model_index.json` class to `text2video_pipeline.cpp` (and `image2video_pipeline.cpp` if
   supported), or extend the existing pipeline's version detection.
2. Defaults: add a `<MODEL>_DEFAULT_CONFIG`. `VideoGenerationConfig` defaults are positional aggregates — append new
   config fields at the end of the struct, never in the middle. Select the defaults from a config key that tells the
   versions apart, and say in a comment which key and why (LTX-2: the transformer's `perturbed_attn` selects the
   LTX-2.3 defaults).
3. `generate`: port `__call__` in order, `check_inputs` and the size adjustments included (raise where diffusers
   raises, round where it rounds). Draw noise with the reference's exact shapes, layouts and order. Combine guidance in
   the same space as the reference. Reject config fields the model cannot honour instead of ignoring them.
4. `reshape_models`, `compile` (including the deferred per-stage GPU path), `clone`, `replace_defaults`, `decode`.
   Check every call sequence the base class allows: `reshape` with or without CFG then `generate` with the other,
   switching the guidance scale between `generate` calls, `decode` of callback latents.
5. New config fields: field + `ov::Property` in `generation_config.hpp`, parsing in `generation_config_utils.cpp`
   (`update_generation_config`, and validation), `def_readwrite` in `py_video_generation_pipelines.cpp`, and in
   `py_utils.cpp` if Python must convert a list or custom type for it.
6. Compare with [scripts/make_reference.py](scripts/make_reference.py) and
   [scripts/compare_genai.py](scripts/compare_genai.py) (see [video-validation.md](video-validation.md)).

### Checkpoint

`.model_enabler/<model_type>/parity.md`: tiny-model video max abs diff (0–255) and audio max abs diff against the
reference, for text-to-video with the default config and with the reference's recommended settings. Expect video ≤ 1
(rounding) against both optimum-intel and diffusers at f32, and audio ~1e-6 against optimum-intel.

---

## Step 4 — Tests, docs, samples

1. Tests in `tests/python_tests/test_video_generation.py`: add the tiny fixture to `VIDEO_GEN_MODELS`; cover the
   default config values, output shapes (video and audio), determinism, static reshape, every new config field,
   error paths, and the call sequences of Step 3.4. Add the model to the shared parametrizations that apply to it
   (e.g. `test_decode_metrics_initialized`).
2. Parity tests:
   - **optimum-intel export**: a parity test against optimum-intel that skips when the installed optimum-intel
     cannot run it.
   - **genai-cli export**: the exporter's tests in `tests/python_tests/genai_cli/` (see the `update-genai-cli` skill,
     "Tests"). `test_inference.py` compares each task with its reference script in `REFERENCES`, run in a subprocess
     with the exporter's pinned versions, and `test_every_task_has_reference` requires one per exported task: add a
     `references/text_to_video.py` running the diffusers pipeline, and a test comparing the GenAI video with it.
     Add tests for the IRs only GenAI uses (e.g. a per-frame decoder step against the whole-video decoder) and for
     shapes the CPU plugin accepts but others reject (reshape to the smallest static shapes). Each export of a
     diffusers fixture costs about a minute: check that the genai-cli job still fits the `timeout` of
     `genai-cli tests` in `.github/workflows/test_matrices/*/wheel_tests.yml`.
3. Docs: a row in `site/docs/supported-models/_components/video-generation-models-table/models.ts`; the export
   command and model notes in `samples/python/video_generation/README.md`; for a genai-cli export, a row in the
   genai-cli table of `site/docs/guides/model-preparation/convert-to-openvino.mdx`.
4. Samples: make sure the existing samples do not hard-code settings that break the new model (e.g. a step count
   or guidance scale that overrides a distilled model's defaults); add the tiny fixture to
   `tests/python_tests/samples/conftest.py` and the text-to-video sample tests; add a model-specific sample only for
   features the generic ones cannot show.
5. wwb: check that `tools/who_what_benchmark/whowhatbench/text2video_evaluator.py` passes the settings the model
   needs to the GenAI pipeline, and what it does with the ones the pipeline does not support.

### Checkpoint

The video generation tests pass, the new tests included; for a genai-cli export, the `genai_cli` tests too.

---

## Step 5 — Full-size validation

Run the full model through GenAI with its recommended settings on wwb's prompts and score it with wwb against the
diffusers ground truth (see [video-validation.md](video-validation.md)). For an optimum-intel export, score the
optimum-intel export the same way: the GenAI score should match optimum-intel's, and GenAI-vs-optimum-intel similarity
should be close to 1.0. For a genai-cli export, there is no optimum-intel target: compare GenAI against the ground truth
and read the per-prompt scores. Run the full model on GPU as well when the export targets it. Record peak memory
(`/usr/bin/time -v`).

### Checkpoint

`.model_enabler/<model_type>/full_size.md`: wwb scores (GenAI vs ground truth, and for an optimum-intel export
optimum-intel vs ground truth and GenAI vs optimum-intel), time per video, peak RSS.

---

## Pitfalls seen while enabling LTX-2.x and Wan2.2

| Symptom | Cause |
|---|---|
| Video latents drift ~1e-2 on the tiny model, audio matches | Tiny fixtures map every word to `<unk>`; HF merges a run of unknowns into one token, the OpenVINO tokenizer does not. Use `prompt=""` for tiny parity. |
| Same seed, different video | Noise drawn in a different layout or order: diffusers pipelines of one family differ (5D `[B,C,F,H,W]` then packed vs drawn packed). |
| Conditioned outputs differ, text-to-video matches | A flag baked into the export at trace time differs from the reference's default for that diffusers version. GenAI cannot see it; check what the patcher traced. |
| Generated text (prompt enhancer, captions) diverges after some tokens | A generation setting that GenAI applies differently (e.g. `no_repeat_ngram_size`), or prompt ids missing from the sampler history. Compare against HF token by token. |
| Image-conditioned output differs completely | Resizing that does not match PIL bit for bit. Use GenAI's Pillow ports (`bicubic_resize`/`bilinear_resize` in `visual_language/clip.cpp`), not OpenVINO's `*_PILLOW` interpolation. |
| A frame count or duration is off by one grid step | Python's `round` is half-to-even; use `std::nearbyint`. |
| A default config value lands in the wrong field | A field inserted mid-struct into `VideoGenerationConfig`. Append only. |
| A full-size CPU run is killed | GenAI compiles every component at construction on CPU; text encoder + transformer can exceed RAM. Check peak RSS on a short run first. |
| GenAI on a genai-cli export differs from the diffusers reference although every component matches | The reference ran with other transformers or diffusers versions than the exporter pins. Run it with the pinned versions. |
| Runs on CPU, fails on GPU at compile or inference (Wan2.2 VAE decoding one latent frame: `Kernel after dilation has size (dim: 3) larger than the data shape`) | The CPU plugin does not run shape inference checks with dynamic shapes and returns an empty tensor; the GPU plugin does. Reshape every IR to the smallest static shapes the pipeline uses (`ov.Model.reshape`) and fix the export (for Wan2.2: pad the temporal upsampling input). |
| Tiny and short full-size videos match, larger ones are wrong from some frame on (Wan2.2 at 720p from the 13th latent frame) | The CPU plugin computes `Gather` on the last axis wrong past 2^24 output elements with dynamic shapes. Avoid the patterns that convert to it (`unflatten(-1, (-1, 2)).unbind(-1)`); take pairs with `split`. Compare long sequences, not only the tiny model. |
| The transformer needs tens of GB at 720p, or runs slowly | Per-token tensors in the graph (Wan2.2 `expand_timesteps`: timestep embeddings and modulations `[B, tokens, 6, dim]`), or an unfused rotary embedding. Compute per latent frame where diffusers gives all tokens of a frame the same value; check fusions with `compiled.get_runtime_model()` (count the `RoPE` nodes). |
| VAE memory grows with the number of frames | diffusers decodes chunk by chunk with a feature cache, the whole-video IR does not. Export a decoder step with the cache as inputs and outputs and decode frame by frame (done for Wan2.2). |
| The second `generate` call fails in the text encoder after the guidance scale changed (`roi_end <= max_dim`) | A shared encoder kept the input shape of the previous call (one prompt without CFG, two with it). Set the input shape on every call. |
| CFG silently has no effect after `reshape(..., guidance_scale<=1)` | The shared batch logic keeps a multiplier of 1 for a model compiled without CFG. When the CFG passes are separate transformer calls (Wan2.2), only the text encoder depends on the batch: encode the prompts one by one. |

# Video Validation

How to run a video model through GenAI, check its frames and audio against the reference, and find where a
mismatch comes from. Keep the scripts in `.model_enabler/<model_type>/`.

## Environments

Use two Python environments and exchange results through `.npz` files:

- **Reference**: diffusers and torch, plus optimum-intel for an optimum-intel export (a version that exports the
  model). Produces exports and reference outputs. For a genai-cli export, use the transformers and diffusers versions
  the exporter pins (`get_native_exporter(<model_type>, None).requirements()`, e.g. `transformers==5.15.1` and
  `diffusers==0.41.0` for Wan): genai-cli itself exports with them, and a reference run with other versions can differ.
  Without such an environment, overlay them with uv, as genai-cli and its tests do:
  `uv run --no-project --with transformers==<x> --with diffusers==<y> python <script>`.
- **GenAI**: the editable GenAI build (see `genai-t2v-architecture.md`, "Build and Run Notes"). If its import fails
  on `libopenvino_*.so`, set `LD_LIBRARY_PATH=<venv>/lib/python3.*/site-packages/openvino/libs`.

GenAI's test environment pins its own optimum-intel/transformers/diffusers (`tests/python_tests/requirements.txt`),
which may be too old to export a new model; the reference environment does not have to match it.

## Export

```bash
# optimum-intel. Tiny fixture: seconds per run, random weights
optimum-cli export openvino --model optimum-intel-internal-testing/tiny-random-<model> --task text-to-video tiny_ov
# Full model
optimum-cli export openvino --model <org>/<model> --task text-to-video full_ov

# genai-cli: the same options; models with a native exporter are converted by genai-cli, others go to optimum-intel
genai-cli export -m optimum-intel-internal-testing/tiny-random-<model> --task text-to-video tiny_ov
genai-cli export -m <org>/<model> --task text-to-video full_ov
```

From Python, optimum-intel's `main_export(model_id, Path(out), task="text-to-video", convert_tokenizer=True)`: without
`convert_tokenizer=True` there is no `openvino_tokenizer.xml`, and GenAI cannot encode prompts. genai-cli converts the
tokenizer unless `--disable-convert-tokenizer` is given. Without `--weight-format`, both compress the components
with more than 1B weights to int8: export with `--weight-format fp32` for parity runs against an fp32 reference.

genai-cli re-executes itself with the exporter's pinned transformers and diffusers (overlaid with uv), so it needs
`uv` on `PATH` when the environment has other versions.

Check the export before anything else: component list in `model_index.json`, IR inputs/outputs, `rt_info` flags
(`ov.Core().read_model(xml).has_rt_info([...])`).

## Reference Outputs

Run [scripts/make_reference.py](scripts/make_reference.py) in the reference environment. It generates at f32 with a
fixed seed and saves the video as uint8 `[B, F, H, W, 3]` (the GenAI layout), the audio if any, and the call settings,
which the comparison passes to GenAI unchanged:

```bash
# optimum-intel export: optimum-intel's OpenVINO pipeline on the same export
python .github/skills/t2v-model-enabler/scripts/make_reference.py \
    --reference optimum-intel --model tiny_ov --out ref.npz \
    --height 64 --width 64 --num-frames 17 --frame-rate 24 --steps 2

# genai-cli export: the diffusers pipeline on the original checkpoint, with the exporter's pinned versions
python .github/skills/t2v-model-enabler/scripts/make_reference.py \
    --reference diffusers --model optimum-intel-internal-testing/tiny-random-<model> --out ref.npz \
    --prompt "A cat walks on the grass, realistic style." --negative-prompt "blurry, low quality" \
    --height 32 --width 64 --num-frames 9 --steps 3 --guidance-scale 3.0 --extra '{"max_sequence_length": 128}'
```

Pass every setting the model's defaults depend on explicitly: the defaults of the reference and of GenAI may differ.
Settings without an option go in `--extra` as JSON. Keep `--prompt ""` for tiny fixtures whose vocabulary maps every
word to `<unk>` (see "Known Causes"); fixtures with a real vocabulary (Wan's UMT5) take a real prompt.

For an optimum-intel export, validate optimum-intel against diffusers on the same inputs separately (optimum-intel's
own tests do), so a GenAI comparison only has the host code left to explain.

## GenAI Run and Comparison

Run [scripts/compare_genai.py](scripts/compare_genai.py) in the GenAI environment. It runs `Text2VideoPipeline` on CPU
at f32 with the reference's settings and seed, prints the video max, mean and per-frame max abs diff and the audio max
abs diff, and exits with a non-zero code on a mismatch:

```bash
python .github/skills/t2v-model-enabler/scripts/compare_genai.py --model-dir tiny_ov --reference ref.npz
```

`--save genai.npz` keeps the GenAI output. `TorchGenerator(seed)` reproduces `torch.Generator().manual_seed(seed)`
draws, so both sides start from the same noise only if they draw the same shapes in the same order. `CppStdGenerator`
(GenAI's default) does not match torch.

Expected on the tiny model at f32:

| Reference | Video | Audio |
|---|---|---|
| optimum-intel, same export | max ≤ 1 (out of 255, rounding), mean ≪ 0.01 (Wan: 0; LTX-2: 1) | ~1e-6 (LTX-2: 3e-8) |
| diffusers, genai-cli export | max ≤ 1, mean ≪ 0.01 (Wan: max 1, mean 3e-4) | — |
| any | max a few levels, mean ~0.4: not rounding, bisect | |

## Bisecting a Mismatch

Work from the inputs forward and stop at the first stage that differs.

1. **Tokens.** Compare GenAI's tokenizer (`ov_genai.Tokenizer(<dir>/tokenizer).encode(text, add_special_tokens=True)`)
   with HF's (`AutoTokenizer.from_pretrained(<dir>/tokenizer)`), padding side and padding to `max_sequence_length`
   included.
2. **Components with identical inputs.** Feed the same tensors to GenAI and to the reference:
   - optimum-intel export: GenAI's Python-bound wrappers (`ov_genai.LTX2TextConnectors(...).infer`,
     `LTX2VideoTransformer3DModel` with `set_rope_coords`, `set_hidden_states`, `infer`) against optimum-intel's
     wrappers (`pipe.connectors(...)`, `pipe.transformer(...)`);
   - genai-cli export, or a private wrapper: the IR compiled at f32 (`ov.Core().compile_model(xml, "CPU",
     {"INFERENCE_PRECISION_HINT": "f32"})`) against the module the exporter traced, built on the fp32 diffusers model
     with the exporter's patches (Wan: `_build_export_modules()`, `_patch_vae_for_export`), and against the
     unpatched diffusers module, which tells an export rewrite from a tracing problem.

   A match (~1e-6 against the same IR, ~1e-5 against PyTorch) clears the component and its host-side inputs (RoPE,
   masks). For IRs that split one diffusers call (Wan's VAE decoder with cache), check that running them in sequence
   gives the output of the whole-video IR.
3. **Per-step latents.** Record the latents after every step on both sides and compare them step by step:
   - GenAI: `generate(..., callback=lambda step, total, latent: steps.append(np.array(latent.data)) or False)`
   - optimum-intel or diffusers: `pipe(..., callback_on_step_end=fn)` with
     `fn = lambda pipe, i, t, kw: steps.append(kw["latents"].clone().numpy()) or kw`
   A difference already at step 0 is in the noise, the conditioning, or the transformer's inputs. One that grows
   from a small step-0 value is in a model input. One that appears at a later step is in the schedule or the
   guidance.
4. **Decoding.** Same final latents but different frames: unpacking, denormalization, VAE post-processing, or a
   decoding split into several IR calls. GenAI's `decode(latent)` decodes callback latents alone.

## Known Causes

| Symptom | Cause | Check |
|---|---|---|
| Video drifts ~1e-2, audio matches, tiny model only | Tiny fixtures map every word to `<unk>`; HF merges a run of them into one token, the OpenVINO tokenizer emits one per character. | Step 1. Use `prompt=""` for tiny parity; the problem does not exist on real vocabularies. |
| Different from step 0, same seed | Noise drawn in another shape, layout or order (e.g. `[B,C,F,H,W]` then packed vs `[B,S,C]`; video before audio). | Read the reference's `prepare_latents` / `prepare_audio_latents`. |
| Matches until conditioning is involved | A trace-time flag in the export differs from the reference default of that diffusers version (LTX-2: `use_cross_timestep`). | Run the reference with the flag the export traced. |
| Small per-step growth everywhere | Host-side position or RoPE precision (fp32 vs fp64), a shifted schedule. | Step 2 with the coordinates the reference computes. |
| Off by one frame or one grid step | Python `round` is half-to-even (`std::nearbyint`), integer flooring of sizes. | Compare the derived sizes directly. |
| Different video size than the reference | diffusers rounds sizes down with a warning (Wan: to multiples of VAE scale × patch size, frames to `4k + 1`) after `check_inputs` rejected others. | Port `check_inputs` and the rounding; compare the output shapes. |
| Image-conditioned outputs differ | Resizing that is not bit-exact with PIL. | Compare the resized image arrays. |
| Generated text diverges (prompt enhancer) | Decoding settings applied differently (`no_repeat_ngram_size`), prompt tokens missing from the sampler history, image preprocessing. | Compare token by token against HF `generate`. |
| genai-cli export: GenAI and the IRs differ from diffusers, every host step matches | The reference ran with other transformers or diffusers versions than the exporter pins, or an export rewrite is not exact for these sizes. | Rerun the reference with the pinned versions; Step 2 against the unpatched module. |
| Tiny model exact, full model wrong from some frame or resolution on | A plugin bug that only shows on large tensors (CPU `Gather` on the last axis past 2^24 output elements with dynamic shapes). | Step 2 on the full model with the full sizes, per component; then minimize to one operation. |
| CPU runs, GPU fails | The CPU plugin skips shape inference checks with dynamic shapes (e.g. a convolution kernel longer than its input gives an empty tensor). | `ov.Model.reshape` every IR to the static shapes the pipeline uses, including the smallest ones. |

## Looking at the Frames

Numbers first, but look at the video when a number is borderline or a full-size output is suspicious:

```bash
# frames 0, middle and last side by side
ffmpeg -v error -y -i video.mp4 -vf "select=eq(n\,0)+eq(n\,60)+eq(n\,120),scale=320:-1,tile=3x1" -frames:v 1 frames.png
```

Then read `frames.png` with the image viewer tool. For the audio, check the level and duration (`soundfile`) before
listening: LTX-2 audio follows the prompt's description of the sound, so a quiet prompt gives quiet audio, which is
not an export error.

## Full-Size Validation with wwb

1. Ground truth: diffusers videos for wwb's default prompts with the recommended settings, and their `gt.csv`. Reuse
   an existing one when it was made with the settings you compare.
2. GenAI target: generate the same prompts, sizes, frame count, frame rate and seed with GenAI, write
   `target/video_<i>.mp4` and a `target.csv` with the GT's columns (`prompt`, `negative_prompt`, `width`, `height`,
   `guidance_scale`, `videos`). Use a script rather than wwb's GenAI runner when the model needs settings wwb does not
   pass: wwb's runner always passes `num_inference_steps`, which replaces a custom (e.g. distilled) schedule.
3. Score, from the directory the CSVs' relative paths start at:

   ```bash
   wwb --gt-data gt.csv --target-data target/target.csv --model-type text-to-video --output scores
   ```

4. Compare the numbers:
   - optimum-intel export: GenAI vs ground truth, optimum-intel vs ground truth (should be equal), GenAI vs
     optimum-intel (should be close to 1.0; LTX-2.5 distilled: 0.973, 0.973 and 0.998).
   - genai-cli export: GenAI vs ground truth only; with no optimum-intel target to compare, the per-prompt scores
     (next point) and the tiny-model parity against diffusers are what rule out a GenAI defect.
5. Read the per-prompt scores, not only the average. Video generation is chaotic: a tiny numerical difference can
   send one prompt to a different video, so a few prompts can pull the average down while the pipeline is exact.
   GenAI-vs-optimum-intel near 1.0 rules out a GenAI defect; a low score against ground truth then belongs to the
   optimum-intel side, where it may still be chaos rather than export error.

Run long jobs under `nohup /usr/bin/time -v ... &` and check `Maximum resident set size` at the end; a killed run
shows in `dmesg -T | grep -i "killed process"`.

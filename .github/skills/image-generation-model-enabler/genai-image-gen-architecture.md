# GenAI Image Generation Architecture

Reference for the GenAI image generation code used by the [image-generation-model-enabler](SKILL.md) skill.

## Pipeline Data Flow

The diagram follows `DiffusionPipeline::generate()` as implemented in `stable_diffusion_pipeline.hpp` (UNet path).
Transformer-based pipelines (`stable_diffusion_3_pipeline.hpp`, `flux_pipeline.hpp`, `qwen_image*_pipeline.hpp`, `zimage_pipeline.hpp`) follow the same sequence; their differences are listed below the diagram.
`Text2ImagePipeline::generate(prompt, properties)` calls `m_impl->generate(prompt, {}, {}, properties)`; `Image2ImagePipeline::generate(prompt, image, properties)` passes the image as `initial_image`.

```
User Input (prompt [+ initial_image u8 NHWC] + properties)
     │
     ▼
 Text2ImagePipeline::generate() / Image2ImagePipeline::generate()
     │
     ▼
 <Model>Pipeline::generate(prompt, initial_image, mask_image, properties)
  ├── ImageGenerationConfig::update_generation_config(properties)
  ├── Resolve height/width (from initial_image for image-to-image)
  ├── batch_size_multiplier = 2 if classifier-free guidance is used, else 1
  ├── check_inputs(config, initial_image)
  └── Start ThreadedCallbackWrapper if `callback` is set
     │
     ▼
 Scheduler::set_timesteps(num_inference_steps, strength)
  └── get_timesteps()                   ← image-to-image keeps only the last `strength` part
     │
     ▼
 compute_hidden_states(prompt, config)
  ├── Tokenizer(s) → text encoder(s) infer()   ← CLIP / T5 / Qwen / Gemma
  ├── Concatenate negative + positive embeddings when CFG is on
  └── Denoiser::set_hidden_states(...)         ← encoder_hidden_states, pooled embeds, time ids, txt/img ids
     │
     ▼
 prepare_latents(initial_image, config)
  ├── text-to-image: randn(generator) * scheduler init_noise_sigma
  └── image-to-image:
        ├── ImageProcessor::execute()          ← resize, u8 → f32 in [-1, 1], NHWC → NCHW
        ├── AutoencoderKL::encode(image, generator) → image_latent (scaled/shifted)
        └── Scheduler::add_noise(image_latent, noise, first timestep)
     │
     ▼
 Denoising loop (for each timestep)
  ├── Duplicate latent for CFG batch
  ├── Scheduler::scale_model_input(latent, step)
  ├── Denoiser::infer(latent, timestep) → noise_pred   ← UNet2DConditionModel / *Transformer2DModel
  ├── CFG: noise_pred = uncond + guidance_scale * (text - uncond)
  ├── Scheduler::step(noise_pred, latent, step, generator) → latent, denoised
  ├── Callback(step, num_steps, denoised) → stop if requested
  └── Collect iteration and denoiser inference durations in perf metrics
     │
     ▼
 decode(latent)
  └── AutoencoderKL::decode()           ← unscale/unshift latent, VAE decoder infer, f32 → u8 NHWC
     │
     ▼
 Output: ov::Tensor [num_images_per_prompt, H, W, 3] u8
```

Transformer-based pipelines differ in:

- **Latent layout** — Flux family packs latents into patch sequences with `pack_latents()` after `prepare_latents()` and calls `unpack_latents()` before `decode()`.
- **Positional inputs** — Flux sets `txt_ids` / `img_ids`; Qwen-Image sets `height` / `width` and `encoder_hidden_states_mask` through `set_hidden_states()`.
- **Guidance** — Flux with guidance embedding passes `guidance` as a transformer input instead of doubling the batch; SD3 uses regular CFG with a doubled batch; Qwen-Image runs separate positive and negative transformer calls per step.
- **Scheduler** — Flux-style pipelines use `FlowMatchEulerDiscreteScheduler` with `set_timesteps(image_seq_len, num_inference_steps, strength)`, where sigma shifting depends on the image sequence length.
- **Text encoders** — SD3 uses two CLIP models + T5; Flux uses CLIP + T5; Flux.2 Klein uses Qwen3; Qwen-Image uses Qwen2.5-VL / Qwen3-VL.

When outputs diverge from optimum-intel, compare tensors at each arrow of the diagram in this order: text encoder outputs → initial latents → timesteps → first denoiser output → latent after first `step()` → VAE decoder input → image.

## Public API

Headers in `src/cpp/include/openvino/genai/image_generation/`:

| Header | Purpose |
| --- | --- |
| `text2image_pipeline.hpp` | `Text2ImagePipeline` — prompt → image |
| `image2image_pipeline.hpp` | `Image2ImagePipeline` — prompt + image + `strength` → image |
| `generation_config.hpp` | `ImageGenerationConfig` (width, height, steps, guidance_scale, strength, generator, ...) |
| `image_generation_perf_metrics.hpp` | `ImageGenerationPerfMetrics` |
| `scheduler.hpp` | `Scheduler::Type` enum |
| `<component>.hpp` | Component models: `clip_text_model*.hpp`, `t5_encoder_model.hpp`, `qwen3_text_encoder.hpp`, `gemma3_text_encoder.hpp`, `unet2d_condition_model.hpp`, `*_transformer_2d_model.hpp`, `autoencoder_kl*.hpp` |

Python bindings:

- `src/python/py_image_generation_pipelines.cpp` — pipelines, generation config, generators (`TorchGenerator`, `CppStdGenerator`), perf metrics.
- `src/python/py_image_generation_models.cpp` — component model classes.

## Implementation layout

`src/cpp/src/image_generation/`:

| File | Purpose |
| --- | --- |
| `diffusion_pipeline.hpp` | Abstract `DiffusionPipeline` base and `PipelineType` (`TEXT_2_IMAGE`, `IMAGE_2_IMAGE`, `INPAINTING`) |
| `stable_diffusion_pipeline.hpp` | SD 1.x/2.x and LCM (UNet, CLIP) |
| `stable_diffusion_xl_pipeline.hpp` | SDXL (UNet, two CLIP encoders) |
| `stable_diffusion_3_pipeline.hpp` | SD3 (MMDiT transformer, CLIP + T5) |
| `flux_pipeline.hpp`, `flux2_klein_pipeline.hpp` | Flux family (packed latents, CLIP + T5 / Qwen3) |
| `qwen_image_pipeline.hpp`, `qwen_image21_pipeline.hpp` | Qwen-Image family (Qwen2.5-VL / Qwen3-VL text encoder) |
| `zimage_pipeline.hpp` | Z-Image |
| `text2image_pipeline.cpp` | Dispatch by `model_index.json` `_class_name` for text-to-image |
| `image2image_pipeline.cpp` | Dispatch by `_class_name` for image-to-image |
| `image_processor.{hpp,cpp}` | Image pre/post-processing (resize, normalize, crop) |
| `numpy_utils.{hpp,cpp}` | Numpy-compatible helpers used to match diffusers numerics |
| `models/*.cpp` | Component model implementations; `*_inference*.hpp` hold dynamic / static (NPU) inference strategies |
| `schedulers/` | Schedulers; `types.cpp` maps scheduler `_class_name` to `Scheduler::Type`, `scheduler.cpp` creates them |

### Pipeline selection

Both dispatchers read `_class_name` from `model_index.json` via `get_class_name(root_dir)` and create the pipeline class with the matching `PipelineType`. Unknown class names throw `Unsupported text to image generation pipeline '<class_name>'` or `Unsupported image to image generation pipeline '<class_name>'`. `Text2ImagePipeline` also has constructors from `Image2ImagePipeline` / `InpaintingPipeline` that reuse loaded models via `dynamic_pointer_cast` — a new pipeline class must be added there too.

### `DiffusionPipeline` contract

Every pipeline class implements:

- `reshape(num_images_per_prompt, height, width, guidance_scale)` and `compile(device, properties)` (plus the per-component device overload).
- `clone()` — deep copy used by multi-request scenarios.
- `compute_hidden_states(prompt, config)` — run text encoders, fill encoder hidden states / pooled embeddings for the denoiser.
- `prepare_latents(initial_image, config)` — return initial latents. For strength-based `IMAGE_2_IMAGE` it VAE-encodes `initial_image` and adds noise by `strength`; reference-conditioned models keep the encoded images as separate condition latents and start the output latents from noise. These pipelines reject `strength` values other than 1 in `check_inputs()`.
- `generate(prompt, initial_image, mask_image, properties)` — denoising loop with the scheduler, callback support, decode.
- `generate(prompt, initial_images, properties)` — image-to-image with a list of input images. The default accepts exactly one image; only pipelines that support multiple input images override it.
- `decode(latent)` — VAE decode to a `u8` NHWC image tensor.
- `set_lora_adapters(adapters)`, `get_performance_metrics()`.
- `initialize_generation_config(class_name)` — model default width, height, steps, guidance_scale, max_sequence_length.
- `check_image_size(height, width)` and `check_inputs(config, initial_image)` — input validation, including the VAE scale factor and patch-size divisibility.
- `get_config_in_channels()`.

## Adding a New Model — Checklist

1. **Pick the reference pipeline** — the closest existing `*_pipeline.hpp` by denoiser type, text encoders and latent layout.
2. **Component models** — reuse existing classes when the IR inputs/outputs match. Otherwise add:
   - public header `src/cpp/include/openvino/genai/image_generation/<component>.hpp`;
   - implementation `src/cpp/src/image_generation/models/<component>.cpp` (`*.cpp` files are picked up by `GLOB_RECURSE` in `src/cpp/CMakeLists.txt`);
   - config parsing from the sub-model `config.json`;
   - Python binding in `src/python/py_image_generation_models.cpp` and the stub in `src/python/openvino_genai/py_openvino_genai.pyi`.
3. **Pipeline class** — add `src/cpp/src/image_generation/<model>_pipeline.hpp` deriving from `DiffusionPipeline`, or extend the reference class if the difference is small and explicit in `model_index.json` / component configs. Do not branch on broad model-family name checks.
4. **Dispatch** — add the `_class_name` to:
   - both constructors in `text2image_pipeline.cpp`;
   - the copy constructors from `Image2ImagePipeline` / `InpaintingPipeline` in `text2image_pipeline.cpp`;
   - both constructors in `image2image_pipeline.cpp` if image-to-image is supported.
   - the `generate(prompt, initial_images, properties)` override if the model supports multiple input images.
5. **Scheduler** — if the scheduler `_class_name` is not handled in `schedulers/types.cpp`, implement it under `schedulers/` and register it in `types.cpp` and `scheduler.cpp`.
6. **Generation defaults** — set model defaults in `initialize_generation_config()` from the diffusers pipeline defaults.
7. **Numerics** — match diffusers exactly: timesteps, sigma schedule, guidance formula, latent scaling/shift factors, latent packing/unpacking, positional ids.
8. **Tools** — check that the model is handled by:
   - llm_bench: `UseCaseImageGen` name patterns in `tools/llm_bench/llm_bench_utils/config_class.py` (model type detection by model name);
   - WWB: `load_text2image_model()` / `load_imagetext2image_model()` in `tools/who_what_benchmark/whowhatbench/model_loaders.py`.
9. **Tests** — tiny-random model in `tests/python_tests/conftest.py` (`IMAGE_GEN_MODELS`) and parametrized tests in `tests/python_tests/test_image_generation.py`.
10. **Docs** — handled by the `update-docs` skill: `site/docs/supported-models/_components/image-generation-models-table/models.ts` (`textToImage`, `imageToImage`, `inpainting`, `loraSupport` flags).

## Common pitfalls

- **Blank or noisy images** — wrong latent scaling/shift factor, wrong VAE decoder input layout, or scheduler sigmas mismatch.
- **Images differ from optimum-intel only slightly** — check `numpy_utils` usage, generator type (`TorchGenerator` matches torch CPU RNG) and the guidance formula.
- **Shape errors on `reshape`** — height/width not divisible by `vae_scale_factor * patch_size`; check `check_image_size()`.
- **Prompt ignored** — wrong text encoder output used (last hidden state vs pooled vs specific hidden layer), or wrong attention mask/padding.
- **Image-to-image identical to input or to text-to-image** — `strength` not applied to the timestep schedule, or `initial_image` not VAE-encoded with the correct scaling.

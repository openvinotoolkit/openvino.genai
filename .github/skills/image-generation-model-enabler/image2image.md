# Image-to-Image Inference

Templates and debugging tips for Step 3 of the [image-generation-model-enabler](SKILL.md) skill (`image-to-image`, `Image2ImagePipeline`).

Requirements:

- The exported IR contains `vae_encoder`.
- The diffusers pipeline family has an image-to-image variant (`AutoPipelineForImage2Image` can load the model).

## Input image

Use the same image for both pipelines, resized to the generation size. The llm_bench prompt file `tools/llm_bench/prompts/stable-diffusion-i2i.jsonl` uses `https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/diffusers/cat.png`; download it once into `.model_enabler/<model_type>/input.png`.

## GenAI script — `i2i_genai.py`

```python
import sys

import numpy as np
import openvino as ov
import openvino_genai as ov_genai
from PIL import Image

model_dir, input_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
source = np.asarray(Image.open(input_path).convert("RGB").resize((256, 256)), dtype=np.uint8)
pipe = ov_genai.Image2ImagePipeline(model_dir, "CPU")
image = pipe.generate(
    "a photo of a cat wearing a wizard hat",
    ov.Tensor(source[None]),
    strength=0.8,
    num_inference_steps=4,
    generator=ov_genai.TorchGenerator(42),
)
data = image.data[0]
assert np.isfinite(data).all(), "image contains NaN/Inf"
assert data.std() > 1.0, "image is a single color"
Image.fromarray(data).save(out_path)
```

## optimum-intel script — `i2i_optimum.py`

```python
import sys

import torch
from optimum.intel.openvino import OVPipelineForImage2Image
from PIL import Image

model_dir, input_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
source = Image.open(input_path).convert("RGB").resize((256, 256))
pipe = OVPipelineForImage2Image.from_pretrained(model_dir, device="CPU")
image = pipe(
    "a photo of a cat wearing a wizard hat",
    image=source,
    strength=0.8,
    num_inference_steps=4,
    generator=torch.Generator("cpu").manual_seed(42),
).images[0]
image.save(out_path)
```

## Comparison

Reuse `t2i_compare.py` from [text2image.md](text2image.md) and write the result to `i2i_compare.txt`. Also check that the output is not identical to the input image and not identical to the text-to-image output for the same prompt.

## Debugging tips

- **Output equals input** — `strength` is not applied: check that the timestep schedule is truncated to `int(num_inference_steps * strength)` steps and noise is added at the first kept timestep.
- **Output ignores input** — `initial_image` is not VAE-encoded, or the encoded latents are not scaled by the VAE `scaling_factor` / `shift_factor` and packed like text-to-image latents.
- **Shape errors** — the input image size must match the generation size and be divisible by `vae_scale_factor * patch_size`; check `check_inputs()`.
- **Color shift** — check image preprocessing in `image_processor.cpp` (normalization to `[-1, 1]`, RGB order, NHWC → NCHW).
- **Different number of steps than diffusers** — compare the actual timesteps list printed from both pipelines.

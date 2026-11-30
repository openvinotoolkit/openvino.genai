# Text-to-Image Inference

Templates and debugging tips for Step 2 of the [image-generation-model-enabler](SKILL.md) skill (`text-to-image`, `Text2ImagePipeline`).

## GenAI script — `t2i_genai.py`

```python
import sys

import numpy as np
import openvino_genai as ov_genai
from PIL import Image

model_dir, out_path = sys.argv[1], sys.argv[2]
pipe = ov_genai.Text2ImagePipeline(model_dir, "CPU")
image = pipe.generate(
    "a photo of a cat sitting on a sofa",
    width=256,
    height=256,
    num_inference_steps=4,
    generator=ov_genai.TorchGenerator(42),
)
data = image.data[0]
assert np.isfinite(data).all(), "image contains NaN/Inf"
assert data.std() > 1.0, "image is a single color"
Image.fromarray(data).save(out_path)
print("generate duration, ms:", pipe.get_performance_metrics().get_generate_duration())
```

Pass `guidance_scale` explicitly if the model default differs between GenAI and diffusers.

## optimum-intel script — `t2i_optimum.py`

```python
import sys

import torch
from optimum.intel import OVPipelineForText2Image

model_dir, out_path = sys.argv[1], sys.argv[2]
pipe = OVPipelineForText2Image.from_pretrained(model_dir, device="CPU")
image = pipe(
    "a photo of a cat sitting on a sofa",
    width=256,
    height=256,
    num_inference_steps=4,
    generator=torch.Generator("cpu").manual_seed(42),
).images[0]
image.save(out_path)
```

## Comparison — `t2i_compare.py`

```python
import sys

import numpy as np
from PIL import Image

a = np.asarray(Image.open(sys.argv[1]).convert("RGB"), dtype=np.float32)
b = np.asarray(Image.open(sys.argv[2]).convert("RGB"), dtype=np.float32)
assert a.shape == b.shape, f"shape mismatch {a.shape} vs {b.shape}"
mean_abs = np.abs(a - b).mean()
print(f"mean_abs_diff={mean_abs:.3f} max_abs_diff={np.abs(a - b).max():.1f}")
```

Write the output and the verdict to `t2i_compare.txt`. The images should be visually identical; small pixel differences from f32 vs f16 kernels are acceptable. The authoritative accuracy check is WWB `text-to-image` similarity run by [model-checker](../model-checker/SKILL.md).

## Debugging tips

- **Compare stage by stage** — dump text encoder outputs, initial latents, the latents after the first denoising step and the VAE decoder input from both pipelines and compare them with `np.abs(a - b).max()`. Fix the first diverging stage.
- **Initial latents differ** — check latent shape (channels, packing), `TorchGenerator` usage and the `init_noise_sigma` / sigma scaling of the scheduler.
- **Text embeddings differ** — check tokenizer `max_length`, padding side, which hidden state is used and the `max_sequence_length` default.
- **First step differs** — check timestep values and dtype, guidance (classifier-free with doubled batch vs embedded guidance), and extra denoiser inputs (pooled embeddings, time ids, image/text positional ids).
- **Decoded image differs** — check `scaling_factor` / `shift_factor` from the VAE config and latent unpacking before decode.
- **Static shapes / NPU** — `reshape()` must be called with sizes divisible by `vae_scale_factor * patch_size`.

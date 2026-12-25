# Image-Text and Video-Text Inference — Supplementary Reference

This file provides **supplementary details** for Step 3 of the VLM Model Enabler skill.
The main workflow is in [SKILL.md](SKILL.md). Do not follow this file as a standalone procedure.

For the list of reusable C++ preprocessing utilities (`clip.hpp` / `clip.cpp`) and the note on resize differences vs `transformers`, see [genai-vlm-architecture.md](genai-vlm-architecture.md) → *Preprocessing Utilities*.

## Test Script Templates

### Comparison — `test_image_text_compare.py`

```python
import numpy as np
import openvino_genai
import requests
from PIL import Image
from openvino import Tensor
from optimum.intel import OVModelForVisualCausalLM
from transformers import AutoProcessor

model_dir = "<model_dir>"
max_new_tokens = 100
image_url = "https://github.com/openvinotoolkit/openvino_notebooks/assets/29454499/d5fbbd1a-d484-415c-88cb-9986625b7b11"

image_pil = Image.open(requests.get(image_url, stream=True).raw).convert("RGB")
image_tensor = Tensor(np.array(image_pil))
prompts = ["Describe this image in detail.", "What objects are visible?", "What colors dominate?"]

ov_model = OVModelForVisualCausalLM.from_pretrained(model_dir)
ov_processor = AutoProcessor.from_pretrained(model_dir)
pipe = openvino_genai.VLMPipeline(model_dir, "CPU")
config = openvino_genai.GenerationConfig()
config.max_new_tokens = max_new_tokens
config.do_sample = False

for prompt in prompts:
    inputs = ov_processor(text=prompt, images=[image_pil], return_tensors="pt")
    output = ov_model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    oi_text = ov_processor.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    history = openvino_genai.ChatHistory()
    history.append({"role": "user", "content": prompt})
    result = pipe.generate(history, images=[image_tensor], generation_config=config)
    genai_text = result.texts[0]

    oi_words = set(oi_text.lower().split())
    genai_words = set(genai_text.lower().split())
    overlap = len(oi_words & genai_words) / max(len(oi_words), len(genai_words)) if oi_words else 0

    print(f"\nPrompt: {prompt}")
    print(f"  OI:    {oi_text[:200]}")
    print(f"  GenAI: {genai_text[:200]}")
    print(f"  Word overlap: {overlap:.0%}")
```

### Comparison — `test_video_text_compare.py` (`vlm-video` only)

Same structure as the image comparison. The video is synthetic: the test image shifted from frame to frame. The optimum-intel inputs are built with `preprocess_inputs()`, the function who-what-benchmark uses for video.

```python
import numpy as np
import openvino_genai
import requests
from PIL import Image
from openvino import Tensor
from optimum.intel import OVModelForVisualCausalLM
from optimum.intel.openvino.modeling_visual_language import MODEL_TYPE_TO_CLS_MAPPING
from transformers import AutoProcessor, AutoTokenizer

model_dir = "<model_dir>"
max_new_tokens = 100
num_frames = 8
image_url = "https://github.com/openvinotoolkit/openvino_notebooks/assets/29454499/d5fbbd1a-d484-415c-88cb-9986625b7b11"

image = np.array(Image.open(requests.get(image_url, stream=True).raw).convert("RGB").resize((448, 448)))
# Layout [frame, H, W, C], uint8
frames = np.stack([np.roll(image, shift * 16, axis=1) for shift in range(num_frames)])
prompts = ["Describe this video in detail.", "What objects are visible in the video?", "What colors dominate?"]

ov_model = OVModelForVisualCausalLM.from_pretrained(model_dir)
ov_processor = AutoProcessor.from_pretrained(model_dir)
tokenizer = AutoTokenizer.from_pretrained(model_dir)
preprocess_inputs = MODEL_TYPE_TO_CLS_MAPPING[ov_model.config.model_type].preprocess_inputs
pipe = openvino_genai.VLMPipeline(model_dir, "CPU")
config = openvino_genai.GenerationConfig()
config.max_new_tokens = max_new_tokens
config.do_sample = False

for prompt in prompts:
    inputs = preprocess_inputs(prompt, None, ov_processor, tokenizer, config=ov_model.config, video=frames)
    output = ov_model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    oi_text = tokenizer.batch_decode(output[:, inputs["input_ids"].shape[-1]:], skip_special_tokens=True)[0]

    history = openvino_genai.ChatHistory()
    history.append({"role": "user", "content": prompt})
    result = pipe.generate(history, videos=[Tensor(frames)], generation_config=config)
    genai_text = result.texts[0]

    oi_words = set(oi_text.lower().split())
    genai_words = set(genai_text.lower().split())
    overlap = len(oi_words & genai_words) / max(len(oi_words), len(genai_words)) if oi_words else 0

    print(f"\nPrompt: {prompt}")
    print(f"  OI:    {oi_text[:200]}")
    print(f"  GenAI: {genai_text[:200]}")
    print(f"  Word overlap: {overlap:.0%}")
```

## Debugging Wrong Image Output

If output is unrelated to the image:
1. **Preprocessing** — compare pixel_values shape and value range against transformers reference
2. **Embedding merge** — verify image embeddings are inserted at correct positions
3. **num_image_tokens** — must match vision encoder output size
4. **Special tokens** — verify image boundary tokens match `config.json`
5. **Precision** — compare effective `dtype`/`torch_dtype`, nested vision dtype,
   input casts, and actual vision-encoder parameter/tensor dtypes
6. **First divergence** — compare vision features, projector output, merged
   embeddings, logits, and generated token IDs in that order

## Debugging Wrong Video Output

Video shares the vision encoder, merge and language-model stages with images. If image output is correct and video output is not, check the video-only parts:
1. **Frame sampling** — number of frames and their indices vs the upstream video processor
2. **Video processor config** — values come from the video config, not from the image config
3. **Frame grouping** — temporal patch size, or tokens per frame, match the upstream `pixel_values_videos` layout
4. **Video placeholder** — video token, count per frame or group, and per-frame text (timestamps, separators) match the upstream prompt
5. **num_video_tokens** — must match the number of video embedding rows

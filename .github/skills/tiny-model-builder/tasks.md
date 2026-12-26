# Tiny Models per Task

Task and library names are the ones of the optimum-intel registry (`transformers`, `diffusers`,
`sentence_transformers`, `open_clip`, `funasr`, `kokoro`). "Check" is what `make_healthy` or a direct comparison should
verify.

## Library transformers

| Task | Build | Inputs | Check |
| ---- | ----- | ------ | ----- |
| `text-generation` | `AutoModelForCausalLM` | two prompts of different length | `generation_problems` |
| `text2text-generation`, `image-to-text`, `document-question-answering` | `AutoModelForSeq2SeqLM`, `VisionEncoderDecoderModel` | two different texts or images | `generation_problems` |
| `image-text-to-text` | `AutoModelForImageTextToText` with the real processor | two images of a size the processor does not resize, and text only | `generation_problems` |
| `automatic-speech-recognition` | Whisper, Qwen3-ASR or CTC classes | two different log-mel or waveform inputs | `generation_problems`, or `output_problems` for CTC logits |
| `text-to-audio` | SpeechT5, VITS and similar | two texts | `output_problems` on waveforms |
| `feature-extraction` | `AutoModel` | two batches | `output_problems` on `last_hidden_state` |
| `text-classification`, `token-classification`, `question-answering`, `multiple-choice`, `fill-mask` | matching `AutoModelFor...` | two texts, batch > 1 | `output_problems` on logits |
| `image-classification`, `zero-shot-image-classification`, `image-segmentation`, `semantic-segmentation`, `masked-im` | matching image classes | two images of different content | `output_problems` |
| `audio-classification`, `audio-frame-classification`, `audio-xvector` | audio classes | two waveforms | `output_problems` |

Sizes to make non-trivial: layer-type period + 1 layers, `num_key_value_heads` < `num_attention_heads`, an explicit
`head_dim`, and a small `vocab_size` only with a tokenizer that matches.

## Other libraries

| Library | Tasks | Build |
| ------- | ----- | ----- |
| `diffusers` | `text-to-image`, `image-to-image`, `inpainting`, `fill`, `text-to-video`, `image-to-video`, `video-to-video` (and the placeholders `feature-extraction`, `semantic-segmentation`) | `from_config` of every submodel and scheduler, then `save_pretrained` of the pipeline with a `model_index.json` |
| `sentence_transformers` | `feature-extraction`, `sentence-similarity` | a tiny transformer with the pooling module |
| `open_clip` | `feature-extraction`, `zero-shot-image-classification` | `open_clip` config with two small towers |
| `funasr` | `automatic-speech-recognition` | a small `funasr` model config |
| `kokoro` | `text-to-audio` | a small Kokoro config with a short `vocab` |

For video, use `num_frames = k * temporal_compression + 1` and more than one latent frame. For every diffusers call,
pass a fresh `torch.Generator` and set guidance explicitly, because its defaults change between versions.

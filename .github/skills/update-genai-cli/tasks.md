# Tasks and IR Contracts

Contracts are read from the C++ loaders of `src/cpp/src`. Read the loader again before writing an exporter: names and
optional models change. Task names are the optimum-intel ones (`<task>-with-past` is the stateful variant).
"Check" is the model-checker task, or how to validate the export without one.

## Library transformers

| Task | Pipeline | IR contract | Check |
| ---- | -------- | ----------- | ----- |
| `text-generation` | LLMPipeline | `openvino_model.xml`: `input_ids`, `attention_mask`, optional `position_ids`, `beam_idx` -> `logits`; stateful KV | `text-generation-with-past` |
| `image-text-to-text` | VLMPipeline, OmniPipeline | `openvino_language_model.xml` (`inputs_embeds`, `attention_mask`, `position_ids`, `beam_idx` and model-specific extras), `openvino_text_embeddings_model.xml`, `openvino_vision_embeddings_model.xml`, and the model's extra vision or audio submodels | `image-text-to-text` |
| `feature-extraction` | TextEmbeddingPipeline, EmbeddingPipeline | `openvino_model.xml` -> `last_hidden_state`. A multimodal embedding model has `openvino_language_model.xml` instead | `feature-extraction` |
| `text-classification` | TextRerankPipeline | `openvino_model.xml` -> `logits` | `text-classification` |
| `automatic-speech-recognition` | WhisperPipeline, ASRPipeline | `openvino_encoder_model.xml` (`input_features` -> `last_hidden_state`), `openvino_decoder_model.xml` (`encoder_hidden_states`, `input_ids`, `beam_idx`, optional `cache_position` -> `logits`), stateful | `automatic-speech-recognition` (llm_bench only, no wwb) |
| `text-to-audio` | Text2SpeechPipeline | model specific, for example SpeechT5: encoder, decoder, postnet, vocoder; Qwen3-TTS: talker, code predictor, codec, speaker encoder | compare the waveform |
| `voice-activity-detection` | `ov::genai::VAD`, pending in #5182 (not on master) | FSMN-VAD layout: `openvino_model.xml` takes `speech` and four explicit caches (`in_cache0`...`in_cache3`) and returns `probabilities` and the four updated caches (`out_cache0`...`out_cache3`), stateless. Next to it: `am.mvn`, `config.yaml`, optional `configuration.json`, and `config.json` with `model_type` `fsmn_vad` | compare with FunASR `FSMNExport` on identical inputs, chunked and whole |

VLMPipeline optional submodels: `openvino_vision_embeddings_merger_model.xml`,
`openvino_vision_embeddings_pos_model.xml`, `openvino_vision_projection_model.xml`, `openvino_resampler_model.xml`,
`openvino_multi_modal_projector_model.xml`, `openvino_text_embeddings_per_layer_model.xml`,
`openvino_audio_embeddings_model.xml` / `openvino_audio_encoder_model.xml`. OmniPipeline adds speech output:
`openvino_talker*`, `openvino_code_predictor_model`, `openvino_code2wav_model` (Qwen3-Omni), or
`openvino_depth_decoder_model`, `openvino_audio_out_embeddings_model`, `openvino_audio_decoder_model` (LFM3-Omni).
ASRPipeline also loads `qwen3_asr`, `fun_asr` and `sense_voice` models. Text2SpeechPipeline also loads Kokoro
(`openvino_model.xml`).

No GenAI pipeline consumes these. Use the optimum-intel fallback: `audio-classification`, `audio-frame-classification`,
`audio-xvector`, `document-question-answering`, `fill-mask`, `image-classification`, `image-segmentation`,
`image-to-text`, `masked-im`, `multiple-choice`, `question-answering`, `semantic-segmentation`,
`text2text-generation`, `token-classification`, `zero-shot-image-classification`.

## Other libraries

| Library | Tasks | Pipeline |
| ------- | ----- | -------- |
| `diffusers` | `text-to-image`, `image-to-image`, `inpainting`, `fill`, `text-to-video`, `image-to-video`, `video-to-video` (`feature-extraction` and `semantic-segmentation` are only optimum placeholders for components) | Text2ImagePipeline, Image2ImagePipeline, InpaintingPipeline, Text2VideoPipeline, Image2VideoPipeline (below) |
| `sentence_transformers` | `feature-extraction`, `sentence-similarity` | TextEmbeddingPipeline for embeddings; no pipeline for `sentence-similarity` scores |
| `open_clip` | `feature-extraction`, `zero-shot-image-classification` | none, use the fallback |
| `funasr` | `automatic-speech-recognition` | ASRPipeline (`fun_asr`, `sense_voice`) |
| `kokoro` | `text-to-audio` | Text2SpeechPipeline |

`--library` other than `transformers` skips native exporters, so these are exported by optimum-intel today.

## Diffusers layout

The directory has a `model_index.json` with `_class_name`, a scheduler config, and one directory per submodel.

| `_class_name` | Pipelines | Directories |
| ------------- | --------- | ----------- |
| `StableDiffusionPipeline`, `StableDiffusionXLPipeline`, `StableDiffusion3Pipeline`, `LatentConsistencyModelPipeline`, `FluxPipeline`, `FluxFillPipeline`, `Flux2KleinPipeline`, `QwenImagePipeline`, `QwenImage21Pipeline`, `ZImagePipeline` | Text2Image, Image2Image and Inpainting; each constructor accepts its own subset, and inpainting also `...InpaintPipeline` classes | `text_encoder` (and `_2`, `_3`), `transformer` or `unet`, `vae_encoder`, `vae_decoder` |
| `LTXPipeline` | Text2VideoPipeline, Image2VideoPipeline | `text_encoder`, `transformer`, `vae_encoder`, `vae_decoder` |
| `LTX2Pipeline` | Text2VideoPipeline | `text_encoder`, `connectors`, `transformer`, `vae_decoder`, `audio_vae_decoder`, `vocoder` |

The pipeline accepts only the class names listed in its constructor: check `*_pipeline.cpp`. `FluxFillPipeline` loads in
InpaintingPipeline only. No GenAI pipeline accepts `SanaPipeline`, `SanaSprintPipeline`, LTX2 `image-to-video` or
`video-to-video`.

Every submodel directory has `openvino_model.xml` and its diffusers `config.json`. Image generation loaders are in
`src/cpp/src/image_generation/models/`:

| Submodel | IR contract |
| -------- | ----------- |
| `text_encoder*` (CLIP, T5, Qwen, Gemma) | `input_ids`, `attention_mask` if present -> outputs by index; `Qwen3TextEncoder` reads `last_hidden_state` |
| `unet` | `sample`, `timestep`, `encoder_hidden_states`, SDXL `text_embeds` and `time_ids`, LCM `timestep_cond` -> output 0 |
| `transformer` (SD3) | `hidden_states`, `timestep`, `encoder_hidden_states`, `pooled_projections` -> output 0 |
| `transformer` (Flux, Flux.2) | `hidden_states`, `timestep`, `encoder_hidden_states`, `img_ids`, `txt_ids`, `guidance` if `guidance_embeds`, Flux `pooled_projections` -> output 0 |
| `transformer` (Qwen-Image) | `hidden_states`, `timestep`, `encoder_hidden_states`, `encoder_hidden_states_mask`, `guidance` if `guidance_embeds` -> output 0 |
| `transformer` (Qwen-Image 2.1) | `hidden_states`, `timestep` and the inputs of `set_hidden_states()`, optional stateful prefix cache -> output 0 |
| `transformer` (Z-Image) | `hidden_states`, `timestep`, `encoder_hidden_states`, `encoder_attention_mask`, `txt_ids`, `img_ids` -> output 0 |
| `vae_decoder`, `vae_encoder` | one input -> one output, by position; Qwen-Image VAEs are 5D with one frame |

Keep batch, height and width dynamic: the pipeline `reshape()` sets them by input name. `vae_decoder/config.json`
gives `scaling_factor`, `shift_factor`, `latent_channels` and `block_out_channels`. `vae_encoder` is optional for
Text2ImagePipeline only. Model-checker covers `text-to-image` and `image-to-image`; compare inpainting with diffusers.

## Checks the model-checker script does not run

`TASK_MAPPING` in `check_model.py` has only `text-generation-with-past`, `image-text-to-text`, `text-to-image`,
`image-to-image`, `feature-extraction`, `text-classification`, `text-to-video` and `automatic-speech-recognition` (no wwb
step). For anything else, compare with the reference pipeline directly: per submodel on identical inputs, then end to end.

`wwb` itself also has `image-inpainting`, `image-to-video`, `image-embedding`, `video-embedding`, `speech-generation`
and `speech-recognition` types, if a second opinion is useful.

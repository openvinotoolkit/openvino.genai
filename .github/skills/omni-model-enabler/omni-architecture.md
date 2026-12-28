# GenAI Omni Architecture Reference

Interfaces, contracts and extension points for omni models in OpenVINO GenAI: speech output, audio input and the CB plumbing behind them. Read it with [genai-vlm-architecture.md](../vlm-model-enabler/genai-vlm-architecture.md), which covers the shared VLM front end. Qwen3-Omni and LFM3-Omni appear below only as worked examples of talker and in-stream models.

Public headers: `src/cpp/include/openvino/genai/omni/`. Internal sources: `src/cpp/src/omni/` and `src/cpp/src/visual_language/`.

## Talker vs in-stream models

| | `talker`: two-stage thinker → talker | `in-stream`: in-stream speech |
|---|---|---|
| Speech generator | Separate talker stack (talker LM → code predictor → vocoder) after or alongside the thinker | Depth decoder samples codebooks for each audio slot the LM emits; feedback embedding re-enters the LM; codec decodes frames |
| LM outputs needed | `hidden_states` and `intermediate_hidden_states` (static last dim) | `logits` and `hidden_states` |
| `OmniPipeline` construction | `OmniPipelineImpl(vlm, talker)`; `assert_omni_capable` runs | `OmniPipelineImpl(vlm)`, no talker; `get_talker()` returns null |
| GenAI entry point | `TalkerBase::generate(vlm_result, ...)` or `generate(text_source, ...)` | `VLMBackend::check_speech_in_stream` + `generate_with_speech` |
| Backend | CB/PA only; SDPA rejected because it cannot collect hidden states | SDPA via `requires_sdpa`; PA through `IStepHook` is pending |
| Streaming | Vocoder chunks with left context; optional thinker → talker streaming via `stream_text2speech` | Codec chunks with left context and held-back overlap; `stream_text2speech` has no effect |
| Config fields honored | `speaker`, `talker_*`, `cp_temperature`, `cp_top_k`, chunking, `max_new_tokens`, `rng_seed` | `output_mode`, `cp_*` incl. `cp_repetition_penalty`, chunking, `max_new_tokens`, `rng_seed` |
| Config fields rejected | `output_mode != INTERLEAVED`, `cp_repetition_penalty` (`has_in_stream_speech_fields`) | `speaker`, `talker_*` |
| Worked example | Qwen3-Omni | LFM3-Omni |

## OmniPipeline

Two constructors: the path constructor builds a `VLMPipeline`, then a `Talker` unless the model speaks in-stream. The dependency-injection constructor `OmniPipeline(vlm, talker)` takes any `VLMPipelineBase` and `TalkerBase`, Python subclasses included. Usage: [qwen3_omni_chat.py](../../../samples/python/omni/qwen3_omni_chat.py) and [omni_chat.cpp](../../../samples/cpp/omni/omni_chat.cpp).

Header: [pipeline.hpp](../../../src/cpp/include/openvino/genai/omni/pipeline.hpp). Implementation: `src/cpp/src/omni/pipeline.cpp`, `pipeline_impl.{hpp,cpp}`.

- **Property keys**: `text_config` (`GenerationConfig` for the text decode), `talker_speech_config` (`OmniTalkerSpeechConfig`), `speech_streamer`.
- **Leftover AnyMap keys** are broadcast to both configs, so `max_new_tokens` and `rng_seed` land on text and speech (`extract_omni_props`, `pipeline.cpp`).
- **Validation before the VLM runs**: `validate_request` checks the speech config, text/speech compatibility and video metadata, and ends the speech streamer if it throws.
- **Text/speech compatibility** (`enforce_text_config_compatible_with_audio`): with `return_audio`, require `num_return_sequences == 1`, no beam search, no prompt lookup or speculative decoding. `stream_text2speech` requires `return_audio`.
- **Routing**: `OmniPipeline(models_path, ...)` reads `config.json` and builds a talker-less impl for `VLMModelType::LFM3_OMNI`. In-stream models go through `generate_speech_in_stream`, which forwards `talker_speech_config` and `speech_streamer` into `vlm->generate(AnyMap)`.

## VLMPipelineBase capabilities

Two queries on `VLMPipelineBase` (`src/cpp/include/openvino/genai/visual_language/pipeline.hpp`) gate speech for talker models:

| Method | Capability of | True when |
|---|---|---|
| `supports_hidden_states_collection()` | Backend | CB adapter; SDPA returns false |
| `is_audio_output_enabled()` | Model | `config.json` has `enable_audio_output` |

`assert_omni_capable` in `pipeline_impl.cpp` requires both for `OmniPipeline(vlm, talker)`. `VLMDecodedResults` carries `intermediate_hidden_states`, `full_token_ids` and `speech_result` (`TalkerResults`).

## TalkerBase and Talker

Interface: [talker.hpp](../../../src/cpp/include/openvino/genai/omni/talker.hpp). Pure virtual: `generate(vlm_result, config, streamer)`, `generate(vlm_result, AnyMap)`, `get_speech_config`, `set_speech_config`, `list_speakers`, `get_speaker_embedding`. Optional: `generate(text_source, config, streamer)`, needed only for `stream_text2speech`; the default ends the streamer and throws.

- **Interface rules**: no templates and no data members on `TalkerBase`; put the variadic `generate(vlm, props...)` on `Talker` and stored config in `Talker::Impl`.
- **Ambiguity**: write `generate(vlm, OmniTalkerSpeechConfig{})` or `generate(vlm, ov::AnyMap{})`. A bare `{}` is ambiguous.
- **AnyMap overload** reduces to the typed one through `resolve_talker_properties`.
- **Constructors**: path, and `ModelsMap` + `config_dir` + `device_mapping` + properties. Qwen3-Omni `ModelsMap` keys: `text_embeddings`, `talker`, `talker_text_embeddings`, `talker_projections`, `code_predictor`, `code2wav`. Per-submodel device defaults to CPU.
- **Today's `Talker`** is hard-wired to `Qwen3OmniSpeechPipeline` and rejects talker-less models with `reject_model_without_talker` (`src/cpp/src/omni/talker.cpp`).
- **Python subclasses**: `OmniPipeline(vlm, talker)` binds with `py::keep_alive<1,2>` and `<1,3>`. Without it, a Python subclass passed as a temporary loses its override.

## OmniTalkerSpeechConfig

`src/cpp/include/openvino/genai/omni/talker_speech_config.hpp`. A plain struct. It does not inherit `GenerationConfig`.

| Field | Type | Default | Notes |
|---|---|---|---|
| `return_audio` | `bool` | `true` | `false` gives text only |
| `output_mode` | `SpeechOutputMode` | `INTERLEAVED` | `SPEECH_ONLY` for in-stream models |
| `speaker` | `variant<string, Tensor>` | `""` | Name or `[1,1,talker_hidden]` f32 embedding |
| `audio_chunk_frames` | `size_t` | `4` | Codec frames per streamed chunk |
| `audio_chunk_left_context_frames` | `size_t` | `25` | Earlier frames re-decoded per chunk |
| `max_new_tokens` | `size_t` | max | Speech AR steps or speech frames |
| `rng_seed` | `size_t` | `0` | Speech sampling seed |
| `talker_temperature` / `talker_top_k` / `talker_repetition_penalty` | `optional` | unset | Two-stage talker sampling |
| `cp_temperature` / `cp_top_k` | `optional` | unset | Code predictor or depth decoder sampling |
| `cp_repetition_penalty` | `optional<float>` | unset | In-stream only; rejected for Qwen3-Omni, honored for LFM3-Omni |

Unset optionals fall back to the checkpoint's `generation_config.json`.

### Config-surface rule

A new field is done only when all of these exist:

1. Its key in `omni_talker_speech_config_keys()` (`src/cpp/src/omni/talker_speech_config.cpp`), the single source of recognized keys. `resolve_talker_properties` rejects unknown keys (the `is_omni_talker_speech_config_key` assert in `talker_speech_config.cpp`); `update_omni_talker_speech_config`, which `OmniPipeline` calls for its shared property bag (`src/cpp/src/omni/pipeline.cpp`), ignores them.
2. AnyMap parsing (`update_omni_talker_speech_config`) and the `resolve_talker_properties` overlay.
3. `validate_omni_talker_speech_config` (`talker_speech_config_utils.hpp`) on **every** entry point: `OmniPipeline`, `set_speech_config`, the AnyMap path, `VLMBackend::check_speech_in_stream`, and any typed `generate`. Gap: the typed `Talker::generate(vlm_result, config, streamer)` does not call it today, so it may accept out-of-range values.
4. pybind (`src/python/py_omni_pipeline.cpp`, `py_vlm_pipeline.cpp`), the regenerated `.pyi`, and JS (`src/js/lib/utils.ts`, `src/js/src/helper.cpp`).

Reject fields the model cannot honor at validation time, before the VLM streams text.

## Speech streamer contract

Header: [speech_streamer_base.hpp](../../../src/cpp/include/openvino/genai/omni/speech_streamer_base.hpp): `write(audio_chunk)` gets a `[1,1,N]` f32 chunk and returns `StreamingStatus`, `end()` closes the stream. Helpers: `src/cpp/src/omni/speech_streamer_utils.hpp`.

- `end()` runs **exactly once**, on every path, including requests rejected before speech starts.
- Use `SpeechStreamerGuard` (RAII). It calls `end()` on scope exit and logs, not rethrows, an `end()` that throws during unwinding.
- Call `end()` before assembling the final waveform.
- A null `shared_ptr` streamer is inactive (`is_speech_streamer_active`).
- After `write()` returns STOP, drop held-back samples instead of flushing them.
- `ov::genai::speech_streamer(...)` stores the **concrete alternative** in `ov::Any`, not the variant. Storing the variant breaks `as<>` with "Bad as from".

## In-stream hooks

Declared on `VLMPipeline::VLMBackend` in `src/cpp/src/visual_language/pipeline_base.hpp`:

| Member | Role |
|---|---|
| `struct SpeechRequest { OmniTalkerSpeechConfig config; OmniSpeechStreamerVariant streamer; }` | Per-call speech request, passed as an argument, never stored |
| `check_speech_in_stream(config)` | Default throws "needs a VLM that decodes speech in its language model stream". Override to accept and validate |
| `generate_with_speech(prompt or history, ..., optional<SpeechRequest>)` | Default ignores the request. Override to branch into the speech decode loop |
| `read_speech_request(config_map)` | Reads `talker_speech_config` and `speech_streamer` from the AnyMap |

The SDPA `VLMPipelineImpl` (`src/cpp/src/visual_language/pipeline.cpp`) overrides both and calls `decode_with_speech` after embeddings are built. The result lands in `VLMDecodedResults::speech_result`.

## IStepHook (pending)

Not on this branch. The proposed `continuous_batching/step_hook.hpp` adds a generic `IStepHook` for models whose next input is not always the embedding of a sampled token:

- `before_add_request(inputs, prompt_ids, sampling_overrides, payload)`: runs in `add_request()` before the request is built. It may append prompt rows, sets per-request sampling rules in `SamplingOverrides` (a forced token among them), and returns the request state, or null if the hook does not take the request.
- `after_sampling(requests)`: one `RequestOutcome` per request: the next embedding to feed instead of the sampled token's, an ending, or a per-request error.
- `after_remove_request(state, request, status)`: called once per removed request with state, for FINISHED, IGNORED, STOP, CANCEL or FAILED.

Without it, in-stream speech runs on SDPA through `requires_sdpa`. With explicit `ATTENTION_BACKEND=PA`, `return_audio=true` throws.

## Suppressed token ids

`IInputsEmbedder::get_suppressed_token_ids()` (`src/cpp/src/visual_language/inputs_embedder.hpp`) returns ids that text mode must never sample. Empty by default. The SDPA pipeline (`pipeline.cpp`) and `ContinuousBatchingImpl` (`continuous_batching/pipeline_impl.cpp`) pass it to `Sampler::set_suppressed_token_ids` (`src/cpp/src/sampling/sampler.hpp`). A non-empty set disables beam search, which bypasses the logit processor. LFM3-Omni uses it to match HF text mode.

## HiddenStateCache

`src/cpp/src/continuous_batching/cache/hidden_state_cache.hpp`. Talker models only.

- **Problem**: PA enables prefix caching by default. A restored prefix produces no `intermediate_hidden_states`, so the talker read hidden states of the wrong tokens from turn 2 on.
- **Design**: LRU over full KV blocks keyed by the block-end prefix hash. `put()` stores copies. `get_prefix(block_hashes)` returns copies of the longest cached leading run. KV restore never goes past the replayable hidden states.
- **Budget**: hidden states share `cache_size`; each block costs KV bytes plus `block_size * hidden_bytes_per_token` (`normalize_block_counts` in `cache_orchestrator.hpp`).
- **Requirement**: the LM exports `intermediate_hidden_states` with a **static** last dimension, and the request sets `return_omni_outputs`. The cache is then created automatically.
- **Positions**: `set_intermediate_hidden_state(position, tensor)` keeps one state per absolute position under preemption and stop-string trim (`src/cpp/src/sequence_group.hpp`).
- **Cap**: `kMaxAccumulatedHiddenStates` (512) limits accumulation per sequence, with a one-time warning.

## Vocoder left-context streaming

A convolutional or sliding-window vocoder trims a warmup from the start of every decode call. Decoding chunks independently loses that warmup at every seam and computes chunk starts against zero padding.

The fix, for any such vocoder:

1. Decode `[begin − min(begin, ctx), end)` where `ctx = audio_chunk_left_context_frames`.
2. Keep only the last `(end − begin) * samples_per_frame` samples.
3. The first chunk has no context, so the warmup is trimmed once per utterance.
4. Derive `samples_per_frame` from the config's upsample factors (`code2wav_config_upsample_rates` in `vlm_config.hpp`), never a literal.

Qwen3-Omni example numbers: 1920 samples per frame, 555 warmup samples, so a 4-frame first chunk is 7125 samples (~297 ms at 24 kHz) and later chunks are 320 ms. Context is re-decoded per chunk, so vocoder time per chunk rises. Implementation: `stack_codes_range` and `decode_chunk` in `qwen3_omni/speech_pipeline.cpp`. In-stream codecs with an ISTFT overlap also hold the overlap back per chunk and flush it at the end.

## Thinker → talker streaming

Lets the talker of a talker model start speaking while the thinker still generates. Set `GenerationConfig::stream_text2speech` (requires `return_audio` and the CB backend).

- **Write end**: `OmniStreamerBase` (`include/openvino/genai/omni/streamer_base.hpp`): `write(AnyMap)`, `end()`, `abandon()`. Exactly one of `end()` or `abandon()`.
- **Read end**: `OmniTextSourceBase` (`text_source_base.hpp`): `read()` returns `optional<AnyMap>`; `truncated()`.
- **Payload keys**: `omni_stream::tokens`, `omni_stream::hidden_states` (only with `return_omni_outputs`), `omni_stream::prompt_length`.
- **Channel**: internal `OmniChannel` (`src/cpp/src/omni/channel.{hpp,cpp}`), an unbounded deque by design.
- **Stop strings**: speech lags text by the token length of the longest stop string, because tokens are released only once no stop string can cut them.
- **CANCEL** calls `abandon()`, so the talker does not voice a cancelled turn.
- No effect on in-stream models.

## Audio input infrastructure

- **Tags**: `<ov_genai_audio_N>` alongside image and video tags, through shared media-tag normalization with `ModalityType::AUDIO`.
- **Embedder API** (`inputs_embedder.hpp`): pure `encode_audios` returning `std::vector<EncodedAudio>`, 7-arg `normalize_prompt`, audio-aware `get_inputs_embeds`. The base embedder throws on audio for models without an audio tower.
- **Merge**: `vlm_utils::merge_audio_embeddings` (`src/cpp/src/visual_language/vlm_utils.hpp`) binds run k to `audios_sequence[k]` and asserts run lengths.
- **Registry**: `EmbeddingsRegistry` (`embeddings_registry.hpp`) caches encoded audio. Identical tensors on later turns are not re-encoded, and hits are checked byte for byte.
- **CB**: batched `generate()` takes audio through `audios_batches`; per request, the `add_request()` overload with `audios` encodes it and merges it the same way (`pipeline_base.cpp`).
- **Features**: `WhisperFeatureExtractor` numeric constructor and `extract_uncentered` (`src/cpp/src/whisper/feature_extractor.hpp`).

## Hard-coded routing points

A new model must check each of these. Prefer replacing the `==` checks with a capability predicate over adding another branch.

| File | Check |
|---|---|
| `src/cpp/src/omni/pipeline.cpp` | `model_type == LFM3_OMNI` → talker-less `OmniPipelineImpl` |
| `src/cpp/src/omni/talker.cpp` | `reject_model_without_talker`; `Talker::Impl` builds `Qwen3OmniSpeechPipeline` |
| `src/cpp/src/visual_language/pipeline.cpp` | `requires_sdpa`; speech engine construction in both constructors; `check_speech_in_stream` override |
| `src/cpp/src/visual_language/inputs_embedder.cpp` | Factory branches, path and `ModelsMap` |
| `src/cpp/src/visual_language/vision_encoder.cpp` | Factory branches, path and `ModelsMap` |
| `src/cpp/src/visual_language/vlm_config.{hpp,cpp}` | Enum, string map, nested config parsing |
| `src/cpp/src/utils.cpp` | `known_roles` for new submodel roles |
| `tools/llm_bench/llm_bench_utils/model_utils.py` | `is_omni_model` matches only `qwen3-omni` |
| `tools/who_what_benchmark/whowhatbench/utils.py` | `OMNI_MODEL_TYPES` |

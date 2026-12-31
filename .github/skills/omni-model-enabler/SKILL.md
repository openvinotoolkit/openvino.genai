---
name: omni-model-enabler
description: "Enables an omni (any-to-any) model in OpenVINO GenAI: text, image, video and audio in; text and speech out through OmniPipeline and VLMPipeline, with Python and JS bindings, samples, docs, tests and CI. Covers both speech architectures: a separate thinker-to-talker stack and speech decoded inside the language model stream. Use when enabling a HuggingFace model whose pipeline_tag is any-to-any, or a model that takes audio input or produces speech output, in OmniPipeline/VLMPipeline."
argument-hint: "<model_id> any-to-any, or a path to an exported OpenVINO IR directory"
---

# Omni Model Enabler

Enables a new omni model in GenAI. The text and vision path reuses [vlm-model-enabler](../vlm-model-enabler/SKILL.md). This skill adds audio input, speech output, the omni config surface, continuous batching (CB) requirements, bindings, samples, tests and validation. Follow the nine steps in order. Each step ends in a checkpoint.

## Input

- HuggingFace `model_id` and task `any-to-any` (for example `<org>/<model> any-to-any`), or a path to an already exported OpenVINO IR directory.
- **Prerequisite**: `.model_analysis/<model_type>_analysis.md` from the `model-analysis` agent ([model-analysis.agent.md](../../agents/model-analysis.agent.md)). If it is missing, ask the caller to run that agent first. Running standalone, produce the report yourself by that agent's procedure and write it to the same path. This skill does not invoke other agents.

## Working Directory

Put all intermediate assets in `.model_enabler/<model_type>/`. Take `<model_type>` from the exported `config.json`. Never share the directory between model types; give each `<model_type>` its own.

## Rules

- Write experiments as `.py` files in the working directory. Keep shell commands to build and run steps.
- Build with `pip install --pre -U . --extra-index-url https://storage.openvinotoolkit.org/simple/wheels/nightly` and confirm `openvino_genai.__file__` points at this checkout's build, as in vlm-model-enabler Step 2.2.
- Check that every checkpoint file exists before moving on. Track progress with the todo list tool.
- Keep the change scoped to the model. File extras as a new Jira ticket.
- Make a new modality or speech path mirror the existing ones. Branch on a capability, not on another `model_type ==` check, where you can.
- Use one venv per model and the exporter's exact transformers pin: [omni.md Environment notes](../model-checker/omni.md#environment-notes).

## Reference

- [omni-architecture.md](omni-architecture.md): talker vs in-stream comparison, `OmniPipeline`, `TalkerBase`, `OmniTalkerSpeechConfig`, streamer contracts, in-stream hooks, CB hidden states, vocoder streaming, routing points.
- [omni-validation.md](omni-validation.md): test, CI and real-model validation checklist for Steps 8 and 9.
- [../model-checker/omni.md](../model-checker/omni.md): the only source of WWB, llm_bench and export commands for omni models, plus the verdict table.
- [../wwb-fail-analyzer/SKILL.md](../wwb-fail-analyzer/SKILL.md) and [../llm-bench-fail-analyzer/SKILL.md](../llm-bench-fail-analyzer/SKILL.md): omni sections for WWB and llm_bench failures.
- [../vlm-model-enabler/SKILL.md](../vlm-model-enabler/SKILL.md): text-only and image-text steps reused in Step 2.
- [../vlm-model-enabler/genai-vlm-architecture.md](../vlm-model-enabler/genai-vlm-architecture.md): VLM data flow, `IInputsEmbedder`, factories, SDPA vs PA/CB backend selection.

### Export task

`any-to-any` is the HuggingFace Hub `pipeline_tag`. Neither optimum nor optimum-intel defines an `any-to-any` export task, so always export with `--task image-text-to-text`. Classify first ([omni.md Step 0](../model-checker/omni.md#step-0-classify)), then export the pinned snapshot:

```bash
hf download <model_id> --revision <commit> --local-dir <src_dir> || exit 1
optimum-cli export openvino -m <src_dir> --task image-text-to-text --weight-format fp16 --trust-remote-code <out_dir>
```

Keep `--trust-remote-code` only when the checkpoint's `config.json` has `auto_map` (in-stream worked example: LFM3-Omni), and only after inspecting the files it points to in `<src_dir>`. Drop it otherwise (talker worked example: Qwen3-Omni is native in transformers). The OpenVINO export command has no `--revision` flag, so the snapshot pinned with `--revision <commit>` is what ties the export to the inspected code. `--weight-format fp16` stops optimum-intel from compressing large submodels to int8 by default ([omni.md Export](../model-checker/omni.md#export)). The installed optimum-intel must support the model type. [omni.md Environment notes](../model-checker/omni.md#environment-notes) says how to check it and which commit to install.

Without `--task`, `infer_task` in `optimum/exporters/openvino/__main__.py` (optimum-intel) runs before the omni redirect and raises `KeyError`, because the Hub tag `any-to-any` has no mapping. `main_export` and `_main_quantize` in the same file force `image-text-to-text` for omni model types. The optimum-intel runtime class is `OVModelForMultimodalLM`, gated by `MULTIMODAL_LM_MODEL_TYPES`. GenAI test fixtures convert tiny omni models the same way (`tests/python_tests/samples/conftest.py`: `--trust-remote-code --task image-text-to-text`).

## Do not

- Read special token ids from transformers class defaults. They can be stale: Qwen3-Omni's config class publishes Qwen2.5-era ids. Read them from the exported `config.json`.
- Apply the chat template before media normalization. It moves media tags out of the user message and changes the output. Normalize media first, then apply the chat template.
- Force f32 on every speech submodel. Decide per submodel by measurement.
- Keep per-call media or the speech request in member state. Pass them as arguments.
- Blanket-xfail a test or use `xfail(strict=True)`. Use narrow xfails keyed to the exact error, with a ticket.
- Xfail around a tiny-checkpoint defect before checking its token ids, patch sizes and role ids against the tokenizer (CVS-194799); run the [Tiny checkpoint](omni-validation.md#tiny-checkpoint) checks first and get a failing checkpoint fixed upstream.
- Edit shared patchers, shared test fixtures or unrelated files to make your model pass; fix the model's own code, or file the shared problem as a new Jira ticket.
- Add a config knob the IR cannot honor; reject the field at validation instead (Step 5). Qwen3-Omni rejects `cp_repetition_penalty` for that reason.
- Add a cache without measuring it; measure the gain first and keep the cache only when it pays off. A talker embedding LRU saves at most 0.03%, so the talker has none.
- Keep a tensor from `get_tensor()` across the next `infer()`. It aliases the request buffer, so copy it first.

---

## Step 1 — Classify and design

**Goal:** decide the speech path (`talker`, `in-stream` or `separate-tts`) and map the model onto GenAI before writing code. Everything downstream depends on it.

### 1.1 Read the analysis report

Read `.model_analysis/<model_type>_analysis.md`. List the exported IRs (`openvino_*_model.xml`), the nested `config.json` sections and the `generation_config.json` speech keys.

### 1.2 Pick the speech path

| | `talker`: two-stage thinker → talker | `in-stream`: in-stream speech |
|---|---|---|
| Shape | Thinker VLM finishes (or streams) text and hidden states; a separate talker stack produces codec codes; a vocoder makes audio | The LM emits audio slots in its own token stream; a depth decoder samples codebooks from the last `hidden_states`; a feedback embedding re-enters the LM |
| Worked example | Qwen3-Omni | LFM3-Omni |
| GenAI hook | `TalkerBase` subclass or a new speech pipeline behind `Talker` | `VLMBackend::check_speech_in_stream` / `generate_with_speech` override |

Full comparison: [omni-architecture.md](omni-architecture.md#talker-vs-in-stream-models).

`separate-tts`: separate TTS module ([omni.md Step 0](../model-checker/omni.md#step-0-classify), worked example MiniCPM-o) has no GenAI speech path yet. Stop here and report the model as an unsupported speech architecture. Do not map it onto `talker` or `in-stream`.

### 1.3 Map the rest

- **Sibling VL model**: the closest existing `src/cpp/src/visual_language/*/classes.hpp`. Reusing it gives image, video and chat for free.
- **IR list**: which IR each GenAI component loads, and which are optional.
- **Token ids**: audio placeholder, speech markers, role ids. Source: exported `config.json` keys.
- **Speech path**: talker submodels for talker models, or depth decoder, feedback embedding and codec for in-stream models. Sample rate and samples per frame.
- **Config fields**: which `OmniTalkerSpeechConfig` fields the model honors and which it must reject.
- **Routing**: which hard-coded `model_type` checks need a branch ([omni-architecture.md](omni-architecture.md#hard-coded-routing-points)).

### Checkpoint

Append to `.model_analysis/<model_type>_analysis.md`:

```
## GenAI Omni Enablement Design
- Speech path type: talker | in-stream — because <reason>
- Sibling VL model: <name> — because <reason>
- IRs: <file> -> <GenAI component>, required|optional
- Token ids: <name>=<id> from config.json key <key>
- Speech path: <submodels>, sample rate <Hz>, samples per frame <formula from config>
- Config fields honored: <list>; rejected: <list>
- Routing changes: <file>: <change>
- Gaps: <items needing new infrastructure>
```

**Do not proceed to Step 2 until this section exists.**

---

## Step 2 — Text and image/video path

**Goal:** `VLMPipeline` matches optimum-intel on text and images before any audio work.

Follow vlm-model-enabler [Step 2](../vlm-model-enabler/SKILL.md#step-2--text-only-inference) and [Step 3](../vlm-model-enabler/SKILL.md#step-3--image-text-inference). Omni-specific points:

1. Add `VLMModelType::<NEW>` in `src/cpp/src/visual_language/vlm_config.hpp` and its strings in `vlm_config.cpp`. Parse nested sections (`thinker_config.*`, `talker_config.*` or the in-stream speech config).
2. Subclass the sibling's `InputsEmbedder` and `VisionEncoder` (`InputsEmbedderLFM3Omni : InputsEmbedderLFM3VL`, `InputsEmbedderQwen3Omni : InputsEmbedderQwen3VL`).
3. Add factory branches in **both** constructors, path and `ModelsMap`, in `inputs_embedder.cpp` and `vision_encoder.cpp`. A missing `ModelsMap` branch passes every path-based test.
4. Talker models: set `enable_audio_output`. `is_audio_output_enabled()` reads it and `OmniPipeline(vlm, talker)` rejects the model without it.

### Checkpoint

- [ ] Build succeeds
- [ ] `.model_enabler/<model_type>/test_text_only_compare.py` shows exact match with optimum-intel on 3 prompts
- [ ] `.model_enabler/<model_type>/test_image_text_compare.py` shows semantically similar output on 3 image prompts

**Do not proceed to Step 3 until text-only output matches exactly.**

---

## Step 3 — Audio input

**Goal:** audio encodes to the same token count and features as the HF processor and binds to the right prompt position.

### 3.1 Embedder overrides

```cpp
std::vector<EncodedAudio> encode_audios(const std::vector<ov::Tensor>& audios) override;
```

- `encode_audios` is pure. It returns one `EncodedAudio{audio_features, num_audio_tokens}` per input and keeps an empty input as a zero-token slot.
- Override the 7-arg `normalize_prompt(prompt, image_base_id, video_base_id, audio_base_id, images, videos, audios)`. Map `<ov_genai_audio_N>` through the shared media-tag normalization, then expand native tags to the encoder-derived pad count. Untagged audio is prepended.
- Override the audio-aware `get_inputs_embeds` and call the shared `vlm_utils::merge_audio_embeddings` (`src/cpp/src/visual_language/vlm_utils.hpp`). It binds placeholder run k to `audios[audios_sequence[k]]`, so reordered and repeated tags work.
- Flat prompts use list-relative N. `ChatHistory` uses conversation-absolute N.

### 3.2 Token ids

- Read the audio pad id and speech markers from the exported `config.json` (`VLMConfig`, or a reader such as `read_lfm3_omni_token_ids` in `lfm3_omni/speech_engine.hpp`).
- At construction, assert the tokenizer encodes the pad string as exactly that one id. Pattern: `encodes_audio_pad_as_single_token` in `qwen3_omni/classes.cpp`. On mismatch, fail with a re-export hint.

### 3.3 Feature extraction

Port the HF processor and encoder `forward()` exactly:

- Chunk width and **disjoint** windows. Overlapping windows duplicate words.
- Padding to the **longest actual chunk**, not a full window. Sub-window audio otherwise reads past the mask.
- Post-CNN length formula.
- Centered vs uncentered STFT (`WhisperFeatureExtractor::extract_uncentered`), log floor, normalization.
- Validate input at the boundary: 1-D f32, length bounds.

Test with clips longer than the largest attention window. A 1600-frame window hides the duplication bug below 16 s.

### 3.4 C++ tests

Add model-free tests: per-chunk length sum vs a port of the HF output-length function over a wide frame range, plus duration-to-token tables from the HF processor. Patterns: `tests/cpp/test_audio_encoder_validation.cpp`, `tests/cpp/test_lfm3_audio_feature_extractor.cpp`, `tests/cpp/test_qwen3_omni_audio_merge.cpp`.

### Checkpoint

Write `.model_enabler/<model_type>/audio_token_counts.md`:

```
| Duration (s) | HF processor tokens | GenAI tokens |
|---|---|---|
| 0.5 | | |
| 1 | | |
| 4 | | |
| > largest window | | |
```

- [ ] All rows equal
- [ ] `.model_enabler/<model_type>/test_audio_text_compare.py` transcribes a real clip with no repeated words
- [ ] C++ length-formula tests pass

**Do not proceed to Step 4 until token counts match the HF processor.**

---

## Step 4 — Speech output

**Goal:** `OmniPipeline(models_path, device)` returns speech, streamed and non-streamed.

### 4.1 Talker models

- Implement a `TalkerBase` subclass, or add a speech pipeline that `Talker::Impl` dispatches to. `Talker` is hard-wired to `Qwen3OmniSpeechPipeline` today (`src/cpp/src/omni/talker.cpp`).
- Provide the full virtual set, a path constructor and a `ModelsMap` + `device_mapping` constructor.
- Install `SpeechStreamerGuard` (`src/cpp/src/omni/speech_streamer_utils.hpp`) before any work, so `end()` runs once on every path.
- The talker reads `intermediate_hidden_states[0]` and `full_token_ids[0]` from `VLMDecodedResults`.

### 4.2 In-stream models

- Override `check_speech_in_stream` and `generate_with_speech` in the backend (`src/cpp/src/visual_language/pipeline_base.hpp`). The base `check_speech_in_stream` throws.
- The LM IR must export `hidden_states`. Compile all speech submodels in the constructor. Tolerate missing optional IRs, but name the missing model when a request needs it.

### 4.3 Routing

`OmniPipeline(models_path, ...)` in `src/cpp/src/omni/pipeline.cpp` picks talker vs talker-less with a hard-coded `model_type` check. A third model should replace the `==` checks with a capability predicate rather than add another.

### 4.4 Precision and parity

- **GPU precision**: per submodel, by measurement. Qwen3-Omni forces f32 only on the CodePredictor. f32 on Code2Wav attenuates the waveform (`speech_compilation_props` in `qwen3_omni/speech_pipeline.cpp`).
- **Vocoder streaming**: left-context chunked decode, one warmup trim per utterance.
- **Codec quantization**: compile the codec without dynamic quantization when chunk parity matters (`AUDIO_DECODER_DEFAULTS` in `lfm3_omni/speech_engine.cpp`).
- **Sampling parity**: repetition penalty once per unique id. Processor order is penalty, suppress, temperature, top-k, top-p, min-p.

### Checkpoint

- [ ] `.model_enabler/<model_type>/test_speech.py` writes a non-empty 24 kHz mono WAV per turn (or the model's documented rate)
- [ ] Streamed concatenation length == non-streamed waveform length
- [ ] A counting streamer sees `end()` exactly once, including on a rejected request

**Do not proceed to Step 5 until speech is produced and streamed length matches.**

---

## Step 5 — Config surface

**Goal:** speech settings flow through one config type and are validated everywhere.

- Reuse `OmniTalkerSpeechConfig` (`src/cpp/include/openvino/genai/omni/talker_speech_config.hpp`). Map the checkpoint's `generation_config.json` speech keys onto existing fields. LFM3-Omni maps `audio_temperature`/`audio_top_k` onto `cp_temperature`/`cp_top_k`.
- A new field needs all of: an entry in `omni_talker_speech_config_keys()`, AnyMap parsing, validation on every entry point, pybind, `.pyi` and JS ([omni-architecture.md](omni-architecture.md#omnitalkerspeechconfig)).
- Reject fields the model cannot honor. Patterns: `has_in_stream_speech_fields` in `src/cpp/src/omni/talker.cpp`, and LFM3-Omni rejecting `speaker` and `talker_*`.

### Checkpoint

- [ ] Every honored field changes output in a test; every rejected field raises
- [ ] An out-of-range value is rejected through the typed, AnyMap and Python entry points

---

## Step 6 — Continuous batching and paged attention

**Goal:** speech works on the backends it claims, and fails loudly on the rest.

- **Talker models** need CB hidden-state collection. Export `intermediate_hidden_states` with a static last dimension and set `return_omni_outputs` internally. `HiddenStateCache` then replays hidden states under prefix caching. `assert_omni_capable` rejects SDPA (`src/cpp/src/omni/pipeline_impl.cpp`).
- **In-stream models** run speech on SDPA through `requires_sdpa` (`src/cpp/src/visual_language/pipeline.cpp`), or on PA through a CB step hook. A generic `IStepHook` does not exist yet ([IStepHook](omni-architecture.md#istephook-pending)).
- If text mode must not sample speech tokens, return them from `get_suppressed_token_ids()`. Beam search is then rejected, because it bypasses the logit processor.
- With speech output, use greedy or multinomial sampling with `num_return_sequences == 1`. `enforce_text_config_compatible_with_audio` rejects beam search, speculative decoding and prompt lookup.

### Checkpoint

- [ ] Speech or a clear error on each of SDPA and PA
- [ ] Talker models: turn 2 with prefix caching gives the same token ids as without, and a cache hit is asserted
- [ ] Text mode never emits the suppressed ids

---

## Step 7 — Bindings, docs, samples

- **Python**: update `src/python/py_omni_pipeline.cpp` and `py_vlm_pipeline.cpp` as needed, then regenerate `src/python/openvino_genai/py_openvino_genai.pyi` and update `__init__.py`. Keep kwargs aligned with C++ AnyMap keys.
- **JS**: `src/js/lib/utils.ts` and `src/js/src/helper.cpp` for any new config field.
- **Roles**: add new submodel roles to `known_roles` in `src/cpp/src/utils.cpp` so `MODEL_PROPERTIES` per-role overrides work.
- **Site docs**: describe behavior generically with a per-model list, in C++ and Python tabs (`site/docs/use-cases/visual-processing/_sections/_usage_options/index.mdx`). Add the model to `site/docs/supported-models/_components/vlm-models-table/models.ts` with its export command and transformers requirement.
- **Samples**: `samples/cpp/omni/` and `samples/python/omni/`. Write `output_audio_<turn>.wav` per turn, 24 kHz mono. `omni_chat` must build through `OmniPipeline(models_path, device)`, never by constructing a `Talker`.
- **Release notes**: any public API rename or removal needs a release-note ticket (CVS-192824).

### Checkpoint

- [ ] `.pyi` regenerated and committed with the binding change
- [ ] C++ and Python samples run on the tiny model
- [ ] Docs list the model in the generic section and the supported-models table

---

## Step 8 — Repository tests and CI

Check the tiny checkpoint's consistency, then add model-free C++ tests, a `tests/python_tests/test_<model_type>.py` suite with a self-exporting tiny-model fixture, a pytest marker, and wheel and samples matrix entries with exact pins. Full checklist: [omni-validation.md](omni-validation.md).

**Evidence rule:** record the exact pytest command and its result. A `-k` filter that selects zero tests is not evidence. If local execution is blocked, record the command, the blocker and the CI job that covers it.

### Checkpoint

- [ ] Every item in [omni-validation.md](omni-validation.md) "Repository tests" and "CI registration" is done or has a recorded reason
- [ ] Narrow pytest command, collected count and result recorded

---

## Step 9 — Real-model validation

Run the full-size model: per-turn WAV from the samples, WWB visual-text and speech-generation where supported, llm_bench with explicit `--model-type`, ASR WER, TTS WER, streaming parity, GPU precision.

- Commands: [../model-checker/omni.md](../model-checker/omni.md) Steps 1-3, and its [Verdict](../model-checker/omni.md#verdict).
- Checklist (precision and backend matrix, samples, accuracy and parity): [omni-validation.md](omni-validation.md#real-model-checks).
- On a WWB or llm_bench failure: the omni sections of [../wwb-fail-analyzer/SKILL.md](../wwb-fail-analyzer/SKILL.md) and [../llm-bench-fail-analyzer/SKILL.md](../llm-bench-fail-analyzer/SKILL.md).

### Checkpoint

- [ ] `.model_enabler/<model_type>/validation.md` holds the commands, numbers and reference for each check

---

## Known gaps

Out of scope for an enablement change. List the ones that apply in the change description. The WWB, llm_bench and export gaps live only in [omni.md Known gaps](../model-checker/omni.md#known-gaps). Enablement-specific ones:

- The Python sample takes audio as `--audio <wav>`. The C++ sample takes it positionally (`<model> <image> <audio> <video>`).
- CVS-194799: inconsistent token ids and patch sizes in `tiny-random-qwen3-omni` block audio and video tests on a checkpoint that is not regenerated. The audio guard test (`test_qwen3_omni_audio_rejected_on_audio_token_id_mismatch` in `tests/python_tests/test_vlm_pipeline.py`) runs on a corrupted copy of `config.json`.

## Final Deliverables

- [ ] `.model_analysis/<model_type>_analysis.md` has the `## GenAI Omni Enablement Design` section
- [ ] All experiment scripts exist and pass in `.model_enabler/<model_type>/`
- [ ] Audio token-count table matches the HF processor
- [ ] Speech produced, streamed and non-streamed lengths equal, `end()` exactly once
- [ ] Config fields honored or rejected, validated on every entry point, bound in Python and JS
- [ ] Tests, marker and CI entries added per [omni-validation.md](omni-validation.md)
- [ ] Narrow pytest command and result, or the exact local blocker, recorded
- [ ] Samples, site docs and supported-models table updated
- [ ] `git diff --name-only` contains only intended source, test, docs and CI files
- [ ] No debug prints, scratch artifacts, local absolute paths or unrelated edits remain

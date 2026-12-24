# Omni Model Validation Checklist

Tests, CI registration and real-model checks a new omni model needs before it counts as enabled. Used by Steps 8 and 9 of [SKILL.md](SKILL.md). Each item names the PR that introduced the convention or the file to copy from. Commands for export, WWB and llm_bench live only in [../model-checker/omni.md](../model-checker/omni.md).

## Repository tests

### Model-free C++ tests

Cover arithmetic, binding and validation logic without a model. Add a file under `tests/cpp/` next to these patterns:

| Pattern file | Covers |
|---|---|
| `test_audio_encoder_validation.cpp` | Input validation, disjoint chunking, token count vs a port of the HF length formula (#4452) |
| `test_lfm3_audio_feature_extractor.cpp` | Feature extraction vs HF reference values (#4772) |
| `test_whisper_feature_extractor.cpp` | Whisper-style log-mel defaults (#4102) |
| `test_qwen3_omni_audio_merge.cpp` | Pad expansion, run → audio binding, mismatch rejection (#4422) |
| `test_media_tag_normalization.cpp` | `<ov_genai_audio_N>` placement, mixing, ranges, absolute chat indices (#4422) |
| `test_audio_chunk_frames_validation.cpp` | `OmniTalkerSpeechConfig` bounds and AnyMap parsing (#4102, #4636) |
| `test_qwen3_omni_speech_pipeline.cpp` | Speech pipeline helpers |
| `test_intermediate_hidden_states.cpp` | `HiddenStateCache` and per-position hidden states (#4711) |
| `test_embeddings_registry.cpp` | Media cache hits, ROI and misaligned tensors (#4422, #4702) |
| `test_video_frame_sampling.cpp` | Frame index sampling vs transformers (#4772) |
| `utils.cpp` | `speech_streamer` AnyMap round trip (#4247) |

### Tiny checkpoint

Check the tiny checkpoint's consistency before writing any xfail. `tiny-random-qwen3-omni` once failed all three (CVS-194799):

- [ ] Every placeholder token (image, audio, video) is in the tokenizer vocab and encodes to the `*_token_id` in `config.json`.
- [ ] Image and video `patch_size` match between processor and vision configs.
- [ ] Talker role token ids are within the tokenizer vocab (class A).

If a check fails, get the checkpoint fixed upstream. Do not xfail around it.

### Python suite

Put model tests in `tests/python_tests/test_<model_type>.py`. Copy structure from `tests/python_tests/test_lfm3_omni.py`. Shared omni API tests live in `test_omni_pipeline.py` and `test_omni_speech_streaming.py`.

```python
pytestmark = pytest.mark.<model_type>
F32 = {"INFERENCE_PRECISION_HINT": "f32"}  # ARM CPUs default to f16
```

Fixture:

- [ ] Export `optimum-intel-internal-testing/tiny-random-<model>` inside the fixture through the shared HF snapshot flow (`retry_request(lambda: snapshot_download(...))`), not a raw hub id passed to the CLI (#4247, #4636).
- [ ] Skip, with the reason in the message, when the installed transformers version is too old or `"<model_type>" not in TasksManager._SUPPORTED_MODEL_TYPE` (`_lfm3_omni_export_supported` in `test_lfm3_omni.py`).
- [ ] Register the marker in `tests/python_tests/pytest.ini` next to `qwen3_omni` and `lfm3_omni`.

Behavior, each with an exact assertion:

- [ ] Both backends: parametrize SDPA and PA; skip PA on macOS arm64 (CVS-194249).
- [ ] DI: Python subclasses of `VLMPipelineBase` and `TalkerBase` dispatch correctly and outlive their Python references (#4247).
- [ ] Path constructor == `ModelsMap` constructor, **exactly** on CPU, for text and speech (#4247).
- [ ] Speech `max_new_tokens` gives exactly that many steps or frames, not a range (#4247, #4772).
- [ ] Different `rng_seed` values give distinct speech; the same seed repeats exactly.
- [ ] Changing `speaker` changes speech (class A, #4247).
- [ ] `ChatHistory` with every modality the model accepts; media does not replay on later turns (#4422).
- [ ] Speech streamer `end()` called exactly once, including on rejected requests (#4772).
- [ ] Streamed chunks concatenate to the returned waveform, length equals the non-streamed decode, and error vs full decode is bounded and falling as left context grows (#4636).
- [ ] Prefix caching: assert the cache hit (`perf_metrics.get_num_prefix_cache_hit_tokens()`), then compare token ids and hidden states with a no-prefix-cache run. Without the hit assertion the test passes on full recompute (#4711).
- [ ] Text mode never samples suppressed ids, and beam search is rejected when they exist (#4772).
- [ ] Rejected config fields raise (`test_rejects_talker_fields` pattern).
- [ ] Guards (token-id mismatch, missing submodels) are tested by corrupting a **copy** of `config.json` in `tmp_path`, not by relying on a broken checkpoint. Pattern: `test_qwen3_omni_audio_rejected_on_audio_token_id_mismatch` in `tests/python_tests/test_vlm_pipeline.py` (#4581).
- [ ] Optimum parity: text exact vs `OVModelForMultimodalLM` for each modality.
- [ ] Xfails are narrow: keyed to the exact error string, with a linked ticket, and without `strict=True`, which blocks CI once the cause is fixed (#4015 review, #4422).
- [ ] Class B: check speech structurally (frame counts, slot layout, streaming, seeds), not by equal codes, because GenAI and torch RNGs differ (#4772).

### Samples test

`tests/python_tests/samples/test_omni_chat.py` runs the C++ and Python samples on the tiny model over two turns, media on turn 1 only. Per turn it checks that `output_audio_<turn>.wav` exists, is 24000 Hz, mono (`ndim == 1`) and non-empty (#4599). It does not compare C++ and Python output. Video input is an MJPEG AVI, because CI OpenCV has no FFmpeg (#4599).

- [ ] Add the tiny model to `tests/python_tests/samples/conftest.py` with `convert_args` `["--trust-remote-code", "--task", "image-text-to-text"]`.
- [ ] Add a `test_omni_chat.py` parametrize entry with a per-param marker.

## CI registration

- [ ] `.github/workflows/test_matrices/{linux,manylinux,windows,mac}/wheel_tests.yml`: a model entry with exact pins and `components: [omni]`. Copy the `LFM3-Omni` entry:

  ```yaml
  - name: <Model>
    cmd: |-
      python -m pip install transformers==<exact>
      python -m pip install --no-deps "optimum-intel @ git+https://github.com/huggingface/optimum-intel.git@<sha>"
      python -m pytest -v ./tests/python_tests/test_<model_type>.py --override-ini cache_dir=/mount/caches/pytest/
    timeout: 30
    components:
      - omni
  ```

- [ ] Pin per model. Qwen3-Omni CI uses `transformers==5.1.0`. LFM3-Omni CI uses `transformers==5.20.2`, which is GenAI's own CI pin only and cannot export Qwen3-Omni. Omni models cannot share one requirements set (#4772, #4886). Local export needs the exporter's exact pin: [omni.md Environment notes](../model-checker/omni.md#environment-notes).
- [ ] Leave a re-pin comment when the optimum-intel pin is a pre-merge commit.
- [ ] `.github/workflows/test_matrices/{linux,windows}/samples_tests.yml`: an entry with your `marker` and `VLM_samples` component. There is no mac samples entry (#4599).
- [ ] `.github/labeler.yml`: add new source, test and sample paths under `'category: omni'`.
- [ ] `.github/components.yml`: confirm the `omni` component covers the new paths.
- [ ] macOS arm64 has no PA: skip PA tests there (CVS-194249). The mac `Omni (API)` entry runs `test_omni_pipeline.py` only.
- [ ] WWB and llm_bench omni tests need transformers ≥ 5.1 and run in the `transformers_higher_v5_1` lane, and the main lanes stay on an older pin (#4575).

## Real-model checks

Run on the full-size export. Record command, numbers and reference in `.model_enabler/<model_type>/validation.md`. `<HF_ID>` is the HuggingFace id, `<OV_DIR>` the exported IR directory. Use one venv per model, set up by [omni.md Environment notes](../model-checker/omni.md#environment-notes).

Export and run WWB and llm_bench with [../model-checker/omni.md](../model-checker/omni.md) Steps 1-3, then read its [Verdict](../model-checker/omni.md#verdict). This section lists what to run those commands on and what to check beyond them.

### Samples

- [ ] Run `samples/cpp/omni/omni_chat <OV_DIR> <IMAGE> <AUDIO> <VIDEO>` and `samples/python/omni/qwen3_omni_chat.py <OV_DIR> <IMAGE> <VIDEO> --audio <AUDIO>` over two turns. Check each `output_audio_<turn>.wav` automatically: non-empty, 24 kHz mono, and an ASR round trip (transcribe it with Whisper and record WER against that turn's text reply). Record human listening as pending. It is not a pass criterion.

### WWB

The model must be in `OMNI_MODEL_TYPES` (`tools/who_what_benchmark/whowhatbench/utils.py`), with a processor-based inputs preprocessor and, if incremental chat fails, an entry in `full_chat_types` (`chat_visualtext_evaluator.py`) (#4015).

- [ ] Visual-text at fp16, int8 and int4, Optimum and GenAI, PA and SDPA. The HF fp32 reference (`--hf --torch-dtype fp32`) gives a stable CPU reference (#4465). Reference values and the gate: [omni.md Step 1](../model-checker/omni.md#step-1-wwb-visual-text) and [Verdict](../model-checker/omni.md#verdict).
- [ ] Speech-generation: record the `overall similarity` and `text WER` columns. No published threshold exists (#4077).
- [ ] Pass each architecture's own HF `generate` arguments. Qwen3-Omni ignores plain `max_new_tokens` and `eos_token_id`, so it needs `thinker_`-prefixed kwargs and `return_audio=False` for text (#4015). LFM3-Omni takes plain `max_new_tokens` and `generation_mode="text"`.
- [ ] WWB ignores `--seed` and `--max_new_tokens` for omni speech; the wrappers hardcode seed 42 and 128 tokens (#4077).
- [ ] The WWB omni CLI test passes `None` thresholds: it is a smoke test, not an accuracy gate (#4575). Report real-model numbers separately.

### llm_bench

Always pass `--model-type`. An omni model type is registered under several use cases with the same `OVModelForMultimodalLM` class, so auto-detection is ambiguous (#4112). Register the model in the `USE_CASES` entries in `tools/llm_bench/llm_bench_utils/config_class.py` and extend `is_omni_model` in `model_utils.py`. Both match a hyphenated prefix of `model_type` (`qwen3-omni`), while WWB `OMNI_MODEL_TYPES` needs the exact underscored `model_type` mapped to the HF class name.

- [ ] Run visual-text, speech-recognition and speech-generation with both `--genai` and `--optimum`. Speech-generation reports RTF; record it with `Output size`.

### Accuracy and parity

- [ ] **ASR WER**: transcribe a fixed LibriSpeech set through `OmniPipeline` and the HF reference; WER must match within noise. Include clips longer than the encoder's largest window (#4452).
- [ ] **TTS WER**: synthesize fixed sentences and transcribe them with Whisper. Compare the trend against HF, not exact values, because sampling RNGs differ (#4772).
- [ ] **Streaming parity**: streamed vs one-shot waveform length equal; sample error bounded (#4636, #4772).
- [ ] **GPU precision**: run speech on GPU. If codes flip or the waveform degrades, force f32 only on the submodel that needs it and record the evidence (#4187, #4218).
- [ ] If WWB or llm_bench lack support for the model, record the custom scripts used and add the gap to the PR body. LFM3-Omni has no WWB or llm_bench entries (#4772).

## Evidence rules

- Record the exact command and its result for every check.
- A pytest `-k` or marker that collects zero tests is not evidence. Record the collected count.
- A pass with every test skipped is not evidence. Record the skip reason and the CI job that will run it.
- Never treat HTTP 401/403/404 from a guessed tiny-model id as a pass.
- If a check cannot run locally, record the command, the blocker and the expected CI coverage.

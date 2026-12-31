# OpenVINO™ GenAI Tests

This tests aim to validate support for vanilla and continuous batching GenAI APIs.

## Setup environment

In order to run tests first of all build or install OpenVINO GenAI library, follow instructions [GenAI Library README](../../src/README.md).

Then install requirements for tests:
```sh
pip install -r tests/python_tests/requirements.txt
```

## Run Tests

```sh
python -m pytest tests/python_tests/
```

If you have built GenAI library by yourself instead of using wheel please set `PYTHONPATH` so that test could find library, e.g.
```sh
PYTHONPATH=$PYTHONPATH:.../openvino.genai/build-Release/ python -m pytest tests/python_tests/
```

## Customize tests run

Tests have different sets of models for different purposes. If you wish to run specific tests, you can use `-k` option, for example to run only multibatch and chat tests:
```sh
python -m pytest tests/python_tests/ -k "test_multibatch and test_chat"
```

If you wish to run all tests except beam search do the following:
```sh
python -m pytest tests/python_tests/ -k "not test_beam_search"
```

Argument `--model_ids` can be used to run tests selectively only for specific models. HF model ids should be separated by space, e.g:
```sh
python -m pytest tests/python_tests/ -k "test_multibatch" --model_ids "TinyLlama/TinyLlama-1.1B-Chat-v1.0 Qwen/Qwen2-0.5B-Instruct"
```

List of currently supported models can be found in tests/python_tests/data/models.py:get_models_list

## GGUF Frontend Tests

The Linux precommit GGUF jobs include a tiny-model suite comparing the frontend with
the regular Optimum export path:

```sh
python -m pip install transformers==5.0.0
python -m pytest tests/python_tests/gguf_tests/test_gguf_frontend.py -v
```

It downloads pinned Llama, Qwen3, Phi-3 and Gemma-3 GGUFs (about 79 MB total), plus
their source tokenizer/configuration files, into the Hugging Face cache. The reference
is exported through Optimum from the same GGUF weights. No model binaries are stored
in this repository; reference IRs and serialization outputs use pytest temporary directories.
Tests cover PA, SDPA and automatic backend selection, exact generation comparisons,
batched prompts, beam search, encoded inputs, tokenizer whitespace, streaming and saved-IR reloads. Batch and beam tests
use PA/default; native SDPA attention masks currently support batch one. A continuous batching
pipeline built directly from each GGUF serves greedy and beam-search requests with different lengths
together; it checks GGUF tokenizer IDs, generated token IDs and beam scores. The Optimum
Gemma-3 reference requires Transformers 5.0, matching the regular LLM job. The existing reader
suite separately retains its model/quantization and native-tokenizer coverage.

The VLM cases convert pinned tiny Gemma-3, Gemma-4, unified Gemma-4, Qwen3.5,
Qwen3.5 MoE and Muse Glimmer checkpoints into language/projector GGUF pairs under
`OV_CACHE` (`converted_models/gguf_vlm/`, keyed by checkpoint and converter revisions).
They cover CPU image, video and Gemma-4 audio generation with SDPA and PA. Image/streaming
checks reuse `test_vlm_pipeline.py` helpers; these VLM checks cover integration and backend agreement, not Optimum output parity.
A Gemma-3 regression covers truncated image slots, chat-cache resets and cancellation;
adapter tests cover language-model overrides in SDPA and prompt-lookup pipelines.
A non-strict xfail tracks pending Muse Glimmer image/video handling in
`test_vlm_pipeline.py` (`CVS-192673`).

This suite validates GenAI integration rather than standalone frontend translation.
OpenVINO frontend tests should check graph conversion, operators and metadata handling
in the OpenVINO repository. These tests additionally exercise GenAI's reader selection,
metadata-to-tokenizer construction, attention backend selection, generation APIs,
streaming and serialization/reload behavior.

For each pinned model, the suite:

1. Downloads the selected GGUF and the matching source tokenizer/configuration files.
2. Reconstructs a Hugging Face model from those GGUF weights and checks that no weights
   are missing, unexpected or mismatched.
3. Exports that reconstructed model and tokenizer to reference IRs with Optimum Intel.
4. Loads the original GGUF through GenAI with `GGUF_READER="FRONTEND"` for SDPA, PA and
   automatic pipeline selection, using the same reference inference settings.
5. Compares tokenizer IDs and decoded text, greedy generation, batches, beam tokens and
   scores, encoded inputs and streamed output against the reference path. It also checks
   the standalone GGUF tokenizer.
6. Saves model/tokenizer IRs beside a temporary copy of the GGUF, reloads them through
   the regular IR path, and checks that generation is unchanged.

The same precommit jobs also run generated-model architecture tests:

```sh
python -m pip install cmake==3.26.4
python -m pytest tests/python_tests/gguf_tests/test_gguf_generated.py -v
```

These tests fetch a SHA-256-verified source archive of llama.cpp at
`19cce6919992fdffd92e0ac152caaf1e2b8f254e` and build only its CPU generator and a
reference runner (CMake >=3.24 and a C++20 compiler are required). Both use the same
revision. `generate.cpp` reuses the upstream `test-llama-archs` factory for architecture
metadata and tensor shapes, and preserves the previous per-tensor seeded random weights.
It removes unrelated metadata and
optional bias/RoPE/quantization-scale tensors and the LFM2 audio-detokenizer head, retains
required biases (all Jais2/GPT-OSS biases and the GLM4-MoE/LFM2-MoE/MiniMax-M2 expert-selection
bias), and centers normalization weights around one (Gemma applies its own offset). MoE fixtures select
two of four experts. The tiny-model factory cannot provide usable models for AFMoE, DeepSeek2-OCR,
EXAONE-MoE, Gemma3, Gemma4, LFM3, Mellum, Muse-Glimmer or PLaMo3, so these use OpenVINO GGUF frontend
accuracy fixtures: two- to four-layer F32 GGUFs with a 32-token vocabulary, downloaded from OpenVINO
`0a3e3fb5e92b7c8bec70dece0bcaafe09703a1f6` and checked against pinned SHA-256 digests. The runner
reloads the finalized or downloaded GGUFs and independently produces greedy token IDs and log
probabilities using llama.cpp CPU, with OpenVINO disabled in that build. The LFM3 fixture uses the same
runner for full 16-token prefill/decode references.
Both sides use F32 inference/KV caches and no dynamic quantization.
GenAI checks prefill/decode with SDPA, PA and automatic selection. Continuous batching runs
concurrent requests with chunked prefill, whole-prompt scheduling, KV-cache preemption
(three 32-token CPU blocks, below the total demand) and prefix caching (the second round must report
at least one full cached block of prompt hits), comparing
token IDs and log probabilities. Inputs include a sliding-window-boundary case.
The fixtures have no text vocabulary, so an auxiliary tokenizer only satisfies the
pipeline constructor; comparisons use token IDs. The Optimum suite above separately
checks real tokenizer behavior.

Build outputs, GGUFs and references are generated in pytest temporary directories,
not committed. Only the pinned OpenVINO fixtures (under 1 MiB each) are downloaded. For repeated local runs,
`GGUF_LLAMA_BUILD_DIR=/absolute/path` reuses the reference build, rebuilding as needed.
With the build cached, the generated suite took 47.85 seconds locally (271 passed,
39 skipped and 18 xfailed); the first run, including the reference build, took 120.35 seconds.
The Optimum suite took about 80 seconds with download caches warm.
In Linux wheel CI, the GGUF test job collected 239 cases and took 281.62 seconds on the PR base
([run](https://github.com/openvinotoolkit/openvino.genai/actions/runs/44161491215/job/134324571639)),
versus 456 cases and 339.88 seconds on the original test-expansion branch
([run](https://github.com/openvinotoolkit/openvino.genai/actions/runs/44180112823/job/134395293098)).
The new llama.cpp pin and LFM3 decode coverage have not yet been measured in CI.
The job has a 30-minute timeout. CI timings depend on download caches and runner load.

The 42 model cases cover 37 architecture IDs. Generated cases: BailingMoE2, ERNIE4.5-MoE,
EXAONE4, Gemma, Gemma2, GLM4-MoE, GPT-OSS, Hunyuan-Dense, Hunyuan-MoE, Jais2, LFM2, LFM2-MoE,
Llama, Maincoder, Mamba2, MiniCPM, MiniMax-M2, Mistral3, Nemotron-H, OLMoE, Phi3, Qwen2, Qwen3,
Qwen3.5, Qwen3.5-MoE, Qwen3MoE and SmolLM3. Llama, MiniCPM and Mistral3 have separate dense and
MoE cases. Each two-layer generated F32 model is about 4-12 MiB. OpenVINO fixture cases: AFMoE,
DeepSeek2-OCR, EXAONE-MoE, Gemma3, Gemma4 (MoE, MQA and per-layer-embedding variants), LFM3,
Mellum, Muse-Glimmer, PLaMo3 and Qwen4. Together they cover the frontend's text decoder architectures,
except the speculative-decoding draft head (`dspark`) and the embedding-only `llama-embed`.
The architecture list is explicit: missing exports fail setup rather than silently
skipping coverage. Continuous batching log probabilities allow F32 reduction-order drift:
`rtol=1e-4` for generated models and `rtol=5e-3` for the OpenVINO fixtures, which drift more
(up to about 4e-3 relative) and whose frontend accuracy tests accept an NMSE up to 1e-5.
LFM3 runs the same preemption and prefix-caching scenarios as the other architectures.

Known limitations are isolated from the passing cases:

| Cases | Status |
| --- | --- |
| Mamba2 explicit PA/continuous batching | Non-strict xfail: no SDPA node for PA conversion |
| Nemotron-H explicit PA/continuous batching | Non-strict xfail: SelectiveSSM fusion-count check fails during PA conversion |
| Gemma2 explicit PA/continuous batching | Non-strict xfail: soft-capped attention has no SDPA node for PA conversion; automatic fallback passes |
| LFM3 prefix-caching continuous batching | Non-strict xfail, [CVS-196941](https://jira.devtools.intel.com/browse/CVS-196941): restored cached state changes log probabilities by up to 0.047 on the synthetic fixture (token IDs match) |
| Qwen4 prefix-caching continuous batching | Non-strict xfail, [CVS-196941](https://jira.devtools.intel.com/browse/CVS-196941): restored cached state changes log probabilities by up to 0.04 on the synthetic fixture, which flips the fifth generated token |
| Qwen3.5/Qwen3.5-MoE prefix-caching continuous batching | Non-strict xfail, [CVS-196941](https://jira.devtools.intel.com/browse/CVS-196941): restored GatedDeltaNet state changes log probabilities by about 3e-3 on synthetic fixtures (token IDs match; LFM2 restores exactly) |

Expected failures still execute. Unexpected passes are reported as XPASS without failing
the suite; remove their markers after confirming the fixes are available in the tested
OpenVINO builds. Generator/build/reference failures are never xfailed. Run with `--runxfail`
to reproduce the underlying failures.

Real-model comparisons with llama.cpp remain opt-in and require the WWB GGUF dependencies:

```sh
WWB_GGUF_TESTS=1 python -m pytest tools/who_what_benchmark/tests/test_cli_text_gguf.py -m gguf_small -v
```

Omit `-m gguf_small` to include the larger checkpoints. Tiny-model coverage is not a
claim that all frontend architectures or production quantization formats are tested.

### Adding GGUF model coverage

When adding a new architecture or fixing its integration:

1. Add conversion/operator/metadata regressions in the OpenVINO frontend tests for the
   frontend change itself.
2. Add an explicit case to `test_gguf_generated.py:ARCHITECTURES` / `MODEL_CASES` when the
   pinned llama.cpp factory supports it. For a newly supported factory, update its pinned
   revision and source hash together and verify the generator and reference runner.
   When the pinned saver cannot export the architecture, add its OpenVINO GGUF frontend
   accuracy fixture to `OPENVINO_FIXTURES` with its SHA-256, bumping `OPENVINO_FIXTURE_REVISION`
   if needed, and confirm the pinned llama.cpp runner loads it.
   Run every applicable SDPA, PA, automatic and continuous-batching case against the
   independent llama.cpp reference; include dense/MoE variants where applicable.
3. For tokenizer or end-to-end integration coverage, add a small GGUF to
   `test_gguf_frontend.py:TINY_GGUF_MODELS`, pin both the GGUF repository and the matching
   source tokenizer/configuration revision, and confirm the reference model is rebuilt
   from the same GGUF weights. This runs the tokenizer, generation, streaming and saved-IR
   checks above. Prefer small fixtures that keep precommit downloads and runtime bounded.
4. For production weights or quantization coverage, add a real-checkpoint case to
   `tools/who_what_benchmark/tests/test_cli_text_gguf.py:GGUF_MODELS` and run the opt-in
   llama.cpp comparison. Mark it `gguf_small` only when the download is under about 1 GB.
5. Document any unsupported case with a specific skip reason or non-strict xfail, and remove
   the marker once fixed. Keep setup, generator and reference failures visible.

Run both precommit suites after updating coverage and record pytest counts and elapsed
runtime. A new architecture is not fully covered by a tokenizer-only or single-backend run.

## Test Samples
To test samples, set the `SAMPLES_PY_DIR` and `SAMPLES_CPP_DIR` environment variables to the directories containing your Python samples and built C++ samples respectively. The `SAMPLES_CPP_DIR` should point to the folder with built C++ samples, which can be installed using `cmake --component samples_bin`. For example:
```sh
SAMPLES_PY_DIR=openvino.genai/samples/python SAMPLES_CPP_DIR=openvino.genai/samples_bin python -m pytest tests/python_tests -m samples
```

You can also use markers such as `llm` and `whisper` to run specific sets of tests. For example, to run only the `llm` tests:
```sh
python -m pytest tests/python_tests/samples -m llm
```

Or to run only the `whisper` tests:
```sh
python -m pytest tests/python_tests/samples -m whisper
```

If the `OV_CACHE` environment variable is set, all downloaded and converted models will be saved to the specified directory. This allows the models to be reused between runs, saving time and resources. For example:
```sh
OV_CACHE=$HOME/ov_cache python -m pytest tests/python_tests -m samples
```

If the `CLEANUP_CACHE` environment variable is set, all downloaded and converted models will be removed right after the tests have stopped using them. Note that this does not affect the HuggingFace (HF) cache. For example:
```sh
CLEANUP_CACHE=1 python -m pytest tests/python_tests -m samples
```

Test images are saved to pytest's default cache dir. It can be changed with `--override-ini cache_dir=new_path`. `-p no:cacheprovider` disables the cache.

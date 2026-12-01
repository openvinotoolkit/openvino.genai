---
name: update-genai-cli
description: "Add or update a native genai-cli exporter (torch.export + OpenVINO, without optimum-intel). Use when: optimum-intel cannot export a model, a model must be converted by genai-cli, a new model type/task/transformers version is added to an existing exporter, or the exported IR layout must change for a GenAI pipeline."
argument-hint: "<model_id or local checkpoint> <task> [GenAI pipeline]  e.g. allenai/MolmoWeb-4B image-text-to-text VLMPipeline"
---

# Update genai-cli

`genai-cli export` takes the same options as `optimum-cli export openvino`. A model whose `model_type` has a registered
native exporter is converted by genai-cli itself. Every other model goes to optimum-intel. This skill adds or changes a
native exporter so that its output directory loads directly in a GenAI pipeline.

Reference implementations:

| Exporter   | Kind                                                 | Files                                            |
| ---------- | ---------------------------------------------------- | ------------------------------------------------ |
| `molmo2`   | transformers VLM (remote code), stateful LM          | `src/python/openvino_genai/_cli/exporters/molmo2/` |
| `flashvsr` | non-transformers video-to-video, own modules, custom op, custom states | `exporters/flashvsr/` (branch `genai-cli-super-res`) |

Read [exporter-patterns.md](exporter-patterns.md) before writing export code.

## Inputs

- **model**: Hub id or local checkpoint directory.
- **task**: the optimum task name (`image-text-to-text`, `text-generation-with-past`, `video-to-video`, ...).
- **pipeline**: the GenAI pipeline that consumes the IRs. Its C++ loader defines the expected file and input/output names.
- Optional: `.model_analysis/<model_type>_analysis.md` from the `model-analysis` agent.

## Rules

- Use only native transformers or diffusers classes. Remote code (`trust_remote_code`) is allowed only when no native
  class exists and the user approved it; set `REQUIRES_REMOTE_CODE = True` in that case. If the model needs code that
  no library ships, write minimal PyTorch modules in the exporter's `modeling.py` from the reference inference code,
  and never import that code.
- Keep everything model-specific inside `exporters/<model_type>/`. Change `base.py`, `common.py` or `main.py` only for
  a capability other exporters can reuse, and keep existing exporters working.
- No public Python API: everything stays in the private `openvino_genai._cli` package.
- Put experiments in `.py` files under `.model_enabler/<model_type>/`, not in the repository tree.

## Step 1: Decide the scope

1. Read `config.json` (or `model_index.json` / `modular_model_index.json` for diffusers repositories) and get the
   `model_type`, or the diffusers pipeline `_class_name`.
2. Check whether an exporter already exists: `get_native_exporter(model_type, None)` in
   `openvino_genai._cli.exporters`.
   - **Exists**: extend it (new task, a `TRANSFORMERS_VERSION` bump, a new submodel or input). Jump to the matching step.
   - **Missing**: continue only if optimum-intel cannot export the model correctly, or the user asked for a native
     export. Otherwise the fallback already works: stop and say so.
3. Fix the IR contract with the pipeline: submodel file names and directories, input/output tensor names, shapes and
   dtypes, which states are stateful, and which config/processor files must sit next to the IRs. Take it from the
   pipeline's C++ loader, or from an existing optimum-intel export of a similar model.
4. Pin `TRANSFORMERS_VERSION`: the version whose native class (or remote code) the export is written for. Use `None`
   when transformers is not used. Other packages (for example `diffusers>=0.35`) go in `EXTRA_REQUIREMENTS`. genai-cli
   re-runs itself in a uv overlay when the installed versions differ.

## Step 2: Add the exporter package

```
src/python/openvino_genai/_cli/exporters/<model_type>/
  __init__.py   # imports the exporter class only: `from ...<model_type>.export import XExporter`
  export.py     # @register_exporter class + export code
  modeling.py   # optional: PyTorch modules written for export (no library class exists)
```

The package is discovered automatically: no registry edit is needed.

```python
@register_exporter
class XExporter(NativeExporter):
    MODEL_TYPE = "<model_type>"            # config.json model_type
    TASKS = ("<task>",)                    # first entry is used for --task auto
    TRANSFORMERS_VERSION = "<x.y.z>"       # or None
    EXTRA_REQUIREMENTS = ()                # e.g. ("diffusers>=0.35",)
    REQUIRES_REMOTE_CODE = False
    DIFFUSERS_PIPELINES = ()               # model_index.json _class_name values, for repos without config.json

    @classmethod
    def validate_args(cls, args):          # optional: reject options this exporter cannot honour
        super().validate_args(args)

    def export(self) -> None: ...
```

If `base.py` / `main.py` on the current branch lack `EXTRA_REQUIREMENTS`, `DIFFUSERS_PIPELINES` or
`TRANSFORMERS_VERSION = None`, port them from `genai-cli-super-res`: they are generic.

## Step 3: Implement `export()`

Build on the helpers in `exporters/common.py`:

1. `resolve_model_dir(args.model, args.cache_dir, _ALLOW_PATTERNS)`: download only what the export needs. Leave out
   training checkpoints, and keep `pytorch_model*.bin` when there is no safetensors file.
2. Load the model in fp32 with `attn_implementation="sdpa"`, call `eval()`, and run everything under `torch.no_grad()`.
3. For each submodel:
   - Wrap it in a small `nn.Module` whose `forward` takes exactly the pipeline inputs.
   - Capture it with `torch_export(module, args=..., dynamic_shapes=...)`.
   - Convert it with `convert_exported_program(ep, input_names, output_names)`.
   - For a decoder with KV cache, call `make_stateful(ov_model)`. It adds `beam_idx` and zero-initialised states.
     For other states, use `apply_make_stateful_transformation` with your own `ReadValue` initialisers (see flashvsr).
   - Save with `save_submodel(...)`, then `del` the model and call `gc.collect()` before the next submodel.
4. Compression: `compression = weight_compression_config_from_args(args)`. The main model (LM / DiT) gets
   `compression`. The small submodels get `INT8_SYM_CONFIG if compression else None`. Compress the main model in a
   second pass from a saved fp32 IR (`resolve_compression` + temporary directory, as in molmo2) to keep peak memory low.
5. Write the companion files:
   - Transformers models: `copy_model_files(model_dir, output)` and, unless `--disable-convert-tokenizer` is set,
     `convert_tokenizer(model_dir, output, chat_template)`.
   - Diffusers-style pipelines: a per-submodel `config.json` and a `model_index.json` that the GenAI loader reads.

## Step 4: Verify numerically

Do not trust structural checks alone. Use the tiny-random checkpoint first, then the real one.

1. Compare every exported IR on CPU in f32 (`INFERENCE_PRECISION_HINT=f32`, `KV_CACHE_PRECISION=f32`) with the PyTorch
   reference, on identical inputs. Check prefill **and** several decode steps, batch > 1, and inputs longer than the
   window or chunk size.
2. Run the GenAI pipeline end to end and compare it with the HF output: stateful (SDPA) and, for LLM/VLM, the
   PagedAttention (continuous batching) backend.
3. On GPU, run a long input in f16 against CPU f32, and audit fusions in `compiled.get_runtime_model()` (RoPE, SDPA,
   RMS, KV cache). If an error appears only on GPU or only at long context, see [exporter-patterns.md](exporter-patterns.md).
4. Run the **model-checker** skill (wwb similarity, llm_bench) on the exported directory.

## Step 5: Tests

- `tests/python_tests/test_genai_cli.py`: unit tests that need no downloads. Cover the registration
  (`get_native_exporter`), the class attributes, `validate_args` rejections, and `_ALLOW_PATTERNS` against a
  realistic repository file list. Fake checkpoints are a directory with `config.json` (see `_checkpoint`).
- Pipeline tests: export through `utils.export`. `export_command(...)` dispatches to genai-cli automatically for native
  models, and `export_with_genai_cli(...)` forces it. Use a tiny-random checkpoint
  (`optimum-intel-internal-testing/tiny-random-<model_type>`). Without one, read a local fixture path from an env var
  and `pytest.skip` when it is unset (as `VIDEO_GEN_MODEL_SOURCE_tiny_random_flashvsr` does).
- Sample tests: add the model to `tests/python_tests/samples/conftest.py` with its `convert_args`. Add a marker to
  `pytest.ini` if the model needs its own subset.
- wwb: `tools/who_what_benchmark/tests/conftest.py` already picks genai-cli for native models. Add a loader branch in
  `whowhatbench/model_loaders.py` only if the HF reference needs a special Auto class or kwargs.

Run `python -m pytest tests/python_tests/test_genai_cli.py -v` plus the new pipeline tests.

## Step 6: Docs

- `site/docs/guides/model-preparation/convert-to-openvino.mdx`: add a row to the genai-cli table (model type,
  architecture, "genai-cli only" or "native", transformers version), and an example command if the model needs extra
  flags.
- Supported-models table of the pipeline (`site/docs/supported-models/_components/.../models.ts`): set
  `genaiCliOnly: true` when optimum-cli cannot export the model.
- Then follow the **update-docs** skill for anything else.

## Checkpoint / report

- Exporter: `exporters/<model_type>/`, attributes (`TASKS`, `TRANSFORMERS_VERSION`, `EXTRA_REQUIREMENTS`, remote code).
- Shared changes to `base.py`, `common.py` or `main.py`, and why they are generic.
- IR contract: submodels with their inputs and outputs, states, companion files.
- Numerical results: IR vs PyTorch max abs diff, GenAI vs HF output (SDPA / PA, CPU / GPU), wwb similarity.
- Tests added and their pytest result, and docs updated.

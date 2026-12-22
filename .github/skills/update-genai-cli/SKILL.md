---
name: update-genai-cli
description: "Add or update a native genai-cli exporter (torch.export + OpenVINO, without optimum-intel). Use when: optimum-intel cannot export a model, a model must be converted by genai-cli, a new model type/task/transformers version is added to an existing exporter, or the exported IR layout must change for a GenAI pipeline."
argument-hint: "<model_id or local checkpoint> <task> [GenAI pipeline]  e.g. allenai/MolmoWeb-4B image-text-to-text VLMPipeline"
---

# Update genai-cli

`genai-cli export` takes the same options as `optimum-cli export openvino`. A model whose `model_type` has a registered
native exporter is converted by genai-cli itself, every other model goes to optimum-intel. This skill adds or changes
a native exporter whose output directory loads directly in a GenAI pipeline.

Reference implementation: `src/python/openvino_genai/_cli/exporters/molmo2/` (VLM, remote code, stateful language model).
Read [exporter-patterns.md](exporter-patterns.md) before writing export code and [tasks.md](tasks.md) to find the
pipeline and IR contract of a task. Build tiny models with the
[tiny-model-builder](../tiny-model-builder/SKILL.md) skill.

## Inputs

- **model**: Hub id or local checkpoint directory.
- **task**: the optimum task name (`text-generation-with-past`, `image-text-to-text`, ...).
- **pipeline**: the GenAI pipeline that consumes the IRs. Its C++ loader is the IR contract.
- Optional: `.model_analysis/<model_type>_analysis.md` from the `model-analysis` agent.

## Rules

- Use only native transformers or diffusers classes, or the model's upstream library pinned to a version the export was
  verified with (`fsmn_vad` imports FunASR 1.4.16). Ask before using remote code, and only when no native class exists.
  It then needs `REQUIRES_REMOTE_CODE = True`. If no library ships the code, write minimal modules in the exporter's
  `modeling.py`, and never import the reference code.
- Keep model-specific code inside `exporters/<model_type>/`. Change `base.py`, `common.py` or `main.py` only for a
  capability other exporters can reuse.
- Before adding code, look for an existing equivalent in `common.py`, molmo2, transformers and optimum-intel.
- Keep the private `openvino_genai._cli` package private: no public API.
- Experiments go in `.py` files under `.model_enabler/<model_type>/`.

## Step 1: Decide the scope

1. Read `config.json` (or `model_index.json` for diffusers repositories).
2. Check `get_native_exporter(model_type, None)`. If it returns an exporter, extend it and go to the matching step.
3. If it returns `None`, continue only if optimum-intel cannot export the model correctly or the user asked for a native
   export. Otherwise the fallback works: stop and say so. Also stop if no GenAI pipeline consumes the task (see
   [tasks.md](tasks.md)) and no approved pending change adds one, as #5182 does for `voice-activity-detection`.
4. Take the IR contract from the pipeline's C++ loader, or from an optimum-intel export of a similar model: file names,
   input and output names, shapes, states, and the config files next to the IRs.
5. Pin `TRANSFORMERS_VERSION` to a version the export was run and verified with, never to a placeholder. Set it to
   `None` when the export does not use transformers.

`get_native_exporter` returns `None` for any `--library` other than `transformers`, so such exports always go to
optimum-intel. Additional dependencies and checkpoint formats may need the following handling:

- Extra requirements in the uv overlay. `main.py` overlays only `transformers==<TRANSFORMERS_VERSION>`. A package the
  export imports at an exact version, and whose dependencies the environment already has, can instead be provided
  in-process by `uv_env.provide_packages`, as `fsmn_vad` does for `funasr==1.4.16`.
- Recognising diffusers repositories by the `_class_name` of `model_index.json` is not implemented yet. Other
  checkpoints without `config.json` are recognized by overriding `NativeExporter.recognizes`, as `fsmn_vad` does with
  `config.yaml`.

## Step 2: Add the exporter package

```
src/python/openvino_genai/_cli/exporters/<model_type>/
  __init__.py   # from openvino_genai._cli.exporters.<model_type>.export import XExporter
  export.py     # @register_exporter class + export code
  modeling.py   # optional: modules no library ships
```

The package is discovered automatically. Use the **absolute** import in `__init__.py`, as molmo2 does: a broken import
here breaks discovery of every exporter.

```python
@register_exporter
class XExporter(NativeExporter):
    MODEL_TYPE = "<model_type>"         # config.json model_type
    TASKS = ("<task>",)                 # the first one is used for --task auto
    TRANSFORMERS_VERSION = "<x.y.z>"
    REQUIRES_REMOTE_CODE = False

    @classmethod
    def validate_args(cls, args):       # optional: reject options this exporter cannot honour
        super().validate_args(args)

    def export(self) -> None: ...
```

## Step 3: Implement `export()`

Use the helpers of `exporters/common.py`, as molmo2 does:

1. `resolve_model_dir(args.model, args.cache_dir, _ALLOW_PATTERNS)`: download only what the export needs, and include
   `pytorch_model*.bin` when there are no safetensors.
2. Load in fp32 with `attn_implementation="sdpa"`, then `eval()`.
3. Per submodel: wrap it in an `nn.Module` whose `forward` takes exactly the pipeline inputs, then `torch_export` ->
   `convert_exported_program` -> `make_stateful` for a decoder -> `save_submodel`. Free it before the next one.
4. The main model gets `weight_compression_config_from_args(args)`, the others `INT8_SYM_CONFIG` when that is not `None`.
   Compress the main model from a saved fp32 IR (`resolve_compression` and a temporary directory, as in molmo2).
5. `copy_model_files`, and `convert_tokenizer` unless `--disable-convert-tokenizer` is set. Diffusers-style exports also
   need a `model_index.json` and a `config.json` per submodel directory.

## Step 4: Verify numerically

Validate a tiny model first, then the real one. Compare the **same artifact** you will ship: a score from another export
proves nothing.

1. Every IR against PyTorch on CPU in f32 (`INFERENCE_PRECISION_HINT=f32`, `KV_CACHE_PRECISION=f32`): prefill, several
   decode steps, batch > 1, inputs longer than the window.
2. The GenAI pipeline against HF: stateful (SDPA) and, for LLM/VLM, continuous batching (PagedAttention).
3. On GPU, a long input in f16 against CPU f32. Audit fusions with `compiled.get_runtime_model()`.
4. Accuracy with **model-checker**, see below.

### model-checker on a native export

Run **model-checker** in an environment with the exporter's `TRANSFORMERS_VERSION`: the HF reference runs with the
installed transformers, and the script warns when they differ. Its default exporter is genai-cli, so it checks the IR
your exporter produces. For a model with a native exporter it skips `llm_bench_optimum` and `wwb_optimum_target_eval`,
because optimum-intel cannot load those IRs.

- Use a fresh work directory, so no IR of an earlier optimum-cli export is mixed in:
  `.model_enabler/<model_type>/model_checker_genai_cli`.
- A local directory without OpenVINO IRs is a checkpoint: the script exports it and uses it as the HF reference. An IR
  directory needs `--hf-model <checkpoint>` for the ground truth. Pass a path shaped like `org/model` as `./org/model`.
- Add `--trust-remote-code` only for an exporter with `REQUIRES_REMOTE_CODE = True`, and only once the user agreed.
- Tasks the script does not support: see [tasks.md](tasks.md). Compare with the reference pipeline per submodel and
  end to end.

## Step 5: Tests

No test may depend on an environment variable CI never sets. Use a tiny-random Hub model, or link a follow-up ticket.
A numerical-reference test may use a small official checkpoint pinned to a revision, as `fsmn_vad` does.

genai-cli tests are in `tests/python_tests/genai_cli/`. A registered exporter must be added to their tables, or they fail:

| File | Content |
| ---- | ------- |
| `test_genai_cli.py` | CLI unit tests without downloads: `get_native_exporter`, class attributes, `validate_args` rejections, `_ALLOW_PATTERNS` |
| `test_export.py` | IRs, tokenizer, fp16, generation config, variant; `TASK_STATEFUL_SUBMODEL` |
| `test_inference.py` | output vs transformers for PagedAttention and SDPA, `references/<task>.py` in a subprocess; `REFERENCES` |
| `test_quantization.py` | weight formats, node counts, rt_info; `TASK_COMPRESSED_SUBMODEL`, `INT8_SYM_SUBMODELS_WEIGHT_NODES` |
| `test_transformations.py` | `EXPECTED_TRANSFORMATIONS` per conversion and compilation |
| `test_cb_compatible.py` | SDPA to PagedAttention, `CB_COMPATIBLE_SUBMODELS` |
| `test_fsmn_vad.py` | VAD export and compression; FSMN validation and reference tests |
| `utils.py` | Checkpoint registry and task-based test selections |

For tasks that do not generate text, reuse the shared checkpoint and export helpers where applicable.
Keep task-specific inference and reference checks in dedicated tests, as in `test_fsmn_vad.py`.

Other tests:

- Pipeline tests export with `utils.export.export_command` or `export_with_genai_cli`.
- Sample tests: `tests/python_tests/samples/conftest.py`. wwb tests: `tools/who_what_benchmark/tests/conftest.py`.
- VLMs: extend `test_vlm_pipeline.py`, no `test_vlm_<model>.py`, and no per-model fields in the shared configs.

## Step 6: Docs

Add a row to the genai-cli table of `site/docs/guides/model-preparation/convert-to-openvino.mdx`, and follow the
**update-docs** skill. In the VLM models table set `genaiCliOnly: true` when optimum-cli cannot export the model.

## Report

- Exporter path and class attributes; shared changes to `base.py`, `common.py` or `main.py` and why.
- IR contract: submodels with inputs, outputs and states, and the companion files.
- Numerical results: IR vs PyTorch max abs diff, GenAI vs HF (SDPA / PagedAttention, CPU / GPU), wwb similarity.
- Tests with their pytest result, docs, and what was not verified.

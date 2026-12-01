# genai-cli Exporter Patterns and Pitfalls

Patterns the native exporters rely on. Each one fixed a real issue in molmo2 or flashvsr. The OpenVINO transformations
mentioned live in `openvino/src/common/transformations/` and in the plugins.

## torch.export

- Use `common.torch_export`. It runs non-strict export and picks the right API for the torch version.
  `convert_exported_program` lowers with an empty decomposition table, so `scaled_dot_product_attention` stays intact
  for the OpenVINO fusions.
- **Example sizes ≥ 2 for every dynamic dim**, derived dims included (`2 * frames`, `T - 1`). A size-1 example is
  specialised to a constant.
- Avoid slices whose size depends on a symbol, such as `x[:-1]` or `cache[:, :, -keep:]`: they add guards or fail. Use
  `cat([mem, x])[:T]` instead, or return the full tensor and add the `Slice` to the converted `ov.Model`.
- Mark every dim the pipeline varies as `Dim.DYNAMIC`: batch, sequence, past length, number of crops/frames, and
  pooling windows that differ between images and video.
- Keep head counts and head dims as literals in `view`/`reshape`. A `-1` there leaves the head dim dynamic in the IR,
  and then the GPU plugin neither fuses RoPE nor computes GQA attention correctly, and SDPA→PagedAttention fails.

## Rewrite blocks into the canonical HF form

When the checkpoint's modeling code differs from the standard transformers layout, patch the modules before export (see
`_patch_text_model_for_export` in molmo2). Keep the math identical:

- Split fused QKV and gate/up projections into separate `nn.Linear` layers. Use weight views, so no copy is made.
- Write plain RMSNorm: cast to f32, `x * rsqrt(mean(x²) + eps)`, cast back, then multiply by the weight. Remove
  autocast regions.
- Write rotate-half RoPE and call `F.scaled_dot_product_attention` directly, with `repeat_kv` for GQA.
- Compute RoPE cos/sin in the HF MatMul form: `inv_freq_expanded @ position_ids_expanded.float()`. Only that form keeps
  the angles in f32 on GPU. A broadcast multiply of positions by frequencies is computed in f16 there, and is wrong past
  a few hundred tokens. Precompute frequency tables in Python, so that `theta ** x` never appears in the graph.

## Stateful models and PagedAttention

- KV-cache decoders: name the inputs `past_key_values.<i>.key/value` and the outputs `present.<i>.key/value`, then call
  `make_stateful`. GenAI always feeds `beam_idx`.
- Build masks and positions inside the model from `attention_mask`, `past_len = past_key.shape[-2]` and
  `arange(past_len, past_len + seq_len)`. These are the forms SDPAToPagedAttention recognises. Give each RoPE table
  its own `arange`.
- Special attention, such as bidirectional attention between image tokens, also goes into the in-model mask. Check
  that PagedAttention reproduces it, or document where it does not (molmo2 PA: contiguous image spans only).
- Other states (conv memories, streaming caches): call `apply_make_stateful_transformation`, then set each `ReadValue`
  initialiser to a zero `Broadcast` whose shape comes from the model inputs (see flashvsr `_make_stateful`). The
  pipeline resets the states per request or video.

## Custom operations

- Wrap the region in `torch.library.custom_op("ns::name")` with a reference implementation. It reaches FX as
  `ns.name.default`.
- Convert it with `ConversionExtension("ns.name.default", fn)` passed to `ov.convert_model(..., extension=[...])`. In
  `fn`, `context.get_input(i)` returns a tensor or SymInt as an OpenVINO output, and
  `context.get_values_from_const_input(i, None, int)` returns an int constant. Emit opset ops there, for example
  opset17 `SparseAttentionIndexer` + `SparseAttention` in flashvsr.
- Use this when the PyTorch form cannot be traced efficiently, or when a dedicated OpenVINO op exists.

## Weights and memory

- Load in fp32. A bf16 checkpoint exported with `--weight-format fp16` is lossy. Compare against fp32 first.
- Convert, compress and save one submodel at a time. `del` the exported program and the torch modules, then
  `gc.collect()`.
- Compress the main model from a saved fp32 IR read back with `ov.Core().read_model`, so the weights are memory-mapped.
- Defaults follow optimum-cli. Without `--weight-format`, submodels over 1B weights get int8_asym. Data-aware options
  (`--dataset`, `--quant-mode`), `--disable-stateful` and `--model-kwargs` are rejected by `NativeExporter.validate_args`.

## Debugging divergences

| Symptom                                        | Look at first                                                           |
| ---------------------------------------------- | ----------------------------------------------------------------------- |
| Prefill matches, decode diverges               | Mask/position built from the wrong length; shared dim symbols; state init |
| CPU matches, GPU noisy                         | f64 ops or f16 RoPE angles in the IR; constants overflowing f16          |
| Long context wrong on GPU only                 | RoPE not in MatMul form; positions not converted from int                |
| SDPA matches, PA drifts                        | Positions/mask not in the recognised forms; shared `arange` across tables |
| Text slightly differs only with images         | Preprocessing (resize mode, crop rounding) rather than the graph         |
| Export fails with guards                       | Size-1 examples, symbolic slices, data-dependent Python control flow     |

Bisect order: PyTorch reference → `ov.convert_model` of the exported program → saved stateless IR (fed by name) →
stateful IR → GenAI pipeline. Within a model, compare named intermediate outputs layer by layer to find the first
divergence.

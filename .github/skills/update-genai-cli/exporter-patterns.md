# genai-cli Exporter Patterns

Patterns for native exporters. Most come from molmo2 (`exporters/molmo2/export.py`) or from knowledge carried over from
optimum-intel exports. OpenVINO transformations are in `openvino/src/common/transformations`.

## torch.export

- Use `common.torch_export` and `common.convert_exported_program`. The latter lowers with an empty decomposition table,
  so `scaled_dot_product_attention` stays one operation, and it has no argument for extensions: with a custom
  operation call `ov.convert_model(ep, extension=[...])` directly and set the port names yourself.
- Example sizes of every dynamic dim must be at least 2, derived dims included. A size-1 example is specialised.
- Avoid slices whose size depends on a symbol, such as `x[:-1]`: they add guards. Use `cat([mem, x])[:T]`, or add the
  `Slice` to the converted `ov.Model`.
- Keep every dimension the consumer varies dynamic: batch, sequence, past length, crops or frames. Use `Dim.DYNAMIC`
  or a named `Dim` with the constraints tracing requires. Check the saved IR shapes for unintended restrictions.
- Head counts, head dims and state sizes are literals, never `-1`. A dynamic head dim breaks RoPE and SDPA fusion and
  SDPAToPagedAttention, and it breaks GenAI cache detection (below).

## Canonical forms

These are the forms OpenVINO fuses. Keep the math identical. When an export fails, patch the exact class the traceback
names, not a similar one.

- **QKV and gate/up** projections are separate `nn.Linear` layers. Use row views of the fused weight (no copy).
- **RMSNorm**: f32, `x * rsqrt(mean(x**2) + eps)`, cast back. No autocast regions.
- **RoPE**: precompute the tables as constants. The angles of an in-graph RoPE use the HF form
  `inv_freq_expanded @ position_ids_expanded.float()`, which keeps f32 on GPU. Never leave `theta ** x` or f64
  operations in the graph. `longrope` needs a traceable rope switch.
- **SDPA**: call `F.scaled_dot_product_attention` directly, with `repeat_kv` for GQA. Mask fill values: use
  `torch.finfo(torch.float16).min`.
- **MoE**: a loop `for expert: if mask.any()` fails with `GuardOnDataDependentSymNode`. Vectorize it: experts stored
  `[experts, out, in]`, gate and up as separate parameters, `x.repeat(E, 1).view(E, -1, h)`,
  `bmm(x, weight.transpose(1, 2))`, dense routing via `scatter`, `* routing`, `.sum(0)`. Only this form fused to
  GatherMatmul on CPU. `unsqueeze(0).expand(E, -1, -1)` and `[experts, in, out]` weights gave the same numbers without
  fusing. Check that `ConvertTiledMoeBlockToGatherMatmuls` and `RoPEFusion` fired by looking at the compiled model.

## Streaming encoder caches

- When the runtime expects per-recording state, call `apply_make_stateful_transformation`
  with the cache input-output pairs before `save_submodel`, as in FSMN-VAD.
  The decoder-specific `make_stateful` helper adds `beam_idx`.

## Stateful models

- Name the cache inputs `past_key_values.<i>.key/value` and outputs `present.<i>.key/value`, then call `make_stateful`.
  It pairs them by order, expects `inputs_embeds` to be the first input when there is no `input_ids`, and takes a
  `batch_dim` for caches with the batch on another axis (chatglm: axis 1).
- `utils.cpp:get_cache_types` classifies a state by its `ReadValue` init shape:

  | Init shape | State |
  | ---------- | ----- |
  | rank 4, one dynamic dim (batch), one zero dim (sequence) | KV cache |
  | rank 3, one dynamic dim | conv state |
  | rank 4, one dynamic dim, no zero dim | SSM state |

  So heads, head dim and state sizes must be static, and `make_stateful` sets exactly such initialisers.
- Cross-attention KV of encoder-decoders is not an input: it becomes a state computed from `encoder_hidden_states`
  (optimum-intel does that; `make_stateful` does not).
- Build masks and positions inside the model from `attention_mask` and `past_len + arange(seq_len)`: those are the forms
  SDPAToPagedAttention recognises. Give each RoPE table its own `arange`.
- Special attention (bidirectional image tokens) also goes into the in-model mask. Check that PagedAttention reproduces
  it, or document where it does not.
- For other states call `apply_make_stateful_transformation`, and set each `ReadValue` initialiser to a zero `Broadcast`
  whose shape comes from the model inputs. The pipeline resets states per request.

## Compression

- `--weight-format int4` without other options uses group size 128 with the `ignore` fallback: nodes whose size is not
  divisible stay uncompressed. Tiny models need a smaller `--group-size`.
- If int8/int4 fails, run an NNCF smoke test on a trivial MatMul before blaming the model.
- A bf16 checkpoint exported with `--weight-format fp16` is lossy. Compare with fp32 first.

## Diffusers and audio

- `num_frames = k * temporal_compression + 1`. Other sizes are silently floored, so check the sizes of the reference.
- Use a fresh `torch.Generator` per call, and compare defaults that add guidance passes between versions.
- Validate audio outputs as well as images: length, sample rate and amplitude.
- Zero-init and dead branches must run in a test: more layers than a layer-type pattern period, sparse budgets below the
  prompt length, MoE offsets, more than one latent frame, block indices used by guidance inside the model.

## Custom operations

Wrap the region in `torch.library.custom_op("ns::name")`, convert it with `ConversionExtension("ns.name.default", fn)`,
and emit opset ops in `fn`. `context.get_input(i)` is an OpenVINO output, and
`context.get_values_from_const_input(i, None, int)` an int constant.

## Debugging divergences

| Symptom | Look at first |
| ------- | ------------- |
| Prefill matches, decode diverges | mask or position from the wrong length; state init |
| CPU matches, GPU noisy | f64 ops, f16 RoPE angles, constants overflowing f16 |
| Long context wrong on GPU only | RoPE not in the MatMul form; positions not converted from int |
| SDPA matches, PagedAttention drifts | positions or mask not in a recognised form; shared `arange` across tables |
| Text differs only with images | preprocessing (resize, crop); use sizes the processor does not resize |
| Export fails with guards | size-1 examples, symbolic slices, data-dependent control flow |

Bisect order: PyTorch -> `ov.convert_model` of the exported program -> stateless IR -> stateful IR -> GenAI pipeline,
comparing named intermediate outputs to find the first divergence.

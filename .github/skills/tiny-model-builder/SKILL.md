---
name: tiny-model-builder
description: "Build a tiny random model of a Hugging Face architecture for export and inference tests. Use when: no tiny-random checkpoint exists for a model, a native exporter or a GenAI pipeline must be compared with PyTorch without downloading real weights, or an existing tiny model gives meaningless output."
argument-hint: "<model_id or config> <task>  e.g. Qwen/Qwen3-0.6B text-generation-with-past"
---

# Tiny Model Builder

A tiny model is only useful if its output depends on the input. With the default initialization, every tiny generative
model tested had problems: logits that are almost uniform, or the same token repeated whatever the input is. Comparing
two runtimes on such a model proves nothing.

[scripts/tiny_model.py](scripts/tiny_model.py) has the helpers, [tasks.md](tasks.md) the inputs per task.

## Rules

- Use the native transformers or diffusers classes. Never run remote code without asking.
- First look for an existing fixture: `optimum-intel-internal-testing/tiny-random-*` on the Hub, or a model id that the
  tests already use.
- Never upload anything to the Hub. Save the directory locally and hand its path to the user.
- Create experiments in `.py` files under `.model_enabler/<model_type>/`.

## Step 1: Shrink the config

Load the config of the real model with `AutoConfig` and reduce it. Keep the architecture features that the export has to
handle:

- Every field that changes the graph stays: attention and norm type, tied embeddings, MoE, sliding window, RoPE type.
- Make sizes distinct (heads, KV heads, head dim, hidden, intermediate), so a transposed or swapped dim is noticed.
- More layers than the period of the layer-type pattern. Sparse or top-k budgets below the prompt length.
- `hidden_size` divisible by the number of heads. Use the real tokenizer, with `vocab_size` covering it.
- 64 MB at most: `check_budget(model)`.
- For int4 tests pick sizes divisible by the group size, or export with a smaller `--group-size`. The int4 preset skips
  nodes whose size is not divisible.

Instantiate with `AutoModelFor...from_config(config)` in fp32, or the pipeline's submodel classes for diffusers.

## Step 2: Make it healthy

```python
import sys
sys.path.insert(0, ".github/skills/tiny-model-builder/scripts")
from tiny_model import check_budget, generation_problems, make_healthy, output_problems

model, arguments = make_healthy(
    lambda: AutoModelForCausalLM.from_config(config),
    lambda m: generation_problems(m, inputs),   # at least two different inputs
)
check_budget(model)
```

`make_healthy` tries scales and seeds until there are no problems, and raises otherwise: change the dimensions then.

- Generative models: `generation_problems(model, inputs)` checks finite logits, logit spread, the top-2 margin,
  repetition, and that different inputs give different tokens.
- Other models: `output_problems(outputs)` checks finite, non-constant outputs that differ per input. Pass
  `lambda m: output_problems([m(**x).logits for x in inputs])` or the images, frames or waveforms of a pipeline.
  Use inputs of equal shape: only outputs of equal shape are compared with each other.
- `reinit_` replaces **parameters** only, not buffers. Weight-norm vocoders need their own scales, so check their output.
- Compare with a reference run, with sizes the processor does not resize. A 112x112 image made a VLM differ from HF
  because of the resize, while 256x256 matched.

## Step 3: Check that every branch runs

Zero-initialized or dead branches pass silently, so exercise the special parts: more than one latent frame, MoE offsets,
block indices that guidance uses inside the model, gates and adapters. Ablate a branch and check the output changes.

## Step 4: Save and report

`save_pretrained` the model, processor and tokenizer in one directory, and for diffusers keep the `model_index.json`
layout. Then export it with genai-cli or optimum-cli, and compare GenAI with HF.

Report: the directory path, the config changes, the `make_healthy` arguments and seed, the checks that passed, and the
checks that were not run.

# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Helpers of the tiny-model-builder skill: random weights that keep a tiny model's outputs meaningful, and checks of it.

With the default initialization, tiny models give near-uniform logits or repeat one token whatever the input is, so
comparing two runtimes on them proves nothing.
"""

import itertools
import math
from collections.abc import Callable, Iterable

import torch

# Scales tried by make_healthy(). Tied embeddings, post-norms and encoder-decoders need values other than the first.
SCALES = [
    {"norm": norm, "gain": gain, "emb": emb, "head": head}
    for norm, gain, emb, head in itertools.product((1.0, 3.0), (1.0, 2.0, 4.0), (1.0, 0.3), (4.0, 1.0, 16.0))
]


@torch.no_grad()
def reinit_(
    model: torch.nn.Module, norm: float = 1.0, gain: float = 1.0, emb: float = 1.0, head: float = 4.0, seed: int = 0
) -> torch.nn.Module:
    """Replaces all parameters with random ones. Matrices and convolutions get std scale / sqrt(fan_in), where the scale
    is ``head`` for output embeddings, ``emb`` for input embeddings and ``gain`` for the rest; norm gains get ``norm``."""
    generator = torch.Generator().manual_seed(seed)
    output_embeddings = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    head_weight = getattr(output_embeddings, "weight", None)
    for module in model.modules():
        is_conv = isinstance(module, torch.nn.modules.conv._ConvNd)
        for name, param in module.named_parameters(recurse=False):
            noise = torch.randn(param.shape, generator=generator).to(param.dtype)
            if param.ndim >= 2:
                # The last dimension also is the fan-in of stacked expert weights [experts, out, in].
                fan_in = param[0].numel() if is_conv else param.shape[-1]
                scale = head if param is head_weight else emb if isinstance(module, torch.nn.Embedding) else gain
                param.copy_(noise * scale / math.sqrt(fan_in))
            elif name == "weight":
                param.copy_(norm * (1 + 0.1 * noise))
            else:
                param.copy_(0.1 * noise)
    return model


@torch.no_grad()
def generation_problems(model, inputs: list[dict], new_tokens: int = 16) -> list[str]:
    """Problems of the greedy generation for at least two different inputs, empty for a healthy model."""
    problems, sequences = [], []
    for i, kwargs in enumerate(inputs):
        result = model.generate(
            **kwargs,
            max_new_tokens=new_tokens,
            min_new_tokens=new_tokens,
            do_sample=False,
            num_beams=1,
            output_logits=True,
            return_dict_in_generate=True,
        )
        logits = torch.stack([step[0] for step in result.logits]).float()
        tokens = result.sequences[0, -new_tokens:].tolist()
        sequences.append(tokens)
        if not torch.isfinite(logits).all():
            problems.append(f"input {i}: NaN or Inf logits")
            continue
        top2 = logits.topk(2).values
        margin = (top2[:, 0] - top2[:, 1]).median().item()
        longest_repeat = max(len(list(group)) for _, group in itertools.groupby(tokens))
        if logits.std() < 0.5:
            problems.append(f"input {i}: near-uniform logits, std {logits.std():.3f}")
        if margin < 0.1:
            problems.append(f"input {i}: top-2 margin {margin:.3f} is in the range of rounding noise")
        if len(set(tokens)) < new_tokens // 2 or longest_repeat > 4:
            problems.append(f"input {i}: repetitive output {tokens}")
    for i, j in itertools.combinations(range(len(sequences)), 2):
        if sequences[i] == sequences[j]:
            problems.append(f"inputs {i} and {j}: the same output, the input is ignored")
    return problems


def output_problems(outputs: Iterable[torch.Tensor]) -> list[str]:
    """Problems of non-generative outputs (logits, embeddings, images, frames, waveforms) for different inputs."""
    outputs = [torch.as_tensor(output).float() for output in outputs]
    problems = []
    for i, output in enumerate(outputs):
        if output.numel() == 0 or not torch.isfinite(output).all():
            problems.append(f"output {i}: empty, NaN or Inf")
        elif output.std() < 1e-3:
            problems.append(f"output {i}: constant, std {output.std():.1e}")
    for i, j in itertools.combinations(range(len(outputs)), 2):
        if outputs[i].shape == outputs[j].shape:
            difference = (outputs[i] - outputs[j]).abs().mean()
            if difference < 0.05 * outputs[i].std():
                problems.append(f"outputs {i} and {j}: almost equal, the input is ignored")
    return problems


def make_healthy(
    build: Callable[[], torch.nn.Module],
    problems: Callable[[torch.nn.Module], list[str]],
    seeds: Iterable[int] = range(3),
) -> tuple[torch.nn.Module, dict]:
    """The first model of ``build()`` without problems over SCALES and seeds, and its reinit_() arguments."""
    found = []
    for scales, seed in itertools.product(SCALES, seeds):
        arguments = {**scales, "seed": seed}
        model = reinit_(build().eval(), **arguments)
        found = problems(model)
        if not found:
            return model, arguments
    raise RuntimeError(f"No healthy initialization, change the dimensions. Last problems: {found}")


def check_budget(model: torch.nn.Module, max_mb: float = 64.0) -> None:
    size = sum(param.numel() * param.element_size() for param in model.parameters()) / 2**20
    if size > max_mb:
        raise RuntimeError(f"The model takes {size:.1f} MB, more than {max_mb} MB: reduce it further")

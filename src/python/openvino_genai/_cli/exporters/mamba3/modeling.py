# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Pure PyTorch implementation of Mamba-3 SISO language models (``mamba_ssm`` checkpoints, e.g.
state-spaces/mamba3-siso-1.5b) that torch.export can capture.

The reference implementation (``mamba_ssm.modules.mamba3.Mamba3``) runs Triton / CuTe kernels that only exist on
CUDA. This module computes the same function with plain tensor operations, following the reference implementations
of the ``mamba_ssm`` tests (``mamba3_siso_fwd_ref`` / ``mamba3_siso_step_ref`` in tests/ops/triton/test_mamba3_siso.py):

* The scan uses the chunked (SSD) form: a masked quadratic form inside chunks of ``chunk_size`` tokens and a
  segment-sum recurrence between chunks. It has no Python loop and no data-dependent control flow, so one graph with a
  dynamic sequence length serves both the prompt (prefill) and the generation steps (one token).
* Every layer carries four recurrent states, laid out as in ``Mamba3.allocate_inference_cache`` (the K state of SISO
  models without its rank-1 MIMO axis):

  - ``angle`` [batch, nheads, num_rope_angles]: accumulated data-dependent rotary angles (mod 2*pi).
  - ``ssm`` [batch, nheads, headdim, d_state]: the SSM state.
  - ``k`` [batch, nheads, d_state]: rotated B of the last token (the trapezoidal rule needs the previous token).
  - ``v`` [batch, nheads, headdim]: x of the last token.

  The state after a call equals the state of the reference step-by-step recurrence, so prefill and token-by-token
  generation can be mixed freely.
* Tokens with ``attention_mask == 0`` (left padding of batched prompts) are skipped: their step size is zero, so they
  neither decay nor update the state.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

STATE_NAMES = ("angle", "ssm", "k", "v")


@dataclass(frozen=True)
class Mamba3Config:
    d_model: int
    d_intermediate: int
    n_layer: int
    vocab_size: int
    d_state: int = 128
    expand: int = 2
    headdim: int = 64
    ngroups: int = 1
    rope_fraction: float = 0.5
    A_floor: float = 1e-4
    chunk_size: int = 64
    tie_embeddings: bool = True
    residual_in_fp32: bool = True
    norm_epsilon: float = 1e-5

    @property
    def d_inner(self) -> int:
        return self.expand * self.d_model

    @property
    def nheads(self) -> int:
        return self.d_inner // self.headdim

    @property
    def num_rope_angles(self) -> int:
        # Mamba3.__init__: rotate the first rope_fraction of d_state, an even number of channels.
        split_tensor_size = int(self.d_state * self.rope_fraction)
        split_tensor_size -= split_tensor_size % 2
        return split_tensor_size // 2

    @classmethod
    def from_dict(cls, config: dict) -> "Mamba3Config":
        """Reads the config.json of a ``mamba_ssm`` checkpoint (``MambaConfig``), rejecting variants not implemented."""
        ssm_cfg = dict(config.get("ssm_cfg") or {})
        unsupported = []
        if ssm_cfg.get("layer") != "Mamba3":
            unsupported.append(f"ssm_cfg.layer={ssm_cfg.get('layer')!r} (only Mamba3)")
        if ssm_cfg.get("is_mimo", False):
            unsupported.append("ssm_cfg.is_mimo=true (only SISO)")
        if ssm_cfg.get("is_outproj_norm", False):
            unsupported.append("ssm_cfg.is_outproj_norm=true")
        if config.get("attn_layer_idx"):
            unsupported.append("attention layers (attn_layer_idx)")
        if not config.get("rms_norm", True):
            unsupported.append("rms_norm=false (LayerNorm blocks)")
        if ssm_cfg.get("rope_fraction", 0.5) not in (0.5, 1.0):
            unsupported.append(f"ssm_cfg.rope_fraction={ssm_cfg['rope_fraction']}")
        if unsupported:
            raise ValueError(f"Unsupported Mamba-3 configuration: {', '.join(unsupported)}")

        vocab_size = config["vocab_size"]
        pad_multiple = config.get("pad_vocab_size_multiple", 1)
        if vocab_size % pad_multiple:
            vocab_size += pad_multiple - vocab_size % pad_multiple  # MambaLMHeadModel.__init__
        mamba3_config = cls(
            d_model=config["d_model"],
            d_intermediate=config.get("d_intermediate", 0),
            n_layer=config["n_layer"],
            vocab_size=vocab_size,
            d_state=ssm_cfg.get("d_state", 128),
            expand=ssm_cfg.get("expand", 2),
            headdim=ssm_cfg.get("headdim", 64),
            ngroups=ssm_cfg.get("ngroups", 1),
            rope_fraction=ssm_cfg.get("rope_fraction", 0.5),
            A_floor=ssm_cfg.get("A_floor", 1e-4),
            chunk_size=ssm_cfg.get("chunk_size", 64),
            tie_embeddings=config.get("tie_embeddings", True),
            residual_in_fp32=config.get("residual_in_fp32", True),
            norm_epsilon=config.get("norm_epsilon", 1e-5),
        )
        if mamba3_config.d_inner % mamba3_config.headdim or mamba3_config.nheads % mamba3_config.ngroups:
            raise ValueError("Mamba-3 needs d_inner divisible by headdim and nheads divisible by ngroups")
        return mamba3_config

    def state_shapes(self, batch: int) -> dict[str, tuple[int, ...]]:
        return {
            "angle": (batch, self.nheads, self.num_rope_angles),
            "ssm": (batch, self.nheads, self.headdim, self.d_state),
            "k": (batch, self.nheads, self.d_state),
            "v": (batch, self.nheads, self.headdim),
        }


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight.float()


def _segsum(x: torch.Tensor) -> torch.Tensor:
    """``out[..., t, s] = sum(x[..., s + 1 : t + 1])`` for ``s <= t`` and ``-inf`` above the diagonal."""
    length = x.shape[-1]
    x = x[..., None].expand(*x.shape, length)
    strictly_lower = torch.tril(torch.ones(length, length, dtype=torch.bool, device=x.device), diagonal=-1)
    x_segsum = torch.cumsum(x.masked_fill(~strictly_lower, 0), dim=-2)
    lower = torch.tril(torch.ones(length, length, dtype=torch.bool, device=x.device), diagonal=0)
    return x_segsum.masked_fill(~lower, -torch.inf)


def _rotary_pairwise(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotates the interleaved pairs (x0, x1), (x2, x3), ... of the first ``2 * cos.shape[-1]`` channels."""
    rotary_dim = 2 * cos.shape[-1]
    x_rot, x_pass = x[..., :rotary_dim], x[..., rotary_dim:]
    x_rot = x_rot.unflatten(-1, (rotary_dim // 2, 2))
    x0, x1 = x_rot[..., 0], x_rot[..., 1]
    rotated = torch.stack([x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=-1).flatten(-2)
    return torch.cat([rotated, x_pass], dim=-1)


class Mamba3Mixer(nn.Module):
    """``mamba_ssm.modules.mamba3.Mamba3`` (SISO, without the output projection norm)."""

    def __init__(self, config: Mamba3Config):
        super().__init__()
        self.config = config
        c = config
        d_bc = c.d_state * c.ngroups
        self.split_sizes = [c.d_inner, c.d_inner, d_bc, d_bc, c.nheads, c.nheads, c.nheads, c.num_rope_angles]
        self.in_proj = nn.Linear(c.d_model, sum(self.split_sizes), bias=False)
        self.dt_bias = nn.Parameter(torch.zeros(c.nheads))
        self.B_bias = nn.Parameter(torch.zeros(c.nheads, 1, c.d_state))
        self.C_bias = nn.Parameter(torch.zeros(c.nheads, 1, c.d_state))
        self.B_norm = RMSNorm(c.d_state, eps=1e-5)
        self.C_norm = RMSNorm(c.d_state, eps=1e-5)
        self.D = nn.Parameter(torch.ones(c.nheads))
        self.out_proj = nn.Linear(c.d_inner, c.d_model, bias=False)

    def forward(
        self,
        u: torch.Tensor,
        mask: torch.Tensor,
        angle_state: torch.Tensor,
        ssm_state: torch.Tensor,
        k_state: torch.Tensor,
        v_state: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """u: [batch, seq, d_model], mask: [batch, seq] (1.0 for tokens, 0.0 for padding)."""
        c = self.config
        batch, seq_len, _ = u.shape
        nheads, headdim, d_state, chunk = c.nheads, c.headdim, c.d_state, c.chunk_size

        z, x, B, C, dd_dt, dd_A, trap, angles = torch.split(self.in_proj(u).float(), self.split_sizes, dim=-1)
        z = z.unflatten(-1, (nheads, headdim))
        x = x.unflatten(-1, (nheads, headdim)) * mask[..., None, None]
        B = self.B_norm(B.unflatten(-1, (c.ngroups, d_state)))
        C = self.C_norm(C.unflatten(-1, (c.ngroups, d_state)))
        if c.ngroups != nheads:
            B = B.repeat_interleave(nheads // c.ngroups, dim=2)
            C = C.repeat_interleave(nheads // c.ngroups, dim=2)

        # Discretization. Padded tokens get dt = 0: no decay and no input (exp(0) = 1, gamma = 0).
        A = -(dd_A.clamp_min(0) + torch.reciprocal(1 - dd_A.clamp_max(0)))  # -heavy_tail_activation(dd_A)
        A = A.clamp_max(-c.A_floor)
        dt = F.softplus(dd_dt + self.dt_bias.float()) * mask[..., None]  # [b, l, h]
        adt = A * dt
        trap = torch.sigmoid(trap)

        # Data-dependent rotary angles, accumulated over the sequence from the incoming angle state.
        angle_steps = torch.tanh(angles)[:, :, None, :] * math.pi * dt[..., None]  # [b, l, h, s]
        cum_angles = torch.cumsum(angle_steps, dim=1) + angle_state[:, None]
        cum_angles = cum_angles - 2 * math.pi * torch.floor(cum_angles / (2 * math.pi))
        new_angle_state = cum_angles[:, -1]

        q = C + self.C_bias.float().squeeze(1)  # [b, l, h, n]
        k = B + self.B_bias.float().squeeze(1)
        # The rotation preserves the dot product of q and k at the same position.
        qk_dot = (q * k).sum(-1)  # [b, l, h]
        cos, sin = torch.cos(cum_angles), torch.sin(cum_angles)
        q = _rotary_pairwise(q, cos, sin)
        k = _rotary_pairwise(k, cos, sin)
        new_k_state, new_v_state = k[:, -1], x[:, -1]

        # Trapezoidal rule: token s enters the state with weight gamma_s = dt_s * trap_s at step s and with
        # dt_{s+1} * (1 - trap_{s+1}) at step s + 1, both folded into one key scale (the second term is removed again
        # on the diagonal, where it does not apply yet).
        gamma = dt * trap
        next_gamma = F.pad(dt[:, 1:] * (1 - trap[:, 1:]), (0, 0, 0, 1))  # the next token of the last one is unknown
        k_scaled = k * (gamma + next_gamma)[..., None]
        # The previous call's last token enters the state with the first token's (1 - trap) * dt weight.
        first_beta = dt[:, 0] * (1 - trap[:, 0])  # [b, h]
        initial_state = ssm_state + first_beta[..., None, None] * v_state[..., :, None] * k_state[..., None, :]

        # Chunked scan, as batched matrix products over [batch, heads, chunks, ...] (no einsum: plugins run MatMul
        # efficiently, while einsum lowerings may materialize broadcast products). The sequence is padded to a multiple
        # of the chunk size with no-op tokens (adt = 0, k = 0, v = 0). The result does not depend on the chunk size, so
        # short inputs (one token per generation step) use a single chunk of their own length instead of padding.
        chunk = torch.sym_min(seq_len, chunk)
        pad = (chunk - seq_len % chunk) % chunk
        num_chunks = (seq_len + pad) // chunk

        def chunked(t: torch.Tensor) -> torch.Tensor:  # [b, l, h, ...] -> [b, h, c, chunk, ...]
            t = F.pad(t, (0, 0) * (t.dim() - 2) + (0, pad))
            t = t.reshape(batch, num_chunks, chunk, *t.shape[2:])
            return t.permute(0, 3, 1, 2, *range(4, t.dim()))

        q_c, k_c, x_c = chunked(q), chunked(k_scaled), chunked(x)  # [b, h, c, chunk, n | n | p]
        adt_c = chunked(adt)  # [b, h, c, chunk]
        adt_cumsum = torch.cumsum(adt_c, dim=-1)

        # 1. Outputs from tokens of the same chunk (masked quadratic form).
        decay = torch.exp(_segsum(adt_c))  # [b, h, c, chunk(t), chunk(s)]
        y = ((q_c @ k_c.transpose(-1, -2)) * decay) @ x_c  # [b, h, c, chunk, p]

        # 2. State contribution of every chunk at its end.
        decay_to_end = torch.exp(adt_cumsum[..., -1:] - adt_cumsum)  # [b, h, c, chunk]
        chunk_states = x_c.transpose(-1, -2) @ (k_c * decay_to_end[..., None])  # [b, h, c, p, n]

        # 3. Recurrence between chunks: the states entering each chunk, and the final state.
        states = torch.cat([initial_state[:, :, None], chunk_states], dim=2)  # [b, h, c + 1, p, n]
        chunk_decay = torch.exp(_segsum(F.pad(adt_cumsum[..., -1], (1, 0))))  # [b, h, c + 1, c + 1]
        states = (chunk_decay @ states.flatten(-2)).unflatten(-1, (headdim, d_state))
        entering_states, new_ssm_state = states[:, :, :-1], states[:, :, -1]

        # 4. Outputs from the states entering the chunks.
        y = y + (q_c * torch.exp(adt_cumsum)[..., None]) @ entering_states.transpose(-1, -2)

        y = y.permute(0, 2, 3, 1, 4).reshape(batch, num_chunks * chunk, nheads, headdim)[:, :seq_len]
        y = y + (self.D.float()[:, None] - (next_gamma * qk_dot)[..., None]) * x
        y = y * F.silu(z)
        out = self.out_proj(y.flatten(-2).to(self.out_proj.weight.dtype))
        return out, (new_angle_state, new_ssm_state, new_k_state, new_v_state)


class GatedMLP(nn.Module):
    def __init__(self, d_model: int, d_intermediate: int):
        super().__init__()
        self.fc1 = nn.Linear(d_model, 2 * d_intermediate, bias=False)
        self.fc2 = nn.Linear(d_intermediate, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y, gate = self.fc1(x).chunk(2, dim=-1)
        return self.fc2(y * F.silu(gate))


class Block(nn.Module):
    def __init__(self, config: Mamba3Config):
        super().__init__()
        self.norm = RMSNorm(config.d_model, config.norm_epsilon)
        self.mixer = Mamba3Mixer(config)
        if config.d_intermediate > 0:
            self.norm2 = RMSNorm(config.d_model, config.norm_epsilon)
            self.mlp = GatedMLP(config.d_model, config.d_intermediate)
        else:
            self.norm2 = self.mlp = None


class Backbone(nn.Module):
    def __init__(self, config: Mamba3Config):
        super().__init__()
        self.embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList(Block(config) for _ in range(config.n_layer))
        self.norm_f = RMSNorm(config.d_model, config.norm_epsilon)


class Mamba3LMHeadModel(nn.Module):
    """``mamba_ssm.models.mixer_seq_simple.MambaLMHeadModel`` with Mamba-3 SISO mixers; parameter names match the
    ``mamba_ssm`` checkpoints, so their state dict loads as is."""

    def __init__(self, config: Mamba3Config):
        super().__init__()
        self.config = config
        self.backbone = Backbone(config)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.lm_head.weight = self.backbone.embedding.weight

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor, states: list[torch.Tensor]
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """``states`` holds the four states of every layer in order (layer 0 angle, ssm, k, v, layer 1 angle, ...);
        returns the logits and the updated states in the same order.

        ``attention_mask`` may also cover previous calls ([batch, past + seq], as OpenVINO GenAI passes it): only its
        last ``seq`` columns are used.
        """
        seq_len = input_ids.shape[1]
        mask = attention_mask[:, attention_mask.shape[1] - seq_len :].float()
        hidden_states = self.backbone.embedding(input_ids)
        residual = None
        new_states = []
        # Pre-norm residual blocks (mamba_ssm.modules.block.Block with fused_add_norm): the residual stream is fp32.
        for i, block in enumerate(self.backbone.layers):
            residual = hidden_states.float() if residual is None else residual + hidden_states.float()
            hidden_states, layer_states = block.mixer(
                block.norm(residual).to(hidden_states.dtype), mask, *states[4 * i : 4 * i + 4]
            )
            new_states.extend(layer_states)
            if block.mlp is not None:
                residual = residual + hidden_states.float()
                hidden_states = block.mlp(block.norm2(residual).to(hidden_states.dtype))
        residual = residual + hidden_states.float()
        hidden_states = self.backbone.norm_f(residual).to(hidden_states.dtype)
        return self.lm_head(hidden_states), new_states

    def zero_states(self, batch: int) -> list[torch.Tensor]:
        shapes = self.config.state_shapes(batch)
        return [torch.zeros(shapes[name]) for _ in range(self.config.n_layer) for name in STATE_NAMES]

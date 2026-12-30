# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Minimal PyTorch modules of the InternVL (``internvl_chat``) vision tower, which no library ships.

The ``internvl_chat`` checkpoints (e.g. OpenGVLab/InternVL3_5-1B) implement the InternViT encoder, the pixel shuffle
and the ``mlp1`` projector in remote code only. These modules reproduce that math with the parameter names of the
checkpoint (``vision_model.*``, ``mlp1.*``) in the forms OpenVINO fuses: separate Q/K/V projections and a direct
scaled_dot_product_attention call with static head counts. The language model is a native transformers class.
"""

from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn


def split_linear(linear: nn.Linear, sizes: list[int]) -> list[nn.Linear]:
    """Splits a fused projection into nn.Linear layers whose weights are row views of the fused weight (no copy)."""
    layers, start = [], 0
    for size in sizes:
        layer = nn.Linear(linear.in_features, size, bias=linear.bias is not None, device="meta")
        layer.weight = nn.Parameter(linear.weight.detach()[start : start + size], requires_grad=False)
        if linear.bias is not None:
            layer.bias = nn.Parameter(linear.bias.detach()[start : start + size], requires_grad=False)
        layers.append(layer)
        start += size
    return layers


class InternRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x = x.to(torch.float32)
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        return self.weight * x.to(input_dtype)


def _norm(norm_type: str, hidden_size: int, eps: float) -> nn.Module:
    if norm_type == "rms_norm":
        return InternRMSNorm(hidden_size, eps)
    if norm_type == "layer_norm":
        return nn.LayerNorm(hidden_size, eps=eps)
    raise ValueError(f"Unsupported InternViT norm_type `{norm_type}`")


class InternVisionEmbeddings(nn.Module):
    def __init__(self, config: SimpleNamespace):
        super().__init__()
        self.embed_dim = config.hidden_size
        self.image_size = config.image_size
        self.patch_size = config.patch_size
        self.class_embedding = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        self.patch_embedding = nn.Conv2d(3, self.embed_dim, kernel_size=self.patch_size, stride=self.patch_size)
        num_positions = (self.image_size // self.patch_size) ** 2 + 1
        self.position_embedding = nn.Parameter(torch.zeros(1, num_positions, self.embed_dim))

    def position_embedding_for(self, image_size: int) -> torch.Tensor:
        """The position embedding of ``image_size`` images, bicubically interpolated as the remote code does.

        The exported vision model has a static image size, so this is computed once and stored as a constant.
        """
        grid = self.image_size // self.patch_size
        size = image_size // self.patch_size
        pos_embed = self.position_embedding[:, 1:, :].float().reshape(1, grid, grid, -1).permute(0, 3, 1, 2)
        pos_embed = F.interpolate(pos_embed, size=(size, size), mode="bicubic", align_corners=False)
        pos_embed = pos_embed.reshape(1, -1, size * size).permute(0, 2, 1).to(self.position_embedding.dtype)
        return torch.cat([self.position_embedding[:, :1, :], pos_embed], dim=1).detach().clone()

    def forward(self, pixel_values: torch.Tensor, position_embedding: torch.Tensor) -> torch.Tensor:
        patch_embeds = self.patch_embedding(pixel_values).flatten(2).transpose(1, 2)
        class_embeds = self.class_embedding.expand(patch_embeds.shape[0], 1, -1)
        return torch.cat([class_embeds, patch_embeds], dim=1) + position_embedding


class InternAttention(nn.Module):
    def __init__(self, config: SimpleNamespace):
        super().__init__()
        self.embed_dim = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.embed_dim // self.num_heads
        self.qkv = nn.Linear(self.embed_dim, 3 * self.embed_dim, bias=config.qkv_bias)
        self.proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.qk_normalization = config.qk_normalization
        if self.qk_normalization:
            self.q_norm = InternRMSNorm(self.embed_dim, eps=config.layer_norm_eps)
            self.k_norm = InternRMSNorm(self.embed_dim, eps=config.layer_norm_eps)

    def split_qkv(self) -> None:
        """Replaces the fused ``qkv`` projection (once the weights are loaded) with separate Q/K/V projections."""
        self.q_proj, self.k_proj, self.v_proj = split_linear(self.qkv, [self.embed_dim] * 3)
        del self.qkv

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, _ = x.shape
        query, key, value = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        if self.qk_normalization:
            query, key = self.q_norm(query), self.k_norm(key)
        # Literal head counts keep the head dimension static in the exported graph.
        query = query.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        key = key.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        value = value.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        x = F.scaled_dot_product_attention(query, key, value, scale=self.head_dim**-0.5)
        return self.proj(x.transpose(1, 2).reshape(batch, seq_len, self.embed_dim))


class InternMLP(nn.Module):
    def __init__(self, config: SimpleNamespace):
        super().__init__()
        if config.hidden_act != "gelu":
            raise ValueError(f"Unsupported InternViT hidden_act `{config.hidden_act}`")
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class InternVisionEncoderLayer(nn.Module):
    def __init__(self, config: SimpleNamespace):
        super().__init__()
        self.attn = InternAttention(config)
        self.mlp = InternMLP(config)
        self.norm1 = _norm(config.norm_type, config.hidden_size, config.layer_norm_eps)
        self.norm2 = _norm(config.norm_type, config.hidden_size, config.layer_norm_eps)
        self.ls1 = nn.Parameter(torch.ones(config.hidden_size))
        self.ls2 = nn.Parameter(torch.ones(config.hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x)) * self.ls1
        return x + self.mlp(self.norm2(x)) * self.ls2


class InternVisionEncoder(nn.Module):
    def __init__(self, config: SimpleNamespace):
        super().__init__()
        self.layers = nn.ModuleList(InternVisionEncoderLayer(config) for _ in range(config.num_hidden_layers))


class InternVisionModel(nn.Module):
    def __init__(self, config: SimpleNamespace):
        super().__init__()
        self.embeddings = InternVisionEmbeddings(config)
        self.encoder = InternVisionEncoder(config)


class InternVLVisionEmbeddings(nn.Module):
    """``InternVLChatModel.extract_feature``: InternViT, pixel shuffle and the ``mlp1`` projector.

    ``pixel_values`` [tiles, 3, image_size, image_size] -> image features [tiles, image tokens, LLM hidden size].
    """

    def __init__(self, config: dict, llm_hidden_size: int):
        super().__init__()
        vision_config = {
            "qk_normalization": False,
            "qkv_bias": True,
            "norm_type": "rms_norm",
            "hidden_act": "gelu",
            "layer_norm_eps": 1e-6,
            **config["vision_config"],
        }
        vision_config = SimpleNamespace(**vision_config)

        self.image_size = config.get("force_image_size") or vision_config.image_size
        self.downsample_ratio = config["downsample_ratio"]
        self.ps_version = config.get("ps_version", "v1")
        num_layers = vision_config.num_hidden_layers
        select_layer = config.get("select_layer", -1)
        # The remote code takes hidden_states[select_layer] of the encoder, whose hidden_states[0] is the embeddings
        # output: only the first num_used_layers layers contribute.
        self.num_used_layers = num_layers + 1 + select_layer if select_layer < 0 else select_layer
        if not 0 <= self.num_used_layers <= num_layers:
            raise ValueError(f"Invalid select_layer {select_layer} for {num_layers} vision layers")

        self.vision_model = InternVisionModel(vision_config)
        vit_hidden_size = vision_config.hidden_size * int(1 / self.downsample_ratio) ** 2
        self.mlp1 = nn.Sequential(
            nn.LayerNorm(vit_hidden_size),
            nn.Linear(vit_hidden_size, llm_hidden_size),
            nn.GELU(),
            nn.Linear(llm_hidden_size, llm_hidden_size),
        )

    def prepare_for_export(self) -> None:
        """Call after loading the weights: splits the QKV projections and freezes the position embedding."""
        for layer in self.vision_model.encoder.layers:
            layer.attn.split_qkv()
        del self.vision_model.encoder.layers[self.num_used_layers :]
        self.register_buffer(
            "position_embedding",
            self.vision_model.embeddings.position_embedding_for(self.image_size),
            persistent=False,
        )
        del self.vision_model.embeddings.position_embedding

    def pixel_shuffle(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.downsample_ratio
        n, w, h, c = x.shape
        x = x.reshape(n, w, int(h * scale), int(c / scale))
        x = x.permute(0, 2, 1, 3)
        x = x.reshape(n, int(h * scale), int(w * scale), int(c / (scale * scale)))
        if self.ps_version != "v1":
            x = x.permute(0, 2, 1, 3)
        return x

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        x = self.vision_model.embeddings(pixel_values, self.position_embedding)
        for layer in self.vision_model.encoder.layers:
            x = layer(x)
        x = x[:, 1:, :]
        size = self.image_size // self.vision_model.embeddings.patch_size
        x = self.pixel_shuffle(x.reshape(x.shape[0], size, size, x.shape[-1]))
        x = x.reshape(x.shape[0], -1, x.shape[-1])
        return self.mlp1(x)

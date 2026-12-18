# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Native export of MiniCPM-V image-text-to-text models (openbmb/MiniCPM-V-4).

Only MiniCPM-V-4 checkpoints (config.json ``"version": 4.0``, a Llama language model) are exported natively; the other
``minicpmv`` checkpoints are exported through optimum-intel (see MiniCPMVExporter.supports_config).

MiniCPM-V is a NaViT SigLIP vision encoder, a perceiver resampler and a Llama language model, implemented by remote
code in the model repository. The model is split into the four OpenVINO models consumed by ov::genai::VLMPipeline
(src/cpp/src/visual_language/minicpm/classes.cpp):

* ``openvino_text_embeddings_model``: ``input_ids`` -> ``inputs_embeds``.
* ``openvino_vision_embeddings_model``: the SigLIP encoder, ``pixel_values`` [batch, 3, patch, patches * patch],
  ``patch_attention_mask`` [batch, 1, patches] (1 for valid patches) and ``position_ids`` [batch, patches] ->
  ``last_hidden_state`` [batch, patches, vision hidden]. The bucketed position ids are computed by the pipeline.
* ``openvino_resampler_model``: ``image_feature`` [batch, length, vision hidden], ``pos_embed`` [length, batch,
  hidden] (2D sin-cos embeddings computed by the pipeline) and ``key_padding_mask`` [batch, length] -> image tokens
  [batch, query_num, hidden]. Any non-zero ``key_padding_mask`` value masks the key out, so both the 0/1 mask the
  pipeline passes for MiniCPM-V < 4.5 and the 0/-inf mask of later versions give the remote code's masking.
* ``openvino_language_model``: the stateful decoder taking ``inputs_embeds``, ``attention_mask``, ``position_ids``
  and ``beam_idx``.
"""

import gc
import json
import logging
import tempfile
from pathlib import Path

import openvino as ov

from openvino_genai._cli.exporters.base import NativeExporter, register_exporter
from openvino_genai._cli.exporters.common import (
    INT8_SYM_CONFIG,
    convert_exported_program,
    convert_tokenizer,
    copy_model_files,
    make_stateful,
    resolve_compression,
    resolve_model_dir,
    save_submodel,
    torch_export,
    weight_compression_config_from_args,
)

logger = logging.getLogger(__name__)

# Checkpoint files needed for the export: configs, remote code, tokenizer (tokenizer.model, tokenizer.json) and the
# weights saved either as safetensors or as PyTorch .bin files.
_ALLOW_PATTERNS = ["*.json", "*.safetensors", "pytorch_model*.bin", "*.py", "*.model", "*.jinja", "*.txt"]


def _chat_template(model_dir: Path) -> str | None:
    """The tokenizer chat template with the BOS token the MiniCPM-V processor adds.

    MiniCPMVProcessor tokenizes the templated prompt with the special tokens, so the language model sees ``<s>`` first,
    while the template itself has no BOS. VLMPipeline encodes a templated prompt without special tokens, so the
    exported template starts with the BOS token. The template is read from chat_template.jinja when the checkpoint has
    one (newer transformers save it there) and from tokenizer_config.json otherwise.
    """
    config = json.loads((model_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    template_file = model_dir / "chat_template.jinja"
    template = template_file.read_text(encoding="utf-8") if template_file.is_file() else config.get("chat_template")
    if not isinstance(template, str) or not config.get("add_bos_token", True) or "bos_token" in template:
        return None
    return "{{ bos_token }}" + template


def _take_batch_size_from_inputs_embeds(ov_model: ov.Model) -> None:
    """Reads the batch size of the language model from ``inputs_embeds`` instead of ``attention_mask``.

    torch.export takes a symbolic size from one of the inputs that have it and picks ``attention_mask`` for the batch
    size. The SDPA -> PagedAttention transformation of continuous batching removes ``attention_mask``, so no other
    part of the graph than the attention mask may depend on it.
    """
    from openvino import opset13

    embeds = ov_model.input("inputs_embeds")
    for mask_consumer in list(ov_model.input("attention_mask").get_target_inputs()):
        shape_of = mask_consumer.get_node()
        if shape_of.get_type_name() != "ShapeOf":
            continue
        for consumer in list(shape_of.output(0).get_target_inputs()):
            gather = consumer.get_node()
            if gather.get_type_name() != "Gather" or consumer.get_index() != 0:
                continue
            indices, axis = (gather.input_value(i).get_node() for i in (1, 2))
            if (
                indices.get_type_name() != "Constant"
                or axis.get_type_name() != "Constant"
                or axis.get_data().item() != 0
                or indices.get_data().flatten().tolist() != [0]
            ):
                continue
            embeds_shape = opset13.shape_of(embeds, output_type=shape_of.get_output_element_type(0))
            batch = opset13.gather(embeds_shape, indices.output(0), axis.output(0))
            gather.output(0).replace(batch.output(0))
    ov_model.validate_nodes_and_infer_types()


def _build_export_modules():
    import torch
    from torch import nn
    from torch.nn import functional as F

    # Large finite fill value of additive masks, representable in f16 (GPU inference precision).
    mask_min = torch.finfo(torch.float16).min

    def split_linear(weight, bias, parts: int) -> list[nn.Linear]:
        """nn.Linear layers that share row views of a fused projection (no weight copy)."""
        size = weight.shape[0] // parts
        layers = []
        for i in range(parts):
            layer = nn.Linear(weight.shape[1], size, bias=bias is not None, device="meta")
            layer.weight = nn.Parameter(weight.detach()[i * size : (i + 1) * size], requires_grad=False)
            if bias is not None:
                layer.bias = nn.Parameter(bias.detach()[i * size : (i + 1) * size], requires_grad=False)
            layers.append(layer)
        return layers

    def rotate_half(x):
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    def repeat_kv(x, n_rep: int):
        if n_rep == 1:
            return x
        batch, num_kv_heads, seq_len, head_dim = x.shape
        x = x[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, seq_len, head_dim)
        return x.reshape(batch, num_kv_heads * n_rep, seq_len, head_dim)

    class TextEmbeddings(nn.Module):
        def __init__(self, embedding):
            super().__init__()
            self.embedding = embedding

        def forward(self, input_ids):
            return self.embedding(input_ids)

    class VisionEmbeddings(nn.Module):
        """SigLIP NaViT encoder with the position ids as an input and scaled_dot_product_attention with static
        head counts (the remote code computes attention eagerly and the position ids with a data-dependent loop)."""

        def __init__(self, vpm):
            super().__init__()
            self.embeddings = vpm.embeddings
            self.layers = vpm.encoder.layers
            self.post_layernorm = vpm.post_layernorm
            attn = self.layers[0].self_attn
            self.num_heads, self.head_dim, self.scale = attn.num_heads, attn.head_dim, attn.scale

        def forward(self, pixel_values, patch_attention_mask, position_ids):
            patch_embeds = self.embeddings.patch_embedding(pixel_values)
            hidden_states = patch_embeds.flatten(2).transpose(1, 2) + self.embeddings.position_embedding(position_ids)
            # Padded patches are masked out as keys, like transformers' _prepare_4d_attention_mask.
            mask = torch.where(patch_attention_mask[:, :, None, :] != 0, 0.0, mask_min).to(hidden_states.dtype)
            input_shape = hidden_states.shape[:-1]
            for layer in self.layers:
                residual = hidden_states
                x = layer.layer_norm1(hidden_states)
                attn = layer.self_attn
                q = attn.q_proj(x).view(*input_shape, self.num_heads, self.head_dim).transpose(1, 2)
                k = attn.k_proj(x).view(*input_shape, self.num_heads, self.head_dim).transpose(1, 2)
                v = attn.v_proj(x).view(*input_shape, self.num_heads, self.head_dim).transpose(1, 2)
                x = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=self.scale)
                x = attn.out_proj(x.transpose(1, 2).reshape(*input_shape, self.num_heads * self.head_dim))
                hidden_states = residual + x
                hidden_states = hidden_states + layer.mlp(layer.layer_norm2(hidden_states))
            return self.post_layernorm(hidden_states)

    class Resampler(nn.Module):
        """MiniCPM-V perceiver resampler with the positional embeddings and the key padding mask as inputs."""

        def __init__(self, resampler):
            super().__init__()
            self.kv_proj, self.ln_kv, self.ln_q, self.ln_post = (
                resampler.kv_proj,
                resampler.ln_kv,
                resampler.ln_q,
                resampler.ln_post,
            )
            self.query = resampler.query
            self.proj = resampler.proj
            attn = resampler.attn
            self.num_heads = attn.num_heads
            self.head_dim = attn.embed_dim // attn.num_heads
            self.embed_dim = attn.embed_dim
            self.q_proj, self.k_proj, self.v_proj = split_linear(attn.in_proj_weight, attn.in_proj_bias, 3)
            self.out_proj = attn.out_proj

        def forward(self, image_feature, pos_embed, key_padding_mask):
            batch, length = key_padding_mask.shape
            x = self.ln_kv(self.kv_proj(image_feature))  # B * L * D
            keys = x + pos_embed.permute(1, 0, 2)
            q = self.q_proj(self.ln_q(self.query))  # Q * D
            num_queries = q.shape[0]
            q = q.view(1, num_queries, self.num_heads, self.head_dim).transpose(1, 2)
            q = q.expand(batch, self.num_heads, num_queries, self.head_dim)
            k = self.k_proj(keys).view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
            mask = torch.where(key_padding_mask[:, None, None, :] != 0, mask_min, 0.0).to(x.dtype)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            out = self.out_proj(out.transpose(1, 2).reshape(batch, num_queries, self.embed_dim))
            return self.ln_post(out) @ self.proj

    class LanguageModel(nn.Module):
        """The Llama decoder with the attention mask and the RoPE tables built inside the model."""

        def __init__(self, llm):
            super().__init__()
            config = llm.config
            self.layers = llm.model.layers
            self.norm = llm.model.norm
            self.lm_head = llm.lm_head
            attn = self.layers[0].self_attn
            self.num_heads = config.num_attention_heads
            self.num_kv_heads = config.num_key_value_heads
            self.head_dim = attn.head_dim
            self.scaling = attn.scaling

            rotary = llm.model.rotary_emb
            self.attention_scaling = float(rotary.attention_scaling)
            self.register_buffer("inv_freq", rotary.original_inv_freq.detach().clone().float(), persistent=False)
            # longrope switches to the long factors when a position exceeds the pretraining length (transformers'
            # dynamic_rope_update); the switch is traced as a select between both frequency tables.
            # Registered as a (None) buffer, so register_buffer below can replace it with the long-frequency table.
            self.register_buffer("long_inv_freq", None, persistent=False)
            if rotary.rope_type == "longrope":
                original_max = getattr(config, "original_max_position_embeddings", config.max_position_embeddings)
                long_inv_freq, _ = rotary.rope_init_fn(config, None, seq_len=original_max + 1)
                long_inv_freq = long_inv_freq.float()
                if not torch.equal(long_inv_freq, self.inv_freq):
                    self.register_buffer("long_inv_freq", long_inv_freq, persistent=False)
                    self.original_max = original_max

        def forward(self, inputs_embeds, attention_mask, position_ids, past_key_values):
            input_shape = inputs_embeds.shape[:-1]
            seq_len = inputs_embeds.shape[1]
            past_len = past_key_values[0].shape[-2]

            inv_freq = self.inv_freq
            if self.long_inv_freq is not None:
                inv_freq = torch.where(position_ids.max() + 1 > self.original_max, self.long_inv_freq, inv_freq)
            # Broadcasting instead of expanding to the batch size of position_ids keeps the RoPE tables free of
            # symbolic sizes of other inputs.
            freqs = (inv_freq[None, :, None] @ position_ids[:, None, :].float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = (emb.cos() * self.attention_scaling).to(inputs_embeds.dtype).unsqueeze(1)
            sin = (emb.sin() * self.attention_scaling).to(inputs_embeds.dtype).unsqueeze(1)

            # The key length is derived from the cache and the new tokens, not from attention_mask: torch.export would
            # otherwise take the key length of every attention block from attention_mask, which the SDPA ->
            # PagedAttention transformation removes.
            q_positions = torch.arange(seq_len, device=inputs_embeds.device) + past_len
            kv_positions = torch.arange(past_len + seq_len, device=inputs_embeds.device)
            causal = kv_positions[None, :] <= q_positions[:, None]
            allowed = causal[None] & attention_mask[:, None, :].bool()
            mask = torch.where(allowed[:, None], 0.0, mask_min).to(inputs_embeds.dtype)

            presents = []
            hidden_states = inputs_embeds
            for i, layer in enumerate(self.layers):
                residual = hidden_states
                x = layer.input_layernorm(hidden_states)
                attn = layer.self_attn
                q = attn.q_proj(x).view(*input_shape, self.num_heads, self.head_dim).transpose(1, 2)
                k = attn.k_proj(x).view(*input_shape, self.num_kv_heads, self.head_dim).transpose(1, 2)
                v = attn.v_proj(x).view(*input_shape, self.num_kv_heads, self.head_dim).transpose(1, 2)
                q = q * cos + rotate_half(q) * sin
                k = k * cos + rotate_half(k) * sin
                k = torch.cat([past_key_values[2 * i], k], dim=-2)
                v = torch.cat([past_key_values[2 * i + 1], v], dim=-2)
                presents += [k, v]
                n_rep = self.num_heads // self.num_kv_heads
                x = F.scaled_dot_product_attention(
                    q, repeat_kv(k, n_rep), repeat_kv(v, n_rep), attn_mask=mask, scale=self.scaling
                )
                x = attn.o_proj(x.transpose(1, 2).reshape(*input_shape, self.num_heads * self.head_dim))
                hidden_states = residual + x
                hidden_states = hidden_states + layer.mlp(layer.post_attention_layernorm(hidden_states))
            logits = self.lm_head(self.norm(hidden_states))
            return (logits, *presents)

    return TextEmbeddings, VisionEmbeddings, Resampler, LanguageModel


@register_exporter
class MiniCPMVExporter(NativeExporter):
    MODEL_TYPE = "minicpmv"
    TASKS = ("image-text-to-text",)
    # The MiniCPM-V-4 checkpoint and remote code are made with 4.51.0 (config.json "transformers_version"), the latest
    # 4.51 patch release is used: 4.51.0 cannot load models without accelerate (NameError: init_empty_weights).
    TRANSFORMERS_VERSION = "4.51.3"
    REQUIRES_REMOTE_CODE = True
    # MiniCPM-V versions (config.json "version") the export implements. The other checkpoints of the model type have
    # different language models: MiniCPM (scaled embeddings) for MiniCPM-V-2, Qwen2 for 2.6, Qwen3 (q/k norms) for 4.5;
    # genai-cli exports them through optimum-intel.
    SUPPORTED_VERSIONS = (4.0,)

    @classmethod
    def supports_config(cls, config: dict) -> bool:
        try:
            version = float(config.get("version"))
        except (TypeError, ValueError):
            return False
        return version in cls.SUPPORTED_VERSIONS

    def export(self) -> None:
        import torch
        from torch.export import Dim
        from transformers import AutoModel

        args = self.args
        model_dir = resolve_model_dir(args.model, args.cache_dir, _ALLOW_PATTERNS)
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)

        logger.info(f"Loading {args.model}")
        model = AutoModel.from_pretrained(
            model_dir,
            trust_remote_code=True,
            torch_dtype=torch.float32,
            attn_implementation="sdpa",
            variant=args.variant,
        )
        model.eval()
        if hasattr(model.llm.config, "scale_emb"):
            # The remote code scales the token embeddings by scale_emb for MiniCPM language models, which the
            # GenAI pipeline does not do.
            raise ValueError("MiniCPM-V checkpoints with a scaled-embedding (MiniCPM) language model are not supported")
        TextEmbeddings, VisionEmbeddings, Resampler, LanguageModel = _build_export_modules()
        dynamic = Dim.DYNAMIC
        config = model.config

        compression = weight_compression_config_from_args(args)
        # As in optimum.intel.openvino.quantization.OVQuantizer._construct_pipeline_quantization_config, the requested
        # compression applies to the language model, the other (small) models get int8_sym weights.
        other_compression = INT8_SYM_CONFIG if compression is not None else None

        logger.info("Exporting the text embeddings model")
        ep = torch_export(
            TextEmbeddings(model.llm.model.embed_tokens),
            args=(torch.randint(0, 100, (2, 5)),),
            dynamic_shapes={"input_ids": {0: dynamic, 1: dynamic}},
        )
        save_submodel(
            convert_exported_program(ep, ["input_ids"], ["inputs_embeds"]),
            output / "openvino_text_embeddings_model.xml",
            args.weight_format,
            other_compression,
        )

        logger.info("Exporting the vision embeddings model")
        patch_size = model.vpm.embeddings.patch_size
        num_positions = model.vpm.embeddings.num_positions
        batch, patches = Dim("batch"), Dim("patches", min=2)
        num_patches = 6
        ep = torch_export(
            VisionEmbeddings(model.vpm),
            args=(
                torch.rand(2, 3, patch_size, num_patches * patch_size),
                torch.tensor([[[1.0] * num_patches], [[1.0] * (num_patches - 2) + [0.0] * 2]]),
                torch.randint(0, min(num_positions, 100), (2, num_patches)),
            ),
            dynamic_shapes={
                "pixel_values": {0: batch, 3: patch_size * patches},
                "patch_attention_mask": {0: batch, 2: patches},
                "position_ids": {0: batch, 1: patches},
            },
        )
        save_submodel(
            convert_exported_program(
                ep, ["pixel_values", "patch_attention_mask", "position_ids"], ["last_hidden_state"]
            ),
            output / "openvino_vision_embeddings_model.xml",
            args.weight_format,
            other_compression,
        )

        logger.info("Exporting the resampler model")
        batch, length = Dim("batch"), Dim("length", min=2)
        ep = torch_export(
            Resampler(model.resampler),
            args=(
                torch.rand(2, num_patches, model.vpm.embeddings.embed_dim),
                torch.rand(num_patches, 2, config.hidden_size),
                torch.tensor([[0.0] * num_patches, [0.0] * (num_patches - 2) + [1.0] * 2]),
            ),
            dynamic_shapes={
                "image_feature": {0: batch, 1: length},
                "pos_embed": {0: length, 1: batch},
                "key_padding_mask": {0: batch, 1: length},
            },
        )
        save_submodel(
            convert_exported_program(ep, ["image_feature", "pos_embed", "key_padding_mask"], ["last_hidden_state"]),
            output / "openvino_resampler_model.xml",
            args.weight_format,
            other_compression,
        )

        logger.info("Exporting the language model")
        language_module = LanguageModel(model.llm)
        batch, seq_len, past_len = 2, 5, 3
        num_layers = config.num_hidden_layers
        kv_shape = (batch, config.num_key_value_heads, past_len, language_module.head_dim)
        past_key_values = [torch.rand(kv_shape) for _ in range(2 * num_layers)]
        ep = torch_export(
            language_module,
            args=(
                torch.rand(batch, seq_len, config.hidden_size),
                torch.ones(batch, past_len + seq_len, dtype=torch.int64),
                torch.arange(past_len, past_len + seq_len).repeat(batch, 1),
                past_key_values,
            ),
            dynamic_shapes={
                "inputs_embeds": {0: dynamic, 1: dynamic},
                "attention_mask": {0: dynamic, 1: dynamic},
                "position_ids": {0: dynamic, 1: dynamic},
                "past_key_values": [{0: dynamic, 2: dynamic}] * len(past_key_values),
            },
        )
        kv_names = [f"{layer}.{part}" for layer in range(num_layers) for part in ("key", "value")]
        language_model = convert_exported_program(
            ep,
            ["inputs_embeds", "attention_mask", "position_ids"] + [f"past_key_values.{name}" for name in kv_names],
            ["logits"] + [f"present.{name}" for name in kv_names],
        )
        _take_batch_size_from_inputs_embeds(language_model)
        make_stateful(language_model)
        del ep, model, language_module
        gc.collect()

        # As in optimum.exporters.openvino.__main__._main_quantize, the language model is compressed in a second pass:
        # the converted floating-point model is saved and read back, so its weights are memory-mapped from disk instead
        # of staying in process memory next to the compressed weights.
        lm_path = output / "openvino_language_model.xml"
        language_compression = resolve_compression(language_model, args.weight_format, compression)
        if language_compression is None:
            save_submodel(language_model, lm_path, args.weight_format, None)
            del language_model
        else:
            with tempfile.TemporaryDirectory(dir=output, prefix=".genai_cli_") as tmp_dir:
                tmp_path = Path(tmp_dir) / lm_path.name
                ov.save_model(language_model, tmp_path, compress_to_fp16=False)
                del language_model
                gc.collect()
                save_submodel(ov.Core().read_model(tmp_path), lm_path, args.weight_format, language_compression)
        gc.collect()

        copy_model_files(model_dir, output)
        if not args.disable_convert_tokenizer:
            # The tokenizer class (MiniCPMVTokenizerFast) is remote code of the model repository.
            convert_tokenizer(model_dir, output, _chat_template(model_dir), trust_remote_code=True)
        logger.info(f"Model exported to {output}")

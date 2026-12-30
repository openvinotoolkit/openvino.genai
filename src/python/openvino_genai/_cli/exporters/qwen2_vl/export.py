# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Native export of Qwen2-VL image-text-to-text models (Qwen/Qwen2-VL-*, opendatalab/MinerU2.5-*).

The model is split into the four OpenVINO models consumed by ov::genai::VLMPipeline
(src/cpp/src/visual_language/qwen2vl/classes.cpp):

* ``openvino_text_embeddings_model``: ``input_ids`` -> ``inputs_embeds``.
* ``openvino_vision_embeddings_model``: the patch embedding, flattened patches ``hidden_states``
  [patches, channels * temporal_patch_size * patch_size**2] -> ``last_hidden_state`` [patches, embed_dim].
* ``openvino_vision_embeddings_merger_model``: the vision transformer blocks and the patch merger taking
  ``hidden_states`` [patches, embed_dim], the block-diagonal ``attention_mask`` [1, patches, patches] (0 / -inf, one block
  per image or video) and the vision ``rotary_pos_emb`` [patches, head_dim / 2] -> ``last_hidden_state``
  [patches / spatial_merge_size**2, hidden_size]. The pipeline computes the mask and the rotary angles from the image
  grids; the ``attention_mask`` input feeds scaled_dot_product_attention directly, so the plugins can replace it with
  ``cu_seq_lens`` (VLSDPA).
* ``openvino_language_model``: the stateful decoder taking ``inputs_embeds``, ``attention_mask``, the 3D multimodal
  rotary ``position_ids`` [3, batch, sequence] and ``beam_idx``; the causal mask is built inside the model.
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
    processor_chat_template,
    resolve_compression,
    resolve_model_dir,
    save_submodel,
    torch_export,
    weight_compression_config_from_args,
)

logger = logging.getLogger(__name__)

# Checkpoint files needed for the export, with the weights saved by save_pretrained either as safetensors or as PyTorch
# .bin files (safe_serialization=False). merges.txt belongs to the tokenizer.
_ALLOW_PATTERNS = ["*.json", "*.safetensors", "pytorch_model*.bin", "*.jinja", "*.txt"]


def _checkpoint_weight_names(model_dir: Path, variant: str | None) -> set[str] | None:
    """Names of the weights in the safetensors checkpoint (read from the index or the file headers), None when the
    checkpoint has no safetensors files."""
    from safetensors import safe_open

    suffix = f".{variant}.safetensors" if variant else ".safetensors"
    index = model_dir / f"model.safetensors{'.' + variant if variant else ''}.index.json"
    if index.is_file():
        return set(json.loads(index.read_text(encoding="utf-8"))["weight_map"])
    files = [path for path in model_dir.glob(f"model*{suffix}") if variant or path.name.count(".") == 1]
    if not files:
        return None
    names = set()
    for path in files:
        with safe_open(path, framework="pt") as weights:
            names.update(weights.keys())
    return names


def _load_config(model_dir: Path, variant: str | None):
    """The model config, with the input embeddings tied to lm_head when the checkpoint has no lm_head weight and
    ``text_config`` ties them.

    Qwen2-VL checkpoints saved with transformers 4.x may keep ``tie_word_embeddings: true`` only in ``text_config``
    (MinerU2.5 has ``false`` at the top level) and have no ``lm_head`` weight. transformers 4.57 resolves such a config
    to tied embeddings, transformers 5 reads the top-level value and leaves ``lm_head`` randomly initialized.
    """
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model_dir)
    text_config = config.get_text_config()
    if config.tie_word_embeddings or not getattr(text_config, "tie_word_embeddings", False):
        return config
    names = _checkpoint_weight_names(model_dir, variant)
    if names is not None and not any(name.split(".")[-2:] == ["lm_head", "weight"] for name in names):
        logger.info("The checkpoint has no lm_head weight and text_config ties it to the input embeddings")
        config.tie_word_embeddings = True
    return config


def _check_loaded_weights(missing_keys) -> None:
    """Exporting weights the checkpoint does not have would only show up as wrong generated text."""
    if missing_keys:
        raise RuntimeError(f"The checkpoint misses weights of the model: {sorted(missing_keys)}")


def _build_export_modules():
    import torch
    import torch.nn.functional as F
    from torch import nn

    def rotate_half(x):
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    def repeat_kv(x, batch, num_kv_heads: int, n_rep: int, head_dim: int):
        # transformers' repeat_kv, with -1 for the cache length: torch.export would take that size from the
        # attention_mask input, which SDPAToPagedAttention removes.
        if n_rep == 1:
            return x
        x = x[:, :, None, :, :].expand(-1, -1, n_rep, -1, -1)
        return x.reshape(batch, num_kv_heads * n_rep, -1, head_dim)

    class TextEmbeddings(nn.Module):
        def __init__(self, embedding):
            super().__init__()
            self.embedding = embedding

        def forward(self, input_ids):
            return self.embedding(input_ids)

    class VisionEmbeddings(nn.Module):
        def __init__(self, patch_embed):
            super().__init__()
            self.patch_embed = patch_embed

        def forward(self, hidden_states):
            return self.patch_embed(hidden_states)

    class VisionEmbeddingsMerger(nn.Module):
        """Vision transformer blocks and patch merger of Qwen2VisionTransformerPretrainedModel.forward, with the
        per-image attention given as a block-diagonal mask instead of cu_seqlens."""

        def __init__(self, visual, vision_config):
            super().__init__()
            self.blocks = visual.blocks
            self.merger = visual.merger
            self.num_heads = vision_config.num_heads
            self.head_dim = vision_config.embed_dim // vision_config.num_heads

        def forward(self, hidden_states, attention_mask, rotary_pos_emb):
            emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
            cos, sin = emb.cos()[:, None, :], emb.sin()[:, None, :]
            num_patches = hidden_states.shape[0]
            for block in self.blocks:
                attn = block.attn
                qkv = attn.qkv(block.norm1(hidden_states)).reshape(num_patches, 3, self.num_heads, self.head_dim)
                query, key, value = qkv.permute(1, 0, 2, 3).unbind(0)
                query = query * cos + rotate_half(query) * sin
                key = key * cos + rotate_half(key) * sin
                query, key, value = (t.transpose(0, 1).unsqueeze(0) for t in (query, key, value))
                attn_output = F.scaled_dot_product_attention(
                    query, key, value, attn_mask=attention_mask, scale=attn.scaling
                )
                attn_output = attn_output.squeeze(0).transpose(0, 1).reshape(num_patches, self.num_heads * self.head_dim)
                hidden_states = hidden_states + attn.proj(attn_output)
                hidden_states = hidden_states + block.mlp(block.norm2(hidden_states))
            return self.merger(hidden_states)

    class LanguageModel(nn.Module):
        """Qwen2VLTextModel and lm_head with the multimodal RoPE, the causal mask and the attention written in the
        forms OpenVINO fuses (literal head counts, direct scaled_dot_product_attention)."""

        def __init__(self, model):
            super().__init__()
            text_model = model.model.language_model
            config = text_model.config
            self.layers = text_model.layers
            self.norm = text_model.norm
            self.lm_head = model.lm_head
            self.register_buffer("inv_freq", text_model.rotary_emb.inv_freq.float().clone(), persistent=False)
            self.attention_scaling = text_model.rotary_emb.attention_scaling
            rope_parameters = getattr(config, "rope_parameters", None) or config.rope_scaling
            self.mrope_section = list(rope_parameters["mrope_section"])
            self.num_heads = config.num_attention_heads
            self.num_kv_heads = config.num_key_value_heads
            self.head_dim = config.hidden_size // config.num_attention_heads

        def multimodal_rope(self, position_ids):
            # Qwen2VLRotaryEmbedding.forward: the angles in the `inv_freq @ position_ids` form keep f32 precision.
            batch = position_ids.shape[1]
            inv_freq = self.inv_freq[None, None, :, None].expand(3, batch, -1, 1)
            freqs = (inv_freq @ position_ids[:, :, None, :].float()).transpose(2, 3)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos, sin = emb.cos() * self.attention_scaling, emb.sin() * self.attention_scaling
            # apply_multimodal_rotary_pos_emb: the temporal, height and width sections of the rotary dimensions take
            # their angles from the matching row of position_ids.
            sections = self.mrope_section * 2
            cos = torch.cat([m[i % 3] for i, m in enumerate(cos.split(sections, dim=-1))], dim=-1).unsqueeze(1)
            sin = torch.cat([m[i % 3] for i, m in enumerate(sin.split(sections, dim=-1))], dim=-1).unsqueeze(1)
            return cos, sin

        def forward(self, inputs_embeds, attention_mask, position_ids, past_key_values):
            batch, seq_len = inputs_embeds.shape[0], inputs_embeds.shape[1]
            past_len = past_key_values[0].shape[-2]
            cos, sin = self.multimodal_rope(position_ids)

            q_positions = torch.arange(seq_len, device=inputs_embeds.device) + past_len
            kv_positions = torch.arange(attention_mask.shape[1], device=inputs_embeds.device)
            causal = kv_positions[None, :] <= q_positions[:, None]
            allowed = causal[None] & attention_mask[:, None, :].bool()
            mask = torch.where(allowed[:, None], 0.0, torch.finfo(torch.float16).min).to(inputs_embeds.dtype)

            presents = []
            hidden_states = inputs_embeds
            for i, layer in enumerate(self.layers):
                attn = layer.self_attn
                residual = hidden_states
                hidden_states = layer.input_layernorm(hidden_states)
                query = attn.q_proj(hidden_states).view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
                key = attn.k_proj(hidden_states).view(batch, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
                value = (
                    attn.v_proj(hidden_states).view(batch, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
                )
                query = query * cos + rotate_half(query) * sin
                key = key * cos + rotate_half(key) * sin
                key = torch.cat([past_key_values[2 * i], key], dim=-2)
                value = torch.cat([past_key_values[2 * i + 1], value], dim=-2)
                presents += [key, value]
                n_rep = self.num_heads // self.num_kv_heads
                attn_output = F.scaled_dot_product_attention(
                    query,
                    repeat_kv(key, batch, self.num_kv_heads, n_rep, self.head_dim),
                    repeat_kv(value, batch, self.num_kv_heads, n_rep, self.head_dim),
                    attn_mask=mask,
                    scale=attn.scaling,
                )
                attn_output = attn_output.transpose(1, 2).reshape(batch, seq_len, self.num_heads * self.head_dim)
                hidden_states = residual + attn.o_proj(attn_output)
                residual = hidden_states
                hidden_states = residual + layer.mlp(layer.post_attention_layernorm(hidden_states))
            logits = self.lm_head(self.norm(hidden_states))
            return (logits, *presents)

    return TextEmbeddings, VisionEmbeddings, VisionEmbeddingsMerger, LanguageModel


@register_exporter
class Qwen2VLExporter(NativeExporter):
    MODEL_TYPE = "qwen2_vl"
    TASKS = ("image-text-to-text",)
    TRANSFORMERS_VERSION = "5.13.0"
    REQUIRES_REMOTE_CODE = False

    def export(self) -> None:
        import torch
        from torch.export import Dim
        from transformers import AutoModelForImageTextToText

        args = self.args
        model_dir = resolve_model_dir(args.model, args.cache_dir, _ALLOW_PATTERNS)
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)

        logger.info(f"Loading {args.model}")
        model, loading_info = AutoModelForImageTextToText.from_pretrained(
            model_dir,
            config=_load_config(model_dir, args.variant),
            dtype=torch.float32,
            attn_implementation="sdpa",
            variant=args.variant,
            output_loading_info=True,
        )
        model.eval()
        _check_loaded_weights(loading_info.get("missing_keys", []))
        TextEmbeddings, VisionEmbeddings, VisionEmbeddingsMerger, LanguageModel = _build_export_modules()
        dynamic = Dim.DYNAMIC
        text_config = model.config.get_text_config()
        vision_config = model.config.vision_config

        compression = weight_compression_config_from_args(args)
        # As in optimum.intel.openvino.quantization.OVQuantizer._construct_pipeline_quantization_config, the requested
        # compression applies to the language model, the other (small) models get int8_sym weights.
        other_compression = INT8_SYM_CONFIG if compression is not None else None

        # Every submodel is compressed and saved right after its conversion to keep the peak memory low.
        logger.info("Exporting the text embeddings model")
        ep = torch_export(
            TextEmbeddings(model.get_input_embeddings()),
            args=(torch.randint(0, 100, (2, 5)),),
            dynamic_shapes={"input_ids": {0: dynamic, 1: dynamic}},
        )
        save_submodel(
            convert_exported_program(ep, ["input_ids"], ["inputs_embeds"]),
            output / "openvino_text_embeddings_model.xml",
            args.weight_format,
            other_compression,
        )

        visual = model.model.visual
        merge_size = vision_config.spatial_merge_size
        # One image of 2x2 merged tokens; the number of patches is a multiple of spatial_merge_size**2.
        num_patches = 4 * merge_size**2
        patch_dim = vision_config.in_channels * vision_config.temporal_patch_size * vision_config.patch_size**2

        logger.info("Exporting the vision embeddings model")
        ep = torch_export(
            VisionEmbeddings(visual.patch_embed),
            args=(torch.rand(num_patches, patch_dim),),
            dynamic_shapes={"hidden_states": {0: dynamic}},
        )
        save_submodel(
            convert_exported_program(ep, ["hidden_states"], ["last_hidden_state"]),
            output / "openvino_vision_embeddings_model.xml",
            args.weight_format,
            other_compression,
        )

        logger.info("Exporting the vision embeddings merger model")
        rotary_dim = vision_config.embed_dim // vision_config.num_heads // 2
        ep = torch_export(
            VisionEmbeddingsMerger(visual, vision_config),
            args=(
                torch.rand(num_patches, vision_config.embed_dim),
                torch.zeros(1, num_patches, num_patches),
                torch.rand(num_patches, rotary_dim),
            ),
            dynamic_shapes={
                "hidden_states": {0: dynamic},
                "attention_mask": {1: dynamic, 2: dynamic},
                "rotary_pos_emb": {0: dynamic},
            },
        )
        save_submodel(
            convert_exported_program(
                ep, ["hidden_states", "attention_mask", "rotary_pos_emb"], ["last_hidden_state"]
            ),
            output / "openvino_vision_embeddings_merger_model.xml",
            args.weight_format,
            other_compression,
        )

        logger.info("Exporting the language model")
        batch, seq_len, past_len = 2, 5, 3
        num_layers = text_config.num_hidden_layers
        head_dim = text_config.hidden_size // text_config.num_attention_heads
        kv_shape = (batch, text_config.num_key_value_heads, past_len, head_dim)
        past_key_values = [torch.rand(kv_shape) for _ in range(2 * num_layers)]
        batch_dim, seq_dim = Dim("batch"), Dim("sequence")
        ep = torch_export(
            LanguageModel(model),
            args=(
                torch.rand(batch, seq_len, text_config.hidden_size),
                torch.ones(batch, past_len + seq_len, dtype=torch.int64),
                torch.arange(past_len, past_len + seq_len).repeat(3, batch, 1),
                past_key_values,
            ),
            # Named dims shared between the inputs: torch.export would otherwise unify the batch / sequence sizes with
            # those of the cache or of position_ids, which SDPAToPagedAttention replaces, and take them from there.
            dynamic_shapes={
                "inputs_embeds": {0: batch_dim, 1: seq_dim},
                "attention_mask": {0: batch_dim, 1: dynamic},
                "position_ids": {1: batch_dim, 2: seq_dim},
                "past_key_values": [{0: batch_dim, 2: dynamic}] * len(past_key_values),
            },
        )
        kv_names = [f"{layer}.{part}" for layer in range(num_layers) for part in ("key", "value")]
        language_model = convert_exported_program(
            ep,
            ["inputs_embeds", "attention_mask", "position_ids"] + [f"past_key_values.{name}" for name in kv_names],
            ["logits"] + [f"present.{name}" for name in kv_names],
            # The batch and sequence sizes come from inputs_embeds, which SDPAToPagedAttention keeps, rather than
            # from attention_mask / position_ids, which it replaces.
            size_input="inputs_embeds",
        )
        make_stateful(language_model)
        del ep, model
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
            convert_tokenizer(model_dir, output, processor_chat_template(model_dir))
        logger.info(f"Model exported to {output}")

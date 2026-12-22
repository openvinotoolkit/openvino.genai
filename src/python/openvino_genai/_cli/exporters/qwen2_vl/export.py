# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Native export of Qwen2-VL image-text-to-text models (Qwen/Qwen2-VL-*, opendatalab/MinerU2.5-*).

The model is split into the four OpenVINO models consumed by ov::genai::VLMPipeline
(src/cpp/src/visual_language/qwen2vl/classes.cpp), with the same layout as optimum-intel exports:

* ``openvino_text_embeddings_model``: ``input_ids`` -> ``inputs_embeds``.
* ``openvino_vision_embeddings_model``: the patch embedding, flattened patches ``hidden_states``
  [patches, channels * temporal_patch_size * patch_size**2] -> ``last_hidden_state`` [patches, embed_dim]. The resize,
  normalization and patch reordering run in ov::genai::VisionEncoderQwen2VL.
* ``openvino_vision_embeddings_merger_model``: the vision transformer blocks and the patch merger, ``hidden_states``
  [patches, embed_dim], ``attention_mask`` [1, patches, patches] (block-diagonal per image / video frame group, 0 or
  -inf) and ``rotary_pos_emb`` [patches, head_dim / 2] -> ``last_hidden_state`` [patches / merge_size**2, hidden].
  The pipeline computes the 2D rotary angles and the mask from the grids (and replaces the mask by ``cu_seq_lens`` when
  the plugin applies the VLSDPA transformation).
* ``openvino_language_model``: the stateful decoder taking ``inputs_embeds``, ``attention_mask``, the multimodal RoPE
  ``position_ids`` [3, batch, sequence] and ``beam_idx``, returning ``logits``.
"""

import gc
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

# Checkpoint files needed for the export, with the weights saved either as safetensors or as PyTorch .bin files.
_ALLOW_PATTERNS = ["*.json", "*.safetensors", "pytorch_model*.bin", "*.jinja", "*.txt"]

_LM_HEAD_WEIGHT = "lm_head.weight"


def _load_model(model_dir: Path, variant: str | None):
    """Loads the checkpoint in f32 and makes sure no weight was randomly initialized.

    Qwen2-VL checkpoints with tied embeddings (e.g. MinerU2.5) store no ``lm_head.weight``. Whether transformers ties it
    depends on which of the top-level and ``text_config`` ``tie_word_embeddings`` flags the installed version reads, and
    when the flags disagree the head can be left randomly initialized. A missing head is therefore tied to the input
    embeddings explicitly, and any other missing weight fails the export instead of producing a broken model.
    """
    import torch
    from transformers import Qwen2VLForConditionalGeneration

    model, loading_info = Qwen2VLForConditionalGeneration.from_pretrained(
        model_dir,
        dtype=torch.float32,
        attn_implementation="sdpa",
        variant=variant,
        output_loading_info=True,
    )
    model.eval()
    missing = set(loading_info.get("missing_keys", ()))
    unexpected = set(loading_info.get("unexpected_keys", ()))
    if missing - {_LM_HEAD_WEIGHT} or unexpected:
        raise RuntimeError(
            f"The checkpoint does not match the Qwen2-VL model: missing weights {sorted(missing)}, unexpected weights "
            f"{sorted(unexpected)}"
        )
    if _LM_HEAD_WEIGHT in missing:
        logger.info("The checkpoint has no lm_head.weight: tying the LM head to the input embeddings")
        model.lm_head.weight = model.get_input_embeddings().weight
    return model


def _mrope_section(text_config) -> list[int]:
    # transformers 4.x keeps the RoPE settings in `rope_scaling`, 5.x in `rope_parameters`.
    for name in ("rope_scaling", "rope_parameters"):
        rope = getattr(text_config, name, None)
        if rope and "mrope_section" in rope:
            return list(rope["mrope_section"])
    raise ValueError("The Qwen2-VL text config has no `mrope_section`")


def _build_export_modules():
    import torch
    import torch.nn.functional as F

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

    class TextEmbeddings(torch.nn.Module):
        def __init__(self, embed_tokens):
            super().__init__()
            self.embed_tokens = embed_tokens

        def forward(self, input_ids):
            return self.embed_tokens(input_ids)

    class VisionEmbeddings(torch.nn.Module):
        def __init__(self, patch_embed):
            super().__init__()
            self.patch_embed = patch_embed

        def forward(self, hidden_states):
            return self.patch_embed(hidden_states)

    class VisionEmbeddingsMerger(torch.nn.Module):
        """Vision blocks and patch merger with the attention mask and the rotary angles as inputs.

        Same math as Qwen2VisionTransformerPretrainedModel.forward after the patch embedding: the per-image attention
        of transformers (a loop over cu_seqlens) is one masked scaled_dot_product_attention, the form the VLSDPA
        transformation of OpenVINO plugins recognizes.
        """

        def __init__(self, visual, num_heads: int, embed_dim: int):
            super().__init__()
            self.blocks = visual.blocks
            self.merger = visual.merger
            self.num_heads = num_heads
            self.head_dim = embed_dim // num_heads
            self.embed_dim = embed_dim

        def forward(self, hidden_states, attention_mask, rotary_pos_emb):
            emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
            cos, sin = emb.cos().unsqueeze(-2), emb.sin().unsqueeze(-2)
            for block in self.blocks:
                attn = block.attn
                x = block.norm1(hidden_states)
                seq_len = x.shape[0]
                query, key, value = (
                    attn.qkv(x).reshape(seq_len, 3, self.num_heads, self.head_dim).permute(1, 0, 2, 3).unbind(0)
                )
                query = query * cos + rotate_half(query) * sin
                key = key * cos + rotate_half(key) * sin
                attn_output = F.scaled_dot_product_attention(
                    query.transpose(0, 1), key.transpose(0, 1), value.transpose(0, 1), attention_mask
                )
                attn_output = attn_output.transpose(0, 1).reshape(seq_len, self.embed_dim)
                hidden_states = hidden_states + attn.proj(attn_output)
                hidden_states = hidden_states + block.mlp(block.norm2(hidden_states))
            return self.merger(hidden_states)

    class LanguageModel(torch.nn.Module):
        """Qwen2-VL decoder with multimodal RoPE and a flat KV cache, in the canonical form OpenVINO fuses.

        The decoder layers are written out (projections, RoPE, scaled_dot_product_attention) with literal head counts,
        so the head dimensions stay static, and the causal mask and the KV positions are built from ``attention_mask``
        and the past length, the forms the SDPAToPagedAttention transformation recognizes.
        """

        def __init__(self, model, text_config, mrope_section: list[int]):
            super().__init__()
            self.model = model.model
            self.lm_head = model.lm_head
            text_model = model.model.language_model
            self.layers = text_model.layers
            self.norm = text_model.norm
            self.register_buffer("inv_freq", text_model.rotary_emb.inv_freq.detach().clone().float(), persistent=False)
            self.attention_scaling = float(text_model.rotary_emb.attention_scaling)
            self.mrope_section = mrope_section * 2
            self.num_heads = text_config.num_attention_heads
            self.num_kv_heads = text_config.num_key_value_heads
            self.head_dim = text_config.hidden_size // text_config.num_attention_heads
            self.scaling = self.head_dim**-0.5

        def rotary_embeddings(self, position_ids):
            # Qwen2VLRotaryEmbedding: angles in the HF matmul form, then apply_multimodal_rotary_pos_emb's section
            # selection of the temporal / height / width angles.
            batch = position_ids.shape[1]
            inv_freq_expanded = self.inv_freq[None, None, :, None].expand(3, batch, -1, 1)
            position_ids_expanded = position_ids[:, :, None, :].float()
            freqs = (inv_freq_expanded @ position_ids_expanded).transpose(2, 3)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling
            cos = torch.cat([m[i % 3] for i, m in enumerate(cos.split(self.mrope_section, dim=-1))], dim=-1)
            sin = torch.cat([m[i % 3] for i, m in enumerate(sin.split(self.mrope_section, dim=-1))], dim=-1)
            return cos.unsqueeze(1), sin.unsqueeze(1)

        def forward(self, inputs_embeds, attention_mask, position_ids, past_key_values):
            batch, seq_len = inputs_embeds.shape[:2]
            past_len = past_key_values[0].shape[-2]
            cos, sin = self.rotary_embeddings(position_ids)

            q_positions = torch.arange(seq_len, device=inputs_embeds.device) + past_len
            kv_positions = torch.arange(attention_mask.shape[1], device=inputs_embeds.device)
            causal = kv_positions[None, :] <= q_positions[:, None]
            allowed = causal[None, None] & attention_mask[:, None, None, :].bool()
            mask = torch.where(allowed, 0.0, torch.finfo(torch.float16).min).to(inputs_embeds.dtype)

            hidden_states = inputs_embeds
            present = []
            for layer_idx, layer in enumerate(self.layers):
                attn = layer.self_attn
                x = layer.input_layernorm(hidden_states)
                query = attn.q_proj(x).view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
                key = attn.k_proj(x).view(batch, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
                value = attn.v_proj(x).view(batch, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
                query = query * cos + rotate_half(query) * sin
                key = key * cos + rotate_half(key) * sin
                key = torch.cat([past_key_values[2 * layer_idx], key], dim=-2)
                value = torch.cat([past_key_values[2 * layer_idx + 1], value], dim=-2)
                present += [key, value]
                n_rep = self.num_heads // self.num_kv_heads
                attn_output = F.scaled_dot_product_attention(
                    query, repeat_kv(key, n_rep), repeat_kv(value, n_rep), attn_mask=mask, scale=self.scaling
                )
                attn_output = attn_output.transpose(1, 2).reshape(batch, seq_len, self.num_heads * self.head_dim)
                hidden_states = hidden_states + attn.o_proj(attn_output)
                hidden_states = hidden_states + layer.mlp(layer.post_attention_layernorm(hidden_states))
            logits = self.lm_head(self.norm(hidden_states))
            return (logits, *present)

    return TextEmbeddings, VisionEmbeddings, VisionEmbeddingsMerger, LanguageModel


def _check_supported(config, text_config) -> None:
    layer_types = getattr(text_config, "layer_types", None) or []
    if getattr(text_config, "use_sliding_window", False) or "sliding_attention" in layer_types:
        raise NotImplementedError("Qwen2-VL models with sliding window attention are not supported by genai-cli yet")
    rope_type = None
    for name in ("rope_scaling", "rope_parameters"):
        rope = getattr(text_config, name, None)
        if rope:
            rope_type = rope.get("rope_type", rope.get("type"))
            break
    if rope_type not in (None, "default", "mrope"):
        raise NotImplementedError(f"Qwen2-VL models with `{rope_type}` RoPE are not supported by genai-cli yet")


@register_exporter
class Qwen2VLExporter(NativeExporter):
    MODEL_TYPE = "qwen2_vl"
    TASKS = ("image-text-to-text",)
    # The version the export was verified with (opendatalab/MinerU2.5-Pro-2604-1.2B is saved with it); it reads the
    # tied embeddings of these checkpoints from text_config.
    TRANSFORMERS_VERSION = "4.57.6"

    def export(self) -> None:
        import torch
        from torch.export import Dim

        args = self.args
        model_dir = resolve_model_dir(args.model, args.cache_dir, _ALLOW_PATTERNS)
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)

        logger.info(f"Loading {args.model}")
        model = _load_model(model_dir, args.variant)
        text_config = model.config.text_config
        vision_config = model.config.vision_config
        _check_supported(model.config, text_config)
        TextEmbeddings, VisionEmbeddings, VisionEmbeddingsMerger, LanguageModel = _build_export_modules()
        dynamic = Dim.DYNAMIC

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
        num_patches = 4 * vision_config.spatial_merge_size**2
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
        vision_head_dim = vision_config.embed_dim // vision_config.num_heads
        ep = torch_export(
            VisionEmbeddingsMerger(visual, vision_config.num_heads, vision_config.embed_dim),
            args=(
                torch.rand(num_patches, vision_config.embed_dim),
                torch.zeros(1, num_patches, num_patches),
                torch.rand(num_patches, vision_head_dim // 2),
            ),
            dynamic_shapes={
                "hidden_states": {0: dynamic},
                "attention_mask": {1: dynamic, 2: dynamic},
                "rotary_pos_emb": {0: dynamic},
            },
        )
        save_submodel(
            convert_exported_program(ep, ["hidden_states", "attention_mask", "rotary_pos_emb"], ["last_hidden_state"]),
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
        ep = torch_export(
            LanguageModel(model, text_config, _mrope_section(text_config)),
            args=(
                torch.rand(batch, seq_len, text_config.hidden_size),
                torch.ones(batch, past_len + seq_len, dtype=torch.int64),
                torch.arange(past_len, past_len + seq_len).repeat(3, batch, 1),
                past_key_values,
            ),
            dynamic_shapes={
                "inputs_embeds": {0: dynamic, 1: dynamic},
                "attention_mask": {0: dynamic, 1: dynamic},
                "position_ids": {1: dynamic, 2: dynamic},
                "past_key_values": [{0: dynamic, 2: dynamic}] * len(past_key_values),
            },
        )
        kv_names = [f"{layer}.{part}" for layer in range(num_layers) for part in ("key", "value")]
        language_model = convert_exported_program(
            ep,
            ["inputs_embeds", "attention_mask", "position_ids"] + [f"past_key_values.{name}" for name in kv_names],
            ["logits"] + [f"present.{name}" for name in kv_names],
            # The batch and sequence sizes are read from inputs_embeds, which SDPAToPagedAttention keeps (it removes
            # the attention mask and the KV cache inputs).
            size_source="inputs_embeds",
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

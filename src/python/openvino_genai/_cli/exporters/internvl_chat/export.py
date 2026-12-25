# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Native export of InternVL image-text-to-text models in the ``internvl_chat`` format (OpenGVLab/InternVL3_5-1B).

The checkpoint is loaded without its remote code: the InternViT vision tower is rebuilt from modeling.py and the
language model is the native transformers class named by ``llm_config.architectures`` (Qwen3, Qwen2 or Llama). The
model is split into the three OpenVINO models consumed by ov::genai::VLMPipeline
(src/cpp/src/visual_language/internvl_chat/classes.cpp):

* ``openvino_text_embeddings_model``: ``input_ids`` -> ``inputs_embeds``.
* ``openvino_vision_embeddings_model``: ``pixel_values`` [tiles, 3, image_size, image_size] -> ``last_hidden_state``
  [tiles, image tokens, hidden] (InternViT, pixel shuffle and the ``mlp1`` projector, as
  ``InternVLChatModel.extract_feature``). The dynamic tiling runs in ov::genai::VisionEncoderInternVLChat::encode.
* ``openvino_language_model``: the stateful decoder taking ``inputs_embeds``, ``attention_mask``, ``position_ids`` and
  ``beam_idx`` -> ``logits``.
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

# Checkpoint files needed for the export, with the weights saved either as safetensors or as PyTorch .bin files.
_ALLOW_PATTERNS = ["*.json", "*.safetensors", "pytorch_model*.bin", "*.py", "*.jinja", "*.txt"]

# Language models of internvl_chat checkpoints that transformers implements natively, with a dense decoder whose
# layers have the q/k/v/o and gate/up/down projections handled by _LanguageModel.
_SUPPORTED_LLM_ARCHITECTURES = ("Qwen3ForCausalLM", "Qwen2ForCausalLM", "LlamaForCausalLM")


def _processor_chat_template(model_dir: Path) -> str | None:
    if (model_dir / "chat_template.jinja").is_file():
        return (model_dir / "chat_template.jinja").read_text(encoding="utf-8")
    if (model_dir / "chat_template.json").is_file():
        return json.loads((model_dir / "chat_template.json").read_text(encoding="utf-8")).get("chat_template")
    return None


def _weight_files(model_dir: Path, variant: str | None) -> list[Path]:
    """The weight files of a checkpoint saved by save_pretrained (sharded or not, safetensors or .bin)."""
    suffix = f".{variant}" if variant else ""
    for weights, index in (
        (f"model{suffix}.safetensors", f"model.safetensors.index{suffix}.json"),
        (f"pytorch_model{suffix}.bin", f"pytorch_model.bin.index{suffix}.json"),
    ):
        if (model_dir / weights).is_file():
            return [model_dir / weights]
        if (model_dir / index).is_file():
            weight_map = json.loads((model_dir / index).read_text(encoding="utf-8"))["weight_map"]
            return [model_dir / name for name in sorted(set(weight_map.values()))]
    raise FileNotFoundError(f"No model{suffix}.safetensors or pytorch_model{suffix}.bin weights found in {model_dir}")


def _load_state_dict(model_dir: Path, variant: str | None) -> dict:
    import torch
    from safetensors.torch import load_file

    state_dict = {}
    for path in _weight_files(model_dir, variant):
        if path.suffix == ".safetensors":
            state_dict.update(load_file(path))
        else:
            state_dict.update(torch.load(path, map_location="cpu", weights_only=True))
    return state_dict


def _take(state_dict: dict, prefix: str) -> dict:
    """Removes the entries under ``prefix`` from ``state_dict`` and returns them in fp32 without the prefix."""
    import torch

    keys = [key for key in state_dict if key.startswith(prefix)]
    return {key[len(prefix) :]: state_dict.pop(key).to(torch.float32) for key in keys}


def _load_language_model(llm_config: dict, weights: dict):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    architecture = (llm_config.get("architectures") or [None])[0]
    if architecture not in _SUPPORTED_LLM_ARCHITECTURES:
        raise ValueError(
            f"The internvl_chat language model `{architecture}` is not supported by the native genai-cli exporter, "
            f"supported: {', '.join(_SUPPORTED_LLM_ARCHITECTURES)}."
        )
    if llm_config.get("use_sliding_window"):
        raise ValueError("internvl_chat language models with sliding window attention are not supported yet.")
    config_dict = {key: value for key, value in llm_config.items() if key not in ("architectures", "model_type")}
    config_dict.pop("torch_dtype", None)
    config_dict.pop("dtype", None)
    # The remote-code InternVLChatModel keeps the checkpoint's lm_head even when llm_config asks for tied embeddings
    # (verified with transformers 4.52.1), so the weights are only tied when the checkpoint has no lm_head. Tied
    # weights share one parameter: loading both would overwrite the input embeddings with lm_head.
    config_dict["tie_word_embeddings"] = "lm_head.weight" not in weights
    config = AutoConfig.for_model(llm_config["model_type"], **config_dict)
    config.architectures = [architecture]
    language_model = AutoModelForCausalLM.from_config(config)
    missing, unexpected = language_model.load_state_dict(weights, strict=False)
    if config.tie_word_embeddings:
        missing = [key for key in missing if key != "lm_head.weight"]
        language_model.tie_weights()
    if missing or unexpected:
        raise RuntimeError(f"Language model weights do not match: missing {missing}, unexpected {unexpected}")
    return language_model.to(torch.float32).eval()


def _build_export_modules():
    import torch
    import torch.nn.functional as F

    class TextEmbeddings(torch.nn.Module):
        def __init__(self, embedding):
            super().__init__()
            self.embedding = embedding

        def forward(self, input_ids):
            return self.embedding(input_ids)

    def rotate_half(x):
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    # The batch size is never read from a tensor shape below: torch.export would bind it to one of the inputs sharing
    # it, possibly attention_mask, which the SDPA -> PagedAttention transformation removes.
    def repeat_kv(x, n_rep: int):
        if n_rep == 1:
            return x
        return x[:, :, None, :, :].expand(-1, -1, n_rep, -1, -1).flatten(1, 2)

    class LanguageModel(torch.nn.Module):
        """The decoder of a native transformers Qwen3 / Qwen2 / Llama causal LM, in the canonical form with literal
        head counts, the HF RoPE form and a direct scaled_dot_product_attention call."""

        def __init__(self, causal_lm):
            super().__init__()
            config = causal_lm.config
            self.layers = causal_lm.model.layers
            self.norm = causal_lm.model.norm
            self.lm_head = causal_lm.lm_head
            rotary_emb = causal_lm.model.rotary_emb
            self.register_buffer("inv_freq", rotary_emb.inv_freq.detach().float().clone(), persistent=False)
            self.attention_scaling = float(getattr(rotary_emb, "attention_scaling", 1.0))
            self.num_heads = config.num_attention_heads
            self.num_kv_heads = config.num_key_value_heads
            self.head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
            self.scaling = self.head_dim**-0.5

        def attention(self, attn, hidden_states, cos, sin, mask, past_key, past_value):
            query = attn.q_proj(hidden_states).unflatten(-1, (self.num_heads, self.head_dim))
            key = attn.k_proj(hidden_states).unflatten(-1, (self.num_kv_heads, self.head_dim))
            value = attn.v_proj(hidden_states).unflatten(-1, (self.num_kv_heads, self.head_dim))
            if hasattr(attn, "q_norm"):  # Qwen3 normalizes the heads of the queries and keys
                query, key = attn.q_norm(query), attn.k_norm(key)
            query, key, value = query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
            query = query * cos + rotate_half(query) * sin
            key = key * cos + rotate_half(key) * sin
            key = torch.cat([past_key, key], dim=-2)
            value = torch.cat([past_value, value], dim=-2)
            n_rep = self.num_heads // self.num_kv_heads
            attn_output = F.scaled_dot_product_attention(
                query, repeat_kv(key, n_rep), repeat_kv(value, n_rep), attn_mask=mask, scale=self.scaling
            )
            attn_output = attn_output.transpose(1, 2).flatten(2)
            return attn.o_proj(attn_output), key, value

        def forward(self, inputs_embeds, attention_mask, position_ids, past_key_values):
            seq_len = inputs_embeds.shape[1]
            past_len = past_key_values[0].shape[-2]

            # Causal attention over the cache and the new tokens, restricted to the attended (not padding) positions.
            q_positions = torch.arange(seq_len, device=inputs_embeds.device) + past_len
            kv_positions = torch.arange(attention_mask.shape[1], device=inputs_embeds.device)
            causal = kv_positions[None, :] <= q_positions[:, None]
            allowed = causal[None] & attention_mask[:, None, :].bool()
            mask = torch.where(allowed[:, None], 0.0, torch.finfo(torch.float16).min).to(inputs_embeds.dtype)

            # RoPE in the transformers form (inv_freq @ position_ids in f32), which OpenVINO plugins fuse.
            freqs = (self.inv_freq[None, :, None] @ position_ids[:, None, :].float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = (emb.cos() * self.attention_scaling).to(inputs_embeds.dtype).unsqueeze(1)
            sin = (emb.sin() * self.attention_scaling).to(inputs_embeds.dtype).unsqueeze(1)

            hidden_states = inputs_embeds
            present = []
            for idx, layer in enumerate(self.layers):
                residual = hidden_states
                attn_output, key, value = self.attention(
                    layer.self_attn,
                    layer.input_layernorm(hidden_states),
                    cos,
                    sin,
                    mask,
                    past_key_values[2 * idx],
                    past_key_values[2 * idx + 1],
                )
                hidden_states = residual + attn_output
                hidden_states = hidden_states + layer.mlp(layer.post_attention_layernorm(hidden_states))
                present += [key, value]
            logits = self.lm_head(self.norm(hidden_states))
            return (logits, *present)

    return TextEmbeddings, LanguageModel


@register_exporter
class InternVLChatExporter(NativeExporter):
    MODEL_TYPE = "internvl_chat"
    TASKS = ("image-text-to-text",)
    # The export itself only needs a transformers version with the native language model classes (Qwen3: >= 4.51).
    # 4.52.1 is the version the remote code of the checkpoints (the reference of the exported models) is verified with.
    TRANSFORMERS_VERSION = "4.52.1"
    REQUIRES_REMOTE_CODE = False

    @classmethod
    def supports_config(cls, config: dict) -> bool:
        # Other language models (InternLM2, Phi-3 remote code, Qwen3-MoE...) are left to optimum-intel.
        llm_config = config.get("llm_config") or {}
        return (llm_config.get("architectures") or [None])[0] in _SUPPORTED_LLM_ARCHITECTURES and not llm_config.get(
            "use_sliding_window"
        )

    def export(self) -> None:
        import torch
        from torch.export import Dim

        from openvino_genai._cli.exporters.internvl_chat.modeling import InternVLVisionEmbeddings

        args = self.args
        model_dir = resolve_model_dir(args.model, args.cache_dir, _ALLOW_PATTERNS)
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)
        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        llm_config = config["llm_config"]

        logger.info(f"Loading {args.model}")
        state_dict = _load_state_dict(model_dir, args.variant)
        language_model = _load_language_model(llm_config, _take(state_dict, "language_model."))
        vision = InternVLVisionEmbeddings(config, language_model.config.hidden_size)
        vision_weights = {
            key: state_dict.pop(key).to(torch.float32)
            for key in list(state_dict)
            if key.startswith(("vision_model.", "mlp1."))
        }
        if state_dict:
            raise RuntimeError(f"Unexpected weights in {args.model}: {sorted(state_dict)}")
        vision.load_state_dict(vision_weights, strict=True)
        vision.prepare_for_export()
        vision.eval()
        del state_dict, vision_weights
        gc.collect()

        TextEmbeddings, LanguageModel = _build_export_modules()
        dynamic = Dim.DYNAMIC
        compression = weight_compression_config_from_args(args)
        # As in optimum.intel.openvino.quantization.OVQuantizer._construct_pipeline_quantization_config, the requested
        # compression applies to the language model, the other (small) models get int8_sym weights.
        other_compression = INT8_SYM_CONFIG if compression is not None else None

        logger.info("Exporting the text embeddings model")
        ep = torch_export(
            TextEmbeddings(language_model.get_input_embeddings()),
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
        ep = torch_export(
            vision,
            args=(torch.rand(2, 3, vision.image_size, vision.image_size),),
            dynamic_shapes={"pixel_values": {0: dynamic}},
        )
        save_submodel(
            convert_exported_program(ep, ["pixel_values"], ["last_hidden_state"]),
            output / "openvino_vision_embeddings_model.xml",
            args.weight_format,
            other_compression,
        )
        del ep, vision
        gc.collect()

        logger.info("Exporting the language model")
        decoder = LanguageModel(language_model).eval()
        batch, seq_len, past_len = 2, 5, 3
        num_layers = len(decoder.layers)
        kv_shape = (batch, decoder.num_kv_heads, past_len, decoder.head_dim)
        past_key_values = [torch.rand(kv_shape) for _ in range(2 * num_layers)]
        ep = torch_export(
            decoder,
            args=(
                torch.rand(batch, seq_len, language_model.config.hidden_size),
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
        ov_language_model = convert_exported_program(
            ep,
            ["inputs_embeds", "attention_mask", "position_ids"] + [f"past_key_values.{name}" for name in kv_names],
            ["logits"] + [f"present.{name}" for name in kv_names],
        )
        make_stateful(ov_language_model)
        del ep, decoder, language_model
        gc.collect()

        # As in optimum.exporters.openvino.__main__._main_quantize, the language model is compressed in a second pass:
        # the converted floating-point model is saved and read back, so its weights are memory-mapped from disk instead
        # of staying in process memory next to the compressed weights.
        lm_path = output / "openvino_language_model.xml"
        language_compression = resolve_compression(ov_language_model, args.weight_format, compression)
        if language_compression is None:
            save_submodel(ov_language_model, lm_path, args.weight_format, None)
            del ov_language_model
        else:
            with tempfile.TemporaryDirectory(dir=output, prefix=".genai_cli_") as tmp_dir:
                tmp_path = Path(tmp_dir) / lm_path.name
                ov.save_model(ov_language_model, tmp_path, compress_to_fp16=False)
                del ov_language_model
                gc.collect()
                save_submodel(ov.Core().read_model(tmp_path), lm_path, args.weight_format, language_compression)
        gc.collect()

        copy_model_files(model_dir, output)
        if not args.disable_convert_tokenizer:
            convert_tokenizer(model_dir, output, _processor_chat_template(model_dir))
        logger.info(f"Model exported to {output}")

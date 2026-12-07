# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Native export of InternVL image-text-to-text checkpoints in the remote-code ``internvl_chat`` format
(e.g. OpenGVLab/InternVL3_5-1B).

No remote code is run: the checkpoint weights are loaded into the native transformers InternVL classes
(``InternVLVisionModel``, ``InternVLMultiModalProjector``) and the native language model class named in ``llm_config``.
The model is split into the three OpenVINO models consumed by ov::genai::VLMPipeline
(src/cpp/src/visual_language/internvl_chat/classes.cpp):

* ``openvino_text_embeddings_model``: ``input_ids`` -> ``inputs_embeds``.
* ``openvino_vision_embeddings_model``: ``pixel_values`` [tiles, 3, image_size, image_size] -> ``last_hidden_state``
  [tiles, image tokens, hidden]: the vision transformer, the pixel shuffle and the ``mlp1`` projector, as the remote
  code's ``InternVLChatModel.extract_feature``. The tiling of images runs in ov::genai::VisionEncoderInternVLChat.
* ``openvino_language_model``: the stateful decoder taking ``inputs_embeds``, ``attention_mask``, ``position_ids`` and
  ``beam_idx``.
"""

import gc
import json
import logging
import re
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

# Checkpoint files needed for the export: configs, tokenizer and weights saved either as safetensors or as PyTorch .bin
# files. The export does not run the remote code (*.py), but it is copied next to the IRs: the copied config.json refers
# to it through auto_map, so loading the exported model config (e.g. by optimum-intel, WWB or llm_bench) requires it.
_ALLOW_PATTERNS = ["*.json", "*.safetensors", "pytorch_model*.bin", "*.py", "*.jinja", "*.txt"]

# Language models of internvl_chat checkpoints (llm_config.architectures) the exporter is verified with. Checkpoints
# with other language models (InternLM2, Llama, Qwen2, Qwen3-MoE) are exported by optimum-intel.
_SUPPORTED_LANGUAGE_MODELS = ("Qwen3ForCausalLM",)

# Renaming of the remote-code InternViT / projector weights to the native transformers InternVL ones, as in
# transformers' convert_internvl_weights_to_hf.py. The fused qkv projection is split separately.
_VISION_KEY_RENAMES = (
    (r"^vision_model\.embeddings\.class_embedding$", "model.vision_tower.embeddings.cls_token"),
    (r"^vision_model\.embeddings\.patch_embedding\.", "model.vision_tower.embeddings.patch_embeddings.projection."),
    (r"^vision_model\.embeddings\.position_embedding$", "model.vision_tower.embeddings.position_embeddings"),
    (r"^vision_model\.encoder\.layers\.(\d+)\.attn\.proj\.", r"model.vision_tower.encoder.layer.\1.attention.projection_layer."),
    (r"^vision_model\.encoder\.layers\.(\d+)\.attn\.q_norm\.", r"model.vision_tower.encoder.layer.\1.attention.q_norm."),
    (r"^vision_model\.encoder\.layers\.(\d+)\.attn\.k_norm\.", r"model.vision_tower.encoder.layer.\1.attention.k_norm."),
    (r"^vision_model\.encoder\.layers\.(\d+)\.ls1$", r"model.vision_tower.encoder.layer.\1.lambda_1"),
    (r"^vision_model\.encoder\.layers\.(\d+)\.ls2$", r"model.vision_tower.encoder.layer.\1.lambda_2"),
    (r"^vision_model\.encoder\.layers\.(\d+)\.norm1\.", r"model.vision_tower.encoder.layer.\1.layernorm_before."),
    (r"^vision_model\.encoder\.layers\.(\d+)\.norm2\.", r"model.vision_tower.encoder.layer.\1.layernorm_after."),
    (r"^vision_model\.encoder\.layers\.(\d+)\.mlp\.", r"model.vision_tower.encoder.layer.\1.mlp."),
    (r"^mlp1\.0\.", "model.multi_modal_projector.layer_norm."),
    (r"^mlp1\.1\.", "model.multi_modal_projector.linear_1."),
    (r"^mlp1\.3\.", "model.multi_modal_projector.linear_2."),
    (r"^language_model\.model\.", "model.language_model."),
    (r"^language_model\.lm_head\.", "lm_head."),
)
_QKV_KEY = re.compile(r"^vision_model\.encoder\.layers\.(\d+)\.attn\.qkv\.(weight|bias)$")


def _processor_chat_template(model_dir: Path) -> str | None:
    if (model_dir / "chat_template.jinja").is_file():
        return (model_dir / "chat_template.jinja").read_text(encoding="utf-8")
    if (model_dir / "chat_template.json").is_file():
        return json.loads((model_dir / "chat_template.json").read_text(encoding="utf-8")).get("chat_template")
    return None


def unsupported_config_reason(config: dict) -> str | None:
    """Why the native exporter cannot convert an internvl_chat ``config.json``, None when it can."""
    llm_config = config.get("llm_config") or {}
    architecture = (llm_config.get("architectures") or [None])[0]
    if architecture not in _SUPPORTED_LANGUAGE_MODELS:
        return f"language model {architecture}"
    if config.get("ps_version", "v1") != "v2":
        return f"pixel shuffle version {config.get('ps_version', 'v1')}"
    if config.get("select_layer", -1) != -1:
        return f"vision feature layer {config.get('select_layer')}"
    return None


def native_config(config: dict):
    """The native transformers InternVLConfig equivalent to an internvl_chat ``config.json``."""
    from transformers import InternVLConfig

    vision = config["vision_config"]
    image_size = config.get("force_image_size") or vision["image_size"]
    vision_config = {
        "hidden_size": vision["hidden_size"],
        "num_attention_heads": vision["num_attention_heads"],
        "intermediate_size": vision["intermediate_size"],
        "num_hidden_layers": vision["num_hidden_layers"],
        "hidden_act": vision.get("hidden_act", "gelu"),
        "norm_type": vision.get("norm_type", "rms_norm"),
        "layer_norm_eps": vision.get("layer_norm_eps", 1e-6),
        "attention_bias": vision.get("qkv_bias", False),
        "use_qk_norm": vision.get("qk_normalization", False),
        "image_size": [image_size, image_size],
        "patch_size": [vision["patch_size"], vision["patch_size"]],
        "num_channels": vision.get("num_channels", 3),
        "attention_dropout": 0.0,
        "projection_dropout": 0.0,
        "hidden_dropout_prob": 0.0,
        "use_absolute_position_embeddings": True,
        "use_mask_token": False,
        # The remote-code InternVisionModel has no final layer norm.
        "use_mean_pooling": True,
    }
    text_config = {k: v for k, v in config["llm_config"].items() if k not in ("auto_map", "_name_or_path")}
    return InternVLConfig(
        vision_config=vision_config,
        text_config=text_config,
        downsample_ratio=config.get("downsample_ratio", 0.5),
        projector_hidden_act="gelu",
        vision_feature_layer=-1,
        vision_feature_select_strategy="default",
        tie_word_embeddings=text_config.get("tie_word_embeddings", False),
    )


def convert_state_dict(state_dict: dict) -> dict:
    """Renames the weights of an internvl_chat checkpoint to the native InternVLForConditionalGeneration ones."""
    converted = {}
    for key, value in state_dict.items():
        qkv = _QKV_KEY.match(key)
        if qkv is not None:
            layer, kind = qkv.groups()
            # The fused projection is laid out as [q; k; v] (remote InternAttention reshapes it to (3, heads, dim)).
            for name, part in zip(("q_proj", "k_proj", "v_proj"), value.chunk(3, dim=0)):
                converted[f"model.vision_tower.encoder.layer.{layer}.attention.{name}.{kind}"] = part
            continue
        for pattern, replacement in _VISION_KEY_RENAMES:
            new_key, count = re.subn(pattern, replacement, key)
            if count:
                converted[new_key] = value
                break
        else:
            raise ValueError(f"Unexpected weight `{key}` in the internvl_chat checkpoint")
    return converted


def _weight_files(model_dir: Path, variant: str | None) -> list[Path]:
    """The weight files of a checkpoint saved by save_pretrained: sharded or not, safetensors or PyTorch .bin."""
    for name in ("model", "pytorch_model"):
        suffix = ".safetensors" if name == "model" else ".bin"
        stem = f"{name}.{variant}" if variant else name
        index = model_dir / f"{stem}{suffix}.index.json"
        if index.is_file():
            weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
            return [model_dir / file for file in sorted(set(weight_map.values()))]
        single = model_dir / f"{stem}{suffix}"
        if single.is_file():
            return [single]
    raise FileNotFoundError(f"No {'`' + variant + '` variant ' if variant else ''}weights found in {model_dir}")


def _load_state_dict(model_dir: Path, variant: str | None) -> dict:
    import torch
    from safetensors.torch import load_file

    state_dict = {}
    for path in _weight_files(model_dir, variant):
        if path.suffix == ".safetensors":
            state_dict.update(load_file(path))
        else:
            state_dict.update(torch.load(path, map_location="cpu", weights_only=True))
    return {key: value.to(torch.float32) for key, value in state_dict.items()}


def load_native_model(model_dir: Path, config: dict, variant: str | None = None):
    """InternVLForConditionalGeneration with the fp32 weights of an internvl_chat checkpoint."""
    import torch
    from transformers import InternVLForConditionalGeneration

    hf_config = native_config(config)
    hf_config._attn_implementation = "sdpa"
    hf_config.text_config._attn_implementation = "sdpa"
    hf_config.vision_config._attn_implementation = "sdpa"
    state_dict = convert_state_dict(_load_state_dict(model_dir, variant))
    with torch.device("meta"):
        model = InternVLForConditionalGeneration(hf_config)
    missing, unexpected = model.load_state_dict(state_dict, strict=False, assign=True)
    if hf_config.tie_word_embeddings and "lm_head.weight" in missing:
        model.lm_head.weight = model.model.language_model.embed_tokens.weight
        missing.remove("lm_head.weight")
    if missing or unexpected:
        raise ValueError(f"Cannot load the internvl_chat checkpoint: missing {missing}, unexpected {unexpected}")
    # Non-persistent buffers (the RoPE frequencies) are not in the checkpoint: recreate the rotary embedding on CPU.
    language_model = model.model.language_model
    language_model.rotary_emb = type(language_model.rotary_emb)(config=hf_config.text_config)
    for name, buffer in model.named_buffers():
        if buffer.is_meta:
            raise ValueError(f"Buffer `{name}` was not initialized")
    return model.eval()


def _batch_size_from_inputs_embeds(ov_model: ov.Model) -> None:
    """Makes the graph read the batch size from ``inputs_embeds`` instead of ``attention_mask``.

    torch.export unifies the batch dimensions of the inputs into one symbol and may read it from ``attention_mask``,
    also in the head reshapes of the attention blocks. SDPAToPagedAttention removes ``attention_mask``, and the model
    would then reference an undeclared parameter, so every ``Gather(ShapeOf(attention_mask), 0)`` is replaced.
    """
    import numpy as np
    from openvino import opset13

    embeds = ov_model.input("inputs_embeds")
    mask = ov_model.input("attention_mask")
    for mask_target in list(mask.get_node().output(0).get_target_inputs()):
        shape_of = mask_target.get_node()
        if shape_of.get_type_name() != "ShapeOf":
            continue
        for shape_target in list(shape_of.output(0).get_target_inputs()):
            gather = shape_target.get_node()
            if gather.get_type_name() != "Gather":
                continue
            indices, axis = (gather.input_value(i).get_node() for i in (1, 2))
            if indices.get_type_name() != "Constant" or axis.get_type_name() != "Constant":
                continue
            if int(np.asarray(axis.get_data()).item()) != 0 or np.any(np.asarray(indices.get_data()) != 0):
                continue
            embeds_shape = opset13.shape_of(embeds, output_type=shape_of.get_output_element_type(0))
            batch = opset13.gather(embeds_shape, gather.input_value(1), gather.input_value(2))
            gather.output(0).replace(batch.output(0))
    ov_model.validate_nodes_and_infer_types()


def _build_export_modules():
    import torch

    class TextEmbeddings(torch.nn.Module):
        def __init__(self, embedding):
            super().__init__()
            self.embedding = embedding

        def forward(self, input_ids):
            return self.embedding(input_ids)

    class VisionEmbeddings(torch.nn.Module):
        """The vision transformer, pixel shuffle and projector (InternVLChatModel.extract_feature)."""

        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, pixel_values):
            features = self.model.get_image_features(
                pixel_values=pixel_values, vision_feature_layer=-1, vision_feature_select_strategy="default"
            )
            # transformers 5 returns the projected features as the pooler output of the vision tower outputs.
            return getattr(features, "pooler_output", features)

    class KVCache:
        """Minimal cache built from the flat past key/value inputs; collects the updated tensors as outputs."""

        def __init__(self, keys: list[torch.Tensor], values: list[torch.Tensor]):
            self.keys = list(keys)
            self.values = list(values)

        def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
            self.keys[layer_idx] = torch.cat([self.keys[layer_idx], key_states], dim=-2)
            self.values[layer_idx] = torch.cat([self.values[layer_idx], value_states], dim=-2)
            return self.keys[layer_idx], self.values[layer_idx]

        def get_seq_length(self, layer_idx: int = 0) -> int:
            return self.keys[layer_idx].shape[-2]

    class LanguageModel(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.decoder = model.model.language_model
            self.lm_head = model.lm_head

        def forward(self, inputs_embeds, attention_mask, position_ids, past_key_values):
            cache = KVCache(past_key_values[0::2], past_key_values[1::2])
            seq_len = inputs_embeds.shape[1]
            past_len = past_key_values[0].shape[-2]

            # Causal attention over the cache and the new tokens, masked by the padding mask.
            q_positions = torch.arange(seq_len, device=inputs_embeds.device) + past_len
            kv_positions = torch.arange(attention_mask.shape[1], device=inputs_embeds.device)
            causal = kv_positions[None, :] <= q_positions[:, None]
            allowed = causal[None] & attention_mask[:, None, :].bool()
            mask = torch.where(allowed[:, None], 0.0, torch.finfo(torch.float16).min).to(inputs_embeds.dtype)

            hidden_states = inputs_embeds
            position_embeddings = self.decoder.rotary_emb(hidden_states, position_ids)
            for layer in self.decoder.layers:
                hidden_states = layer(
                    hidden_states,
                    attention_mask=mask,
                    position_ids=position_ids,
                    past_key_values=cache,
                    use_cache=True,
                    position_embeddings=position_embeddings,
                )
                if isinstance(hidden_states, tuple):  # transformers < 4.54 returns (hidden_states, ...)
                    hidden_states = hidden_states[0]
            hidden_states = self.decoder.norm(hidden_states)
            logits = self.lm_head(hidden_states)
            return (logits, *[t for kv in zip(cache.keys, cache.values) for t in kv])

    return TextEmbeddings, VisionEmbeddings, LanguageModel


@register_exporter
class InternVLChatExporter(NativeExporter):
    MODEL_TYPE = "internvl_chat"
    TASKS = ("image-text-to-text",)
    # Version the export is verified with; it provides the native InternVL and Qwen3 classes and runs the remote code
    # of the checkpoints for the transformers reference of the tests.
    TRANSFORMERS_VERSION = "4.57.6"
    REQUIRES_REMOTE_CODE = False

    @classmethod
    def supports_config(cls, config: dict) -> bool:
        return unsupported_config_reason(config) is None

    def export(self) -> None:
        import torch
        from torch.export import Dim

        args = self.args
        model_dir = resolve_model_dir(args.model, args.cache_dir, _ALLOW_PATTERNS)
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)
        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        reason = unsupported_config_reason(config)
        if reason is not None:
            raise ValueError(f"The native internvl_chat exporter does not support the {reason}")

        logger.info(f"Loading {args.model}")
        model = load_native_model(model_dir, config, args.variant)
        TextEmbeddings, VisionEmbeddings, LanguageModel = _build_export_modules()
        dynamic = Dim.DYNAMIC
        text_config = model.config.text_config
        vision_config = model.config.vision_config

        compression = weight_compression_config_from_args(args)
        # As in optimum.intel.openvino.quantization.OVQuantizer._construct_pipeline_quantization_config, the requested
        # compression applies to the language model, the other (small) models get int8_sym weights.
        other_compression = INT8_SYM_CONFIG if compression is not None else None

        # Every submodel is compressed and saved right after its conversion to keep the peak memory low.
        logger.info("Exporting the text embeddings model")
        ep = torch_export(
            TextEmbeddings(model.model.language_model.embed_tokens),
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
        image_size = vision_config.image_size[0]
        ep = torch_export(
            VisionEmbeddings(model.model),
            args=(torch.rand(2, vision_config.num_channels, image_size, image_size),),
            # Tiles always have the vision_config.image_size resolution, only their number varies.
            dynamic_shapes={"pixel_values": {0: dynamic}},
        )
        save_submodel(
            convert_exported_program(ep, ["pixel_values"], ["last_hidden_state"]),
            output / "openvino_vision_embeddings_model.xml",
            args.weight_format,
            other_compression,
        )

        logger.info("Exporting the language model")
        batch, seq_len, past_len = 2, 5, 3
        num_layers = text_config.num_hidden_layers
        head_dim = getattr(text_config, "head_dim", None) or text_config.hidden_size // text_config.num_attention_heads
        kv_shape = (batch, text_config.num_key_value_heads, past_len, head_dim)
        past_key_values = [torch.rand(kv_shape) for _ in range(2 * num_layers)]
        ep = torch_export(
            LanguageModel(model),
            args=(
                torch.rand(batch, seq_len, text_config.hidden_size),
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
        _batch_size_from_inputs_embeds(language_model)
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
            convert_tokenizer(model_dir, output, _processor_chat_template(model_dir))
        logger.info(f"Model exported to {output}")

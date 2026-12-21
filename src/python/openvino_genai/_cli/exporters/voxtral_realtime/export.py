# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Native export of Voxtral Realtime's streaming audio and text components."""

import gc
import logging
import tempfile
from pathlib import Path

import openvino as ov

from openvino_genai._cli.exporters.base import NativeExporter, register_exporter
from openvino_genai._cli.exporters.common import (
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

_ALLOW_PATTERNS = ["*.json", "*.safetensors", "pytorch_model*.bin", "*.txt"]
_EXAMPLE_BATCH_SIZE = 2
_EXAMPLE_SEQUENCE_LENGTH = 5
_EXAMPLE_PAST_LENGTH = 3
_EXAMPLE_AUDIO_CHUNK_FRAMES = 16
_EXAMPLE_DELAY_TOKENS = 6.0


def _padding_cache(embedder, conv1_cache, conv2_cache):
    from transformers.models.voxtral_realtime.modeling_voxtral_realtime import (
        VoxtralRealtimeConv1dCacheLayer,
        VoxtralRealtimeConv1dPaddingCache,
    )

    padding_cache = VoxtralRealtimeConv1dPaddingCache()
    for cache_key, cache, conv in (
        ("conv1", conv1_cache, embedder.conv1),
        ("conv2", conv2_cache, embedder.conv2),
    ):
        cache_layer = VoxtralRealtimeConv1dCacheLayer()
        cache_layer.cache = cache.clone()
        cache_layer.is_initialized = True
        cache_layer.left_pad = conv.left_pad
        cache_layer.in_channels = conv.in_channels
        padding_cache.layers[cache_key] = cache_layer
    return padding_cache


def _dynamic_cache(past_key_values):
    from transformers.cache_utils import DynamicCache, DynamicLayer

    cache = DynamicCache()
    cache.layers = []
    for key, value in past_key_values:
        cache_layer = DynamicLayer()
        cache_layer.keys = key
        cache_layer.values = value
        cache_layer.is_initialized = True
        cache.layers.append(cache_layer)
    return cache


def _paged_attention_masks(attention_mask, query_length, sliding_window, dtype):
    import torch

    _, key_length = attention_mask.shape
    past_length = key_length - query_length
    key_positions = torch.arange(key_length, device=attention_mask.device)
    query_positions = torch.arange(past_length, key_length, device=attention_mask.device)
    future = key_positions[None, :] > query_positions[:, None]
    padding = attention_mask[:, None, :] == 0
    masked = future[None, :, :] | padding

    minimum = torch.tensor(torch.finfo(dtype).min, dtype=dtype, device=attention_mask.device)
    zero = torch.tensor(0.0, dtype=dtype, device=attention_mask.device)
    full_mask = torch.where(masked[:, None, :, :], minimum, zero)
    if sliding_window is None:
        return full_mask, None

    outside_window = (query_positions[:, None] - key_positions[None, :]) >= sliding_window
    window_mask = torch.where(outside_window[None, None, :, :], minimum, zero)
    return full_mask, torch.where(masked[:, None, :, :], minimum, window_mask)


def _text_embeddings(embedding):
    import torch

    class TextEmbeddings(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = embedding

        def forward(self, input_ids):
            return {"inputs_embeds": self.embedding(input_ids)}

    return TextEmbeddings()


def _streaming_text_decoder(model):
    import torch

    class StreamingTextDecoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model = model.model.language_model
            self.time_embedding = model.model.time_embedding
            self.lm_head = model.lm_head
            self.config = model.config.text_config

        def forward(self, inputs_embeds, attention_mask, position_ids, num_delay_tokens, past_key_values):
            full_mask, sliding_mask = _paged_attention_masks(
                attention_mask,
                inputs_embeds.shape[1],
                self.config.sliding_window,
                inputs_embeds.dtype,
            )
            cache = _dynamic_cache(past_key_values)
            time_condition = self.time_embedding(num_delay_tokens.to(dtype=inputs_embeds.dtype))[None, ...]
            result = self.language_model(
                inputs_embeds=inputs_embeds,
                attention_mask=sliding_mask if sliding_mask is not None else full_mask,
                position_ids=position_ids,
                past_key_values=cache,
                use_cache=True,
                t_cond=time_condition,
            )
            outputs = {"logits": self.lm_head(result.last_hidden_state)}
            for layer_index, layer in enumerate(result.past_key_values.layers):
                outputs[f"present.{layer_index}.key"] = layer.keys
                outputs[f"present.{layer_index}.value"] = layer.values
            return outputs

    return StreamingTextDecoder()


def _audio_conv(encoder):
    import torch

    class AudioConv(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedder = encoder.embedder

        def forward(self, input_features, conv1_cache, conv2_cache):
            cache = _padding_cache(self.embedder, conv1_cache, conv2_cache)
            inputs_embeds = self.embedder(input_features, cache)
            return {
                "inputs_embeds": inputs_embeds,
                "conv1_cache": cache.layers["conv1"].cache,
                "conv2_cache": cache.layers["conv2"].cache,
            }

    return AudioConv()


def _audio_transformer(encoder):
    import torch

    class AudioTransformer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = encoder
            self.config = encoder.config

        def forward(self, inputs_embeds, attention_mask, position_ids, past_key_values):
            full_mask, sliding_mask = _paged_attention_masks(
                attention_mask,
                inputs_embeds.shape[1],
                self.config.sliding_window,
                inputs_embeds.dtype,
            )
            result = self.encoder(
                inputs_embeds=inputs_embeds,
                attention_mask=sliding_mask if sliding_mask is not None else full_mask,
                position_ids=position_ids,
                past_key_values=_dynamic_cache(past_key_values),
                use_cache=True,
            )
            outputs = {"last_hidden_state": result.last_hidden_state}
            for layer_index, layer in enumerate(result.past_key_values.layers):
                outputs[f"present.{layer_index}.key"] = layer.keys
                outputs[f"present.{layer_index}.value"] = layer.values
            return outputs

    return AudioTransformer()


def _audio_adapter(encoder, projector, downsample_factor):
    import torch

    class AudioAdapter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.projector = projector
            self.hidden_size = encoder.config.hidden_size
            self.downsample_factor = downsample_factor

        def forward(self, hidden_states):
            hidden_states = hidden_states.reshape(hidden_states.shape[0], -1, self.hidden_size * self.downsample_factor)
            return {"audio_embeddings": self.projector(hidden_states)}

    return AudioAdapter()


def _save_streaming_assets(model, model_dir: Path, output: Path) -> None:
    from transformers.models.voxtral_realtime.feature_extraction_voxtral_realtime import (
        VoxtralRealtimeFeatureExtractor,
    )

    model.config.save_pretrained(output)
    if model.generation_config is not None:
        model.generation_config.save_pretrained(output)
    VoxtralRealtimeFeatureExtractor.from_pretrained(model_dir).save_pretrained(output)


def _export_component(
    module,
    args,
    dynamic_shapes,
    input_names,
    output_names,
    path,
    weight_format,
    compression,
    fp32_dir=None,
    output_dir=None,
):
    ep = torch_export(module, args=args, dynamic_shapes=dynamic_shapes)
    ov_model = convert_exported_program(ep, input_names, output_names)
    del ep
    if any(name.startswith("past_key_values.") for name in input_names):
        make_stateful(ov_model)
    path.parent.mkdir(parents=True, exist_ok=True)
    effective_compression = resolve_compression(ov_model, weight_format, compression)
    if fp32_dir is not None and effective_compression is not None:
        relative_path = path.relative_to(output_dir)
        fp32_path = fp32_dir / relative_path
        fp32_path.parent.mkdir(parents=True, exist_ok=True)
        ov.save_model(ov_model, fp32_path, compress_to_fp16=False)
        del ov_model
        gc.collect()
    else:
        save_submodel(ov_model, path, weight_format, effective_compression)


def _compress_saved_components(fp32_dir: Path, output_dir: Path, args, compression) -> None:
    core = ov.Core()
    for fp32_path in sorted(fp32_dir.rglob("*.xml")):
        relative_path = fp32_path.relative_to(fp32_dir)
        model = core.read_model(fp32_path)
        output_path = output_dir / relative_path
        save_submodel(model, output_path, args.weight_format, compression)
        del model
        gc.collect()


def _make_past_cache(batch_size, num_heads, past_length, head_dim, num_layers):
    import torch
    from torch.export import Dim

    cache = tuple(
        (
            torch.rand(batch_size, num_heads, past_length, head_dim),
            torch.rand(batch_size, num_heads, past_length, head_dim),
        )
        for _ in range(num_layers)
    )
    shapes = tuple(({0: Dim.DYNAMIC, 2: Dim.DYNAMIC}, {0: Dim.DYNAMIC, 2: Dim.DYNAMIC}) for _ in cache)
    names = [f"{layer}.{part}" for layer in range(num_layers) for part in ("key", "value")]
    return cache, shapes, names


def _export_text_embeddings(model, args, dynamic, output, compression, fp32_dir):
    import torch

    batch_size = _EXAMPLE_BATCH_SIZE
    sequence_length = _EXAMPLE_SEQUENCE_LENGTH
    text_embeddings = _text_embeddings(model.model.language_model.get_input_embeddings())
    _export_component(
        text_embeddings,
        (torch.randint(0, model.config.text_config.vocab_size, (batch_size, sequence_length)),),
        {"input_ids": {0: dynamic, 1: dynamic}},
        ["input"],
        ["inputs_embeds"],
        output / "openvino_text_embeddings_model.xml",
        args.weight_format,
        compression,
        fp32_dir,
        output,
    )


def _export_language_model(model, args, dynamic, output, compression, fp32_dir):
    import torch

    batch_size = _EXAMPLE_BATCH_SIZE
    sequence_length = _EXAMPLE_SEQUENCE_LENGTH
    past_length = _EXAMPLE_PAST_LENGTH
    text_config = model.config.text_config
    text_kv_heads = getattr(text_config, "num_key_value_heads", text_config.num_attention_heads)
    text_head_dim = text_config.head_dim or text_config.hidden_size // text_config.num_attention_heads
    text_cache, text_cache_shapes, text_kv_names = _make_past_cache(
        batch_size,
        text_kv_heads,
        past_length,
        text_head_dim,
        text_config.num_hidden_layers,
    )
    _export_component(
        _streaming_text_decoder(model),
        (
            torch.rand(batch_size, sequence_length, text_config.hidden_size),
            torch.ones(batch_size, past_length + sequence_length, dtype=torch.int64),
            torch.arange(past_length, past_length + sequence_length).repeat(batch_size, 1),
            torch.full((1,), _EXAMPLE_DELAY_TOKENS),
            text_cache,
        ),
        {
            "inputs_embeds": {0: dynamic, 1: dynamic},
            "attention_mask": {0: dynamic, 1: dynamic},
            "position_ids": {0: dynamic, 1: dynamic},
            "num_delay_tokens": None,
            "past_key_values": text_cache_shapes,
        },
        [
            "inputs_embeds",
            "attention_mask",
            "position_ids",
            "num_delay_tokens",
            *[f"past_key_values.{name}" for name in text_kv_names],
        ],
        ["logits", *[f"present.{name}" for name in text_kv_names]],
        output / "openvino_language_model.xml",
        args.weight_format,
        compression,
        fp32_dir,
        output,
    )


def _export_audio_conv(model, args, dynamic, output, compression, fp32_dir):
    import torch

    batch_size = _EXAMPLE_BATCH_SIZE
    audio_config = model.config.audio_config
    _export_component(
        _audio_conv(model.model.audio_tower),
        (
            torch.rand(batch_size, audio_config.num_mel_bins, _EXAMPLE_AUDIO_CHUNK_FRAMES),
            torch.zeros(batch_size, audio_config.num_mel_bins, 2),
            torch.zeros(batch_size, audio_config.hidden_size, 1),
        ),
        {
            "input_features": {0: dynamic, 2: dynamic},
            "conv1_cache": {0: dynamic},
            "conv2_cache": {0: dynamic},
        },
        ["input_features", "conv1_cache", "conv2_cache"],
        ["inputs_embeds", "conv1_cache", "conv2_cache"],
        output / "audio_conv/openvino_model.xml",
        args.weight_format,
        compression,
        fp32_dir,
        output,
    )


def _export_audio_transformer(model, args, dynamic, output, compression, fp32_dir):
    import torch

    batch_size = _EXAMPLE_BATCH_SIZE
    sequence_length = _EXAMPLE_SEQUENCE_LENGTH
    past_length = _EXAMPLE_PAST_LENGTH
    audio_config = model.config.audio_config
    audio_head_dim = audio_config.head_dim or audio_config.hidden_size // audio_config.num_attention_heads
    audio_cache, audio_cache_shapes, audio_kv_names = _make_past_cache(
        batch_size,
        audio_config.num_attention_heads,
        past_length,
        audio_head_dim,
        audio_config.num_hidden_layers,
    )
    _export_component(
        _audio_transformer(model.model.audio_tower),
        (
            torch.rand(batch_size, sequence_length, audio_config.hidden_size),
            torch.ones(batch_size, past_length + sequence_length, dtype=torch.int64),
            torch.arange(past_length, past_length + sequence_length).repeat(batch_size, 1),
            audio_cache,
        ),
        {
            "inputs_embeds": {0: dynamic, 1: dynamic},
            "attention_mask": {0: dynamic, 1: dynamic},
            "position_ids": {0: dynamic, 1: dynamic},
            "past_key_values": audio_cache_shapes,
        },
        [
            "inputs_embeds",
            "attention_mask",
            "position_ids",
            *[f"past_key_values.{name}" for name in audio_kv_names],
        ],
        ["last_hidden_state", *[f"present.{name}" for name in audio_kv_names]],
        output / "audio_transformer/openvino_model.xml",
        args.weight_format,
        compression,
        fp32_dir,
        output,
    )


def _export_audio_adapter(model, args, dynamic, output, compression, fp32_dir):
    import torch
    from torch.export import Dim

    batch_size = _EXAMPLE_BATCH_SIZE
    audio_config = model.config.audio_config
    audio_adapter = _audio_adapter(
        model.model.audio_tower,
        model.model.multi_modal_projector,
        model.config.downsample_factor,
    )
    _export_component(
        audio_adapter,
        (torch.rand(batch_size, batch_size * model.config.downsample_factor, audio_config.hidden_size),),
        {"hidden_states": {0: dynamic, 1: model.config.downsample_factor * Dim("audio_tokens", min=1)}},
        ["hidden_states"],
        ["audio_embeddings"],
        output / "audio_adapter/openvino_model.xml",
        args.weight_format,
        compression,
        fp32_dir,
        output,
    )


@register_exporter
class VoxtralRealtimeExporter(NativeExporter):
    MODEL_TYPE = "voxtral_realtime"
    TASKS = ("automatic-speech-recognition",)
    TRANSFORMERS_VERSION = "5.15.1"

    def export(self) -> None:
        import torch
        from torch.export import Dim
        from transformers import AutoTokenizer
        from transformers.models.voxtral_realtime.modeling_voxtral_realtime import (
            VoxtralRealtimeForConditionalGeneration,
        )

        args = self.args
        model_dir = resolve_model_dir(args.model, args.cache_dir, _ALLOW_PATTERNS)
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)
        logger.info(f"Loading {args.model}")
        model = VoxtralRealtimeForConditionalGeneration.from_pretrained(
            model_dir,
            dtype=torch.float32,
            attn_implementation="sdpa",
            variant=args.variant,
        ).eval()

        dynamic = Dim.DYNAMIC
        compression = weight_compression_config_from_args(args)

        with tempfile.TemporaryDirectory(dir=output, prefix=".genai_cli_") as fp32_dir:
            fp32_dir = Path(fp32_dir)

            logger.info("Exporting the text embeddings model")
            _export_text_embeddings(model, args, dynamic, output, compression, fp32_dir)

            logger.info("Exporting the language model")
            _export_language_model(model, args, dynamic, output, compression, fp32_dir)

            logger.info("Exporting the audio convolution model")
            _export_audio_conv(model, args, dynamic, output, compression, fp32_dir)

            logger.info("Exporting the audio transformer model")
            _export_audio_transformer(model, args, dynamic, output, compression, fp32_dir)

            logger.info("Exporting the audio adapter model")
            _export_audio_adapter(model, args, dynamic, output, compression, fp32_dir)

            _save_streaming_assets(model, model_dir, output)
            del model
            gc.collect()
            _compress_saved_components(fp32_dir, output, args, compression)

        copy_model_files(model_dir, output)
        tokenizer = AutoTokenizer.from_pretrained(model_dir, mistral_format=False)
        tokenizer.save_pretrained(output)
        if not args.disable_convert_tokenizer:
            convert_tokenizer(model_dir, output, tokenizer=tokenizer)
        logger.info(f"Model exported to {output}")

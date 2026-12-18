# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Native export of Wan text-to-video pipelines (Wan-AI/Wan2.2-TI2V-5B-Diffusers).

The diffusers ``WanPipeline`` is split into the directories consumed by ov::genai::Text2VideoPipeline
(src/cpp/src/video_generation/wan_pipeline.hpp), with the layout and the input / output names of optimum-intel's
export, so that optimum.intel.OVWanPipeline loads it as well:

* ``text_encoder``: the UMT5 encoder, ``input_ids`` and ``attention_mask`` [batch, length] -> ``last_hidden_state``.
  The prompts are padded to ``max_sequence_length`` and the padding mask is passed to the encoder.
* ``transformer``: ``WanTransformer3DModel``, ``hidden_states`` [batch, channels, frames, height, width] (latents),
  ``timestep`` and ``encoder_hidden_states`` [batch, length, text_dim] -> ``out_sample``. With ``expand_timesteps``
  (Wan2.2 TI2V) ``timestep`` is [batch, latent tokens], a timestep per latent token, otherwise [batch].
* ``vae_decoder``: ``openvino_model.xml``, ``latent_sample`` [batch, z_dim, latent frames, height, width] -> ``sample``
  (pixels in [-1, 1]) over the whole video, and ``present_cache.<i>``: the last two input frames of every causal
  convolution, the cache of diffusers' frame-by-frame decoding after these frames. ``openvino_model_with_cache.xml``
  decodes the following latent frames one at a time: ``latent_sample`` [batch, z_dim, 1, height, width] and
  ``past_cache.<i>`` -> ``sample`` (``scale_factor_temporal`` frames) and ``present_cache.<i>``. GenAI decodes the
  first latent frame with the first model and the following ones with the second, so that the memory does not grow
  with the number of frames; optimum.intel.OVWanPipeline decodes with the first one only.
* ``vae_encoder``: ``sample`` [batch, 3, 1 + 4k frames, height, width] -> ``latent_parameters`` (mean and log
  variance). Text-to-video does not use it, optimum.intel.OVWanPipeline loads it when present.

``openvino_model.xml`` of the VAE runs over the whole video at once instead of diffusers' chunk-by-chunk loop with a
feature cache, see ``_resample_forward``.

The transformer computes the timestep embedding of ``expand_timesteps`` once per latent frame instead of once per
token, see ``_build_export_modules``.
"""

import gc
import json
import logging
import tempfile
import types
from collections.abc import Callable
from functools import partial
from pathlib import Path

import openvino as ov

from openvino_genai._cli.exporters.base import NativeExporter, register_exporter
from openvino_genai._cli.exporters.common import (
    convert_exported_program,
    convert_tokenizer,
    copy_model_files,
    resolve_compression,
    resolve_model_dir,
    save_submodel,
    torch_export,
    weight_compression_config_from_args,
)

logger = logging.getLogger(__name__)

# The pipeline components the export needs. Wan repositories also hold README assets and example inputs.
_ALLOW_PATTERNS = ["model_index.json", "scheduler/*", "text_encoder/*", "tokenizer/*", "transformer/*", "vae/*"]

# optimum-intel exports the UMT5 encoder with this runtime option (optimum.exporters.openvino.convert
# get_wan_models_for_export): its activations overflow f16 on GPU otherwise.
_TEXT_ENCODER_RUNTIME_OPTIONS = {"ACTIVATIONS_SCALE_FACTOR": "8.0"}


def _check_supported_pipeline(model_index: dict) -> None:
    """Rejects the Wan pipelines the GenAI WanPipeline does not run."""
    transformer_2 = model_index.get("transformer_2")
    if (transformer_2 and transformer_2[0] is not None) or model_index.get("boundary_ratio") is not None:
        raise ValueError(
            "Wan pipelines with a second (low-noise) transformer (`transformer_2`, e.g. Wan2.2 A14B) are not supported."
        )
    for component, expected in (
        ("text_encoder", ("UMT5EncoderModel", "T5EncoderModel")),
        ("transformer", ("WanTransformer3DModel",)),
        ("vae", ("AutoencoderKLWan",)),
    ):
        class_name = (model_index.get(component) or [None, None])[1]
        if class_name not in expected:
            raise ValueError(f"Unsupported Wan `{component}` class `{class_name}`, expected one of {list(expected)}.")


def _rms_norm_forward(self, x, eps=1e-12):
    """``WanRMS_norm`` without ``F.normalize``: ``x * rsqrt(mean(x ** 2))`` over the channels, which equals
    ``normalize(x) * sqrt(channels)``. OpenVINO fuses it into its RMS operation, whose kernel accumulates in f32, so it
    does not overflow f16 on GPU (optimum.exporters.openvino.model_patcher._qwenimage21_vae_rms_norm_forward)."""
    import torch

    x = x.movedim(1, -1) if self.channel_first else x
    x = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * self.gamma.reshape(-1)
    x = x.movedim(-1, 1) if self.channel_first else x
    return x + self.bias


def _resample_forward(self, x, feat_cache=None, feat_idx=[0]):  # noqa: B006 (the signature of WanResample.forward)
    """``WanResample.forward`` over a whole video, without the feature cache.

    ``AutoencoderKLWan`` encodes and decodes chunk by chunk (one latent frame, or 1 + 4k pixel frames), carrying the
    last frames of every causal convolution over in a Python list. Run over the whole sequence at once, every causal
    convolution is already equivalent (it is zero-padded on the left, which is what the first chunk sees), except the
    temporal resampling, which diffusers skips without a cache. These are its whole-sequence equivalents, exact for the
    1 + 4k frames (1 + k latent frames) the pipelines encode and decode:

    - upsample3d: the first frame is not upsampled in time, the following ones go through ``time_conv`` with the zero
      causal padding of the second chunk (the cache only holds the "Rep" marker then) and give two frames each;
    - downsample3d: the first frame is kept, then ``time_conv`` (stride 2, no padding) runs over the whole sequence,
      which gives the windows of the cached chunks that start with the last frame of the previous chunk.

    As optimum.exporters.openvino.model_patcher._wan_vae_resample_forward.
    """
    import torch
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanCausalConv3d, WanResample

    if feat_cache is not None:
        # A decoding step with tensor caches (``VaeDecoderWithCache``): the cache is the last two frames of the
        # ``time_conv`` input. diffusers' "Rep" marker of the first chunk is a zero cache here.
        if self.mode != "upsample3d":
            raise NotImplementedError("Only the decoder is exported with a cache")
        idx = feat_idx[0]
        cache = feat_cache[idx]
        feat_cache[idx] = torch.cat([cache, x], dim=2)[:, :, -2:]
        feat_idx[0] += 1
        batch_size, num_channels, num_frames, height, width = x.shape
        x = self.time_conv(x, cache)
        x = x.reshape(batch_size, 2, num_channels, num_frames, height, width)
        x = torch.stack((x[:, 0], x[:, 1]), 3)
        x = x.reshape(batch_size, num_channels, num_frames * 2, height, width)
        return WanResample.forward(self, x)

    if self.mode == "upsample3d":
        batch_size, num_channels, num_frames, height, width = x.shape
        frames = x[:, :, 1:]
        if self.time_conv._cache_sink is not None:
            self.time_conv._cache_sink.append(torch.nn.functional.pad(frames, (0, 0, 0, 0, 2, 0))[:, :, -2:])
        # The padded frame only enters an extra last output, which is dropped: it keeps the convolution input longer
        # than its kernel when a single latent frame is decoded (no frame after the first), which the shape inference
        # of OpenVINO rejects otherwise.
        upsampled = WanCausalConv3d.forward(self.time_conv, torch.nn.functional.pad(frames, (0, 0, 0, 0, 0, 1)))
        upsampled = upsampled[:, :, :-1]
        # Explicit sizes: -1 is ambiguous when there is no frame after the first.
        upsampled = upsampled.reshape(batch_size, 2, num_channels, num_frames - 1, height, width)
        upsampled = torch.stack((upsampled[:, 0], upsampled[:, 1]), 3)
        upsampled = upsampled.reshape(batch_size, num_channels, 2 * (num_frames - 1), height, width)
        x = torch.cat([x[:, :, :1], upsampled], dim=2)

    # Spatial resampling of every frame.
    x = WanResample.forward(self, x)

    if self.mode == "downsample3d":
        # The two padded frames only enter an extra last window, which is dropped: they keep the convolution input
        # longer than its kernel when a single frame (an image) is encoded.
        downsampled = self.time_conv(torch.nn.functional.pad(x, (0, 0, 0, 0, 0, 2)))[:, :, :-1]
        x = torch.cat([x[:, :, :1], downsampled], dim=2)
    return x


def _causal_conv_forward(self, x, cache_x=None):
    """``WanCausalConv3d.forward`` that also records its cache when run over a whole video: the last two frames of its
    zero-padded input, which is what diffusers' feature cache holds after the same frames."""
    import torch
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanCausalConv3d

    if cache_x is None and self._cache_sink is not None:
        self._cache_sink.append(torch.nn.functional.pad(x, (0, 0, 0, 0, 2, 0))[:, :, -2:])
    return WanCausalConv3d.forward(self, x, cache_x)


def _cached_convs(decoder) -> list:
    """The causal convolutions of the decoder that diffusers gives a feature cache, in the order of ``feat_idx``: the
    ones with a temporal kernel (the 1x1x1 shortcuts have none)."""
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanCausalConv3d

    return [m for m in decoder.modules() if isinstance(m, WanCausalConv3d) and m.kernel_size[0] > 1]


def _patch_vae_for_export(vae) -> None:
    """Makes ``AutoencoderKLWan`` traceable over a whole video and convertible to OpenVINO."""
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanResample, WanRMS_norm, WanUpsample

    for module in vae.modules():
        if isinstance(module, WanUpsample) and module.mode == "nearest-exact":
            # The OpenVINO PyTorch frontend has no nearest-exact interpolation; "nearest" is identical for the integer
            # scale factor of 2 used here.
            module.mode = "nearest"
        elif isinstance(module, WanRMS_norm):
            module.forward = types.MethodType(_rms_norm_forward, module)
        elif isinstance(module, WanResample) and module.mode in ("upsample3d", "downsample3d"):
            module.forward = types.MethodType(_resample_forward, module)
    for module in _cached_convs(vae.decoder):
        module._cache_sink = None
        module.forward = types.MethodType(_causal_conv_forward, module)


class _WanAttnProcessor:
    """``WanAttnProcessor`` (text-to-video: no image context) with the rotary embedding written in the form that the
    OpenVINO RoPE fusion (RoPEFusionFlux) matches: ``x * cos + interleave(-x_odd, x_even) * sin``, see
    ``_prepare_rope_fusion`` for the graph changes it also needs. diffusers' form does not fuse, and runs slowly or
    wrong when it runs unfused: it fills ``torch.empty_like`` with ``out[..., 0::2] = ...``, which converts to
    ScatterNDUpdate with an index tensor per element (gigabytes per layer at 720p), and takes the pairs with
    ``unflatten(-1, (-1, 2)).unbind(-1)``, which converts to Gather on the last axis, which the CPU plugin computes wrong
    past about 2**24 output elements with dynamic shapes (from the 13th latent frame at 720p). Here the pairs are taken
    with a split, which is exact as well when the fusion does not apply."""

    @staticmethod
    def _rotary(hidden_states, freqs_cos, freqs_sin):
        import torch

        # freqs_cos [..., 2i] == freqs_cos [..., 2i + 1] and the same for freqs_sin: a rotation angle per pair.
        x_even, x_odd = hidden_states.unflatten(-1, (-1, 2)).split([1, 1], dim=-1)
        rotated = torch.cat((x_odd * -1.0, x_even), dim=-1).flatten(-2)
        return (hidden_states * freqs_cos + rotated * freqs_sin).type_as(hidden_states)

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, rotary_emb=None):
        import torch
        from diffusers.models.transformers.transformer_wan import _get_qkv_projections

        if attn.add_k_proj is not None:
            raise NotImplementedError("Wan transformers with an image context (Wan2.1 I2V) are not supported")
        query, key, value = _get_qkv_projections(attn, hidden_states, encoder_hidden_states)
        query = attn.norm_q(query).unflatten(2, (attn.heads, -1))
        key = attn.norm_k(key).unflatten(2, (attn.heads, -1))
        value = value.unflatten(2, (attn.heads, -1))
        if rotary_emb is not None:
            query = self._rotary(query, *rotary_emb)
            key = self._rotary(key, *rotary_emb)
        hidden_states = torch.nn.functional.scaled_dot_product_attention(
            query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2), attn_mask=attention_mask
        ).transpose(1, 2)
        hidden_states = hidden_states.flatten(2, 3).type_as(query)
        hidden_states = attn.to_out[0](hidden_states)
        return attn.to_out[1](hidden_states)


def _build_export_modules():
    import torch
    from diffusers.models.autoencoders.autoencoder_kl_wan import patchify, unpatchify

    class TextEncoder(torch.nn.Module):
        def __init__(self, encoder):
            super().__init__()
            self.encoder = encoder

        def forward(self, input_ids, attention_mask):
            return self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state

    def modulate(x, shift, scale, frames):
        """``x * (1 + scale) + shift`` for x [batch, tokens, dim] and per-frame shift, scale [batch, frames, 1, dim]."""
        return (x.unflatten(1, (frames, -1)) * (1 + scale) + shift).flatten(1, 2)

    def gated(x, gate, frames):
        return (x.unflatten(1, (frames, -1)) * gate).flatten(1, 2)

    def block_forward(block, hidden_states, encoder_hidden_states, temb, rotary_emb, frames):
        """``WanTransformerBlock.forward`` with temb [batch, frames, 6, dim]: the modulation of a latent frame is
        broadcast over its tokens instead of being materialized per token ([batch, tokens, 6, dim])."""
        shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = (
            block.scale_shift_table.unsqueeze(0) + temb.float()
        ).chunk(6, dim=2)
        norm_hidden_states = modulate(block.norm1(hidden_states.float()), shift_msa, scale_msa, frames)
        attn_output = block.attn1(norm_hidden_states.type_as(hidden_states), None, None, rotary_emb)
        hidden_states = (hidden_states.float() + gated(attn_output, gate_msa, frames)).type_as(hidden_states)

        norm_hidden_states = block.norm2(hidden_states.float()).type_as(hidden_states)
        attn_output = block.attn2(norm_hidden_states, encoder_hidden_states, None, None)
        hidden_states = hidden_states + attn_output

        norm_hidden_states = modulate(block.norm3(hidden_states.float()), c_shift_msa, c_scale_msa, frames)
        ff_output = block.ffn(norm_hidden_states.type_as(hidden_states))
        return (hidden_states.float() + gated(ff_output.float(), c_gate_msa, frames)).type_as(hidden_states)

    class Transformer(torch.nn.Module):
        """``WanTransformer3DModel.forward``. With ``expand_timesteps`` (timestep [batch, tokens]) the timestep
        embedding and the modulations are computed per latent frame: diffusers gives all the tokens of a latent frame
        the same timestep (WanPipeline: one for all, WanImageToVideoPipeline: 0 for the first frame), and the per-token
        tensors [batch, tokens, 6, dim] take gigabytes at 720p."""

        def __init__(self, transformer):
            super().__init__()
            self.transformer = transformer

        def forward(self, hidden_states, timestep, encoder_hidden_states):
            model = self.transformer
            if timestep.ndim != 2:
                return model(
                    hidden_states=hidden_states,
                    timestep=timestep,
                    encoder_hidden_states=encoder_hidden_states,
                    return_dict=False,
                )[0]
            batch_size, _, num_frames, height, width = hidden_states.shape
            p_t, p_h, p_w = model.config.patch_size
            frames, post_height, post_width = num_frames // p_t, height // p_h, width // p_w

            rotary_emb = model.rope(hidden_states)
            hidden_states = model.patch_embedding(hidden_states).flatten(2).transpose(1, 2).contiguous()

            # The timestep of the first token of every latent frame: [batch, frames].
            frame_timestep = timestep.reshape(batch_size, frames, post_height * post_width)[:, :, 0]
            temb, timestep_proj, encoder_hidden_states, _ = model.condition_embedder(
                frame_timestep.flatten(), encoder_hidden_states, None, timestep_seq_len=frames
            )
            timestep_proj = timestep_proj.unflatten(2, (6, -1))  # [batch, frames, 6, dim]
            for block in model.blocks:
                hidden_states = block_forward(
                    block, hidden_states, encoder_hidden_states, timestep_proj, rotary_emb, frames
                )

            shift, scale = (model.scale_shift_table.unsqueeze(0) + temb.unsqueeze(2)).chunk(2, dim=2)
            hidden_states = modulate(model.norm_out(hidden_states.float()), shift, scale, frames)
            hidden_states = model.proj_out(hidden_states.type_as(encoder_hidden_states))
            hidden_states = hidden_states.reshape(batch_size, frames, post_height, post_width, p_t, p_h, p_w, -1)
            hidden_states = hidden_states.permute(0, 7, 1, 4, 2, 5, 3, 6)
            return hidden_states.flatten(6, 7).flatten(4, 5).flatten(2, 3)

    class VaeDecoder(torch.nn.Module):
        """``AutoencoderKLWan._decode`` over the whole video, and the feature cache after its last frame."""

        def __init__(self, vae):
            super().__init__()
            self.vae = vae
            self.convs = _cached_convs(vae.decoder)

        def forward(self, latent_sample):
            caches = []
            for conv in self.convs:
                conv._cache_sink = caches
            # `first_chunk` makes the Wan2.2 residual up blocks drop the frames duplicated from the first latent frame,
            # as for the first chunk of the chunked decoding.
            sample = self.vae.decoder(self.vae.post_quant_conv(latent_sample), first_chunk=True)
            for conv in self.convs:
                conv._cache_sink = None
            if len(caches) != len(self.convs):
                raise RuntimeError(f"{len(caches)} caches recorded for {len(self.convs)} causal convolutions")
            if self.vae.config.patch_size is not None:
                sample = unpatchify(sample, patch_size=self.vae.config.patch_size)
            return (torch.clamp(sample, min=-1.0, max=1.0), *caches)

    class VaeDecoderWithCache(torch.nn.Module):
        """A step of ``AutoencoderKLWan._decode`` after the first latent frame: one latent frame and the feature cache
        in, ``scale_factor_temporal`` frames and the updated cache out."""

        def __init__(self, vae):
            super().__init__()
            self.vae = vae

        def forward(self, latent_sample, *caches):
            feat_cache = list(caches)
            sample = self.vae.decoder(self.vae.post_quant_conv(latent_sample), feat_cache=feat_cache, feat_idx=[0])
            if self.vae.config.patch_size is not None:
                sample = unpatchify(sample, patch_size=self.vae.config.patch_size)
            return (torch.clamp(sample, min=-1.0, max=1.0), *feat_cache)

    class VaeEncoder(torch.nn.Module):
        """``AutoencoderKLWan._encode`` over the whole video: the parameters of the latent distribution."""

        def __init__(self, vae):
            super().__init__()
            self.vae = vae

        def forward(self, sample):
            if self.vae.config.patch_size is not None:
                sample = patchify(sample, patch_size=self.vae.config.patch_size)
            return self.vae.quant_conv(self.vae.encoder(sample))

    return TextEncoder, Transformer, VaeDecoder, VaeEncoder, VaeDecoderWithCache


def _prepare_rope_fusion(ov_model: ov.Model) -> int:
    """Makes the rotary embedding of ``_WanAttnProcessor`` match the RoPE fusion of OpenVINO with dynamic shapes.

    * ``split([1, 1])`` converts to VariadicSplit, the fusion matches Split.
    * The reshapes of the attention (``unflatten`` and ``flatten`` of the trailing axes) get their leading sizes from
      the number of latent tokens, which torch.export computes from the input sizes with floor divisions; shape
      inference loses all the sizes through them, and the fusion needs the number of heads and the head size. These
      reshapes keep their leading axes, so they take them from their input (0 with ``special_zero``) instead.

    Returns the number of changed reshapes."""
    import numpy as np
    import openvino.opset13 as ops

    for node in ov_model.get_ordered_ops():
        if node.get_type_name() != "VariadicSplit" or node.input_value(2).get_node().get_type_name() != "Constant":
            continue
        lengths = node.input_value(2).get_node().get_data().reshape(-1).tolist()
        if len(set(lengths)) != 1 or lengths[0] < 1:
            continue
        split = ops.split(node.input_value(0), node.input_value(1), len(lengths))
        split.set_friendly_name(node.get_friendly_name())
        for i in range(len(lengths)):
            node.output(i).replace(split.output(i))
    ov_model.validate_nodes_and_infer_types()

    def fixed_target(node) -> list[int] | None:
        """[0] * k + trailing sizes if the reshape target is k computed sizes, then constants whose product is that of
        the trailing axes of the input from k on."""
        target = node.input_value(1).get_node()
        if target.get_type_name() != "Concat":
            return None
        parts = [target.input_value(i).get_node() for i in range(target.get_input_size())]
        k = next((i for i, part in enumerate(parts) if part.get_type_name() == "Constant"), len(parts))
        if k == 0 or not all(part.get_type_name() == "Constant" and part.get_data().size == 1 for part in parts[k:]):
            return None
        trailing = [int(part.get_data().reshape(-1)[0]) for part in parts[k:]]
        input_shape = node.input_value(0).get_partial_shape()
        if input_shape.rank.is_dynamic or input_shape.rank.get_length() <= k or min(trailing, default=0) < 1:
            return None
        input_trailing = [input_shape[i] for i in range(k, input_shape.rank.get_length())]
        if not all(dim.is_static for dim in input_trailing):
            return None
        if int(np.prod([dim.get_length() for dim in input_trailing])) != int(np.prod(trailing)):
            return None
        return [0] * k + trailing

    changed = 0
    while True:  # A changed reshape gives static trailing sizes to the next one.
        changed_now = 0
        for node in ov_model.get_ordered_ops():
            # Only the attention: its reshapes are the unflatten / flatten of _WanAttnProcessor.
            if node.get_type_name() != "Reshape" or ".attn" not in node.get_friendly_name():
                continue
            target = fixed_target(node)
            if target is None:
                continue
            reshape = ops.reshape(node.input_value(0), ops.constant(np.array(target, np.int64)), special_zero=True)
            reshape.set_friendly_name(node.get_friendly_name())
            node.output(0).replace(reshape.output(0))
            changed_now += 1
        ov_model.validate_nodes_and_infer_types()
        changed += changed_now
        if not changed_now:
            return changed


def _check_dynamic_dims(ov_model: ov.Model, expected: dict[str, tuple[int, ...]]) -> None:
    """Fails when torch.export specialized a dimension the pipeline varies (it does so silently with Dim.AUTO)."""
    for name, dims in expected.items():
        shape = ov_model.input(name).get_partial_shape()
        static = [dim for dim in dims if shape[dim].is_static]
        if static:
            raise RuntimeError(f"Dimensions {static} of the `{name}` input are static after the export: {shape}")


@register_exporter
class WanExporter(NativeExporter):
    MODEL_TYPE = "WanPipeline"
    LIBRARY = "diffusers"
    TASKS = ("text-to-video",)
    # The text encoder is a transformers UMT5EncoderModel.
    TRANSFORMERS_VERSION = "5.15.1"
    # Wan2.2 (per-token timesteps, patchified residual VAE) needs diffusers 0.35 or later.
    EXTRA_REQUIREMENTS = ("diffusers==0.41.0",)
    REQUIRES_REMOTE_CODE = False

    def export(self) -> None:
        args = self.args
        model_dir = resolve_model_dir(args.model, args.cache_dir, _ALLOW_PATTERNS)
        model_index = json.loads((model_dir / "model_index.json").read_text(encoding="utf-8"))
        _check_supported_pipeline(model_index)
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)

        # As in optimum.intel.openvino.quantization.OVQuantizer._construct_pipeline_quantization_config, the requested
        # weight-only compression applies to every model of a diffusion pipeline. Without a weight format, the models
        # with more than 1B weights (the text encoder and the transformer) get int8_asym (resolve_compression).
        compression = weight_compression_config_from_args(args)
        expand_timesteps = bool(model_index.get("expand_timesteps", False))

        # Every model is converted, compressed and saved before the next one is loaded, to keep the peak memory low.
        logger.info("Exporting the text encoder")
        self._save(
            partial(self._convert_text_encoder, model_dir / "text_encoder"), output / "text_encoder", compression
        )
        logger.info("Exporting the transformer")
        self._save(
            partial(self._convert_transformer, model_dir / "transformer", expand_timesteps),
            output / "transformer",
            compression,
        )
        logger.info("Exporting the VAE decoder")
        self._save(partial(self._convert_vae, model_dir / "vae", "decoder"), output / "vae_decoder", compression)
        self._save(
            partial(self._convert_vae, model_dir / "vae", "decoder_with_cache"),
            output / "vae_decoder",
            compression,
            filename="openvino_model_with_cache.xml",
        )
        logger.info("Exporting the VAE encoder")
        self._save(partial(self._convert_vae, model_dir / "vae", "encoder"), output / "vae_encoder", compression)

        copy_model_files(model_dir, output)
        for src, dst in (
            ("scheduler", "scheduler"),
            ("text_encoder", "text_encoder"),
            ("transformer", "transformer"),
            ("vae", "vae_decoder"),
            ("vae", "vae_encoder"),
            ("tokenizer", "tokenizer"),
        ):
            (output / dst).mkdir(exist_ok=True)
            copy_model_files(model_dir / src, output / dst)
        if not args.disable_convert_tokenizer:
            # The UMT5 tokenizer pads on the right, the padding mask goes to the text encoder.
            convert_tokenizer(model_dir / "tokenizer", output / "tokenizer", left_padding=False)
        logger.info(f"Model exported to {output}")

    def _save(
        self, convert: Callable[[], ov.Model], directory: Path, compression, filename: str = "openvino_model.xml"
    ) -> None:
        """Converts a model and saves it as ``directory/filename``.

        A compressed model is compressed from a saved fp32 IR (as Molmo2Exporter does for its language model), so that
        the weights are memory-mapped from disk instead of staying in process memory next to the compressed ones. The
        converted model is only referenced here (a caller passing it as an argument would keep it alive), so that it is
        freed once saved.
        """
        ov_model = convert()
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / filename
        model_compression = resolve_compression(ov_model, self.args.weight_format, compression)
        if model_compression is None:
            save_submodel(ov_model, path, self.args.weight_format, None)
            return
        with tempfile.TemporaryDirectory(dir=directory, prefix=".genai_cli_") as tmp_dir:
            tmp_path = Path(tmp_dir) / path.name
            ov.save_model(ov_model, tmp_path, compress_to_fp16=False)
            del ov_model
            gc.collect()
            save_submodel(ov.Core().read_model(tmp_path), path, self.args.weight_format, model_compression)
        gc.collect()

    def _convert_text_encoder(self, model_dir: Path) -> ov.Model:
        import torch
        from torch.export import Dim
        from transformers import UMT5EncoderModel

        TextEncoder, *_ = _build_export_modules()
        encoder = UMT5EncoderModel.from_pretrained(model_dir, dtype=torch.float32, variant=self.args.variant).eval()
        batch, length = 2, 7
        attention_mask = torch.ones(batch, length, dtype=torch.int64)
        attention_mask[1, 4:] = 0
        ep = torch_export(
            TextEncoder(encoder),
            args=(torch.randint(0, encoder.config.vocab_size, (batch, length)), attention_mask),
            dynamic_shapes={"input_ids": {0: Dim.AUTO, 1: Dim.AUTO}, "attention_mask": {0: Dim.AUTO, 1: Dim.AUTO}},
        )
        del encoder
        ov_model = convert_exported_program(ep, ["input_ids", "attention_mask"], ["last_hidden_state"])
        del ep
        gc.collect()
        _check_dynamic_dims(ov_model, {"input_ids": (0, 1), "attention_mask": (0, 1)})
        for name, value in _TEXT_ENCODER_RUNTIME_OPTIONS.items():
            ov_model.set_rt_info(value, ["runtime_options", name])
        return ov_model

    def _convert_transformer(self, model_dir: Path, expand_timesteps: bool) -> ov.Model:
        import torch
        from diffusers import WanTransformer3DModel
        from torch.export import Dim

        _, Transformer, *_ = _build_export_modules()
        transformer = WanTransformer3DModel.from_pretrained(
            model_dir, torch_dtype=torch.float32, variant=self.args.variant
        ).eval()
        for module in transformer.modules():
            if hasattr(module, "processor") and type(module.processor).__name__ == "WanAttnProcessor":
                module.processor = _WanAttnProcessor()
        config = transformer.config
        patch_t, patch_h, patch_w = config.patch_size
        # Distinct example sizes: torch.export gives equal sizes one symbol.
        batch, frames, height, width, text_length = 2, 3, 4, 5, 7
        hidden_states = torch.randn(batch, config.in_channels, frames * patch_t, height * patch_h, width * patch_w)
        if expand_timesteps:
            timestep = torch.rand(batch, frames * height * width) * 1000
            timestep_dims = {0: Dim.AUTO, 1: Dim.AUTO}
        else:
            timestep = torch.rand(batch) * 1000
            timestep_dims = {0: Dim.AUTO}
        ep = torch_export(
            Transformer(transformer),
            args=(hidden_states, timestep, torch.randn(batch, text_length, config.text_dim)),
            dynamic_shapes={
                "hidden_states": {0: Dim.AUTO, 2: Dim.AUTO, 3: Dim.AUTO, 4: Dim.AUTO},
                "timestep": timestep_dims,
                "encoder_hidden_states": {0: Dim.AUTO, 1: Dim.AUTO},
            },
        )
        del transformer
        ov_model = convert_exported_program(ep, ["hidden_states", "timestep", "encoder_hidden_states"], ["out_sample"])
        del ep
        gc.collect()
        _prepare_rope_fusion(ov_model)
        _check_dynamic_dims(
            ov_model,
            {"hidden_states": (0, 2, 3, 4), "timestep": tuple(timestep_dims), "encoder_hidden_states": (0, 1)},
        )
        return ov_model

    def _convert_vae(self, model_dir: Path, kind: str) -> ov.Model:
        """``kind``: "decoder" (whole video, with the caches), "decoder_with_cache" (a frame) or "encoder"."""
        import torch
        from diffusers import AutoencoderKLWan
        from torch.export import Dim

        _, _, VaeDecoder, VaeEncoder, VaeDecoderWithCache = _build_export_modules()
        vae = AutoencoderKLWan.from_pretrained(model_dir, torch_dtype=torch.float32, variant=self.args.variant).eval()
        _patch_vae_for_export(vae)
        config = vae.config
        dims = {0: Dim.AUTO, 2: Dim.AUTO, 3: Dim.AUTO, 4: Dim.AUTO}
        # Distinct example sizes, and 1 + k latent frames with k > 1 so that the temporal resampling is traced with
        # cached frames.
        batch, latent_frames, latent_height, latent_width = 2, 3, 4, 5
        latent = torch.randn(batch, config.z_dim, latent_frames, latent_height, latent_width)
        num_caches = len(_cached_convs(vae.decoder))
        if kind == "decoder":
            input_names = ["latent_sample"]
            output_names = ["sample", *(f"present_cache.{i}" for i in range(num_caches))]
            module, args, dynamic_shapes = VaeDecoder(vae), (latent,), ({**dims},)
        elif kind == "decoder_with_cache":
            # The caches after the example frames, from the whole-video decoder.
            with torch.no_grad():
                caches = VaeDecoder(vae)(latent)[1:]
            input_names = ["latent_sample", *(f"past_cache.{i}" for i in range(num_caches))]
            output_names = ["sample", *(f"present_cache.{i}" for i in range(num_caches))]
            spatial = {0: Dim.AUTO, 3: Dim.AUTO, 4: Dim.AUTO}
            module = VaeDecoderWithCache(vae)
            args = (latent[:, :, -1:], *caches)
            # The variadic `caches` take one nested spec.
            dynamic_shapes = ({**spatial}, tuple({**spatial} for _ in caches))
        else:
            input_names, output_names = ["sample"], ["latent_parameters"]
            frames = (latent_frames - 1) * config.scale_factor_temporal + 1
            spatial_scale = config.scale_factor_spatial
            example = torch.rand(batch, 3, frames, latent_height * spatial_scale, latent_width * spatial_scale) * 2 - 1
            module, args, dynamic_shapes = VaeEncoder(vae), (example,), ({**dims},)
        ep = torch_export(module, args=args, dynamic_shapes=dynamic_shapes)
        del module, vae, args
        ov_model = convert_exported_program(ep, input_names, output_names)
        del ep
        gc.collect()
        flat_shapes = [dynamic_shapes[0], *(dynamic_shapes[1] if len(dynamic_shapes) > 1 else ())]
        expected = {name: tuple(shape) for name, shape in zip(input_names, flat_shapes)}
        _check_dynamic_dims(ov_model, expected)
        return ov_model

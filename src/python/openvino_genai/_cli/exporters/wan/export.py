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
* ``vae_decoder``: ``latent_sample`` [batch, z_dim, latent frames, height, width] -> ``sample`` (pixels in [-1, 1]).
* ``vae_encoder``: ``sample`` [batch, 3, 1 + 4k frames, height, width] -> ``latent_parameters`` (mean and log
  variance). Text-to-video does not use it, optimum.intel.OVWanPipeline loads it when present.

The VAE runs over the whole video at once instead of diffusers' chunk-by-chunk loop with a feature cache, see
``_resample_forward``.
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
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanResample

    if feat_cache is not None:
        return WanResample.forward(self, x, feat_cache=feat_cache, feat_idx=feat_idx)

    if self.mode == "upsample3d":
        batch_size, num_channels, _, height, width = x.shape
        upsampled = self.time_conv(x[:, :, 1:])
        upsampled = upsampled.reshape(batch_size, 2, num_channels, -1, height, width)
        upsampled = torch.stack((upsampled[:, 0], upsampled[:, 1]), 3)
        upsampled = upsampled.reshape(batch_size, num_channels, -1, height, width)
        x = torch.cat([x[:, :, :1], upsampled], dim=2)

    # Spatial resampling of every frame.
    x = WanResample.forward(self, x)

    if self.mode == "downsample3d":
        # The two padded frames only enter an extra last window, which is dropped: they keep the convolution input
        # longer than its kernel when a single frame (an image) is encoded.
        downsampled = self.time_conv(torch.nn.functional.pad(x, (0, 0, 0, 0, 0, 2)))[:, :, :-1]
        x = torch.cat([x[:, :, :1], downsampled], dim=2)
    return x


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


def _build_export_modules():
    import torch
    from diffusers.models.autoencoders.autoencoder_kl_wan import patchify, unpatchify

    class TextEncoder(torch.nn.Module):
        def __init__(self, encoder):
            super().__init__()
            self.encoder = encoder

        def forward(self, input_ids, attention_mask):
            return self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state

    class Transformer(torch.nn.Module):
        def __init__(self, transformer):
            super().__init__()
            self.transformer = transformer

        def forward(self, hidden_states, timestep, encoder_hidden_states):
            return self.transformer(
                hidden_states=hidden_states,
                timestep=timestep,
                encoder_hidden_states=encoder_hidden_states,
                return_dict=False,
            )[0]

    class VaeDecoder(torch.nn.Module):
        """``AutoencoderKLWan._decode`` over the whole video."""

        def __init__(self, vae):
            super().__init__()
            self.vae = vae

        def forward(self, latent_sample):
            # `first_chunk` makes the Wan2.2 residual up blocks drop the frames duplicated from the first latent frame,
            # as for the first chunk of the chunked decoding.
            sample = self.vae.decoder(self.vae.post_quant_conv(latent_sample), first_chunk=True)
            if self.vae.config.patch_size is not None:
                sample = unpatchify(sample, patch_size=self.vae.config.patch_size)
            return torch.clamp(sample, min=-1.0, max=1.0)

    class VaeEncoder(torch.nn.Module):
        """``AutoencoderKLWan._encode`` over the whole video: the parameters of the latent distribution."""

        def __init__(self, vae):
            super().__init__()
            self.vae = vae

        def forward(self, sample):
            if self.vae.config.patch_size is not None:
                sample = patchify(sample, patch_size=self.vae.config.patch_size)
            return self.vae.quant_conv(self.vae.encoder(sample))

    return TextEncoder, Transformer, VaeDecoder, VaeEncoder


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
        self._save(partial(self._convert_vae, model_dir / "vae", decoder=True), output / "vae_decoder", compression)
        logger.info("Exporting the VAE encoder")
        self._save(partial(self._convert_vae, model_dir / "vae", decoder=False), output / "vae_encoder", compression)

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

    def _save(self, convert: Callable[[], ov.Model], directory: Path, compression) -> None:
        """Converts a model and saves it as ``directory/openvino_model.xml``.

        A compressed model is compressed from a saved fp32 IR (as Molmo2Exporter does for its language model), so that
        the weights are memory-mapped from disk instead of staying in process memory next to the compressed ones. The
        converted model is only referenced here (a caller passing it as an argument would keep it alive), so that it is
        freed once saved.
        """
        ov_model = convert()
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "openvino_model.xml"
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

        TextEncoder, _, _, _ = _build_export_modules()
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

        _, Transformer, _, _ = _build_export_modules()
        transformer = WanTransformer3DModel.from_pretrained(
            model_dir, torch_dtype=torch.float32, variant=self.args.variant
        ).eval()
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
        _check_dynamic_dims(
            ov_model,
            {"hidden_states": (0, 2, 3, 4), "timestep": tuple(timestep_dims), "encoder_hidden_states": (0, 1)},
        )
        return ov_model

    def _convert_vae(self, model_dir: Path, decoder: bool) -> ov.Model:
        import torch
        from diffusers import AutoencoderKLWan
        from torch.export import Dim

        _, _, VaeDecoder, VaeEncoder = _build_export_modules()
        vae = AutoencoderKLWan.from_pretrained(model_dir, torch_dtype=torch.float32, variant=self.args.variant).eval()
        _patch_vae_for_export(vae)
        config = vae.config
        dims = {0: Dim.AUTO, 2: Dim.AUTO, 3: Dim.AUTO, 4: Dim.AUTO}
        # Distinct example sizes, and 1 + k latent frames with k > 1 so that the temporal resampling is traced with
        # cached frames.
        batch, latent_frames, latent_height, latent_width = 2, 3, 4, 5
        if decoder:
            name, output_name = "latent_sample", "sample"
            example = torch.randn(batch, config.z_dim, latent_frames, latent_height, latent_width)
            module = VaeDecoder(vae)
        else:
            name, output_name = "sample", "latent_parameters"
            frames = (latent_frames - 1) * config.scale_factor_temporal + 1
            spatial = config.scale_factor_spatial
            example = torch.rand(batch, 3, frames, latent_height * spatial, latent_width * spatial) * 2 - 1
            module = VaeEncoder(vae)
        ep = torch_export(module, args=(example,), dynamic_shapes={name: dims})
        del module, vae
        ov_model = convert_exported_program(ep, [name], [output_name])
        del ep
        gc.collect()
        _check_dynamic_dims(ov_model, {name: tuple(dims)})
        return ov_model

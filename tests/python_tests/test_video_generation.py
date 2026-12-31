# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import json
import os
import pytest
import shutil
import subprocess  # nosec B404
import sys
import logging
import shutil
from pathlib import Path

import numpy as np
import openvino as ov
import openvino_genai as ov_genai

from utils.constants import get_ov_cache_converted_models_dir
from utils.atomic_download import AtomicDownloadManager
from utils.network import retry_request

logger = logging.getLogger(__name__)

LTX_VIDEO_MODEL_ID = "tiny-random-ltx-video"
LTX_VIDEO_095_MODEL_ID = "tiny-random-ltx-video-0.9.5"
LTX2_MODEL_ID = "tiny-random-ltx2"
LTX2_3_MODEL_ID = "tiny-random-ltx2.3"

VIDEO_GEN_MODELS = {
    LTX_VIDEO_MODEL_ID: "optimum-intel-internal-testing/tiny-random-ltx-video",
    LTX_VIDEO_095_MODEL_ID: "optimum-intel-internal-testing/tiny-random-ltx-video-0.9.5",
    LTX2_MODEL_ID: "optimum-intel-internal-testing/tiny-random-ltx2",
    LTX2_3_MODEL_ID: "optimum-intel-internal-testing/tiny-random-ltx2.3",
}


# Per-model source override, e.g. VIDEO_GEN_MODEL_SOURCE_tiny_random_ltx2_3=/path/to/fixture. Lets a fixture
# that is not on the Hub yet be exported from a local directory without changing the cache layout.
def _model_source(model_id: str) -> str:
    env_key = "VIDEO_GEN_MODEL_SOURCE_" + model_id.replace("-", "_").replace(".", "_")
    return os.environ.get(env_key, VIDEO_GEN_MODELS[model_id])

DEFAULT_VIDEO_GEN_MODEL_ID = LTX_VIDEO_MODEL_ID

GEN_KWARGS = dict(height=32, width=32, num_frames=9, num_inference_steps=2)


def _assert_timestep_conditioned_decode(pipeline_class, model_path, *generation_args, **generation_kwargs):
    def generate_with_decode_noise_scale(decode_noise_scale):
        pipe = pipeline_class(model_path, "CPU")
        result = pipe.generate(
            *generation_args,
            **generation_kwargs,
            decode_timestep=0.25,
            decode_noise_scale=decode_noise_scale,
            generator=ov_genai.CppStdGenerator(42),
        )
        return np.array(result.video.data)

    no_noise = generate_with_decode_noise_scale(0.0)
    with_noise = generate_with_decode_noise_scale(1.0)

    assert no_noise.shape == with_noise.shape == (1, 9, 32, 32, 3)
    assert not np.array_equal(no_noise, with_noise)


@pytest.mark.parametrize("image_conditioned", [False, True], ids=["text-to-video", "image-to-video"])
def test_pipeline_decode_timestep_changes_output_without_noise(conditioned_video_generation_model, image_conditioned):
    pipeline_class = ov_genai.Image2VideoPipeline if image_conditioned else ov_genai.Text2VideoPipeline
    pipe = pipeline_class(conditioned_video_generation_model, "CPU")
    generation_args = ("test prompt",)
    if image_conditioned:
        image = ov.Tensor(np.zeros((1, 32, 32, 3), dtype=np.uint8))
        generation_args = (image, *generation_args)

    def generate(decode_timestep):
        result = pipe.generate(
            *generation_args,
            **GEN_KWARGS,
            decode_timestep=decode_timestep,
            decode_noise_scale=0.0,
            generator=ov_genai.CppStdGenerator(42),
        )
        return np.array(result.video.data, copy=True)

    zero_timestep = generate(0.0)
    conditioned_timestep = generate(0.5)
    np.testing.assert_array_equal(conditioned_timestep, generate(0.5))
    assert zero_timestep.shape == conditioned_timestep.shape
    assert not np.array_equal(zero_timestep, conditioned_timestep)


def _conditioned_decoder_video_shape(model_path, batch_size):
    model_path = Path(model_path)
    vae_config = ov_genai.AutoencoderKLLTXVideo(str(model_path / "vae_decoder")).get_config()
    transformer_config = ov_genai.LTXVideoTransformer3DModel(str(model_path / "transformer")).get_config()
    return (
        batch_size,
        ((9 - 1) // vae_config.temporal_compression_ratio + 1) * transformer_config.patch_size_t,
        (32 // vae_config.spatial_compression_ratio) * transformer_config.patch_size,
        (32 // vae_config.spatial_compression_ratio) * transformer_config.patch_size,
        vae_config.latent_channels,
    )


@pytest.fixture(scope="module")
def video_generation_model(request) -> str:
    model_id = getattr(request, "param", DEFAULT_VIDEO_GEN_MODEL_ID)
    model_name = VIDEO_GEN_MODELS[model_id]
    models_dir = get_ov_cache_converted_models_dir()
    model_path = Path(models_dir) / model_id / model_name

    manager = AtomicDownloadManager(model_path)

    def convert_model(temp_path: Path) -> None:
        source = _model_source(model_id)
        command = [
            "optimum-cli",
            "export",
            "openvino",
            "--model",
            source,
            "--trust-remote-code",
            str(temp_path),
        ]
        # optimum-cli can read the task off a Hub repo's metadata but not off a local directory
        if Path(source).is_dir():
            command[-1:-1] = ["--task", "text-to-video"]
        logger.info(f"Conversion command: {' '.join(command)}")
        retry_request(lambda: subprocess.run(command, check=True, text=True, encoding="utf-8", capture_output=True))

    try:
        manager.execute(convert_model)
    except subprocess.CalledProcessError as error:
        logger.exception(f"optimum-cli returned {error.returncode}. Output:\n{error.output}")
        raise

    return str(model_path)


@pytest.fixture()
def conditioned_video_generation_model(video_generation_model, tmp_path) -> str:
    model_path = tmp_path / "conditioned_video_generation_model"
    shutil.copytree(video_generation_model, model_path)

    decoder_path = model_path / "vae_decoder"
    config_path = decoder_path / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["timestep_conditioning"] = True
    config["latents_mean_data"] = [0.25] * config["latent_channels"]
    config["latents_std_data"] = [0.5] * config["latent_channels"]
    config["scaling_factor"] = 1.0
    config_path.write_text(json.dumps(config), encoding="utf-8")

    latent = ov.opset13.parameter([-1, config["latent_channels"], -1, -1, -1], np.float32, name="latent_sample")
    timestep = ov.opset13.parameter([-1], np.float32, name="timestep")
    timestep_5d = ov.opset13.reshape(
        timestep,
        ov.opset13.constant(np.array([-1, 1, 1, 1, 1], dtype=np.int64)),
        False,
    )
    sample = ov.opset13.add(latent, timestep_5d)
    sample.output(0).tensor.set_names({"sample"})
    ov.save_model(ov.Model([sample], [latent, timestep]), decoder_path / "openvino_model.xml")
    return str(model_path)


class TestVideoGenerationConfig:
    def test_config_default_values(self):
        config = ov_genai.VideoGenerationConfig()
        assert config.num_inference_steps == -1  # sentinel value, replaced by pipeline
        assert config.guidance_scale >= 1.0

    def test_config_video_specific_fields(self):
        config = ov_genai.VideoGenerationConfig()
        assert hasattr(config, "num_frames")
        assert hasattr(config, "frame_rate")
        assert hasattr(config, "num_videos_per_prompt")
        assert hasattr(config, "guidance_rescale")
        assert config.decode_timestep is None
        assert config.decode_noise_scale is None

    def test_config_inherited_fields(self):
        config = ov_genai.VideoGenerationConfig()
        assert hasattr(config, "height")
        assert hasattr(config, "width")
        assert hasattr(config, "guidance_scale")
        assert hasattr(config, "num_inference_steps")
        assert hasattr(config, "max_sequence_length")

    def test_config_update(self):
        config = ov_genai.VideoGenerationConfig()
        config.num_frames = 17
        config.height = 32
        config.width = 64
        config.decode_timestep = 0.05
        config.decode_noise_scale = 0.025
        assert config.num_frames == 17
        assert config.height == 32
        assert config.width == 64
        assert config.decode_timestep == pytest.approx(0.05)
        assert config.decode_noise_scale == pytest.approx(0.025)

    def test_config_validate_guidance_scale_with_negative_prompt(self, video_generation_model):
        """guidance_scale <= 1 with negative_prompt is accepted (warning only)."""
        pipe = ov_genai.Text2VideoPipeline(video_generation_model, "CPU")
        config = ov_genai.VideoGenerationConfig()
        config.guidance_scale = 0.5
        config.negative_prompt = "bad quality"

        pipe.set_generation_config(config)
        retrieved = pipe.get_generation_config()
        assert retrieved.guidance_scale == pytest.approx(0.5)
        assert retrieved.negative_prompt == "bad quality"


class TestVideoGenerationPipelines:
    @pytest.mark.parametrize(
        "video_generation_model", [LTX_VIDEO_MODEL_ID, LTX2_MODEL_ID, LTX2_3_MODEL_ID], indirect=True
    )
    def test_constructor_path_only(self, video_generation_model):
        pipe = ov_genai.Text2VideoPipeline(video_generation_model)
        assert pipe is not None

    @pytest.mark.parametrize(
        "video_generation_model", [LTX_VIDEO_MODEL_ID, LTX2_MODEL_ID, LTX2_3_MODEL_ID], indirect=True
    )
    def test_constructor_with_device(self, video_generation_model):
        pipe = ov_genai.Text2VideoPipeline(video_generation_model, "CPU")
        assert pipe is not None

    @pytest.mark.parametrize(
        ("video_generation_model", "audio_sample_rate"),
        [(LTX_VIDEO_MODEL_ID, 0), (LTX2_MODEL_ID, 24000), (LTX2_3_MODEL_ID, 48000)],
        indirect=["video_generation_model"],
    )
    def test_generate_basic(self, video_generation_model, audio_sample_rate):
        pipe = ov_genai.Text2VideoPipeline(video_generation_model, "CPU")
        result = pipe.generate("test prompt", **GEN_KWARGS)
        assert result.video.shape == [1, 9, 32, 32, 3]
        assert result.video.element_type.to_dtype() == np.uint8
        assert hasattr(result, "perf_metrics")
        assert result.audio_sample_rate == audio_sample_rate
        if audio_sample_rate:
            audio_shape = list(result.audio.shape)
            assert len(audio_shape) == 3
            assert audio_shape[0] == 1
            assert audio_shape[1] == 2
            assert audio_shape[2] > 0
        else:
            assert result.audio.size == 0

    @pytest.mark.parametrize("video_generation_model", [LTX_VIDEO_095_MODEL_ID], indirect=True)
    def test_ltx_video_095_timestep_conditioned_decode(self, video_generation_model):
        vae = ov_genai.AutoencoderKLLTXVideo(str(Path(video_generation_model) / "vae_decoder"))
        assert vae.get_config().timestep_conditioning is True

        _assert_timestep_conditioned_decode(
            ov_genai.Text2VideoPipeline,
            video_generation_model,
            "test prompt",
            **GEN_KWARGS,
        )

    @pytest.mark.parametrize("video_generation_model", [LTX_VIDEO_MODEL_ID], indirect=True)
    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("audio_guidance_scale", 5.0),
            ("stg_scale", 1.0),
            ("audio_stg_scale", 1.0),
            ("modality_scale", 3.0),
            ("audio_modality_scale", 3.0),
            ("audio_guidance_rescale", 0.7),
            ("spatio_temporal_guidance_blocks", [0]),
        ],
    )
    def test_audio_and_ltx2_3_fields_rejected(self, video_generation_model, field, value):
        """LTX-Video has neither audio nor LTX-2.3 guidance, so these must fail loudly rather than be ignored."""
        pipe = ov_genai.Text2VideoPipeline(video_generation_model, "CPU")
        with pytest.raises(RuntimeError, match=field):
            pipe.generate("test prompt", **{field: value}, **GEN_KWARGS)

    @pytest.mark.parametrize(
        "video_generation_model, guidance, warns",
        [
            (LTX_VIDEO_MODEL_ID, {"guidance_scale": 1.0}, True),
            (LTX2_MODEL_ID, {"guidance_scale": 1.0}, True),
            (LTX2_MODEL_ID, {"guidance_scale": 3.0}, False),
            # LTX-2.3's audio guidance scale defaults to 7.0 and keeps CFG on, so the negative prompt is used
            (LTX2_3_MODEL_ID, {"guidance_scale": 1.0}, False),
            (LTX2_3_MODEL_ID, {"guidance_scale": 1.0, "audio_guidance_scale": 1.0}, True),
        ],
        indirect=["video_generation_model"],
    )
    def test_ignored_negative_prompt_warns(self, video_generation_model, guidance, warns):
        """The warning has to be issued before the unused negative prompt is dropped.

        Runs in a subprocess because the log level is read once per process from OPENVINO_LOG_LEVEL.
        """
        script = (
            "import json, sys, openvino_genai as g\n"
            "pipe = g.Text2VideoPipeline(sys.argv[1], 'CPU')\n"
            "pipe.generate('test prompt', negative_prompt='blurry', **json.loads(sys.argv[2]))\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", script, video_generation_model, json.dumps({**GEN_KWARGS, **guidance})],
            env={**os.environ, "OPENVINO_LOG_LEVEL": "1"},  # WARNING
            capture_output=True,
            text=True,
            check=True,
        )
        assert ("ignores negative prompt" in result.stdout + result.stderr) == warns

    @pytest.mark.parametrize(
        "video_generation_model", [LTX_VIDEO_MODEL_ID, LTX2_MODEL_ID, LTX2_3_MODEL_ID], indirect=True
    )
    def test_generate_with_negative_prompt(self, video_generation_model):
        pipe = ov_genai.Text2VideoPipeline(video_generation_model, "CPU")
        result = pipe.generate("test prompt", negative_prompt="bad quality", guidance_scale=3.0, **GEN_KWARGS)
        assert result.video.shape == [1, 9, 32, 32, 3]

    @pytest.mark.parametrize(
        "video_generation_model", [LTX_VIDEO_MODEL_ID, LTX2_MODEL_ID, LTX2_3_MODEL_ID], indirect=True
    )
    def test_generate_with_guidance_rescale(self, video_generation_model):
        pipe = ov_genai.Text2VideoPipeline(video_generation_model, "CPU")
        result = pipe.generate(
            "test prompt",
            negative_prompt="bad quality",
            guidance_scale=3.0,
            guidance_rescale=0.7,
            **GEN_KWARGS,
        )
        assert result.video.shape == [1, 9, 32, 32, 3]

    @pytest.mark.parametrize(
        "video_generation_model", [LTX_VIDEO_MODEL_ID, LTX2_MODEL_ID, LTX2_3_MODEL_ID], indirect=True
    )
    def test_guidance_rescale_differs_from_no_rescale(self, video_generation_model):
        pipe = ov_genai.Text2VideoPipeline(video_generation_model, "CPU")

        def run(guidance_rescale):
            result = pipe.generate(
                "test prompt",
                negative_prompt="blurry, low quality, distorted",
                guidance_scale=3.0,
                guidance_rescale=guidance_rescale,
                generator=ov_genai.CppStdGenerator(42),
                **GEN_KWARGS,
            )
            return np.array(result.video.data)

        assert not np.array_equal(run(0.0), run(0.7))

    @pytest.mark.parametrize(
        "video_generation_model", [LTX_VIDEO_MODEL_ID, LTX2_MODEL_ID, LTX2_3_MODEL_ID], indirect=True
    )
    def test_generate_with_callback(self, video_generation_model):
        pipe = ov_genai.Text2VideoPipeline(video_generation_model, "CPU")
        callback_calls = []

        def callback(step, num_steps, latent):
            callback_calls.append((step, num_steps))
            return False

        result = pipe.generate("test prompt", callback=callback, **GEN_KWARGS)
        assert result.video.shape == [1, 9, 32, 32, 3]
        assert callback_calls == [(0, 2), (1, 2)]

    @pytest.mark.parametrize(
        "video_generation_model", [LTX_VIDEO_MODEL_ID, LTX2_MODEL_ID, LTX2_3_MODEL_ID], indirect=True
    )
    def test_generate_callback_early_stop(self, video_generation_model):
        pipe = ov_genai.Text2VideoPipeline(video_generation_model, "CPU")

        def callback(step, num_steps, latent):
            return True

        result = pipe.generate("test prompt", callback=callback, **GEN_KWARGS)
        assert len(list(result.video.shape)) == 0

    @pytest.mark.parametrize(
        "video_generation_model", [LTX_VIDEO_MODEL_ID, LTX2_MODEL_ID, LTX2_3_MODEL_ID], indirect=True
    )
    def test_generate_deterministic_with_seed(self, video_generation_model):
        pipe = ov_genai.Text2VideoPipeline(video_generation_model, "CPU")

        def run():
            result = pipe.generate("test prompt", generator=ov_genai.CppStdGenerator(42), **GEN_KWARGS)
            return np.array(result.video.data), np.array(result.audio.data)

        first_video, first_audio = run()
        second_video, second_audio = run()
        assert np.array_equal(first_video, second_video)
        assert np.array_equal(first_audio, second_audio)

    @pytest.mark.parametrize(
        "decode_config",
        [
            {"decode_timestep": 0.0},
            {"decode_noise_scale": 0.0},
        ],
    )
    def test_unconditioned_vae_rejects_explicit_decode_controls(self, video_generation_model, decode_config):
        pipe = ov_genai.Text2VideoPipeline(video_generation_model, "CPU")
        with pytest.raises(RuntimeError, match="require a timestep-conditioned VAE decoder"):
            pipe.generate("test prompt", **GEN_KWARGS, **decode_config)

        config = pipe.get_generation_config()
        for key, value in decode_config.items():
            setattr(config, key, value)
        with pytest.raises(RuntimeError, match="require a timestep-conditioned VAE decoder"):
            pipe.decode(ov.Tensor(np.zeros([1, 1, 1], dtype=np.float32)), generation_config=config)

    def test_batch_decode_timestep_applies_to_all_videos(self, conditioned_video_generation_model):
        def generate(**decode_options):
            pipe = ov_genai.Text2VideoPipeline(conditioned_video_generation_model, "CPU")
            return np.array(
                pipe.generate(
                    "test prompt",
                    height=32,
                    width=32,
                    num_frames=9,
                    num_inference_steps=1,
                    num_videos_per_prompt=2,
                    decode_timestep=0.25,
                    generator=ov_genai.CppStdGenerator(42),
                    **decode_options,
                ).video.data,
                copy=True,
            )

        default = generate()
        explicit = generate(decode_noise_scale=0.25)
        no_noise = generate(decode_noise_scale=0.0)
        assert default.ndim == 5 and default.shape[0] == 2
        np.testing.assert_array_equal(default, explicit)
        for video in range(2):
            assert not np.array_equal(default[video], no_noise[video])

    def test_batched_cfg_uses_distinct_conditioning(self, video_generation_model):
        def generate_latents(guidance_scale):
            latents = []

            def callback(step, num_steps, latent):
                latents.append(np.array(latent.data, copy=True))
                return False

            pipe = ov_genai.Text2VideoPipeline(video_generation_model, "CPU")
            pipe.generate(
                "test prompt",
                negative_prompt="different prompt",
                guidance_scale=guidance_scale,
                num_videos_per_prompt=2,
                generator=ov_genai.CppStdGenerator(42),
                callback=callback,
                **{**GEN_KWARGS, "num_inference_steps": 1},
            )
            return latents[0]

        low_guidance = generate_latents(2.0)
        high_guidance = generate_latents(5.0)
        assert low_guidance.shape[0] == 2
        assert not np.array_equal(low_guidance[0], high_guidance[0])
        assert not np.array_equal(low_guidance[1], high_guidance[1])

    def test_decode_override_in_batch_callback(self, conditioned_video_generation_model):
        pipe = ov_genai.Text2VideoPipeline(conditioned_video_generation_model, "CPU")
        decode_only_config = ov_genai.VideoGenerationConfig()
        decode_only_config.decode_timestep = 0.25
        decode_only_config.decode_noise_scale = 0.0
        decode_config = pipe.get_generation_config()
        decode_config.decode_timestep = 0.25
        decode_config.decode_noise_scale = 1.0
        decode_config.generator = ov_genai.CppStdGenerator(123)
        previews = []
        captured_latents = []

        def callback(_step, _num_steps, latent):
            single_latent = ov.Tensor(np.array(latent.data[:1], copy=True))
            captured_latents.append(single_latent)
            previews.append(np.array(pipe.decode(single_latent, generation_config=decode_config).video.data, copy=True))
            return True

        pipe.generate(
            "test prompt",
            height=32,
            width=32,
            num_frames=9,
            num_inference_steps=1,
            num_videos_per_prompt=2,
            decode_timestep=0.25,
            generator=ov_genai.CppStdGenerator(42),
            callback=callback,
        )
        assert len(previews) == 1
        assert previews[0].shape == _conditioned_decoder_video_shape(conditioned_video_generation_model, 1)
        decoded = pipe.decode(captured_latents[0], generation_config=decode_only_config)
        assert decoded.video.shape == previews[0].shape
        assert decode_only_config.height == -1 and decode_only_config.width == -1
        assert pipe.decode(captured_latents[0]).video.shape == previews[0].shape

    def test_decode_noise_is_mixed_after_denormalization(self, conditioned_video_generation_model, tmp_path):
        identity_model = tmp_path / "identity_normalization_model"
        shutil.copytree(conditioned_video_generation_model, identity_model)
        config_path = identity_model / "vae_decoder" / "config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["latents_mean_data"] = [0.0] * config["latent_channels"]
        config["latents_std_data"] = [1.0] * config["latent_channels"]
        config["scaling_factor"] = 1.0
        config_path.write_text(json.dumps(config), encoding="utf-8")

        common_kwargs = {
            "height": 32,
            "width": 32,
            "num_frames": 9,
            "num_inference_steps": 1,
            "decode_timestep": 0.25,
            "decode_noise_scale": 1.0,
        }
        conditioned_pipe = ov_genai.Text2VideoPipeline(conditioned_video_generation_model, "CPU")
        identity_pipe = ov_genai.Text2VideoPipeline(str(identity_model), "CPU")

        conditioned_result = conditioned_pipe.generate(
            "test prompt", **common_kwargs, generator=ov_genai.CppStdGenerator(42)
        )
        identity_result = identity_pipe.generate("test prompt", **common_kwargs, generator=ov_genai.CppStdGenerator(42))

        np.testing.assert_array_equal(conditioned_result.video.data, identity_result.video.data)

    def test_decode_callback_latent_inherits_generation_properties(self, conditioned_video_generation_model):
        def generate_and_decode(decode_noise_scale):
            pipe = ov_genai.Text2VideoPipeline(conditioned_video_generation_model, "CPU")
            decoded_videos = []

            def callback(_step, _num_steps, latent):
                decoded = pipe.decode(latent)
                decoded_videos.append(np.array(decoded.video.data, copy=True))
                return True

            pipe.generate(
                "test prompt",
                height=32,
                width=32,
                num_frames=9,
                num_inference_steps=1,
                decode_timestep=0.25,
                decode_noise_scale=decode_noise_scale,
                generator=ov_genai.CppStdGenerator(42),
                callback=callback,
            )
            assert len(decoded_videos) == 1
            return decoded_videos[0]

        no_noise_video = generate_and_decode(0.0)
        noise_video = generate_and_decode(1.0)

        assert not np.array_equal(no_noise_video, noise_video)

    def test_decode_callback_does_not_advance_generation_rng(self, conditioned_video_generation_model):
        common_kwargs = {
            "height": 32,
            "width": 32,
            "num_frames": 9,
            "num_inference_steps": 2,
            "decode_timestep": 0.25,
            "decode_noise_scale": 1.0,
        }

        baseline_pipe = ov_genai.Text2VideoPipeline(conditioned_video_generation_model, "CPU")
        baseline = baseline_pipe.generate("test prompt", **common_kwargs, generator=ov_genai.CppStdGenerator(42))

        callback_pipe = ov_genai.Text2VideoPipeline(conditioned_video_generation_model, "CPU")

        def callback(_step, _num_steps, latent):
            callback_pipe.decode(latent)
            return False

        with_callback = callback_pipe.generate(
            "test prompt", **common_kwargs, generator=ov_genai.CppStdGenerator(42), callback=callback
        )

        np.testing.assert_array_equal(baseline.video.data, with_callback.video.data)

    def test_zero_decode_noise_scale_does_not_advance_generation_rng(
        self, video_generation_model, conditioned_video_generation_model
    ):
        common_kwargs = {
            "height": 32,
            "width": 32,
            "num_frames": 9,
            "num_inference_steps": 1,
        }
        baseline_generator = ov_genai.CppStdGenerator(42)
        conditioned_generator = ov_genai.CppStdGenerator(42)

        baseline_pipe = ov_genai.Text2VideoPipeline(video_generation_model, "CPU")
        baseline_pipe.generate("test prompt", **common_kwargs, generator=baseline_generator)

        conditioned_pipe = ov_genai.Text2VideoPipeline(conditioned_video_generation_model, "CPU")
        conditioned_pipe.generate(
            "test prompt",
            **common_kwargs,
            decode_timestep=0.25,
            decode_noise_scale=0.0,
            generator=conditioned_generator,
        )

        baseline_followup = baseline_pipe.generate("test prompt", **common_kwargs, generator=baseline_generator)
        baseline_video = np.array(baseline_followup.video.data, copy=True)
        conditioned_followup = baseline_pipe.generate("test prompt", **common_kwargs, generator=conditioned_generator)

        np.testing.assert_array_equal(baseline_video, conditioned_followup.video.data)

    @pytest.mark.parametrize("video_generation_model", [LTX2_MODEL_ID, LTX2_3_MODEL_ID], indirect=True)
    @pytest.mark.parametrize(
        ("static_shapes", "denoise_device", "vae_device"),
        [(False, "GPU.0", "GPU.0"), (True, "GPU.0", "CPU"), (False, "CPU", "GPU.0")],
    )
    def test_ltx2_gpu_staged_components(
        self, video_generation_model, static_shapes, denoise_device, vae_device, tmp_path, monkeypatch, capfd
    ):
        if "GPU.0" not in ov.Core().available_devices:
            pytest.skip("GPU.0 is required for staged GPU component lifetime coverage")
        monkeypatch.setenv("OPENVINO_LOG_LEVEL", "4")
        pipe = ov_genai.Text2VideoPipeline(video_generation_model)
        if static_shapes:
            pipe.reshape(1, 9, 32, 32, 3.0)
        pipe.compile("GPU.0", denoise_device, vae_device, config={"CACHE_DIR": str(tmp_path / "cache")})

        # Cancellation must not consume the host templates needed by the next call.
        stopped = pipe.generate(
            "test prompt",
            callback=lambda step, num_steps, latent: True,
            guidance_scale=3.0,
            **GEN_KWARGS,
        )
        assert len(stopped.video.shape) == 0

        def run():
            return pipe.generate(
                "test prompt",
                guidance_scale=3.0,
                generator=ov_genai.CppStdGenerator(42),
                **GEN_KWARGS,
            )

        capfd.readouterr()
        first = run()
        compiled_models = [line for line in capfd.readouterr().out.splitlines() if line.startswith("Model: ")]
        expected_models = ["Model: Gemma3 text encoder model", "Model: LTX2 text connectors model"]
        if denoise_device == "GPU.0":
            expected_models.append("Model: LTX2 Video Transformer 3D model")
        if vae_device == "GPU.0":
            expected_models.extend(
                [
                    "Model: Auto encoder KL LTX2 video decoder model",
                    "Model: Auto encoder KL LTX2 audio decoder model",
                    "Model: LTX2 vocoder model",
                ]
            )
        assert compiled_models == expected_models
        second = run()
        config = pipe.get_generation_config()
        passes_per_step = 2
        passes_per_step += bool(config.stg_scale or config.audio_stg_scale)
        passes_per_step += (config.modality_scale or 1.0) > 1.0 or (config.audio_modality_scale or 1.0) > 1.0
        assert len(first.perf_metrics.raw_metrics.transformer_inference_durations) == (
            GEN_KWARGS["num_inference_steps"] * passes_per_step
        )
        assert first.video.shape == [1, 9, 32, 32, 3]
        assert np.array_equal(first.video.data, second.video.data)
        assert first.audio.shape[0:2] == [1, 2]
        assert first.audio.shape[2] > 0
        assert first.audio_sample_rate > 0
        assert first.audio_sample_rate == second.audio_sample_rate
        assert np.isfinite(first.audio.data).all()
        assert np.array_equal(first.audio.data, second.audio.data)

    @pytest.mark.parametrize(
        "video_generation_model", [LTX_VIDEO_MODEL_ID, LTX2_MODEL_ID, LTX2_3_MODEL_ID], indirect=True
    )
    def test_num_videos_per_prompt(self, video_generation_model):
        pipe = ov_genai.Text2VideoPipeline(video_generation_model, "CPU")
        result = pipe.generate("test prompt", num_videos_per_prompt=2, **GEN_KWARGS)
        assert result.video.shape == [2, 9, 32, 32, 3]
        if result.audio_sample_rate:
            assert list(result.audio.shape)[0] == 2

    @pytest.mark.parametrize(
        "video_generation_model", [LTX_VIDEO_MODEL_ID, LTX2_MODEL_ID, LTX2_3_MODEL_ID], indirect=True
    )
    def test_num_frames_floored_with_matching_audio(self, video_generation_model):
        pipe = ov_genai.Text2VideoPipeline(video_generation_model, "CPU")
        result = pipe.generate("test prompt", **dict(GEN_KWARGS, num_frames=10))
        reference = pipe.generate("test prompt", **GEN_KWARGS)
        assert result.video.shape == [1, 9, 32, 32, 3]
        assert result.audio.shape == reference.audio.shape

    @pytest.mark.parametrize(
        "video_generation_model", [LTX_VIDEO_MODEL_ID, LTX2_MODEL_ID, LTX2_3_MODEL_ID], indirect=True
    )
    def test_get_generation_config(self, video_generation_model):
        pipe = ov_genai.Text2VideoPipeline(video_generation_model, "CPU")
        config = pipe.get_generation_config()
        assert isinstance(config, ov_genai.VideoGenerationConfig)

    @pytest.mark.parametrize(
        "video_generation_model", [LTX_VIDEO_MODEL_ID, LTX2_MODEL_ID, LTX2_3_MODEL_ID], indirect=True
    )
    def test_set_generation_config(self, video_generation_model):
        pipe = ov_genai.Text2VideoPipeline(video_generation_model, "CPU")
        config = ov_genai.VideoGenerationConfig()
        config.num_frames = 17
        config.height = 64
        config.width = 64
        config.num_inference_steps = 3
        pipe.set_generation_config(config)

        retrieved_config = pipe.get_generation_config()
        assert retrieved_config.num_frames == 17

    @pytest.mark.parametrize("video_generation_model", [LTX2_MODEL_ID], indirect=True)
    def test_ltx2_default_config(self, video_generation_model):
        pipe = ov_genai.Text2VideoPipeline(video_generation_model)
        config = pipe.get_generation_config()
        assert config.guidance_scale == pytest.approx(4.0)
        assert config.height == 512
        assert config.width == 768
        assert config.num_frames == 121
        assert config.num_inference_steps == 40
        assert config.max_sequence_length == 1024
        assert config.audio_guidance_scale is None
        # LTX-2.3's extra guidance terms stay unset on 2.0, which disables the extra passes
        assert config.stg_scale is None
        assert config.audio_stg_scale is None
        assert config.modality_scale is None
        assert config.audio_modality_scale is None
        assert config.audio_guidance_rescale is None
        assert config.spatio_temporal_guidance_blocks is None

    @pytest.mark.parametrize("video_generation_model", [LTX2_3_MODEL_ID], indirect=True)
    def test_ltx2_3_default_config(self, video_generation_model):
        """The 'perturbed_attn' transformer config key selects diffusers 0.40's LTX2Pipeline defaults."""
        pipe = ov_genai.Text2VideoPipeline(video_generation_model)
        config = pipe.get_generation_config()
        assert config.guidance_scale == pytest.approx(3.0)
        assert config.height == 512
        assert config.width == 768
        assert config.num_frames == 121
        assert config.num_inference_steps == 30
        assert config.max_sequence_length == 1024
        assert config.guidance_rescale == pytest.approx(0.7)
        assert config.audio_guidance_scale == pytest.approx(7.0)
        assert config.audio_guidance_rescale == pytest.approx(0.7)
        assert config.stg_scale == pytest.approx(1.0)
        assert config.audio_stg_scale == pytest.approx(1.0)
        assert config.modality_scale == pytest.approx(3.0)
        assert config.audio_modality_scale == pytest.approx(3.0)
        assert config.spatio_temporal_guidance_blocks == [28]

    @pytest.mark.parametrize("video_generation_model", [LTX2_MODEL_ID, LTX2_3_MODEL_ID], indirect=True)
    def test_audio_guidance_scale_roundtrip(self, video_generation_model):
        pipe = ov_genai.Text2VideoPipeline(video_generation_model)
        config = pipe.get_generation_config()
        config.audio_guidance_scale = 7.0
        pipe.set_generation_config(config)
        assert pipe.get_generation_config().audio_guidance_scale == pytest.approx(7.0)

    @pytest.mark.parametrize("video_generation_model", [LTX2_MODEL_ID, LTX2_3_MODEL_ID], indirect=True)
    def test_audio_guidance_scale_affects_audio(self, video_generation_model):
        pipe = ov_genai.Text2VideoPipeline(video_generation_model, "CPU")

        # negative prompt must differ from the prompt in token length: the tiny-random tokenizer
        # maps every input to the same token id, so equal lengths make CFG a no-op
        def run(audio_guidance_scale):
            return pipe.generate(
                "test prompt",
                negative_prompt="blurry, low quality, distorted",
                guidance_scale=3.0,
                audio_guidance_scale=audio_guidance_scale,
                generator=ov_genai.CppStdGenerator(42),
                **GEN_KWARGS,
            )

        low = run(1.5)
        high = run(7.0)
        assert not np.array_equal(np.array(low.audio.data), np.array(high.audio.data))

    @pytest.mark.parametrize("video_generation_model", [LTX2_3_MODEL_ID], indirect=True)
    def test_ltx2_3_modality_scale_below_threshold_disables_only_that_modality(self, video_generation_model):
        """A modality scale of 0.0 must drop its guidance term rather than weigh it by -1.

        Both modalities share one isolated transformer pass and each term is weighted 'scale - 1', while the
        enable predicate fires when *either* scale exceeds 1.0. So a modality left at 0.0 while the other is
        guided contributes a -1 term, which subtracts the isolated prediction instead of disabling the term
        the documented '<= 1.0 disables it' promises.

        Checked as an equivalence rather than per modality: the transformer is joint, so a term added to one
        modality reaches the other on the next step and neither output can be read in isolation. Both 0.0
        and 1.0 are documented as disabling, so the two must give the same result - and they only can if the
        term is dropped, since weighing it by 'scale - 1' gives -1 for 0.0 but 0 for 1.0.
        """
        pipe = ov_genai.Text2VideoPipeline(video_generation_model, "CPU")

        def run(**overrides):
            result = pipe.generate(
                "test prompt",
                negative_prompt="blurry, low quality, distorted",
                guidance_scale=3.0,
                stg_scale=0.0,
                audio_stg_scale=0.0,
                generator=ov_genai.CppStdGenerator(42),
                **dict(GEN_KWARGS, **overrides),
            )
            return np.array(result.video.data), np.array(result.audio.data)

        neutral_audio = run(modality_scale=3.0, audio_modality_scale=1.0)
        zero_audio = run(modality_scale=3.0, audio_modality_scale=0.0)
        neutral_video = run(modality_scale=1.0, audio_modality_scale=3.0)
        zero_video = run(modality_scale=0.0, audio_modality_scale=3.0)

        # Positive control: the shared pass runs and the guided modality's term really does land
        assert not np.array_equal(run(modality_scale=1.0, audio_modality_scale=1.0)[0], neutral_audio[0]), (
            "modality guidance did not change the output at all"
        )
        assert all(np.array_equal(a, b) for a, b in zip(neutral_audio, zero_audio)), (
            "audio_modality_scale=0.0 must disable the audio term, not weigh it by -1"
        )
        assert all(np.array_equal(a, b) for a, b in zip(neutral_video, zero_video)), (
            "modality_scale=0.0 must disable the video term, not weigh it by -1"
        )

    @pytest.mark.parametrize("video_generation_model", [LTX2_3_MODEL_ID], indirect=True)
    def test_ltx2_3_negative_prompt_survives_audio_only_guidance(self, video_generation_model):
        """guidance_scale=1.0 turns video guidance off, but LTX-2.3 defaults 'audio_guidance_scale' to 7.0,
        which keeps classifier-free guidance on, so the negative prompt must still reach it.

        It used to be dropped on the strength of the video scale alone, which left the audio pass guiding
        against an empty prompt while reporting that the negative prompt was merely 'ignored'.
        """
        pipe = ov_genai.Text2VideoPipeline(video_generation_model, "CPU")

        def run(**overrides):
            result = pipe.generate(
                "test prompt",
                guidance_scale=1.0,
                generator=ov_genai.CppStdGenerator(42),
                **dict(GEN_KWARGS, **overrides),
            )
            return np.array(result.audio.data)

        assert not np.array_equal(run(negative_prompt="blurry, low quality, distorted"), run())

    @pytest.mark.parametrize("video_generation_model", [LTX2_3_MODEL_ID], indirect=True)
    def test_ltx2_3_extra_guidance_changes_output(self, video_generation_model):
        """Each extra pass must actually move the result, otherwise a neutral-value test proves nothing."""
        pipe = ov_genai.Text2VideoPipeline(video_generation_model, "CPU")

        def run(**overrides):
            result = pipe.generate(
                "test prompt",
                negative_prompt="blurry, low quality, distorted",
                guidance_scale=3.0,
                generator=ov_genai.CppStdGenerator(42),
                # the tiny transformer has num_layers=1, so the 2.3 default of [28] is out of range
                spatio_temporal_guidance_blocks=[0],
                **dict(GEN_KWARGS, **overrides),
            )
            return np.array(result.video.data)

        off = run(stg_scale=0.0, audio_stg_scale=0.0, modality_scale=1.0, audio_modality_scale=1.0)
        stg = run(stg_scale=1.0, audio_stg_scale=1.0, modality_scale=1.0, audio_modality_scale=1.0)
        modality = run(stg_scale=0.0, audio_stg_scale=0.0, modality_scale=3.0, audio_modality_scale=3.0)
        assert not np.array_equal(off, stg), "Spatio-Temporal Guidance did not change the output"
        assert not np.array_equal(off, modality), "Modality isolation guidance did not change the output"

    @pytest.mark.parametrize("video_generation_model", [LTX2_3_MODEL_ID], indirect=True)
    def test_ltx2_3_out_of_range_stg_block_is_a_noop(self, video_generation_model):
        """Out-of-range indices are ignored, matching optimum-intel. The tiny fixture has one transformer
        block, so the 2.3 default of [28] perturbs nothing here — the reason the test above pins [0]."""
        pipe = ov_genai.Text2VideoPipeline(video_generation_model, "CPU")

        def run(blocks, stg_scale):
            result = pipe.generate(
                "test prompt",
                negative_prompt="blurry, low quality, distorted",
                guidance_scale=3.0,
                stg_scale=stg_scale,
                audio_stg_scale=stg_scale,
                modality_scale=1.0,
                audio_modality_scale=1.0,
                generator=ov_genai.CppStdGenerator(42),
                spatio_temporal_guidance_blocks=blocks,
                **GEN_KWARGS,
            )
            return np.array(result.video.data).astype(np.int16)

        off = run([0], 0.0)
        # An all-ones mask makes the STG pass reproduce the conditional prediction, so its delta is exactly 0
        assert np.array_equal(off, run([28], 1.0)), "index 28 must be ignored, not perturb block 0"
        assert not np.array_equal(off, run([0], 1.0)), "block 0 must perturb where block 28 cannot"

    @pytest.mark.parametrize("video_generation_model", [LTX2_MODEL_ID, LTX2_3_MODEL_ID], indirect=True)
    def test_taylorseer_rejected(self, video_generation_model):
        pipe = ov_genai.Text2VideoPipeline(video_generation_model, "CPU")
        with pytest.raises(RuntimeError, match="TaylorSeer"):
            pipe.generate("test prompt", taylorseer_config=ov_genai.TaylorSeerCacheConfig(), **GEN_KWARGS)

    @pytest.mark.parametrize("video_generation_model", [LTX2_MODEL_ID], indirect=True)
    @pytest.mark.parametrize(
        "decode_config",
        [
            {"decode_timestep": 0.0},
            {"decode_noise_scale": 0.0},
        ],
        ids=["zero-timestep", "zero-noise-scale"],
    )
    def test_ltx2_decode_controls_rejected(self, video_generation_model, decode_config):
        pipe = ov_genai.Text2VideoPipeline(video_generation_model, "CPU")
        with pytest.raises(RuntimeError, match="not supported for LTX2"):
            pipe.generate("test prompt", **GEN_KWARGS, **decode_config)

        config = pipe.get_generation_config()
        for key, value in decode_config.items():
            setattr(config, key, value)
        with pytest.raises(RuntimeError, match="not supported for LTX2"):
            pipe.decode(ov.Tensor(np.zeros([1, 1, 1], dtype=np.float32)), generation_config=config)

    @pytest.mark.parametrize("video_generation_model", [LTX_VIDEO_MODEL_ID, LTX2_MODEL_ID], indirect=True)
    def test_decode_metrics_initialized(self, video_generation_model):
        pipe = ov_genai.Text2VideoPipeline(video_generation_model, "CPU")
        latents = []

        def capture_latent(_step, _num_steps, latent):
            latents.append(ov.Tensor(np.array(latent.data, copy=True)))
            return True

        pipe.generate("test prompt", **{**GEN_KWARGS, "num_inference_steps": 1}, callback=capture_latent)
        assert len(latents) == 1

        metrics = pipe.decode(latents[0]).perf_metrics
        assert metrics.get_load_time() == 0.0
        assert metrics.get_generate_duration() == 0.0
        assert metrics.get_vae_encoder_infer_duration() == 0.0
        assert metrics.get_inference_duration() == pytest.approx(metrics.get_vae_decoder_infer_duration())

    @pytest.mark.parametrize("video_generation_model", [LTX2_MODEL_ID, LTX2_3_MODEL_ID], indirect=True)
    def test_image2video_rejected(self, video_generation_model):
        with pytest.raises(RuntimeError, match="LTX2Pipeline"):
            ov_genai.Image2VideoPipeline(video_generation_model)

    @pytest.mark.parametrize(
        "video_generation_model", [LTX_VIDEO_MODEL_ID, LTX2_MODEL_ID, LTX2_3_MODEL_ID], indirect=True
    )
    def test_cpp_std_generator(self, video_generation_model):
        pipe = ov_genai.Text2VideoPipeline(video_generation_model, "CPU")
        result = pipe.generate("test prompt", generator=ov_genai.CppStdGenerator(42), **GEN_KWARGS)
        assert result.video.shape == [1, 9, 32, 32, 3]

    @pytest.mark.parametrize(
        "video_generation_model", [LTX_VIDEO_MODEL_ID, LTX2_MODEL_ID, LTX2_3_MODEL_ID], indirect=True
    )
    def test_reshape(self, video_generation_model):
        pipe = ov_genai.Text2VideoPipeline(video_generation_model)
        pipe.reshape(1, 9, 32, 32, 3.0)
        pipe.compile("CPU")

        result = pipe.generate("test prompt", negative_prompt="bad quality", num_inference_steps=2)
        assert result.video.shape == [1, 9, 32, 32, 3]

    @pytest.mark.parametrize("video_generation_model", [LTX_VIDEO_MODEL_ID], indirect=True)
    def test_reshape_uses_configured_spatial_compression_ratio(self, video_generation_model, tmp_path):
        model_path = tmp_path / "ltx-spatial-compression-ratio"
        shutil.copytree(video_generation_model, model_path)

        config_path = model_path / "vae_decoder" / "config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["spatial_compression_ratio"] = 16
        config_path.write_text(json.dumps(config), encoding="utf-8")

        pipe = ov_genai.Text2VideoPipeline(model_path)
        pipe.reshape(1, 9, 16, 16, 3.0)

    @pytest.mark.parametrize(
        "video_generation_model", [LTX_VIDEO_MODEL_ID, LTX2_MODEL_ID, LTX2_3_MODEL_ID], indirect=True
    )
    def test_reshape_multiple_videos_with_cfg(self, video_generation_model):
        """Widest timestep shape: batch is num_videos_per_prompt * 2 when CFG is enabled."""
        pipe = ov_genai.Text2VideoPipeline(video_generation_model)
        pipe.reshape(2, 9, 32, 32, 3.0)
        pipe.compile("CPU")

        result = pipe.generate("test prompt", num_videos_per_prompt=2, **GEN_KWARGS)
        assert result.video.shape == [2, 9, 32, 32, 3]

    @pytest.mark.parametrize("video_generation_model", [LTX_VIDEO_MODEL_ID, LTX2_MODEL_ID], indirect=True)
    @pytest.mark.parametrize("sequence_length_offset", [-1, 1])
    def test_decode_rejects_mismatched_packed_sequence_length(self, video_generation_model, sequence_length_offset):
        pipe = ov_genai.Text2VideoPipeline(video_generation_model, "CPU")
        latents = []

        def capture_latent(_step, _num_steps, latent):
            latents.append(np.array(latent.data, copy=True))
            return True

        pipe.generate("test prompt", **GEN_KWARGS, callback=capture_latent)
        assert len(latents) == 1
        batch_size, sequence_length, feature_dimensions = latents[0].shape
        malformed = np.zeros(
            (batch_size, sequence_length + sequence_length_offset, feature_dimensions), dtype=np.float32
        )
        with pytest.raises(RuntimeError, match="Packed latent sequence length S"):
            pipe.decode(ov.Tensor(malformed))

    @pytest.mark.parametrize(
        "video_generation_model", [LTX_VIDEO_MODEL_ID, LTX2_MODEL_ID, LTX2_3_MODEL_ID], indirect=True
    )
    def test_generate_without_cfg_default_compile(self, video_generation_model):
        """Regression test: direct-compile constructor should work with guidance_scale <= 1."""
        pipe = ov_genai.Text2VideoPipeline(video_generation_model, "CPU")
        result = pipe.generate("test prompt", guidance_scale=1.0, **GEN_KWARGS)
        assert result.video.shape == [1, 9, 32, 32, 3]

    @pytest.mark.parametrize("video_generation_model", [LTX_VIDEO_MODEL_ID, LTX2_MODEL_ID], indirect=True)
    def test_generate_without_cfg_after_reshape_with_cfg(self, video_generation_model):
        """Test: reshape with CFG then generate without CFG should raise error."""
        pipe = ov_genai.Text2VideoPipeline(video_generation_model)
        pipe.reshape(1, 9, 32, 32, 3.0)
        pipe.compile("CPU")

        with pytest.raises(RuntimeError, match="guidance_scale <= 1 requested, but the compiled model expects CFG"):
            pipe.generate("test prompt", guidance_scale=1.0, **GEN_KWARGS)

    @pytest.mark.parametrize("video_generation_model", [LTX2_3_MODEL_ID], indirect=True)
    def test_ltx2_3_generate_without_cfg_after_reshape_with_cfg(self, video_generation_model):
        """Same check on 2.3, where audio_guidance_scale defaults to 7.0 and keeps CFG on by itself."""
        pipe = ov_genai.Text2VideoPipeline(video_generation_model)
        pipe.reshape(1, 9, 32, 32, 3.0)
        pipe.compile("CPU")

        # guidance_scale alone is not enough: CFG is requested when *either* modality asks for it
        result = pipe.generate("test prompt", guidance_scale=1.0, **GEN_KWARGS)
        assert result.video.shape == [1, 9, 32, 32, 3]

        with pytest.raises(RuntimeError, match="guidance_scale <= 1 requested, but the compiled model expects CFG"):
            pipe.generate("test prompt", guidance_scale=1.0, audio_guidance_scale=1.0, **GEN_KWARGS)

    @pytest.mark.parametrize("video_generation_model", [LTX2_3_MODEL_ID], indirect=True)
    def test_ltx2_3_reshape_sizes_cfg_batch_for_audio_guidance(self, video_generation_model):
        """reshape() is handed only the video guidance scale, but LTX-2.3's audio scale defaults to 7.0 and
        requests CFG on its own, so the CFG batch has to be sized for it. Otherwise generate() runs without
        guidance and the negative prompt becomes a no-op."""
        pipe = ov_genai.Text2VideoPipeline(video_generation_model)
        pipe.reshape(1, 9, 32, 32, 1.0)
        pipe.compile("CPU")

        def run(**overrides):
            result = pipe.generate(
                "test prompt",
                guidance_scale=1.0,
                generator=ov_genai.CppStdGenerator(42),
                **dict(GEN_KWARGS, **overrides),
            )
            return np.array(result.audio.data)

        assert not np.array_equal(run(negative_prompt="blurry, low quality, distorted"), run())

    @pytest.mark.parametrize("video_generation_model", [LTX2_3_MODEL_ID], indirect=True)
    def test_ltx2_3_extra_guidance_runs_after_static_reshape_with_cfg(self, video_generation_model):
        """CFG runs as two batch-N passes, so a transformer reshaped to a static batch still serves the
        batch-N extra guidance passes."""
        pipe = ov_genai.Text2VideoPipeline(video_generation_model)
        pipe.reshape(1, 9, 32, 32, 3.0)
        pipe.compile("CPU")

        def run(**overrides):
            result = pipe.generate(
                "test prompt",
                negative_prompt="blurry, low quality, distorted",
                guidance_scale=3.0,
                generator=ov_genai.CppStdGenerator(42),
                # the tiny transformer has num_layers=1, so the 2.3 default of [28] is out of range
                spatio_temporal_guidance_blocks=[0],
                **dict(GEN_KWARGS, **overrides),
            )
            return np.array(result.video.data)

        off = run(stg_scale=0.0, audio_stg_scale=0.0, modality_scale=1.0, audio_modality_scale=1.0)
        stg = run(stg_scale=1.0, audio_stg_scale=1.0, modality_scale=1.0, audio_modality_scale=1.0)
        modality = run(stg_scale=0.0, audio_stg_scale=0.0, modality_scale=3.0, audio_modality_scale=3.0)
        assert not np.array_equal(off, stg), "Spatio-Temporal Guidance was skipped after a static reshape"
        assert not np.array_equal(off, modality), "Modality isolation was skipped after a static reshape"

    @pytest.mark.parametrize(
        "video_generation_model", [LTX_VIDEO_MODEL_ID, LTX2_MODEL_ID, LTX2_3_MODEL_ID], indirect=True
    )
    def test_generate_with_cfg_after_reshape_without_cfg(self, video_generation_model):
        """Regression test: reshape without CFG then generate with CFG triggers rebuild."""
        pipe = ov_genai.Text2VideoPipeline(video_generation_model)
        pipe.reshape(1, 9, 32, 32, 1.0)
        pipe.compile("CPU")

        result = pipe.generate("test prompt", guidance_scale=3.0, **GEN_KWARGS)
        assert result.video.shape == [1, 9, 32, 32, 3]


class TestLTXVideoTransformer3DModel:
    def test_constructor(self, video_generation_model):
        model_path = Path(video_generation_model) / "transformer"
        if model_path.exists():
            model = ov_genai.LTXVideoTransformer3DModel(str(model_path))
            assert model is not None

    @pytest.mark.parametrize(
        "ratio_value",
        [pytest.param("missing", id="missing"), pytest.param(None, id="null"), pytest.param(0, id="zero")],
    )
    def test_constructor_falls_back_for_optional_compression_ratios(
        self, video_generation_model, tmp_path, ratio_value
    ):
        source_path = Path(video_generation_model)
        model_path = tmp_path / "model"
        shutil.copytree(source_path / "transformer", model_path / "transformer")
        (model_path / "vae_decoder").mkdir()

        source_config_path = source_path / "vae_decoder" / "config.json"
        config = json.loads(source_config_path.read_text(encoding="utf-8"))
        for key in ("spatial_compression_ratio", "temporal_compression_ratio"):
            if ratio_value == "missing":
                config.pop(key, None)
            else:
                config[key] = ratio_value
        for key in ("patch_size", "patch_size_t", "spatio_temporal_scaling"):
            config.pop(key, None)
        (model_path / "vae_decoder" / "config.json").write_text(json.dumps(config), encoding="utf-8")

        model = ov_genai.LTXVideoTransformer3DModel(str(model_path / "transformer"))
        model.reshape(1, 9, 128, 128, 128)

    def test_get_config(self, video_generation_model):
        model_path = Path(video_generation_model) / "transformer"
        if model_path.exists():
            model = ov_genai.LTXVideoTransformer3DModel(str(model_path))
            config = model.get_config()
            assert config is not None
            assert hasattr(config, "in_channels")
            assert hasattr(config, "patch_size")

    @pytest.mark.parametrize("static_shapes", [False, True])
    def test_infer_shared_timestep_shape(self, tmp_path, static_shapes):
        """A shared timestep is bound as [B, 1], unless a static reshape fixed it to [B, S]."""
        from openvino import opset13 as ops

        (tmp_path / "transformer").mkdir()
        (tmp_path / "vae_decoder").mkdir()
        hidden_states = ops.parameter([-1, -1, 4], np.float32, name="hidden_states")
        timestep = ops.parameter([-1, -1], np.float32, name="timestep")
        # Echo the bound timestep so its shape can be checked
        out_sample = ops.result(ops.add(timestep, ops.constant(0.0, np.float32)))
        for node, name in ((hidden_states, "hidden_states"), (timestep, "timestep"), (out_sample, "out_sample")):
            node.output(0).get_tensor().set_names({name})
        ov.save_model(ov.Model([out_sample], [hidden_states, timestep]), tmp_path / "transformer/openvino_model.xml")
        config = {"in_channels": 4, "patch_size": 1, "patch_size_t": 1}
        (tmp_path / "transformer/config.json").write_text(json.dumps(config))
        # 4x spatial and temporal VAE compression
        vae_config = dict(config, spatio_temporal_scaling=[True, True])
        (tmp_path / "vae_decoder/config.json").write_text(json.dumps(vae_config))

        transformer = ov_genai.LTXVideoTransformer3DModel(tmp_path / "transformer")
        if static_shapes:
            transformer.reshape(2, 5, 8, 4, 8)  # 2 latent frames x 2 x 1 = 4 tokens
        transformer.compile("CPU")
        output = transformer.infer(ov.Tensor(np.zeros((2, 4, 4), np.float32)), 500.0)
        assert list(output.shape) == [2, 4 if static_shapes else 1]

    def test_infer_shared_timestep_matches_per_token(self, video_generation_model):
        """The [B, 1] timestep gives the same output as the export run with a per-token [B, S] timestep."""
        path = Path(video_generation_model) / "transformer"
        baseline = ov.Core().compile_model(path / "openvino_model.xml", "CPU", {"INFERENCE_PRECISION_HINT": "f32"})
        batch, frames, height, width, text_length = 2, 3, 4, 2, 5
        tokens = frames * height * width
        rng = np.random.default_rng(42)
        inputs = {
            "hidden_states": rng.standard_normal(
                (batch, tokens, baseline.input("hidden_states").get_partial_shape()[2].get_length()), np.float32
            ),
            "encoder_hidden_states": rng.standard_normal(
                (batch, text_length, baseline.input("encoder_hidden_states").get_partial_shape()[2].get_length()),
                np.float32,
            ),
            "encoder_attention_mask": np.ones((batch, text_length), np.int64),
            "num_frames": np.array(frames, np.int64),
            "height": np.array(height, np.int64),
            "width": np.array(width, np.int64),
            "rope_interpolation_scale": np.array([4 / 25, 4, 4], np.float32),
        }
        expected = baseline({**inputs, "timestep": np.full((batch, tokens), 500.0, np.float32)})["out_sample"]

        transformer = ov_genai.LTXVideoTransformer3DModel(path)
        transformer.compile("CPU", INFERENCE_PRECISION_HINT="f32")
        for name, value in inputs.items():
            if name != "hidden_states":
                transformer.set_hidden_states(name, ov.Tensor(value))
        actual = transformer.infer(ov.Tensor(inputs["hidden_states"]), 500.0)
        np.testing.assert_allclose(actual.data, expected, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("video_generation_model", [LTX2_3_MODEL_ID], indirect=True)
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("static_shapes", [False, True])
def test_ltx2_singleton_timestep_matches_repeated(video_generation_model, batch, static_shapes):
    """Compare the wrapper's singleton modulation against the real export with per-token timesteps."""
    path = Path(video_generation_model) / "transformer"
    graph = ov.Core().read_model(path / "openvino_model.xml")
    rng = np.random.default_rng(42)
    inputs = {}
    video_length, audio_length, text_length = 6, 3, 5
    for port in graph.inputs:
        name = port.get_any_name()
        shape = port.get_partial_shape()
        if name == "timestep":
            value = np.full((batch, video_length), 500.0, np.float32)
        elif name == "audio_timestep":
            value = np.full((batch,), 500.0, np.float32)
        elif name in ("cross_modality_gate", "stg_perturbation_mask"):
            value = np.ones(shape.to_shape(), np.float32)
        elif "rotary_" in name:
            length = audio_length if name.startswith("audio") else video_length
            dims = (
                [batch, shape[1].get_length(), length, shape[3].get_length()]
                if len(shape) == 4
                else [batch, length, shape[2].get_length()]
            )
            value = rng.standard_normal(dims).astype(np.float32)
        elif name in ("hidden_states", "audio_hidden_states", "encoder_hidden_states", "audio_encoder_hidden_states"):
            length = {"hidden_states": video_length, "audio_hidden_states": audio_length}.get(name, text_length)
            value = rng.standard_normal((batch, length, shape[2].get_length())).astype(np.float32)
        elif name in ("encoder_attention_mask", "audio_encoder_attention_mask"):
            value = np.ones((batch, text_length), np.float32)
        else:
            pytest.fail(f"Uncovered transformer input: {name}")
        inputs[name] = value.astype(port.get_element_type().to_dtype())

    if static_shapes:
        graph.reshape({name: value.shape for name, value in inputs.items()})
    baseline = ov.Core().compile_model(graph, "CPU", {"INFERENCE_PRECISION_HINT": "f32"})
    expected = {port.get_any_name(): value.copy() for port, value in baseline(inputs).items()}

    transformer = ov_genai.LTX2VideoTransformer3DModel(path)
    if static_shapes:
        transformer.reshape(batch, 41, 32, 32, audio_length)
    transformer.compile("CPU", INFERENCE_PRECISION_HINT="f32")
    managed = {
        "hidden_states",
        "audio_hidden_states",
        "timestep",
        "audio_timestep",
        "cross_modality_gate",
        "stg_perturbation_mask",
    }
    for name, value in inputs.items():
        if name not in managed:
            transformer.set_hidden_states(name, ov.Tensor(value))
    actual = transformer.infer(ov.Tensor(inputs["hidden_states"]), ov.Tensor(inputs["audio_hidden_states"]), 500.0)
    for value, name in zip(actual, ("out_sample", "audio_out_sample")):
        np.testing.assert_allclose(value.data, expected[name], rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("video_generation_model", [LTX2_3_MODEL_ID], indirect=True)
@pytest.mark.parametrize("static_shapes", [False, True])
def test_ltx2_legacy_pipeline_microconditions(video_generation_model, static_shapes, tmp_path):
    """Run real decoders with an interface probe, comparing bound legacy scalars against fixed constants."""
    from openvino import opset13 as ops

    source = Path(video_generation_model)
    config = json.loads((source / "transformer/config.json").read_text())

    def make_pipeline(name, scalar_inputs):
        root = tmp_path / name
        root.mkdir()
        for component in source.iterdir():
            if component.name != "transformer":
                (root / component.name).symlink_to(component.resolve(), target_is_directory=component.is_dir())
        transformer_dir = root / "transformer"
        transformer_dir.mkdir()
        (transformer_dir / "config.json").write_text(json.dumps(config))
        parameters = {}

        def parameter(name, shape, dtype=np.float32):
            node = ops.parameter(shape, dtype, name=name)
            node.output(0).get_tensor().set_names({name})
            parameters[name] = node
            return node

        video = parameter("hidden_states", [-1, -1, config["in_channels"]])
        audio = parameter("audio_hidden_states", [-1, -1, config["audio_in_channels"]])
        parameter("timestep", [-1, -1])
        video_coords = parameter("video_coords", [-1, 3, -1, 2])
        audio_coords = parameter("audio_coords", [-1, 1, -1, 2])
        parameter("encoder_hidden_states", [-1, -1, config["cross_attention_dim"]])
        parameter("audio_encoder_hidden_states", [-1, -1, config["audio_cross_attention_dim"]])
        parameter("encoder_attention_mask", [-1, -1])
        parameter("audio_encoder_attention_mask", [-1, -1])

        # 9 frames at 32x32 -> [2, 1, 1] video latents and 9 audio latents at 24 fps.
        score = ops.constant(0.0, np.float32)
        for condition, expected in {
            "num_frames": 2,
            "height": 1,
            "width": 1,
            "audio_num_frames": 9,
            "fps": 24.0,
        }.items():
            value = (
                parameter(condition, [], np.float32 if condition == "fps" else np.int64)
                if scalar_inputs
                else ops.constant(expected)
            )
            score = ops.add(score, ops.divide(ops.convert(value, "f32"), ops.constant(expected, np.float32)))
        score = ops.multiply(score, ops.constant(0.01, np.float32))
        results = []
        for latent, coords, output_name in (
            (video, video_coords, "out_sample"),
            (audio, audio_coords, "audio_out_sample"),
        ):
            position = ops.multiply(ops.reduce_mean(coords, [0, 1, 2, 3], False), ops.constant(0.001, np.float32))
            value = ops.add(ops.multiply(latent, ops.constant(0.0, np.float32)), ops.add(score, position))
            result = ops.result(value)
            result.output(0).get_tensor().set_names({output_name})
            results.append(result)
        ov.save_model(ov.Model(results, list(parameters.values())), transformer_dir / "openvino_model.xml")
        pipe = ov_genai.Text2VideoPipeline(root)
        generation_config = pipe.get_generation_config()
        generation_config.max_sequence_length = 32
        generation_config.guidance_scale = 1.0
        generation_config.audio_guidance_scale = 1.0
        pipe.set_generation_config(generation_config)
        if static_shapes:
            pipe.reshape(1, 9, 32, 32, 1.0)
        pipe.compile("CPU", INFERENCE_PRECISION_HINT="f32")
        return pipe

    def generate(pipe):
        result = pipe.generate(
            "test prompt",
            generator=ov_genai.CppStdGenerator(42),
            frame_rate=24.0,
            guidance_scale=1.0,
            audio_guidance_scale=1.0,
            stg_scale=0.0,
            audio_stg_scale=0.0,
            modality_scale=1.0,
            audio_modality_scale=1.0,
            **GEN_KWARGS,
        )
        return result.video.data.copy(), result.audio.data.copy()

    expected = generate(make_pipeline("constant_conditions", False))
    actual = generate(make_pipeline("legacy_conditions", True))
    np.testing.assert_array_equal(actual[0], expected[0])
    np.testing.assert_array_equal(actual[1], expected[1])


class TestAutoEncoderKLLTXVideo:
    def test_constructor(self, video_generation_model):
        model_path = Path(video_generation_model) / "vae_decoder"
        if model_path.exists():
            vae = ov_genai.AutoencoderKLLTXVideo(str(model_path))
            assert vae is not None

    def test_get_config(self, video_generation_model):
        model_path = Path(video_generation_model) / "vae_decoder"
        if model_path.exists():
            vae = ov_genai.AutoencoderKLLTXVideo(str(model_path))
            config = vae.get_config()
            assert config is not None
            assert hasattr(config, "latent_channels")
            assert hasattr(config, "scaling_factor")


class TestAutoEncoderKLLTXVideoTimestepConditioning:
    @pytest.fixture()
    def conditioned_vae_path(self, tmp_path):
        decoder_path = tmp_path / "vae_decoder"
        transformer_path = tmp_path / "transformer"
        decoder_path.mkdir()
        transformer_path.mkdir()

        latent = ov.opset13.parameter([-1, 3, -1, -1, -1], np.float32, name="latent_sample")
        timestep = ov.opset13.parameter([-1], np.float32, name="timestep")
        timestep_5d = ov.opset13.reshape(
            timestep,
            ov.opset13.constant(np.array([-1, 1, 1, 1, 1], dtype=np.int64)),
            False,
        )
        sample = ov.opset13.add(latent, timestep_5d)
        sample.output(0).tensor.set_names({"sample"})
        ov.save_model(ov.Model([sample], [latent, timestep]), decoder_path / "openvino_model.xml")

        config = {
            "in_channels": 3,
            "latent_channels": 3,
            "out_channels": 3,
            "scaling_factor": 1.0,
            "block_out_channels": [1],
            "patch_size": 1,
            "patch_size_t": 1,
            "spatio_temporal_scaling": [False],
            "latents_mean_data": [0.0, 0.0, 0.0],
            "latents_std_data": [1.0, 1.0, 1.0],
            "timestep_conditioning": True,
        }
        (decoder_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
        (transformer_path / "config.json").write_text(
            json.dumps({"patch_size": 1, "patch_size_t": 1}), encoding="utf-8"
        )
        return decoder_path

    def test_compression_ratios_prefer_explicit_values_and_fall_back(self, conditioned_vae_path):
        config_path = conditioned_vae_path / "config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config.update({"spatial_compression_ratio": 32, "temporal_compression_ratio": 8})
        config_path.write_text(json.dumps(config), encoding="utf-8")

        explicit_config = ov_genai.AutoencoderKLLTXVideo(str(conditioned_vae_path)).get_config()
        assert explicit_config.spatial_compression_ratio == 32
        assert explicit_config.temporal_compression_ratio == 8

        config.update({"spatial_compression_ratio": None, "temporal_compression_ratio": None})
        config_path.write_text(json.dumps(config), encoding="utf-8")

        fallback_config = ov_genai.AutoencoderKLLTXVideo(str(conditioned_vae_path)).get_config()
        assert fallback_config.spatial_compression_ratio == 1
        assert fallback_config.temporal_compression_ratio == 1

    def test_decode_accepts_fp32_timestep(self, conditioned_vae_path):
        vae = ov_genai.AutoencoderKLLTXVideo(str(conditioned_vae_path))
        vae.compile("CPU")
        assert vae.get_config().timestep_conditioning is True
        latent = ov.Tensor(np.zeros([1, 3, 1, 1, 1], dtype=np.float32))
        timestep = ov.Tensor(np.ones([1], dtype=np.float32))

        default_decoded = np.array(vae.decode(latent).data, copy=True)
        conditioned_decoded = vae.decode(latent, timestep)

        np.testing.assert_array_equal(default_decoded, np.full([1, 1, 1, 1, 3], 128, dtype=np.uint8))
        np.testing.assert_array_equal(conditioned_decoded.data, np.full([1, 1, 1, 1, 3], 255, dtype=np.uint8))

    def test_unconditioned_decode_rejects_scalar_latent(self, conditioned_vae_path):
        config_path = conditioned_vae_path / "config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["timestep_conditioning"] = False
        config_path.write_text(json.dumps(config), encoding="utf-8")

        latent = ov.opset13.parameter([-1, 3, -1, -1, -1], np.float32, name="latent_sample")
        sample = ov.opset13.add(latent, ov.opset13.constant(np.float32(0)))
        sample.output(0).tensor.set_names({"sample"})
        ov.save_model(ov.Model([sample], [latent]), conditioned_vae_path / "openvino_model.xml")

        vae = ov_genai.AutoencoderKLLTXVideo(str(conditioned_vae_path))
        vae.compile("CPU")
        with pytest.raises(RuntimeError, match="latent input must be rank 5"):
            vae.decode(ov.Tensor(ov.Type.f32, ov.Shape([])))

    def test_decode_batch_uses_distinct_timesteps(self, conditioned_vae_path):
        vae = ov_genai.AutoencoderKLLTXVideo(str(conditioned_vae_path))
        vae.compile("CPU")
        latent = ov.Tensor(np.zeros([2, 3, 1, 1, 1], dtype=np.float32))
        timestep = ov.Tensor(np.array([0.0, 1.0], dtype=np.float32))

        decoded = vae.decode(latent, timestep)
        np.testing.assert_array_equal(decoded.data[:, 0, 0, 0, 0], [128, 255])

    def test_decode_rejects_batch_mismatched_with_compiled_vae(self, conditioned_vae_path):
        vae = ov_genai.AutoencoderKLLTXVideo(str(conditioned_vae_path))
        vae.reshape(2, 1, 1, 1)
        vae.compile("CPU")

        batch_latent = ov.Tensor(np.zeros([2, 3, 1, 1, 1], dtype=np.float32))
        assert vae.decode(batch_latent).shape[0] == 2
        assert vae.decode(batch_latent, ov.Tensor(np.zeros([2], dtype=np.float32))).shape[0] == 2

        single_latent = ov.Tensor(np.zeros([1, 3, 1, 1, 1], dtype=np.float32))
        with pytest.raises(RuntimeError, match="expected 2, got 1"):
            vae.decode(single_latent)
        with pytest.raises(RuntimeError, match="expected 2, got 1"):
            vae.decode(single_latent, ov.Tensor(np.zeros([1], dtype=np.float32)))

    def test_decode_rejects_non_fp32_timestep(self, conditioned_vae_path):
        vae = ov_genai.AutoencoderKLLTXVideo(str(conditioned_vae_path))
        vae.compile("CPU")
        latent = ov.Tensor(np.zeros([1, 3, 1, 1, 1], dtype=np.float32))
        timestep = ov.Tensor(np.zeros([1], dtype=np.int64))

        with pytest.raises(RuntimeError, match="must have f32 element type"):
            vae.decode(latent, timestep)

    def test_decode_rejects_mismatched_timestep_batch(self, conditioned_vae_path):
        vae = ov_genai.AutoencoderKLLTXVideo(str(conditioned_vae_path))
        vae.compile("CPU")
        latent = ov.Tensor(np.zeros([2, 3, 1, 1, 1], dtype=np.float32))
        timestep = ov.Tensor(np.zeros([1], dtype=np.float32))

        with pytest.raises(RuntimeError, match="batch size must match"):
            vae.decode(latent, timestep)


class TestAutoEncoderKLLTXVideoEncoder:
    @pytest.fixture(autouse=True)
    def require_encoder(self, video_generation_model):
        if not Path(video_generation_model, "vae_encoder").exists():
            pytest.skip("vae_encoder not available in test model")
        if not Path(video_generation_model, "vae_decoder").exists():
            pytest.skip("vae_decoder not available in test model")

    def _make_vae(self, video_generation_model, compiled=True):
        enc = str(Path(video_generation_model) / "vae_encoder")
        dec = str(Path(video_generation_model) / "vae_decoder")
        return ov_genai.AutoencoderKLLTXVideo(enc, dec, "CPU") if compiled else ov_genai.AutoencoderKLLTXVideo(enc, dec)

    def _encoder_output_name(self, video_generation_model):
        enc_xml = str(Path(video_generation_model) / "vae_encoder" / "openvino_model.xml")
        return ov.Core().read_model(enc_xml).outputs[0].get_any_name()

    def test_constructor_with_encoder(self, video_generation_model):
        assert self._make_vae(video_generation_model, compiled=False) is not None

    def test_encode_without_compile_raises(self, video_generation_model):
        vae = self._make_vae(video_generation_model, compiled=False)
        dummy = ov.Tensor(np.zeros([1, 3, 9, 32, 32], dtype=np.float32))
        with pytest.raises(RuntimeError, match="must be compiled first"):
            vae.encode(dummy, ov_genai.CppStdGenerator(42))

    def test_encode_without_encoder_raises(self, video_generation_model):
        decoder_path = Path(video_generation_model) / "vae_decoder"
        if not decoder_path.exists():
            pytest.skip("vae_decoder not available in test model")
        vae = ov_genai.AutoencoderKLLTXVideo(str(decoder_path))
        vae.compile("CPU")
        dummy = ov.Tensor(np.zeros([1, 3, 9, 32, 32], dtype=np.float32))
        with pytest.raises(RuntimeError, match="without 'VAE encoder' capability"):
            vae.encode(dummy, ov_genai.CppStdGenerator(42))

    def test_encode_output_shape(self, video_generation_model):
        vae = self._make_vae(video_generation_model)
        config = vae.get_config()
        dummy = ov.Tensor(np.zeros([1, 3, 9, 32, 32], dtype=np.float32))
        latent = vae.encode(dummy, ov_genai.CppStdGenerator(42))
        assert latent is not None
        shape = latent.shape
        assert len(shape) == 5, f"Expected 5D latent [B, C, F, H, W], got shape {shape}"
        assert shape[0] == 1
        assert shape[1] == config.latent_channels

    def test_encode_is_deterministic(self, video_generation_model):
        vae = self._make_vae(video_generation_model)
        video = ov.Tensor(np.ones([1, 3, 9, 32, 32], dtype=np.float32) * 0.5)
        latent1 = vae.encode(video, ov_genai.CppStdGenerator(42))
        latent2 = vae.encode(video, ov_genai.CppStdGenerator(42))
        np.testing.assert_array_equal(latent1.data, latent2.data)

    def test_encode_varies_with_seed(self, video_generation_model):
        vae = self._make_vae(video_generation_model)
        output_name = self._encoder_output_name(video_generation_model)
        video = ov.Tensor(np.ones([1, 3, 9, 32, 32], dtype=np.float32) * 0.5)
        latent1 = vae.encode(video, ov_genai.CppStdGenerator(42))
        latent2 = vae.encode(video, ov_genai.CppStdGenerator(99))
        if output_name == "latent_parameters":
            assert not np.array_equal(latent1.data, latent2.data), (
                "Different generator seeds should produce different latents"
            )
        elif output_name == "latent_sample":
            np.testing.assert_array_equal(latent1.data, latent2.data)
        else:
            pytest.skip(f"Unexpected encoder output name '{output_name}'")

    def test_encode_none_generator_raises_for_stochastic_encoder(self, video_generation_model):
        output_name = self._encoder_output_name(video_generation_model)
        if output_name != "latent_parameters":
            pytest.skip("Encoder is deterministic (latent_sample) — generator=None is valid")
        vae = self._make_vae(video_generation_model)
        video = ov.Tensor(np.ones([1, 3, 9, 32, 32], dtype=np.float32) * 0.5)
        with pytest.raises(RuntimeError, match="requires a non-null generator"):
            vae.encode(video, None)


class TestTaylorSeer:
    def test_taylorseer_custom_config(self, video_generation_model):
        """Test TaylorSeer with custom cache configuration.

        Uses disable_cache_before_step = N-1 and disable_cache_after_step = N so that
        TaylorSeer is only active on the last inference step.

        Verifies via callback that latents at steps 0..N-2 are identical between baseline
        and TaylorSeer runs, while the last step differs due to Taylor prediction.
        """
        num_inference_steps = 4
        generate_kwargs = dict(height=32, width=32, num_inference_steps=num_inference_steps)

        taylorseer_config = ov_genai.TaylorSeerCacheConfig()
        taylorseer_config.cache_interval = 2
        taylorseer_config.disable_cache_before_step = num_inference_steps - 1
        taylorseer_config.disable_cache_after_step = num_inference_steps  # never disable

        baseline_latents = []
        taylorseer_latents = []

        def make_callback(latents_list):
            def callback(step, num_steps, latent):
                latents_list.append(latent.data[:].copy())
                return False

            return callback

        pipe = ov_genai.Text2VideoPipeline(video_generation_model, "CPU")

        pipe.generate(
            "test prompt", callback=make_callback(baseline_latents), taylorseer_config=None, **generate_kwargs
        )
        ts_result = pipe.generate(
            "test prompt",
            taylorseer_config=taylorseer_config,
            callback=make_callback(taylorseer_latents),
            **generate_kwargs,
        )

        assert ts_result.video is not None
        assert len(baseline_latents) == num_inference_steps
        assert len(taylorseer_latents) == num_inference_steps

        # Steps 0..N-2: TaylorSeer inactive, latents must be identical to baseline
        for step in range(num_inference_steps - 1):
            assert np.array_equal(baseline_latents[step], taylorseer_latents[step]), (
                f"Step {step} latents differ unexpectedly — TaylorSeer should not be active yet"
            )

        # Last step: TaylorSeer prediction was used, result must differ from baseline
        assert not np.array_equal(baseline_latents[-1], taylorseer_latents[-1]), (
            "Last step latents are identical — TaylorSeer prediction should have changed the result"
        )

    def test_taylorseer_default_disabled(self, video_generation_model):
        """Test that TaylorSeer is disabled by default"""
        pipe = ov_genai.Text2VideoPipeline(video_generation_model, "CPU")
        assert pipe.get_generation_config().taylorseer_config is None

class TestLoRAVideoGeneration:
    def test_lora_adapters_constructor(self, video_generation_model):
        """Test that LoRA adapters can be passed to the constructor without error"""
        adapter_config = ov_genai.AdapterConfig()
        pipe = ov_genai.Text2VideoPipeline(video_generation_model, "CPU", adapters=adapter_config)
        assert pipe is not None

    def test_lora_adapters_generate(self, video_generation_model):
        """Test that LoRA adapters can be passed to generate() without error"""
        adapter_config = ov_genai.AdapterConfig()
        pipe = ov_genai.Text2VideoPipeline(video_generation_model, "CPU", adapters=adapter_config)

        result = pipe.generate(
            "test prompt", height=32, width=32, num_frames=9, num_inference_steps=2, adapters=adapter_config
        )
        assert result is not None
        assert result.video is not None

    def test_lora_adapters_default_from_constructor(self, video_generation_model):
        """Test that LoRA adapters passed to the constructor are used by default in generate()"""
        adapter_config = ov_genai.AdapterConfig()
        pipe = ov_genai.Text2VideoPipeline(video_generation_model, "CPU", adapters=adapter_config)
        result = pipe.generate(
            "test prompt",
            height=32,
            width=32,
            num_frames=9,
            num_inference_steps=2,
        )
        assert result is not None
        assert result.video is not None

    def test_transformer_has_set_adapters_method(self, video_generation_model):
        """Test that the LTXVideoTransformer3DModel has the set_adapters method"""
        model_path = Path(video_generation_model) / "transformer"
        assert model_path.exists(), f"Transformer subdirectory not found at: {model_path}"
        model = ov_genai.LTXVideoTransformer3DModel(str(model_path))
        model.compile("CPU")

        assert hasattr(model, "set_adapters")

        model.set_adapters(None)


class TestImage2VideoPipeline:
    GENERATE_KWARGS = dict(height=32, width=32, num_frames=9, num_inference_steps=2)

    @pytest.fixture(autouse=True)
    def require_encoder(self, video_generation_model):
        if not Path(video_generation_model, "vae_encoder").exists():
            pytest.skip("vae_encoder not present in test model")

    def _make_image(self, height=32, width=32):
        # Structured content: a uniform image makes conditioning-related assertions vacuous.
        image_data = np.random.randint(0, 255, (1, height, width, 3), dtype=np.uint8)
        return ov.Tensor(image_data)

    def test_constructor_without_encoder_raises(self, video_generation_model, tmp_path):
        no_encoder_dir = tmp_path / "no_encoder_model"
        no_encoder_dir.mkdir()
        import shutil

        for subdir in ["text_encoder", "transformer", "vae_decoder", "scheduler"]:
            src = Path(video_generation_model) / subdir
            if src.exists():
                shutil.copytree(src, no_encoder_dir / subdir)
        model_index = Path(video_generation_model) / "model_index.json"
        if model_index.exists():
            shutil.copy(model_index, no_encoder_dir / "model_index.json")
        with pytest.raises(RuntimeError, match="vae_encoder"):
            ov_genai.Image2VideoPipeline(str(no_encoder_dir))

    def test_generate_runs(self, video_generation_model):
        pipe = ov_genai.Image2VideoPipeline(video_generation_model, "CPU")
        image = self._make_image()
        result = pipe.generate(image, "test prompt", **self.GENERATE_KWARGS)
        assert result is not None
        assert result.video is not None
        assert result.video.data.shape == (1, 9, 32, 32, 3)

    def test_reshape(self, video_generation_model):
        pipe = ov_genai.Image2VideoPipeline(video_generation_model)
        pipe.reshape(1, 9, 32, 32, 3.0)
        pipe.compile("CPU")

        result = pipe.generate(self._make_image(), "test prompt", **self.GENERATE_KWARGS)
        assert result.video is not None
        assert result.video.data.shape == (1, 9, 32, 32, 3)

    def test_reshape_updates_generation_config(self, video_generation_model):
        pipe = ov_genai.Image2VideoPipeline(video_generation_model)
        pipe.reshape(1, 9, 32, 32, 3.0)

        config = pipe.get_generation_config()
        assert config.num_videos_per_prompt == 1
        assert config.num_frames == 9
        assert config.height == 32
        assert config.width == 32
        assert config.guidance_scale == 3.0

    def test_reshape_multiple_videos_per_prompt(self, video_generation_model):
        pipe = ov_genai.Image2VideoPipeline(video_generation_model)
        pipe.reshape(2, 9, 32, 32, 3.0)
        pipe.compile("CPU")

        result = pipe.generate(self._make_image(), "test prompt", **self.GENERATE_KWARGS, num_videos_per_prompt=2)
        assert result.video.data.shape == (2, 9, 32, 32, 3)

    def test_determinism(self, video_generation_model):
        pipe = ov_genai.Image2VideoPipeline(video_generation_model, "CPU")
        image = self._make_image()
        result1 = pipe.generate(image, "test prompt", **self.GENERATE_KWARGS, generator=ov_genai.CppStdGenerator(42))
        result2 = pipe.generate(image, "test prompt", **self.GENERATE_KWARGS, generator=ov_genai.CppStdGenerator(42))
        np.testing.assert_array_equal(result1.video.data, result2.video.data)

    @pytest.mark.parametrize("video_generation_model", [LTX_VIDEO_095_MODEL_ID], indirect=True)
    def test_ltx_video_095_timestep_conditioned_decode(self, video_generation_model):
        _assert_timestep_conditioned_decode(
            ov_genai.Image2VideoPipeline,
            video_generation_model,
            self._make_image(),
            "test prompt",
            **self.GENERATE_KWARGS,
        )

    def test_lora_passthrough(self, video_generation_model):
        adapter_config = ov_genai.AdapterConfig()
        pipe = ov_genai.Image2VideoPipeline(video_generation_model, "CPU")
        image = self._make_image()
        result = pipe.generate(image, "test prompt", **self.GENERATE_KWARGS, adapters=adapter_config)
        assert result.video is not None


# LTX2 text sequence length: LTX2TextConnectors.reshape(batch, seq_len) and
# LTX2VideoTransformer3DModel.reshape(batch, frames, height, width, audio_frames, text_seq_len).
# Omitted or -1 keeps the model's own text dimension; a positive value makes it static for every text input.
LTX2_TEXT_INPUTS = {
    "connectors": ("text_encoder_hidden_states", "attention_mask"),
    "transformer": (
        "encoder_hidden_states",
        "audio_encoder_hidden_states",
        "encoder_attention_mask",
        "audio_encoder_attention_mask",
    ),
}
TRANSFORMER_FRAMES, TRANSFORMER_SIZE, TRANSFORMER_AUDIO_FRAMES = 9, 32, 4
LTX2_MODELS = [LTX2_MODEL_ID, LTX2_3_MODEL_ID]
DEFAULT_TEXT_LEN_ARGS = pytest.mark.parametrize("default_args", [(), (-1,)], ids=["omitted", "minus_one"])


def _ir_inputs(model_dir, component):
    model = ov.Core().read_model(str(Path(model_dir) / component / "openvino_model.xml"))
    return {model_input.get_any_name(): model_input for model_input in model.inputs}


def _static_text_axis_copy(model_dir, component, text_len, dst):
    """Copy of a component whose text-length axis is static, to check that reshape() never makes it dynamic again."""
    src = Path(model_dir) / component
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("openvino_model.*"))
    model = ov.Core().read_model(str(src / "openvino_model.xml"))
    shapes = {}
    for name in LTX2_TEXT_INPUTS[component]:
        shape = model.input(name).get_partial_shape()
        shape[1] = ov.Dimension(text_len)
        shapes[name] = shape
    model.reshape(shapes)
    ov.save_model(model, str(dst / "openvino_model.xml"))
    return str(dst)


def _tensor(value, dtype=np.float32):
    return ov.Tensor(np.array(value, dtype=dtype, order="C"))  # keeps 0-d scalars 0-d


def _infer_connectors(connectors, inputs, embeddings_len, mask_len):
    channels = inputs["text_encoder_hidden_states"].get_partial_shape()[2].get_length()
    mask_dtype = inputs["attention_mask"].get_element_type().to_dtype()
    return connectors.infer(
        _tensor(np.ones((1, embeddings_len, channels))), _tensor(np.ones((1, mask_len)), mask_dtype)
    )


def _infer_transformer(transformer, model_dir, text_len, wrong_text_input=None):
    """One forward pass with every text input of length text_len, except `wrong_text_input` (one longer)."""
    ir = _ir_inputs(model_dir, "transformer")
    config = transformer.get_config()
    spatial = config.vae_scale_factors[1] * config.patch_size
    latent_frames = ((TRANSFORMER_FRAMES - 1) // config.vae_scale_factors[0] + 1) // config.patch_size_t
    latent_height = latent_width = TRANSFORMER_SIZE // spatial
    video_len = latent_frames * latent_height * latent_width
    audio_len = TRANSFORMER_AUDIO_FRAMES

    for name in LTX2_TEXT_INPUTS["transformer"]:
        length = text_len + 1 if name == wrong_text_input else text_len
        shape = (1, length)
        if name.endswith("hidden_states"):
            shape += (ir[name].get_partial_shape()[2].get_length(),)
        transformer.set_hidden_states(name, _tensor(np.ones(shape), ir[name].get_element_type().to_dtype()))
    # Works for both exports: coords inputs, or external RoPE cos/sin computed from the coords.
    # Legacy scalar inputs are bound only when the export has them; infer() sets the gate and the STG mask itself.
    transformer.set_rope_coords(_tensor(np.zeros((1, 3, video_len, 2))), _tensor(np.zeros((1, 1, audio_len, 2))))
    for name, value in (
        ("num_frames", latent_frames),
        ("height", latent_height),
        ("width", latent_width),
        ("audio_num_frames", audio_len),
    ):
        if name in ir:
            transformer.set_hidden_states(name, _tensor(value, np.int64))
    if "fps" in ir:
        transformer.set_hidden_states("fps", _tensor(24.0))
    video = _tensor(np.zeros((1, video_len, ir["hidden_states"].get_partial_shape()[2].get_length())))
    audio = _tensor(np.zeros((1, audio_len, ir["audio_hidden_states"].get_partial_shape()[2].get_length())))
    return transformer.infer(video, audio, 500.0)


def _compiled_connectors(path, *reshape_args):
    connectors = ov_genai.LTX2TextConnectors(path)
    connectors.reshape(1, *reshape_args)
    connectors.compile("CPU")
    return connectors


def _compiled_transformer(path, *reshape_args):
    transformer = ov_genai.LTX2VideoTransformer3DModel(path)
    transformer.reshape(
        1, TRANSFORMER_FRAMES, TRANSFORMER_SIZE, TRANSFORMER_SIZE, TRANSFORMER_AUDIO_FRAMES, *reshape_args
    )
    transformer.compile("CPU")
    return transformer


def _rejected_by_static_axis():
    """The compiled model's own input check, which only a static axis triggers. A dynamic axis still fails on a wrong
    length (the graph itself needs consistent lengths), but deeper inside, so the message tells the two apart."""
    return pytest.raises(RuntimeError, match=r"(?s)input tensor.*incompatible")


# A compiled model rejects a tensor of another length exactly when that axis is static, so accepting or rejecting
# a second length pins the reshaped dimension without reading it back. Every "rejected" check is paired with an
# "accepts" check of the expected length, so a rejection can only come from the text axis.
@pytest.mark.parametrize("video_generation_model", LTX2_MODELS, indirect=True)
class TestLTX2TextSequenceLength:
    @DEFAULT_TEXT_LEN_ARGS
    def test_connectors_default_keeps_dynamic_text_axis(self, video_generation_model, default_args):
        path = str(Path(video_generation_model) / "connectors")
        inputs = _ir_inputs(video_generation_model, "connectors")
        connectors = _compiled_connectors(path, *default_args)

        for length in (48, 40):
            _infer_connectors(connectors, inputs, length, length)

    @DEFAULT_TEXT_LEN_ARGS
    def test_connectors_default_keeps_static_text_axis(self, video_generation_model, default_args, tmp_path):
        path = _static_text_axis_copy(video_generation_model, "connectors", 64, tmp_path / "connectors")
        inputs = _ir_inputs(video_generation_model, "connectors")
        connectors = _compiled_connectors(path, *default_args)

        _infer_connectors(connectors, inputs, 64, 64)
        for embeddings_len, mask_len in ((48, 48), (48, 64), (64, 48)):
            with _rejected_by_static_axis():
                _infer_connectors(connectors, inputs, embeddings_len, mask_len)

    @pytest.mark.parametrize("static_source", [False, True], ids=["dynamic_model", "static_model"])
    def test_connectors_explicit_length_reshapes_embeddings_and_mask(
        self, video_generation_model, static_source, tmp_path
    ):
        path = str(Path(video_generation_model) / "connectors")
        if static_source:
            path = _static_text_axis_copy(video_generation_model, "connectors", 64, tmp_path / "connectors")
        inputs = _ir_inputs(video_generation_model, "connectors")
        connectors = _compiled_connectors(path, 48)

        _infer_connectors(connectors, inputs, 48, 48)
        other = 64 if static_source else 40  # the model's own length when static: an explicit value must override it
        for embeddings_len, mask_len in ((other, other), (other, 48), (48, other)):
            with _rejected_by_static_axis():
                _infer_connectors(connectors, inputs, embeddings_len, mask_len)

    @DEFAULT_TEXT_LEN_ARGS
    def test_transformer_default_keeps_dynamic_text_axis(self, video_generation_model, default_args):
        transformer = _compiled_transformer(str(Path(video_generation_model) / "transformer"), *default_args)

        for length in (24, 16):
            _infer_transformer(transformer, video_generation_model, length)

    @DEFAULT_TEXT_LEN_ARGS
    def test_transformer_default_keeps_static_text_axis(self, video_generation_model, default_args, tmp_path):
        path = _static_text_axis_copy(video_generation_model, "transformer", 32, tmp_path / "transformer")
        transformer = _compiled_transformer(path, *default_args)

        _infer_transformer(transformer, video_generation_model, 32)
        for name in LTX2_TEXT_INPUTS["transformer"]:
            with _rejected_by_static_axis():
                _infer_transformer(transformer, video_generation_model, 32, wrong_text_input=name)

    @pytest.mark.parametrize("static_source", [False, True], ids=["dynamic_model", "static_model"])
    def test_transformer_explicit_length_reshapes_embeddings_and_masks(
        self, video_generation_model, static_source, tmp_path
    ):
        path = str(Path(video_generation_model) / "transformer")
        if static_source:
            path = _static_text_axis_copy(video_generation_model, "transformer", 32, tmp_path / "transformer")
        transformer = _compiled_transformer(path, 24)

        _infer_transformer(transformer, video_generation_model, 24)
        for name in LTX2_TEXT_INPUTS["transformer"]:
            with _rejected_by_static_axis():
                _infer_transformer(transformer, video_generation_model, 24, wrong_text_input=name)

    @pytest.mark.parametrize("text_len", [0, -2])
    def test_invalid_text_length_is_rejected(self, video_generation_model, text_len):
        connectors = ov_genai.LTX2TextConnectors(str(Path(video_generation_model) / "connectors"))
        with pytest.raises(RuntimeError, match="must be -1 or a positive value"):
            connectors.reshape(1, text_len)
        transformer = ov_genai.LTX2VideoTransformer3DModel(str(Path(video_generation_model) / "transformer"))
        with pytest.raises(RuntimeError, match="must be -1 or a positive value"):
            transformer.reshape(
                1, TRANSFORMER_FRAMES, TRANSFORMER_SIZE, TRANSFORMER_SIZE, TRANSFORMER_AUDIO_FRAMES, text_len
            )

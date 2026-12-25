# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import json
import shutil

import pytest
import numpy as np
import openvino as ov
import openvino_genai as ov_genai

from utils.constants import NPUW_CPU_PROPERTIES
from utils.ov_genai_pipelines import should_skip_npuw_tests

FLUX_MODEL_ID = "tiny-random-flux"
FLUX2_KLEIN_MODEL_ID = "tiny-random-flux.2-klein"
QWEN_IMAGE_MODEL_ID = "tiny-random-qwenimage"
QWEN_IMAGE_21_MODEL_ID = "tiny-random-qwen-image-2.1"
SD3_MODEL_ID = "tiny-random-sd3"
SDXL_MODEL_ID = "tiny-random-sdxl"
ZIMAGE_MODEL_ID = "tiny-random-z-image-turbo"


def test_zimage_transformer_config_python_api(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"in_channels": 16, "out_channels": 16, "sample_size": 64}))

    config = ov_genai.ZImageTransformer2DModel.Config(config_path)

    assert config.in_channels == 16
    assert config.out_channels == 16
    assert config.sample_size == 64


@pytest.mark.parametrize("field", ["num_inference_steps", "num_images_per_prompt"])
def test_image_generation_config_rejects_zero(field):
    config = ov_genai.ImageGenerationConfig()
    setattr(config, field, 0)
    with pytest.raises(RuntimeError, match=f"'{field}' must be greater than 0"):
        config.validate()


@pytest.mark.parametrize("field", ["num_inference_steps", "num_images_per_prompt"])
def test_text2image_zero_raises_instead_of_crashing(image_generation_model, field):
    # Euler, Euler Ancestral and DDIM schedulers divide by num_inference_steps, and latent
    # preparation divides by the batch size, so 0 used to abort the process with SIGFPE
    pipe = ov_genai.Text2ImagePipeline(image_generation_model, "CPU")
    pipe.set_scheduler(
        ov_genai.Scheduler.from_config(
            f"{image_generation_model}/scheduler/scheduler_config.json", ov_genai.Scheduler.Type.EULER_DISCRETE
        )
    )
    with pytest.raises(RuntimeError, match=f"'{field}' must be greater than 0"):
        pipe.generate("test prompt", width=64, height=64, **{"num_inference_steps": 2, field: 0})


def get_random_image(height: int = 64, width: int = 64) -> ov.Tensor:
    image_data = np.random.randint(0, 255, (1, height, width, 3), dtype=np.uint8)
    return ov.Tensor(image_data)


def get_mask_image(height: int = 64, width: int = 64) -> ov.Tensor:
    mask_data = np.zeros((1, height, width, 3), dtype=np.uint8)
    mask_data[:, height//4:3*height//4, width//4:3*width//4, :] = 255
    return ov.Tensor(mask_data)


class TestImageGenerationCallback:
    def test_text2image_with_simple_callback(self, image_generation_model):
        pipe = ov_genai.Text2ImagePipeline(image_generation_model, "CPU")
        
        callback_calls = []
        
        def callback(step, num_steps, latent):
            callback_calls.append((step, num_steps))
            return False
        
        image = pipe.generate(
            "test prompt",
            width=64,
            height=64,
            num_inference_steps=2,
            callback=callback
        )
        
        assert len(callback_calls) > 0, "Callback should be called at least once"
        assert image is not None
    
    def test_text2image_with_stateful_callback(self, image_generation_model):
        pipe = ov_genai.Text2ImagePipeline(image_generation_model, "CPU")
        
        class ProgressTracker:
            def __init__(self):
                self.steps = []
                self.total = 0
            
            def reset(self, total):
                self.total = total
                self.steps = []
            
            def update(self, step):
                self.steps.append(step)
        
        tracker = ProgressTracker()
        
        def callback(step, num_steps, latent):
            if tracker.total != num_steps:
                tracker.reset(num_steps)
            tracker.update(step)
            return False
        
        image = pipe.generate(
            "test prompt",
            width=64,
            height=64,
            num_inference_steps=2,
            callback=callback
        )
        
        assert len(tracker.steps) > 0, "Callback should track steps"
        assert image is not None
    
    def test_text2image_callback_early_stop(self, image_generation_model):
        pipe = ov_genai.Text2ImagePipeline(image_generation_model, "CPU")
        
        callback_calls = []
        
        def callback(step, num_steps, latent):
            callback_calls.append(step)
            return step >= 1
        
        image = pipe.generate(
            "test prompt",
            width=64,
            height=64,
            num_inference_steps=5,
            callback=callback
        )
        
        assert len(callback_calls) <= 3, "Callback should stop early"
        assert image is not None
    
    def test_text2image_multiple_generates_with_callback(self, image_generation_model):
        pipe = ov_genai.Text2ImagePipeline(image_generation_model, "CPU")
        
        for i in range(3):
            callback_calls = []
            
            def callback(step, num_steps, latent):
                callback_calls.append(step)
                return False
            
            image = pipe.generate(
                f"test prompt {i}",
                width=64,
                height=64,
                num_inference_steps=2,
                callback=callback
            )
            
            assert len(callback_calls) > 0
            assert image is not None
    
    def test_image2image_with_callback(self, image_generation_model):
        pipe = ov_genai.Image2ImagePipeline(image_generation_model, "CPU")
        
        callback_calls = []
        
        def callback(step, num_steps, latent):
            callback_calls.append((step, num_steps))
            return False
        
        input_image = get_random_image()
        
        image = pipe.generate(
            "test prompt",
            input_image,
            strength=0.8,
            callback=callback
        )
        
        assert len(callback_calls) > 0
        assert image is not None
    
    def test_inpainting_with_callback(self, image_generation_model):
        pipe = ov_genai.InpaintingPipeline(image_generation_model, "CPU")
        
        callback_calls = []
        
        def callback(step, num_steps, latent):
            callback_calls.append((step, num_steps))
            return False
        
        input_image = get_random_image()
        mask_image = get_mask_image()
        
        image = pipe.generate(
            "test prompt",
            input_image,
            mask_image,
            callback=callback
        )
        
        assert len(callback_calls) > 0
        assert image is not None


    def test_callback_exception_does_not_crash(self, image_generation_model):
        # Regression test for: crash when generate() throws while a callback thread is running.
        # Destroying a joinable std::thread calls std::terminate(); the fix adds a destructor
        # to ThreadedCallbackWrapper that calls end() to join the thread before destruction.
        def callback(step, num_steps, latent):
            return False

        # Pass a tensor with wrong element type (f16 instead of u8) to trigger an exception
        # inside generate() while the callback thread is alive.
        wrong_type_image = ov.Tensor(np.zeros((1, 64, 64, 3), dtype=np.float16))

        pipe = ov_genai.Image2ImagePipeline(image_generation_model, "CPU")
        with pytest.raises(Exception):
            pipe.generate("test prompt", wrong_type_image, callback=callback, num_inference_steps=2)


class TestTaylorSeerImageGeneration:
    @pytest.mark.parametrize("image_generation_model", [FLUX_MODEL_ID], indirect=True)
    def test_flux_text2image_taylorseer_with_callback(self, image_generation_model):
        """Test Flux text2image with TaylorSeer and callback."""
        pipe = ov_genai.Text2ImagePipeline(image_generation_model, "CPU")

        # Configure TaylorSeer
        taylorseer_config = ov_genai.TaylorSeerCacheConfig()
        taylorseer_config.cache_interval = 5
        taylorseer_config.disable_cache_before_step = 2
        taylorseer_config.disable_cache_after_step = -1

        generation_config = pipe.get_generation_config()
        generation_config.taylorseer_config = taylorseer_config
        pipe.set_generation_config(generation_config)

        callback_calls = []

        def callback(step, num_steps, latent):
            callback_calls.append((step, num_steps))
            return False

        image = pipe.generate("test prompt", width=64, height=64, num_inference_steps=5, callback=callback)

        assert image is not None
        assert len(callback_calls) > 0

    @pytest.mark.parametrize("image_generation_model", [FLUX_MODEL_ID, SD3_MODEL_ID], indirect=True)
    def test_taylorseer_default_on(self, image_generation_model):
        """Test that TaylorSeer is enabled by default for Flux and StableDiffusion3 Text2Image pipelines."""
        pipe = ov_genai.Text2ImagePipeline(image_generation_model, "CPU")
        assert pipe.get_generation_config().taylorseer_config is not None


class TestImageGenerationOnNpuByNpuwCpu:
    def _construct_reshaped(self, model_dir):
        pipe = ov_genai.Text2ImagePipeline(model_dir)
        pipe.reshape(
            num_images_per_prompt=1, height=64, width=64, guidance_scale=pipe.get_generation_config().guidance_scale
        )
        return pipe

    def _get_generation_args(self):
        return {"prompt": "Will Smith eating spaghetti", "num_inference_steps": 5, "rng_seed": 69}

    @pytest.mark.skipif(**should_skip_npuw_tests())
    def test_image_generation_cpu_vs_npuw_cpu(self, image_generation_model):
        generation_args = self._get_generation_args()

        cpu_pipe = self._construct_reshaped(image_generation_model)
        cpu_pipe.compile("CPU")
        cpu_image = cpu_pipe.generate(**generation_args)


        npuw_pipe = self._construct_reshaped(image_generation_model)
        npuw_pipe.compile("NPU", **NPUW_CPU_PROPERTIES)
        npuw_image = npuw_pipe.generate(**generation_args)

        assert cpu_image.data.shape == npuw_image.data.shape
        assert (cpu_image.data == npuw_image.data).all()

    @pytest.mark.parametrize("image_generation_model", [SDXL_MODEL_ID], indirect=True)
    @pytest.mark.skipif(**should_skip_npuw_tests())
    @pytest.mark.transformers_lower_v5(reason="CVS-186071")
    def test_image_generation_cpu_vs_npuw_cpu_with_blob_model(self, image_generation_model):
        generation_args = self._get_generation_args()

        cpu_pipe = self._construct_reshaped(image_generation_model)
        cpu_pipe.compile("CPU")
        cpu_image = cpu_pipe.generate(**generation_args)

        npuw_pipe = self._construct_reshaped(image_generation_model)
        npuw_pipe.compile("NPU", **NPUW_CPU_PROPERTIES)
        npuw_pipe.export_model("tmp_blob_model")
        imported_npuw_pipe = ov_genai.Text2ImagePipeline(
            image_generation_model, "NPU", blob_path="tmp_blob_model", **NPUW_CPU_PROPERTIES
        )
        imported_npuw_image = imported_npuw_pipe.generate(**generation_args)

        assert cpu_image.data.shape == imported_npuw_image.data.shape
        assert (cpu_image.data == imported_npuw_image.data).all()


class TestImageGenerationWithBlobTensorModels:
    def _construct_reshaped(self, model_dir, pipeline_type=ov_genai.Text2ImagePipeline):
        pipe = pipeline_type(model_dir)
        pipe.reshape(
            num_images_per_prompt=1, height=64, width=64, guidance_scale=pipe.get_generation_config().guidance_scale
        )
        pipe.compile("CPU")
        return pipe

    def _get_generation_args(self):
        return {
            "prompt": "Will Smith eating spaghetti",
            "num_inference_steps": 5,
            "rng_seed": 69,
            "width": 64,
            "height": 64,
            "num_images_per_prompt": 1,
        }

    def _read_blob_tensor(self, blob_dir, model_folder):
        from pathlib import Path

        blob_path = Path(blob_dir) / model_folder / "openvino_model.blob"
        try:
            with open(blob_path, "rb") as file:
                binary_data = file.read()
            return ov.Tensor(np.frombuffer(binary_data, dtype=np.uint8))
        except Exception as e:
            raise RuntimeError(f"Failed to read blob tensor from {blob_path}: {e}")

    def _read_tokenizer(self, model_dir, tokenizer_name="tokenizer"):
        tokenizer_path = model_dir / tokenizer_name
        try:
            return ov_genai.Tokenizer(str(tokenizer_path))
        except Exception as e:
            raise RuntimeError(f"Failed to read tokenizer from {tokenizer_path}: {e}")

    def _load_blob_pipeline(self, model_dir, blob_dir, pipeline_type=ov_genai.Text2ImagePipeline):
        from pathlib import Path

        model_dir = Path(model_dir)
        tokenizer = self._read_tokenizer(model_dir)
        tokenizer_2 = self._read_tokenizer(model_dir, tokenizer_name="tokenizer_2")
        text_encoder_blob_tensor = self._read_blob_tensor(blob_dir, "text_encoder")
        text_encoder_2_blob_tensor = self._read_blob_tensor(blob_dir, "text_encoder_2")
        unet_blob_tensor = self._read_blob_tensor(blob_dir, "unet")
        vae_decoder_blob_tensor = self._read_blob_tensor(blob_dir, "vae_decoder")

        text_encoder = ov_genai.CLIPTextModel(
            text_encoder_blob_tensor,
            ov_genai.CLIPTextModel.Config(model_dir / "text_encoder" / "config.json"),
            tokenizer,
            "CPU",
        )

        text_encoder_2 = ov_genai.CLIPTextModelWithProjection(
            text_encoder_2_blob_tensor,
            ov_genai.CLIPTextModelWithProjection.Config(model_dir / "text_encoder_2" / "config.json"),
            tokenizer_2,
            "CPU",
        )

        vae_config = ov_genai.AutoencoderKL.Config(model_dir / "vae_decoder" / "config.json")
        if pipeline_type == ov_genai.Text2ImagePipeline:
            vae = ov_genai.AutoencoderKL(vae_decoder_blob_tensor, vae_config, "CPU")
        else:
            vae_encoder_blob_tensor = self._read_blob_tensor(blob_dir, "vae_encoder")
            vae = ov_genai.AutoencoderKL(
                vae_encoder_blob_tensor,
                vae_decoder_blob_tensor,
                vae_config,
                "CPU",
            )

        unet = ov_genai.UNet2DConditionModel(
            unet_blob_tensor,
            ov_genai.UNet2DConditionModel.Config(model_dir / "unet" / "config.json"),
            vae.get_vae_scale_factor(),
            "CPU",
        )

        blob_pipe = pipeline_type.stable_diffusion_xl(
            scheduler=ov_genai.Scheduler.from_config(model_dir / "scheduler" / "scheduler_config.json"),
            clip_text_model=text_encoder,
            clip_text_model_with_projection=text_encoder_2,
            unet=unet,
            vae=vae,
        )

        return blob_pipe

    @pytest.mark.parametrize("image_generation_model", [SDXL_MODEL_ID], indirect=True)
    def test_text2image_pipeline_with_blob_tensor_models(self, image_generation_model, tmp_path):
        blob_dir = tmp_path / "blob_model"
        generation_args = self._get_generation_args()

        general_pipe = self._construct_reshaped(image_generation_model)
        general_image = general_pipe.generate(**generation_args)
        general_pipe.export_model(blob_dir)

        blob_pipe = self._load_blob_pipeline(image_generation_model, blob_dir)
        blob_image = blob_pipe.generate(**generation_args)

        assert general_image.data.shape == blob_image.data.shape
        assert (general_image.data == blob_image.data).all()

    @pytest.mark.parametrize("image_generation_model", [SDXL_MODEL_ID], indirect=True)
    @pytest.mark.parametrize("pipeline_type", [ov_genai.Image2ImagePipeline, ov_genai.InpaintingPipeline])
    def test_image_conditioned_pipeline_with_blob_path(self, image_generation_model, tmp_path, pipeline_type):
        blob_dir = tmp_path / "blob_model"
        generation_args = self._get_generation_args()
        prompt = generation_args.pop("prompt")
        input_image = get_random_image()
        input_images = (
            [input_image] if pipeline_type == ov_genai.Image2ImagePipeline else [input_image, get_mask_image()]
        )

        general_pipe = self._construct_reshaped(image_generation_model, pipeline_type)
        general_image = general_pipe.generate(prompt, *input_images, **generation_args)
        general_pipe.export_model(blob_dir)

        blob_pipe = pipeline_type(image_generation_model, "CPU", blob_path=blob_dir)
        blob_image = blob_pipe.generate(prompt, *input_images, **generation_args)

        assert general_image.data.shape == blob_image.data.shape
        assert (general_image.data == blob_image.data).all()

    @pytest.mark.parametrize("image_generation_model", [SDXL_MODEL_ID], indirect=True)
    @pytest.mark.parametrize("pipeline_type", [ov_genai.Image2ImagePipeline, ov_genai.InpaintingPipeline])
    def test_image_conditioned_pipeline_with_blob_tensor_models(self, image_generation_model, tmp_path, pipeline_type):
        blob_dir = tmp_path / "blob_model"
        generation_args = self._get_generation_args()
        prompt = generation_args.pop("prompt")
        input_image = get_random_image()
        input_images = (
            [input_image] if pipeline_type == ov_genai.Image2ImagePipeline else [input_image, get_mask_image()]
        )

        general_pipe = self._construct_reshaped(image_generation_model, pipeline_type)
        general_image = general_pipe.generate(prompt, *input_images, **generation_args)
        general_pipe.export_model(blob_dir)

        blob_pipe = self._load_blob_pipeline(image_generation_model, blob_dir, pipeline_type)
        blob_image = blob_pipe.generate(prompt, *input_images, **generation_args)

        assert general_image.data.shape == blob_image.data.shape
        assert (general_image.data == blob_image.data).all()

    @pytest.mark.parametrize("image_generation_model", [FLUX_MODEL_ID], indirect=True)
    def test_image2image_blob_export_is_sdxl_only(self, image_generation_model, tmp_path):
        pipe = ov_genai.Image2ImagePipeline(image_generation_model)

        with pytest.raises(RuntimeError, match="Blob export is supported only for Stable Diffusion XL pipelines"):
            pipe.export_model(tmp_path / "blob_model")

    @pytest.mark.parametrize("image_generation_model", [FLUX_MODEL_ID], indirect=True)
    def test_inpainting_blob_export_is_sdxl_only(self, image_generation_model, tmp_path):
        pipe = ov_genai.InpaintingPipeline(image_generation_model)

        with pytest.raises(RuntimeError, match="Blob export is supported only for Stable Diffusion XL pipelines"):
            pipe.export_model(tmp_path / "blob_model")

    @pytest.mark.parametrize("image_generation_model", [FLUX_MODEL_ID], indirect=True)
    def test_text2image_blob_export_is_sdxl_only(self, image_generation_model, tmp_path):
        pipe = ov_genai.Text2ImagePipeline(image_generation_model)

        with pytest.raises(RuntimeError, match="Blob export is supported only for Stable Diffusion XL pipelines"):
            pipe.export_model(tmp_path / "blob_model")


class TestImageGeneration:
    @pytest.mark.parametrize(
        "image_generation_model", [FLUX2_KLEIN_MODEL_ID, QWEN_IMAGE_MODEL_ID, QWEN_IMAGE_21_MODEL_ID], indirect=True
    )
    def test_text2image(self, image_generation_model):
        pipe = ov_genai.Text2ImagePipeline(image_generation_model, "CPU")

        image = pipe.generate(
            "test prompt",
            width=64,
            height=64,
            num_inference_steps=2,
        )

        assert image is not None

    @pytest.mark.parametrize(
        "image_generation_model", [FLUX2_KLEIN_MODEL_ID, QWEN_IMAGE_MODEL_ID, QWEN_IMAGE_21_MODEL_ID], indirect=True
    )
    def test_text2image_with_callback(self, image_generation_model):
        pipe = ov_genai.Text2ImagePipeline(image_generation_model, "CPU")

        callback_calls = []

        def callback(step, num_steps, latent):
            callback_calls.append((step, num_steps))
            return False

        image = pipe.generate(
            "test prompt",
            width=64,
            height=64,
            num_inference_steps=2,
            callback=callback,
        )

        assert len(callback_calls) > 0, "Callback should be called at least once"
        assert image is not None

    @pytest.mark.parametrize("image_generation_model", [QWEN_IMAGE_MODEL_ID, QWEN_IMAGE_21_MODEL_ID], indirect=True)
    def test_text2image_with_negative_prompt(self, image_generation_model):
        pipe = ov_genai.Text2ImagePipeline(image_generation_model, "CPU")

        image = pipe.generate(
            "test prompt",
            negative_prompt="bad quality",
            width=64,
            height=64,
            num_inference_steps=2,
            guidance_scale=4.0,
        )

        assert image is not None

    @pytest.mark.parametrize(
        "image_generation_model", [FLUX2_KLEIN_MODEL_ID, QWEN_IMAGE_MODEL_ID, QWEN_IMAGE_21_MODEL_ID], indirect=True
    )
    def test_text2image_reshape_and_generate(self, image_generation_model):
        pipe = ov_genai.Text2ImagePipeline(image_generation_model)
        pipe.reshape(1, 128, 128, 3.5)
        pipe.compile("CPU")

        image = pipe.generate(
            "test prompt",
            num_inference_steps=2,
        )

        assert image is not None

    @pytest.mark.parametrize(
        "image_generation_model, strength",
        [
            (FLUX2_KLEIN_MODEL_ID, 0.8),
            (QWEN_IMAGE_MODEL_ID, 0.8),
            (QWEN_IMAGE_21_MODEL_ID, 1.0),
        ],
        indirect=["image_generation_model"],
    )
    def test_image2image(self, image_generation_model, strength):
        pipe = ov_genai.Image2ImagePipeline(image_generation_model, "CPU")

        input_image = get_random_image()

        image = pipe.generate(
            "test prompt",
            input_image,
            strength=strength,
            width=64,
            height=64,
            num_inference_steps=2,
        )

        assert image is not None

    @pytest.mark.parametrize(
        "image_generation_model, strength",
        [
            (FLUX2_KLEIN_MODEL_ID, 0.8),
            (QWEN_IMAGE_MODEL_ID, 0.8),
            (QWEN_IMAGE_21_MODEL_ID, 1.0),
        ],
        indirect=["image_generation_model"],
    )
    def test_image2image_with_callback(self, image_generation_model, strength):
        pipe = ov_genai.Image2ImagePipeline(image_generation_model, "CPU")

        callback_calls = []

        def callback(step, num_steps, latent):
            callback_calls.append((step, num_steps))
            return False

        input_image = get_random_image()

        image = pipe.generate(
            "test prompt",
            input_image,
            strength=strength,
            width=64,
            height=64,
            num_inference_steps=2,
            callback=callback,
        )

        assert len(callback_calls) > 0, "Callback should be called at least once"
        assert image is not None

    @pytest.mark.parametrize(
        "image_generation_model", [FLUX2_KLEIN_MODEL_ID, QWEN_IMAGE_MODEL_ID, QWEN_IMAGE_21_MODEL_ID], indirect=True
    )
    def test_image2image_with_list_of_images(self, image_generation_model):
        pipe = ov_genai.Image2ImagePipeline(image_generation_model, "CPU")

        image = pipe.generate(
            "test prompt",
            [get_random_image()],
            width=64,
            height=64,
            num_inference_steps=2,
        )

        assert image is not None

    @pytest.mark.parametrize("image_generation_model", [QWEN_IMAGE_21_MODEL_ID], indirect=True)
    def test_image2image_with_several_images(self, image_generation_model):
        pipe = ov_genai.Image2ImagePipeline(image_generation_model, "CPU")

        image = pipe.generate(
            "test prompt",
            [get_random_image(), get_random_image(height=96, width=48)],
            width=64,
            height=64,
            num_inference_steps=2,
        )

        assert image is not None

    @pytest.mark.parametrize("image_generation_model", [FLUX2_KLEIN_MODEL_ID, QWEN_IMAGE_MODEL_ID], indirect=True)
    def test_image2image_rejects_several_images(self, image_generation_model):
        pipe = ov_genai.Image2ImagePipeline(image_generation_model, "CPU")

        with pytest.raises(RuntimeError, match="conditioned on a single"):
            pipe.generate(
                "test prompt",
                [get_random_image(), get_random_image()],
                strength=0.8,
                width=64,
                height=64,
                num_inference_steps=2,
            )


class TestFluxDynamicShifting:
    # None checks the default for configs without time_shift_type
    @pytest.mark.parametrize("image_generation_model", [FLUX_MODEL_ID], indirect=True)
    @pytest.mark.parametrize("time_shift_type", ["exponential", "linear", None])
    def test_text2image_matches_optimum(self, image_generation_model, time_shift_type, tmp_path):
        import torch
        from optimum.intel import OVDiffusionPipeline

        model_path = tmp_path / "model"
        shutil.copytree(image_generation_model, model_path)
        config_path = model_path / "scheduler" / "scheduler_config.json"
        config = json.loads(config_path.read_text())
        config["use_dynamic_shifting"] = True
        config.pop("time_shift_type", None)
        if time_shift_type is not None:
            config["time_shift_type"] = time_shift_type
        config_path.write_text(json.dumps(config))

        properties = {"INFERENCE_PRECISION_HINT": "f32"}
        kwargs = {"prompt": "test prompt", "height": 64, "width": 64, "num_inference_steps": 4}

        genai_pipe = ov_genai.Text2ImagePipeline(model_path, "CPU", **properties)
        generation_config = genai_pipe.get_generation_config()
        generation_config.taylorseer_config = None
        genai_pipe.set_generation_config(generation_config)
        latents = []

        def callback(step, num_steps, latent):
            latents.append(np.array(latent.data, copy=True))
            return False

        genai_pipe.generate(generator=ov_genai.TorchGenerator(42), callback=callback, **kwargs)

        optimum_pipe = OVDiffusionPipeline.from_pretrained(model_path, ov_config=properties)
        generator = torch.Generator().manual_seed(42)
        reference = np.asarray(optimum_pipe(output_type="latent", generator=generator, **kwargs).images)

        assert latents[-1].shape == reference.shape
        np.testing.assert_allclose(latents[-1], reference, rtol=0, atol=1e-4)


# The transformer keeps the text and condition-image keys/values in its state: the first step runs the whole joint
# sequence and the later ones only the target image's tokens. The reference is optimum-intel on the same model with
# `use_kv_cache=False`, which runs the whole joint sequence at every step.
# f32 on both sides, so that the comparison does not depend on the CPU's default inference precision.
QWEN_IMAGE_21_F32_PROPERTIES = {"INFERENCE_PRECISION_HINT": "f32"}


class TestQwenImage21PrefixKVCache:
    PROMPT = "a red cat on a blue sofa"
    NUM_STEPS = 4
    SEED = 42

    @staticmethod
    def generate_genai_latents(pipe, *args, **kwargs):
        latents = []

        def callback(step, num_steps, latent):
            latents.append(np.array(latent.data, copy=True))
            return False

        generator = ov_genai.TorchGenerator(TestQwenImage21PrefixKVCache.SEED)
        pipe.generate(*args, generator=generator, callback=callback, **kwargs)
        return latents[-1]

    @staticmethod
    def generate_optimum_latents(pipe, **kwargs):
        import torch

        generator = torch.Generator().manual_seed(TestQwenImage21PrefixKVCache.SEED)
        return np.asarray(pipe(output_type="latent", use_kv_cache=False, generator=generator, **kwargs).images)

    @pytest.mark.parametrize("image_generation_model", [QWEN_IMAGE_21_MODEL_ID], indirect=True)
    @pytest.mark.parametrize(
        "guidance_scale, num_images_per_prompt",
        [(1.0, 1), (4.0, 1), (4.0, 2)],
        ids=["no_cfg", "cfg", "cfg_batch2"],
    )
    def test_text2image_matches_full_sequence(self, image_generation_model, guidance_scale, num_images_per_prompt):
        from optimum.intel import OVDiffusionPipeline

        kwargs = {
            "height": 64,
            "width": 64,
            "num_inference_steps": self.NUM_STEPS,
            "num_images_per_prompt": num_images_per_prompt,
        }
        genai_kwargs, optimum_kwargs = dict(kwargs), dict(kwargs)
        if guidance_scale > 1.0:
            genai_kwargs.update(negative_prompt="blurry", guidance_scale=guidance_scale)
            optimum_kwargs.update(negative_prompt="blurry", true_cfg_scale=guidance_scale)

        genai_pipe = ov_genai.Text2ImagePipeline(image_generation_model, "CPU", **QWEN_IMAGE_21_F32_PROPERTIES)
        latents = self.generate_genai_latents(genai_pipe, self.PROMPT, **genai_kwargs)

        optimum_pipe = OVDiffusionPipeline.from_pretrained(
            image_generation_model, ov_config=QWEN_IMAGE_21_F32_PROPERTIES
        )
        reference = self.generate_optimum_latents(optimum_pipe, prompt=self.PROMPT, **optimum_kwargs)

        assert latents.shape == reference.shape
        np.testing.assert_allclose(latents, reference, rtol=0, atol=1e-4)

    @pytest.mark.parametrize("image_generation_model", [QWEN_IMAGE_21_MODEL_ID], indirect=True)
    def test_image2image_cache(self, image_generation_model):
        from optimum.intel import OVPipelineForImage2Image
        from PIL import Image

        image = np.random.default_rng(0).integers(0, 255, (48, 80, 3), dtype=np.uint8)
        kwargs = {"height": 64, "width": 64, "num_inference_steps": self.NUM_STEPS, "negative_prompt": "blurry"}

        genai_pipe = ov_genai.Image2ImagePipeline(image_generation_model, "CPU", **QWEN_IMAGE_21_F32_PROPERTIES)
        latents = self.generate_genai_latents(
            genai_pipe, self.PROMPT, ov.Tensor(image[None]), guidance_scale=4.0, **kwargs
        )
        # The second generation starts from an empty cache again.
        latents_again = self.generate_genai_latents(
            genai_pipe, self.PROMPT, ov.Tensor(image[None]), guidance_scale=4.0, **kwargs
        )
        np.testing.assert_array_equal(latents, latents_again)

        optimum_pipe = OVPipelineForImage2Image.from_pretrained(
            image_generation_model, ov_config=QWEN_IMAGE_21_F32_PROPERTIES
        )
        reference = self.generate_optimum_latents(
            optimum_pipe, prompt=self.PROMPT, image=Image.fromarray(image), true_cfg_scale=4.0, **kwargs
        )
        assert latents.shape == reference.shape
        # GenAI preprocesses the condition image differently from optimum-intel (about 5e-2 apart without the cache), so
        # only a wrong cache, which moves the latents by much more, is caught here.
        np.testing.assert_allclose(latents, reference, rtol=0, atol=0.1)


@pytest.mark.xfail(reason="CVS-178687 z-image is not implemented in optimum-intel yet")
class TestZImageGeneration:
    @pytest.mark.parametrize("image_generation_model", [ZIMAGE_MODEL_ID], indirect=True)
    def test_zimage_reshape(self, image_generation_model):
        pipe = ov_genai.Text2ImagePipeline(image_generation_model)

        pipe.reshape(
            num_images_per_prompt=1,
            height=1024,
            width=1024,
            guidance_scale=0.0,
        )

    @pytest.mark.parametrize("image_generation_model", [ZIMAGE_MODEL_ID], indirect=True)
    def test_zimage_text2image(self, image_generation_model):
        pipe = ov_genai.Text2ImagePipeline(image_generation_model, "CPU")

        image = pipe.generate(
            "test prompt",
            width=512,
            height=512,
            num_inference_steps=2,
        )

        assert image is not None

    @pytest.mark.parametrize("image_generation_model", [ZIMAGE_MODEL_ID], indirect=True)
    def test_zimage_text2image_with_callback(self, image_generation_model):
        pipe = ov_genai.Text2ImagePipeline(image_generation_model, "CPU")

        callback_calls = []

        def callback(step, num_steps, latent):
            callback_calls.append((step, num_steps))
            return False

        image = pipe.generate(
            "test prompt",
            width=512,
            height=512,
            num_inference_steps=2,
            callback=callback,
        )

        assert len(callback_calls) > 0, "Callback should be called at least once"
        assert image is not None

    @pytest.mark.parametrize("image_generation_model", [ZIMAGE_MODEL_ID], indirect=True)
    def test_zimage_image2image(self, image_generation_model):
        pipe = ov_genai.Image2ImagePipeline(image_generation_model, "CPU")

        input_image = get_random_image(height=512, width=512)

        image = pipe.generate(
            "test prompt",
            input_image,
            strength=0.8,
            width=512,
            height=512,
            num_inference_steps=2,
        )

        assert image is not None

    @pytest.mark.parametrize("image_generation_model", [ZIMAGE_MODEL_ID], indirect=True)
    def test_zimage_image2image_with_callback(self, image_generation_model):
        pipe = ov_genai.Image2ImagePipeline(image_generation_model, "CPU")

        callback_calls = []

        def callback(step, num_steps, latent):
            callback_calls.append((step, num_steps))
            return False

        input_image = get_random_image(height=512, width=512)

        image = pipe.generate(
            "test prompt",
            input_image,
            strength=0.8,
            width=512,
            height=512,
            num_inference_steps=2,
            callback=callback,
        )

        assert len(callback_calls) > 0, "Callback should be called at least once"
        assert image is not None


class TestPNDMScheduler:
    @pytest.mark.parametrize("image_generation_model", [SDXL_MODEL_ID], indirect=True)
    def test_text2image_pndm_single_step(self, image_generation_model, tmp_path):
        import os
        import json

        scheduler_config = os.path.join(image_generation_model, "scheduler", "scheduler_config.json")
        with open(scheduler_config) as f:
            config = json.load(f)
        config["skip_prk_steps"] = True

        patched_config = str(tmp_path / "scheduler_config.json")
        with open(patched_config, "w") as f:
            json.dump(config, f)

        pipe = ov_genai.Text2ImagePipeline(image_generation_model, "CPU")
        pipe.set_scheduler(ov_genai.Scheduler.from_config(patched_config, ov_genai.Scheduler.Type.PNDM))

        image = pipe.generate(
            "test prompt",
            width=64,
            height=64,
            num_inference_steps=1,
        )

        assert image is not None

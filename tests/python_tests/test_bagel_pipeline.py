# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Tests for BAGEL: visual question answering with VLMPipeline, text-to-image with Text2ImagePipeline, image editing and
world-model frames with Image2ImagePipeline.

A tiny random BAGEL model is generated locally and exported with optimum-cli. The GenAI outputs are compared with
optimum-intel's OVModelForVisualCausalLM, which is tested against transformers in optimum-intel. The native genai-cli
export of the same checkpoint is checked against the optimum-cli one.
"""

import json
import shutil
import threading
from pathlib import Path

import numpy as np
import openvino as ov
import pytest
import torch
from optimum.intel import OVModelForVisualCausalLM
from PIL import Image
from transformers import AutoProcessor

import openvino_genai as ov_genai
from utils.bagel_test_assets import (
    prepare_tiny_bagel_genai_cli_path,
    prepare_tiny_bagel_ov_frames_path,
    prepare_tiny_bagel_ov_path,
)
from utils.constants import get_ov_cache_converted_models_dir
from genai_cli.utils import num_compressed_weight_nodes

PROMPT = "What is shown in this image?"
IMAGE_PROMPT = "A red bicycle leaning against a blue wall"
EDIT_PROMPT = "Make it green"
IMAGE_SIZE = 32
NUM_STEPS = 4
# BAGEL's text guidance scale, ImageGenerationConfig.guidance_scale
CFG_TEXT_SCALE = 4.0
CFG_IMG_SCALE = 2.0
F32 = {"INFERENCE_PRECISION_HINT": "f32"}

pytestmark = pytest.mark.bagel


@pytest.fixture(scope="module")
def bagel_ov_path() -> Path:
    return prepare_tiny_bagel_ov_path(get_ov_cache_converted_models_dir())


@pytest.fixture(scope="module")
def image2image(bagel_ov_path: Path) -> ov_genai.Image2ImagePipeline:
    return ov_genai.Image2ImagePipeline(bagel_ov_path, "CPU", **F32)


@pytest.fixture(scope="module")
def text2image(image2image) -> ov_genai.Text2ImagePipeline:
    # shares the compiled models of image2image
    return ov_genai.Text2ImagePipeline(image2image)


@pytest.fixture(scope="module")
def vlm(bagel_ov_path: Path) -> ov_genai.VLMPipeline:
    return ov_genai.VLMPipeline(bagel_ov_path, "CPU", **F32)


@pytest.fixture(scope="module")
def optimum_model(bagel_ov_path: Path) -> OVModelForVisualCausalLM:
    return OVModelForVisualCausalLM.from_pretrained(bagel_ov_path, ov_config=F32)


@pytest.fixture(scope="module")
def processor(bagel_ov_path: Path):
    return AutoProcessor.from_pretrained(bagel_ov_path)


@pytest.fixture(scope="module")
def image() -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)


@pytest.fixture(scope="module")
def images() -> list[np.ndarray]:
    rng = np.random.default_rng(1)
    # the last image is smaller, so the edited image (the VAE size of the last input) differs from the others
    return [rng.integers(0, 256, shape, dtype=np.uint8) for shape in ((48, 64, 3), (64, 48, 3), (20, 20, 3))]


def tensors(images: list[np.ndarray]) -> list[ov.Tensor]:
    return [ov.Tensor(np.ascontiguousarray(i[None])) for i in images]


def to_uint8(image: torch.Tensor) -> np.ndarray:
    """[1, 3, H, W] in [-1, 1] -> [H, W, 3] u8, as GenAI converts the VAE output."""
    pixels = ((image[0].permute(1, 2, 0).numpy() + 1.0) / 2.0).clip(0.0, 1.0)
    return (pixels * 255.0).astype(np.uint8)


def assert_close(actual: np.ndarray, expected: np.ndarray, what: str = "image"):
    assert actual.shape == expected.shape
    diff = np.abs(actual.astype(np.int32) - expected.astype(np.int32))
    assert diff.max() <= 1, f"{what}: max abs pixel diff {diff.max()}"


def noise(optimum_model, height: int, width: int, seed: int) -> torch.Tensor:
    """BAGEL draws its initial noise as numpy.random.RandomState(rng_seed).randn."""
    num_tokens = (height // optimum_model.latent_downsample) * (width // optimum_model.latent_downsample)
    return torch.from_numpy(np.random.RandomState(seed).randn(num_tokens, optimum_model._patch_dim).astype(np.float32))


def optimum_text(optimum_model, processor, inputs, max_new_tokens: int) -> str:
    output = optimum_model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return processor.tokenizer.decode(output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)


def test_text_matches_optimum(vlm, optimum_model, processor):
    max_new_tokens = 8
    genai_text = vlm.generate(PROMPT, max_new_tokens=max_new_tokens).texts[0]

    inputs = optimum_model.preprocess_inputs(text=PROMPT, processor=processor)
    assert genai_text == optimum_text(optimum_model, processor, inputs, max_new_tokens)


def set_image_normalization(model_dir: Path, **entries):
    """Sets or, for None, removes entries of the image processor in the preprocessor and processor configs."""
    for name, key in (("preprocessor_config.json", None), ("processor_config.json", "image_processor")):
        path = model_dir / name
        if not path.exists():
            continue
        config = json.loads(path.read_text())
        target = config[key] if key else config
        for entry, value in entries.items():
            if value is None:
                target.pop(entry, None)
            else:
                target[entry] = value
        path.write_text(json.dumps(config))


def vlm_score(model_dir: Path, image: np.ndarray) -> float:
    pipeline = ov_genai.VLMPipeline(model_dir, "CPU", **F32)
    return pipeline.generate(PROMPT, images=[ov.Tensor(image[None])], max_new_tokens=4, num_beams=2).scores[0]


def test_vlm_applies_bagel_normalization_defaults(bagel_ov_path, tmp_path, image):
    expected = vlm_score(bagel_ov_path, image)
    # without image_mean and image_std, the pixels are normalised to [-1, 1] as BagelImageProcessor does
    omitted = tmp_path / "omitted"
    shutil.copytree(bagel_ov_path, omitted)
    set_image_normalization(omitted, image_mean=None, image_std=None)
    assert vlm_score(omitted, image) == expected
    # explicit values still win
    explicit = tmp_path / "explicit"
    shutil.copytree(bagel_ov_path, explicit)
    set_image_normalization(explicit, image_mean=[0.0, 0.0, 0.0], image_std=[1.0, 1.0, 1.0])
    assert vlm_score(explicit, image) != expected


def test_multi_image_text_matches_optimum(vlm, optimum_model, processor, images):
    max_new_tokens = 8
    genai_text = vlm.generate(PROMPT, images=tensors(images), max_new_tokens=max_new_tokens).texts[0]

    content = [{"type": "image"}] * len(images) + [{"type": "text", "text": PROMPT}]
    prompt = processor.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True)
    inputs = processor(text=prompt, images=[Image.fromarray(i) for i in images], return_tensors="pt")
    assert genai_text == optimum_text(optimum_model, processor, inputs, max_new_tokens)


def test_text_to_image_matches_optimum(text2image, optimum_model, processor):
    seed = 7
    height, width = IMAGE_SIZE, IMAGE_SIZE // 2
    genai_image = text2image.generate(
        IMAGE_PROMPT, height=height, width=width, num_inference_steps=NUM_STEPS, rng_seed=seed
    ).data[0]

    inputs = processor(text=IMAGE_PROMPT, generation_mode="image", return_tensors="pt")
    optimum_image = optimum_model.generate(
        **inputs,
        generation_mode="image",
        height=height,
        width=width,
        num_inference_steps=NUM_STEPS,
        guidance_scale=CFG_TEXT_SCALE,
        latents=noise(optimum_model, height, width, seed),
    )
    assert_close(genai_image, to_uint8(optimum_image))

    metrics = text2image.get_performance_metrics()
    assert metrics.get_generate_duration() > 0
    # the text-guided and the unguided branch per step, as cfg_interval starts at 0.4
    assert len(metrics.raw_metrics.iteration_durations) == NUM_STEPS - 1
    assert metrics.get_vae_decoder_infer_duration() > 0


def test_edit_image_matches_optimum(image2image, optimum_model, processor, image):
    seed = 3
    inputs = processor(text=EDIT_PROMPT, images=[Image.fromarray(image)], generation_mode="image", return_tensors="pt")
    height, width = inputs["vae_pixel_values"].shape[-2:]

    edits = {}
    for cfg_img_scale in (1.0, CFG_IMG_SCALE):
        genai_image = image2image.generate(
            EDIT_PROMPT,
            ov.Tensor(image[None]),
            num_inference_steps=NUM_STEPS,
            cfg_img_scale=cfg_img_scale,
            rng_seed=seed,
        ).data[0]
        optimum_image = optimum_model.generate(
            **inputs,
            generation_mode="image",
            num_inference_steps=NUM_STEPS,
            guidance_scale=CFG_TEXT_SCALE,
            image_guidance_scale=cfg_img_scale,
            cfg_interval=(0.0, 1.0),
            cfg_renorm_type="text_channel",
            latents=noise(optimum_model, height, width, seed),
        )
        assert_close(genai_image, to_uint8(optimum_image), f"cfg_img_scale={cfg_img_scale}")
        edits[cfg_img_scale] = genai_image
    assert not np.array_equal(edits[1.0], edits[CFG_IMG_SCALE]), "cfg_img_scale has no effect"

    metrics = image2image.get_performance_metrics()
    assert metrics.get_vae_encoder_infer_duration() > 0
    assert "vision_embeddings" in metrics.get_text_encoder_infer_duration()


def test_multi_image_edit_matches_reference(image2image, optimum_model, processor, images, monkeypatch):
    """optimum-intel edits one image. The reference keeps its guidance loop and adds, as the interleaved inference of
    the original BAGEL, a VAE and a ViT block per image to the contexts that hold the input image."""
    seed = 5
    genai_image = image2image.generate(EDIT_PROMPT, tensors(images), num_inference_steps=NUM_STEPS, rng_seed=seed)

    per_image = [
        processor(text=EDIT_PROMPT, images=[Image.fromarray(i)], generation_mode="image", return_tensors="pt")
        for i in images
    ]
    add_vae_image, add_vit_image = optimum_model._add_vae_image, optimum_model._add_vit_image

    def add_images(context, _):
        for inputs in per_image:
            add_vae_image(context, inputs["vae_pixel_values"])
            add_vit_image(context, inputs["pixel_values"], inputs["image_position_ids"])

    monkeypatch.setattr(optimum_model, "_add_vae_image", add_images)
    monkeypatch.setattr(optimum_model, "_add_vit_image", lambda *args: None)
    last = per_image[-1]
    height, width = last["vae_pixel_values"].shape[-2:]
    optimum_image = optimum_model.generate(
        **last,
        generation_mode="image",
        num_inference_steps=NUM_STEPS,
        guidance_scale=CFG_TEXT_SCALE,
        image_guidance_scale=CFG_IMG_SCALE,
        cfg_interval=(0.0, 1.0),
        cfg_renorm_type="text_channel",
        latents=noise(optimum_model, height, width, seed),
    )

    assert (height, width) != tuple(per_image[0]["vae_pixel_values"].shape[-2:])
    assert list(genai_image.get_shape()) == [1, height, width, 3]
    assert_close(genai_image.data[0], to_uint8(optimum_image))


def reference_frames(optimum_model, processor, frames, prompt, num_frames, seed, monkeypatch) -> list[np.ndarray]:
    """optimum-intel's guidance loop over a window of the input frames' count: an input frame is a VAE and a ViT block,
    a generated frame its clean latent tokens only. The reference decodes the generated frames one by one."""
    per_frame = [
        processor(text=prompt, images=[Image.fromarray(f)], generation_mode="image", return_tensors="pt")
        for f in frames
    ]
    window = []
    for inputs in per_frame:
        latent = optimum_model.vae_encoder({"pixel_values": inputs["vae_pixel_values"].numpy()})["latent"]
        height, width = inputs["vae_pixel_values"].shape[-2:]
        window.append((optimum_model._patchify(latent), (height, width), inputs))
    height, width = window[-1][1]

    def add_window(context, _):
        for tokens, (h, w), inputs in window:
            optimum_model._latent_block(context, tokens, 0.0, optimum_model._latent_position_ids(h, w), True)
            if inputs is not None:
                add_vit_image(context, inputs["pixel_values"], inputs["image_position_ids"])

    add_vit_image = optimum_model._add_vit_image
    monkeypatch.setattr(optimum_model, "_add_vae_image", add_window)
    monkeypatch.setattr(optimum_model, "_add_vit_image", lambda *args: None)
    generated = []
    for k in range(num_frames):
        tokens = optimum_model.generate(
            **per_frame[-1],
            generation_mode="image",
            num_inference_steps=NUM_STEPS,
            guidance_scale=CFG_TEXT_SCALE,
            image_guidance_scale=CFG_IMG_SCALE,
            cfg_interval=(0.0, 1.0),
            cfg_renorm_type="text_channel",
            latents=noise(optimum_model, height, width, seed + k),
            output_type="latent",
        ).numpy()
        generated.append(tokens)
        window = window[1:] + [(tokens, (height, width), None)]
    monkeypatch.undo()

    return [
        to_uint8(
            torch.from_numpy(
                optimum_model.vae_decoder({"latents": optimum_model._unpatchify(tokens, height, width)})["image"]
            )
        )
        for tokens in generated
    ]


def test_frames_match_reference(image2image, optimum_model, processor, images, monkeypatch):
    num_frames, seed = 3, 11
    # the reference has no frame labels
    genai_frames = image2image.generate(
        EDIT_PROMPT,
        tensors(images),
        num_inference_steps=NUM_STEPS,
        rng_seed=seed,
        num_frames=num_frames,
        frame_labels=[],
    )

    expected = reference_frames(optimum_model, processor, images, EDIT_PROMPT, num_frames, seed, monkeypatch)
    assert genai_frames.get_element_type() == ov.Type.u8
    assert list(genai_frames.get_shape()) == [num_frames, *expected[0].shape]
    for k, (genai_frame, frame) in enumerate(zip(genai_frames.data, expected)):
        assert_close(genai_frame, frame, f"frame {k}")
    assert not np.array_equal(genai_frames.data[0], genai_frames.data[1])


def test_frames_decode_per_frame_without_dynamic_batch(image2image, bagel_ov_path, images, tmp_path):
    """Exports before the dynamic VAE decoder batch decode one frame per call, with the same frames."""
    decoder = ov.Core().read_model(bagel_ov_path / "openvino_vae_decoder_model.xml")
    shape = decoder.input().get_partial_shape()
    assert shape[0].is_dynamic
    shape[0] = 1
    decoder.reshape({decoder.input(): shape})
    for file in bagel_ov_path.iterdir():
        if not file.name.startswith("openvino_vae_decoder_model."):
            shutil.copy2(file, tmp_path / file.name)
    ov.save_model(decoder, tmp_path / "openvino_vae_decoder_model.xml", compress_to_fp16=False)
    static_pipe = ov_genai.Image2ImagePipeline(tmp_path, "CPU", **F32)

    kwargs = {"num_inference_steps": NUM_STEPS, "num_frames": 2}
    per_frame = static_pipe.generate(EDIT_PROMPT, tensors(images), **kwargs).data
    assert_close(per_frame, image2image.generate(EDIT_PROMPT, tensors(images), **kwargs).data)


def test_frames_with_frames_models(image2image, images):
    """An export with the 3-frame models encodes and decodes 3 same-size frames per call, with the frames of the
    single-frame models: a full chunk (3), the dynamic decoder (2) and a full plus a padded chunk (4)."""
    frames_pipe = ov_genai.Image2ImagePipeline(
        prepare_tiny_bagel_ov_frames_path(get_ov_cache_converted_models_dir()), "CPU", **F32
    )
    frames = [np.ascontiguousarray(i[:20, :20]) for i in images]
    for num_frames in (3, 2, 4):
        kwargs = {"num_inference_steps": NUM_STEPS, "rng_seed": 5, "num_frames": num_frames}
        batched = frames_pipe.generate(EDIT_PROMPT, tensors(frames), **kwargs).data
        single = image2image.generate(EDIT_PROMPT, tensors(frames), **kwargs).data
        assert batched.shape[0] == num_frames
        assert_close(batched, single, f"{num_frames} frames")


def test_frame_labels_match_optimum(image2image, optimum_model, processor, images):
    """The default frame labels and guidance are the original OpenVINO BAGEL world model demo's."""
    frames = [np.ascontiguousarray(i[:20, :20]) for i in images]
    labels = ["Frame 1 (t-2):", "Frame 2 (t-1):", "Frame 3 (t, current):"]
    kwargs = {"num_inference_steps": NUM_STEPS, "rng_seed": 3, "num_frames": 2}
    genai_frames = image2image.generate(EDIT_PROMPT, tensors(frames), **kwargs).data

    inputs = processor(
        text=EDIT_PROMPT, images=[Image.fromarray(f) for f in frames], generation_mode="image", return_tensors="pt"
    )
    label_ids = [processor(text=label, generation_mode="image", return_tensors="pt")["input_ids"] for label in labels]
    optimum_frames = optimum_model.generate_frames(
        **inputs,
        num_frames=2,
        num_inference_steps=NUM_STEPS,
        guidance_scale=CFG_TEXT_SCALE,
        image_guidance_scale=CFG_IMG_SCALE,
        cfg_renorm_type="text_channel",
        seed=kwargs["rng_seed"],
        frame_labels=label_ids,
    )
    for k, (genai_frame, frame) in enumerate(zip(genai_frames, optimum_frames)):
        assert_close(genai_frame, to_uint8(frame[None]), f"frame {k}")

    labeled = image2image.generate(EDIT_PROMPT, tensors(frames), frame_labels=labels, **kwargs).data
    assert np.array_equal(labeled, genai_frames)
    unlabeled = image2image.generate(EDIT_PROMPT, tensors(frames), frame_labels=[], **kwargs).data
    assert not np.array_equal(unlabeled, genai_frames)
    with pytest.raises(RuntimeError, match="one label per input frame"):
        image2image.generate(EDIT_PROMPT, tensors(frames), frame_labels=labels[:2], **kwargs)


GUIDANCE_OPTIONS = [
    ("timestep_shift", 1.0),
    ("timestep_shift", 6.0),
    ("cfg_interval", (0.0, 0.5)),
    ("cfg_interval", (0.6, 1.0)),
    ("cfg_renorm_min", 1.0),
]


def genai_value(value):
    """GenAI takes an interval as a list, the reference as a tuple."""
    return list(value) if isinstance(value, tuple) else value


@pytest.mark.parametrize("option, value", GUIDANCE_OPTIONS)
def test_text_to_image_guidance_options_match_optimum(text2image, optimum_model, processor, option, value):
    seed = 5
    # text_channel renormalisation is the one cfg_renorm_min acts on
    kwargs = {
        "height": IMAGE_SIZE,
        "width": IMAGE_SIZE,
        "num_inference_steps": NUM_STEPS,
        "rng_seed": seed,
        "cfg_renorm_type": "text_channel",
    }
    default = text2image.generate(IMAGE_PROMPT, **kwargs).data[0]
    genai_image = text2image.generate(IMAGE_PROMPT, **kwargs, **{option: genai_value(value)}).data[0]

    inputs = processor(text=IMAGE_PROMPT, generation_mode="image", return_tensors="pt")
    optimum_image = optimum_model.generate(
        **inputs,
        generation_mode="image",
        height=IMAGE_SIZE,
        width=IMAGE_SIZE,
        num_inference_steps=NUM_STEPS,
        guidance_scale=CFG_TEXT_SCALE,
        latents=noise(optimum_model, IMAGE_SIZE, IMAGE_SIZE, seed),
        cfg_renorm_type="text_channel",
        **{option: value},
    )
    assert_close(genai_image, to_uint8(optimum_image), f"{option}={value}")
    assert not np.array_equal(genai_image, default), f"{option}={value} has no effect"


@pytest.mark.parametrize("option, value", GUIDANCE_OPTIONS)
def test_edit_image_guidance_options_match_optimum(image2image, optimum_model, processor, image, option, value):
    seed = 2
    kwargs = {"num_inference_steps": NUM_STEPS, "rng_seed": seed}
    default = image2image.generate(EDIT_PROMPT, ov.Tensor(image[None]), **kwargs).data[0]
    genai_image = image2image.generate(
        EDIT_PROMPT, ov.Tensor(image[None]), **kwargs, **{option: genai_value(value)}
    ).data[0]

    inputs = processor(text=EDIT_PROMPT, images=[Image.fromarray(image)], generation_mode="image", return_tensors="pt")
    height, width = inputs["vae_pixel_values"].shape[-2:]
    # GenAI's edit defaults, which differ from the text-to-image ones
    optimum_kwargs = {"cfg_interval": (0.0, 1.0), "cfg_renorm_type": "text_channel", option: value}
    optimum_image = optimum_model.generate(
        **inputs,
        generation_mode="image",
        num_inference_steps=NUM_STEPS,
        guidance_scale=CFG_TEXT_SCALE,
        image_guidance_scale=CFG_IMG_SCALE,
        latents=noise(optimum_model, height, width, seed),
        **optimum_kwargs,
    )
    assert_close(genai_image, to_uint8(optimum_image), f"{option}={value}")
    assert not np.array_equal(genai_image, default), f"{option}={value} has no effect"


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"timestep_shift": 0.0}, "timestep_shift"),
        ({"timestep_shift": -3.0}, "timestep_shift"),
        ({"cfg_renorm_min": -0.5}, "cfg_renorm_min"),
        ({"cfg_interval": [0.8, 0.2]}, "cfg_interval"),
        ({"cfg_interval": [0.0, 1.5]}, "cfg_interval"),
        ({"cfg_interval": [0.1, 0.5, 0.9]}, "cfg_interval"),
    ],
)
def test_rejects_invalid_guidance_options(text2image, kwargs, match):
    with pytest.raises(RuntimeError, match=match):
        text2image.generate(IMAGE_PROMPT, height=IMAGE_SIZE, width=IMAGE_SIZE, num_inference_steps=NUM_STEPS, **kwargs)


@pytest.mark.parametrize("renorm", ["global", "channel", "text_channel"])
def test_edit_image_renorm_matches_optimum(image2image, optimum_model, processor, image, renorm):
    seed = 0
    genai_image = image2image.generate(
        EDIT_PROMPT, ov.Tensor(image[None]), num_inference_steps=NUM_STEPS, rng_seed=seed, cfg_renorm_type=renorm
    ).data[0]

    inputs = processor(text=EDIT_PROMPT, images=[Image.fromarray(image)], generation_mode="image", return_tensors="pt")
    height, width = inputs["vae_pixel_values"].shape[-2:]
    optimum_image = optimum_model.generate(
        **inputs,
        generation_mode="image",
        num_inference_steps=NUM_STEPS,
        guidance_scale=CFG_TEXT_SCALE,
        image_guidance_scale=CFG_IMG_SCALE,
        cfg_interval=(0.0, 1.0),
        cfg_renorm_type=renorm,
        latents=noise(optimum_model, height, width, seed),
    )
    assert_close(genai_image, to_uint8(optimum_image))

    with pytest.raises(RuntimeError, match="cfg_renorm_type"):
        image2image.generate(
            EDIT_PROMPT, ov.Tensor(image[None]), num_inference_steps=NUM_STEPS, cfg_renorm_type="local"
        )


def test_config_file(bagel_ov_path, image, tmp_path):
    """BAGEL_CONFIG_FILE: properties for all models and per model, the pipeline properties take precedence."""
    config_file = tmp_path / "config.json"
    config_file.write_text(
        json.dumps(
            {"INFERENCE_PRECISION_HINT": "bf16", "NUM_STREAMS": 1, "vae_decoder": {"PERFORMANCE_HINT": "LATENCY"}}
        )
    )
    pipe = ov_genai.Image2ImagePipeline(bagel_ov_path, "CPU", BAGEL_CONFIG_FILE=str(config_file), **F32)
    assert pipe.generate(EDIT_PROMPT, ov.Tensor(image[None]), num_inference_steps=NUM_STEPS).get_element_type() == (
        ov.Type.u8
    )

    # a property of the pipeline wins over the file: the invalid file value is never passed to the compiler
    config_file.write_text(json.dumps({"NUM_STREAMS": "invalid"}))
    with pytest.raises(RuntimeError):
        ov_genai.Text2ImagePipeline(bagel_ov_path, "CPU", BAGEL_CONFIG_FILE=str(config_file))
    ov_genai.Text2ImagePipeline(bagel_ov_path, "CPU", NUM_STREAMS="1", BAGEL_CONFIG_FILE=str(config_file))

    # also over the entry of one model
    config_file.write_text(json.dumps({"vae_decoder": {"NUM_STREAMS": "invalid"}}))
    with pytest.raises(RuntimeError):
        ov_genai.Text2ImagePipeline(bagel_ov_path, "CPU", BAGEL_CONFIG_FILE=str(config_file))
    ov_genai.Text2ImagePipeline(bagel_ov_path, "CPU", NUM_STREAMS="1", BAGEL_CONFIG_FILE=str(config_file))

    config_file.write_text(json.dumps({"vae_decoder_x": {"NUM_STREAMS": 1}}))
    with pytest.raises(RuntimeError, match="unknown model 'vae_decoder_x'"):
        ov_genai.Text2ImagePipeline(bagel_ov_path, "CPU", BAGEL_CONFIG_FILE=str(config_file))


def test_split_compile_time_property_is_not_passed_to_the_plugin(bagel_ov_path):
    # an unknown plugin property would fail the compilation
    ov_genai.Text2ImagePipeline(bagel_ov_path, "CPU", BAGEL_SPLIT_COMPILE_TIME=True)


@pytest.mark.parametrize("key", ["patch_size", "max_num_patches_per_side"])
def test_rejects_invalid_vision_config(bagel_ov_path, tmp_path, key):
    model_dir = tmp_path / "model"
    shutil.copytree(bagel_ov_path, model_dir)
    config_path = model_dir / "config.json"
    config = json.loads(config_path.read_text())
    config["vision_config"][key] = 0
    config_path.write_text(json.dumps(config))
    with pytest.raises(RuntimeError, match=f"vision_config.{key} must be positive"):
        ov_genai.VLMPipeline(model_dir, "CPU", **F32)


def test_malformed_config_json_is_not_a_bagel_export(tmp_path):
    (tmp_path / "config.json").write_text("{not json")
    # not detected as BAGEL: the error is the missing model_index.json of any other image generation model
    with pytest.raises(RuntimeError, match="model_index.json"):
        ov_genai.Text2ImagePipeline(tmp_path, "CPU")


def test_rejects_unsupported_arguments(text2image, image2image, image):
    tensor = ov.Tensor(image[None])
    with pytest.raises(RuntimeError, match="num_frames needs the input frames"):
        text2image.generate(IMAGE_PROMPT, num_frames=2)
    with pytest.raises(RuntimeError, match="num_frames must be positive"):
        image2image.generate(EDIT_PROMPT, [tensor], num_frames=0)
    with pytest.raises(RuntimeError, match="height and width can't be set"):
        image2image.generate(EDIT_PROMPT, tensor, height=IMAGE_SIZE, width=IMAGE_SIZE)
    with pytest.raises(RuntimeError, match="negative prompts"):
        text2image.generate(IMAGE_PROMPT, negative_prompt="blurry")
    with pytest.raises(RuntimeError, match="strength must be 1.0"):
        image2image.generate(EDIT_PROMPT, tensor, strength=0.5)
    with pytest.raises(RuntimeError, match="multiples of"):
        text2image.generate(IMAGE_PROMPT, height=IMAGE_SIZE + 1, width=IMAGE_SIZE)
    with pytest.raises(RuntimeError, match="num_images_per_prompt"):
        text2image.generate(IMAGE_PROMPT, num_images_per_prompt=0)
    with pytest.raises(RuntimeError, match="max_sequence_length is not supported"):
        text2image.generate(IMAGE_PROMPT, max_sequence_length=64)


@pytest.mark.parametrize(
    "field, value, match",
    [
        ("generator", ov_genai.CppStdGenerator(1), "generator is not supported"),
        ("max_sequence_length", 64, "max_sequence_length"),
    ],
)
def test_rejects_unsupported_generation_config_fields(text2image, field, value, match):
    config = text2image.get_generation_config()
    original = getattr(config, field)
    setattr(config, field, value)
    text2image.set_generation_config(config)
    try:
        with pytest.raises(RuntimeError, match=match):
            text2image.generate(IMAGE_PROMPT, height=IMAGE_SIZE, width=IMAGE_SIZE, num_inference_steps=NUM_STEPS)
    finally:
        setattr(config, field, original)
        text2image.set_generation_config(config)
    text2image.generate(IMAGE_PROMPT, height=IMAGE_SIZE, width=IMAGE_SIZE, num_inference_steps=NUM_STEPS)


def test_metrics_can_be_polled_while_generating(text2image):
    stop = threading.Event()
    errors = []

    def poll():
        while not stop.is_set():
            try:
                text2image.get_performance_metrics().get_generate_duration()
            except Exception as error:  # noqa: BLE001
                errors.append(error)
                return

    poller = threading.Thread(target=poll)
    poller.start()
    try:
        for seed in range(3):
            text2image.generate(
                IMAGE_PROMPT, height=IMAGE_SIZE, width=IMAGE_SIZE, num_inference_steps=NUM_STEPS, rng_seed=seed
            )
    finally:
        stop.set()
        poller.join()
    assert not errors
    assert text2image.get_performance_metrics().get_generate_duration() > 0


def test_rejects_explicit_paged_attention(bagel_ov_path):
    # the PagedAttention kernel only knows one bidirectional image block, BAGEL numbers its blocks 1, 2, ...
    with pytest.raises(RuntimeError, match="PagedAttention"):
        ov_genai.VLMPipeline(bagel_ov_path, "CPU", ATTENTION_BACKEND="PA", **F32)


def test_rejects_paged_attention_in_continuous_batching(bagel_ov_path):
    # ContinuousBatchingPipeline builds the inputs embedder itself, without going through VLMPipeline
    with pytest.raises(RuntimeError, match="PagedAttention"):
        ov_genai.ContinuousBatchingPipeline(bagel_ov_path, ov_genai.SchedulerConfig(), "CPU")


@pytest.mark.parametrize("shape", [(1, 48, 64, 1), (1, 48, 64, 4), (1, 0, 64, 3)])
def test_vlm_rejects_images_that_are_not_rgb(bagel_ov_path, shape):
    pipeline = ov_genai.VLMPipeline(bagel_ov_path, "CPU", **F32)
    with pytest.raises(RuntimeError, match="BAGEL expects"):
        pipeline.generate(PROMPT, images=[ov.Tensor(np.zeros(shape, np.uint8))], max_new_tokens=2)


def edit_with_normalization(model_dir: Path, image2image_image: np.ndarray, **entries) -> np.ndarray:
    set_image_normalization(model_dir, **entries)
    pipeline = ov_genai.Image2ImagePipeline(model_dir, "CPU", **F32)
    return pipeline.generate(
        EDIT_PROMPT, ov.Tensor(image2image_image[None]), num_inference_steps=NUM_STEPS, rng_seed=3
    ).data


def test_image_generation_applies_image_mean_and_std(bagel_ov_path, tmp_path, image):
    expected = edit_with_normalization(shutil.copytree(bagel_ov_path, tmp_path / "default"), image)
    # the BagelImageProcessor defaults are 0.5 / 0.5, also when the entries are omitted
    omitted = shutil.copytree(bagel_ov_path, tmp_path / "omitted")
    np.testing.assert_array_equal(edit_with_normalization(omitted, image, image_mean=None, image_std=None), expected)
    explicit_defaults = shutil.copytree(bagel_ov_path, tmp_path / "explicit_defaults")
    np.testing.assert_array_equal(
        edit_with_normalization(explicit_defaults, image, image_mean=[0.5] * 3, image_std=[0.5] * 3), expected
    )
    # explicit values reach both the ViT and the VAE inputs
    custom = shutil.copytree(bagel_ov_path, tmp_path / "custom")
    assert not np.array_equal(
        edit_with_normalization(custom, image, image_mean=[0.0, 0.0, 0.0], image_std=[1.0, 1.0, 1.0]), expected
    )


@pytest.mark.parametrize(
    "entries, match",
    [
        ({"image_mean": [0.5, 0.5]}, "image_mean must have 3 values"),
        ({"image_std": [0.5, 0.5, 0.5, 0.5]}, "image_std must have 3 values"),
        ({"image_std": [0.5, 0.0, 0.5]}, "image_std finite and positive"),
    ],
)
def test_rejects_invalid_image_normalization(bagel_ov_path, tmp_path, entries, match):
    model_dir = shutil.copytree(bagel_ov_path, tmp_path / "model")
    set_image_normalization(model_dir, **entries)
    with pytest.raises(RuntimeError, match=match):
        ov_genai.Image2ImagePipeline(model_dir, "CPU", **F32)


def test_rejects_oversized_vit_grid(bagel_ov_path, tmp_path, image):
    model_dir = tmp_path / "model"
    shutil.copytree(bagel_ov_path, model_dir)
    config_path = model_dir / "config.json"
    config = json.loads(config_path.read_text())
    # the processor still produces grids up to 4 x 4, whose position ids would alias the ones of other rows
    config["vision_config"]["max_num_patches_per_side"] = 1
    config_path.write_text(json.dumps(config))
    pipeline = ov_genai.Image2ImagePipeline(model_dir, "CPU", **F32)
    with pytest.raises(RuntimeError, match="exceeds max_num_patches_per_side"):
        pipeline.generate(EDIT_PROMPT, ov.Tensor(image[None]), num_inference_steps=NUM_STEPS)


def export_with_extra_output_dimension(model_dir: Path, tmp_path: Path, model_file: str, output_name: str) -> Path:
    """A copy of the export whose `output_name` output has an extra leading dimension of 1."""
    target = tmp_path / "incompatible"
    shutil.copytree(model_dir, target, ignore=shutil.ignore_patterns(model_file, Path(model_file).stem + ".bin"))
    # read from the original export: saving over the weights of a model that is still mapped would crash
    model = ov.Core().read_model(model_dir / model_file)
    outputs = []
    for result in model.get_results():
        source = result.input_value(0)
        if output_name in result.output(0).get_names():
            source.get_tensor().set_names(set())
            source = ov.opset13.unsqueeze(source, ov.opset13.constant(np.array([0], dtype=np.int64))).output(0)
            source.get_tensor().set_names({output_name})
        outputs.append(source)
    ov.save_model(
        ov.Model(outputs, model.get_parameters(), model.get_name()), target / model_file, compress_to_fp16=False
    )
    return target


@pytest.mark.parametrize(
    "model_file, output_name, pipeline, match",
    [
        ("openvino_transformer_model.xml", "v_t", "image2image", "v_t must be f32 with the shape of x_t"),
        ("openvino_vae_decoder_model.xml", "image", "image2image", r"VAE decoder must output f32 \[N, 3, H, W\]"),
        ("openvino_vision_embeddings_model.xml", "image_embeds", "vlm", "vision encoder must output"),
        ("openvino_transformer_model.xml", "present.0.key", "image2image", "present.0.key must have the shape"),
    ],
)
def test_rejects_incompatible_model_outputs(bagel_ov_path, tmp_path, image, model_file, output_name, pipeline, match):
    model_dir = export_with_extra_output_dimension(bagel_ov_path, tmp_path, model_file, output_name)
    with pytest.raises(RuntimeError, match=match):
        if pipeline == "vlm":
            ov_genai.VLMPipeline(model_dir, "CPU", **F32).generate(
                PROMPT, images=[ov.Tensor(image[None])], max_new_tokens=2
            )
        else:
            ov_genai.Image2ImagePipeline(model_dir, "CPU", **F32).generate(
                EDIT_PROMPT, ov.Tensor(image[None]), num_inference_steps=NUM_STEPS
            )


@pytest.mark.parametrize("keep", [0, 2])
def test_rejects_vae_encoder_output_with_wrong_batch(bagel_ov_path, tmp_path, image, keep):
    """The latent of one image is read as a full [1, C, H, W] tensor: an empty batch has no data, and a larger
    one would be silently truncated."""
    model_file = "openvino_vae_encoder_model.xml"
    target = tmp_path / "wrong_batch"
    shutil.copytree(bagel_ov_path, target, ignore=shutil.ignore_patterns(model_file, Path(model_file).stem + ".bin"))
    model = ov.Core().read_model(bagel_ov_path / model_file)
    outputs = []
    for result in model.get_results():
        source = result.input_value(0)
        names = result.output(0).get_names()
        source.get_tensor().set_names(set())
        if keep == 0:
            source = ov.opset13.slice(source, [0], [0], [1], [0]).output(0)
        else:
            source = ov.opset13.concat([source, source], 0).output(0)
        source.get_tensor().set_names(names)
        outputs.append(source)
    ov.save_model(
        ov.Model(outputs, model.get_parameters(), model.get_name()), target / model_file, compress_to_fp16=False
    )
    pipeline = ov_genai.Image2ImagePipeline(target, "CPU", **F32)
    with pytest.raises(RuntimeError, match="VAE latent must be an f32 tensor"):
        pipeline.generate(EDIT_PROMPT, ov.Tensor(image[None]), num_inference_steps=NUM_STEPS)


def test_callback(text2image):
    kwargs = {"height": IMAGE_SIZE, "width": IMAGE_SIZE, "num_inference_steps": NUM_STEPS, "rng_seed": 7}
    expected = text2image.generate(IMAGE_PROMPT, **kwargs).data

    calls = []

    def observe(step, num_steps, latent):
        calls.append((step, num_steps, latent.data.ndim))
        return False

    np.testing.assert_array_equal(text2image.generate(IMAGE_PROMPT, callback=observe, **kwargs).data, expected)
    # the last of the num_inference_steps timesteps is the end of the schedule, not a step
    assert calls == [(step, NUM_STEPS - 1, 2) for step in range(NUM_STEPS - 1)]

    # a callback that returns True cancels the generation, as in the other image generation pipelines
    calls.clear()

    def cancel(step, num_steps, latent):
        calls.append(step)
        return step == 1

    cancelled = text2image.generate(IMAGE_PROMPT, callback=cancel, **kwargs)
    assert calls == [0, 1]
    assert cancelled.get_size() == 1 and cancelled.get_element_type() == ov.Type.u8
    assert len(cancelled.get_shape()) == 0
    # the pipeline is usable after a cancelled generation
    np.testing.assert_array_equal(text2image.generate(IMAGE_PROMPT, **kwargs).data, expected)


def test_image_inputs(image2image, image):
    edited = image2image.generate(EDIT_PROMPT, ov.Tensor(image[None]), num_inference_steps=NUM_STEPS)
    # the output keeps the VAE resolution of the input: a 64x48 image resizes to 32x32 (vae_max_size=32, stride 16)
    assert edited.get_element_type() == ov.Type.u8
    assert list(edited.get_shape()) == [1, 32, 32, 3]

    height, width = image.shape[:2]
    wide = np.zeros((1, height, width + 16, 3), np.uint8)
    wide[0, :, 8 : 8 + width] = image
    roi = ov.Tensor(ov.Tensor(wide), ov.Coordinate([0, 0, 8, 0]), ov.Coordinate([1, height, 8 + width, 3]))
    assert not roi.is_continuous()
    np.testing.assert_array_equal(
        image2image.generate(EDIT_PROMPT, roi, num_inference_steps=NUM_STEPS).data, edited.data
    )


@pytest.mark.parametrize(
    "input_size, sizes, expected",
    [
        (48, {}, 32),  # vae_max_size of the model files
        (48, {"vae_min_size": 16, "vae_max_size": 16}, 16),
        (20, {}, 16),  # vae_min_size of the model files
        (20, {"vae_min_size": 32, "vae_max_size": 32}, 32),  # an input below vae_min_size is enlarged to it
    ],
)
def test_vae_size_override(image2image, input_size, sizes, expected):
    image = np.random.default_rng(2).integers(0, 256, (input_size, input_size, 3), dtype=np.uint8)
    edited = image2image.generate(EDIT_PROMPT, ov.Tensor(image[None]), num_inference_steps=NUM_STEPS, **sizes)
    assert list(edited.get_shape()) == [1, expected, expected, 3]


def test_vae_size_override_equals_edited_preprocessor_config(bagel_ov_path, image2image, image, tmp_path):
    """The sizes of generate() give the images of a model directory with vae_min_size and vae_max_size edited."""
    edited = tmp_path / "edited"
    shutil.copytree(bagel_ov_path, edited)
    set_image_normalization(edited, vae_min_size=16, vae_max_size=16)
    kwargs = {"num_inference_steps": NUM_STEPS, "rng_seed": 4}
    edited_config = ov_genai.Image2ImagePipeline(edited, "CPU", **F32).generate(
        EDIT_PROMPT, ov.Tensor(image[None]), **kwargs
    )
    overridden = image2image.generate(EDIT_PROMPT, ov.Tensor(image[None]), vae_min_size=16, vae_max_size=16, **kwargs)
    assert list(overridden.get_shape()) == [1, 16, 16, 3]
    np.testing.assert_array_equal(overridden.data, edited_config.data)


def test_frames_vae_size_override(image2image, images):
    frames = image2image.generate(
        EDIT_PROMPT, tensors(images), num_frames=2, num_inference_steps=NUM_STEPS, vae_min_size=16, vae_max_size=16
    )
    assert list(frames.get_shape()) == [2, 16, 16, 3]


def test_rejects_invalid_vae_sizes(image2image, image):
    tensor = ov.Tensor(image[None])
    with pytest.raises(RuntimeError, match="vae_min_size must be positive and at most vae_max_size"):
        image2image.generate(EDIT_PROMPT, tensor, vae_min_size=0)
    with pytest.raises(RuntimeError, match="vae_min_size must be positive and at most vae_max_size"):
        image2image.generate(EDIT_PROMPT, tensor, vae_min_size=48, vae_max_size=16)
    with pytest.raises(RuntimeError, match="exceeds"):
        image2image.generate(EDIT_PROMPT, tensor, vae_max_size=100000)


@pytest.mark.parametrize("option", ["vae_min_size", "vae_max_size"])
def test_rejects_vae_sizes_that_overflow_32_bits(image2image, image, option):
    # 4294967808 = 2**32 + 512 would wrap to 512 and pass the size checks
    with pytest.raises(RuntimeError, match="must fit in a 32-bit integer"):
        image2image.generate(EDIT_PROMPT, ov.Tensor(image[None]), **{option: 4294967808})


def test_rejects_set_scheduler(text2image, image2image, tmp_path):
    # BAGEL builds its own timestep schedule, so a scheduler would be accepted and silently ignored
    config = tmp_path / "scheduler_config.json"
    config.write_text(json.dumps({"_class_name": "PNDMScheduler", "num_train_timesteps": 1000, "skip_prk_steps": True}))
    scheduler = ov_genai.Scheduler.from_config(str(config), ov_genai.Scheduler.Type.PNDM)
    for pipeline in (text2image, image2image):
        with pytest.raises(RuntimeError, match="set_scheduler"):
            pipeline.set_scheduler(scheduler)


def test_image_processor_config_precedence_matches_the_vlm(bagel_ov_path, tmp_path, image):
    # processor_config.json (image_processor) wins over a standalone preprocessor_config.json, as in the VLM path
    model_dir = shutil.copytree(bagel_ov_path, tmp_path / "model")
    path = model_dir / "preprocessor_config.json"
    config = json.loads(path.read_text())
    config.update(vae_min_size=16, vae_max_size=16)
    path.write_text(json.dumps(config))
    edited = ov_genai.Image2ImagePipeline(model_dir, "CPU", **F32).generate(
        EDIT_PROMPT, ov.Tensor(image[None]), num_inference_steps=NUM_STEPS
    )
    assert list(edited.get_shape()) == [1, 32, 32, 3]


def test_empty_image_processor_entry_selects_the_defaults(bagel_ov_path, tmp_path, image):
    # an image_processor entry that is present but empty is the BAGEL defaults, not a reason to read the standalone file
    model_dir = shutil.copytree(bagel_ov_path, tmp_path / "model")
    (model_dir / "preprocessor_config.json").write_text(json.dumps({"vae_min_size": 16, "vae_max_size": 16}))
    (model_dir / "processor_config.json").write_text(json.dumps({"image_processor": {}}))
    # the 1024 pixel default does not fit the tiny model, while the standalone file's 16 would
    with pytest.raises(RuntimeError, match="vae_max_size 1024 exceeds"):
        ov_genai.Image2ImagePipeline(model_dir, "CPU", **F32).generate(
            EDIT_PROMPT, ov.Tensor(image[None]), num_inference_steps=NUM_STEPS
        )


@pytest.mark.parametrize("value", [-1, 1.5, "2", 2**62])
def test_rejects_invalid_model_dimensions(bagel_ov_path, tmp_path, value):
    # a negative size would wrap around to a huge size_t and pass the positivity checks
    model_dir = shutil.copytree(bagel_ov_path, tmp_path / "model")
    config_path = model_dir / "config.json"
    config = json.loads(config_path.read_text())
    config["text_config"]["num_hidden_layers"] = value
    config_path.write_text(json.dumps(config))
    with pytest.raises(RuntimeError, match="num_hidden_layers must be an integer"):
        ov_genai.Text2ImagePipeline(model_dir, "CPU", **F32)


def test_text_to_image_does_not_need_the_image_encoders(bagel_ov_path, tmp_path):
    model_dir = shutil.copytree(bagel_ov_path, tmp_path / "model")
    for pattern in ("*vision_embeddings*", "*vae_encoder*"):
        for file in model_dir.glob(pattern):
            file.unlink()
    pipeline = ov_genai.Text2ImagePipeline(model_dir, "CPU", **F32)
    image = pipeline.generate(
        IMAGE_PROMPT, height=IMAGE_SIZE, width=IMAGE_SIZE, num_inference_steps=NUM_STEPS, rng_seed=1
    )
    assert list(image.get_shape()) == [1, IMAGE_SIZE, IMAGE_SIZE, 3]


@pytest.mark.parametrize("size", [{"height": 0}, {"width": -2}, {"height": 0, "width": 0}])
def test_rejects_invalid_output_sizes(text2image, size):
    with pytest.raises(RuntimeError, match="height and width must be positive"):
        text2image.generate(IMAGE_PROMPT, num_inference_steps=NUM_STEPS, **size)


def test_cfg_renorm_min_above_one_does_not_amplify_the_guided_velocity(text2image):
    # optimum-intel clamps the scale with clamp(min=renorm_min, max=1.0): for renorm_min > 1 that is 1, as renorm_min=1
    kwargs = {"height": IMAGE_SIZE, "width": IMAGE_SIZE, "num_inference_steps": NUM_STEPS, "rng_seed": 5}
    np.testing.assert_array_equal(
        text2image.generate(IMAGE_PROMPT, cfg_renorm_min=2.0, **kwargs).data,
        text2image.generate(IMAGE_PROMPT, cfg_renorm_min=1.0, **kwargs).data,
    )


def test_tiny_timestep_shift_keeps_the_latents_finite(text2image):
    finite = []

    def callback(step, num_steps, latent):
        finite.append(bool(np.isfinite(latent.data).all()))
        return False

    text2image.generate(
        IMAGE_PROMPT,
        height=IMAGE_SIZE,
        width=IMAGE_SIZE,
        num_inference_steps=NUM_STEPS,
        timestep_shift=1e-8,
        callback=callback,
    )
    assert finite and all(finite)


def test_rejects_taylorseer_config(text2image):
    with pytest.raises(RuntimeError, match="TaylorSeer"):
        text2image.generate(
            IMAGE_PROMPT, num_inference_steps=NUM_STEPS, taylorseer_config=ov_genai.TaylorSeerCacheConfig()
        )


def test_num_images_per_prompt(text2image):
    kwargs = {"height": IMAGE_SIZE, "width": IMAGE_SIZE, "num_inference_steps": NUM_STEPS, "rng_seed": 7}
    both = text2image.generate(IMAGE_PROMPT, num_images_per_prompt=2, **kwargs).data
    assert both.shape[0] == 2
    np.testing.assert_array_equal(both[0], text2image.generate(IMAGE_PROMPT, **kwargs).data[0])
    np.testing.assert_array_equal(both[1], text2image.generate(IMAGE_PROMPT, **{**kwargs, "rng_seed": 8}).data[0])


def test_uncompiled_pipeline_can_be_converted(bagel_ov_path):
    # the conversion constructor keeps the uncompiled state, so the pipeline can be compiled later
    uncompiled = ov_genai.Image2ImagePipeline(bagel_ov_path)
    converted = ov_genai.Text2ImagePipeline(uncompiled)
    t2i = {"height": IMAGE_SIZE, "width": IMAGE_SIZE, "num_inference_steps": NUM_STEPS}
    with pytest.raises(RuntimeError, match="not compiled"):
        converted.generate(IMAGE_PROMPT, **t2i)
    converted.compile("CPU", **F32)
    assert converted.generate(IMAGE_PROMPT, **t2i).data.shape[0] == 1


def test_vlm_rejects_invalid_image_normalization(bagel_ov_path, tmp_path, image):
    model_dir = shutil.copytree(bagel_ov_path, tmp_path / "model")
    set_image_normalization(model_dir, image_std=[0.5, 0.0, 0.5])
    with pytest.raises(RuntimeError, match="image_std finite and positive"):
        ov_genai.VLMPipeline(model_dir, "CPU", **F32).generate(
            PROMPT, images=[ov.Tensor(image[None])], max_new_tokens=2
        )


def test_vlm_strided_image_matches_dense_copy(vlm, image):
    height, width = image.shape[:2]
    wide = np.zeros((1, height, width + 16, 3), np.uint8)
    wide[0, :, 8 : 8 + width] = image
    roi = ov.Tensor(ov.Tensor(wide), ov.Coordinate([0, 0, 8, 0]), ov.Coordinate([1, height, 8 + width, 3]))
    assert not roi.is_continuous()
    dense = ov.Tensor(np.ascontiguousarray(image[None]))
    assert (
        vlm.generate(PROMPT, images=[roi], max_new_tokens=8).texts[0]
        == vlm.generate(PROMPT, images=[dense], max_new_tokens=8).texts[0]
    )


def test_genai_cli_int4_export_compresses_language_models(vlm, image2image, image):
    """The default INT4 export compresses both language models and keeps the auxiliary models in FP16."""
    cli_path = prepare_tiny_bagel_genai_cli_path(get_ov_cache_converted_models_dir(), "int4")
    core = ov.Core()
    for name in ("openvino_language_model.xml", "openvino_transformer_model.xml"):
        counts = num_compressed_weight_nodes(core.read_model(cli_path / name))
        assert counts.get("int4", 0) > 0, f"{name} has no int4 weights: {counts}"
    for name in (
        "openvino_text_embeddings_model.xml",
        "openvino_vision_embeddings_model.xml",
        "openvino_vae_encoder_model.xml",
        "openvino_vae_decoder_model.xml",
    ):
        model = core.read_model(cli_path / name)
        assert num_compressed_weight_nodes(model) == {}, f"{name} must stay uncompressed"
        assert any(
            op.get_type_name() == "Constant" and op.get_output_element_type(0) == ov.Type.f16 for op in model.get_ops()
        ), f"{name} must keep FP16 weights"

    # the compressed artifacts run inference (the INT4 weights differ from the FP32 ones, so only the shapes are checked)
    tensor = ov.Tensor(image[None])
    cli_vlm = ov_genai.VLMPipeline(cli_path, "CPU", **F32)
    assert cli_vlm.generate(PROMPT, images=[tensor], max_new_tokens=8).texts[0]
    cli_image2image = ov_genai.Image2ImagePipeline(cli_path, "CPU", **F32)
    edited = cli_image2image.generate(EDIT_PROMPT, tensor, num_inference_steps=NUM_STEPS).data
    assert edited.shape == image2image.generate(EDIT_PROMPT, tensor, num_inference_steps=NUM_STEPS).data.shape


def test_genai_cli_export_matches_optimum_export(vlm, image2image, image):
    cli_path = prepare_tiny_bagel_genai_cli_path(get_ov_cache_converted_models_dir())
    tensor = ov.Tensor(image[None])
    cli_vlm = ov_genai.VLMPipeline(cli_path, "CPU", **F32)
    assert (
        cli_vlm.generate(PROMPT, images=[tensor], max_new_tokens=8).texts[0]
        == vlm.generate(PROMPT, images=[tensor], max_new_tokens=8).texts[0]
    )

    cli_image2image = ov_genai.Image2ImagePipeline(cli_path, "CPU", **F32)
    cli_text2image = ov_genai.Text2ImagePipeline(cli_image2image)
    text2image = ov_genai.Text2ImagePipeline(image2image)
    t2i = {"height": IMAGE_SIZE, "width": IMAGE_SIZE, "num_inference_steps": NUM_STEPS}
    assert_close(
        cli_text2image.generate(IMAGE_PROMPT, **t2i).data, text2image.generate(IMAGE_PROMPT, **t2i).data, "t2i"
    )
    assert_close(
        cli_image2image.generate(EDIT_PROMPT, tensor, num_inference_steps=NUM_STEPS).data,
        image2image.generate(EDIT_PROMPT, tensor, num_inference_steps=NUM_STEPS).data,
        "edit",
    )

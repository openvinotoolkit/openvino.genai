# BAGEL Python sample

`bagel.py` runs [BAGEL-7B-MoT](https://huggingface.co/ByteDance-Seed/BAGEL-7B-MoT), one model exported once, with the
GenAI pipelines: visual question answering (`vqa`) with `openvino_genai.VLMPipeline`, text-to-image generation (`t2i`)
with `openvino_genai.Text2ImagePipeline`, and image editing (`edit`) and next-frame prediction (`frames`) with
`openvino_genai.Image2ImagePipeline`. `VLMPipeline` loads the understanding half of the language model only.

## Download and convert the model

BAGEL is exported with optimum-intel from its transformers checkpoint. The export needs a transformers release and an
optimum-intel release with BAGEL support
([huggingface/optimum-intel#2126](https://github.com/huggingface/optimum-intel/pull/2126)), and neither is released yet.
Until then, install the experimental commits that the tests of this repository run against (pinned in
`.github/workflows/test_matrices`) after the shared requirements, which pin releases without BAGEL. They are unreviewed,
so use them for experiments only:

```sh
pip install --upgrade-strategy eager -r ../../export-requirements.txt
pip install "transformers @ git+https://github.com/huggingface/transformers.git@38b3e74123a005abfd071d2709bbbb017a7919e1"
pip install --no-deps "optimum-intel @ git+https://github.com/huggingface/optimum-intel.git@51010c42c76e3a1ffef57cf10df9b135ff8645c5"
hf download ByteDance-Seed/BAGEL-7B-MoT --local-dir BAGEL-7B-MoT
python -m transformers.models.bagel.convert_bagel_weights_to_hf --input_dir BAGEL-7B-MoT --output_dir BAGEL-7B-MoT-hf
optimum-cli export openvino -m BAGEL-7B-MoT-hf --task image-text-to-text --weight-format int4 --sym --group-size 128 \
    --ratio 1.0 --backup-precision int8_sym --group-size-fallback adjust --model-kwargs '{"num_frames": 3}' \
    BAGEL-7B-MoT-ov-int4
```

`--weight-format int4` compresses the language model only; use `--weight-format fp16` for an uncompressed model.
`--model-kwargs '{"num_frames": 3}'` adds the 3-frame vision and VAE models of `frames`.

`genai-cli` (`pip install openvino-genai[export]`) exports the converted checkpoint natively, without optimum-intel,
and defaults to the same INT4 settings:

```sh
genai-cli export -m BAGEL-7B-MoT-hf --weight-format int4 BAGEL-7B-MoT-ov-int4
```

## Run

Install the runtime dependencies:

```sh
pip install -r ../../deployment-requirements.txt
```

```sh
# visual question answering
python bagel.py BAGEL-7B-MoT-ov-int4 CPU vqa "Describe this image in one sentence." cats.jpg

# text-to-image, writes image.bmp
python bagel.py BAGEL-7B-MoT-ov-int4 CPU t2i "A red bicycle leaning against a blue wall, photo"

# image editing, writes image.bmp at the VAE resolution of the input image
python bagel.py BAGEL-7B-MoT-ov-int4 CPU edit "Make the bicycle green" bicycle.png

# several images, in the order the prompt refers to them; editing outputs the size of the last image
python bagel.py BAGEL-7B-MoT-ov-int4 CPU vqa "What do these images have in common?" cats.jpg dog.jpg bird.jpg
python bagel.py BAGEL-7B-MoT-ov-int4 CPU edit "Put the cat from the first image on the sofa of the second" cat.jpg sofa.jpg
```

The images can also be consecutive frames of a video, oldest first, for example from a robot camera. Say in the prompt
that they are consecutive frames, then ask for the next action (`vqa`) or for the next frame (`edit`, which outputs the
size of the last frame):

```sh
python bagel.py BAGEL-7B-MoT-ov-int4 CPU vqa "The images above are consecutive frames from a robot camera, ordered from oldest to newest. The task of the robot is: put the white mug on the left plate. Based on the motion across the frames, what should the robot arm do next? Answer with one short imperative sentence describing only the next action." frame_0.png frame_1.png frame_2.png
python bagel.py BAGEL-7B-MoT-ov-int4 CPU edit "Generate the next frame of this robot video. In the next frame the robot arm lifts the white mug. Keep the camera viewpoint, the scene and all other objects unchanged." frame_0.png frame_1.png frame_2.png
```

### 3 input frames, 3 generated frames

Pass the 3 input frames, oldest first. `frames` generates the next 3 frames and writes `next_frame_0.bmp`, `next_frame_1.bmp` and `next_frame_2.bmp`. An export with `--model-kwargs '{"num_frames": 3}'` (see above) encodes and decodes the
3 frames in one call each:

```sh
python bagel.py BAGEL-7B-MoT-ov-int4 CPU frames "Generate the next frame of this robot video. The task of the robot is: put the white mug on the left plate. In the next frame the robot arm lifts the white mug. Keep the camera viewpoint, the scene and all other objects unchanged." frame_0.png frame_1.png frame_2.png --steps 20
```

On NPU, use the 3-frame export and keep the guidance on. The pipeline caps the static language model variants NPUW keeps
at `NPUW_BAGEL_MAX_LM_VARIANTS=6`, so the 3 guidance contexts of `frames` keep their prefill and denoise variants
resident without thrashing while bounding memory; raise the cap, or set it to `0` for unlimited, with `--props`:

```sh
python bagel.py BAGEL-7B-MoT-ov-int4 NPU frames "Generate the next frame of this robot video. The task of the robot is: put the white mug on the left plate. In the next frame the robot arm lifts the white mug. Keep the camera viewpoint, the scene and all other objects unchanged." frame_0.png frame_1.png frame_2.png --steps 20 --cfg-text 4 --cfg-img 2
```

On an NPU 5010 host, with three 256x256 input frames, this command wrote three coherent 512x512 frames (the output is
at the VAE resolution of the last frame). It took about 100 minutes the first time, including the compilation of the
static variants of the models, and about 30 minutes with the compilation cached.

`frames` predicts the next 3 frames as a world model and writes `next_frame_0.bmp` .. `next_frame_2.bmp`. Each
generated frame replaces the oldest one of the window and joins the context as VAE latents only, without a decode and
re-encode; the 3 frames are decoded at the end, in one VAE decoder call (one call per frame on NPU). By default the
pipeline runs `frames` as the original OpenVINO BAGEL world model demo: text and image guidance with `text_channel`
renormalization, and each frame of the window follows the label `Frame 1 (t-2):`, `Frame 2 (t-1):`,
`Frame 3 (t, current):` for 3 input frames (`Frame 1 (t-1):`, `Frame 2 (t, current):` for 2, and so on).
`--frame-labels` sets other labels, `--frame-labels` without values none.

`--steps` sets the denoising steps (`num_inference_steps`, default 50) and `--size` the `t2i` output size (default
512). The BAGEL-specific settings are `generate()` keyword arguments of the image pipelines: `cfg_img_scale`,
`cfg_interval`, `timestep_shift`, `cfg_renorm_min`, `cfg_renorm_type`, and for `Image2ImagePipeline` with several
images, `num_frames` and `frame_labels`. Classifier-free guidance runs extra language model passes for every
step: `--cfg-text` (default 4, `guidance_scale`) is the text guidance scale and `--cfg-img` (default 2) the image guidance scale of
`edit` and `frames`, on top of the text guidance. A scale of 1 disables that guidance: `--cfg-text 1` runs one pass
per step and keeps one KV cache, the fastest and least memory-hungry setting, `--cfg-img 1` keeps the text guidance
only. `--num-frames` (default 3) sets the number of generated frames and `--seed` (`rng_seed`) the initial noise. `--cfg-renorm`
rescales the guided velocity: `text_channel` per latent token before image guidance, the default of `edit` and `frames`
as in BAGEL image editing, or `global`, the default of `t2i`. `--image-size N` resizes the input images to N x N and, for `edit` and `frames`, sets `vae_min_size` and
`vae_max_size` to N, so the edited image and the frames have that size, for example 448. Without them the VAE
enlarges an image below the `vae_min_size` of 512 in `preprocessor_config.json`.

Keep the guidance on for `frames`: each generated frame conditions the next one, so without guidance the first frame
is already ghosted and the following ones blur out, and with `--cfg-renorm global` noise builds up over the frames.
The prompt should state the task and the next action, as above:

```sh
# 20 steps with text and image guidance (recommended)
python bagel.py BAGEL-7B-MoT-ov-int4 NPU frames "Generate the next frame of this robot video. The task of the robot is: put the white mug on the left plate. In the next frame the robot arm lifts the white mug. Keep the camera viewpoint, the scene and all other objects unchanged." frame_0.png frame_1.png frame_2.png --steps 20 --cfg-text 4 --cfg-img 2
# 20 steps without guidance: about 3x faster and less memory, but blurry frames
python bagel.py BAGEL-7B-MoT-ov-int4 NPU frames "Generate the next frame of this robot video. The task of the robot is: put the white mug on the left plate. In the next frame the robot arm lifts the white mug. Keep the camera viewpoint, the scene and all other objects unchanged." frame_0.png frame_1.png frame_2.png --steps 20 --cfg-text 1 --cfg-img 1
```

An export with the 3-frame models of the demo's batch decode (optimum-intel `--model-kwargs '{"num_frames": 3}'`)
encodes the 3 input frames in one call and decodes the generated frames in one call per 3 frames, also on NPU.

Editing an 800x1024 image failed on NPU with `ZE_RESULT_ERROR_UNKNOWN` (`zeCommandQueueExecuteCommandLists`) on
an NPU 5010 host, after the compilation of the larger variant. Edits of 512x512 and 512x640 images and 3-frame
generation at 512x512 are validated, so resize larger inputs before editing them on NPU.

BAGEL on NPU needs an OpenVINO build whose NPU plugin supports `NPUW_BAGEL`, which is in
[openvinotoolkit/openvino#39661](https://github.com/openvinotoolkit/openvino/pull/39661) and not in an OpenVINO
release yet, and OpenVINO GenAI Python bindings built against that same OpenVINO. A plugin without `NPUW_BAGEL` is rejected with an error.

On NPU the language, vision and VAE models run through NPUW (`NPUW_BAGEL`), which compiles a static variant of a model
the first time an input size is used, so the first run is slower than the next ones. `--props` passes device
properties. `vqa` runs on NPU with a static prompt of `MAX_PROMPT_LEN` tokens (1024 by default); BAGEL encodes images at
their native resolution, about 3600 tokens for a 640x480 image, so prompts with images need a longer one:
`--props MAX_PROMPT_LEN=4096`. `--config-file` passes a JSON file of compile properties to the image pipelines
(`BAGEL_CONFIG_FILE`): top-level entries apply to all models, an object named after a model to that model only:

```json
{"language_model": {"NPUW_DQ": "YES"}, "vae_decoder_3img": {"NPUW_ONLINE_PIPELINE": "NONE"}}
```

`--warmup N --iterations M` benchmarks the task: after N untimed runs it times M runs and prints the load time, the
latency over the M runs and the pipeline performance metrics of the last run (TTFT and TPOT for `vqa`; the denoising
step, transformer, encoders and VAE times for the image tasks):

```sh
python bagel.py BAGEL-7B-MoT-ov-int4 NPU edit "Make the bicycle green" bicycle.png --steps 20 --warmup 1 --iterations 3
```

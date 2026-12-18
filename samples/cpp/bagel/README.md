# BAGEL C++ sample

`bagel` runs [BAGEL-7B-MoT](https://huggingface.co/ByteDance-Seed/BAGEL-7B-MoT), one model exported once, with the
GenAI pipelines: visual question answering (`vqa`) with `ov::genai::VLMPipeline`, text-to-image generation (`t2i`) with
`ov::genai::Text2ImagePipeline`, and image editing (`edit`) and next-frame prediction (`frames`) with
`ov::genai::Image2ImagePipeline`.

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
    --ratio 1.0 --backup-precision int8_sym --group-size-fallback adjust --model-kwargs '{"num_frames": 3}' BAGEL-7B-MoT-ov-int4
```

`--model-kwargs '{"num_frames": 3}'` adds the 3-frame vision and VAE models used by `frames` to batch the frame
encode/decode; without it, `frames` encodes and decodes one frame per call.

`genai-cli` (`pip install openvino-genai[export]`) exports the converted checkpoint natively, without optimum-intel,
and defaults to the same INT4 settings:

```sh
genai-cli export -m BAGEL-7B-MoT-hf --weight-format int4 BAGEL-7B-MoT-ov-int4
```

## Run

Follow [Get Started with Samples](https://docs.openvino.ai/2026/get-started/learn-openvino/openvino-samples/get-started-demos.html)
to build the samples. Input images can be JPEG / PNG / BMP; generated images are written to `image_0.bmp`:

```sh
./bagel BAGEL-7B-MoT-ov-int4 CPU vqa "Describe this image in one sentence." cats.jpg
./bagel BAGEL-7B-MoT-ov-int4 CPU t2i "A red bicycle leaning against a blue wall, photo"
./bagel BAGEL-7B-MoT-ov-int4 CPU edit "Make the bicycle green" bicycle.png
```

`vqa` and `edit` take several images, in the order the prompt refers to them; editing outputs the size of the last image:

```sh
./bagel BAGEL-7B-MoT-ov-int4 CPU vqa "What do these images have in common?" cats.jpg dog.jpg bird.jpg
./bagel BAGEL-7B-MoT-ov-int4 CPU edit "Put the cat from the first image on the sofa of the second" cat.jpg sofa.jpg
```

The images can also be consecutive frames of a video, oldest first, for example from a robot camera. Say in the prompt
that they are consecutive frames, then ask for the next action (`vqa`) or for the next frame (`edit`, which outputs the
size of the last frame):

```sh
./bagel BAGEL-7B-MoT-ov-int4 CPU vqa "The images above are consecutive frames from a robot camera, ordered from oldest to newest. The task of the robot is: put the white mug on the left plate. Based on the motion across the frames, what should the robot arm do next? Answer with one short imperative sentence describing only the next action." frame_0.png frame_1.png frame_2.png
./bagel BAGEL-7B-MoT-ov-int4 CPU edit "Generate the next frame of this robot video. In the next frame the robot arm lifts the white mug. Keep the camera viewpoint, the scene and all other objects unchanged." frame_0.png frame_1.png frame_2.png
```

### 3 input frames, 3 generated frames

Pass the 3 input frames, oldest first. `frames` generates the next 3 frames and writes `next_frame_0.bmp`, `next_frame_1.bmp` and `next_frame_2.bmp`. An export with `--model-kwargs '{"num_frames": 3}'` (see above) encodes and decodes the
3 frames in one call each:

```sh
./bagel BAGEL-7B-MoT-ov-int4 CPU frames "Generate the next frame of this robot video. The task of the robot is: put the white mug on the left plate. In the next frame the robot arm lifts the white mug. Keep the camera viewpoint, the scene and all other objects unchanged." frame_0.png frame_1.png frame_2.png
```

`frames` predicts the next 3 frames as a world model and writes `next_frame_0.bmp` .. `next_frame_2.bmp`. Each
generated frame replaces the oldest one of the window and joins the context as VAE latents only, without a decode and
re-encode; the 3 frames are decoded at the end, in one VAE decoder call (one call per frame on NPU). `frames` passes
`num_frames` to `Image2ImagePipeline::generate()` with the input frames as images. The pipeline defaults run `frames`
as the original OpenVINO BAGEL world model demo: text and image guidance with `text_channel`
renormalization, and the labels `Frame 1 (t-2):`, `Frame 2 (t-1):`, `Frame 3 (t, current):` before the input frames.

Editing an 800x1024 image failed on NPU with `ZE_RESULT_ERROR_UNKNOWN` (`zeCommandQueueExecuteCommandLists`) on
an NPU 5010 host, after the compilation of the larger variant. Edits of 512x512 and 512x640 images and 3-frame
generation at 512x512 are validated, so resize larger inputs before editing them on NPU.

BAGEL on NPU needs an OpenVINO build whose NPU plugin supports `NPUW_BAGEL`, which is in
[openvinotoolkit/openvino#39661](https://github.com/openvinotoolkit/openvino/pull/39661) and not in an OpenVINO
release yet, and OpenVINO GenAI libraries built against that same OpenVINO. A plugin without `NPUW_BAGEL` is rejected with an error.

On NPU the language, vision and VAE models run through NPUW (`NPUW_BAGEL`), which compiles a static variant of a model
the first time an input size is used, so the first run is slower than the next ones. `vqa` runs on NPU with a static
prompt of 4096 tokens, as BAGEL encodes images at their native resolution (about 3600 tokens for a 640x480 image).

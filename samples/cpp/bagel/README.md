# BAGEL C++ sample

`bagel` runs [BAGEL-7B-MoT](https://huggingface.co/ByteDance-Seed/BAGEL-7B-MoT) with `ov::genai::BagelPipeline`:
visual question answering (`vqa`), text-to-image generation (`t2i`) and image editing (`edit`) with one model.

## Download and convert the model

BAGEL is exported with optimum-intel from its transformers checkpoint. Until BAGEL support is merged in
transformers and optimum-intel ([huggingface/optimum-intel#2126](https://github.com/huggingface/optimum-intel/pull/2126)),
install them from these commits:

```sh
pip install --upgrade-strategy eager -r ../../export-requirements.txt
pip install "transformers @ git+https://github.com/padatta/transformers.git@38b3e74123a005abfd071d2709bbbb017a7919e1"
pip install --no-deps "optimum-intel @ git+https://github.com/padatta/optimum-intel.git@e6123e1f0c0a973b6a5a9219449f84c0672df772"
huggingface-cli download ByteDance-Seed/BAGEL-7B-MoT --local-dir BAGEL-7B-MoT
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

`frames` predicts the next 3 frames as a world model and writes `next_frame_0.bmp` .. `next_frame_2.bmp`. Each
generated frame replaces the oldest one of the window and joins the context as VAE latents only, without a decode and
re-encode; the 3 frames are decoded at the end, in one VAE decoder call (one call per frame on NPU). The pipeline
defaults run `frames` as the original OpenVINO BAGEL world model demo: text and image guidance with `text_channel`
renormalization, and the labels `Frame 1 (t-2):`, `Frame 2 (t-1):`, `Frame 3 (t, current):` before the input frames:

```sh
./bagel BAGEL-7B-MoT-ov-int4 CPU frames "Generate the next frame of this robot video. The task of the robot is: put the white mug on the left plate. In the next frame the robot arm lifts the white mug. Keep the camera viewpoint, the scene and all other objects unchanged." frame_0.png frame_1.png frame_2.png
```

On NPU the language, vision and VAE models run through NPUW (`NPUW_BAGEL`), which compiles a static variant of a model
the first time an input size is used, so the first run is slower than the next ones.

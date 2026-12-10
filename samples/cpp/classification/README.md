# MiniCPM-OCR-Jev Sample

This example showcases `ov::genai::ClassificationPipeline` with [MiniCPM-OCR-Jev](https://huggingface.co/openbmb/MiniCPM-OCR-Jev), a model that verifies an OCR result. The model takes the original image, the OCR text and an image rendered from the OCR text, and returns the probability that the OCR text is consistent with the original image. The sample builds the model prompt from these inputs. The application has limited configuration options to encourage the reader to explore and modify the source code. For example, change the device for inference to GPU.

## Download and convert the model and tokenizers

Install [../../export-requirements.txt](../../export-requirements.txt) to convert a model.

```sh
pip install -r ../../export-requirements.txt
```

Some newer models may require the latest Optimum Intel. If needed, run:

```sh
pip install "optimum-intel @ git+https://github.com/huggingface/optimum-intel.git@main"
```

MiniCPM-OCR-Jev export with Optimum CLI:

```sh
optimum-cli export openvino --task text-classification --model openbmb/MiniCPM-OCR-Jev --weight-format int4 MiniCPM-OCR-Jev
```

## Prepare Input

[JevOCRBench](https://huggingface.co/datasets/openbmb/JevOCRBench) provides original images, OCR texts and rendered images. Download two examples, one with a defective OCR text and one with a correct OCR text:

```sh
wget -O original_neg.png https://huggingface.co/datasets/openbmb/JevOCRBench/resolve/a26c4b32dcd3a95490842ca637b80edd2b71d975/images/00021.png
wget -O rendered_neg.png https://huggingface.co/datasets/openbmb/JevOCRBench/resolve/a26c4b32dcd3a95490842ca637b80edd2b71d975/renders/00021.png
wget -O original_pos.png https://huggingface.co/datasets/openbmb/JevOCRBench/resolve/a26c4b32dcd3a95490842ca637b80edd2b71d975/images/00012.png
wget -O rendered_pos.png https://huggingface.co/datasets/openbmb/JevOCRBench/resolve/a26c4b32dcd3a95490842ca637b80edd2b71d975/renders/00012.png
```

The dataset combines material under different terms. See its [data terms](https://huggingface.co/datasets/openbmb/JevOCRBench/blob/a26c4b32dcd3a95490842ca637b80edd2b71d975/DATA_LICENSE.md) before reusing the images. For your own OCR texts, render them into images with the [renderer](https://github.com/OpenBMB/MiniCPM-OCR/tree/c21a3ca524263ef8166cb6d350864b10c3056b61/scripts/minicpm-ocr-jev/renderer) of the model authors.

## Run

Follow [Get Started with Samples](https://docs.openvino.ai/2026/get-started/learn-openvino/openvino-samples/get-started-demos.html) to run the sample.

```sh
minicpm_ocr_jev MiniCPM-OCR-Jev '<OCR_TEXT>' <ORIGINAL_IMAGE_FILE> <RENDERED_IMAGE_FILE>
```

For example:

```sh
minicpm_ocr_jev MiniCPM-OCR-Jev 'Where do you come from? Do you study English at school?' original_neg.png rendered_neg.png
minicpm_ocr_jev MiniCPM-OCR-Jev 'Debt-Ceiling Battle This Time Around Offers New Twists' original_pos.png rendered_pos.png
```

The sample prints the probability that the OCR text is consistent with the original image. JevOCRBench labels the first OCR text as defective (the original image has an additional line), so its probability is expected to be low. It labels the second OCR text as correct, so its probability is expected to be high.

Refer to the [Supported Models](https://openvinotoolkit.github.io/openvino.genai/docs/supported-models/#classification-models) for more details.

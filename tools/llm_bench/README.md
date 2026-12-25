# Benchmarking Script for Large Language Models

This script provides a unified approach to estimate performance for Large Language Models (LLMs). It leverages pipelines provided by Optimum-Intel and allows performance estimation for PyTorch and OpenVINO models using nearly identical code and pre-collected models.

This tool is designed for performance estimation, not accuracy validation. For accuracy checks, refer to the [wwb tool](https://github.com/openvinotoolkit/openvino.genai/blob/master/tools/who_what_benchmark/README.md).

For Text Generation Pipeline prompt modifications are turned on by default from iteration to iteration. It's enabled to avoid prefix caching. If you need to have equal results on each iteration, please, run tool with --disable_prompt_permutation.

### 1. Prepare Python Virtual Environment for LLM Benchmarking

``` bash
python3 -m venv ov-llm-bench-env
source ov-llm-bench-env/bin/activate
pip install --upgrade pip

git clone  https://github.com/openvinotoolkit/openvino.genai.git
cd openvino.genai/tools/llm_bench
pip install -r requirements.txt
```

> Note:
> For existing Python environments, run the following command to ensure that all dependencies are installed with the latest versions:
> `pip install -U --upgrade-strategy eager -r requirements.txt`

#### (Optional) Hugging Face Login :

Login to Hugging Face if you want to use non-public models:

```bash
huggingface-cli login
```

### 2. Convert Model to OpenVINO IR Format

The `optimum-cli` tool simplifies converting Hugging Face models to OpenVINO IR format.
- Detailed documentation can be found in the [Optimum-Intel documentation](https://huggingface.co/docs/optimum/main/en/intel/openvino/export).
- To learn more about weight compression, see the [NNCF Weight Compression Guide](https://docs.openvino.ai/2026/openvino-workflow/model-optimization-guide/weight-compression.html).
- For additional guidance on running inference with OpenVINO for LLMs, see the [OpenVINO Generative AI workflow](https://docs.openvino.ai/2026/openvino-workflow-generative.html).

**Usage:**

```bash
optimum-cli export openvino --model <MODEL_ID> --weight-format <PRECISION> <OUTPUT_DIR>

optimum-cli export openvino -h # For detailed information
```

* `--model <MODEL_ID>` : model_id for downloading from [huggingface_hub](https://huggingface.co/models) or path with directory where pytorch model located.
* `--weight-format <PRECISION>` : precision for model conversion. Available options: `fp32, fp16, int8, int4, mxfp4`
* `<OUTPUT_DIR>`: output directory for saving generated OpenVINO model.

**NOTE:**
- Models larger than 1 billion parameters are exported to the OpenVINO format with 8-bit weights by default. You can disable it with `--weight-format fp32`.

**Example:**
```bash
optimum-cli export openvino --model meta-llama/Llama-2-7b-chat-hf --weight-format fp16 models/llama-2-7b-chat
```
**Resulting file structure:**

```console
    models
    └── llama-2-7b-chat
        ├── config.json
        ├── generation_config.json
        ├── openvino_detokenizer.bin
        ├── openvino_detokenizer.xml
        ├── openvino_model.bin
        ├── openvino_model.xml
        ├── openvino_tokenizer.bin
        ├── openvino_tokenizer.xml
        ├── special_tokens_map.json
        ├── tokenizer_config.json
        ├── tokenizer.json
        └── tokenizer.model
```

### 3. Benchmark OpenVINO IRs Models

To benchmark the performance of the LLM, use the following command:

``` bash
python benchmark.py -m <model> -d <device> -r <report_csv> -f <framework> -p <prompt text> -n <num_iters> --model-type <model_type>
# e.g.
python benchmark.py -m models/llama-2-7b-chat/ -n 2 --model-type text
python benchmark.py -m models/llama-2-7b-chat/ -p "What is openvino?" -n 2 --model-type text
python benchmark.py -m models/llama-2-7b-chat/ -pf prompts/llama-2-7b-chat_l.jsonl -n 2 --model-type text
```

**General parameters:**
- `-m`: Path to the model.
- `-d`: Inference device (default: CPU).
- `-r`: Path to the CSV report.
- `-rj`: Report in JSON format.
- `-f`: Framework (default: ov).
- `-p`: Interactive prompt text.
- `-pf`: Path to a JSONL file containing prompts. Examples of prompt files can be found in the folder openvino.genai/tools/llm_bench/prompts.
- `-n`: Number of iterations (default: 0, the first iteration is excluded).
- `-ic`: Limit the output token size (default: 512) for text generation and code generation models.
- `-lc`: Path to JSON file or string in JSON format to load customized OpenVINO Runtime configurations.<br>
      Example for OpenVINO: `{"INFERENCE_PRECISION_HINT": "f32", "KV_CACHE_PRECISION": "f32", "DYNAMIC_QUANTIZATION_GROUP_SIZE": 0}` <br>
      Additional option for OpenVINO GenAI: `{"ATTENTION_BACKEND": "SDPA"}` <br>
      Example for PyTorch: `{"PREC_BF16":true}`. PyTorch currently only supports bf16 settings<br>
      Example of setting option via string in Linux/Windows cmd: `"{\"ATTENTION_BACKEND\": \"SDPA\"}"` <br>
      Example of setting option via string in PowerShell: `'{\"ATTENTION_BACKEND\": \"SDPA\"}'` <br>
      More information about properties, please, find [OpenVINO documentation](https://docs.openvino.ai/2026/api/c_cpp_api/group__ov__runtime__cpp__prop__api.html).
- `--optimum`: Use Optimum Intel pipelines for benchmarking.
- `--from_onnx`: Allow initialize Optimum OpenVINO model using ONNX.
- `--pruning_ratio`: Percentage of visual tokens to prune (valid range: 0-100). If this option is not provided, pruning is disabled.
- `--relevance_weight`: Float value from 0 to 1, control the trade-off between diversity and relevance for visual tokens pruning, a value of 0 disables relevance weighting, while higher values (up to 1.0) emphasize relevance, making pruning more conservative on borderline tokens.

**Additional options:**
``` bash
python ./benchmark.py -h # for more information
```

**Report fields (CSV columns / JSON keys):**

Each record is identified by:

- `iteration`: iteration number; `0` is the warm-up (excluded from averages). Aggregate rows use `avg` / `min` / `median`.
- `prompt_idx`: zero-based index of the prompt the record belongs to, in the order given by `-p` / `-pf`. When `--prompt_index` selects a subset, `prompt_idx` keeps the original indices. (`chat_idx` is the analogous per-chat index used by the chat pipeline.)

Input/output descriptors — `input_size` and `output_size` are the **raw** numeric sizes the pipeline records; `prompt_repr` and `output_repr` are human-readable summaries derived from the prompt/output itself:

- `input_size`: **batch-total** count of input tokens the model sequence processed (`= per-prompt tokens × batch_size`). For visual-language models this **includes image/video tokens**, not just text. Empty for tasks whose input is not tokenized into a sequence (speech-to-text audio, super-resolution image); their input size is given by `prompt_repr` instead.
- `prompt_repr`: human-readable **input** summary of a single prompt: text as a word count (`w` suffix), media as dimensions. Words are runs of letters/digits, so punctuation is not counted (attached or standalone), `don't` and `state-of-the-art` are one word each, and every CJK/kana character is one word. Text-generation, visual-language (chat included) and reranking tasks append the prompt's tokenized length as the model received it (`/<M>t`), reused from the pipeline's own tokenization: chat template, special tokens and image/video tokens included. It is the per-prompt share of `input_size`: `input_size / batch_size` for text generation and visual-language, the tokens new in that turn for chat, one query-document pair for reranking (`input_size / docs`). Reranking also appends the number of documents ranked against the query (`docs:<K>`). Examples: `text:7w/9t`, `text:7w/9t + image:512x512`, `text:5w/7t + docs:3` (reranking), `text:7w` (task without a tokenizer), `audio:30.0s@44100Hz`, `image:128x128` (super-resolution low-res input). When one media key names several files (a list of paths, or a directory) they are folded into a single token: `image:512x512 x3` when they share dimensions, `image:512x512|640x480` when they differ.
- `output_size`: **batch-total** generated output size — generated text tokens for text/VLM/speech-to-text, **audio samples** for text-to-speech, empty for image/video generation.
- `output_repr`: human-readable **output** summary of a single item, symmetric with `prompt_repr`: generated text as a word count plus the token count of the text alone (`text:<N>w/<M>t`, same rules as `prompt_repr`; the token count is per item, so not comparable with the batch-total `output_size`), media as dimensions (`image:512x512` — super-resolution upscaled output, `audio:48000sa@22050Hz`, `video:640x480@16f`), reranking as the number of ranked documents returned (`docs:2`; fewer than the input `docs:<K>` when `--rerank_top_n` is set). A generated text that is empty (or whitespace only) is reported as `empty` — typically a broken model whose tokens all decode to nothing, while `output_size` still counts them. Empty for embeddings. In the `avg` / `min` / `median` rows it is kept only when every measured iteration produced the same output, and is empty otherwise.

In the CSV report `prompt_repr` and `output_repr` are the last two columns, so the positions of all the other columns are unchanged.

> **Batch size:** the `*_size` fields are **batch totals** (× `batch_size`), while the `*_repr` strings describe a **single** prompt/item. Divide by the `batch_size` column for a per-prompt figure. The reprs are intentionally *not* prefixed with a batch count (e.g. no `4×(text:7w)`): batching differs per task — text pipelines replicate the same prompt `batch_size` times, whereas image generation produces `batch_size` images from one prompt — so a single multiplier on the repr would be misleading.

> **Note (text-to-speech):** TTS has no discrete output "tokens" — `output_size` reports the number of generated **audio samples**, and `output_repr` shows `audio:<samples>sa@<rate>Hz`. Divide samples by the sample rate for the duration in seconds.

**Iteration order:**

`--subsequent` selects how iterations and prompts are nested. With `-n 2` over prompts `P0`, `P1` (iteration `0` is the warm-up):

| Mode | Order | Run sequence |
| --- | --- | --- |
| `--subsequent` **absent** (default) | interleaved — all prompts within each iteration | `(0,P0) (0,P1) (1,P0) (1,P1) (2,P0) (2,P1)` |
| `--subsequent` **present** | subsequent — all iterations of one prompt before the next | `(0,P0) (1,P0) (2,P0) (0,P1) (1,P1) (2,P1)` |

This applies uniformly to every task. The order affects report row order, and — because it changes what sits in the KV/model cache between runs, and how long the device has been under load — it can move the measured latencies too. Keep it fixed when comparing runs.

> ⚠️ **Changed behaviour:** two tasks did not previously follow the table above.
>
> - **Video generation** interpreted the flag **inverted**: without `--subsequent` it ran prompt-major, and with it, iteration-major. It now matches every other task, so a `video_gen` command line that omits the flag runs in the opposite order to before. Add `--subsequent` to reproduce the old default ordering.
> - **Super-resolution** ignored `--subsequent` entirely and always ran iteration-major. It now honours the flag; omitting it preserves the old ordering.
>
> Per-iteration results are computed the same way in both cases — only the order changes — but benchmark numbers from before and after this change are not directly comparable for these two tasks.

#### Benchmarking the Original PyTorch Model:
To benchmark the original PyTorch model, first download the model locally and then run benchmark by specifying PyTorch as the framework with parameter `-f pt`

```bash
# Download PyTorch Model
huggingface-cli download meta-llama/Llama-2-7b-chat-hf --local-dir models/llama-2-7b-chat/pytorch
# Benchmark with PyTorch Framework
python benchmark.py -m models/llama-2-7b-chat/pytorch -n 2 -f pt --model-type text
```

> **Note:** If needed, You can install a specific OpenVINO version using pip:
> ``` bash
> # e.g.
> pip install openvino==2024.4.0
> # Optional, install the openvino nightly package if needed.
> # OpenVINO nightly is pre-release software and has not undergone full release validation or qualification.
> pip uninstall openvino
> pip install --upgrade --pre openvino openvino-tokenizers --extra-index-url https://storage.openvinotoolkit.org/simple/wheels/nightly
> ```

## 4. Benchmark models with `torch.compile()`

The `--torch_compile_backend` option enables you to use `torch.compile()` to accelerate PyTorch models by compiling them into optimized kernels using a specified backend.

Before benchmarking, you need to download the original PyTorch model. Use the following command to download the model locally:

```bash
huggingface-cli download meta-llama/Llama-2-7b-chat-hf --local-dir models/llama-2-7b-chat/pytorch
```

To run the benchmarking script with `torch.compile()`, use the `--torch_compile_backend` option to specify the backend. You can choose between `pytorch` or `openvino` (default). Example:

```bash
python ./benchmark.py -m models/llama-2-7b-chat/pytorch -d CPU --torch_compile_backend openvino
```

## 5. Running on 2-Socket Platforms

The benchmarking script sets `openvino.properties.streams.num(1)` by default. For multi-socket platforms, use `numactl` on Linux or the `--ov_config` option to modify behavior.

| OpenVINO Version    | Behaviors                                       |
|:--------------------|:------------------------------------------------|
| Before 2024.0.0     | streams.num(1) <br>execute on 2 sockets.        |
| 2024.0.0            | streams.num(1) <br>execute on the same socket as the APP is running on. |

For example, `--ov_config config.json` as following will result in streams.num(1) and execute on 2 sockets.
```json
{
  "INFERENCE_NUM_THREADS": <NUMBER>
}
```
`<NUMBER>` is the number of total physical cores in 2 sockets.

## 6. Execution on CPU device

OpenVINO is by default built with [oneTBB](https://github.com/oneapi-src/oneTBB/) threading library, while Torch uses [OpenMP](https://www.openmp.org/). Both threading libraries have ['busy-wait spin'](https://gcc.gnu.org/onlinedocs/libgomp/GOMP_005fSPINCOUNT.html) by default. When running LLM pipeline on CPU device, there is threading overhead in the switching between inference on CPU with OpenVINO (oneTBB) and postprocessing (For example: greedy search or beam search) with Torch (OpenMP). The default benchmarking scenario uses OpenVINO GenAI that implements own postprocessing api without additional dependencies.

**Alternative solutions**
1. With --optimum option which uses optimum-intel API, set environment variable [OMP_WAIT_POLICY](https://gcc.gnu.org/onlinedocs/libgomp/OMP_005fWAIT_005fPOLICY.html) to PASSIVE which will disable OpenMP 'busy-wait', and benchmark.py will limit the Torch thread number by default to avoid using CPU cores which is in 'busy-wait' by OpenVINO inference. Users can also set the number with --set_torch_thread option.

## 7. Supported use cases
### Text Generation Models (LLMs)
```sh
python benchmark.py -m ./models/llama-2-7b-chat/ -p "What is openvino?" -n 2 --model-type text
```
**Some additional parameters:**
- `--cb_config`: Path to file with Continuous Batching Scheduler settings or dict".
- `--disable_prompt_permutation`: "Disable modification prompt from run to run for avoid prefix caching"
- `--apply_chat_template`: "Apply chat template for LLM. By default chat template is not applied"
- `--from_onnx`: "Load the model from an ONNX file instead of a pre-converted OpenVINO IR."

```sh
optimum-cli export openvino --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 models/TinyLlama-1.1B-Chat-v1.0
# speculative decoding
python benchmark.py -m models/llama-2-7b-chat/ --draft_model models/TinyLlama-1.1B-Chat-v1.0 -p "What is openvino?" -n 2 --model-type text --num_assistant_tokens 5
# speculative decoding on 10 samples of Hugging Face dataset read in streaming mode
python benchmark.py -m models/llama-2-7b-chat/ --draft_model models/TinyLlama-1.1B-Chat-v1.0 -n 2 --model-type text --dataset openai/gsm8k --dataset_subset main --dataset_split test --dataset_column question --dataset_samples 10
# 10 samples of a visual Hugging Face dataset shuffled with a fixed seed: --dataset_column takes text, image columns in this order
# or by role, e.g. --dataset_column text=question
python benchmark.py -m models/Qwen2.5-VL-3B-Instruct/ -n 2 --model-type visual-text --dataset lmms-lab/textvqa --dataset_split validation --dataset_column question image --dataset_samples 10 --dataset_seed 42
```

```sh
# chat iteration
python benchmark.py -m ./models/llama-2-7b-chat/ -p "What is openvino?" -n 2 --model-type text-chat --chat_iter 3
python benchmark.py -m ./models/llama-2-7b-chat/ -n 2 --model-type text-chat -pf ./prompts/llm_chat.jsonl
```

**Some additional parameters:**
- `--draft_device`: Inference device for Speculative decoding of draft model.
- `--draft_cb_config`: Path to file with Continuous Batching Scheduler settings or dict for Speculative decoding of draft model.
- `--assistant_confidence_threshold`: The lower token probability of candidate to be validated by main model in case of dynamic strategy candidates number.

```sh
# prompt lookup decoding
python benchmark.py -m models/llama-2-7b-chat/ -p "What is openvino?" -n 2 --model-type text --max_ngram_size 3 --num_assistant_tokens 5
```

> **Supported LLM model types:** arcee, decoder, falcon, glm, aquila, gpt2, open-llama, openchat, neural-chat, llama, tiny-llama, tinyllama, opt, pythia, stablelm, stable-zephyr, rocket, vicuna, dolly, bloom, red-pajama, xgen, longchat, jais, orca-mini, baichuan, qwen, zephyr, mistral, mixtral, phi2, minicpm, gemma, deci, phi3, deci, internlm, olmo, starcoder, instruct-gpt, granite, granitemoe, gptj, t5, gpt, mpt, blenderbot, chatglm, yi, phi

### Visual Language Models (VLMs)
```sh
# convert model to OpenVINO IR format
optimum-cli export openvino --model openbmb/MiniCPM-V-2_6 --trust-remote-code models/MiniCPM-V-2_6
# run benchmark.py
python benchmark.py -m models/MiniCPM-V-2_6/ -p "What is openvino?" -n 2 --model-type visual-text -i ./image.png
```

```sh
# convert model to OpenVINO IR format
optimum-cli export openvino -m google/gemma-3n-E2B-it gemma-3n-E2B-it --task=image-text-to-text
# chat iteration
python benchmark.py -m ./models/gemma-3n-E2B-it/ -n 2 --model-type visual-text-chat --chat_iter 3
python benchmark.py -m ./models/gemma-3n-E2B-it/ -n 2 --model-type visual-text-chat -pf ./prompts/vlm_chat.jsonl
```

> **Supported VLM model types:** llava, llava-next, qwen2-vl, llava-qwen2, internvl-chat, minicpmv, minicpmv4-7, phi3-v, minicpm-v, minicpmo, maira2, qwen2-5-vl

### Image Generation Models
```sh
# convert model to OpenVINO IRs format
optimum-cli export openvino --model dreamlike-art/dreamlike-anime-1.0 --task stable-diffusion --weight-format fp16 models/dreamlike_anime_1_0_ov/FP16
# text to image
python benchmark.py -m models/dreamlike_anime_1_0_ov/FP16 -p "cat wizard, gandalf, lord of the rings, detailed, fantasy, cute, adorable, Pixar, Disney" -n 2 --model-type text-to-image
# image to image
python benchmark.py -m models/dreamlike_anime_1_0_ov/FP16 -p "cat wizard, gandalf, lord of the rings, detailed, fantasy, cute, adorable, Pixar, Disney" -n 2 --model-type image-to-image --media ./image.png
# inpainting
python benchmark.py -m models/dreamlike_anime_1_0_ov/FP16 -p "cat wizard, gandalf, lord of the rings, detailed, fantasy, cute, adorable, Pixar, Disney" -n 2 --model-type image-inpainting --media ./image.png --mask_image ./mask.png
```

**Some additional parameters:**
- `--height`: Generated image height.
- `--width`: Generated image width.
- `--num_steps`: Number of inference steps for image generation.
- `--static_reshape`: Reshape image generation pipeline to specific width & height at pipeline creation time.
- `--guidance_scale`: guidance_scale parameter for pipeline, supported via json JSON input only.
- `--images`: Like a `--media`, path to the directory or single image.
- `--taylorseer_config`: TaylorSeer cache configuration, supported via JSON string or path to JSON file.  **Note:** TaylorSeer caching is enabled by default for Flux and StableDiffusion3 Text2Image pipelines. To disable it for a baseline benchmark, pass `--taylorseer_config '{"disable_cache_after_step": 0}'`.

> **Supported Image Generation model types:** stable-diffusion, ssd, tiny-sd, small-sd, lcm, sdxl, dreamlike, flux

### Generation with LoRA
LoRA is supported for Text Generation and Image Generation OpenVINO GenAI Pipelines.
```sh
# load LoRA adapters
wget -O soulcard.safetensors https://civitai.com/api/download/models/72591
# run text to image pipeline with lora
python benchmark.py -m models/dreamlike_anime_1_0_ov/FP16 -p "curly-haired unicorn in the forest, anime, line" -n 2 --model-type text-to-image -i ./image.png --lora soulcard.safetensors --lora_alphas 0.7
```

**Some additional parameters:**
- `--lora`: The list of paths to LoRA adapters for using OpenVINO GenAI optimized pipelines with LoRA for benchmarking.
- `--lora_alphas`: The list of alphas params for LoRA adapters.
- `--lora_mode`: LoRA adapters loading mode: auto, fuse, static, static_rank, dynamic.
- `--empty_lora`: Inference with empty lora config.

### Mixture-of-Experts models with LES predictor
Lookahead expert scheduling (LES) speeds up decoding of MoE models with offloaded experts on GPU: a predictor tells the
GPU plugin which experts the next MoE layer is likely to select, so it can upload them in advance.
```sh
python benchmark.py -m models/moe_model/INT4 -d GPU -p "What is OpenVINO?" -n 2 \
    --les_predictor predictor.safetensors \
    --load_config '{"OFFLOAD_RATIO": 50}'
```
- `--les_predictor`: Path to the LES predictor file (.safetensors) trained for the model. It is used only with MoE
  offloading (`OFFLOAD_RATIO` > 0) on devices that support LES; other devices ignore it (GenAI logs a warning with
  `OPENVINO_LOG_LEVEL=1` or higher).

### Text to Speech models
```sh
# convert model to OpenVINO IR format
optimum-cli export openvino --model microsoft/speecht5_tts --model-kwargs "{\"vocoder\": \"microsoft/speecht5_hifigan\"}" models/speecht5_tts
# load speaker embeddings
wget https://huggingface.co/datasets/Xenova/cmu-arctic-xvectors-extracted/resolve/main/cmu_us_awb_arctic-wav-arctic_a0001.bin
# run benchmark.py
python benchmark.py -m models/speecht5_tts/ -p "Hello OpenVINO GenAI" -n 2 --model-type speech-generation --speaker_embeddings ./cmu_us_awb_arctic-wav-arctic_a0001.bin

# Kokoro export (Optimum)
pip install kokoro
optimum-cli export openvino --model hexgrad/Kokoro-82M --trust-remote-code models/ov_Kokoro-82M
# run benchmark.py with Kokoro (Optimum or GenAI)
python benchmark.py -m models/ov_Kokoro-82M -p "Hello OpenVINO GenAI" -n 2 --model-type speech-generation --speech_voice af_heart --speech_language en-us

# Qwen3-Omni text-to-speech
python benchmark.py -m models/qwen3-omni/ -p "Hello OpenVINO GenAI" -n 2 --model-type speech-generation --speech_voice Ethan

# Qwen3-TTS
# Install following packages for optimum export:
pip install qwen-tts transformers==4.57.3 torch==2.11.0 torchaudio==2.11.0

# Qwen3-TTS Base
# convert model to OpenVINO IR format
optimum-cli export openvino --model Qwen/Qwen3-TTS-12Hz-0.6B-Base models/qwen3-tts-base
# Optional: provide explicit reference audio. Note: It must be 24 kHz.
wget https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen3-TTS-Repo/clone.wav
# Run benchmark.py (xvector mode, no ref text)
python benchmark.py -m models/qwen3-tts-base/ -p "Hello OpenVINO GenAI" -n 2 --model-type speech-generation --speech_ref_audio clone.wav
# Run benchmark.py with additional ref text (ICL mode)
python benchmark.py -m models/qwen3-tts-base/ -p "Hello OpenVINO GenAI" -n 2 --model-type speech-generation --speech_ref_audio clone.wav --speech_ref_text "Okay. Yeah. I resent you. I love you. I respect you. But you know what? You blew it! And thanks to you."
# If --speech_ref_audio is omitted for Qwen3-TTS Base, benchmark.py uses the default
# clone.wav URL and default reference text above automatically.

# Qwen3-TTS CustomVoice
# convert model to OpenVINO IR format
optimum-cli export openvino --model Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice --trust-remote-code models/qwen3-tts-customvoice/
# Run benchmark.py (defaults to speaker Ryan when --speech_voice is omitted)
python benchmark.py -m models/qwen3-tts-customvoice/ -p "Hello OpenVINO GenAI" -n 2 --model-type speech-generation --speech_instruct "Speak with a calm and clear narration style."

# Qwen3-TTS VoiceDesign
optimum-cli export openvino --model Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign --trust-remote-code models/qwen3-tts-voicedesign/
# Run benchmark.py
python benchmark.py -m models/qwen3-tts-voicedesign/ -p "Hello OpenVINO GenAI" -n 2 --model-type speech-generation --speech_instruct "Male, 17 years old, tenor range"
# If --speech_instruct is omitted for Qwen3-TTS VoiceDesign, benchmark.py uses a default instruction.
```

**Some additional parameters:**
- `--vocoder_path`: Path to vocoder model
- `--speech_voice`: Voice to use for Kokoro (default `af_heart`), Qwen3-Omni (default `Ethan`), and Qwen3-TTS CustomVoice (default `Ryan`).
- `--speech_language`: Language for Kokoro models (one of `en-us`, `en-gb`, `es`, `fr-fr`, `hi`, `it`, `pt-br`, `ja`, `zh`) and for Qwen3-TTS variants (default `Auto`).
  For Qwen3-TTS, supported values are: `Auto`, `Chinese`, `English`, `Japanese`, `Korean`, `German`, `French`, `Russian`, `Portuguese`, `Spanish`, `Italian`.
- `--speech_instruct`: Instruction text for Qwen3-TTS VoiceDesign/CustomVoice. For VoiceDesign, defaults to a built-in instruction when omitted.
- `--speech_ref_audio`: Optional reference WAV file path for Qwen3-TTS Base (24 kHz). If omitted, a default reference audio URL is used.
- `--speech_ref_text`: Optional reference transcript for Qwen3-TTS Base ICL mode. If omitted together with `--speech_ref_audio`, a default transcript is used.

> **Supported Text to Speech model types:** speecht5, kokoro, qwen3-omni, qwen3-tts

### Speech to Text models
```sh
# convert model to OpenVINO IR format
optimum-cli export openvino --model openai/whisper-base models/whisper-base
# load audio
wget https://storage.openvinotoolkit.org/models_contrib/speech/2021.2/librispeech_s5/how_are_you_doing_today.wav
# run benchmark.py
python benchmark.py -m models/whisper-base/ --media ./how_are_you_doing_today.wav -n 2 --model-type speech-recognition

# Qwen3-Omni speech recognition
python benchmark.py -m models/qwen3-omni/ --media ./how_are_you_doing_today.wav -p "Transcribe this audio." -n 2 --model-type speech-recognition

# Gemma 4 speech recognition (requires transformers>=5.5; use transformers==5.10.0 for google/gemma-4-12B-it)
optimum-cli export openvino --model google/gemma-4-E4B-it --task image-text-to-text models/gemma-4-E4B-it
python benchmark.py -m models/gemma-4-E4B-it/ --media ./how_are_you_doing_today.wav -p "Transcribe this audio." -n 2 --model-type speech-recognition

# FunASR speech recognition
optimum-cli export openvino --model FunAudioLLM/Fun-ASR-Nano-2512 models/fun-asr
python benchmark.py -m models/fun-asr/ --media ./how_are_you_doing_today.wav -n 2

# SenseVoiceSmall speech recognition (export requires the funasr package)
optimum-cli export openvino --model FunAudioLLM/SenseVoiceSmall models/sensevoice-small --trust-remote-code
python benchmark.py -m models/sensevoice-small/ --media ./how_are_you_doing_today.wav -n 2
```

Gemma 4 supports 16 kHz mono audio up to 30 seconds. For OpenVINO GenAI, `llm_bench` automatically downmixes and resamples input audio. With `--optimum`, provide a 16 kHz file. The loader downmixes multichannel audio without resampling and passes one audio input per prompt.

> **Supported Speech to Text model types:** whisper, qwen3-asr, fun-asr, sense-voice, qwen3-omni, gemma4


### Text Rerank models
```sh
# convert model to OpenVINO IR format
optimum-cli export openvino --model cross-encoder/ms-marco-MiniLM-L2-v2 --task text-classification models/ms-marco-MiniLM-L2-v2
# run benchmark.py
python benchmark.py -m models/ms-marco-MiniLM-L2-v2/ -n 2 --model-type text-reranking
```

**Some additional parameters:**
- `-p`: Query.
- `--texts`: Text or list of texts of documents for reranking based on their relevance to a query.
- `--reranking_max_length`: Max length for text reranking. Input text will be padded or truncated to specified value.
- `--reranking_top_n`: Number of top results to return for text reranking
- `--texts_file`: Files with texts in JSONL format with candidates for reranking based on relevance to a prompt(query). Multiple files should be separated with space(s).

> **Supported Text Rerank model types:**: bge, bert, albert, roberta, xlm-roberta, qwen3

### Compare Text Embedding models
```sh
# convert model to OpenVINO IR format
optimum-cli export openvino --model BAAI/bge-small-en-v1.5 --task feature-extraction models/bge-small-en-v1.5
# run benchmark.py
python benchmark.py -m models/bge-small-en-v1.5/ -n 2 --model-type embedding
```

**Some additional parameters:**
- `-p`: Text for creating embeddings. Optional for Qwen3-VL-Embedding when `--media`/`--video` is given — the embedding is then computed for the media alone. Defaults to `"What is OpenVINO?"` for text-only runs.
- `--embedding_pooling`: Pooling type CLS or MEAN for encoders, LAST_TOKEN for decoders. Different post-processing is applied depending on the padding side.
- `--embedding_normalize`: Normalize embeddings
- `--embedding_max_length`: Max length for text embeddings. Input text will be padded or truncated to specified value.
- `--embedding_padding_side`: Side to use for padding 'left' or 'right'.
- `--embedding_prompt`: Instruction/system prompt used to guide embedding generation. Distinct from `-p`, which supplies the content being embedded. For Qwen3-VL-Embedding this defaults to `"Represent the user's input."`.

> **Supported Text Embeddings model types:**: bge, bert, albert, roberta, xlm-roberta, qwen3, qwen3-vl

### Compare Multimodal (Qwen3-VL) Embedding models
Qwen3-VL-Embedding shares its architecture with Qwen3-VL text generation; the embedding behavior requires `--model-type embedding` explicitly.
```sh
# convert model to OpenVINO IR format
optimum-cli export openvino --model Qwen/Qwen3-VL-Embedding-8B --task feature-extraction models/Qwen3-VL-Embedding-8B
# text-only embedding
python benchmark.py -m models/Qwen3-VL-Embedding-8B -n 2 --model-type embedding -p "Describe OpenVINO"
# image embedding
python benchmark.py -m models/Qwen3-VL-Embedding-8B -n 2 --model-type embedding -p "Represent this image" --media cat.png
# video embedding
python benchmark.py -m models/Qwen3-VL-Embedding-8B -n 2 --model-type embedding -p "Represent this video" --video video.mp4 -vf 4
# media-only embedding: -p is optional when media is provided
python benchmark.py -m models/Qwen3-VL-Embedding-8B -n 2 --model-type embedding --media cat.png
# with Optimum Intel
python benchmark.py -m models/Qwen3-VL-Embedding-8B -n 2 --model-type embedding --media cat.png --optimum
# JSONL input (each entry may include prompt/media/video; prompt may be omitted for media-only entries)
python benchmark.py -m models/Qwen3-VL-Embedding-8B -n 2 --model-type embedding -pf inputs.jsonl
```

The GenAI backend uses `openvino_genai.EmbeddingPipeline` when available (falling back to `TextEmbeddingPipeline` on older `openvino_genai`); multimodal inputs require `EmbeddingPipeline`. For Qwen3-VL-Embedding it applies `LAST_TOKEN` pooling by default and chat-template preprocessing. `--batch_size N` repeats the prompt N times; media (images/videos) are decoded once and applied to every prompt in the batch by the GenAI pipeline.

### Code Generation models
```sh
# convert model to OpenVINO IR format
optimum-cli export openvino --model Salesforce/codegen-350M-multi models/codegen-350M-multi
# run benchmark.py
python benchmark.py -m models/codegen-350M-multi -p "def hello_world():" -n 2 --model-type code_gen
```

> **Supported Code Generation model types:**: codegen, codegen2, stable-code, replit, codet5

### Video Generation Models
```sh
python benchmark.py -m models/LTX-Video/FP16 -p "A cat plays with ball on the christmas tree." --negative_prompt "worst quality, inconsistent motion, blurry, jittery, distorted" --num_frames 5 -n 2 --num_steps 25 --model-type text-to-video
```

Image-to-video requires an input image (`-i`/`--media`) and a model directory containing a `vae_encoder`. The prompt should describe how the input image animates:
```sh
python benchmark.py -m models/LTX-Video/FP16 -i input.png -p "The camera slowly pushes in as the scene comes to life with gentle, natural motion." --num_frames 5 -n 2 --num_steps 25 --model-type image-to-video
```

**Some additional parameters:**
- `--height`: Generated video height.
- `--width`: Generated video width.
- `--num_steps`: Number of inference steps for video generation.
- `--num_frames`: Number of frames in generated video.
- `--frame_rate`: Frame rate for video generation and saving.
- `--static_reshape`: Reshape video generation pipeline to specific width & height at pipeline creation time.
- `--guidance_scale`: guidance scale parameter for pipeline, supported via json JSON input only.
- `--guidance_rescale`: guidance rescale parameter for pipeline, supported via json JSON input only. **Note:** Currently not supported by LTX Pipeline with OpenVINO GenAI.
- `--taylorseer_config`: TaylorSeer cache configuration, supported via JSON string or path to JSON file.  **Note:** TaylorSeer caching is enabled by default for LTX Text2Video pipeline. To disable it for a baseline benchmark, pass `--taylorseer_config '{"disable_cache_after_step": 0}'`.

> **Supported Video Generation model types:** Lightricks/LTX-Video

## 8. Memory consumption mode
Enables memory usage information collection mode. This mode affects execution time, so it is not recommended to run memory consumption and performance benchmarking at the same time. Effect on performance can be reduced by specifying a longer --memory_consumption_interval, but the impact is still expected.

In process modes (`-mc 3` and `-mc 4`), the benchmark waits for the memory worker to initialize. If initialization fails, for example because the report directory cannot be created, the worker exits with an error and does not signal readiness. The benchmark stops instead of continuing without a memory monitor.

```sh
# run benchmark.py in memory consumption mode
python benchmark.py -m models/llama-2-7b-chat/ -p "What is openvino?" -n 2 --model-type text -mc 2 -mc_dir ./mem_output_info
```

**Parameters:**
- `-mc, --memory_consumption`: Enables memory usage information collection mode. If the value is 1, output the maximum memory consumption in warm-up iterations. If the value is 2, output the maximum memory consumption in all iterations. Then 3 means separated process, warm-up only, 4 - separated process with all iterations.
- `--memory_consumption_interval`: Interval sampling for memory consumption check in seconds, smaller value will lead to more precised memory consumption, but may affects performance.
- `--memory_consumption_cooldown`: Time for relaxing before workload, it allows to deallocate system resources by portable heap-trimming helper.
- `-mc_dir, --memory_consumption_dir`: Path to store memory consumption logs and chart. For process-based monitoring (`-mc 3`/`4`) it defaults to `./memory_consumption`.
- `--memory_sampler`: set of metrics to collect: base, full, win-gpu, or mac (macOS: adds `foot`, the physical footprint -- RSS-like but with compressed and GPU/Metal memory; `full` falls back to it on macOS).

## 9. Additional Resources

- **Error Troubleshooting:** Check the [NOTES.md](./doc/NOTES.md) for solutions to known issues.
- **Syntax and attributes of prompt file:** Refer to [PROMPT.md](./doc/PROMPT.md) for writing a prompt file.

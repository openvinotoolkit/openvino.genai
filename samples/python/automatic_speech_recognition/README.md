# Automatic speech recognition samples

These samples demonstrate speech recognition using `openvino_genai.ASRPipeline`, with WAV audio files as input. They keep configuration options minimal to encourage users to explore and customize the source code, for example, by experimenting with GPU inference.

## Download and convert the models and tokenizers

Install [../../export-requirements.txt](../../export-requirements.txt) to convert a model.

```sh
pip install -r ../../export-requirements.txt
```
These dependencies are needed only for model export, not for running already-exported OpenVINO models.

Some newer models may require the latest Optimum Intel. If needed, run:

```sh
pip install "optimum-intel @ git+https://github.com/huggingface/optimum-intel.git@main"
```

### Whisper

```sh
optimum-cli export openvino --trust-remote-code --model openai/whisper-base whisper-base
```
Alternatively, you can export the model using Python:

```python
from optimum.exporters.openvino.convert import export_tokenizer
from optimum.intel import OVModelForSpeechSeq2Seq
from transformers import AutoTokenizer

output_dir = "whisper-base"

model = OVModelForSpeechSeq2Seq.from_pretrained("openai/whisper-base", export=True, trust_remote_code=True)
model.save_pretrained(output_dir)

tokenizer = AutoTokenizer.from_pretrained("openai/whisper-base")
export_tokenizer(tokenizer, output_dir)
```


### Qwen3-ASR and Forced Aligner

Qwen3-ASR performs speech transcription. The Qwen3 Forced Aligner generates word-level timestamps for an existing transcript, which can be produced by Qwen3-ASR or by another ASR model. Export the models into separate directories.

```sh
pip install qwen-asr

optimum-cli export openvino --trust-remote-code --model Qwen/Qwen3-ASR-0.6B \
    --task automatic-speech-recognition-with-past qwen3-asr-ov

optimum-cli export openvino --trust-remote-code --model Qwen/Qwen3-ForcedAligner-0.6B \
    --task automatic-speech-recognition-with-past qwen3-forced-aligner-ov
```

### Fun-ASR-Nano

```sh
pip install funasr "transformers==4.57.6"

optimum-cli export openvino --trust-remote-code \
    --model FunAudioLLM/Fun-ASR-Nano-2512 fun-asr-nano-ov
```


## Prepare audio

Prepare audio file in wav format with sampling rate 16k Hz.

Download the example audio file: https://storage.openvinotoolkit.org/models_contrib/speech/2021.2/librispeech_s5/how_are_you_doing_today.wav

Alternatively, use [`recorder.py`](recorder.py) to record five seconds of audio from your microphone.

To install `PyAudio` dependency follow the [installation instructions](https://pypi.org/project/PyAudio/).

## Run the samples

Install [deployment-requirements.txt](../../deployment-requirements.txt) via `pip install -r ../../deployment-requirements.txt` and then choose one of the below samples to run.

### Automatic speech recognition

```sh
python automatic_speech_recognition.py whisper-base how_are_you_doing_today.wav
```

Output:

```text
 How are you doing today?
```

### Standalone Forced-aligner word timestamps

```sh
python forced_aligner_timestamps_generation.py fun-asr-nano-ov qwen3-forced-aligner-ov zh_sample.wav --language Chinese
```

Output:

```text
Transcription: 甚至出现交易几乎停滞的情况。

Word timestamps:
[0.40, 0.72]: 甚
[0.72, 0.96]: 至
[0.96, 1.12]: 出
...
```

Refer to the [Supported Models](https://openvinotoolkit.github.io/openvino.genai/docs/supported-models/#speech-recognition-models) for more details.

## ASR pipeline usage

```python
import openvino_genai
import librosa

def read_wav(filepath):
    raw_speech, samplerate = librosa.load(filepath, sr=16000)
    return raw_speech.tolist()

pipe = openvino_genai.ASRPipeline(model_dir, "CPU")
# Pipeline expects normalized audio with Sample Rate of 16kHz
raw_speech = read_wav('how_are_you_doing_today.wav')
result = pipe.generate(raw_speech)
#  How are you doing today?
```

### Transcription

All supported ASR models can transcribe audio without specifying a language. Multilingual Whisper and Qwen3-ASR also detect and report the input language, whereas Fun-ASR-Nano does not. Therefore, in the standalone forced-aligner sample, `--language` is optional with Qwen3-ASR but required with Fun-ASR-Nano.

```python
raw_speech = read_wav('how_are_you_doing_today.wav')
result = pipe.generate(raw_speech)
# How are you doing today?

raw_speech = read_wav('fr_sample.wav')
result = pipe.generate(raw_speech)
#  Il s'agit d'une entité très complexe qui consiste...
```

If the language is known, pass it to `generate()`:

```python
raw_speech = read_wav("how_are_you_doing_today.wav")
result = pipe.generate(raw_speech, language="en")
# How are you doing today?

raw_speech = read_wav("fr_sample.wav")
result = pipe.generate(raw_speech, language="fr")
# Il s'agit d'une entité très complexe qui consiste...
```

Whisper uses language codes such as `"en"` and `"zh"`, while Qwen3-ASR uses language names such as `"English"` and `"Chinese"`. The documented language hints for Fun-ASR-Nano are `"中文"`, `"英文"`, and `"日文"`.


### Timestamps prediction

Whisper can predict timestamps for recognized speech segments using `return_timestamps=True`. To generate word-level timestamps, pass `word_timestamps=True` both when constructing the Whisper pipeline and when calling `generate()`.

```python
raw_speech = read_wav("how_are_you_doing_today.wav")
result = pipe.generate(raw_speech, return_timestamps=True)

for chunk in result.chunks[0]:
    print(f"timestamps: [{chunk.start_ts:.2f}, {chunk.end_ts:.2f}] text: {chunk.text}")
# timestamps: [0.00, 2.00] text:  How are you doing today?
```

Qwen3-ASR can produce word-level timestamps if integrated with its forced aligner into ASRPipeline:

```python
aligner = openvino_genai.ASRForcedAligner(forced_aligner_model_dir, "CPU")
pipe = openvino_genai.ASRPipeline(qwen3_asr_model_dir, "CPU", forced_aligner=aligner)

raw_speech = read_wav("fr_audio.wav")
result = pipe.generate(raw_speech, word_timestamps=True)

print(f"Detected language: {result.languages[0]}")
print(f"Transcription: {result.texts[0]}")
print("\nWord timestamps:")

for word in result.words[0]:
    print(f"[{word.start_ts:.2f}, {word.end_ts:.2f}]: {word.text}")
```

Output:

```text
Detected language: French
Transcription: Les premiers cas de cette maladie saisonnière ont été déclarés fin juillet.

Word timestamps:
[1.04, 1.12]: Les
[1.12, 1.44]: premiers
[1.44, 1.52]: cas
...
```

### Whisper-specific features

#### Translation

Whisper normally performs transcription, producing text in the language of the source audio. To translate non-English speech into English, set the task to `"translate"`:

```python
raw_speech = read_wav("fr_sample.wav")
result = pipe.generate(raw_speech, task="translate")
# It is a very complex entity that consists...
```

#### Long-form audio transcription

Whisper processes audio in windows of up to 30 seconds. For longer recordings, the pipeline uses a sequential chunking algorithm with a sliding window to transcribe successive portions of the audio.

#### Initial prompt and hotwords

Whisper supports the `initial_prompt` and `hotwords` generation arguments:

- `initial_prompt`: initial prompt tokens passed as a previous transcription (after `<|startofprev|>` token) to the first processing window
- `hotwords`: hotwords tokens passed as a previous transcription (after `<|startofprev|>` token) to the all processing windows

These arguments help guide transcription and maintain consistent writing style. The supplied text does not need to be an actual earlier transcription. For example, an initial prompt can help recognize an uncommon name:

```python
result = pipe.generate(raw_speech)
#  He has gone and gone for good answered Paul Icrom who...

result = pipe.generate(raw_speech, initial_prompt="Polychrome")
#  He has gone and gone for good answered Polychrome who...
```

## Continuous batching with Qwen3-ASR

Qwen3-ASR model supports `ContinuousBatchingPipeline` API. The model's chat template is designed for transcription: it discards user text and assistant turns, so questions about earlier audio, translation instructions, and multi-turn audio conversations are not supported.

```python
import librosa
import openvino as ov
import openvino_genai as genai

wav_file_paths = ["audio_1.wav", "audio_2.wav"]
pipe = genai.ContinuousBatchingPipeline(model_dir, genai.SchedulerConfig(), "CPU")
config = genai.GenerationConfig()
handles = []
for request_id, path in enumerate(wav_file_paths):
    samples, _ = librosa.load(path, sr=16000)
    handle = pipe.add_request(
        request_id, "", images=[], videos=[], audios=[ov.Tensor(samples)],
        generation_config=config,
    )
    handles.append(handle)
while pipe.has_non_finished_requests():
    pipe.step()
for handle in handles:
    print(pipe.get_tokenizer().decode(handle.read_all()[0].generated_ids))
```

### Troubleshooting

#### Empty or incorrect transcription

If the output is empty or unintelligible, check the input audio and its sample rate. `ASRPipeline` expects normalized audio sampled at 16 kHz.

Example output:
```
----------------
```

You can also use `recorder.py` to create a compatible recording or FFmpeg to convert an existing recording.

## Streaming input audio

[`asr_streaming.py`](asr_streaming.py) transcribes audio while it is being spoken with `ASRStreamingSession` (Qwen3-ASR). It feeds a WAV file to the session in 0.5 s blocks at real-time speed, as a live microphone would deliver it, and prints the text as it becomes stable:

```python
session = openvino_genai.ASRStreamingSession(pipe, generation_config=generation_config)
for block in audio_blocks:
    session.push(block)                       # only buffers audio
    while (result := session.read()) is not None:  # runs inference once a full chunk is buffered
        print(result.new_committed_text)
session.end()                                 # close input
while (result := session.read()) is not None:  # remaining audio; the last result has is_final == True
    print(result.new_committed_text)
```

```sh
python asr_streaming.py qwen3-asr-ov how_are_you_doing_today.wav
```

### Streaming benchmark

[`asr_streaming_benchmark.py`](asr_streaming_benchmark.py) is a longer sample that exposes the streaming options and reports latency. Audio comes from the microphone, or from a WAV file fed at real-time speed.

Stream from a WAV file:

```sh
python asr_streaming_benchmark.py qwen3-asr-ov --wav how_are_you_doing_today.wav
```

Stream from a microphone for 10 seconds:

```sh
python asr_streaming_benchmark.py qwen3-asr-ov --duration 10
```

Streaming options, which set the matching `ASRStreamingConfig` fields:

- `--chunk-size-sec`: duration of new audio required before `read()` runs a decode pass, and the unit of the chunk counts below. Must be > 0.
- `--window-max-chunk-num`: maximum audio window decoded per pass, in chunks. 0 = unbounded. Must be 0 or greater than both `--window-rollback-chunk-num` and `--warmup-pass-num`.
- `--window-rollback-chunk-num`: chunks of already decoded audio the window is trimmed back to when it exceeds `--window-max-chunk-num`.
- `--warmup-pass-num`: the first decode passes never commit text; the pass right after also runs prefix-free. Must be less than `--window-max-chunk-num` when the latter is nonzero.
- `--context-rollback-token-num`: tokens at the tail of each pass treated as unstable and excluded from committed text.

`--streaming-max-new-tokens` sets `max_new_tokens` of the `ASRGenerationConfig` used by the streaming session (default: 32). The offline baseline keeps the model's default.

Audio is pushed to the session in blocks of `--block-ms` milliseconds (default: 500). This only sets how the sample delivers audio. Decode passes still run once `--chunk-size-sec` of new audio is buffered.

Each result exposes:

- `committed_text`: all stable text so far. It only grows.
- `new_committed_text`: stable text added by this result.
- `partial_text`: unstable tail that may change in the next result. Empty in the final result.
- `is_final`: true for the last result after `end()`.

The benchmark sample prints one timeline line per result: the newly committed text after `+`, and the unstable tail in `[ ]`. Then it compares latency with offline `generate()` over the same audio:

```text
partial audio   0.0-  2.0 s | read    986 ms | latency    986 ms | +"" [Streaming transcription turns speech]
partial audio   2.0-  4.0 s | read   1187 ms | latency   1187 ms | +"Streaming transcription" [ turns speech into text while]
partial audio   4.0-  6.0 s | read   1204 ms | latency   1204 ms | +" turns speech into text while the speaker" [ is still talking, and]
final   audio   6.0-  8.0 s | read    885 ms | latency    885 ms | +" is still talking, and then it stops." []

=== Latency: time from end of speech to text ===
streaming, every result: p50   1187 ms | p95   1204 ms | max   1204 ms
streaming, final result:    885 ms
offline generate()     :   1900 ms

=== Compute: total inference time ===
streaming, sum of read():   4262 ms | 0.53 s per 1 s of audio
offline generate()      :   1900 ms | 0.24 s per 1 s of audio
```

- `read`: time spent in `read()`, which runs inference on one chunk.
- `latency`: time from the moment the last sample of the chunk was spoken until `read()` returned its result.
- Offline `generate()` can only start after the speech has ended, so its whole duration is latency. Streaming runs most inference while the speech goes on.
- Compute above 1.0 s per 1 s of audio means streaming can't keep up with a live source, and its latency grows with every chunk. Re-decoding models such as Qwen3-ASR spend more compute than offline `generate()`, because every chunk re-transcribes the audio window.

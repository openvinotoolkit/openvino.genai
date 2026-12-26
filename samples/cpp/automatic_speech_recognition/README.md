# Automatic speech recognition samples

These samples demonstrate speech recognition using `ov::genai::ASRPipeline`, with WAV audio files as input. They keep configuration options minimal to encourage users to explore and customize the source code, for example, by experimenting with GPU inference.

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

## Run the samples

Follow [Get Started with Samples](https://docs.openvino.ai/2026/get-started/learn-openvino/openvino-samples/get-started-demos.html) to run the samples.

### Automatic speech recognition

```sh
automatic_speech_recognition whisper-base how_are_you_doing_today.wav
```

Output:

```text
 How are you doing today?
```

### Standalone Forced-aligner word timestamps

```sh
forced_aligner_timestamps_generation fun-asr-nano-ov qwen3-forced-aligner-ov zh_sample.wav --language Chinese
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

```c++
#include "openvino/genai/automatic_speech_recognition/pipeline.hpp"

ov::genai::ASRPipeline pipeline(model_dir, "CPU");
// Pipeline expects normalized audio with Sample Rate of 16kHz
ov::genai::RawSpeechInput raw_speech = read_wav("how_are_you_doing_today.wav");
auto result = pipeline.generate(raw_speech);
//  How are you doing today?
```

### Transcription

All supported ASR models can transcribe audio without specifying a language. Multilingual Whisper and Qwen3-ASR also detect and report the input language, whereas Fun-ASR-Nano does not. Therefore, in the standalone forced-aligner sample, `--language` is optional with Qwen3-ASR but required with Fun-ASR-Nano.

```c++
ov::genai::RawSpeechInput raw_speech = read_wav("how_are_you_doing_today.wav");
auto result = pipeline.generate(raw_speech);
//  How are you doing today?

raw_speech = read_wav("fr_sample.wav");
result = pipeline.generate(raw_speech);
//  Il s'agit d'une entité très complexe qui consiste...
```

If the language is known, pass it to `generate()`:

```c++
ov::genai::RawSpeechInput raw_speech = read_wav("how_are_you_doing_today.wav");
auto result = pipeline.generate(raw_speech, ov::genai::language("en"));
//  How are you doing today?

raw_speech = read_wav("fr_sample.wav");
result = pipeline.generate(raw_speech, ov::genai::language("fr"));
//  Il s'agit d'une entité très complexe qui consiste...
```

Whisper uses language codes such as `"en"` and `"zh"`, while Qwen3-ASR uses language names such as `"English"` and `"Chinese"`. The documented language hints for Fun-ASR-Nano are `"中文"`, `"英文"`, and `"日文"`.

### Timestamps prediction

Whisper can predict timestamps for recognized speech segments using `return_timestamps`. To generate word-level timestamps, pass `ov::genai::word_timestamps(true)` both when constructing the Whisper pipeline and when calling `generate()`.

```c++
ov::genai::RawSpeechInput raw_speech = read_wav("how_are_you_doing_today.wav");
auto result = pipeline.generate(raw_speech, ov::genai::return_timestamps(true));

std::cout << std::fixed << std::setprecision(2);
for (auto& chunk : (*result.chunks)[0]) {
    std::cout << "timestamps: [" << chunk.start_ts << ", " << chunk.end_ts << "] text: " << chunk.text << "\n";
}
// timestamps: [0.00, 2.00] text:  How are you doing today?
```

Qwen3-ASR can produce word-level timestamps if integrated with its forced aligner into ASRPipeline:

```c++
#include "openvino/genai/automatic_speech_recognition/forced_aligner.hpp"

auto aligner = std::make_shared<ov::genai::ASRForcedAligner>(forced_aligner_model_dir, "CPU");
ov::genai::ASRPipeline pipe(qwen3_asr_model_dir, "CPU", ov::genai::forced_aligner(aligner));

auto raw_speech = read_wav("fr_audio.wav");
auto result = pipe.generate(raw_speech, ov::genai::word_timestamps(true));

std::cout << "Detected language: " << result.languages[0] << "\n";
std::cout << "Transcription: " << result.texts[0] << "\n";
std::cout << "\nWord timestamps:\n";

std::cout << std::fixed << std::setprecision(2);
for (const auto& word : (*result.words)[0]) {
    std::cout << "[" << word.start_ts << ", " << word.end_ts << "]: " << word.text << "\n";
}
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

```c++
ov::genai::RawSpeechInput raw_speech = read_wav("fr_sample.wav");
auto result = pipeline.generate(raw_speech, ov::genai::task("translate"));
//  It is a very complex entity that consists...
```

#### Long-form audio transcription

Whisper processes audio in windows of up to 30 seconds. For longer recordings, the pipeline uses a sequential chunking algorithm with a sliding window to transcribe successive portions of the audio.

#### Initial prompt and hotwords

Whisper supports the `initial_prompt` and `hotwords` generation arguments:

- `initial_prompt`: initial prompt tokens passed as a previous transcription (after `<|startofprev|>` token) to the first processing window
- `hotwords`: hotwords tokens passed as a previous transcription (after `<|startofprev|>` token) to the all processing windows

These arguments help guide transcription and maintain consistent writing style. The supplied text does not need to be an actual earlier transcription. For example, an initial prompt can help recognize an uncommon name:

```c++
auto result = pipeline.generate(raw_speech);
//  He has gone and gone for good answered Paul Icrom who...

result = pipeline.generate(raw_speech, ov::genai::initial_prompt("Polychrome"));
//  He has gone and gone for good answered Polychrome who...
```

## Continuous batching with Qwen3-ASR

Qwen3-ASR model supports `ContinuousBatchingPipeline` API. The model's chat template is designed for transcription: it discards user text and assistant turns, so questions about earlier audio, translation instructions, and multi-turn audio conversations are not supported.

```cpp
ov::genai::ContinuousBatchingPipeline pipe(model_dir, ov::genai::SchedulerConfig{}, "CPU");
const std::vector<std::string> wav_file_paths = {"audio_1.wav", "audio_2.wav"};
auto config = pipe.get_config();
std::vector<ov::genai::GenerationHandle> handles;

for (const auto& path : wav_file_paths) {
    auto waveform = utils::audio::read_wav(path);
    ov::Tensor audio(ov::element::f32, {waveform.size()});
    std::copy(waveform.begin(), waveform.end(), audio.data<float>());

    const std::vector<ov::Tensor> audios{audio};
    auto handle = pipe.add_request(handles.size(), "", ov::genai::audios(audios),
                                   ov::genai::generation_config(config));
    handles.push_back(handle);
}

while (pipe.has_non_finished_requests()) {
    pipe.step();
}

for (const auto& handle : handles) {
    std::cout << pipe.get_tokenizer().decode(handle->read_all().front().generated_ids) << '\n';
}
```

### Troubleshooting

#### Empty or incorrect transcription

If the output is empty or unintelligible, check the input audio and its sample rate. `ASRPipeline` expects normalized audio sampled at 16 kHz.

Example output:
```
----------------
```

You can use FFmpeg to convert an existing recording.

## Streaming input audio

[`asr_streaming.cpp`](asr_streaming.cpp) transcribes audio while it is being spoken with `ov::genai::ASRStreamingSession` (Qwen3-ASR). It feeds a WAV file to the session in 0.5 s blocks at real-time speed, as a live microphone would deliver it, and prints the text as it becomes stable:

```c++
ov::genai::ASRStreamingSession session(pipeline, streaming_config, generation_config);
for (const auto& piece : audio_pieces) {
    session.push(piece);                 // only buffers audio
    while (auto result = session.read())  // runs inference once a full chunk is buffered
        print(*result);
}
session.end();                           // close input
while (auto result = session.read())      // remaining audio; the last result has is_final == true
    print(*result);
```

```sh
asr_streaming <MODEL_DIR> "<WAV_FILE_PATH>" <DEVICE>
```

For example:

```sh
asr_streaming qwen3-asr-ov how_are_you_doing_today.wav
```

### Streaming benchmark

[`asr_streaming_benchmark.cpp`](asr_streaming_benchmark.cpp) is a longer sample that exposes the streaming options and reports latency:

```sh
asr_streaming_benchmark <MODEL_DIR> <WAV_FILE> [--device DEVICE] [--chunk-size-sec SEC] [--block-ms MS]
                        [--window-max-chunk-num N] [--window-rollback-chunk-num N] [--warmup-pass-num N]
                        [--context-rollback-token-num N] [--streaming-max-new-tokens N] [--attention-backend PA|SDPA]
```

For example:

```sh
asr_streaming_benchmark qwen3-asr-ov how_are_you_doing_today.wav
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

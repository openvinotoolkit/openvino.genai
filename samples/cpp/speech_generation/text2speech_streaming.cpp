// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Speaks text while it arrives with Text2SpeechStreamingSession (Qwen3-TTS).
//
// A producer thread pushes the text word by word, the way an LLM reply arrives. The main thread reads the audio as
// soon as it is ready and prints a timeline with the latency of every result. Then the same text is generated in one
// go with Text2SpeechPipeline::generate() as a baseline.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "audio_utils.hpp"
#include "openvino/genai/speech_generation/text2speech_pipeline.hpp"
#include "openvino/genai/speech_generation/text2speech_streaming_session.hpp"

namespace {

using Clock = std::chrono::steady_clock;

constexpr size_t SAMPLE_RATE = 24000;

double ms_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

std::string to_upper(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::toupper(c));
    });
    return value;
}

/// Pieces like an LLM streams them: a word with the whitespace in front of it.
std::vector<std::string> split_words(const std::string& text) {
    std::vector<std::string> words;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t end = pos;
        while (end < text.size() && std::isspace(static_cast<unsigned char>(text[end]))) {
            ++end;
        }
        while (end < text.size() && !std::isspace(static_cast<unsigned char>(text[end]))) {
            ++end;
        }
        words.push_back(text.substr(pos, end - pos));
        pos = end;
    }
    return words;
}

/// Prints one timeline line per result and collects the timing of the stream.
class StreamReport {
public:
    StreamReport(size_t num_words, Clock::time_point text_start) : m_num_words{num_words}, m_text_start{text_start} {}

    void set_setup_ms(double setup_ms) {
        m_setup_ms = setup_ms;
    }

    /// Called by the producer after every push().
    void word_pushed(size_t words_pushed) {
        m_last_word_ms = ms_since(m_text_start);
        m_words_pushed = words_pushed;
    }

    /// read_ms: time spent in Text2SpeechStreamingSession::read() since the previous result. now_ms: time since the
    /// first word.
    void add(const ov::genai::Text2SpeechStreamingResult& result, double read_ms, double now_ms) {
        const size_t num_samples = result.speech ? result.speech.get_size() : 0;
        if (num_samples > 0) {
            const float* data = result.speech.data<const float>();
            m_waveform.insert(m_waveform.end(), data, data + num_samples);
        }
        m_compute_ms += read_ms;
        const double start_sec = static_cast<double>(result.start_sample) / result.output_sample_rate;
        const double end_sec = static_cast<double>(result.start_sample + num_samples) / result.output_sample_rate;
        if (num_samples > 0) {
            if (m_first_audio_ms < 0) {
                m_first_audio_ms = now_ms;
            }
            // Playback starts with the first audio and then runs in real time: the audio starting at start_sec is
            // needed at first_audio + start_sec. Arriving later than that is a stall.
            m_late_ms.push_back(std::max(0.0, now_ms - m_first_audio_ms - start_sec * 1000.0));
        }
        if (result.is_final) {
            m_final_audio_ms = now_ms;
        }
        std::printf("%-7s audio %5.2f-%5.2f s | read %6.0f ms | at %6.2f s | words pushed %zu/%zu\n",
                    result.is_final ? "final" : "partial",
                    start_sec,
                    end_sec,
                    read_ms,
                    now_ms / 1000.0,
                    m_words_pushed.load(),
                    m_num_words);
    }

    double first_audio_ms() const {
        return m_first_audio_ms;
    }
    double last_word_ms() const {
        return m_last_word_ms;
    }
    double final_audio_ms() const {
        return m_final_audio_ms;
    }
    double compute_ms() const {
        return m_compute_ms;
    }
    double setup_ms() const {
        return m_setup_ms;
    }
    const std::vector<double>& late_ms() const {
        return m_late_ms;
    }
    const std::vector<float>& waveform() const {
        return m_waveform;
    }

private:
    size_t m_num_words;
    Clock::time_point m_text_start;
    std::atomic<size_t> m_words_pushed{0};
    std::atomic<double> m_last_word_ms{0.0};  // Set by the producer thread.
    double m_first_audio_ms = -1.0;
    double m_final_audio_ms = 0.0;
    double m_setup_ms = 0.0;  // Time to construct the session, which prepares the voice and the start of the prompt.
    double m_compute_ms = 0.0;  // Total time spent in read(), i.e. the inference cost of the whole stream.
    std::vector<double> m_late_ms;  // By how much each chunk arrived after the playback position that needs it.
    std::vector<float> m_waveform;
};

std::unique_ptr<StreamReport> speak(ov::genai::Text2SpeechPipeline& pipeline,
                                    const std::string& text,
                                    const ov::Tensor& speaker_embedding,
                                    const ov::genai::SpeechGenerationConfig& generation_config,
                                    const ov::genai::Text2SpeechStreamingConfig& streaming_config,
                                    double words_per_second) {
    const std::vector<std::string> words = split_words(text);

    // 1. Open a session on the pipeline. The voice is configured exactly as for generate().
    const Clock::time_point setup_start = Clock::now();
    ov::genai::Text2SpeechStreamingSession session(pipeline, streaming_config, generation_config, speaker_embedding);
    const double setup_ms = ms_since(setup_start);

    const Clock::time_point text_start = Clock::now();
    auto report = std::make_unique<StreamReport>(words.size(), text_start);
    report->set_setup_ms(setup_ms);

    std::thread producer([&] {
        for (size_t index = 0; index < words.size(); ++index) {
            if (words_per_second > 0) {
                // Simulate a live source: the word arrives at its time.
                std::this_thread::sleep_until(text_start + std::chrono::duration_cast<Clock::duration>(
                                                               std::chrono::duration<double>(index / words_per_second)));
            }
            // 2. Feed text. push() only buffers it.
            session.push(words[index]);
            report->word_pushed(index + 1);
        }
        // 4. Close the text. The following read() calls speak the rest; the last result has is_final == true.
        session.end();
    });

    try {
        double read_ms = 0.0;  // Time in read() calls since the last result, including calls that returned nullopt.
        while (true) {
            // 3. Read audio. read() runs inference until a chunk is ready, and returns nullopt when it has to wait for
            // text. A call that returns nullopt may still have generated frames, whose audio is decoded with a later
            // call.
            const Clock::time_point read_start = Clock::now();
            const auto result = session.read();
            read_ms += ms_since(read_start);
            if (!result) {
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                continue;
            }
            report->add(*result, read_ms, ms_since(text_start));
            read_ms = 0.0;
            if (result->is_final) {
                break;
            }
        }
    } catch (...) {
        producer.join();
        throw;
    }
    producer.join();
    return report;
}

void print_summary(const StreamReport& report, double audio_sec, double offline_ms) {
    // Latency: offline generate() starts only after the last word has arrived, so all of its time is latency.
    // Streaming runs most inference while the text arrives; only the last chunks remain after the last word.
    std::cout << "\n=== Latency ===\n";
    std::printf("time to first audio, from the first word: %6.0f ms\n", report.first_audio_ms());
    std::printf("time from the last word to the final audio: streaming %6.0f ms | offline generate() %6.0f ms\n",
                report.final_audio_ms() - report.last_word_ms(),
                offline_ms);
    // Stalls: playback starts with the first audio and runs in real time. A chunk that arrives after the position
    // where it is needed is a gap in playback.
    std::vector<double> stalls;
    std::copy_if(report.late_ms().begin(), report.late_ms().end(), std::back_inserter(stalls), [](double late) {
        return late > 0;
    });
    std::printf("playback stalls: %zu of %zu chunks", stalls.size(), report.late_ms().size());
    if (!stalls.empty()) {
        std::printf(" | max %.0f ms", *std::max_element(stalls.begin(), stalls.end()));
    }
    std::printf("\n");

    // Compute: total inference time of the whole audio. Above 1.0 s per 1 s of audio, streaming can't keep up with
    // playback, and the audio will stall.
    std::cout << "\n=== Compute: total inference time ===\n";
    std::printf("streaming, session setup: %6.0f ms\n", report.setup_ms());
    std::printf("streaming, sum of read(): %6.0f ms | %4.2f s per 1 s of audio\n",
                report.compute_ms(),
                report.compute_ms() / 1000.0 / audio_sec);
    std::printf("offline generate()      : %6.0f ms | %4.2f s per 1 s of audio\n",
                offline_ms,
                offline_ms / 1000.0 / audio_sec);
}

}  // namespace

int main(int argc, char* argv[]) try {
    if (argc < 3) {
        throw std::runtime_error(
            std::string{"Usage: "} + argv[0] +
            " <MODEL_DIR> \"<TEXT>\" [--speaker <NAME>] [--instruct \"<TEXT>\"] [--language <LANG>]"
            " [--speaker_embedding_file_path <PATH.bin>] [--ref_audio_wav_path <PATH.wav>] [--ref_text \"<TEXT>\"]"
            " [--device <DEVICE>] [--words_per_second <N>] [--max_holdback_chars <N>] [--max_new_tokens <N>]"
            " [--seed <N>] [--warmup] [--output_wav_path <PATH.wav>] [--offline_output_wav_path <PATH.wav>]");
    }

    const std::filesystem::path models_path = argv[1];
    const std::string text = argv[2];
    std::string device = "CPU";
    std::string speaker;
    std::string instruct;
    std::string language;
    std::string ref_text;
    std::optional<std::string> speaker_embedding_path;
    std::optional<std::string> ref_audio_wav_path;
    std::optional<size_t> max_new_tokens;
    std::optional<size_t> seed;
    double words_per_second = 10.0;
    bool warmup = false;
    std::string output_wav_path = "output_audio_streaming.wav";
    std::string offline_output_wav_path = "output_audio_offline.wav";
    ov::genai::Text2SpeechStreamingConfig streaming_config;

    for (int i = 3; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--warmup") {
            warmup = true;
            continue;
        }
        if (i + 1 >= argc) {
            throw std::runtime_error("Missing value for " + arg);
        }
        const std::string value = argv[++i];
        if (arg == "--device") {
            device = value;
        } else if (arg == "--speaker") {
            speaker = value;
        } else if (arg == "--instruct") {
            instruct = value;
        } else if (arg == "--language") {
            language = value;
        } else if (arg == "--ref_text") {
            ref_text = value;
        } else if (arg == "--speaker_embedding_file_path") {
            speaker_embedding_path = value;
        } else if (arg == "--ref_audio_wav_path") {
            ref_audio_wav_path = value;
        } else if (arg == "--words_per_second") {
            words_per_second = std::stod(value);
        } else if (arg == "--max_holdback_chars") {
            streaming_config.max_holdback_chars = std::stoul(value);
        } else if (arg == "--max_new_tokens") {
            max_new_tokens = std::stoul(value);
        } else if (arg == "--seed") {
            seed = std::stoul(value);
        } else if (arg == "--output_wav_path") {
            output_wav_path = value;
        } else if (arg == "--offline_output_wav_path") {
            offline_output_wav_path = value;
        } else {
            throw std::runtime_error("Unexpected argument: " + arg);
        }
    }

    ov::AnyMap properties;
    if (to_upper(device).find("NPU") != std::string::npos || to_upper(device).find("GPU") != std::string::npos) {
        properties["CACHE_DIR"] = std::string("qwen3_tts_cache_dir");
    }
    ov::genai::Text2SpeechPipeline pipeline(models_path, device, properties);

    ov::genai::SpeechGenerationConfig generation_config = pipeline.get_generation_config();
    generation_config.speaker = speaker;
    generation_config.instruct = instruct;
    generation_config.language = language;
    if (!ref_text.empty()) {
        generation_config.ref_text = ref_text;
    }
    if (ref_audio_wav_path) {
        generation_config.ref_audio = utils::audio::read_wav_as_tensor(*ref_audio_wav_path, SAMPLE_RATE);
    }
    if (max_new_tokens) {
        generation_config.max_new_tokens = *max_new_tokens;
    }
    if (seed) {
        generation_config.rng_seed = *seed;
    }
    // A session always uses the streaming prompt layout, so the baseline does as well. With the same seed it then
    // generates the same audio.
    generation_config.non_streaming_mode = false;
    ov::Tensor speaker_embedding;
    if (speaker_embedding_path) {
        speaker_embedding =
            utils::audio::read_speaker_embedding(*speaker_embedding_path, pipeline.get_speaker_embedding_shape());
    }

    if (warmup) {
        // The first inference of a pipeline pays one-time costs, which would show up in the time to first audio.
        ov::genai::SpeechGenerationConfig warmup_config = generation_config;
        warmup_config.max_new_tokens = 16;
        const auto warmup_start = Clock::now();
        pipeline.generate(text, speaker_embedding, warmup_config);
        std::printf("[Info] Warmup generate() took %.1f ms.\n", ms_since(warmup_start));
    }

    const auto report =
        speak(pipeline, text, speaker_embedding, generation_config, streaming_config, words_per_second);

    // The audio of the stream, written once at the end.
    utils::audio::save_to_wav(report->waveform().data(), report->waveform().size(), output_wav_path, 32, SAMPLE_RATE);
    std::cout << "[Info] Streamed audio written to \"" << output_wav_path << "\".\n";

    // Offline baseline: the whole text in one generate() call, which can only start once the last word has arrived.
    const auto offline_start = Clock::now();
    const ov::genai::Text2SpeechDecodedResults offline = pipeline.generate(text, speaker_embedding, generation_config);
    const double offline_ms = ms_since(offline_start);
    const ov::Tensor& offline_speech = offline.speeches.at(0);
    utils::audio::save_to_wav(offline_speech.data<const float>(),
                              offline_speech.get_size(),
                              offline_output_wav_path,
                              32,
                              offline.output_sample_rate);
    std::cout << "[Info] Offline audio written to \"" << offline_output_wav_path << "\".\n";

    print_summary(*report, static_cast<double>(report->waveform().size()) / SAMPLE_RATE, offline_ms);
    return 0;
} catch (const std::exception& error) {
    std::cerr << "Error: " << error.what() << "\n";
    return 1;
}

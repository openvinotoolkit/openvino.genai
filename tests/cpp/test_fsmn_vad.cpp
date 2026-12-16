// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <ostream>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "automatic_speech_recognition/vad/fsmn_vad.hpp"
#include "automatic_speech_recognition/vad/fsmn_vad_feature_extractor.hpp"
#include "automatic_speech_recognition/vad/fsmn_vad_segmenter.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/genai/automatic_speech_recognition/voice_activity_detector.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reduce_max.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/sigmoid.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/runtime/core.hpp"

namespace ov::genai {

inline void PrintTo(const SpeechSegment& segment, std::ostream* os) {
    *os << "[" << segment.start_sample << ", " << segment.end_sample << ")";
}

inline bool operator==(const SpeechSegment& lhs, const SpeechSegment& rhs) {
    return lhs.start_sample == rhs.start_sample && lhs.end_sample == rhs.end_sample;
}

}  // namespace ov::genai

using ov::genai::SpeechSegment;
using ov::genai::VAD;
using ov::genai::VADStreamingResult;
using ov::genai::VADStreamingSession;
using ov::genai::fsmn_vad::FEATURE_SIZE;
using ov::genai::fsmn_vad::FeatureRows;
using ov::genai::fsmn_vad::FSMNVADFeatureExtractor;
using ov::genai::fsmn_vad::FSMNVADSegmenter;
using ov::genai::fsmn_vad::SegmentationConfig;
using ov::genai::fsmn_vad::VADInference;
using ov::genai::fsmn_vad::VADStreamingFeatureExtractor;

namespace {

std::vector<float> nonstationary_audio(const size_t sample_count) {
    std::vector<float> audio(sample_count);
    uint32_t state = 0x12345678;
    for (size_t index = 0; index < audio.size(); ++index) {
        state = state * 1664525 + 1013904223;
        const float noise = static_cast<float>(static_cast<int>((state >> 8) & 0xffff) - 32768) / 32768.0f;
        audio[index] = noise * 0.25f * static_cast<float>((index / 2000) % 4);
    }
    return audio;
}

std::filesystem::path write_mvn(const std::string& name,
                                const std::vector<float>& shifts,
                                const std::vector<float>& scales) {
    const std::filesystem::path path = std::filesystem::path(testing::TempDir()) / name;
    std::ofstream out(path);
    const auto write_section = [&out](const std::string& tag, const std::vector<float>& values) {
        out << tag << " " << values.size() << " " << values.size() << "\n";
        out << "<LearnRateCoef> 0 [";
        for (const float value : values) {
            out << " " << value;
        }
        out << " ]\n";
    };
    write_section("<AddShift>", shifts);
    write_section("<Rescale>", scales);
    return path;
}

std::vector<float> audible_audio(const size_t sample_count) {
    const std::vector<float> audio = nonstationary_audio(sample_count + 2000);
    return std::vector<float>(audio.begin() + 2000, audio.end());
}

FSMNVADFeatureExtractor non_identity_extractor() {
    std::vector<float> shifts(FEATURE_SIZE);
    std::vector<float> scales(FEATURE_SIZE);
    for (size_t dim = 0; dim < FEATURE_SIZE; ++dim) {
        shifts[dim] = -2.0f + 0.01f * static_cast<float>(dim);
        scales[dim] = 0.5f + 1.0f / static_cast<float>(dim + 1);
    }
    return FSMNVADFeatureExtractor(write_mvn("fsmn_vad.mvn", shifts, scales));
}

FeatureRows whole_recording_rows(const FSMNVADFeatureExtractor& extractor, const std::vector<float>& audio) {
    const size_t frames = FSMNVADFeatureExtractor::frame_count(audio.size());
    FeatureRows rows{0, std::vector<float>(frames * FEATURE_SIZE), std::vector<float>(frames)};
    extractor.extract(audio, 0, rows.features, rows.energy_db);
    return rows;
}

void append_rows(FeatureRows& all, const FeatureRows& rows) {
    EXPECT_EQ(rows.first_frame, all.energy_db.size());
    EXPECT_EQ(rows.features.size(), rows.energy_db.size() * FEATURE_SIZE);
    all.features.insert(all.features.end(), rows.features.begin(), rows.features.end());
    all.energy_db.insert(all.energy_db.end(), rows.energy_db.begin(), rows.energy_db.end());
}

FeatureRows streamed_rows(const FSMNVADFeatureExtractor& extractor,
                          const std::vector<float>& audio,
                          const std::vector<size_t>& block_sizes) {
    VADStreamingFeatureExtractor streaming(extractor);
    FeatureRows all;
    size_t pushed = 0;
    for (size_t block = 0; pushed < audio.size(); ++block) {
        const size_t count = std::min(block_sizes[block % block_sizes.size()], audio.size() - pushed);
        append_rows(all, streaming.push(std::span(audio).subspan(pushed, count)));
        pushed += count;
        const size_t live_rows = pushed >= 720 ? (pushed - 720) / 160 + 1 : 0;
        EXPECT_EQ(all.energy_db.size(), live_rows) << "after " << pushed << " samples";
    }
    append_rows(all, streaming.finish());
    return all;
}

ov::CompiledModel compile_recurrent_model() {
    using ov::op::v0::Constant;
    const auto speech = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 400});
    speech->output(0).set_names({"speech"});
    const auto block_sum =
        std::make_shared<ov::op::v1::ReduceSum>(speech, Constant::create(ov::element::i64, {3}, {0, 1, 2}));
    ov::ParameterVector parameters{speech};
    ov::OutputVector outputs;
    std::shared_ptr<ov::Node> carried = Constant::create(ov::element::f32, {}, {0.0f});
    for (size_t cache = 0; cache < ov::genai::fsmn_vad::CACHE_COUNT; ++cache) {
        const auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 128, 19, 1});
        input->output(0).set_names({"in_cache" + std::to_string(cache)});
        parameters.push_back(input);
        const auto output = std::make_shared<ov::op::v1::Add>(input, block_sum);
        output->output(0).set_names({"out_cache" + std::to_string(cache)});
        outputs.push_back(output);
        carried = std::make_shared<ov::op::v1::Add>(
            carried,
            std::make_shared<ov::op::v1::ReduceMax>(input, Constant::create(ov::element::i64, {4}, {0, 1, 2, 3})));
    }
    const auto columns = std::make_shared<ov::op::v8::Slice>(speech,
                                                             Constant::create(ov::element::i64, {1}, {0}),
                                                             Constant::create(ov::element::i64, {1}, {248}),
                                                             Constant::create(ov::element::i64, {1}, {1}),
                                                             Constant::create(ov::element::i64, {1}, {2}));
    const auto probabilities = std::make_shared<ov::op::v1::Add>(columns, carried);
    probabilities->output(0).set_names({"probabilities"});
    outputs.insert(outputs.begin(), probabilities);
    return ov::Core().compile_model(std::make_shared<ov::Model>(outputs, parameters), "CPU");
}

std::vector<float> integer_features(const size_t rows, const size_t seed) {
    std::vector<float> features(rows * FEATURE_SIZE);
    for (size_t index = 0; index < features.size(); ++index) {
        features[index] = static_cast<float>((index * 7 + index / FEATURE_SIZE * 5 + seed) % 4);
    }
    return features;
}

std::vector<float> expected_silence(const std::vector<float>& features, const std::vector<size_t>& blocks) {
    std::vector<float> expected;
    float carried = 0.0f;
    size_t row = 0;
    for (const size_t block : blocks) {
        float block_sum = 0.0f;
        for (size_t index = row; index < row + block; ++index) {
            expected.push_back(features[index * FEATURE_SIZE] + ov::genai::fsmn_vad::CACHE_COUNT * carried);
            for (size_t column = 0; column < FEATURE_SIZE; ++column) {
                block_sum += features[index * FEATURE_SIZE + column];
            }
        }
        carried += block_sum;
        row += block;
    }
    return expected;
}

std::vector<float> infer_block(VADInference& inference, const std::vector<float>& features, size_t row, size_t rows) {
    std::vector<float> silence(rows);
    inference.infer(std::span(features).subspan(row * FEATURE_SIZE, rows * FEATURE_SIZE), silence);
    return silence;
}

using Segments = std::vector<SpeechSegment>;

struct FrameRun {
    size_t frames;
    float silence_probability;
};

Segments segment(const std::vector<FrameRun>& runs) {
    size_t total = 0;
    for (const FrameRun& run : runs) {
        total += run.frames;
    }
    FSMNVADSegmenter segmenter({});
    size_t frame = 0;
    for (const FrameRun& run : runs) {
        for (size_t index = 0; index < run.frames; ++index) {
            segmenter.push(run.silence_probability, 0.0f, ++frame == total);
        }
    }
    return segmenter.segments();
}

using SpeechFrames = std::vector<bool>;

SpeechFrames speech_frames(const std::vector<std::pair<size_t, bool>>& runs) {
    SpeechFrames frames;
    for (const auto& [count, is_speech] : runs) {
        frames.insert(frames.end(), count, is_speech);
    }
    return frames;
}

SpeechFrames random_speech_frames(uint32_t state) {
    SpeechFrames frames;
    bool is_speech = false;
    while (frames.size() < 2000) {
        state = state * 1664525 + 1013904223;
        frames.insert(frames.end(), 1 + (state >> 8) % 40, is_speech);
        is_speech = !is_speech;
    }
    return frames;
}

std::vector<SpeechFrames> streaming_inputs() {
    std::vector<std::pair<size_t, bool>> gaps{{60, false}};
    for (const size_t gap : {1, 2, 5, 9, 10, 11, 12, 13, 14, 16, 20, 30, 60}) {
        gaps.insert(gaps.end(), {{40, true}, {gap, false}});
    }
    gaps.push_back({100, false});
    std::vector<std::pair<size_t, bool>> flicker{{30, false}};
    for (size_t index = 0; index < 50; ++index) {
        flicker.insert(flicker.end(), {{3, true}, {1, false}});
    }
    for (size_t index = 0; index < 50; ++index) {
        flicker.insert(flicker.end(), {{1, true}, {1, false}});
    }
    flicker.push_back({80, false});
    return {
        speech_frames(gaps),
        speech_frames(flicker),
        speech_frames({{50, false}, {450, true}, {30, false}, {120, true}, {100, false}}),
        speech_frames({{40, false}, {50, true}, {5, false}}),
        speech_frames({{40, false}, {50, true}, {25, false}}),
        speech_frames({{80, false}, {15, true}}),
        random_speech_frames(1),
        random_speech_frames(2),
        random_speech_frames(3),
    };
}

void push_frame(FSMNVADSegmenter& segmenter, const bool is_speech, const bool is_final_frame) {
    segmenter.push(is_speech ? 0.0f : 1.0f, 0.0f, is_final_frame);
}

Segments segment_frames(const SegmentationConfig& config, const SpeechFrames& frames) {
    FSMNVADSegmenter segmenter(config);
    for (size_t frame = 0; frame < frames.size(); ++frame) {
        push_frame(segmenter, frames[frame], frame + 1 == frames.size());
    }
    return segmenter.segments();
}

std::vector<Segments> emit_while_segmenting(const SegmentationConfig& config,
                                            const SpeechFrames& frames,
                                            const bool discard) {
    FSMNVADSegmenter segmenter(config);
    Segments observed;
    std::vector<Segments> pieces;
    size_t discarded = 0;
    size_t finished = 0;
    size_t pending_audio_start = 0;
    for (size_t frame = 0; frame < frames.size(); ++frame) {
        const bool is_final_frame = frame + 1 == frames.size();
        push_frame(segmenter, frames[frame], is_final_frame);
        const Segments current = segmenter.segments();
        const size_t held_end = discarded + current.size();
        for (size_t index = finished; index < held_end; ++index) {
            const SpeechSegment& segment = current[index - discarded];
            if (index < observed.size()) {
                EXPECT_EQ(segment.start_sample, observed[index].start_sample) << "frame " << frame;
                EXPECT_GE(segment.end_sample, observed[index].end_sample) << "frame " << frame;
                observed[index] = segment;
            } else {
                observed.push_back(segment);
                pieces.emplace_back();
            }
            const size_t emitted_end = pieces[index].empty() ? segment.start_sample : pieces[index].back().end_sample;
            const bool closed = index + 1 < held_end || !segmenter.is_last_segment_open() || is_final_frame;
            if (closed) {
                EXPECT_GT(segment.end_sample, emitted_end) << "frame " << frame << " segment " << index;
            }
            if (segment.end_sample > emitted_end) {
                EXPECT_GE(emitted_end, pending_audio_start) << "frame " << frame;
                pieces[index].push_back({emitted_end, segment.end_sample});
            }
            if (closed) {
                finished = index + 1;
            }
        }
        EXPECT_GE(segmenter.pending_audio_start(), pending_audio_start) << "frame " << frame;
        pending_audio_start = segmenter.pending_audio_start();
        if (discard && !current.empty()) {
            const size_t count = std::min(finished - discarded, current.size() - 1);
            segmenter.discard_closed_segments(count);
            discarded += count;
        }
    }
    EXPECT_EQ(finished, observed.size());
    return pieces;
}

struct StreamingCase {
    std::string name;
    SegmentationConfig config;
};

std::ostream& operator<<(std::ostream& os, const StreamingCase& streaming_case) {
    return os << streaming_case.name;
}

std::vector<float> noise_runs(const std::vector<std::pair<size_t, float>>& runs) {
    std::vector<float> audio;
    uint32_t state = 0x2468ace1;
    for (const auto& [count, amplitude] : runs) {
        for (size_t index = 0; index < count; ++index) {
            state = state * 1664525 + 1013904223;
            audio.push_back(amplitude * (static_cast<float>((state >> 8) & 0xffff) / 32768.0f - 1.0f));
        }
    }
    return audio;
}

std::pair<float, float> first_feature_range(const std::vector<float>& audio) {
    const FSMNVADFeatureExtractor extractor(write_mvn("energy_vad_identity.mvn",
                                                      std::vector<float>(FEATURE_SIZE, 0.0f),
                                                      std::vector<float>(FEATURE_SIZE, 1.0f)));
    const FeatureRows rows = whole_recording_rows(extractor, audio);
    std::pair<float, float> range{std::numeric_limits<float>::max(), std::numeric_limits<float>::lowest()};
    for (size_t row = 0; row < rows.energy_db.size(); ++row) {
        range.first = std::min(range.first, rows.features[row * FEATURE_SIZE]);
        range.second = std::max(range.second, rows.features[row * FEATURE_SIZE]);
    }
    return range;
}

constexpr float QUIET = 0.02f;
constexpr float LOUD = 1.0f;

std::filesystem::path write_energy_vad(const std::string& name, const bool invalid_when_loud) {
    using ov::op::v0::Constant;
    const auto silence = first_feature_range(std::vector<float>(16000, 0.0f));
    const auto quiet = first_feature_range(noise_runs({{16000, QUIET}}));
    const auto loud = first_feature_range(noise_runs({{16000, LOUD}}));
    OPENVINO_ASSERT(silence.second < quiet.first && quiet.second < loud.first, "Synthetic VAD levels overlap");

    const auto speech = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 400});
    speech->output(0).set_names({"speech"});
    const auto columns = std::make_shared<ov::op::v8::Slice>(speech,
                                                             Constant::create(ov::element::i64, {1}, {0}),
                                                             Constant::create(ov::element::i64, {1}, {248}),
                                                             Constant::create(ov::element::i64, {1}, {1}),
                                                             Constant::create(ov::element::i64, {1}, {2}));
    std::shared_ptr<ov::Node> probabilities =
        std::make_shared<ov::op::v0::Sigmoid>(std::make_shared<ov::op::v1::Multiply>(
            std::make_shared<ov::op::v1::Subtract>(
                Constant::create(ov::element::f32, {}, {(silence.second + quiet.first) / 2.0f}),
                columns),
            Constant::create(ov::element::f32, {}, {10.0f})));
    if (invalid_when_loud) {
        probabilities = std::make_shared<ov::op::v1::Add>(
            probabilities,
            std::make_shared<ov::op::v0::Relu>(std::make_shared<ov::op::v1::Subtract>(
                columns,
                Constant::create(ov::element::f32, {}, {(quiet.second + loud.first) / 2.0f}))));
    }
    probabilities->output(0).set_names({"probabilities"});
    ov::ParameterVector parameters{speech};
    ov::OutputVector outputs{probabilities};
    for (size_t cache = 0; cache < ov::genai::fsmn_vad::CACHE_COUNT; ++cache) {
        const auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 128, 19, 1});
        input->output(0).set_names({"in_cache" + std::to_string(cache)});
        parameters.push_back(input);
        const auto output = std::make_shared<ov::op::v1::Add>(input, Constant::create(ov::element::f32, {}, {1.0f}));
        output->output(0).set_names({"out_cache" + std::to_string(cache)});
        outputs.push_back(output);
    }

    const std::filesystem::path dir = std::filesystem::path(testing::TempDir()) / name;
    std::filesystem::create_directories(dir);
    ov::save_model(std::make_shared<ov::Model>(outputs, parameters), (dir / "openvino_model.xml").string(), false);
    std::ofstream(dir / "config.json") << R"({"model_type": "fsmn_vad"})";
    write_mvn(name + "/am.mvn", std::vector<float>(FEATURE_SIZE, 0.0f), std::vector<float>(FEATURE_SIZE, 1.0f));
    return dir;
}

const std::filesystem::path& energy_vad_dir() {
    static const std::filesystem::path dir = write_energy_vad("energy_vad", false);
    return dir;
}

std::vector<float> speech_recording() {
    return noise_runs({{8000, 0.0f},
                       {19200, QUIET},
                       {9600, 0.0f},
                       {56000, QUIET},
                       {16000, 0.0f},
                       {4800, QUIET},
                       {16000, 0.0f},
                       {32000, QUIET},
                       {4000, 0.0f}});
}

size_t to_sample(const double seconds) {
    return static_cast<size_t>(std::llround(seconds * 16000.0));
}

Segments offline_segments(VAD& vad, const std::vector<float>& audio, const ov::AnyMap& properties) {
    const std::vector<std::vector<ov::genai::SpeechTimestamp>> results = vad.get_speech_timestamps(audio, properties);
    Segments segments;
    for (const ov::genai::SpeechTimestamp& timestamp : results.at(0)) {
        segments.push_back({to_sample(timestamp.start_ts), to_sample(timestamp.end_ts)});
    }
    return segments;
}

struct StreamedSpeech {
    Segments segments;
    std::vector<VADStreamingResult> pieces;
    std::vector<size_t> pushed_before_piece;
    bool emitted_before_end = false;
};

StreamedSpeech stream_speech(VADStreamingSession& session,
                             const std::vector<float>& audio,
                             const std::vector<size_t>& block_sizes) {
    StreamedSpeech streamed;
    bool in_segment = false;
    bool terminated = false;
    size_t pushed = 0;
    const auto drain = [&](const bool ended) {
        while (std::optional<VADStreamingResult> result = session.read()) {
            EXPECT_FALSE(terminated);
            if (result->is_final) {
                EXPECT_TRUE(result->samples.empty());
                EXPECT_FALSE(result->is_speech_start || result->is_speech_end);
                EXPECT_EQ(result->timestamp.start_ts, static_cast<double>(audio.size()) / 16000.0);
                EXPECT_EQ(result->timestamp.end_ts, static_cast<double>(audio.size()) / 16000.0);
                terminated = true;
                continue;
            }
            const size_t begin = to_sample(result->timestamp.start_ts);
            const size_t end = to_sample(result->timestamp.end_ts);
            EXPECT_LT(begin, end);
            EXPECT_EQ(result->samples, std::vector<float>(audio.begin() + begin, audio.begin() + end));
            EXPECT_EQ(result->is_speech_start, !in_segment);
            if (result->is_speech_start) {
                EXPECT_TRUE(streamed.segments.empty() || streamed.segments.back().end_sample <= begin);
                streamed.segments.push_back({begin, end});
            } else if (!streamed.segments.empty()) {
                EXPECT_EQ(begin, streamed.segments.back().end_sample);
                streamed.segments.back().end_sample = end;
            }
            in_segment = !result->is_speech_end;
            streamed.emitted_before_end = streamed.emitted_before_end || !ended;
            streamed.pieces.push_back(std::move(*result));
            streamed.pushed_before_piece.push_back(pushed);
        }
    };
    for (size_t block = 0; pushed < audio.size(); ++block) {
        const size_t count = std::min(block_sizes[block % block_sizes.size()], audio.size() - pushed);
        session.push(std::vector<float>(audio.begin() + pushed, audio.begin() + pushed + count));
        pushed += count;
        drain(false);
    }
    session.end();
    drain(true);
    EXPECT_TRUE(terminated);
    EXPECT_FALSE(in_segment);
    EXPECT_FALSE(session.read().has_value());
    return streamed;
}

}  // namespace

TEST(FSMNVADFeatureExtractor, CountsCompleteFrames) {
    EXPECT_EQ(FSMNVADFeatureExtractor::frame_count(399), 0u);
    EXPECT_EQ(FSMNVADFeatureExtractor::frame_count(400), 1u);
    EXPECT_EQ(FSMNVADFeatureExtractor::frame_count(559), 1u);
    EXPECT_EQ(FSMNVADFeatureExtractor::frame_count(560), 2u);
}

TEST(FSMNVADFeatureExtractor, BlocksMatchWholeRecording) {
    std::vector<float> shifts(FEATURE_SIZE);
    std::vector<float> scales(FEATURE_SIZE);
    for (size_t dim = 0; dim < FEATURE_SIZE; ++dim) {
        shifts[dim] = -2.0f + 0.01f * static_cast<float>(dim);
        scales[dim] = 0.5f + 1.0f / static_cast<float>(dim + 1);
    }
    const FSMNVADFeatureExtractor extractor(write_mvn("fsmn_vad.mvn", shifts, scales));
    const std::vector<float> audio = nonstationary_audio(16123);
    const size_t frames = FSMNVADFeatureExtractor::frame_count(audio.size());

    std::vector<float> whole_features(frames * FEATURE_SIZE);
    std::vector<float> whole_decibels(frames);
    extractor.extract(audio, 0, whole_features, whole_decibels);

    for (const size_t block : {size_t{1}, size_t{7}}) {
        std::vector<float> features(frames * FEATURE_SIZE);
        std::vector<float> decibels(frames);
        for (size_t first = 0; first < frames; first += block) {
            const size_t count = std::min(block, frames - first);
            extractor.extract(audio,
                              first,
                              std::span(features).subspan(first * FEATURE_SIZE, count * FEATURE_SIZE),
                              std::span(decibels).subspan(first, count));
        }
        EXPECT_EQ(features, whole_features) << "block=" << block;
        EXPECT_EQ(decibels, whole_decibels) << "block=" << block;
    }
}

TEST(VADStreamingFeatureExtractor, MatchesWholeRecording) {
    const FSMNVADFeatureExtractor extractor = non_identity_extractor();
    const std::vector<std::vector<size_t>> block_patterns{{16123}, {160}, {1000}, {7, 400, 1, 333, 1601, 2}};
    for (const size_t length : {0, 1, 399, 400, 401, 559, 560, 719, 720, 721, 880, 16123}) {
        const std::vector<float> audio = audible_audio(length);
        const FeatureRows whole = whole_recording_rows(extractor, audio);
        std::vector<std::vector<size_t>> patterns = block_patterns;
        if (length <= 1000) {
            patterns.push_back({1});
        }
        for (const std::vector<size_t>& blocks : patterns) {
            const FeatureRows streamed = streamed_rows(extractor, audio, blocks);
            EXPECT_EQ(streamed.features, whole.features) << "length=" << length << " first block=" << blocks.front();
            EXPECT_EQ(streamed.energy_db, whole.energy_db) << "length=" << length << " first block=" << blocks.front();
        }
    }
}

TEST(VADStreamingFeatureExtractor, InputBoundaryIsNotRecordingEnd) {
    const FSMNVADFeatureExtractor extractor = non_identity_extractor();
    const std::vector<float> audio = audible_audio(16123);
    const std::vector<float> prefix(audio.begin(), audio.begin() + 1000);
    const FeatureRows whole = whole_recording_rows(extractor, audio);
    const FeatureRows prefix_only = whole_recording_rows(extractor, prefix);
    ASSERT_EQ(prefix_only.energy_db.size(), 4u);

    VADStreamingFeatureExtractor streaming(extractor);
    FeatureRows all;
    append_rows(all, streaming.push(prefix));
    ASSERT_EQ(all.energy_db.size(), 2u);
    append_rows(all, streaming.push(std::span(audio).subspan(prefix.size())));
    append_rows(all, streaming.finish());
    ASSERT_EQ(all.features, whole.features);

    const auto row = [](const FeatureRows& rows, const size_t frame) {
        return std::vector<float>(rows.features.begin() + frame * FEATURE_SIZE,
                                  rows.features.begin() + (frame + 1) * FEATURE_SIZE);
    };
    for (const size_t frame : {2, 3}) {
        EXPECT_NE(row(all, frame), row(prefix_only, frame)) << "frame " << frame;
    }
}

TEST(VADStreamingFeatureExtractor, RejectsUseAfterFinish) {
    const FSMNVADFeatureExtractor extractor = non_identity_extractor();
    VADStreamingFeatureExtractor streaming(extractor);
    EXPECT_TRUE(streaming.finish().energy_db.empty());
    const std::vector<float> audio(400);
    EXPECT_THROW(streaming.push(audio), ov::Exception);
    EXPECT_THROW(streaming.finish(), ov::Exception);
}

TEST(VADInference, CarriesCachesAcrossBlocks) {
    ov::CompiledModel model = compile_recurrent_model();
    const std::vector<size_t> blocks{7, 0, 1, 12, 10};
    const std::vector<float> features = integer_features(30, 0);
    VADInference inference(model);
    std::vector<float> silence;
    size_t row = 0;
    for (const size_t block : blocks) {
        const std::vector<float> block_silence = infer_block(inference, features, row, block);
        silence.insert(silence.end(), block_silence.begin(), block_silence.end());
        row += block;
    }
    EXPECT_EQ(silence, expected_silence(features, blocks));
}

TEST(VADInference, InstancesHaveIndependentState) {
    ov::CompiledModel model = compile_recurrent_model();
    const std::vector<float> first = integer_features(20, 1);
    const std::vector<float> second = integer_features(20, 2);
    VADInference first_inference(model);
    VADInference second_inference(model);
    std::vector<float> first_silence;
    std::vector<float> second_silence;
    for (size_t row = 0; row < 20; row += 5) {
        const std::vector<float> first_block = infer_block(first_inference, first, row, 5);
        const std::vector<float> second_block = infer_block(second_inference, second, row, 5);
        first_silence.insert(first_silence.end(), first_block.begin(), first_block.end());
        second_silence.insert(second_silence.end(), second_block.begin(), second_block.end());
    }
    EXPECT_EQ(first_silence, expected_silence(first, {5, 5, 5, 5}));
    EXPECT_EQ(second_silence, expected_silence(second, {5, 5, 5, 5}));

    VADInference fresh_inference(model);
    EXPECT_EQ(infer_block(fresh_inference, second, 0, 20), expected_silence(second, {20}));
}

TEST(FSMNVADSegmentationConfig, Defaults) {
    const SegmentationConfig config;
    EXPECT_EQ(config.max_end_silence_time_ms, 800u);
    EXPECT_EQ(config.max_single_segment_time_ms, 60000u);
    EXPECT_EQ(config.speech_noise_threshold, 0.6);
}

// Expected segments are FunASR 1.4.16 FsmnVADStreaming fixed-mode output; at exactly 0 and 1, where FunASR raises,
// they are its output just inside those limits.
TEST(FSMNVADSegmenter, SilenceProbabilityLimits) {
    EXPECT_EQ(segment({{100, 1.0f}, {100, 0.0f}, {200, 1.0f}}), (Segments{{11840, 34560}}));
}

TEST(FSMNVADSegmenter, RejectsInvalidSilenceProbability) {
    for (const float probability : {-0.1f, 1.1f, std::numeric_limits<float>::quiet_NaN()}) {
        FSMNVADSegmenter segmenter({});
        EXPECT_THROW(segmenter.push(probability, 0.0f, false), ov::Exception) << probability;
    }
}

class FSMNVADSegmenterStreaming : public testing::TestWithParam<StreamingCase> {};

TEST_P(FSMNVADSegmenterStreaming, EmittedPiecesCoverOfflineSegments) {
    const SegmentationConfig& config = GetParam().config;
    const std::vector<SpeechFrames> inputs = streaming_inputs();
    for (size_t input = 0; input < inputs.size(); ++input) {
        SCOPED_TRACE("input " + std::to_string(input));
        const Segments offline = segment_frames(config, inputs[input]);
        const std::vector<Segments> pieces = emit_while_segmenting(config, inputs[input], false);
        ASSERT_EQ(pieces.size(), offline.size());
        for (size_t index = 0; index < offline.size(); ++index) {
            ASSERT_FALSE(pieces[index].empty()) << "segment " << index;
            EXPECT_EQ(pieces[index].front().start_sample, offline[index].start_sample) << "segment " << index;
            EXPECT_EQ(pieces[index].back().end_sample, offline[index].end_sample) << "segment " << index;
            for (size_t piece = 1; piece < pieces[index].size(); ++piece) {
                EXPECT_EQ(pieces[index][piece].start_sample, pieces[index][piece - 1].end_sample)
                    << "segment " << index << " piece " << piece;
            }
        }
        EXPECT_EQ(emit_while_segmenting(config, inputs[input], true), pieces);
    }
}

constexpr size_t LONGEST_MS = ov::genai::fsmn_vad::MAX_DURATION_MS;

INSTANTIATE_TEST_SUITE_P(Settings,
                         FSMNVADSegmenterStreaming,
                         testing::Values(StreamingCase{"defaults", {}},
                                         StreamingCase{"end_silence_0", {0, 60000, 0.6}},
                                         StreamingCase{"end_silence_150", {150, 60000, 0.6}},
                                         StreamingCase{"end_silence_260", {260, 60000, 0.6}},
                                         StreamingCase{"end_silence_269", {269, 60000, 0.6}},
                                         StreamingCase{"end_silence_270", {270, 60000, 0.6}},
                                         StreamingCase{"end_silence_271", {271, 60000, 0.6}},
                                         StreamingCase{"end_silence_280", {280, 60000, 0.6}},
                                         StreamingCase{"max_segment_0", {800, 0, 0.6}},
                                         StreamingCase{"max_segment_420", {800, 420, 0.6}},
                                         StreamingCase{"max_segment_1000", {300, 1000, 0.6}},
                                         StreamingCase{"longest_durations", {LONGEST_MS, LONGEST_MS, 0.6}},
                                         StreamingCase{"every_frame_speech", {800, 1000, -1e9}},
                                         StreamingCase{"no_frame_speech", {800, 60000, 1e9}}),
                         [](const testing::TestParamInfo<StreamingCase>& info) {
                             return info.param.name;
                         });

TEST(FSMNVADSegmenter, SegmentStartingOnFinalFrameStaysOpen) {
    FSMNVADSegmenter segmenter({});
    const SpeechFrames frames = speech_frames({{80, false}, {15, true}});
    for (size_t frame = 0; frame < frames.size(); ++frame) {
        push_frame(segmenter, frames[frame], frame + 1 == frames.size());
    }
    EXPECT_EQ(segmenter.segments(), (Segments{{54 * 160, 95 * 160}}));
    EXPECT_TRUE(segmenter.is_last_segment_open());
}

TEST(FSMNVADSegmenter, DiscardKeepsLastSegment) {
    FSMNVADSegmenter segmenter({});
    const SpeechFrames frames = speech_frames({{40, false}, {50, true}, {100, false}, {50, true}, {100, false}});
    for (size_t frame = 0; frame < frames.size(); ++frame) {
        push_frame(segmenter, frames[frame], false);
    }
    const Segments segments = segmenter.segments();
    ASSERT_EQ(segments.size(), 2u);
    EXPECT_FALSE(segmenter.is_last_segment_open());
    EXPECT_THROW(segmenter.discard_closed_segments(2), ov::Exception);
    segmenter.discard_closed_segments(1);
    EXPECT_EQ(segmenter.segments(), (Segments{segments.back()}));
}

TEST(VADStreamingSession, MatchesOfflineSegmentsAndAudio) {
    VAD vad(energy_vad_dir(), "CPU");
    const std::vector<float> audio = speech_recording();
    for (const ov::AnyMap& properties : {ov::AnyMap{},
                                         ov::AnyMap{ov::genai::max_single_segment_time_ms(1000)},
                                         ov::AnyMap{ov::genai::max_end_silence_time_ms(0)}}) {
        const Segments offline = offline_segments(vad, audio, properties);
        ASSERT_FALSE(offline.empty());
        for (const std::vector<size_t>& blocks :
             std::vector<std::vector<size_t>>{{audio.size()}, {160}, {1601, 7, 0, 16000, 333, 2}}) {
            SCOPED_TRACE("blocks starting with " + std::to_string(blocks.front()));
            VADStreamingSession session(vad, properties);
            const StreamedSpeech streamed = stream_speech(session, audio, blocks);
            EXPECT_EQ(streamed.segments, offline);
            EXPECT_TRUE(streamed.emitted_before_end);
        }
    }
}

TEST(VADStreamingSession, MatchesOfflineAcrossProcessingBlocks) {
    VAD vad(energy_vad_dir(), "CPU");
    const std::vector<float> recording = speech_recording();
    std::vector<float> audio;
    for (size_t copy = 0; copy < 4; ++copy) {
        audio.insert(audio.end(), recording.begin(), recording.end());
    }
    const Segments offline = offline_segments(vad, audio, {});
    ASSERT_FALSE(offline.empty());
    VADStreamingSession session(vad);
    const StreamedSpeech streamed = stream_speech(session, audio, {audio.size()});
    EXPECT_EQ(streamed.segments, offline);
}

TEST(VADStreamingSession, ReturnsSpeechBeforeItEnds) {
    VAD vad(energy_vad_dir(), "CPU");
    const size_t speech_end = 8000 + 48000;
    const std::vector<float> audio = noise_runs({{8000, 0.0f}, {48000, QUIET}, {16000, 0.0f}});
    VADStreamingSession session(vad);
    const StreamedSpeech streamed = stream_speech(session, audio, {1600});
    ASSERT_EQ(streamed.segments, offline_segments(vad, audio, {}));
    ASSERT_EQ(streamed.segments.size(), 1u);
    ASSERT_GE(streamed.pieces.size(), 2u);

    const VADStreamingResult& first = streamed.pieces.front();
    EXPECT_TRUE(first.is_speech_start);
    EXPECT_FALSE(first.is_speech_end);
    EXPECT_FALSE(first.samples.empty());
    EXPECT_LE(streamed.pushed_before_piece.front(), speech_end);

    EXPECT_TRUE(streamed.pieces.back().is_speech_end);
    EXPECT_GT(streamed.pushed_before_piece.back(), speech_end);

    std::vector<float> joined;
    for (const VADStreamingResult& piece : streamed.pieces) {
        joined.insert(joined.end(), piece.samples.begin(), piece.samples.end());
    }
    const SpeechSegment& speech = streamed.segments.front();
    EXPECT_EQ(joined, std::vector<float>(audio.begin() + speech.start_sample, audio.begin() + speech.end_sample));
}

TEST(VADStreamingSession, ShortRecordingsOnlyTerminate) {
    VAD vad(energy_vad_dir(), "CPU");
    for (const size_t length : {0, 1, 399, 400, 719}) {
        VADStreamingSession session(vad);
        const StreamedSpeech streamed = stream_speech(session, noise_runs({{length, QUIET}}), {length + 1});
        EXPECT_TRUE(streamed.pieces.empty()) << "length " << length;
        EXPECT_THROW(session.push({0.0f}), ov::Exception);
        EXPECT_THROW(session.end(), ov::Exception);
    }
}

TEST(VADStreamingSession, ClosesSegmentFoundAtRecordingEnd) {
    VAD vad(energy_vad_dir(), "CPU");
    bool found = false;
    for (size_t speech = 1600; speech <= 4800; speech += 160) {
        const std::vector<float> audio = noise_runs({{16000, 0.0f}, {speech, QUIET}});
        VADStreamingSession session(vad);
        const StreamedSpeech streamed = stream_speech(session, audio, {1600});
        EXPECT_EQ(streamed.segments, offline_segments(vad, audio, {})) << "speech samples " << speech;
        found = found || (streamed.pieces.size() == 1 && streamed.pieces[0].is_speech_start &&
                          streamed.pieces[0].is_speech_end &&
                          streamed.segments[0].end_sample == FSMNVADFeatureExtractor::frame_count(audio.size()) * 160);
    }
    EXPECT_TRUE(found);
}

TEST(VADStreamingSession, OutlivesVadAndMoves) {
    auto vad = std::make_unique<VAD>(energy_vad_dir(), "CPU");
    const std::vector<float> audio = speech_recording();
    const Segments offline = offline_segments(*vad, audio, {});
    VADStreamingSession session(*vad);
    vad.reset();
    VADStreamingSession moved(std::move(session));
    EXPECT_THROW(session.push({}), ov::Exception);
    EXPECT_EQ(stream_speech(moved, audio, {1600}).segments, offline);
}

TEST(VADStreamingSession, ConcurrentSessionsAreIndependent) {
    VAD vad(energy_vad_dir(), "CPU");
    const std::vector<std::vector<float>> audios{speech_recording(),
                                                 noise_runs({{4000, 0.0f}, {40000, QUIET}, {20000, 0.0f}})};
    std::vector<Segments> expected;
    for (const std::vector<float>& audio : audios) {
        expected.push_back(offline_segments(vad, audio, {}));
    }
    std::vector<std::vector<Segments>> streamed(audios.size());
    std::vector<std::thread> threads;
    for (size_t index = 0; index < audios.size(); ++index) {
        threads.emplace_back([&, index] {
            for (size_t repeat = 0; repeat < 3; ++repeat) {
                VADStreamingSession session(vad);
                streamed[index].push_back(stream_speech(session, audios[index], {480}).segments);
            }
        });
    }
    for (std::thread& thread : threads) {
        thread.join();
    }
    for (size_t index = 0; index < audios.size(); ++index) {
        EXPECT_EQ(streamed[index], std::vector<Segments>(3, expected[index])) << "audio " << index;
    }
}

TEST(VADStreamingSession, RejectsInvalidAudioWithoutFailing) {
    VAD vad(energy_vad_dir(), "CPU");
    const std::vector<float> audio = speech_recording();
    VADStreamingSession session(vad);
    EXPECT_THROW(session.push({0.0f, std::numeric_limits<float>::quiet_NaN()}), ov::Exception);
    EXPECT_THROW(session.push({std::numeric_limits<float>::infinity()}), ov::Exception);
    EXPECT_EQ(stream_speech(session, audio, {1600}).segments, offline_segments(vad, audio, {}));
}

TEST(VADStreamingSession, ProcessingErrorFailsPermanently) {
    VAD vad(write_energy_vad("energy_vad_invalid_when_loud", true), "CPU");
    const std::vector<float> audio =
        noise_runs({{8000, 0.0f}, {24000, QUIET}, {24000, 0.0f}, {16000, LOUD}, {8000, 0.0f}});
    VADStreamingSession session(vad);
    std::vector<VADStreamingResult> returned;
    bool failed = false;
    for (size_t pushed = 0; pushed < audio.size() && !failed; pushed += 1600) {
        session.push(std::vector<float>(audio.begin() + pushed, audio.begin() + pushed + 1600));
        try {
            while (std::optional<VADStreamingResult> result = session.read()) {
                returned.push_back(std::move(*result));
            }
        } catch (const ov::Exception&) {
            failed = true;
        }
    }
    ASSERT_TRUE(failed);
    ASSERT_FALSE(returned.empty());
    EXPECT_THROW(session.push({0.0f}), ov::Exception);
    EXPECT_THROW(session.end(), ov::Exception);
    EXPECT_THROW(session.read(), ov::Exception);
    for (const VADStreamingResult& result : returned) {
        const size_t begin = to_sample(result.timestamp.start_ts);
        EXPECT_EQ(result.samples,
                  std::vector<float>(audio.begin() + begin, audio.begin() + begin + result.samples.size()));
    }
}

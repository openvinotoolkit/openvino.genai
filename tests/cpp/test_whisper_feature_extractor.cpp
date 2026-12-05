// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include "whisper/feature_extractor.hpp"

namespace {

using ov::genai::WhisperFeatureExtractor;
using ov::genai::WhisperFeatures;

constexpr float kPi = 3.14159265358979323846f;
constexpr size_t kWhisperBins = 80;
constexpr size_t kQwen3OmniBins = 128;
constexpr size_t kSamplingRate = 16000;
constexpr size_t kNFft = 400;
constexpr size_t kHopLength = 160;
constexpr size_t kWhisperNSamples = kSamplingRate * 30;  // 480000

std::vector<float> make_sine_wave(size_t num_samples, float freq_hz, float sample_rate) {
    std::vector<float> out(num_samples);
    const float two_pi = 2.0f * kPi;
    for (size_t i = 0; i < num_samples; ++i) {
        const float t = static_cast<float>(i) / sample_rate;
        const float envelope = 1.0f - static_cast<float>(i) / static_cast<float>(num_samples);
        out[i] = envelope * std::sin(two_pi * freq_hz * t);
    }
    return out;
}

// Frame count formula. Matches WhisperFeatureExtractor semantics:
//   padded_size = max(raw_size, n_samples) + 2 * (n_fft / 2)
//   n_frames    = (padded_size - n_fft) / hop
constexpr size_t expected_n_frames(size_t raw_size, size_t n_samples, size_t n_fft, size_t hop) {
    const size_t effective = raw_size > n_samples ? raw_size : n_samples;
    const size_t padded = effective + 2 * (n_fft / 2);
    return (padded - n_fft) / hop;
}

// Build a Whisper-style extractor that pre-pads to 30 s by overriding n_samples
// on top of the explicit-numeric ctor (which defaults to n_samples = 0).
WhisperFeatureExtractor make_whisper_extractor(size_t feature_size = kWhisperBins) {
    WhisperFeatureExtractor ex(feature_size, kSamplingRate, kNFft, kHopLength);
    ex.n_samples = kWhisperNSamples;
    return ex;
}

}  // namespace

TEST(WhisperFeatureExtractor, ConstructsWithWhisperDefaults) {
    WhisperFeatureExtractor ex(kWhisperBins, kSamplingRate, kNFft, kHopLength);
    EXPECT_EQ(ex.feature_size, kWhisperBins);
    EXPECT_EQ(ex.sampling_rate, kSamplingRate);
    EXPECT_EQ(ex.n_fft, kNFft);
    EXPECT_EQ(ex.hop_length, kHopLength);
    // Explicit-numeric ctor disables pre-padding (matches the Qwen3-Omni configuration
    // where preprocessor_config.json declares WhisperFeatureExtractor without fixing
    // chunk_length).
    EXPECT_EQ(ex.n_samples, 0u);
}

TEST(WhisperFeatureExtractor, ConstructsWithQwen3OmniDefaults) {
    WhisperFeatureExtractor ex(kQwen3OmniBins, kSamplingRate, kNFft, kHopLength);
    EXPECT_EQ(ex.feature_size, kQwen3OmniBins);
    EXPECT_EQ(ex.sampling_rate, kSamplingRate);
    EXPECT_EQ(ex.n_fft, kNFft);
    EXPECT_EQ(ex.hop_length, kHopLength);
}

TEST(WhisperFeatureExtractor, ExtractProducesExpectedShape_ShortAudio) {
    // 1s of 440 Hz sine: 16000 samples. Qwen3-style (n_samples = 0): no pre-pad.
    const size_t raw_size = 16000;
    const auto raw = make_sine_wave(raw_size, 440.0f, 16000.0f);
    WhisperFeatureExtractor ex(kWhisperBins, kSamplingRate, kNFft, kHopLength);
    const auto features = ex.extract(raw);
    EXPECT_EQ(features.feature_size, kWhisperBins);
    EXPECT_EQ(features.n_frames, expected_n_frames(raw_size, 0, kNFft, kHopLength));
    EXPECT_EQ(features.data.size(), kWhisperBins * features.n_frames);
}

TEST(WhisperFeatureExtractor, ExtractAssertsOnEmptyInput) {
    WhisperFeatureExtractor ex(kWhisperBins, kSamplingRate, kNFft, kHopLength);
    EXPECT_ANY_THROW({ (void)ex.extract({}); });
}

TEST(WhisperFeatureExtractor, ExtractWithWhisperPrepadAssertsOnEmptyInput) {
    auto ex = make_whisper_extractor();
    EXPECT_ANY_THROW({ (void)ex.extract({}); });
}

TEST(WhisperFeatureExtractor, ExtractAssertsOnAudioShorterThanReflectPad) {
    // n_fft=400 -> reflect_pad_size = 200. Audio of 100 samples is too short
    // for reflect padding; extract() (n_samples=0) must assert to avoid UB.
    const auto raw = make_sine_wave(100, 440.0f, 16000.0f);
    WhisperFeatureExtractor ex(kWhisperBins, kSamplingRate, kNFft, kHopLength);
    EXPECT_ANY_THROW({ (void)ex.extract(raw); });
}

TEST(WhisperFeatureExtractor, ExtractAppliesPrepadForShortAudio) {
    // 0.5s of audio; Whisper-style n_samples forces up to 30s worth of frames.
    const size_t raw_size = 8000;
    const auto raw = make_sine_wave(raw_size, 440.0f, 16000.0f);
    auto ex = make_whisper_extractor();
    const auto features = ex.extract(raw);
    EXPECT_EQ(features.n_frames, expected_n_frames(raw_size, kWhisperNSamples, kNFft, kHopLength));
    EXPECT_EQ(features.n_active_frames, raw_size / kHopLength);  // 50
    EXPECT_EQ(features.data.size(), kWhisperBins * features.n_frames);
}

TEST(WhisperFeatureExtractor, ExtractWithAudioExactlyNSamples) {
    // Boundary: raw_size == n_samples exactly. Neither zero-pads nor truncates.
    auto ex = make_whisper_extractor();
    const auto raw = make_sine_wave(kWhisperNSamples, 440.0f, 16000.0f);
    const auto features = ex.extract(raw);
    EXPECT_EQ(features.n_frames, expected_n_frames(kWhisperNSamples, kWhisperNSamples, kNFft, kHopLength));
    EXPECT_EQ(features.n_active_frames, kWhisperNSamples / kHopLength);
    EXPECT_EQ(features.n_frames, features.n_active_frames);  // aligned lengths: should match exactly
    EXPECT_EQ(features.data.size(), kWhisperBins * features.n_frames);
}

TEST(WhisperFeatureExtractor, ExtractWithLongAudio) {
    // 40s of audio > n_samples=30s. n_samples is ignored by max() in pad_with_reflect.
    const size_t raw_size = 640000;
    const auto raw = make_sine_wave(raw_size, 440.0f, 16000.0f);
    auto ex = make_whisper_extractor();
    const auto features = ex.extract(raw);
    EXPECT_EQ(features.n_frames, expected_n_frames(raw_size, kWhisperNSamples, kNFft, kHopLength));
    EXPECT_EQ(features.n_active_frames, raw_size / kHopLength);  // 4000
    EXPECT_EQ(features.data.size(), kWhisperBins * features.n_frames);
}

TEST(WhisperFeatureExtractor, ExtractMatchesAcrossExtractorsWithSameConfig) {
    // Two extractors with identical config must produce identical output for the
    // same input — guards constructor determinism (sin/cos/mel tables are rebuilt
    // from scratch and must agree bit-for-bit).
    const auto raw = make_sine_wave(32000, 220.0f, 16000.0f);
    WhisperFeatureExtractor ex_a(kWhisperBins, kSamplingRate, kNFft, kHopLength);
    WhisperFeatureExtractor ex_b(kWhisperBins, kSamplingRate, kNFft, kHopLength);
    const auto fa = ex_a.extract(raw);
    const auto fb = ex_b.extract(raw);
    EXPECT_EQ(fa.n_frames, fb.n_frames);
    ASSERT_EQ(fa.data.size(), fb.data.size());
    for (size_t i = 0; i < fa.data.size(); ++i) {
        EXPECT_FLOAT_EQ(fa.data[i], fb.data[i]) << "mismatch at index " << i;
    }
}

TEST(WhisperFeatureExtractor, ExtractIsDeterministic) {
    // Internal parallelism partitions frames across threads, but each frame's
    // reduction order is thread-local and deterministic, so repeated calls
    // must produce bit-identical output.
    const auto raw = make_sine_wave(16000, 440.0f, 16000.0f);
    WhisperFeatureExtractor ex(kWhisperBins, kSamplingRate, kNFft, kHopLength);
    const auto f1 = ex.extract(raw);
    const auto f2 = ex.extract(raw);
    EXPECT_EQ(f1.n_frames, f2.n_frames);
    ASSERT_EQ(f1.data.size(), f2.data.size());
    for (size_t i = 0; i < f1.data.size(); ++i) {
        EXPECT_FLOAT_EQ(f1.data[i], f2.data[i]);
    }
}

TEST(WhisperFeatureExtractor, ExtractNormalizationRange) {
    // Whisper normalization: clamp values below (max - 8), then apply (x + 4) / 4.
    // After normalization, all values must lie in [(max - 4) / 4, (max + 4) / 4]
    // — a tight algebraic bound, not a sanity range.
    const auto raw = make_sine_wave(16000, 440.0f, 16000.0f);
    auto ex = make_whisper_extractor();
    const auto features = ex.extract(raw);
    ASSERT_FALSE(features.data.empty());

    const float out_max = *std::max_element(features.data.begin(), features.data.end());
    const float out_min = *std::min_element(features.data.begin(), features.data.end());
    // After the (x + 4) / 4 step, the max of the output equals (orig_max + 4) / 4,
    // and the min equals (orig_max - 4) / 4. So out_max - out_min must equal 2.0
    // exactly (for unclamped distributions) or be strictly less than 2.0 if the
    // actual range was narrower than 8 before clamping.
    EXPECT_LE(out_max - out_min, 2.0f + 1e-5f);
    // orig_max = 4 * out_max - 4 (inverse of (x + 4) / 4).
    const float orig_max = 4.0f * out_max - 4.0f;
    const float expected_min = (orig_max - 4.0f) / 4.0f;
    const float expected_max = (orig_max + 4.0f) / 4.0f;
    EXPECT_GE(out_min, expected_min - 1e-5f);
    EXPECT_LE(out_max, expected_max + 1e-5f);
}

TEST(WhisperFeatureExtractor, ShapeDependsOnFeatureSize) {
    const auto raw = make_sine_wave(16000, 440.0f, 16000.0f);
    WhisperFeatureExtractor wh(kWhisperBins, kSamplingRate, kNFft, kHopLength);
    WhisperFeatureExtractor qw(kQwen3OmniBins, kSamplingRate, kNFft, kHopLength);
    const auto fw = wh.extract(raw);
    const auto fq = qw.extract(raw);
    EXPECT_EQ(fw.n_frames, fq.n_frames);  // n_frames depends only on n_fft/hop, not bins
    EXPECT_EQ(fw.data.size(), kWhisperBins * fw.n_frames);
    EXPECT_EQ(fq.data.size(), kQwen3OmniBins * fq.n_frames);
}

TEST(WhisperFeatureExtractor, ExtractPreservesRightReflectPadOnLastFrame) {
    // A constant non-zero signal reflect-pads to the same constant everywhere, so every
    // STFT frame — including the final frame when N % hop_length < (n_fft / 2 - hop_length)
    // (i.e. N % 160 < 40) — must match interior frames.
    WhisperFeatureExtractor ex(kQwen3OmniBins, kSamplingRate, kNFft, kHopLength);
    for (size_t raw_size : {size_t{16000}, size_t{16020}, size_t{16030}, size_t{16039}, size_t{16040}}) {
        const std::vector<float> raw(raw_size, 1.0f);
        const auto features = ex.extract(raw, /*pad_to_max_duration=*/false);
        ASSERT_GT(features.n_frames, 2u);
        size_t worst_bin = 0;
        float worst_diff = -1.0f;
        float worst_last = 0.0f;
        float worst_interior = 0.0f;
        for (size_t bin = 0; bin < features.feature_size; ++bin) {
            const float interior = features.data[bin * features.n_frames + 1];
            const float last = features.data[bin * features.n_frames + (features.n_frames - 1)];
            const float diff = std::abs(last - interior);
            if (diff > worst_diff) {
                worst_diff = diff;
                worst_bin = bin;
                worst_last = last;
                worst_interior = interior;
            }
        }
        EXPECT_FLOAT_EQ(worst_last, worst_interior) << "raw_size=" << raw_size << " bin=" << worst_bin;
    }
}

TEST(WhisperFeatureExtractor, ExtractNearMaxDurationPreservesRightReflectPad) {
    // When raw_speech.size() is within reflect_pad_size of n_samples (or equals n_samples),
    // the right reflect pad contains non-zero reflected samples that contribute to the final frame.
    constexpr size_t kSmallNSamples = 3200;  // 20 frames; fast boundary check
    constexpr size_t kTrailingZeros = 20;
    WhisperFeatureExtractor ex(kWhisperBins, kSamplingRate, kNFft, kHopLength);
    ex.n_samples = kSmallNSamples;

    const std::vector<float> near_edge(kSmallNSamples - kTrailingZeros, 1.0f);
    const auto f_padded = ex.extract(near_edge, /*pad_to_max_duration=*/true);
    ASSERT_EQ(f_padded.n_frames, kSmallNSamples / kHopLength);

    // Independent reference: embed the exact padded window of near_edge's final frame
    // (340 ones, 20 zero-pad + 19 reflected zeros = 39 zeros, followed by reflected ones)
    // as an interior frame of a longer signal so it is immune to right-edge truncation.
    std::vector<float> extended_ref(kSmallNSamples + kHopLength, 1.0f);
    std::fill(extended_ref.begin() + (kSmallNSamples - kTrailingZeros),
              extended_ref.begin() + (kSmallNSamples + kTrailingZeros - 1),
              0.0f);
    const auto f_ref = ex.extract(extended_ref, /*pad_to_max_duration=*/false);
    ASSERT_GT(f_ref.n_frames, f_padded.n_frames);

    const size_t last_frame = f_padded.n_frames - 1;
    size_t worst_bin = 0;
    float worst_diff = -1.0f;
    float worst_actual = 0.0f;
    float worst_expected = 0.0f;
    for (size_t bin = 0; bin < f_padded.feature_size; ++bin) {
        const float actual = f_padded.data[bin * f_padded.n_frames + last_frame];
        const float expected = f_ref.data[bin * f_ref.n_frames + last_frame];
        const float diff = std::abs(actual - expected);
        if (diff > worst_diff) {
            worst_diff = diff;
            worst_bin = bin;
            worst_actual = actual;
            worst_expected = expected;
        }
    }
    EXPECT_FLOAT_EQ(worst_actual, worst_expected) << "near-edge final frame mismatch at bin=" << worst_bin;

    // Also verify equivalence with explicit zero-padding to n_samples using a single summary check.
    std::vector<float> explicit_zero_padded = near_edge;
    explicit_zero_padded.resize(kSmallNSamples, 0.0f);
    const auto f_explicit = ex.extract(explicit_zero_padded, /*pad_to_max_duration=*/false);
    ASSERT_EQ(f_padded.n_frames, f_explicit.n_frames);
    ASSERT_EQ(f_padded.data.size(), f_explicit.data.size());
    float max_abs_diff = 0.0f;
    for (size_t i = 0; i < f_padded.data.size(); ++i) {
        max_abs_diff = std::max(max_abs_diff, std::abs(f_padded.data[i] - f_explicit.data[i]));
    }
    EXPECT_LE(max_abs_diff, 1e-5f);

    // Short-audio fast path (raw_speech.size() + reflect_pad_size < minimum_length) must still match.
    const std::vector<float> short_audio(kSmallNSamples / 2, 1.0f);
    std::vector<float> explicit_short = short_audio;
    explicit_short.resize(kSmallNSamples, 0.0f);
    const auto f_short_padded = ex.extract(short_audio, /*pad_to_max_duration=*/true);
    const auto f_short_explicit = ex.extract(explicit_short, /*pad_to_max_duration=*/false);
    ASSERT_EQ(f_short_padded.data.size(), f_short_explicit.data.size());
    float short_max_abs_diff = 0.0f;
    for (size_t i = 0; i < f_short_padded.data.size(); ++i) {
        short_max_abs_diff = std::max(short_max_abs_diff, std::abs(f_short_padded.data[i] - f_short_explicit.data[i]));
    }
    EXPECT_LE(short_max_abs_diff, 1e-5f);

    // Exact 30s constant audio must also keep the last frame identical to interior frames.
    auto ex_30s = make_whisper_extractor();
    const std::vector<float> exact_30s(kWhisperNSamples, 1.0f);
    const auto f_exact = ex_30s.extract(exact_30s, /*pad_to_max_duration=*/true);
    size_t exact_worst_bin = 0;
    float exact_worst_diff = -1.0f;
    float exact_worst_last = 0.0f;
    float exact_worst_interior = 0.0f;
    for (size_t bin = 0; bin < f_exact.feature_size; ++bin) {
        const float interior = f_exact.data[bin * f_exact.n_frames + 1];
        const float last = f_exact.data[bin * f_exact.n_frames + (f_exact.n_frames - 1)];
        const float diff = std::abs(last - interior);
        if (diff > exact_worst_diff) {
            exact_worst_diff = diff;
            exact_worst_bin = bin;
            exact_worst_last = last;
            exact_worst_interior = interior;
        }
    }
    EXPECT_FLOAT_EQ(exact_worst_last, exact_worst_interior) << "exact 30s mismatch at bin=" << exact_worst_bin;
}

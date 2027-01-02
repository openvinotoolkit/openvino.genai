// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>
#include <memory>
#include <optional>
#include <ostream>
#include <sstream>
#include <string>
#include <variant>
#include <vector>

#include "openvino/core/any.hpp"
#include "openvino/genai/automatic_speech_recognition/generation_config.hpp"
#include "openvino/genai/automatic_speech_recognition/perf_metrics.hpp"
#include "openvino/genai/automatic_speech_recognition/streaming_session.hpp"
#include "openvino/genai/llm_pipeline.hpp"

namespace ov::genai {

using AudioInputs = std::variant<std::vector<float>, std::vector<std::vector<float>>>;

/// Time-aligned text chunk — used for both segment-level and word-level timestamps.
/// For segments: text is the decoded segment, token_ids are the tokens in that segment.
/// For words: text is the individual word, token_ids are the tokens composing that word.
struct ASRDecodedResultChunk {
    float start_ts;  // start of chunk in seconds
    float end_ts;    // end of chunk in seconds (-1.0f if not predicted by model)
    std::string text;
    std::vector<int64_t> token_ids;
};

struct OPENVINO_GENAI_EXPORTS ASRDecodedResults {
    std::vector<std::string> texts;
    std::vector<float> scores;
    /**
     * @brief Language associated with each transcription.
     *
     * Each entry contains the detected language when the model supports language identification, or the requested
     * language when generation forces one. An entry is empty when no language was requested and the model does not
     * support language identification, as with Fun-ASR.
     */
    std::vector<std::string> languages;
    ASRPerfMetrics perf_metrics;

    std::optional<std::vector<std::vector<ASRDecodedResultChunk>>> chunks = std::nullopt;
    std::optional<std::vector<std::vector<ASRDecodedResultChunk>>> words = std::nullopt;

    /**
     * @brief Optional model-specific metadata for each transcription.
     *
     * Models that do not provide metadata leave this unset.
     * When present, `metadata[i]` corresponds to `texts[i]`.
     * Each map contains model-defined key/value metadata and may be empty.
     */
    std::optional<std::vector<ov::AnyMap>> metadata = std::nullopt;

    operator std::string() const {
        std::stringstream ss;
        ss << *this;
        return ss.str();
    };

    operator std::vector<std::string>() const {
        return texts;
    };

    friend std::ostream& operator<<(std::ostream& os, const ASRDecodedResults& dr) {
        OPENVINO_ASSERT(dr.scores.size() == dr.texts.size(), "The number of scores and texts doesn't match.");
        if (dr.texts.empty()) {
            return os;
        }
        if (dr.texts.size() == 1) {
            os << dr.texts[0];
            return os;
        }
        for (size_t i = 0; i < dr.texts.size() - 1; ++i) {
            os << std::to_string(dr.scores[i]) << ": " << dr.texts[i] << '\n';
        }
        return os << std::to_string(dr.scores.back()) << ": " << dr.texts.back();
    }
};

class ASRPipelineImplBase;
class ASRForcedAligner;

class OPENVINO_GENAI_EXPORTS ASRPipeline {
    std::shared_ptr<ASRPipelineImplBase> m_impl;
    friend class ASRStreamingSession;

public:
    ASRPipeline(const std::filesystem::path& models_path, const std::string& device, const ov::AnyMap& properties = {});

    template <typename... Properties,
              typename std::enable_if<ov::util::StringAny<Properties...>::value, bool>::type = true>
    ASRPipeline(const std::filesystem::path& models_path, const std::string& device, Properties&&... properties)
        : ASRPipeline(models_path, device, ov::AnyMap{std::forward<Properties>(properties)...}) {}

    ~ASRPipeline();

    ASRPipeline(const ASRPipeline&) = delete;
    ASRPipeline& operator=(const ASRPipeline&) = delete;

    /**
     * @brief Transcribes a single audio input or a batch of audio inputs.
     *
     * Batch results are returned in input order. The generation configuration
     * applies to all inputs. Models without batching support accept at most
     * one audio input per call, either directly or as a batch of one.
     * Batches must be non-empty. Streaming is not supported for batches
     * larger than one.
     */
    ASRDecodedResults generate(const AudioInputs& audio_inputs,
                               const std::optional<ASRGenerationConfig>& generation_config = std::nullopt,
                               StreamerVariant streamer = std::monostate());

    template <typename... Properties>
    ov::util::EnableIfAllStringAny<ASRDecodedResults, Properties...> generate(const AudioInputs& audio_inputs,
                                                                              Properties&&... properties) {
        return generate(audio_inputs, AnyMap{std::forward<Properties>(properties)...});
    }

    ASRDecodedResults generate(const AudioInputs& audio_inputs, const ov::AnyMap& config_map);

    Tokenizer get_tokenizer();
    ASRGenerationConfig get_generation_config() const;
    void set_generation_config(const ASRGenerationConfig& config);
};

/**
 * @brief Pre-constructed forced aligner used for word-level timestamps.
 *
 * Constructor-only property carrying an already-built ASRForcedAligner instance, used when word-level
 * timestamps are requested. Currently supported only for Qwen3-ASR.
 */
static constexpr ov::Property<std::shared_ptr<ASRForcedAligner>> forced_aligner{"forced_aligner"};

/**
 * @brief Maximum length in seconds of an audio chunk processed by one model inference.
 *
 * Constructor-only property. Longer audio is split into chunks of at most this length, and the results are merged.
 * Supported only for SenseVoiceSmall. If not set, CPU and GPU do not split audio and NPU uses 30 seconds.
 */
static constexpr ov::Property<size_t> chunk_length_s{"chunk_length_s"};

/**
 * @brief Whether the NPU model masks the padding of the audio.
 *
 * Constructor-only property, `true` by default. Supported only for SenseVoiceSmall on NPU.
 * NPU runs a fixed input size, so shorter audio is padded and the padding is masked.
 * Set to `false` to skip masking the padding. This lowers latency (for example, with a 5 s chunk the NPU inference
 * latency is about 17% lower and the first token latency about 11% lower), but audio much shorter than
 * `chunk_length_s` can be transcribed less accurately.
 *
 * Example, for speech segments of about 5 s:
 * @code
 * ov::genai::ASRPipeline pipe(models_path, "NPU", ov::genai::chunk_length_s(5), ov::genai::mask_padding(false));
 * @endcode
 */
static constexpr ov::Property<bool> mask_padding{"mask_padding"};

}  // namespace ov::genai

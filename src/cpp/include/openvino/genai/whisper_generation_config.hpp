// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>
#include <optional>

#include "generation_config.hpp"
// include properties from asr config
#include "openvino/genai/automatic_speech_recognition/generation_config.hpp"
#include "openvino/genai/tokenizer.hpp"
#include "openvino/runtime/compiled_model.hpp"

namespace ov {
namespace genai {

/**
 * @brief Structure to keep whisper generation config parameters.
 */
class OPENVINO_GENAI_EXPORTS WhisperGenerationConfig : public GenerationConfig {
public:
    WhisperGenerationConfig();
    explicit WhisperGenerationConfig(const std::filesystem::path& json_path);

    // Corresponds to the ”<|startoftranscript|>” token.
    int64_t decoder_start_token_id = 50258;

    // Padding token id.
    int64_t pad_token_id = 50257;

    // Translate token id.
    int64_t translate_token_id = 50358;

    // Transcribe token id.
    int64_t transcribe_token_id = 50359;

    // Corresponds to the ”<|startofprev|>” token.
    int64_t prev_sot_token_id = 50361;

    // No timestamps token id.
    int64_t no_timestamps_token_id = 50363;

    size_t max_initial_timestamp_index = 50;

    bool is_multilingual = true;

    // Language to use for generation. In the form of `en`, `<|en|>`.
    // You can find all the possible language tokens in the generation_config.json lang_to_id dictionary.
    // Can be set for multilingual models only.
    std::optional<std::string> language = std::nullopt;

    // Language token to token_id map. Initialized from the generation_config.json lang_to_id dictionary.
    std::map<std::string, int64_t> lang_to_id;

    // Task to use for generation, either “translate” or “transcribe”.
    // Can be set for multilingual models only.
    std::optional<std::string> task = std::nullopt;

    // If `true` the pipeline will return timestamps along the text for *segments* of words in the text.
    // For instance, if you get
    // WhisperDecodedResultChunk
    //      start_ts = 0.5
    //      end_ts = 1.5
    //      text = " Hi there!"
    // then it means the model predicts that the segment "Hi there!" was spoken after `0.5` and before `1.5` seconds.
    // Note that a segment of text refers to a sequence of one or more words, rather than individual words.
    bool return_timestamps = false;

    // If `true` the pipeline will return word-level timestamps.
    // When enabled ov::genai::word_timestamps(true) property should be passed to WhisperPipeline constructor:
    // WhisperPipeline("model_path", "CPU", ov::genai::word_timestamps(true));
    bool word_timestamps = false;

    // If `true`, reports the average token log-probability for each processing window.
    bool return_avg_logprob = false;

    // If true, report Whisper's no-speech probability for each processing window.
    bool return_no_speech_prob = false;

    /**
     * @brief Encoder attention alignment heads used for word-level timestamps prediction.
     * Each pair represents (layer_index, head_index).
     */
    std::vector<std::pair<size_t, size_t>> alignment_heads;

    /*
     * Initial prompt tokens passed as a previous transcription (after `<|startofprev|>` token) to the first processing
     * window. Can be used to steer the model to use particular spellings or styles.
     * For models with 448 decoder positions, `initial_prompt` and `hotwords` share a budget of 223 tokens. When their
     * combined length exceeds it, tokens are removed from the beginning of `initial_prompt` first.
     *
     * Example:
     *  auto result = pipeline.generate(raw_speech);
     *  //  He has gone and gone for good answered Paul Icrom who...
     *
     *  auto result = pipeline.generate(raw_speech, ov::genai::initial_prompt("Polychrome"));
     *  //  He has gone and gone for good answered Polychrome who...
     */
    std::optional<std::string> initial_prompt = std::nullopt;

    /*
     * Hotwords tokens passed as a previous transcription (after `<|startofprev|>` token) to the all processing windows.
     * Can be used to steer the model to use particular spellings or styles.
     * For models with 448 decoder positions, `initial_prompt` and `hotwords` share a budget of 223 tokens. If
     * `hotwords` alone exceeds it, `initial_prompt` is omitted and only the last 223 tokens of `hotwords` are used.
     *
     * Example:
     *  auto result = pipeline.generate(raw_speech);
     *  //  He has gone and gone for good answered Paul Icrom who...
     *
     *  auto result = pipeline.generate(raw_speech, ov::genai::hotwords("Polychrome"));
     *  //  He has gone and gone for good answered Polychrome who...
     */
    std::optional<std::string> hotwords = std::nullopt;

    // A list containing tokens that will be suppressed at the beginning of the sampling process.
    std::vector<int64_t> begin_suppress_tokens;

    // A list containing the non-speech tokens that will be suppressed during generation.
    std::vector<int64_t> suppress_tokens;

    void update_generation_config(const ov::AnyMap& config_map = {}) override;

    template <typename... Properties>
    util::EnableIfAllStringAny<void, Properties...> update_generation_config(Properties&&... properties) {
        return update_generation_config(AnyMap{std::forward<Properties>(properties)...});
    }

    /// @brief checks that are no conflicting parameters.
    /// @throws Exception if config is invalid.
    void validate() const override;
};

}  // namespace genai
}  // namespace ov

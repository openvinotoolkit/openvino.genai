// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "pipeline.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "automatic_speech_recognition/models/sensevoice/npu/static_model.hpp"
#include "automatic_speech_recognition/models/sensevoice/windowing.hpp"
#include "openvino/core/except.hpp"
#include "openvino/genai/automatic_speech_recognition/pipeline.hpp"
#include "openvino/genai/tokenizer.hpp"
#include "utils.hpp"

namespace {

int64_t resolve_language_id(const std::map<std::string, int64_t>& lid_dict,
                            const std::optional<std::string>& language) {
    const std::string key = language.value_or("auto");
    const auto it = lid_dict.find(key);
    OPENVINO_ASSERT(it != lid_dict.end(), "SenseVoiceSmall does not support language '", key, "'");
    return it->second;
}

// Zero-pads `features` to at least `min_frames`; `speech_lengths` keeps real lengths.
ov::Tensor stack_padded_features(const std::vector<ov::Tensor>& features,
                                 size_t min_frames,
                                 ov::Tensor& speech_lengths) {
    const size_t count = features.size();
    int64_t* lengths = speech_lengths.data<int64_t>();
    size_t max_frames = min_frames;
    for (size_t b = 0; b < count; ++b) {
        const size_t frames = features[b].get_shape()[1];
        lengths[b] = static_cast<int64_t>(frames);
        max_frames = std::max(max_frames, frames);
    }
    if (count == 1 && max_frames == features[0].get_shape()[1]) {
        return features[0];
    }

    const size_t feature_size = features[0].get_shape()[2];
    ov::Tensor batch(ov::element::f32, ov::Shape{count, max_frames, feature_size});
    float* data = batch.data<float>();
    std::fill_n(data, batch.get_size(), 0.0f);
    for (size_t b = 0; b < count; ++b) {
        const ov::Tensor& item = features[b];
        std::copy_n(item.data<const float>(), item.get_size(), data + b * max_frames * feature_size);
    }
    return batch;
}

// Number of valid frames of a batch item of a model with a length input.
size_t encoder_output_length(const ov::Tensor& encoder_out_lens, size_t batch_size, size_t batch_index) {
    OPENVINO_ASSERT(encoder_out_lens.get_element_type() == ov::element::i32,
                    "SenseVoiceSmall expects 'encoder_out_lens' of type i32, but got ",
                    encoder_out_lens.get_element_type(),
                    ".");
    OPENVINO_ASSERT(encoder_out_lens.get_size() == batch_size && batch_index < batch_size,
                    "SenseVoiceSmall expects 'encoder_out_lens' with one entry per 'logits' batch item, but got ",
                    encoder_out_lens.get_size(),
                    " entries for batch size ",
                    batch_size,
                    ".");
    return static_cast<size_t>(std::max(encoder_out_lens.data<const int32_t>()[batch_index], 0));
}

std::vector<int64_t> ctc_greedy_decode(const ov::Tensor& logits,
                                       size_t valid_frames,
                                       size_t batch_index,
                                       int64_t blank_id) {
    const ov::Shape shape = logits.get_shape();
    const size_t length = shape[1];
    const size_t vocab_size = shape[2];
    const size_t valid = std::min(valid_frames, length);

    const float* data = logits.data<const float>() + batch_index * length * vocab_size;
    std::vector<int64_t> token_ids;
    int64_t previous = -1;
    for (size_t t = 0; t < valid; ++t) {
        const float* frame = data + t * vocab_size;
        const float* best = std::max_element(frame, frame + vocab_size);
        const int64_t id = static_cast<int64_t>(best - frame);
        if (id != previous && id != blank_id) {
            token_ids.push_back(id);
        }
        previous = id;
    }
    return token_ids;
}

struct SenseVoiceRichPrefix {
    size_t rich_token_count = 0;
    std::string language;
    std::optional<std::string> emotion;
    std::optional<std::string> event;
};

std::optional<std::string> parse_rich_tag(const std::string& decoded) {
    const size_t begin = decoded.find_first_not_of(" \t\n\r");
    if (begin == std::string::npos) {
        return std::nullopt;
    }
    const size_t end = decoded.find_last_not_of(" \t\n\r");
    const std::string trimmed = decoded.substr(begin, end - begin + 1);
    if (trimmed.size() < 4 || trimmed.compare(0, 2, "<|") != 0 ||
        trimmed.compare(trimmed.size() - 2, 2, "|>") != 0) {
        return std::nullopt;
    }
    return trimmed.substr(2, trimmed.size() - 4);
}

SenseVoiceRichPrefix parse_rich_prefix(ov::genai::Tokenizer& tokenizer,
                                       const std::vector<int64_t>& token_ids,
                                       const std::map<std::string, int64_t>& lid_dict) {
    SenseVoiceRichPrefix prefix;
    // SenseVoice prefix order: language, emotion, event, textnorm.
    // Textnorm is consumed but not exposed as result metadata.
    std::array<std::optional<std::string>, 4> tags;
    const size_t max_rich = std::min<size_t>(tags.size(), token_ids.size());
    for (size_t i = 0; i < max_rich; ++i) {
        std::optional<std::string> tag = parse_rich_tag(tokenizer.decode(std::vector<int64_t>{token_ids[i]}));
        if (!tag.has_value()) {
            break;
        }
        tags[i] = std::move(tag);
        ++prefix.rich_token_count;
    }
    if (tags[0].has_value()) {
        const std::string& language = *tags[0];
        if (language != "auto" && language != "nospeech" && lid_dict.find(language) != lid_dict.end()) {
            prefix.language = language;
        }
    }
    prefix.emotion = tags[1];
    prefix.event = tags[2];
    return prefix;
}

}  // namespace

namespace ov::genai {

SenseVoiceSmall::SenseVoiceSmall(const std::filesystem::path& models_path,
                                 const std::string& device,
                                 const ov::AnyMap& properties)
    : ASRPipelineImplBase(models_path),
      m_config(models_path / "config.json"),
      m_feature_extractor(models_path / "am.mvn", m_config.dither) {
    ov::AnyMap properties_copy = properties;
    erase_allowed_asr_ctor_properties(properties_copy);

    std::optional<size_t> chunk_seconds;
    if (const auto value = utils::pop_option(properties_copy, chunk_length_s.name())) {
        const int64_t seconds = value->as<int64_t>();
        OPENVINO_ASSERT(seconds >= 1, chunk_length_s.name(), " must be at least 1 second, but got ", seconds, ".");
        chunk_seconds = static_cast<size_t>(seconds);
    }

    if (const auto value = utils::pop_option(properties_copy, mask_padding.name())) {
        m_mask_padding = value->as<bool>();
    }

    ov::Core& core = utils::singleton_core();
    const std::filesystem::path model_path = models_path / "openvino_model.xml";
    // Also matches qualified names such as NPU.0.
    const bool is_npu = device.rfind("NPU", 0) == 0;
    OPENVINO_ASSERT(m_mask_padding || is_npu, mask_padding.name(), " false is only supported on NPU.");
    ov::CompiledModel model =
        is_npu ? compile_sensevoice_for_npu(model_path, device, chunk_seconds, m_mask_padding, properties_copy)
               : core.compile_model(model_path, device, properties_copy);
    const ov::PartialShape input_shape = model.input("input_features").get_partial_shape();
    if (input_shape.is_static()) {
        OPENVINO_ASSERT(input_shape.size() == 3,
                        "SenseVoiceSmall expects input_features of rank 3, but the model has rank ",
                        input_shape.size(),
                        ".");
        OPENVINO_ASSERT(input_shape[0].get_length() == 1,
                        "SenseVoiceSmall does not support a static input shape with batch size greater than 1, but the "
                        "model has batch size ",
                        input_shape[0].get_length(),
                        ".");
        m_max_batch = 1;
        OPENVINO_ASSERT(input_shape[1].get_length() > 0, "SenseVoiceSmall requires a positive frame count.");
        m_padded_frames = input_shape[1].get_length();
        const size_t capacity_seconds =
            FunASRFeatureExtractor::max_samples_for_frames(m_padded_frames) / FunASRFeatureExtractor::sampling_rate;
        OPENVINO_ASSERT(capacity_seconds >= 1, "SenseVoiceSmall requires a static input shape that fits 1 second.");
        m_max_window_samples = capacity_seconds * FunASRFeatureExtractor::sampling_rate;
        if (!m_mask_padding) {
            m_silence_features = m_feature_extractor.extract_silence(m_padded_frames);
        }
    }
    if (chunk_seconds) {
        const size_t chunk_samples = *chunk_seconds * FunASRFeatureExtractor::sampling_rate;
        OPENVINO_ASSERT(chunk_samples <= m_max_window_samples,
                        chunk_length_s.name(),
                        " is ",
                        *chunk_seconds,
                        " seconds, but the model input accepts at most ",
                        m_max_window_samples / FunASRFeatureExtractor::sampling_rate,
                        " seconds.");
        m_max_window_samples = chunk_samples;
    }
    utils::print_compiled_model_properties(model, "sensevoice small model");
    m_request = model.create_infer_request();
}

ASRDecodedResults SenseVoiceSmall::generate(const AudiosView& audios,
                                            const std::optional<ASRGenerationConfig>& generation_config,
                                            const std::shared_ptr<StreamerBase> streamer) {
    const auto start_time = std::chrono::steady_clock::now();

    const ASRGenerationConfig config = resolve_generation_config(generation_config);

    const size_t batch_size = audios.size();
    OPENVINO_ASSERT(!streamer || batch_size == 1,
                    "SenseVoiceSmall supports streamers only for a single audio input, but received ",
                    batch_size,
                    " audio inputs.");

    ASRDecodedResults results;
    results.perf_metrics.load_time = m_load_time_ms;
    results.perf_metrics.raw_metrics.m_inference_durations = {{MicroSeconds(0.0f)}};

    const std::vector<AudioWindow> windows = split_audio_into_windows(audios, m_max_window_samples);

    const int64_t language_id = resolve_language_id(m_config.lid_dict, config.language);
    const std::string textnorm_key = config.use_itn ? "withitn" : "woitn";
    const int64_t textnorm_id = m_config.textnorm_dict.at(textnorm_key);

    float features_microseconds = 0.0f;
    float detokenization_microseconds = 0.0f;
    size_t generated_token_count = 0;
    std::chrono::steady_clock::time_point detokenization_stop_time;
    std::vector<std::vector<SenseVoiceTranscript>> audio_windows(batch_size);

    const size_t window_count = windows.size();
    const size_t group_size = std::min(window_count, streamer ? size_t{1} : m_max_batch);
    bool stopped = false;
    for (size_t group_begin = 0; group_begin < window_count; group_begin += group_size) {
        const size_t count = std::min(group_size, window_count - group_begin);

        // Features are extracted per group, so a stopped streamer skips the work for the remaining windows.
        const auto features_start_time = std::chrono::steady_clock::now();
        std::vector<ov::Tensor> group_features;
        group_features.reserve(count);
        for (size_t b = 0; b < count; ++b) {
            const std::vector<float>& samples = windows[group_begin + b].samples();
            if (m_mask_padding) {
                group_features.push_back(m_feature_extractor.extract(samples));
            } else {
                group_features.push_back(m_feature_extractor.extract_padded(samples, m_silence_features));
            }
        }
        features_microseconds += PerfMetrics::get_microsec(std::chrono::steady_clock::now() - features_start_time);

        ov::Tensor speech_lengths(ov::element::i64, ov::Shape{count});
        const ov::Tensor input_features = stack_padded_features(group_features, m_padded_frames, speech_lengths);
        ov::Tensor language(ov::element::i64, ov::Shape{count});
        std::fill_n(language.data<int64_t>(), count, language_id);
        ov::Tensor textnorm(ov::element::i64, ov::Shape{count});
        std::fill_n(textnorm.data<int64_t>(), count, textnorm_id);

        m_request.set_tensor("input_features", input_features);
        if (m_mask_padding) {
            m_request.set_tensor("speech_lengths", speech_lengths);
        }
        m_request.set_tensor("language", language);
        m_request.set_tensor("textnorm", textnorm);

        const auto infer_start_time = std::chrono::steady_clock::now();
        m_request.infer();
        const auto infer_stop_time = std::chrono::steady_clock::now();
        const auto infer_ms = PerfMetrics::get_microsec(infer_stop_time - infer_start_time);
        results.perf_metrics.raw_metrics.m_inference_durations[0] += MicroSeconds(infer_ms);
        results.perf_metrics.asr_raw_metrics.encode_inference_durations.emplace_back(infer_ms);

        const ov::Tensor logits = m_request.get_tensor("logits");
        const ov::Shape logits_shape = logits.get_shape();
        OPENVINO_ASSERT(logits_shape.size() == 3,
                        "SenseVoiceSmall expects rank-3 [batch, time, vocab] 'logits', but got shape ",
                        logits_shape,
                        ".");
        const ov::Tensor encoder_out_lens = m_request.get_tensor("encoder_out_lens");

        for (size_t b = 0; b < count; ++b) {
            const AudioWindow& window = windows[group_begin + b];
            // Without a mask, `encoder_out_lens` is constant, so the valid frames come from the audio length.
            const size_t valid_frames =
                m_mask_padding
                    ? encoder_output_length(encoder_out_lens, logits_shape[0], b)
                    : FunASRFeatureExtractor::output_frames(window.samples().size()) + sensevoice_prefix_query_tokens;
            const std::vector<int64_t> token_ids = ctc_greedy_decode(logits, valid_frames, b, m_config.blank_id);

            SenseVoiceTranscript transcript;
            const SenseVoiceRichPrefix prefix = parse_rich_prefix(m_tokenizer, token_ids, m_config.lid_dict);
            transcript.language = prefix.language;
            transcript.emotion = prefix.emotion;
            transcript.event = prefix.event;
            transcript.samples = window.samples().size();
            const std::vector<int64_t> transcription_token_ids(token_ids.begin() + prefix.rich_token_count,
                                                               token_ids.end());

            const auto detokenization_start_time = std::chrono::steady_clock::now();
            transcript.text = m_tokenizer.decode(transcription_token_ids);
            detokenization_stop_time = std::chrono::steady_clock::now();
            detokenization_microseconds +=
                PerfMetrics::get_microsec(detokenization_stop_time - detokenization_start_time);
            generated_token_count += token_ids.size();
            audio_windows[window.audio_index].push_back(std::move(transcript));

            if (streamer && streamer->write(transcription_token_ids) != StreamingStatus::RUNNING) {
                stopped = true;
                break;
            }
        }
        if (stopped) {
            break;
        }
    }
    if (streamer) {
        streamer->end();
    }
    results.perf_metrics.asr_raw_metrics.features_extraction_durations.emplace_back(
        MicroSeconds(features_microseconds));

    std::vector<ov::AnyMap> metadata;
    metadata.reserve(batch_size);
    for (const std::vector<SenseVoiceTranscript>& transcripts : audio_windows) {
        SenseVoiceTranscript audio_result = merge_transcripts(transcripts, config.language);
        results.texts.push_back(std::move(audio_result.text));
        results.scores.push_back(0.0f);
        results.languages.push_back(std::move(audio_result.language));

        ov::AnyMap metadata_entry;
        if (audio_result.emotion.has_value()) {
            metadata_entry.emplace("emotion", audio_result.emotion.value());
        }
        if (audio_result.event.has_value()) {
            metadata_entry.emplace("event", audio_result.event.value());
        }
        metadata.push_back(std::move(metadata_entry));
    }
    results.metadata = std::move(metadata);

    results.perf_metrics.raw_metrics.detokenization_durations.emplace_back(MicroSeconds(detokenization_microseconds));
    results.perf_metrics.raw_metrics.m_new_token_times.emplace_back(detokenization_stop_time);
    results.perf_metrics.raw_metrics.m_batch_sizes.emplace_back(generated_token_count);

    const auto stop_time = std::chrono::steady_clock::now();
    results.perf_metrics.raw_metrics.generate_durations.emplace_back(
        MicroSeconds(PerfMetrics::get_microsec(stop_time - start_time)));
    results.perf_metrics.evaluate_statistics(start_time);
    return results;
}

void SenseVoiceSmall::set_generation_config(const ASRGenerationConfig& config) {
    validate_generation_config(config);
    m_generation_config = config;
}

ASRGenerationConfig SenseVoiceSmall::resolve_generation_config(
    const std::optional<ASRGenerationConfig>& generation_config) const {
    ASRGenerationConfig config = generation_config.value_or(m_generation_config);
    validate_generation_config(config);
    return config;
}

void SenseVoiceSmall::validate_generation_config(const ASRGenerationConfig& config) const {
    OPENVINO_ASSERT(config.num_return_sequences == 1,
                    "SenseVoiceSmall supports only 'num_return_sequences' == 1. Provided: ",
                    config.num_return_sequences,
                    ".");
    OPENVINO_ASSERT(config.is_greedy_decoding(),
                    "SenseVoiceSmall uses single-pass CTC greedy decoding and does not support beam search, "
                    "sampling, or tree (EAGLE) decoding. Set num_beams=1, do_sample=false, tree_depth=0.");
    OPENVINO_ASSERT(!config.is_assisting_generation(), "SenseVoiceSmall does not support assisted generation.");
    OPENVINO_ASSERT(!config.return_avg_logprob, "SenseVoiceSmall does not support 'return_avg_logprob'.");
    OPENVINO_ASSERT(!config.return_no_speech_prob, "SenseVoiceSmall does not support 'return_no_speech_prob'.");
}

}  // namespace ov::genai

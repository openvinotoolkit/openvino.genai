// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <memory>
#include <napi.h>

#include <filesystem>
#include <set>

#include "openvino/core/type/element_type.hpp"
#include "openvino/genai/llm_pipeline.hpp"
#include "openvino/genai/automatic_speech_recognition/pipeline.hpp"
#include "openvino/genai/image_generation/generation_config.hpp"
#include "openvino/genai/image_generation/image_generation_perf_metrics.hpp"
#include "openvino/genai/omni/pipeline.hpp"
#include "openvino/genai/rag/embedding_pipeline.hpp"
#include "openvino/genai/rag/text_embedding_pipeline.hpp"
#include "openvino/genai/rag/text_rerank_pipeline.hpp"
#include "openvino/genai/visual_language/pipeline.hpp"
#include "openvino/genai/speech_generation/speech_generation_config.hpp"
#include "openvino/genai/speech_generation/speech_generation_perf_metrics.hpp"
#include "openvino/genai/speech_generation/text2speech_pipeline.hpp"
#include "openvino/genai/video_generation/generation_config.hpp"
#include "openvino/genai/video_generation/text2video_pipeline.hpp"
#include "openvino/genai/whisper_pipeline.hpp"
#include "openvino/openvino.hpp"

template <class... Ts>
struct overloaded : Ts... {
    using Ts::operator()...;
};
template <class... Ts>
overloaded(Ts...) -> overloaded<Ts...>;

using GenerateInputs = std::variant<ov::genai::StringInputs, ov::genai::ChatHistory>;
using VLMGenerateInputs = std::variant<std::string, ov::genai::ChatHistory>;

#define VALIDATE_ARGS_COUNT(info, expected_count, method_name)                                 \
    if (info.Length() != expected_count) {                                                     \
        Napi::TypeError::New(info.Env(), method_name " expects " #expected_count " arguments") \
            .ThrowAsJavaScriptException();                                                     \
        return info.Env().Undefined();                                                         \
    }

/**
 * @brief  Template function to convert Javascript data types into C++ data types
 * @tparam TargetType destinated C++ data type
 * @param info Napi::CallbackInfo contains all arguments passed to a function or method
 * @param idx specifies index of a argument inside info.
 * @return specified argument converted to a TargetType.
 */
template <typename TargetType>
TargetType js_to_cpp(const Napi::Env& env, const Napi::Value& value);

/**
 * @brief Convert a JS argument and assign it to a field only when the argument is defined (not undefined or null).
 * @tparam TargetType destination C++ data type deduced from field
 * @param env Napi::Env of the current call
 * @param value the JS value to convert
 * @param field destination overwritten only when value is defined
 */
template <typename TargetType>
void set_if_defined(const Napi::Env& env, const Napi::Value& value, TargetType& field) {
    if (!value.IsUndefined() && !value.IsNull()) {
        field = js_to_cpp<TargetType>(env, value);
    }
}

/** @brief  A template specialization for TargetType ov::Any */
template <>
ov::Any js_to_cpp<ov::Any>(const Napi::Env& env, const Napi::Value& value);
/** @brief  A template specialization for TargetType ov::AnyMap */
template <>
ov::AnyMap js_to_cpp<ov::AnyMap>(const Napi::Env& env, const Napi::Value& value);
/** @brief  A template specialization for TargetType std::string */
template <>
std::map<std::string, int64_t> js_to_cpp<std::map<std::string, int64_t>>(const Napi::Env& env,
                                                                         const Napi::Value& value);
template <>
std::string js_to_cpp<std::string>(const Napi::Env& env, const Napi::Value& value);
/** @brief  A template specialization for TargetType std::filesystem::path */
template <>
std::filesystem::path js_to_cpp<std::filesystem::path>(const Napi::Env& env, const Napi::Value& value);
template <>
int64_t js_to_cpp<int64_t>(const Napi::Env& env, const Napi::Value& value);
template <>
size_t js_to_cpp<size_t>(const Napi::Env& env, const Napi::Value& value);
template <>
double js_to_cpp<double>(const Napi::Env& env, const Napi::Value& value);
template <>
float js_to_cpp<float>(const Napi::Env& env, const Napi::Value& value);
/** @brief  A template specialization for TargetType std::vector<std::string> */
template <>
std::vector<std::string> js_to_cpp<std::vector<std::string>>(const Napi::Env& env, const Napi::Value& value);
template <>
std::vector<int64_t> js_to_cpp<std::vector<int64_t>>(const Napi::Env& env, const Napi::Value& value);
template <>
std::vector<size_t> js_to_cpp<std::vector<size_t>>(const Napi::Env& env, const Napi::Value& value);
template <>
std::vector<std::pair<size_t, size_t>> js_to_cpp<std::vector<std::pair<size_t, size_t>>>(const Napi::Env& env,
                                                                                         const Napi::Value& value);
/** @brief  A template specialization for TargetType ov::genai::StopCriteria (accepts number 0, 1, 2) */
template <>
ov::genai::StopCriteria js_to_cpp<ov::genai::StopCriteria>(const Napi::Env& env, const Napi::Value& value);
/** @brief  A template specialization for TargetType ov::genai::SpeechOutputMode (accepts number 0, 1) */
template <>
ov::genai::SpeechOutputMode js_to_cpp<ov::genai::SpeechOutputMode>(const Napi::Env& env, const Napi::Value& value);
/** @brief  A template specialization for TargetType std::vector<double> (e.g. raw speech) */
template <>
std::vector<double> js_to_cpp<std::vector<double>>(const Napi::Env& env, const Napi::Value& value);
/** @brief  A template specialization for TargetType std::vector<float> (e.g. raw speech) */
template <>
std::vector<float> js_to_cpp<std::vector<float>>(const Napi::Env& env, const Napi::Value& value);
/** @brief  A template specialization for TargetType ov::genai::StringInputs */
template <>
ov::genai::StringInputs js_to_cpp<ov::genai::StringInputs>(const Napi::Env& env, const Napi::Value& value);
/** @brief  A template specialization for TargetType GenerateInputs */
template <>
GenerateInputs js_to_cpp<GenerateInputs>(const Napi::Env& env, const Napi::Value& value);
/** @brief  A template specialization for TargetType VLMGenerateInputs */
template <>
VLMGenerateInputs js_to_cpp<VLMGenerateInputs>(const Napi::Env& env, const Napi::Value& value);
/** @brief  A template specialization for TargetType ov::genai::JsonContainer */
template <>
ov::genai::JsonContainer js_to_cpp<ov::genai::JsonContainer>(const Napi::Env& env, const Napi::Value& value);
/** @brief  A template specialization for TargetType ov::genai::SchedulerConfig */
template <>
ov::genai::SchedulerConfig js_to_cpp<ov::genai::SchedulerConfig>(const Napi::Env& env, const Napi::Value& value);
/** @brief  A template specialization for TargetType ov::genai::StructuredOutputConfig */
template <>
ov::genai::StructuredOutputConfig js_to_cpp<ov::genai::StructuredOutputConfig>(const Napi::Env& env,
                                                                               const Napi::Value& value);
/** @brief  A template specialization for TargetType ov::genai::StructuredOutputConfig::Tag */
template <>
ov::genai::StructuredOutputConfig::Tag js_to_cpp<ov::genai::StructuredOutputConfig::Tag>(const Napi::Env& env,
                                                                                         const Napi::Value& value);
/** @brief  A template specialization for TargetType ov::genai::StructuredOutputConfig::StructuralTag */
template <>
ov::genai::StructuredOutputConfig::StructuralTag js_to_cpp<ov::genai::StructuredOutputConfig::StructuralTag>(
    const Napi::Env& env,
    const Napi::Value& value);
template <>
ov::Tensor js_to_cpp<ov::Tensor>(const Napi::Env& env, const Napi::Value& value);
template <>
std::shared_ptr<ov::genai::Parser> js_to_cpp<std::shared_ptr<ov::genai::Parser>>(const Napi::Env& env,
                                                                                 const Napi::Value& value);
template <>
std::vector<std::shared_ptr<ov::genai::Parser>> js_to_cpp<std::vector<std::shared_ptr<ov::genai::Parser>>>(
    const Napi::Env& env,
    const Napi::Value& value);
/** @brief  A template specialization for TargetType ov::genai::GenerationConfig */
template <>
ov::genai::GenerationConfig js_to_cpp<ov::genai::GenerationConfig>(const Napi::Env& env, const Napi::Value& value);
/** @brief  A template specialization for TargetType ov::genai::WhisperGenerationConfig */
template <>
ov::genai::WhisperGenerationConfig js_to_cpp<ov::genai::WhisperGenerationConfig>(const Napi::Env& env,
                                                                                 const Napi::Value& value);
/** @brief  A template specialization for TargetType ov::genai::SpeechGenerationConfig */
template <>
ov::genai::SpeechGenerationConfig js_to_cpp<ov::genai::SpeechGenerationConfig>(const Napi::Env& env,
                                                                               const Napi::Value& value);
/** @brief  A template specialization for TargetType ov::genai::OmniTalkerSpeechConfig */
template <>
ov::genai::OmniTalkerSpeechConfig js_to_cpp<ov::genai::OmniTalkerSpeechConfig>(const Napi::Env& env,
                                                                               const Napi::Value& value);
/** @brief  A template specialization for TargetType std::vector<ov::genai::VideoMetadata> */
template <>
std::vector<ov::genai::VideoMetadata> js_to_cpp<std::vector<ov::genai::VideoMetadata>>(const Napi::Env& env,
                                                                                       const Napi::Value& value);
template <>
ov::genai::ImageGenerationConfig js_to_cpp<ov::genai::ImageGenerationConfig>(const Napi::Env& env,
                                                                              const Napi::Value& value);
template <>
std::vector<ov::Tensor> js_to_cpp<std::vector<ov::Tensor>>(const Napi::Env& env, const Napi::Value& value);
/**
 * @brief  Unwraps a C++ object from a JavaScript wrapper.
 * @tparam TargetType The C++ class type to extract.
 * @return Reference to the unwrapped C++ object. Valid only while the JS wrapper is alive.
 *         Callers that store the result for async use (e.g. in a variant passed to another thread) must copy.
 */
template <typename TargetType>
TargetType& unwrap(const Napi::Env& env, const Napi::Value& value);

template <>
ov::genai::PerfMetrics& unwrap<ov::genai::PerfMetrics>(const Napi::Env& env, const Napi::Value& value);

template <>
ov::genai::VLMPerfMetrics& unwrap<ov::genai::VLMPerfMetrics>(const Napi::Env& env, const Napi::Value& value);

template <>
ov::genai::WhisperPerfMetrics& unwrap<ov::genai::WhisperPerfMetrics>(const Napi::Env& env,
                                                                      const Napi::Value& value);

template <>
ov::genai::ASRPerfMetrics& unwrap<ov::genai::ASRPerfMetrics>(const Napi::Env& env, const Napi::Value& value);

template <>
ov::genai::SpeechGenerationPerfMetrics& unwrap<ov::genai::SpeechGenerationPerfMetrics>(const Napi::Env& env,
                                                                                        const Napi::Value& value);

template <>
ov::genai::ImageGenerationPerfMetrics& unwrap<ov::genai::ImageGenerationPerfMetrics>(const Napi::Env& env,
                                                                                       const Napi::Value& value);

ov::genai::ChatHistory unwrap_chat_history(const Napi::Env& env, const Napi::Value& value);

/** @brief The history of a JS ChatHistory object (see ChatHistoryWrap::get_shared_value), nullptr for other values. */
std::shared_ptr<ov::genai::ChatHistory> unwrap_shared_chat_history(const Napi::Env& env, const Napi::Value& value);

/**
 * @brief  Template function to convert C++ data types into Javascript data types
 * @tparam TargetType Destinated Javascript data type.
 * @tparam SourceType C++ data type.
 * @param info Contains the environment in which to construct a JavaScript object.
 * @return SourceType converted to a TargetType.
 */
template <typename SourceType, typename TargetType>
TargetType cpp_to_js(const Napi::Env& env, const SourceType& value);

/** @brief  A template specialization for TargetType Napi::Value and SourceType int64_t */
template <>
Napi::Value cpp_to_js<int64_t, Napi::Value>(const Napi::Env& env, const int64_t& value);

/** @brief  A template specialization for TargetType Napi::Value and SourceType size_t */
template <>
Napi::Value cpp_to_js<size_t, Napi::Value>(const Napi::Env& env, const size_t& value);

/** @brief  A template specialization for TargetType Napi::Value and SourceType float */
template <>
Napi::Value cpp_to_js<float, Napi::Value>(const Napi::Env& env, const float& value);

/** @brief  A template specialization for TargetType Napi::Value and SourceType ov::genai::EmbeddingResult */
template <>
Napi::Value cpp_to_js<ov::genai::EmbeddingResult, Napi::Value>(const Napi::Env& env,
                                                               const ov::genai::EmbeddingResult& embedding_result);

/** @brief  A template specialization for TargetType Napi::Value and SourceType ov::genai::EmbeddingResults */
template <>
Napi::Value cpp_to_js<ov::genai::EmbeddingResults, Napi::Value>(const Napi::Env& env,
                                                                const ov::genai::EmbeddingResults& embedding_result);

/** @brief  A template specialization for TargetType Napi::Value and SourceType ov::genai::EmbedResult */
template <>
Napi::Value cpp_to_js<ov::genai::EmbedResult, Napi::Value>(const Napi::Env& env,
                                                           const ov::genai::EmbedResult& embed_result);

/** @brief  A template specialization for TargetType Napi::Value and SourceType std::vector<std::string> */
template <>
Napi::Value cpp_to_js<std::vector<std::string>, Napi::Value>(const Napi::Env& env,
                                                             const std::vector<std::string>& value);
/** @brief  A template specialization for TargetType Napi::Value and SourceType std::set<std::string> (JS Set) */
template <>
Napi::Value cpp_to_js<std::set<std::string>, Napi::Value>(const Napi::Env& env, const std::set<std::string>& value);
/** @brief  A template specialization for TargetType Napi::Value and SourceType std::set<int64_t> (JS Set) */
template <>
Napi::Value cpp_to_js<std::set<int64_t>, Napi::Value>(const Napi::Env& env, const std::set<int64_t>& value);

/** @brief  A template specialization for TargetType Napi::Value and SourceType std::vector<float> */
template <>
Napi::Value cpp_to_js<std::vector<float>, Napi::Value>(const Napi::Env& env, const std::vector<float>& value);

template <>
Napi::Value cpp_to_js<std::vector<double>, Napi::Value>(const Napi::Env& env, const std::vector<double>& value);

template <>
Napi::Value cpp_to_js<std::vector<size_t>, Napi::Value>(const Napi::Env& env, const std::vector<size_t>& value);

template <>
Napi::Value cpp_to_js<std::vector<int64_t>, Napi::Value>(const Napi::Env& env, const std::vector<int64_t>& value);

template <>
Napi::Value cpp_to_js<ov::genai::JsonContainer, Napi::Value>(const Napi::Env& env,
                                                             const ov::genai::JsonContainer& json_container);

template <>
Napi::Value cpp_to_js<std::vector<ov::genai::JsonContainer>, Napi::Value>(
    const Napi::Env& env,
    const std::vector<ov::genai::JsonContainer>& value);

template <>
Napi::Value cpp_to_js<std::vector<std::pair<size_t, float>>, Napi::Value>(
    const Napi::Env& env,
    const std::vector<std::pair<size_t, float>>& rerank_results);

/**
 * @brief  A template specialization for TargetType Napi::Value and SourceType ov::Any.
 * An empty ov::Any maps to null. Throws for unsupported stored types.
 */
template <>
Napi::Value cpp_to_js<ov::Any, Napi::Value>(const Napi::Env& env, const ov::Any& value);

template <>
Napi::Value cpp_to_js<ov::AnyMap, Napi::Value>(const Napi::Env& env, const ov::AnyMap& value);

template <>
Napi::Value cpp_to_js<std::vector<ov::AnyMap>, Napi::Value>(const Napi::Env& env,
                                                            const std::vector<ov::AnyMap>& value);

template <>
Napi::Value cpp_to_js<ov::Tensor, Napi::Value>(const Napi::Env& env, const ov::Tensor& tensor);

template <>
Napi::Value cpp_to_js<ov::genai::TokenizedInputs, Napi::Value>(const Napi::Env& env,
                                                               const ov::genai::TokenizedInputs& tokenized_inputs);

/** @brief  A template specialization for TargetType Napi::Value and SourceType
 * ov::genai::StructuredOutputConfig::StructuralTag */
template <>
Napi::Value cpp_to_js<ov::genai::StructuredOutputConfig::StructuralTag, Napi::Value>(
    const Napi::Env& env,
    const ov::genai::StructuredOutputConfig::StructuralTag& value);

/** @brief  A template specialization for TargetType Napi::Value and SourceType ov::genai::StructuredOutputConfig */
template <>
Napi::Value cpp_to_js<ov::genai::StructuredOutputConfig, Napi::Value>(const Napi::Env& env,
                                                                      const ov::genai::StructuredOutputConfig& config);

/** @brief  A template specialization for TargetType Napi::Value and SourceType
 * std::vector<std::shared_ptr<ov::genai::Parser>> */
template <>
Napi::Value cpp_to_js<std::vector<std::shared_ptr<ov::genai::Parser>>, Napi::Value>(
    const Napi::Env& env,
    const std::vector<std::shared_ptr<ov::genai::Parser>>& parsers);

/**
 * @brief  Template function to convert C++ map into Javascript Object. Map key must be std::string.
 * @tparam MapElementType C++ data type of map elements.
 */

/** @brief  A template specialization for TargetType Napi::Value and SourceType ov::genai::GenerationConfig */
template <>
Napi::Value cpp_to_js<ov::genai::GenerationConfig, Napi::Value>(const Napi::Env& env,
                                                                const ov::genai::GenerationConfig& config);

/** @brief  A template specialization for TargetType Napi::Value and SourceType ov::genai::WhisperGenerationConfig */
template <>
Napi::Value cpp_to_js<ov::genai::WhisperGenerationConfig, Napi::Value>(
    const Napi::Env& env,
    const ov::genai::WhisperGenerationConfig& config);

/** @brief  A template specialization for TargetType Napi::Value and SourceType ov::genai::ASRGenerationConfig */
template <>
Napi::Value cpp_to_js<ov::genai::ASRGenerationConfig, Napi::Value>(const Napi::Env& env,
                                                                   const ov::genai::ASRGenerationConfig& config);

/** @brief  A template specialization for TargetType Napi::Value and SourceType ov::genai::SpeechGenerationConfig */
template <>
Napi::Value cpp_to_js<ov::genai::SpeechGenerationConfig, Napi::Value>(
    const Napi::Env& env,
    const ov::genai::SpeechGenerationConfig& config);

template <>
Napi::Value cpp_to_js<ov::genai::ImageGenerationConfig, Napi::Value>(
    const Napi::Env& env,
    const ov::genai::ImageGenerationConfig& config);

template <>
Napi::Value cpp_to_js<ov::genai::VideoGenerationConfig, Napi::Value>(const Napi::Env& env,
                                                                     const ov::genai::VideoGenerationConfig& config);

template <>
Napi::Value cpp_to_js<ov::genai::VideoGenerationResult, Napi::Value>(const Napi::Env& env,
                                                                     const ov::genai::VideoGenerationResult& result);

template <>
Napi::Value cpp_to_js<ov::genai::RawImageGenerationPerfMetrics, Napi::Value>(
    const Napi::Env& env,
    const ov::genai::RawImageGenerationPerfMetrics& metrics);

template <>
Napi::Value cpp_to_js<ov::genai::ImageGenerationPerfMetrics, Napi::Value>(
    const Napi::Env& env,
    const ov::genai::ImageGenerationPerfMetrics& metrics);

/** @brief  A template specialization for TargetType Napi::Value and SourceType ov::genai::StopCriteria */
template <>
Napi::Value cpp_to_js<ov::genai::StopCriteria, Napi::Value>(const Napi::Env& env, const ov::genai::StopCriteria& value);

template <>
Napi::Value cpp_to_js<ov::genai::GenerationFinishReason, Napi::Value>(
    const Napi::Env& env,
    const ov::genai::GenerationFinishReason& value);

template <>
Napi::Value cpp_to_js<std::vector<ov::genai::GenerationFinishReason>, Napi::Value>(
    const Napi::Env& env,
    const std::vector<ov::genai::GenerationFinishReason>& value);

template <typename MapElementType>
Napi::Object cpp_map_to_js_object(const Napi::Env& env, const std::map<std::string, MapElementType>& map) {
    Napi::Object obj = Napi::Object::New(env);
    for (const auto& [k, v] : map) {
        obj.Set(k, v);
    }
    return obj;
}

bool is_napi_value_int(const Napi::Env& env, const Napi::Value& num);

/** @brief Applies the properties set on a JS object to an existing VideoGenerationConfig. */
void update_video_generation_config(const Napi::Env& env,
                                    const Napi::Value& value,
                                    ov::genai::VideoGenerationConfig& config);

/**
 * @brief Converts all fields of a VideoGenerationConfig to generate() properties, unset optional fields to empty
 * values. ov::genai::generation_config() can't be used, its VideoGenerationConfig overload is declared but not defined.
 */
ov::AnyMap to_generation_properties(const ov::genai::VideoGenerationConfig& config);

bool is_chat_history(const Napi::Env& env, const Napi::Value& value);

std::shared_ptr<ov::genai::Parser> get_native_parser(const Napi::Env& env, const Napi::Object& object);

std::string json_stringify(const Napi::Env& env, const Napi::Value& value);

Napi::Value json_parse(const Napi::Env& env, const std::string& value);

Napi::Function get_prototype_from_ov_addon(const Napi::Env& env, const std::string& ctor_name);

Napi::Object to_decoded_result(const Napi::Env& env, const ov::genai::DecodedResults& results);

Napi::Object to_vlm_decoded_result(const Napi::Env& env, const ov::genai::VLMDecodedResults& results);

Napi::Object to_omni_decoded_result(const Napi::Env& env, const ov::genai::OmniDecodedResults& results);

Napi::Object to_whisper_decoded_result(const Napi::Env& env, const ov::genai::WhisperDecodedResults& results);

Napi::Object to_asr_decoded_result(const Napi::Env& env, const ov::genai::ASRDecodedResults& results);

Napi::Object to_text2speech_decoded_result(const Napi::Env& env, const ov::genai::Text2SpeechDecodedResults& results);

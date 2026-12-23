// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <type_traits>
#include <optional>
#include <set>
#include <stdexcept>
#include <utility>
#include <tuple>
#include <cstdint>

#include "openvino/genai/omni/speech_streamer_base.hpp"
#include "openvino/genai/extensions.hpp"
#include "openvino/genai/llm_pipeline.hpp"
#include "openvino/genai/visual_language/pipeline.hpp"
#include "openvino/genai/rag/text_embedding_pipeline.hpp"
#include "openvino/genai/rag/text_rerank_pipeline.hpp"
#include "openvino/runtime/core.hpp"

#include "openvino/genai/generation_handle.hpp"
#include "openvino/genai/scheduler_config.hpp"
#include "openvino/genai/generation_config.hpp"

#include "openvino/genai/streamer_base.hpp"
#include "openvino/genai/visibility.hpp"

namespace ov {
namespace genai {

extern const std::string PA_BACKEND;
extern const std::string SDPA_BACKEND;

/// @brief Registers a stateless transform applied to the tokenizer's current and all future chat templates.
void set_chat_template_patcher(Tokenizer& tokenizer, std::function<std::string(const std::string&)> patcher);

}  // namespace genai
}  // namespace ov

namespace ov {
namespace genai {
namespace utils {

// Variable template that checks if a type has begin() and end() member functions
template<typename, typename = void>
constexpr bool is_container = false;

template<typename T>
constexpr bool is_container<T,
    std::void_t<decltype(std::declval<T>().begin()),
                decltype(std::declval<T>().end())>> = true;

struct GenerationFinishInfo
{
    EncodedResults results;
    GenerationStatus streaming_finish_status;
    // Speech decoded in the language model stream (LFM3-Omni), [1, 1, samples]; empty otherwise.
    ov::Tensor speech_waveform;
};

// A request finishes with GenerationStatus::IGNORED when the scheduler could not fit it within
// the available cache budget (out of memory) - this can happen for the prompt or later during
// generation under overall cache pressure. Call sites that discard GenerationStatus (and would
// otherwise return an empty result) should use this to surface an actionable error instead.
// request_id identifies which request was dropped when several are generated together.
inline void assert_request_was_scheduled(GenerationStatus status, uint64_t request_id) {
    OPENVINO_ASSERT(status != GenerationStatus::IGNORED,
                    "Request ", request_id, " was dropped by the scheduler because it did not fit in the "
                    "available cache budget (out of memory). Increase cache_size / num_kv_blocks, reduce the "
                    "prompt or generation length, or for hybrid (linear-attention) models raise "
                    "cache_interval_multiplier to lower per-token cache usage.");
}

inline bool requests_token_logprobs(const GenerationConfig& config) {
    return config.top_logprobs > 0 || !config.logprob_token_ids.empty();
}

// For generate() calls that return text: text results have no token ids to match the log-probabilities with.
inline void assert_no_token_logprobs_for_text(const GenerationConfig& config) {
    OPENVINO_ASSERT(!requests_token_logprobs(config),
                    "'top_logprobs' and 'logprob_token_ids' results are not returned with text. Pass token ids to "
                    "generate() or use ContinuousBatchingPipeline::add_request() to get them.");
}

inline void assert_logprob_token_ids_in_vocab(const GenerationConfig& config, size_t vocab_size) {
    for (const int64_t token_id : config.logprob_token_ids) {
        OPENVINO_ASSERT(token_id >= 0 && static_cast<size_t>(token_id) < vocab_size,
                        "'logprob_token_ids' must be within [0, ", vocab_size, "), but it contains a value ", token_id);
    }
}

Tensor init_attention_mask(const Tensor& position_ids);

void initialize_position_ids(ov::Tensor& position_ids, const ov::Tensor& attention_mask, int64_t start_pos = 0);

template <typename T> struct OmitOptional { using value = T; };
template <typename T> struct OmitOptional<std::optional<T>> { using value = T; };

template <typename T> constexpr bool is_optional = false;
template <typename T> constexpr bool is_optional<std::optional<T>> = true;

template <typename T> constexpr bool is_set = false;
template <typename T> constexpr bool is_set<std::set<T>> = true;

template <typename T>
void read_anymap_param(const ov::AnyMap& config_map, const std::string& name, T& param) {
    auto it = config_map.find(name);
    if (it != config_map.end()) {
        if (it->second.empty()) {
            if (ov::genai::utils::is_container<T> || ov::genai::utils::is_optional<T>)
                param = T{};
            else {
                OPENVINO_THROW("Got empty ov::Any for parameter name: " + name);
            }
        }
        else if constexpr (is_set<T>) {
            // A set-valued property arrives from Python as std::vector for a list and as std::string for a str.
            // ov::Any can't convert a std::vector to a std::set, and it converts a std::string by splitting it on
            // whitespace, so "Observation: done" would become two stop strings. Read both forms explicitly.
            using Value = typename T::value_type;
            if (it->second.is<std::vector<Value>>()) {
                const auto& values = it->second.as<std::vector<Value>>();
                param = T(values.begin(), values.end());
                return;
            }
            if constexpr (std::is_same_v<Value, std::string>) {
                if (it->second.is<std::string>()) {
                    // an empty string is an empty set, as ov::Any parsed it before
                    const auto& value = it->second.as<std::string>();
                    param = value.empty() ? T{} : T{value};
                    return;
                }
            }
            param = it->second.as<T>();
        }
        else {
            param = it->second.as<typename OmitOptional<T>::value>();
        }
    }
}

const std::string STREAMER_ARG_NAME = "streamer";
const std::string SPEECH_STREAMER_ARG_NAME = "speech_streamer";
const std::string CONFIG_ARG_NAME = "generation_config";
const std::string DRAFT_MODEL_ARG_NAME = "draft_model";
const std::string EXTENSIONS_ARG_NAME = "extensions";
const std::string IMAGES_BATCHES_ARG_NAME = "images_batches";
const std::string VIDEOS_BATCHES_ARG_NAME = "videos_batches";
const std::string VIDEOS_METADATA_BATCHES_ARG_NAME = "videos_metadata_batches";
const std::string AUDIOS_BATCHES_ARG_NAME = "audios_batches";

template<typename Config = ov::genai::GenerationConfig>
Config from_config_json_if_exists(const std::filesystem::path& models_path, const char config_name[] = "generation_config.json") {
    auto config_file_path = models_path / config_name;
    return std::filesystem::exists(config_file_path) ? Config{config_file_path} : Config{};
}

OPENVINO_GENAI_EXPORTS ov::genai::StreamerVariant get_streamer_from_map(const ov::AnyMap& config_map);
ov::genai::OmniSpeechStreamerVariant get_speech_streamer_from_map(const ov::AnyMap& config_map);

OPENVINO_GENAI_EXPORTS ov::genai::OptionalGenerationConfig get_config_from_map(const ov::AnyMap& config_map);

bool is_npu_requested(const std::string& device, const ov::AnyMap& properties);

// Sets a key/value pair in config only if the key is not already present.
void set_config_default(ov::AnyMap& config, const std::string& key, ov::Any value);

// Returns the value of a YES/NO (or bool) property, false when it is absent.
// Any other value throws an error that names the property.
bool is_property_enabled(const ov::AnyMap& config, const std::string& name);

// Returns true when NPUW is enabled via NPU_USE_NPUW.
bool is_npuw_enabled(const ov::AnyMap& config);

ov::genai::TokenizedInputs subtract_chat_tokenized_inputs(const ov::genai::TokenizedInputs& minuend, const ov::genai::TokenizedInputs& subtrahend);

void apply_slice_before_matmul_transformation(std::shared_ptr<ov::Model> model);

/// [batch, seq_len, hidden] -> [batch, hidden]: the last non-padded token of each sequence.
/// With left padding the last position is taken directly; otherwise the token at sum(attention_mask) - 1.
std::shared_ptr<ov::Node> last_token_pooling(const ov::Output<ov::Node>& hidden_states,
                                             const ov::Output<ov::Node>& attention_mask,
                                             bool left_padding);

void apply_gather_before_matmul_transformation(std::shared_ptr<ov::Model> model);

std::tuple<std::shared_ptr<ov::Node>, int64_t> find_llm_matmul(const std::shared_ptr<ov::Model>& model);

ov::Core& singleton_core();

std::pair<ov::AnyMap, bool> extract_gguf_properties(const ov::AnyMap& external_properties);

/// @brief Key used in the main properties map to carry per-model property sub-maps.
/// Value shape: ov::AnyMap keyed by model role (e.g. "vision_embeddings").
extern const std::string PER_MODEL_PROPERTIES;

/// @brief Key under which a pipeline forwards the adapters it already consumed to its sub-model constructors.
/// Value shape: AdapterConfig. GenAI-internal: absent from the public API, so a user-supplied `adapters` entry
/// is never mistaken for it and still reaches the plugin.
extern const std::string FORWARDED_ADAPTERS_PROPERTY;

/// @brief Resolve properties for @p model_role by merging three layers (priority low to high):
///        1. global (top-level keys, excluding meta keys PER_MODEL_PROPERTIES,
///           FORWARDED_ADAPTERS_PROPERTY and DEVICE_PROPERTIES if device is specified)
///        2. DEVICE_PROPERTIES[device] (only when @p device is non-empty)
///        3. PER_MODEL_PROPERTIES[model_role]
///        MODEL_PROPERTIES wins over DEVICE_PROPERTIES wins
///        over globals.
/// @param properties The main properties map. Not modified.
/// @param model_role Sub-model role (e.g. "vision_embeddings").
/// @param device Target device for the compile site. When empty,
///        DEVICE_PROPERTIES is forwarded as-is (used at read_model sites
///        which are not bound to a specific device).
/// @return A new ov::AnyMap with the merged result. The input map is left
///         untouched so callers may continue using the meta keys.
ov::AnyMap get_model_properties(const ov::AnyMap& properties, const std::string& model_role, const std::string& device = "");

/// @brief Returns true for embedding sub-model roles resolved by get_offloaded_embeddings_device_and_properties().
///        For these roles get_model_properties() consumes the `device` / `DEVICE` key of
///        PER_MODEL_PROPERTIES[role] instead of forwarding it to a plugin.
bool is_offloaded_embeddings_role(const std::string& model_role);

/// @brief Resolve target device and compile properties for an embedding lookup sub-model
///        (a role accepted by is_offloaded_embeddings_role(), e.g. "text_embeddings").
///        When @p default_device is a GPU device, returns `"CPU"`, so the embedding table
///        stays memory-mapped (`mmap`) in OS file cache instead of being copied into GPU memory.
///        Other default devices are returned unchanged.
///        `MODEL_PROPERTIES[role]["device"]` overrides the device and is passed to ov::Core as is.
///        Global properties configure the pipeline device. They apply to any device of the same plugin
///        (e.g. `GPU` and `GPU.0`), except a global `DEVICE_ID` when the device names differ.
///        A device of another plugin gets only filter_cross_device_properties() of them.
///        `DEVICE_PROPERTIES[resolved device]` and `MODEL_PROPERTIES[role]` apply in both cases.
///        For AUTO and other meta devices, `DEVICE_PROPERTIES` of child devices is not applied;
///        put per-device settings in `MODEL_PROPERTIES[role]`.
/// @param properties The main properties map. Not modified.
/// @param model_role Sub-model role. Must be accepted by is_offloaded_embeddings_role().
/// @param default_device Pipeline device used for the sub-model when no override applies.
/// @return Resolved device and compile properties.
std::pair<std::string, ov::AnyMap> get_offloaded_embeddings_device_and_properties(const ov::AnyMap& properties,
                                                                                  const std::string& model_role,
                                                                                  const std::string& default_device);

/// @brief Keep the global properties that apply to a sub-model on a device other than the pipeline device:
///        properties consumed by ov::Core (e.g. CACHE_DIR, ENABLE_MMAP), cache settings,
///        `MODEL_PROPERTIES` and `DEVICE_PROPERTIES`. Device properties such as INFERENCE_PRECISION_HINT,
///        KV_CACHE_PRECISION or ENABLE_CPU_RESERVATION configure the pipeline device and are dropped.
ov::AnyMap filter_cross_device_properties(const ov::AnyMap& properties);

std::pair<ov::AnyMap, bool> extract_paired_input_props(const ov::AnyMap& external_properties);

std::shared_ptr<ov::Model> read_model(const std::filesystem::path& model_dir,
                                      const ov::AnyMap& config,
                                      const ExtensionList& frontend_extensions);

void release_core_plugin(const std::string& device);

size_t get_first_history_difference(const ov::Tensor& encoded_history, const std::vector<int64_t> tokenized_history);

struct CacheTypes {
    CacheTypes() = default;
    explicit CacheTypes(uint8_t m) : mask(m) {}
    void add_kvcache() { mask |= (1u << 0); }
    void add_linear() { mask |= (1u << 1); }
    bool has_kvcache() const { return (mask & (1u << 0)) != 0; }
    bool has_linear() const { return (mask & (1u << 1)) != 0; }
    bool is_hybrid() const { return has_kvcache() && has_linear(); }
    uint8_t value() const { return mask; }
private:
    uint8_t mask = 0;
};

CacheTypes get_cache_types(const ov::Model& model);

bool has_linear_attention_states(const std::shared_ptr<ov::Model>& model);

struct KVAxesPosition {
    size_t batch;
    size_t seq_len;
};

KVAxesPosition get_kv_axes_pos(std::shared_ptr<const ov::Model> model);

class CacheState {
    std::vector<int64_t> state;
    CacheTypes cache_types;
public:
    // Default constructor
    CacheState() = default;

    // Construct from CacheTypes
    explicit CacheState(CacheTypes cache_types) : cache_types(cache_types) {}

    // Construct from model by detecting cache types inside the model
    explicit CacheState(const std::shared_ptr<const ov::Model>& model) : cache_types(get_cache_types(*model)) {}

    size_t num_tokens_to_trim = 0;
    size_t seq_length_axis = 2;
    bool reset_mem_state = false;

    std::vector<int64_t>& get_state() {
        return state;
    }

    void add_inputs(const ov::Tensor& inputs_ids) {
        std::copy_n(inputs_ids.data<const int64_t>(), inputs_ids.get_size(), std::back_inserter(state));
    }

    void reset_state() {
        reset_mem_state = false;
        num_tokens_to_trim = 0;
        state.clear();
    }

    void set_cache_types(CacheTypes types) {
        cache_types = types;
    }

    bool has_linear() const { return cache_types.has_linear(); }
    bool has_kvcache() const { return cache_types.has_kvcache(); }
    bool is_hybrid() const { return cache_types.is_hybrid(); }

    bool needs_reset() const {
        return reset_mem_state || (num_tokens_to_trim > 0 && has_linear());
    }
};

void trim_kv_cache(ov::InferRequest request, CacheState& cache_state, std::optional<AdapterController> adapter_controller);

ov::Tensor push_front_inputs(const ov::Tensor& base_tensor, int64_t add_to_front);

bool env_setup_for_print_debug_info();

void print_compiled_model_properties(ov::CompiledModel& compiled_Model, const char* model_title);

void print_gguf_debug_info(const std::string& debug_info);

void print_scheduler_config_info(const SchedulerConfig &scheduler_config);

struct KVDesc {
    uint32_t max_prompt_len;
    uint32_t min_response_len;
};

std::pair<ov::CompiledModel, KVDesc> compile_decoder_for_npu(const std::shared_ptr<ov::Model>& model,
                                                             const ov::AnyMap& config,
                                                             const KVAxesPosition& kv_pos,
                                                             const bool is_whisper = false);

std::pair<ov::CompiledModel, KVDesc> compile_decoder_for_npu_text_embedding(const std::shared_ptr<ov::Model>& model,
                                                                            const ov::AnyMap& config,
                                                                            const KVAxesPosition& kv_pos,
                                                                            const ov::genai::TextEmbeddingPipeline::Config& text_embed_config);

std::pair<ov::CompiledModel, KVDesc> compile_decoder_for_npu_text_rerank(const std::shared_ptr<ov::Model>& model,
                                                                         const ov::AnyMap& config,
                                                                         const KVAxesPosition& kv_pos,
                                                                         const ov::genai::TextRerankPipeline::Config& text_rerank_config);

ov::CompiledModel compile_kokoro_for_npu_speech_generation(const std::filesystem::path& model_path,
                                                           const ov::AnyMap& properties,
                                                           size_t static_input_ids_length);

size_t get_npu_kv_cache_capacity(const ov::CompiledModel& compiled_model);

/// @brief Reads the runtime KV cache element type from a compiled model's key_cache.* / value_cache.* inputs.
/// Plugins may resolve the actual cache precision (e.g. CPU promoting to bf16 based on the resolved inference
/// precision) independently of the ov::hint::kv_cache_precision property, so the precision must be read from the
/// compiled model's cache input ports to match the tensors actually allocated and bound by the cache manager.
/// Throws if no cache inputs are present or if the cache inputs use non-uniform precision, since downstream
/// consumers (e.g. the Eagle3 KV cache reorder model) assume a single precision shared by all key/value inputs.
ov::element::Type get_compiled_kv_cache_precision(const ov::CompiledModel& compiled_model);

/// @brief SharedOptional is a wrapper around a reference to an existing object and an optional shared alternative value.
/// The difference from std::optional is that the default state is not empty and contains a reference to an existing object outside the class.
/// Another difference is that the alternative value is shared between all instances of SharedOptional like std::shared_ptr.
/// This class enables copy-on-write behaviour when a potentially expensive to replicate object is modified optionally.
/// @tparam T type of held value
template <typename T>
class SharedOptional {
public:
    using non_const_T = std::remove_const_t<T>;

    // Constructor: Requires a reference to the default value.
    explicit SharedOptional(T* default_value)
        : value_ref(default_value) {}

    // Constructor: In case of reference, the object taken an ownership.
    explicit SharedOptional(T& _alternative)
        : alternative(std::make_shared<non_const_T>(_alternative)) {
        value_ref = &*alternative;
    }

    // The following operators are required to mimic the behavior of std::optional.

    T& operator*() {
        return *value_ref;
    }

    const T& operator*() const {
        return *value_ref;
    }

    operator bool() {
        return alternative;
    }

    T* operator->() {
        return value_ref;
    }

    const T* operator->() const {
        return value_ref;
    }

    /**
     * @brief Creates a fork of the default value if required and returns a reference to it.
     *
     * This function checks if an alternative value exists. If not, it creates an alternative
     * by copying the value referenced by `value_ref` and then updates `value_ref` to point
     * to the new alternative value. Returns a reference to the new alternative value.
     */
    non_const_T& fork() {
        if (!alternative) {
            alternative = std::make_shared<non_const_T>(*value_ref);
            value_ref = alternative.get();
        }
        return *alternative;
    }

private:
    T* value_ref;               // Reference to the default value.
    std::shared_ptr<non_const_T> alternative; // Optional alternative value.
};

template<class... Ts> struct overloaded : Ts... {using Ts::operator()...;};
template<class... Ts> overloaded(Ts...) -> overloaded<Ts...>;
std::shared_ptr<StreamerBase> create_streamer(StreamerVariant streamer, Tokenizer tokenizer);

std::optional<ov::Any> pop_option(ov::AnyMap& config, const std::string& option_name);

template <typename T>
T pop_or_default(ov::AnyMap& config, const std::string& key, const T& default_value) {
    auto anyopt = pop_option(config, key);
    if (anyopt.has_value()) {
        if (anyopt.value().empty()) {
            OPENVINO_THROW("Got empty ov::Any for key: " + key);
        }
        return anyopt.value().as<T>();
    }
    return default_value;
}

const ModelsMap::mapped_type& get_model_weights_pair(const ModelsMap& models_map, const std::string& key);

/// @brief Throws if `properties[MODEL_PROPERTIES]` contains a role name
/// not in the known VLM roles. No-op if the key is absent.
void validate_vlm_model_properties(const ov::AnyMap& properties);

std::pair<ov::AnyMap, SchedulerConfig> extract_scheduler_config(const ov::AnyMap& properties, std::optional<SchedulerConfig> default_config = std::nullopt);

SchedulerConfig get_latency_oriented_scheduler_config();

bool explicitly_requires_paged_attention(const ov::AnyMap& properties, bool is_npu_requested = false);

std::pair<ov::AnyMap, std::string> extract_attention_backend(const ov::AnyMap& external_properties, bool is_npu_requested = false);

/**
 * @brief Extracts the "extensions" key from the provided properties map and returns the corresponding
 * list of extensions.
 *
 * The "extensions" entry, if present, is expected to be an ov::Any containing a
 * std::vector<std::variant<std::filesystem::path, std::shared_ptr<ov::Extension>>>, where each element is either:
 *   - a std::filesystem::path pointing to an extension library file, or
 *   - a std::shared_ptr<ov::Extension> representing an already constructed OpenVINO extension.
 *
 * @param properties Properties map that may contain the "extensions" key with a vector of extension specifications.
 * @return An ExtensionList object representing the extracted extensions.
 */
ExtensionList extract_extensions(ov::AnyMap& properties);

/**
 * @brief Extracts extensions from properties and registers them in the shared ov::Core instance.
 *
 * Supported extension item types are:
 *   - std::filesystem::path to an extension library, and
 *   - std::shared_ptr<ov::Extension> for an already constructed extension object.
 *
 * @param properties Properties map that may contain the "extensions" key.
 */
void extract_extensions_to_core(ov::AnyMap& properties);
ExtensionList extract_extensions_to_core(ov::AnyMap& properties, bool gguf_frontend_registers_extensions_separately);

void clear_false_prompt_lookup_from_config(ov::AnyMap& properties);

void log_attention_backend(const std::string& attention_backend);

// Print an INFO message about the Paged Attention initialization failure and the SDPA fallback,
// followed by a DEBUG message with the original exception details.
void log_paged_attention_fallback(const ov::Exception& exception);

void save_openvino_model(const std::shared_ptr<ov::Model>& model, const std::string& save_path, bool compress_to_fp16);

ov::Tensor merge_text_and_image_embeddings_llava(const ov::Tensor& input_ids, ov::Tensor& text_embeds, const std::vector<ov::Tensor>& image_embeds, int64_t image_token_id);

size_t get_available_gpu_memory(const std::string& device, size_t num_cache_tensors);

/**
 * @brief Extracts and removes blob import/export related properties from the provided map.
 */
std::pair<ov::AnyMap, std::optional<std::filesystem::path>> extract_export_properties(const ov::AnyMap& external_properties);

/**
 * @brief Imports a compiled model from a blob file previously exported using export_model.
 */
ov::CompiledModel import_model(const std::filesystem::path& blob_path,
                               const std::string& device,
                               const ov::AnyMap& properties);

/**
 * @brief Imports a compiled model from a blob tensor previously exported using export_model and read into an ov::Tensor.
 */
ov::CompiledModel import_model(const ov::Tensor& blob_tensor,
                               const std::string& device,
                               const ov::AnyMap& properties);

/**
 * @brief Exports a compiled model to a blob file for later use with import_model.
 */
void export_model(ov::CompiledModel& compiled_model, const std::filesystem::path& blob_path);

/**
 * @brief Checks if the model has an input with the specified name.
 */
bool has_input(const std::shared_ptr<Model>& model, const std::string& name);

/**
 * @brief Helper to create ROI coordinates for a tensor along an arbitrary dimension.
 *
 * Given a tensor shape and a range on a specified dimension, returns start and end coordinates
 * for slicing [start, end) along that dimension, and full range for others.
 *
 * @param shape The shape of the tensor.
 * @param dim The dimension along which to slice.
 * @param range_start The starting index along the specified dimension.
 * @param range_end The ending index (exclusive) along the specified dimension.
 * @return A pair of ov::Coordinate (start, end) for ROI slicing.
 */
std::pair<ov::Coordinate, ov::Coordinate> make_roi(const std::vector<size_t>& shape, const size_t dim, const size_t range_start, const size_t range_end);

/**
 * Create a sub-tensor (ROI view) by slicing along a single dimension.
 */
ov::Tensor make_tensor_slice(const ov::Tensor& tensor, size_t dim, size_t start_pos, size_t end_pos);

ov::genai::GenerationConfig get_beam_search_config();
ov::genai::GenerationConfig get_greedy_config();
ov::genai::GenerationConfig get_multinomial_config();

/**
 * @brief Removes implicit concatenation of adjacent multiline string literals from a chat template.
 */
std::string patch_chat_template_multiline_strings(const std::string& chat_template);

/**
 * @brief Rewrites "var is undefined" tests, which minja does not support, to the equivalent "not var is defined".
 */
std::string patch_chat_template_undefined_tests(const std::string& chat_template);

}  // namespace utils
}  // namespace genai
}  // namespace ov

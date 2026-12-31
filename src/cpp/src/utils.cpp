// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "utils.hpp"
#include "model_desc.hpp"

#include <algorithm>
#include <variant>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <regex>
#include <unordered_map>

#include "json_utils.hpp"

#include "openvino/runtime/properties.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/tanh.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/genai/text_streamer.hpp"
#include "openvino/genai/lora_adapter.hpp"
#include "gguf_utils/gguf_utils.hpp"
#ifdef ENABLE_GGUF
#    include "gguf_utils/gguf_frontend_extensions.hpp"
#endif


#include "sampling/sampler.hpp"

namespace ov {

namespace genai {
const std::string PA_BACKEND = "PA";
const std::string SDPA_BACKEND = "SDPA";
}
}

namespace {

void update_config(ov::AnyMap& config, const std::pair<std::string, ov::Any>& pair) {
    ov::genai::utils::set_config_default(config, pair.first, pair.second);
}

void rename_key(ov::AnyMap& config, const std::string& old_key, const std::string& new_key) {
    if (config.count(old_key) != 0) {
        auto opt_value = ov::genai::utils::pop_option(config, old_key);
        config[new_key] = opt_value.value();
    }
}

template <typename T>
std::optional<T> get_option(const ov::AnyMap& config, const std::string& option_name) {
    if (auto it = config.find(option_name); it != config.end()) {
        return std::make_optional(it->second.as<T>());
    }
    return std::nullopt;
}

std::optional<uint32_t> pop_int_and_cast(ov::AnyMap& config, const std::string& key) {
    auto anyopt = ov::genai::utils::pop_option(config, key);
    if (anyopt.has_value()) {
        const auto any = anyopt.value();
        int64_t value;
        // NB: Integer value coming from python has int64_t datatype
        if (any.is<int64_t>()) {
            value = any.as<int64_t>();
        } else if (any.is<int>()) {
            value = any.as<int>();
        } else {
            OPENVINO_THROW("Failed to extract " + key + ". Type mismatch: expected types: int or int64_t");
        }
        if (value < 0) {
            OPENVINO_THROW(key + " cannot be negative!");
        }
        return std::make_optional(static_cast<uint32_t>(value));
    }
    return std::nullopt;
}

void update_npu_config(ov::AnyMap& config,
                       const ov::genai::utils::KVAxesPosition& kv_pos,
                       const ov::genai::utils::KVDesc& kv_desc) {
    update_config(config, {"NPU_USE_NPUW", "YES"});
    update_config(config, {"NPUW_LLM", "YES"});

    update_config(config, {"NPUW_LLM_BATCH_DIM", kv_pos.batch});
    update_config(config, {"NPUW_LLM_SEQ_LEN_DIM", kv_pos.seq_len});

    update_config(config, {"NPUW_LLM_MAX_PROMPT_LEN", kv_desc.max_prompt_len});
    update_config(config, {"NPUW_LLM_MIN_RESPONSE_LEN", kv_desc.min_response_len});

    rename_key(config, "PREFILL_CONFIG", "NPUW_LLM_PREFILL_CONFIG");
    rename_key(config, "PREFILL_HINT", "NPUW_LLM_PREFILL_HINT");
    rename_key(config, "GENERATE_CONFIG", "NPUW_LLM_GENERATE_CONFIG");
    rename_key(config, "GENERATE_HINT", "NPUW_LLM_GENERATE_HINT");
    rename_key(config, "SHARED_HEAD_CONFIG", "NPUW_LLM_SHARED_HEAD_CONFIG");

    rename_key(config, "++PREFILL_CONFIG", "++NPUW_LLM_PREFILL_CONFIG");
    rename_key(config, "++GENERATE_CONFIG", "++NPUW_LLM_GENERATE_CONFIG");
    rename_key(config, "++SHARED_HEAD_CONFIG", "++NPUW_LLM_SHARED_HEAD_CONFIG");
}

void update_npu_config_whisper(ov::AnyMap& config,
                               const ov::genai::utils::KVAxesPosition& kv_pos,
                               const ov::genai::utils::KVDesc& kv_desc) {
    update_config(config, {"NPU_USE_NPUW", "YES"});
    update_config(config, {"NPUW_ONLINE_PIPELINE", "NONE"});
    update_config(config, {"NPUW_FUNCALL_FOR_ALL", "NO"});
    update_config(config, {"NPUW_FOLD", "NO"});
    update_config(config, {"NPUW_LLM", "YES"});
    update_config(config, {"NPUW_WHISPER", "YES"});
    rename_key(config, "WHISPER_EOS_TOKEN", "NPUW_WHISPER_EOS_TOKEN");
    rename_key(config, "WHISPER_DECOMPOSE_SDPA", "NPUW_WHISPER_DECOMPOSE_SDPA");

    update_config(config, {"NPUW_LLM_BATCH_DIM", kv_pos.batch});
    update_config(config, {"NPUW_LLM_SEQ_LEN_DIM", kv_pos.seq_len});

    update_config(config, {"NPUW_LLM_MAX_PROMPT_LEN", kv_desc.max_prompt_len});
    update_config(config, {"NPUW_LLM_MIN_RESPONSE_LEN", kv_desc.min_response_len});

    // To disable chunking
    update_config(config, {"NPUW_LLM_PREFILL_HINT", "STATIC"});
}

void update_npu_config_text_embedding(ov::AnyMap& config,
                                      const ov::genai::utils::KVAxesPosition& kv_pos,
                                      const ov::genai::utils::KVDesc& kv_desc) {
    update_config(config, {"NPU_USE_NPUW", "YES"});
    update_config(config, {"NPUW_LLM", "YES"});
    update_config(config, {"NPUW_LLM_BATCH_DIM", kv_pos.batch});
    update_config(config, {"NPUW_LLM_SEQ_LEN_DIM", kv_pos.seq_len});

    update_config(config, {"NPUW_LLM_MAX_PROMPT_LEN", kv_desc.max_prompt_len});
    update_config(config, {"NPUW_LLM_MIN_RESPONSE_LEN", kv_desc.min_response_len});
    update_config(config, {"NPUW_LLM_SHARED_HEAD", "NO"});

    update_config(config, {"NPUW_TEXT_EMBED", "YES"});
}

inline bool is_paged_attention_available() {
#if defined(OPENVINO_ARCH_X86_64) || (defined(OPENVINO_ARCH_ARM64) && defined(HAVE_SVE))
    return true;
#else
    return false;
#endif
}

} // anonymous

namespace ov {
namespace genai {
namespace utils {

enum class ModelType { Default, Whisper, TextEmbedding, TextRerank };

Tensor init_attention_mask(const Tensor& input_ids) {
    auto shape = input_ids.get_shape();
    auto attention_mask = ov::Tensor{ov::element::i64, shape};
    std::fill_n(attention_mask.data<int64_t>(), shape[0] * shape[1], 1);
    return attention_mask;
}

/**
 * Initializes position ids based on attention mask and starting position
 */
void initialize_position_ids(ov::Tensor& position_ids, const ov::Tensor& attention_mask, int64_t start_pos) {
    OPENVINO_ASSERT(position_ids.get_element_type() == ov::element::i64,
                    "position_ids tensor element type should be an i64");
    OPENVINO_ASSERT(position_ids.get_shape().size() == 2,
                    "position_ids tensor should of rank 2 with shape [batch_size, seq_len]");
    OPENVINO_ASSERT(attention_mask.get_element_type() == ov::element::i64,
                    "attention_mask tensor element type should be an i64");
    OPENVINO_ASSERT(attention_mask.get_shape().size() == 2,
                    "attention_mask tensor should of rank 2 with shape [batch_size, seq_len]");

    const size_t batch_size = attention_mask.get_shape()[0];
    const size_t seq_length = attention_mask.get_shape()[1];

    const int64_t* attention_mask_data = attention_mask.data<int64_t>();
    int64_t* position_ids_data = position_ids.data<int64_t>();

    for (size_t batch = 0; batch < batch_size; batch++) {
        size_t sum = start_pos;
        for (size_t i = 0; i < seq_length; i++) {
            const size_t element_offset = batch * seq_length + i;
            position_ids_data[element_offset] = sum;
            if (attention_mask_data[element_offset] == 1) {
                sum += 1;
            }
        }
    }
}

ov::genai::StreamerVariant get_streamer_from_map(const ov::AnyMap& config_map) {
    ov::genai::StreamerVariant streamer = std::monostate();

    if (config_map.count(STREAMER_ARG_NAME)) {
        auto any_val = config_map.at(STREAMER_ARG_NAME);
        if (any_val.is<std::shared_ptr<ov::genai::StreamerBase>>()) {
            streamer = any_val.as<std::shared_ptr<ov::genai::StreamerBase>>();
        } else if (any_val.is<std::function<StreamingStatus(std::string)>>()) {
            streamer = any_val.as<std::function<StreamingStatus(std::string)>>();
        }
    }
    return streamer;
}

ov::genai::OmniSpeechStreamerVariant get_speech_streamer_from_map(const ov::AnyMap& config_map) {
    ov::genai::OmniSpeechStreamerVariant streamer = std::monostate();

    if (config_map.count(SPEECH_STREAMER_ARG_NAME)) {
        auto any_val = config_map.at(SPEECH_STREAMER_ARG_NAME);
        if (any_val.is<std::shared_ptr<ov::genai::OmniSpeechStreamerBase>>()) {
            streamer = any_val.as<std::shared_ptr<ov::genai::OmniSpeechStreamerBase>>();
        } else if (any_val.is<std::function<StreamingStatus(const ov::Tensor&)>>()) {
            streamer = any_val.as<std::function<StreamingStatus(const ov::Tensor&)>>();
        }
    }
    return streamer;
}

std::shared_ptr<StreamerBase> create_streamer(StreamerVariant streamer, Tokenizer tokenizer) {
    return std::visit(overloaded{
        [](std::monostate) -> std::shared_ptr<StreamerBase> {
            return nullptr;
        },
        [](const std::shared_ptr<StreamerBase>& streamer) {
            return streamer;
        },
        [&tokenizer = tokenizer](const std::function<bool(std::string)>& streamer) -> std::shared_ptr<StreamerBase> {
            return std::make_unique<TextStreamer>(tokenizer, streamer);
        },
        [&tokenizer = tokenizer](const std::function<ov::genai::StreamingStatus(std::string)>& streamer) -> std::shared_ptr<StreamerBase> {
            return std::make_unique<TextStreamer>(tokenizer, streamer);
        }
    }, streamer);
}

ov::genai::OptionalGenerationConfig get_config_from_map(const ov::AnyMap& config_map) {
    if (config_map.count(CONFIG_ARG_NAME))
        return config_map.at(CONFIG_ARG_NAME).as<ov::genai::GenerationConfig>();
    else
        return std::nullopt;
}

bool is_npu_requested(const std::string& device, const ov::AnyMap& properties) {
    if (device == "NPU") {
        return true;
    }

    auto draft_model_descr = get_draft_model_from_config(properties);
    if (draft_model_descr.model != nullptr) {
        return draft_model_descr.device == "NPU";
    }

    return false;
}

void set_config_default(ov::AnyMap& config, const std::string& key, ov::Any value) {
    if (config.count(key) == 0) {
        config.emplace(key, std::move(value));
    }
}

bool is_property_enabled(const ov::AnyMap& config, const std::string& name) {
    constexpr const char* yes = "YES";
    constexpr const char* no = "NO";

    auto it = config.find(name);
    if (it == config.end()) {
        return false;
    }

    const ov::Any& value = it->second;
    if (value.is<bool>()) {
        return value.as<bool>();
    }

    if (value.is<std::string>()) {
        const std::string str_value = value.as<std::string>();
        if (str_value == yes) {
            return true;
        }
        if (str_value == no) {
            return false;
        }

        OPENVINO_THROW("'", name, "' must be '", yes, "' or '", no, "', got '", str_value, "'");
    }

    OPENVINO_THROW("'", name, "' must be bool or string, got type: ", value.type_info().name());
}

bool is_npuw_enabled(const ov::AnyMap& config) {
    return is_property_enabled(config, "NPU_USE_NPUW");
}

ov::genai::TokenizedInputs subtract_chat_tokenized_inputs(const ov::genai::TokenizedInputs& minuend, const ov::genai::TokenizedInputs& subtrahend) {
    auto minuend_size = minuend.input_ids.get_size();
    auto subtrahend_size = subtrahend.input_ids.get_size();
    ov::Shape new_shape{1, minuend_size - subtrahend_size};

    ov::Tensor new_input_ids(ov::element::i64, new_shape);
    auto data_ptr = minuend.input_ids.data<int64_t>();
    std::copy(data_ptr + subtrahend_size, data_ptr + minuend_size, new_input_ids.data<int64_t>());

    ov::Tensor new_attention_mask(ov::element::i64, new_shape);
    std::fill_n(new_attention_mask.data<int64_t>(), new_shape[1], 1);

    return {new_input_ids, new_attention_mask};
}

namespace {

bool has_op_with_type(const std::shared_ptr<const ov::Model>& function, const std::string& type_name) {
    for (const auto& op : function->get_ops()) {
        if (op->get_type_name() == type_name) {
            return true;
        }
    }
    return false;
}

}  // namespace

std::tuple<std::shared_ptr<ov::Node>, int64_t> find_llm_matmul(const std::shared_ptr<ov::Model>& model) {
    // Prefer the output explicitly named "logits". Most models expose it as output(0), but some
    // (e.g. the MTP draft, whose lm_head is grafted on after export) keep "last_hidden_state" at
    // output(0) and append "logits" as a later result. Falling back to output(0) preserves the
    // original behavior for models that do not name their logits output.
    ov::Output<ov::Node> logits_output = model->output(0);
    for (const auto& output : model->outputs()) {
        if (output.get_names().count("logits") > 0) {
            logits_output = output;
            break;
        }
    }
    auto last_node = logits_output.get_node()->input_value(0).get_node_shared_ptr();
    if (ov::as_type_ptr<ov::op::v0::Concat>(last_node) &&
        last_node->get_rt_info().count(gguf_utils::LOGITS_VOCAB_EXTENSION))
        last_node = last_node->input_value(0).get_node_shared_ptr();
    std::shared_ptr<ov::Node> matmul = ov::as_type_ptr<ov::op::v0::MatMul>(last_node);

    // in case of PA all tokens are moved to batch dimension and we have to slice / gather accordingly
    const bool pa_based_model = has_op_with_type(model, "PagedAttentionExtension")
        || has_op_with_type(model, "PagedSparseAttention");

    int64_t slice_gather_dim = pa_based_model ? 0 : 1;

    // There are several patterns for matmul we are looking for:
    // Matmul -> Result
    // Matmul -> Add -> Result
    // Matmul -> Transpose -> Result
    // MatMul -> Divide -> Tanh -> Multiply -> Result
    // MatMul -> Multiply -> Divide -> Tanh -> Multiply -> Result
    if (!matmul) {
        if (auto add = ov::as_type_ptr<ov::op::v1::Add>(last_node)) {
            matmul = ov::as_type_ptr<ov::op::v0::MatMul>(add->input_value(0).get_node_shared_ptr());
        } else if (auto transpose = ov::as_type_ptr<ov::op::v1::Transpose>(last_node)) {
            auto order = ov::as_type_ptr<ov::op::v0::Constant>(transpose->input_value(1).get_node_shared_ptr());
            OPENVINO_ASSERT(order, "Transpose after the LLM head must have a constant order.");
            const auto order_values = order->get_axis_vector_val();
            OPENVINO_ASSERT(static_cast<size_t>(slice_gather_dim) < order_values.size(),
                            "Transpose after the LLM head permutes ", order_values.size(),
                            " axes, which does not cover axis ", slice_gather_dim, ".");
            matmul = ov::as_type_ptr<ov::op::v0::MatMul>(transpose->input_value(0).get_node_shared_ptr());
            slice_gather_dim = order_values[slice_gather_dim];
        } else if (auto multiply = ov::as_type_ptr<ov::op::v1::Multiply>(last_node)) {
            if (auto tanh = ov::as_type_ptr<ov::op::v0::Tanh>(multiply->input_value(0).get_node_shared_ptr())) {
                if (auto divide = ov::as_type_ptr<ov::op::v1::Divide>(tanh->input_value(0).get_node_shared_ptr())) {
                    auto divide_input = divide->input_value(0).get_node_shared_ptr();
                    matmul = as_type_ptr<ov::op::v0::MatMul>(divide_input);
                    if (!matmul) {
                        if (auto scale_multiply = ov::as_type_ptr<ov::op::v1::Multiply>(divide_input)) {
                            matmul = as_type_ptr<ov::op::v0::MatMul>(scale_multiply->input_value(0).get_node_shared_ptr());
                        }
                    }
                }
            }
        }
    }
    return std::make_tuple(matmul, slice_gather_dim);
}

std::shared_ptr<ov::Node> last_token_pooling(const ov::Output<ov::Node>& hidden_states,
                                             const ov::Output<ov::Node>& attention_mask,
                                             bool left_padding) {
    auto axis_1 = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{1});

    // shortcut for left padding. We can slice last token directly
    if (left_padding) {
        auto start = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{-1});
        auto stop = std::make_shared<ov::op::v0::Constant>(ov::element::i64,
                                                           ov::Shape{1},
                                                           std::vector<int64_t>{std::numeric_limits<int64_t>::max()});
        auto step = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{1});
        auto slice = std::make_shared<ov::op::v8::Slice>(hidden_states, start, stop, step, axis_1);
        return std::make_shared<ov::op::v15::Squeeze>(slice, axis_1);
    }

    auto reduce_sum = std::make_shared<ov::op::v1::ReduceSum>(attention_mask, axis_1);
    auto subtract_1 = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{1});
    auto subtract = std::make_shared<ov::op::v1::Subtract>(reduce_sum, subtract_1);

    return std::make_shared<ov::op::v8::Gather>(hidden_states, subtract, axis_1, 1);
}

void apply_slice_before_matmul_transformation(std::shared_ptr<ov::Model> model) {
    std::shared_ptr<ov::Node> matmul = nullptr;
    int64_t slice_gather_dim = -1;
    std::tie(matmul, slice_gather_dim) = find_llm_matmul(model);

    if (matmul && matmul->input(0).get_partial_shape().rank().get_length() == 3) {
        auto start = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{-1});
        auto stop = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{-2});
        auto step = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{-1});
        auto axis = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{slice_gather_dim});
        auto slice = std::make_shared<ov::op::v8::Slice>(matmul->input_value(0), start, stop, step, axis);
        matmul->input(0).replace_source_output(slice);
    }
}

void apply_gather_before_matmul_transformation(std::shared_ptr<ov::Model> model) {
    std::shared_ptr<ov::Node> matmul = nullptr;
    int64_t slice_gather_dim = -1;
    std::tie(matmul, slice_gather_dim) = find_llm_matmul(model);

    if (matmul && matmul->input(0).get_partial_shape().rank().get_length() == 3) {
        auto indices = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{-1});
        indices->set_friendly_name("sampled_tokens_indices");
        indices->output(0).get_tensor().set_names({"sampled_tokens_indices"});
        auto axis = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{slice_gather_dim});
        auto gather = std::make_shared<ov::op::v8::Gather>(matmul->input_value(0), indices, axis);
        matmul->input(0).replace_source_output(gather);
        model->add_parameters({indices});
    }
}

ov::Core& singleton_core() {
    static ov::Core core;
    return core;
}


namespace {
bool is_gguf_model(const std::filesystem::path& file_path) {
    return file_path.extension() == ".gguf";
}

} // namespace

const std::string PER_MODEL_PROPERTIES = "MODEL_PROPERTIES";
const std::string FORWARDED_ADAPTERS_PROPERTY = "FORWARDED_ADAPTERS";

ov::AnyMap get_model_properties(const ov::AnyMap& properties, const std::string& model_role, const std::string& device) {
    ov::AnyMap result;
    for (const auto& property : properties) {
        // Ignore MODEL_PROPERTIES as they are used only within this function
        // to construct final properties map for a given model.
        // FORWARDED_ADAPTERS_PROPERTY is read by sub-model constructors and is meaningless for a plugin.
        if (property.first == PER_MODEL_PROPERTIES || property.first == FORWARDED_ADAPTERS_PROPERTY) {
            continue;
        }
        // When a concrete device is known, DEVICE_PROPERTIES[device] is
        // flattened below so it must not be re-forwarded to the plugin
        // (otherwise the plugin would re-overlay it on top of MODEL_PROPERTIES).
        if (!device.empty() && property.first == ov::device::properties.name()) {
            continue;
        }
        result.insert(property);
    }

    // Layer 2: DEVICE_PROPERTIES[device] over globals.
    if (!device.empty()) {
        auto dp_it = properties.find(ov::device::properties.name());
        if (dp_it != properties.end()) {
            const auto& dp_map = dp_it->second.as<ov::AnyMap>();
            auto dev_it = dp_map.find(device);
            if (dev_it != dp_map.end()) {
                for (const auto& property : dev_it->second.as<ov::AnyMap>()) {
                    result.insert_or_assign(property.first, property.second);
                }
            }
        }
    }

    // Layer 3: MODEL_PROPERTIES[role] wins over everything else.
    auto it = properties.find(PER_MODEL_PROPERTIES);
    if (it == properties.end()) {
        return result;
    }
    const auto& model_map = it->second.as<ov::AnyMap>();
    auto role_it = model_map.find(model_role);
    if (role_it == model_map.end()) {
        return result;
    }
    for (const auto& property : role_it->second.as<ov::AnyMap>()) {
        result.insert_or_assign(property.first, property.second);
    }
    return result;
}

std::optional<ov::Any> extract_language_model_property(ov::AnyMap& properties,
                                                       const std::string& device,
                                                       const std::string& name) {
    std::optional<ov::Any> value;
    auto pop = [&](ov::AnyMap& map) {
        auto it = map.find(name);
        if (it == map.end()) {
            return false;
        }
        // Defer parsing (and any file I/O) until the winning override is known.
        value = std::move(it->second);
        map.erase(it);
        return true;
    };

    auto pop_overlay = [&](const std::string& key, const std::string& scope = {}) {
        auto it = properties.find(key);
        if (it == properties.end()) {
            return;
        }
        auto overlay = it->second.as<ov::AnyMap>();
        if (scope.empty()) {
            if (!pop(overlay)) {
                return;
            }
        } else {
            auto entry = overlay.find(scope);
            if (entry == overlay.end()) {
                return;
            }
            auto scoped = entry->second.as<ov::AnyMap>();
            if (!pop(scoped)) {
                return;
            }
            if (scoped.empty()) {
                overlay.erase(entry);
            } else {
                entry->second = std::move(scoped);
            }
        }
        if (overlay.empty()) {
            properties.erase(it);
        } else {
            it->second = std::move(overlay);
        }
    };

    pop(properties);
    if (!device.empty()) {
        pop_overlay(ov::device::properties.name(), device);
        pop_overlay(std::string(ov::device::properties.name()) + "_" + device);
    }
    pop_overlay(PER_MODEL_PROPERTIES, "language_model");
    return value;
}

void strip_sampler_num_threads(ov::AnyMap& properties,
                               const std::string& device,
                               std::optional<size_t>& sampler_num_threads) {
    if (auto value = extract_language_model_property(properties, device, "sampler_num_threads")) {
        sampler_num_threads = value->as<size_t>();
    }
    OPENVINO_ASSERT(!sampler_num_threads || *sampler_num_threads > 0, "sampler_num_threads must be greater than zero");
}

std::pair<ov::AnyMap, bool> extract_gguf_properties(const ov::AnyMap& external_properties) {
    bool enable_save_ov_model = false;
    ov::AnyMap properties = external_properties;

    auto it = properties.find(ov::genai::enable_save_ov_model.name());
    if (it != properties.end()) {
        enable_save_ov_model = it->second.as<bool>();
        properties.erase(it);
    }

    return {properties, enable_save_ov_model};
}

void save_openvino_model(const std::shared_ptr<ov::Model>& model, const std::string& save_path, bool compress_to_fp16) {
    try {
        auto serialize_start_time = std::chrono::high_resolution_clock::now();
        ov::save_model(model, save_path, compress_to_fp16);
        auto serialize_finish_time = std::chrono::high_resolution_clock::now();
        auto serialize_duration = std::chrono::duration_cast<std::chrono::milliseconds>(serialize_finish_time - serialize_start_time).count();
        std::stringstream ss;
        ss << "Save generated OpenVINO model to: " << save_path << " done. Time: " << serialize_duration << " ms";
        ov::genai::utils::print_gguf_debug_info(ss.str());
    }
    catch (const ov::Exception& e) {
        OPENVINO_THROW("Exception during model serialization ", e.what(), ", user can disable it by setting 'ov::genai::enable_save_ov_model' property to false");
    }
}

std::shared_ptr<ov::Model> read_model(const std::filesystem::path& model_dir,
                                      const ov::AnyMap& properties,
                                      const ExtensionList& frontend_extensions) {
    const auto gguf_props = gguf_utils::extract_gguf_properties(properties);
    const ov::AnyMap& filtered_properties = gguf_props.rest;
    if (is_gguf_model(model_dir)) {
        return gguf_utils::read_gguf_model(model_dir, gguf_props, frontend_extensions);
    } else {
        std::filesystem::path model_path = model_dir;

        if (std::filesystem::exists(model_dir / "openvino_model.xml")) {
            model_path = model_dir / "openvino_model.xml";
        } else if (std::filesystem::exists(model_dir / "openvino_language_model.xml")) {
            model_path = model_path / "openvino_language_model.xml";
        } else {
            OPENVINO_THROW("Could not find a model in the directory '", model_dir, "'");
        }

        auto model = singleton_core().read_model(model_path, {}, filtered_properties);
        // The IR frontend records the weights file in rt_info only if its weights provider knows the file path. Device
        // plugins use it when they read weights from the file at compile time (e.g. GPU MoE offloading with
        // OFFLOAD_RATIO, weightless cache), so users don't have to pass the WEIGHTS_PATH property.
        if (!model->has_rt_info("__weights_path")) {
            const auto weights_path = std::filesystem::path(model_path).replace_extension(".bin");
            if (std::filesystem::exists(weights_path)) {
                model->get_rt_info()["__weights_path"] = weights_path.string();
            }
        }
        return model;
    }
}

size_t get_first_history_difference(const ov::Tensor& encoded_history, const std::vector<int64_t> tokenized_history) {
    size_t idx = 0;
    auto encoded_history_data = encoded_history.data<int64_t>();
    while(idx < encoded_history.get_size() && idx < tokenized_history.size()) {
        if (encoded_history_data[idx] != tokenized_history[idx])
            break;
        idx++;
    }

    return idx;
}


bool has_linear_attention_states(const std::shared_ptr<ov::Model>& model) {
    return get_cache_types(*model).has_linear();
}

CacheTypes get_cache_types(const ov::Model& model) {
    // "ReadValue" node is cache representation in stateful model
    const std::string state_node_type_name = std::string(ov::op::v6::ReadValue::get_type_info_static().name);
    CacheTypes cache_types;
    if (gguf_utils::has_gguf_recurrent_states(model)) {
        cache_types.add_linear();
    }

    for (const auto& op : model.get_ops()) {
        // check input size, as in LoRA adapters case it could be 0
        if (op->get_type_name() != state_node_type_name || op->get_input_size() < 1) {
            continue;
        }

        // Shape example: [-1,4,0,64]
        auto shape = op->get_input_partial_shape(0);
        if (shape.rank().is_dynamic()) {
            continue;
        }
        const auto rank = shape.rank().get_length();
        size_t dynamic_axis_count = 0, zero_axis_count = 0;
        for (size_t i = 0; i < rank; i++) {
            dynamic_axis_count += shape[i].is_dynamic() ? 1 : 0;
            zero_axis_count += shape[i] == 0 ? 1 : 0;
        }

        if (rank == 4 && dynamic_axis_count == 1 && zero_axis_count == 1) {
            cache_types.add_kvcache();
        } else if (
            (rank == 3 && dynamic_axis_count == 1)  // conv state
            || (rank == 4 && dynamic_axis_count == 1 && zero_axis_count == 0)  // ssm state
        ) {
            cache_types.add_linear();
        }
    }

    return cache_types;
}


KVAxesPosition get_kv_axes_pos(std::shared_ptr<const ov::Model> model) {
    // sequence length axis in key/values tensors, for most cases [BATCH_SIZE, num_kv_heads, seq_len, head_size],
    // therefore usually seq_length_axis = 2 and batch = 0
    KVAxesPosition kv_pos { 0u, 2u };

    // "ReadValue" node is KV cache representation in stateful model
    const std::string kv_node_type_name = std::string(ov::op::v6::ReadValue::get_type_info_static().name);

    for (const auto& op : model->get_ops()) {
        // check input size, as in LoRA adapters case it could be 0
        if (op->get_type_name() != kv_node_type_name || op->get_input_size() < 1) {
            continue;
        }

        // Shape example: [-1,4,0,64]
        auto shape = op->get_input_partial_shape(0);
        if (shape.rank().is_dynamic() || shape.rank().get_length() != 4) {
            // kv cache should have 4 dimensions
            continue;
        }

        KVAxesPosition candidate = kv_pos;
        bool has_seq_len_axis = false;
        for (size_t i = 0; i < shape.rank().get_length(); i++) {
            // Find axis = 0. This would be sequence length axis.
            if (shape[i] == 0) {
                candidate.seq_len = i;
                has_seq_len_axis = true;
            } else if (shape[i].is_dynamic()) {
                // Dynamic axis is a batch
                candidate.batch = i;
            }
        }
        if (!has_seq_len_axis) {
            // Rank-4 state without zero-length axis is a linear attention (ssm) state, not a KV cache
            continue;
        }
        kv_pos = candidate;
        break;
    }

    return kv_pos;
}

void trim_kv_cache(ov::InferRequest request, CacheState& cache_state, std::optional<AdapterController> adapter_controller) {
    if (cache_state.needs_reset()) {
        if (adapter_controller) {
            for(auto& state: request.query_state()) {
                if(!adapter_controller->has_state_name(state.get_name())) {
                    state.reset();
                }
            }
        } else {
            request.reset_state();
        }

        cache_state.reset_state();
        return;
    }

    // nothing to trim in this case
    if (cache_state.num_tokens_to_trim == 0)
        return;

    OPENVINO_ASSERT(!cache_state.has_linear(),
                    "Model with linear state reached partial trim path, which is only valid for pure KV cache models.");

    auto states = request.query_state();
    OPENVINO_ASSERT(states.size() > 0, "Request contains no states.");

    for (auto& state : states) {
        if(adapter_controller && adapter_controller->has_state_name(state.get_name()))
            continue;

        ov::Tensor old_tensor = state.get_state();
        // [BATCH_SIZE, num_kv_heads, seq_len, head_size]
        auto shape = old_tensor.get_shape();
        OPENVINO_ASSERT(shape[cache_state.seq_length_axis] >= cache_state.num_tokens_to_trim,
                        "trim_kv_cache: requested to trim ", cache_state.num_tokens_to_trim,
                        " tokens, but cached sequence length is ", shape[cache_state.seq_length_axis],
                        " for state '", state.get_name(), "'.");
        shape[cache_state.seq_length_axis] -= cache_state.num_tokens_to_trim;

        ov::Coordinate new_shape_begin{0, 0, 0, 0};
        ov::Coordinate new_shape_end{shape};

        auto trimmed_tensor = ov::Tensor(old_tensor, new_shape_begin, new_shape_end);

        ov::Tensor new_tensor(old_tensor.get_element_type(), shape);
        trimmed_tensor.copy_to(new_tensor);

        state.set_state(new_tensor);
    }
}

ov::Tensor push_front_inputs(const ov::Tensor& base_tensor, int64_t add_to_front) {
    ov::Tensor new_tensor = ov::Tensor{ov::element::i64, {base_tensor.get_shape().at(0), base_tensor.get_shape().at(1) + 1}};
    auto new_tensor_data = new_tensor.data<int64_t>();
    new_tensor_data[0] = add_to_front;
    std::copy_n(base_tensor.data<int64_t>(), base_tensor.get_size(), new_tensor_data + 1);
    return new_tensor;
}

bool env_setup_for_print_debug_info() {
    // Specify the name of the environment variable
    const char* env_var_name = "OPENVINO_LOG_LEVEL";
    const char* env_var_value = std::getenv(env_var_name);
    // Check if the environment variable was found
    return (env_var_value != nullptr && atoi(env_var_value) > static_cast<int>(ov::log::Level::WARNING));
}

void print_compiled_model_properties(ov::CompiledModel& compiled_Model, const char* model_title) {
    if (!env_setup_for_print_debug_info()) {
        return;
    }
    // output of the actual settings that the device selected
    auto supported_properties = compiled_Model.get_property(ov::supported_properties);
    std::cout << "Model: " << model_title << std::endl;
    for (const auto& cfg : supported_properties) {
        if (cfg == ov::supported_properties)
            continue;
        ov::Any prop;
        try {
            prop = compiled_Model.get_property(cfg);
        } catch (const ov::Exception&) {
            continue;  // NPU: Unsupported configuration key: EXECUTION_MODE_HINT. Ticket 172485
        }
        if (cfg == ov::device::properties) {
            auto devices_properties = prop.as<ov::AnyMap>();
            for (auto& item : devices_properties) {
                std::cout << "  " << item.first << ": " << std::endl;
                for (auto& item2 : item.second.as<ov::AnyMap>()) {
                    std::cout << "    " << item2.first << ": " << item2.second.as<std::string>() << std::endl;
                }
            }
        } else {
            std::cout << "  " << cfg << ": " << prop.as<std::string>() << std::endl;
        }
    }

    std::vector<std::string> exeTargets;
    exeTargets = compiled_Model.get_property(ov::execution_devices);
    std::cout << "EXECUTION_DEVICES:" << std::endl;
    for (const auto& device : exeTargets) {
        std::string full_name;
        try {
            full_name = singleton_core().get_property(device, ov::device::full_name);
        } catch (const ov::Exception&) {
            continue;  // NPU: No available devices. Ticket 172485
        }
        std::cout << " " << device << ": " << full_name << std::endl;
    }
}

void print_gguf_debug_info(const std::string &debug_info) {
    if (!env_setup_for_print_debug_info()) {
        return;
    }
    std::cout << "[GGUF Reader]: " << debug_info << std::endl;
}

void print_scheduler_config_info(const SchedulerConfig &scheduler_config) {
    if (!env_setup_for_print_debug_info()) {
        return;
    }

    std::cout << scheduler_config.to_string() << std::endl;
}

void import_npu_model(ov::CompiledModel& compiled,
                      KVDesc& kv_desc,
                      const ov::AnyMap& config,
                      const std::string& blob_path) {
    if (!std::filesystem::exists(blob_path)) {
        OPENVINO_THROW("Blob file is not found at: " + blob_path);
    }
    std::ifstream fin(blob_path, std::ios::in | std::ios::binary);
    if (!fin.is_open()) {
        OPENVINO_THROW("Blob file can't be opened: " + blob_path);
    }
    compiled = ov::genai::utils::singleton_core().import_model(fin, "NPU", config);
    kv_desc.max_prompt_len = compiled.get_property("NPUW_LLM_MAX_PROMPT_LEN").as<uint32_t>();
    kv_desc.min_response_len = compiled.get_property("NPUW_LLM_MIN_RESPONSE_LEN").as<uint32_t>();
}

void export_npu_model(ov::CompiledModel& compiled, const std::string& blob_path) {
    // Check the path is full
    const int EXT_SIZE = 5;  // ".blob"
    if (blob_path.size() < EXT_SIZE) {
        OPENVINO_THROW("Please provide a full path to blob file in BLOB_PATH: " + blob_path);
    }
    if (strncmp(&blob_path[blob_path.size() - EXT_SIZE], ".blob", EXT_SIZE) != 0) {
        OPENVINO_THROW("Please provide a full path to blob file in BLOB_PATH: " + blob_path);
    }
    std::ofstream fout(blob_path, std::ios::out | std::ios::binary);
    if (!fout.is_open()) {
        OPENVINO_THROW("Blob file can't be exported to: " + blob_path);
    }
    compiled.export_model(fout);
}

void get_npu_model_config(ov::AnyMap& properties,
                          const KVAxesPosition& kv_pos,
                          KVDesc& kv_desc,
                          const bool is_whisper) {
    if (is_whisper) {
        kv_desc.max_prompt_len = pop_int_and_cast(properties, "MAX_PROMPT_LEN").value_or(4u);
        // kvcache size for Whisper = 448u (MAX_PROMPT_LEN + MIN_RESPONSE_LEN)
        kv_desc.min_response_len = pop_int_and_cast(properties, "MIN_RESPONSE_LEN").value_or(444u);
        update_npu_config_whisper(properties, kv_pos, kv_desc);
    } else {
        kv_desc.max_prompt_len = pop_int_and_cast(properties, "MAX_PROMPT_LEN").value_or(1024u);
        kv_desc.min_response_len = pop_int_and_cast(properties, "MIN_RESPONSE_LEN").value_or(128u);
        update_npu_config(properties, kv_pos, kv_desc);
    }
}

void get_npu_text_embedding_config(ov::AnyMap& properties,
                                   const KVAxesPosition& kv_pos,
                                   KVDesc& kv_desc,
                                   const TextEmbeddingPipeline::Config& text_embed_config) {
    if (text_embed_config.max_length.has_value()) {
        kv_desc.max_prompt_len = text_embed_config.max_length.value();
    } else {
        kv_desc.max_prompt_len = pop_int_and_cast(properties, "MAX_PROMPT_LEN").value_or(1024u);
    }
    kv_desc.min_response_len = kv_desc.max_prompt_len;
    update_npu_config_text_embedding(properties, kv_pos, kv_desc);
}

void get_npu_text_rerank_config(ov::AnyMap& properties,
                                const KVAxesPosition& kv_pos,
                                KVDesc& kv_desc,
                                const TextRerankPipeline::Config& text_rerank_config) {
    const auto max_length = static_cast<uint32_t>(text_rerank_config.max_length.value_or(1024u));
    kv_desc.max_prompt_len = pop_int_and_cast(properties, "MAX_PROMPT_LEN").value_or(max_length);
    // A reranker only prefills, so it needs no response window.
    kv_desc.min_response_len = pop_int_and_cast(properties, "MIN_RESPONSE_LEN").value_or(0u);
    update_npu_config(properties, kv_pos, kv_desc);
    update_config(properties, {"NPUW_TEXT_RERANK", "YES"});
}

std::pair<ov::CompiledModel, KVDesc> compile_decoder_for_npu_impl(const std::shared_ptr<ov::Model>& model,
                                                                  const ov::AnyMap& config,
                                                                  const KVAxesPosition& kv_pos,
                                                                  ModelType model_type,
                                                                  const TextEmbeddingPipeline::Config& text_embed_config = {},
                                                                  const TextRerankPipeline::Config& text_rerank_config = {}) {
    ov::CompiledModel compiled;
    ov::AnyMap properties = config;
    KVDesc kv_desc;

    auto blob_path = pop_or_default(properties, "BLOB_PATH", std::string{});
    const auto export_blob = pop_or_default(properties, "EXPORT_BLOB", false);
    const bool do_import = (!blob_path.empty() && !export_blob);

    if (do_import) {
        import_npu_model(compiled, kv_desc, properties, blob_path);
    } else {
        switch (model_type) {
        case ModelType::TextEmbedding:
            get_npu_text_embedding_config(properties, kv_pos, kv_desc, text_embed_config);
            break;
        case ModelType::TextRerank:
            get_npu_text_rerank_config(properties, kv_pos, kv_desc, text_rerank_config);
            break;
        case ModelType::Whisper:
            get_npu_model_config(properties, kv_pos, kv_desc, true);
            break;
        case ModelType::Default:
        default:
            get_npu_model_config(properties, kv_pos, kv_desc, false);
            break;
        }

        compiled = ov::genai::utils::singleton_core().compile_model(model, "NPU", properties);
        // Also export compiled model if required
        if (export_blob) {
            if (blob_path.empty()) {
                blob_path = "openvino_model.blob";
            }
            export_npu_model(compiled, blob_path);
        }
    }

    return {compiled, kv_desc};
}

std::pair<ov::CompiledModel, KVDesc> compile_decoder_for_npu(const std::shared_ptr<ov::Model>& model,
                                                             const ov::AnyMap& config,
                                                             const KVAxesPosition& kv_pos,
                                                             const bool is_whisper) {
    return compile_decoder_for_npu_impl(model, config, kv_pos, is_whisper ? ModelType::Whisper : ModelType::Default);
}

std::pair<ov::CompiledModel, KVDesc> compile_decoder_for_npu_text_embedding(const std::shared_ptr<ov::Model>& model,
                                                                            const ov::AnyMap& config,
                                                                            const KVAxesPosition& kv_pos,
                                                                            const TextEmbeddingPipeline::Config& text_embed_config) {
    return compile_decoder_for_npu_impl(model, config, kv_pos, ModelType::TextEmbedding, text_embed_config);
}

std::pair<ov::CompiledModel, KVDesc> compile_decoder_for_npu_text_rerank(const std::shared_ptr<ov::Model>& model,
                                                                         const ov::AnyMap& config,
                                                                         const KVAxesPosition& kv_pos,
                                                                         const TextRerankPipeline::Config& text_rerank_config) {
    return compile_decoder_for_npu_impl(model, config, kv_pos, ModelType::TextRerank, {}, text_rerank_config);
}

ov::CompiledModel compile_kokoro_for_npu_speech_generation(const std::filesystem::path& model_path,
                                                           const ov::AnyMap& properties,
                                                           size_t static_input_ids_length) {
    auto& core = singleton_core();
    auto model = core.read_model(model_path, {}, properties);

    std::map<std::string, ov::PartialShape> static_shapes;
    if (model->inputs().size() >= 1) {
        static_shapes.emplace(model->input(0).get_any_name(),
                              ov::PartialShape{1, static_cast<int64_t>(static_input_ids_length)});
    }
    if (model->inputs().size() >= 2) {
        static_shapes.emplace(model->input(1).get_any_name(), ov::PartialShape{1, 256});
    }
    if (model->inputs().size() >= 3) {
        static_shapes.emplace(model->input(2).get_any_name(), ov::PartialShape{1});
    }

    if (!static_shapes.empty()) {
        model->reshape(static_shapes);
    }

    ov::AnyMap compile_properties = properties;

    set_config_default(compile_properties, "NPU_USE_NPUW", std::string{"YES"});
    if (is_npuw_enabled(compile_properties)) {
        set_config_default(compile_properties, "NPUW_DEVICES", std::string{"NPU,CPU"});
        set_config_default(compile_properties, "NPUW_KOKORO", std::string{"YES"});

        OPENVINO_ASSERT(!(compile_properties.count("CACHE_DIR") > 0 && compile_properties.count("NPUW_CACHE_DIR") > 0),
                        "Both CACHE_DIR and NPUW_CACHE_DIR are set for Kokoro on NPU. "
                        "Please specify only one cache directory key.");

        auto it = compile_properties.find("CACHE_DIR");
        if (it != compile_properties.end()) {
            auto cache_dir_val = it->second;
            compile_properties.erase(it);
            set_config_default(compile_properties, "NPUW_CACHE_DIR", cache_dir_val);
            GENAI_INFO("Kokoro NPU: remapped CACHE_DIR to NPUW_CACHE_DIR");
        }
    }

    return core.compile_model(model, "NPU", compile_properties);
}

size_t get_npu_kv_cache_capacity(const ov::CompiledModel& compiled_model) {
    const size_t max_prompt_len = compiled_model.get_property("NPUW_LLM_MAX_PROMPT_LEN").as<uint32_t>();
    const size_t min_response_len = compiled_model.get_property("NPUW_LLM_MIN_RESPONSE_LEN").as<uint32_t>();
    // for proper support need to expose NPUW_LLM_MAX_GENERATION_TOKEN_LEN property in NPU model
    const size_t max_generation_token_len = 1u;

    OPENVINO_ASSERT(max_prompt_len + min_response_len >= max_generation_token_len,
                     "Invalid NPU KV-cache capacity: MAX_PROMPT_LEN + MIN_RESPONSE_LEN must be >= ",
                     max_generation_token_len, ", got ", max_prompt_len, " + ", min_response_len);

    return max_prompt_len + min_response_len - max_generation_token_len;
}

ov::element::Type get_compiled_kv_cache_precision(const ov::CompiledModel& compiled_model) {
    std::optional<ov::element::Type> kv_cache_precision;
    for (const auto& input : compiled_model.inputs()) {
        for (const auto& name : input.get_names()) {
            if (name.find("key_cache.") == 0 || name.find("value_cache.") == 0) {
                const ov::element::Type precision = input.get_element_type();
                OPENVINO_ASSERT(!kv_cache_precision || *kv_cache_precision == precision,
                                "Non-uniform KV cache precision across cache inputs is not supported: got ",
                                *kv_cache_precision,
                                " and ",
                                precision,
                                " for input '",
                                name,
                                "'");
                kv_cache_precision = precision;
                break;
            }
        }
    }
    OPENVINO_ASSERT(
        kv_cache_precision,
        "Compiled model does not expose key_cache/value_cache inputs required to determine KV cache precision");
    return *kv_cache_precision;
}

std::optional<ov::Any> pop_option(ov::AnyMap& config, const std::string& option_name) {
    if (auto it = config.find(option_name); it != config.end()) {
        std::optional<ov::Any> found = std::make_optional(it->second);
        config.erase(it);
        return found;
    }
    return std::nullopt;
}

const ModelsMap::mapped_type& get_model_weights_pair(const ModelsMap& models_map, const std::string& key) {
    auto it = models_map.find(key);
    if (it != models_map.end()) {
        return it->second;
    }
    OPENVINO_THROW("Model with key '", key, "' not found in models map.");
}

void validate_vlm_model_properties(const ov::AnyMap& properties) {
    static const std::vector<std::string> known_roles{
        "vision_embeddings",
        "text_embeddings",
        "text_embeddings_per_layer",
        "resampler",
        "vision_embeddings_merger",
        "vision_embeddings_pos",
        "vision_projection",
        "multi_modal_projector",
        "audio_encoder",
        "language_model",
        "ngram_embeddings",
        "depth_decoder",
        "audio_out_embeddings",
        "audio_decoder",
    };
    const auto it = properties.find(PER_MODEL_PROPERTIES);
    if (it == properties.end()) {
        return;
    }
    const auto& per_role = it->second.as<ov::AnyMap>();
    for (const auto& [role, _] : per_role) {
        OPENVINO_ASSERT(
            std::find(known_roles.begin(), known_roles.end(), role) != known_roles.end(),
            "Unknown sub-model role '", role, "' in MODEL_PROPERTIES. Known roles: ",
            []() {
                std::string s;
                for (const auto& r : known_roles) { s += (s.empty() ? "" : ", "); s += r; }
                return s;
            }());
    }
}

std::pair<ov::AnyMap, SchedulerConfig> extract_scheduler_config(const ov::AnyMap& properties, std::optional<SchedulerConfig> default_config) {
    ov::AnyMap plugin_config = properties;
    auto it = plugin_config.find(ov::genai::scheduler_config.name());
    SchedulerConfig scheduler_config;
    if (it != plugin_config.end()) {
        scheduler_config = it->second.as<SchedulerConfig>();
        plugin_config.erase(it);
    } else if (default_config.has_value()) {
        scheduler_config = *default_config;
    }
    scheduler_config.validate();
    return {plugin_config, scheduler_config};
};

SchedulerConfig get_latency_oriented_scheduler_config() {
    SchedulerConfig default_config;
    default_config.max_num_batched_tokens = std::numeric_limits<size_t>::max(); // don't limit total batch size
    default_config.enable_prefix_caching = true; // for better TTFT in chat scenarios
    return default_config;
}

bool explicitly_requires_paged_attention(const ov::AnyMap& properties, bool is_npu_requested) {
    auto attention_backend_it = properties.find("ATTENTION_BACKEND");

    if (properties.find(ov::genai::scheduler_config.name()) != properties.end() ||
        (attention_backend_it != properties.end() && attention_backend_it->second.as<std::string>() == PA_BACKEND)) {
        if (is_paged_attention_available()) {
            return true;
        } else {
            OPENVINO_THROW("Continuous batching backend requires PagedAttention operation support, which is available on x86_64 or ARM64 platforms only");
        }
    }

    if (properties.find(utils::DRAFT_MODEL_ARG_NAME) != properties.end() && !is_npu_requested) {
        if (attention_backend_it != properties.end() && attention_backend_it->second.as<std::string>() == SDPA_BACKEND) {
            return false;
        } else if (is_paged_attention_available()) {
            return true;
        } else {
            OPENVINO_THROW("Speculative decoding requires PagedAttention operation support on non-NPU devices, which is available on x86_64 or ARM64 platforms only");
        }
    }

    auto prompt_lookup_prop = properties.find(ov::genai::prompt_lookup.name());
    if (prompt_lookup_prop != properties.end() && prompt_lookup_prop->second.as<bool>() == true) {
        if (is_paged_attention_available()) {
            return true;
        } else {
            OPENVINO_THROW("Prompt lookup decoding requires PagedAttention operation support, which is available on x86_64 or ARM64 platforms only");
        }
    }
    return false;
}

void clear_false_prompt_lookup_from_config(ov::AnyMap& properties) {
    bool res = false;
    if (properties.find(ov::genai::prompt_lookup.name()) != properties.end()) {
        res = properties.at(ov::genai::prompt_lookup.name()).as<bool>();
        if (!res)
            properties.erase(ov::genai::prompt_lookup.name());
    }
}

std::pair<ov::AnyMap, std::string> extract_attention_backend(const ov::AnyMap& external_properties,
                                                             bool is_npu_requested) {
    std::string attention_backend = PA_BACKEND;
    ov::AnyMap properties = external_properties;

    auto it = properties.find("ATTENTION_BACKEND");
    if (it != properties.end()) {
        attention_backend = it->second.as<std::string>();
        OPENVINO_ASSERT(attention_backend == PA_BACKEND || attention_backend == SDPA_BACKEND,
            "Attention backend must be either '", PA_BACKEND, "' or '", SDPA_BACKEND, "', got '", attention_backend, "'");
        properties.erase(it);
    }

    if (explicitly_requires_paged_attention(external_properties, is_npu_requested)) {
        OPENVINO_ASSERT(attention_backend == PA_BACKEND,
            "User properties are conflicting: some of them requires PagedAttention backend, while 'ATTENTION_BACKEND' is set to 'SDPA'");
    }

    return {properties, attention_backend};
};

ExtensionList extract_extensions(ov::AnyMap& properties) {
    auto it = properties.find(EXTENSIONS_ARG_NAME);
    ExtensionList extensions = {};
    if (it != properties.end()) {
        extensions = it->second.as<ExtensionList>();
        properties.erase(it);
    }
    return extensions;
}

void extract_extensions_to_core(ov::AnyMap& properties) {
    extract_extensions_to_core(properties, false);
}

ExtensionList extract_extensions_to_core(ov::AnyMap& properties, bool gguf_frontend_registers_extensions_separately) {
    ExtensionList extensions = extract_extensions(properties);
#ifdef ENABLE_GGUF
    if (gguf_frontend_registers_extensions_separately) {
        extensions = resolve_gguf_extensions(extensions);
    }
#else
    (void)gguf_frontend_registers_extensions_separately;
#endif

    for (const auto& extension : extensions) {
        if (std::holds_alternative<std::filesystem::path>(extension)) {
            singleton_core().add_extension(std::get<std::filesystem::path>(extension));
        } else {
            const auto& object = std::get<std::shared_ptr<ov::Extension>>(extension);
#ifdef ENABLE_GGUF
            if (gguf_frontend_registers_extensions_separately && is_gguf_frontend_extension(object)) {
                continue;
            }
#endif
            singleton_core().add_extension(object);
        }
    }
    return extensions;
}

void log_attention_backend(const std::string& attention_backend) {
    GENAI_INFO("%s backend is enabled.", attention_backend.c_str());
}

void log_paged_attention_fallback(const ov::Exception& exception) {
    GENAI_INFO("Paged Attention backend initialization failed. Falling back to SDPA backend. "
                "Set ATTENTION_BACKEND=\"SDPA\" to skip Paged Attention initialization.");
    GENAI_DEBUG("Paged Attention backend initialization error: %s", exception.what());
}

void release_core_plugin(const std::string& device) {
    try {
        singleton_core().unload_plugin(device);
    } catch (const ov::Exception&) {
        // Note: in a theory it can throw an exception when 2 different pipelines are created from
        // different threads and then both of them unload plugin for 'device' from ov::Core
    }
}

ov::Tensor merge_text_and_image_embeddings_llava(const ov::Tensor& input_ids, ov::Tensor& text_embeds, const std::vector<ov::Tensor>& image_embeds, int64_t image_token_id) {
    auto text_embeds_shape = text_embeds.get_shape();
    size_t text_embeds_seq_length = text_embeds_shape[1];
    size_t hidden_size = text_embeds_shape[2];

    const int64_t* input_ids_data = input_ids.data<const int64_t>();
    int token_offset = text_embeds_seq_length - 1;
    auto text_embeds_data = text_embeds.data<float>();
    const float* text_embeds_end = text_embeds_data + text_embeds_seq_length * hidden_size;

    // Match retained image slots from the end so left-truncated images use their corresponding final embedding rows.
    for (auto image_embed_it = image_embeds.rbegin(); image_embed_it != image_embeds.rend(); ++image_embed_it) {
        for (; token_offset != -1; --token_offset) {
            if (input_ids_data[token_offset] == image_token_id) {
                break;
            }
        }
        if (token_offset == -1) {
            break;
        }
        int changed_token_offset = token_offset;
        for (; changed_token_offset != -1; --changed_token_offset) {
            if (input_ids_data[changed_token_offset] != image_token_id) {
                break;
            }
        }
        size_t n_tokens = std::min(image_embed_it->get_shape().at(1), size_t(token_offset - changed_token_offset));
        size_t n_floats = n_tokens * hidden_size;
        auto text_embeds_idx = text_embeds_data + (static_cast<size_t>(token_offset) + 1 - n_tokens) * hidden_size;
        OPENVINO_ASSERT(text_embeds_idx + n_floats <= text_embeds_end);
        std::copy_n(
            image_embed_it->data<const float>() + image_embed_it->get_size() - n_floats,
            n_floats,
            text_embeds_idx
        );
        token_offset -= static_cast<int>(n_tokens);
    }
    // text_embeds is bound to infer request that can be used by another thread after leaving embeddings calculation scope
    // so we need to return a copy to make sure data does not get corrupted
    ov::Tensor inputs_embeds(text_embeds.get_element_type(), text_embeds.get_shape());
    std::memcpy(inputs_embeds.data(), text_embeds.data(), text_embeds.get_byte_size());
    return inputs_embeds;
}

size_t get_available_gpu_memory(const std::string& device, size_t num_cache_tensors) {
    OPENVINO_ASSERT(device.find("GPU") != std::string::npos, "get_available_gpu_memory() is applicable for GPU only.");

    ov::Core core = utils::singleton_core();
    auto memory_statistics = core.get_property(device, ov::intel_gpu::memory_statistics);
    auto device_type = core.get_property(device, ov::device::type);

    // sum up all used device memory
    std::vector<std::string> device_memory_types = {"cl_mem", "usm_device"};
    size_t used_device_mem = 0;
    for (const auto& mem_type: device_memory_types) {
        used_device_mem += memory_statistics[mem_type];
    }

    if (device_type == ov::device::Type::INTEGRATED) {
        used_device_mem += memory_statistics["usm_host"];
    }

    // there could be unaccounted extra memory reserved by kernels, kept
    // in memory pools, etc
    // therefore, add a threshold to account for this
    float used_memory_threshold = 1.1;
    used_device_mem *= used_memory_threshold;

    // total device memory in bytes
    auto total_device_memory = core.get_property(device, ov::intel_gpu::device_total_mem_size);

    // max allocatable memory size on GPU
    auto max_alloc_memory_size = core.get_property(device, ov::intel_gpu::device_max_alloc_mem_size);

    // Total cache size if each cache tensor is limited by 'device_max_alloc_mem_size' property.
    auto max_allocatable_cache = max_alloc_memory_size * num_cache_tensors;

    return std::min(total_device_memory - used_device_mem, max_allocatable_cache);
}

std::pair<ov::AnyMap, std::optional<std::filesystem::path>> extract_export_properties(const ov::AnyMap& external_properties) {
    ov::AnyMap properties = external_properties;
    std::optional<std::filesystem::path> blob_path;

    auto blob_path_it = properties.find(ov::genai::blob_path.name());
    if (blob_path_it != properties.end()) {
        blob_path = blob_path_it->second.as<std::filesystem::path>();
        OPENVINO_ASSERT(!blob_path->empty(), ov::genai::blob_path.name(), " property is empty");
        properties.erase(blob_path_it);
    }

    return {properties, blob_path};
}

ov::CompiledModel import_model(const std::filesystem::path& blob_path,
                               const std::string& device,
                               const ov::AnyMap& properties) {
    OPENVINO_ASSERT(!blob_path.empty(), "blob path is empty");
    ov::Tensor blob_tensor = ov::read_tensor_data(blob_path);
    return import_model(blob_tensor, device, properties);
}

ov::CompiledModel import_model(const ov::Tensor& blob_tensor,
                               const std::string& device,
                               const ov::AnyMap& properties) {
    OPENVINO_ASSERT(blob_tensor.get_element_type() == ov::element::u8, "Blob tensor should have uint8 element type");
    OPENVINO_ASSERT(blob_tensor.get_size() > 0, "Blob tensor is empty");
    return ov::genai::utils::singleton_core().import_model(blob_tensor, device, properties);
}

void export_model(ov::CompiledModel& compiled_model, const std::filesystem::path& blob_path) {
    OPENVINO_ASSERT(!blob_path.empty(), "blob path is empty");

    std::filesystem::create_directories(blob_path.parent_path());

    std::ofstream out(blob_path, std::ios::out | std::ios::binary);
    OPENVINO_ASSERT(out.is_open(), "Cannot open file to write: " + blob_path.string());
    compiled_model.export_model(out);
    out.close();
}

bool has_input(const std::shared_ptr<ov::Model>& model, const std::string& name) {
    auto inputs = model->inputs();
    auto it = std::find_if(inputs.begin(), inputs.end(), [&](const auto& port) {
        return port.get_names().count(name) != 0;
    });
    return it != inputs.end();
}

std::pair<ov::Coordinate, ov::Coordinate> make_roi(const std::vector<size_t>& shape, const size_t dim, const size_t range_start, const size_t range_end) {
    ov::Coordinate start(shape.size(), 0), end(shape.begin(), shape.end());
    for (size_t d = 0; d < shape.size(); ++d) {
        if (d == dim) {
            start[d] = range_start;
            end[d] = range_end;
        } else {
            start[d] = 0;
            end[d] = shape[d];
        }
    }
    return std::make_pair(start, end);
}

ov::Tensor make_tensor_slice(const ov::Tensor& tensor, size_t dim, size_t start_pos, size_t end_pos) {
    ov::Shape start_shape(std::vector<size_t>(tensor.get_shape().size(), 0u));
    start_shape[dim] = start_pos;
    ov::Shape end_shape = tensor.get_shape();
    end_shape[dim] = end_pos;
    return ov::Tensor(tensor, start_shape, end_shape);
}

ov::genai::GenerationConfig get_beam_search_config() {
    ov::genai::GenerationConfig beam_search_config;
    beam_search_config.num_beams = 4;
    beam_search_config.num_return_sequences = 3;
    beam_search_config.num_beam_groups = 2;
    beam_search_config.max_new_tokens = 100;
    beam_search_config.diversity_penalty = 2.0f;
    return beam_search_config;
}

ov::genai::GenerationConfig get_greedy_config() {
    ov::genai::GenerationConfig greedy_config;
    greedy_config.max_new_tokens = 30;
    return greedy_config;
}

ov::genai::GenerationConfig get_multinomial_config() {
    ov::genai::GenerationConfig multinomial_config;
    multinomial_config.do_sample = true;
    multinomial_config.temperature = 0.9f;
    multinomial_config.top_p = 0.9f;
    multinomial_config.top_k = 20;
    multinomial_config.num_return_sequences = 3;
    multinomial_config.presence_penalty = 0.01f;
    multinomial_config.frequency_penalty = 0.1f;
    multinomial_config.min_new_tokens = 15;
    multinomial_config.max_new_tokens = 30;
    return multinomial_config;
}

std::string patch_chat_template_multiline_strings(const std::string& chat_template) {
    const std::regex multiline_string_concatenation{R"("[ \t]*\r?\n[ \t]*")"};
    return std::regex_replace(chat_template, multiline_string_concatenation, "");
}

std::string patch_chat_template_undefined_tests(const std::string& chat_template) {
    if (chat_template.find("undefined") == std::string::npos) {
        return chat_template;
    }
    static const std::regex var_is_undefined{R"((\b[\w.]+)\s+is\s+undefined\b)"};
    static const std::regex raw_start{R"(\{%[-+]?\s*raw\s*[-+]?%\})"};
    static const std::regex raw_end{R"(\{%[-+]?\s*endraw\s*[-+]?%\})"};
    const std::string_view source = chat_template;
    std::string patched;
    size_t copied = 0;
    size_t pos = 0;
    while ((pos = source.find('{', pos)) != std::string_view::npos) {
        const auto tag = source.substr(pos, 2);
        if (tag == "{#") {
            const auto end = source.find("#}", pos + 2);
            if (end == std::string_view::npos) {
                break;
            }
            pos = end + 2;
            continue;
        }
        if (tag != "{{" && tag != "{%") {
            ++pos;
            continue;
        }
        if (tag == "{%" && std::regex_search(chat_template.begin() + pos, chat_template.end(), raw_start,
                                             std::regex_constants::match_continuous)) {
            std::smatch end;
            if (!std::regex_search(chat_template.begin() + pos, chat_template.end(), end, raw_end)) {
                break;
            }
            pos = end[0].second - chat_template.begin();
            continue;
        }

        // Rewrite only unquoted spans. Tag delimiters inside strings are literal text.
        const auto close = tag == "{{" ? "}}" : "%}";
        pos += 2;
        size_t start = pos;
        size_t braces = 0;
        while (pos < source.size()) {
            const char ch = source[pos];
            const bool closing = braces == 0 && source.substr(pos, 2) == close;
            if (!closing && ch != '\'' && ch != '"') {
                if (ch == '{') {
                    ++braces;
                } else if (ch == '}' && braces > 0) {
                    --braces;
                }
                ++pos;
                continue;
            }
            const auto code = source.substr(start, pos - start);
            if (code.find("undefined") != std::string_view::npos) {
                patched.append(chat_template, copied, start - copied);
                patched += std::regex_replace(std::string(code), var_is_undefined, "not $1 is defined");
                copied = pos;
            }
            if (closing) {
                pos += 2;
                break;
            }
            ++pos;
            while (pos < source.size()) {
                const char next = source[pos++];
                if (next == ch) {
                    break;
                }
                if (next == '\\' && pos < source.size()) {
                    ++pos;
                }
            }
            start = pos;
        }
    }
    patched.append(chat_template, copied);
    return patched;
}

std::string patch_chat_template_pending_sort(const std::string& chat_template) {
    const std::string pending_sort = "{%- set order.pending = order.pending | sort(attribute='position') -%}";
    const std::string replacement =
        "{%- set order.sorted_pending = [] -%}"
        "{%- for call_id in order.call_ids -%}"
        "{%-     set position = loop.index0 -%}"
        "{%-     for item in order.pending -%}"
        "{%-         if item.position == position -%}"
        "{%-             set order.sorted_pending = order.sorted_pending + [item] -%}"
        "{%-         endif -%}"
        "{%-     endfor -%}"
        "{%- endfor -%}"
        "{%- set order.pending = order.sorted_pending -%}";
    std::string patched = chat_template;
    size_t position = 0;
    while ((position = patched.find(pending_sort, position)) != std::string::npos) {
        patched.replace(position, pending_sort.size(), replacement);
        position += replacement.size();
    }
    return patched;
}

std::string patch_qwen4_chat_template(const std::string& chat_template) {
    return patch_chat_template_pending_sort(patch_chat_template_undefined_tests(chat_template));
}

ChatTemplatePatcher get_chat_template_patcher_for_model_type(std::string_view model_type) {
    // Maps HuggingFace config.json `model_type` values to minja syntax compatibility patchers.
    // Note: VLM-only prompt normalization patches (such as Gemma 3 removing `| trim` around
    // pre-expanded image pads, see #3867) intentionally remain on their InputsEmbedder subclass
    // because applying them to text-only LLMs degrades accuracy.
    static const std::unordered_map<std::string_view, ChatTemplatePatcher> model_type_patchers = {
        // Gemma 4: minja does not concatenate adjacent multiline string literals.
        {"gemma4", patch_chat_template_multiline_strings},
        {"gemma4_text", patch_chat_template_multiline_strings},
        {"gemma4_unified", patch_chat_template_multiline_strings},
        {"gemma4_unified_text", patch_chat_template_multiline_strings},
        // Qwen 3.5: minja rejects `<var> is undefined`.
        {"qwen3_5", patch_chat_template_undefined_tests},
        {"qwen3_5_text", patch_chat_template_undefined_tests},
        {"qwen3_5_moe", patch_chat_template_undefined_tests},
        {"qwen3_5_moe_text", patch_chat_template_undefined_tests},
        // Qwen 4 / Qwen 3.8 Flash-Next: minja rejects `<var> is undefined` and `| sort(attribute='position')`.
        {"qwen4", patch_qwen4_chat_template},
        {"qwen4_text", patch_qwen4_chat_template},
        {"qwen4_exp", patch_qwen4_chat_template},
        {"qwen4_exp_text", patch_qwen4_chat_template},
        {"qwen4_moe", patch_qwen4_chat_template},
        {"qwen4_moe_text", patch_qwen4_chat_template},
    };
    const auto it = model_type_patchers.find(model_type);
    return it != model_type_patchers.end() ? it->second : nullptr;
}

void apply_chat_template_patcher_from_config_dir(Tokenizer& tokenizer, const std::filesystem::path& config_dir) {
    if (config_dir.empty()) {
        return;
    }
    const auto config_file_path = config_dir / "config.json";
    if (!std::filesystem::exists(config_file_path)) {
        return;
    }
    std::ifstream file(config_file_path);
    if (!file.is_open()) {
        return;
    }
    const nlohmann::json data = nlohmann::json::parse(file);
    std::string model_type;
    read_json_param(data, "model_type", model_type);
    if (model_type.empty()) {
        read_json_param(data, "text_config.model_type", model_type);
    }
    if (const auto patcher = get_chat_template_patcher_for_model_type(model_type)) {
        set_chat_template_patcher(tokenizer, patcher);
    }
}

}  // namespace utils
}  // namespace genai
}  // namespace ov

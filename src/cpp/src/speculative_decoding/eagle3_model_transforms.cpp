// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "eagle3_model_transforms.hpp"

#include <fstream>
#include <limits>
#include <string>
#include <nlohmann/json.hpp>

#include "json_utils.hpp"
#include "logger.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/scatter_update.hpp"
#include "speculative_decoding/draft_model_transforms.hpp"
#include "utils.hpp"

namespace ov {
namespace genai {
namespace utils {
namespace eagle3 {

Eagle3RTInfo extract_eagle3_info_from_config(ov::AnyMap& config, const std::filesystem::path& models_path) {
    Eagle3RTInfo eagle_rt_info;
    if (config.find("eagle3_mode") != config.end()) {
        eagle_rt_info.eagle3_mode = config.at("eagle3_mode").as<bool>();
        config.erase("eagle3_mode");
        auto it = config.find("hidden_layers_list");
        if (!eagle_rt_info.eagle3_mode) {
            if (it != config.end()) {
                config.erase(it);
            }
            return eagle_rt_info;
        }
        if (it != config.end()) {
            if (it->second.is<std::vector<int32_t>>()) {
                eagle_rt_info.hidden_layers_list = it->second.as<std::vector<int32_t>>();
            } else if (it->second.is<std::vector<int64_t>>()) {
                const auto& layers_i64 = it->second.as<std::vector<int64_t>>();
                eagle_rt_info.hidden_layers_list.reserve(layers_i64.size());
                for (int64_t layer_id : layers_i64) {
                    OPENVINO_ASSERT(layer_id >= std::numeric_limits<int32_t>::min() &&
                                        layer_id <= std::numeric_limits<int32_t>::max(),
                                    "hidden_layers_list entry out of int32_t range: ",
                                    layer_id);
                    eagle_rt_info.hidden_layers_list.push_back(static_cast<int32_t>(layer_id));
                }
            } else {
                OPENVINO_THROW("hidden_layers_list must be a vector of int32_t or int64_t values");
            }
            config.erase(it);
        } else {
            // compute the layers from number of hidden layers
            auto config_file_path = models_path / "config.json";
            OPENVINO_ASSERT(std::filesystem::exists(config_file_path),
                            "Cannot deduce layers for hidden layer extraction because the file is missing: ",
                            config_file_path);
            std::ifstream file(config_file_path);

            nlohmann::json data = nlohmann::json::parse(file);
            using ov::genai::utils::read_json_param;
            int num_decoder_layers = 0;
            read_json_param(data, "num_hidden_layers", num_decoder_layers);
            if (num_decoder_layers == 0) {
                read_json_param(data, "text_config.num_hidden_layers", num_decoder_layers);
            }

            // Ensure sufficient layers for meaningful feature extraction
            // Minimum of 10 layers is based on practical LLM architectures (e.g., small GPT-2 has 12 layers)
            OPENVINO_ASSERT(
                num_decoder_layers >= 10,
                "num_decoder_layers must be at least 10 for automatic hidden layer selection, got: ",
                num_decoder_layers,
                ". For models with fewer layers, please explicitly specify 'hidden_layers_list' in the configuration.");

            // The following default hidden layer selection corresponds to the EAGLE reference implementation:
            // https://github.com/SafeAILab/EAGLE/blob/0ea94696/eagle/model/modeling_llama_kv.py#L1138
            // These layers (2, num_decoder_layers / 2, num_decoder_layers - 3) are chosen to capture features from
            // early, middle, and late stages of the decoder, as recommended by the EAGLE authors.
            // Note: Integer division (num_decoder_layers / 2) is intentional and produces the desired behavior
            // for typical LLM layer counts (e.g., 12→6, 24→12, 32→16).
            // If you wish to use different layers, provide the "hidden_layers_list" parameter in the config.
            eagle_rt_info.hidden_layers_list = {2, num_decoder_layers / 2, num_decoder_layers - 3};
        }
        OPENVINO_ASSERT(eagle_rt_info.hidden_layers_list.size() == 3,
                        "Eagle3 is expected to provide exactly three layers for extraction");
    }
    return eagle_rt_info;
}

void apply_eagle3_rt_info(std::shared_ptr<ov::Model>& model, ov::AnyMap& properties) {
    if (model->has_rt_info("eagle3_mode") && model->get_rt_info<bool>("eagle3_mode")) {
        properties.try_emplace("eagle3_mode", true);
        if (model->has_rt_info("hidden_layers_list")) {
            properties.try_emplace("hidden_layers_list", model->get_rt_info<std::vector<int>>("hidden_layers_list"));
        }
    }
}

std::shared_ptr<ov::Node> find_embedding_gather(const std::shared_ptr<ov::Model>& model) {
    return utils::draft::find_token_embedding_gather(model);
}

std::shared_ptr<ov::Node> clone_node_recursive(const std::shared_ptr<ov::Node>& node,
                                               std::unordered_map<ov::Node*, std::shared_ptr<ov::Node>>& cloned_nodes) {
    return utils::draft::clone_weight_subgraph(node, cloned_nodes, "_cloned_for_draft");
}

void share_vocabulary(const std::shared_ptr<ov::Model>& main_model, const std::shared_ptr<ov::Model>& draft_model) {
    if (!main_model || !draft_model) {
        return;
    }
    utils::draft::attach_draft_token_embeddings(
        draft_model,
        utils::draft::DraftEmbeddingSource::from_target_model(main_model));
}

void move_fc_from_draft_to_main(std::shared_ptr<ov::Model>& draft_model, std::shared_ptr<ov::Model>& main_model) {
    // extract the FC transform weight from draft model
    auto remove_fc_and_rewire = [](const std::shared_ptr<ov::Model>& model) -> std::shared_ptr<ov::Node> {
        for (const auto& node : model->get_ordered_ops()) {
            auto matmul_node = ov::as_type_ptr<ov::op::v0::MatMul>(node);
            if (!matmul_node)
                continue;
            auto input_node = matmul_node->get_input_node_shared_ptr(0);
            auto param_node = ov::as_type_ptr<ov::op::v0::Parameter>(input_node);
            if (!param_node || input_node->get_friendly_name().find("hidden_states") == std::string::npos)
                continue;
            // Rewire all outputs of this MatMul to use the input_node directly
            for (auto& output : matmul_node->outputs()) {
                for (auto& target : output.get_target_inputs()) {
                    target.replace_source_output(input_node);
                }
            }
            return matmul_node->input_value(1).get_node_shared_ptr();
        }
        return nullptr;
    };
    auto fc_weights = remove_fc_and_rewire(draft_model);
    if (!fc_weights)
        OPENVINO_THROW("Failed to locate FC weights in eagle3 draft model for shifting to main model.");
    // now we create the fc into main model
    for (const auto& result : main_model->get_results()) {
        auto input_node = result->input_value(0).get_node_shared_ptr();
        if (input_node && input_node->get_friendly_name().find("eagle3_hidden_states_concat") != std::string::npos) {
            auto matmul = std::make_shared<ov::op::v0::MatMul>(input_node, fc_weights, false, true);
            matmul->set_friendly_name("eagle3_hidden_state_fc");
            result->input(0).replace_source_output(matmul);
            break;
        }
    }
}

// Helper function to find d2t result node in the model
static std::shared_ptr<ov::op::v0::Result> find_d2t_result_node(const std::shared_ptr<ov::Model>& model) {
    for (const auto& result : model->get_results()) {
        auto input_node = result->input_value(0).get_node_shared_ptr();
        auto constant = ov::as_type_ptr<ov::op::v0::Constant>(input_node);
        if (constant && constant->get_friendly_name().find("d2t") != std::string::npos) {
            return result;
        }
    }
    return nullptr;
}

std::shared_ptr<ov::op::v0::Constant> extract_d2t_mapping_table(const std::shared_ptr<ov::Model>& model) {
    // extract result nodes from model
    auto d2t_result = find_d2t_result_node(model);
    if (d2t_result) {
        auto constant = ov::as_type_ptr<ov::op::v0::Constant>(d2t_result->input_value(0).get_node_shared_ptr());
        model->remove_result(d2t_result);
        model->validate_nodes_and_infer_types();
        return constant;
    }
    return nullptr;
}

namespace {

bool is_hidden_state_residual_node(const std::shared_ptr<ov::Node>& node) {
    if (const auto& add = ov::as_type_ptr<ov::op::v1::Add>(node)) {
        auto input1 = add->get_input_node_shared_ptr(1);
        auto matmul = ov::as_type_ptr<ov::op::v0::MatMul>(input1);
        if (!matmul) 
            return false;
        auto matmul_input = matmul->get_input_node_shared_ptr(0);
        return matmul_input && ov::is_type<ov::op::v1::Multiply>(matmul_input);
    }
    return false;
}

std::vector<ov::Output<ov::Node>> find_hidden_state_outputs_by_patterns(
    const std::shared_ptr<ov::Model>& model,
    const std::vector<std::string>& patterns) {
    std::vector<ov::Output<ov::Node>> residual_outputs(patterns.size());
    std::vector<bool> found_outputs(patterns.size(), false);
    for (const auto& node : model->get_ordered_ops()) {
        if (!is_hidden_state_residual_node(node)) 
            continue;
        const std::string& name = node->get_friendly_name();
        for (size_t idx = 0; idx < patterns.size(); ++idx) {
            if (!found_outputs[idx] && name.find(patterns[idx]) != std::string::npos) {
                residual_outputs[idx] = node->output(0);
                found_outputs[idx] = true;
                break;
            }
        }
    }

    std::vector<ov::Output<ov::Node>> ordered_outputs;
    ordered_outputs.reserve(patterns.size());
    for (size_t idx = 0; idx < patterns.size(); ++idx) {
        if (found_outputs[idx]) {
            ordered_outputs.push_back(residual_outputs[idx]);
        }
    }
    return ordered_outputs;
}

}  // namespace

std::vector<ov::Output<ov::Node>> find_decoder_layer_hidden_state_outputs(
    const std::shared_ptr<ov::Model>& model,
    const std::vector<int32_t>& decoder_layer_ids) {
    std::vector<std::string> patterns;
    patterns.reserve(decoder_layer_ids.size());
    for (int32_t idx : decoder_layer_ids) {
        patterns.emplace_back("layers." + std::to_string(idx) + "/");
    }
    return find_hidden_state_outputs_by_patterns(model, patterns);
}

void transform_hidden_state(std::shared_ptr<ov::Model>& model, const std::vector<int32_t>& hidden_layers_to_abstract) {
    if (hidden_layers_to_abstract.empty()) {
        return;
    }
    OPENVINO_ASSERT(hidden_layers_to_abstract.size() == 3 || hidden_layers_to_abstract.size() == 1,
                    "Expected exactly 1 or 3 hidden layers for extraction: 1 for draft model, 3 for main model "
                    "(early/middle/late stages).");

    utils::draft::TargetHiddenLayerSpec spec;
    spec.mode = utils::draft::TargetHiddenLayerMode::DECODER_LAYERS;
    spec.layer_ids = hidden_layers_to_abstract.size() == 1 ? std::vector<int32_t>{-1} : hidden_layers_to_abstract;
    spec.concat_friendly_name = "eagle3_hidden_states_concat";
    spec.single_layer_pattern = "midlayer";
    spec.require_all_layers = false;
    utils::draft::expose_target_hidden_layers(model, spec);
}

ov::Tensor slice_hidden_state_for_last_token(const ov::Tensor& hidden_features) {
    OPENVINO_ASSERT(hidden_features.get_size() > 0, "Hidden features tensor is empty");

    const auto shape = hidden_features.get_shape();
    OPENVINO_ASSERT(shape.size() == 3 && shape[0] == 1 && shape[1] > 0, "Expected shape [1, seq_len, hidden_size]");

    const size_t seq_len = shape[1];

    auto [start_coord, end_coord] = ov::genai::utils::make_roi(shape, 1, seq_len - 1, seq_len);
    return ov::Tensor(hidden_features, start_coord, end_coord);
}

std::shared_ptr<ov::Model> create_eagle3_kv_update_model(const std::shared_ptr<ov::Model>& main_model) {
    return utils::draft::build_tree_kv_compactor(main_model);
}

void apply_eagle3_attention_mask_transform(std::shared_ptr<ov::Model>& model) {
    constexpr size_t SDPA_ATTENTION_MASK_INPUT_INDEX = 3;

    // 1. Find all SDPA nodes in the model
    std::vector<std::shared_ptr<ov::op::v13::ScaledDotProductAttention>> sdpa_nodes;
    for (const auto& node : model->get_ordered_ops()) {
        if (auto sdpa = std::dynamic_pointer_cast<ov::op::v13::ScaledDotProductAttention>(node)) {
            sdpa_nodes.push_back(std::move(sdpa));
        }
    }

    OPENVINO_ASSERT(!sdpa_nodes.empty(), "Eagle3AttentionMaskTransform: No SDPA nodes found in model");

    // 2. Verify all SDPA nodes have the same attention_mask source node
    std::shared_ptr<ov::Node> attention_mask_source_node = nullptr;
    for (const auto& sdpa : sdpa_nodes) {
        // SDPA typically has inputs: [query, key, value, attention_mask, scale(optional)]
        OPENVINO_ASSERT(sdpa->get_input_size() > SDPA_ATTENTION_MASK_INPUT_INDEX,
                        "Eagle3AttentionMaskTransform: SDPA node ",
                        sdpa->get_friendly_name(),
                        " does not have attention_mask input at index ",
                        SDPA_ATTENTION_MASK_INPUT_INDEX);

        auto current_mask_node = sdpa->get_input_node_shared_ptr(SDPA_ATTENTION_MASK_INPUT_INDEX);
        if (!attention_mask_source_node) {
            attention_mask_source_node = std::move(current_mask_node);
        } else {
            OPENVINO_ASSERT(attention_mask_source_node.get() == current_mask_node.get(),
                            "Eagle3AttentionMaskTransform: SDPA nodes have different attention_mask source nodes. ",
                            "Expected all SDPA nodes to share the same attention_mask source.");
        }
    }

    OPENVINO_ASSERT(attention_mask_source_node != nullptr,
                    "Eagle3AttentionMaskTransform: Could not find attention_mask input in SDPA nodes");

    // Get the shape and element type from the attention mask being used by SDPA
    auto attention_mask_shape = attention_mask_source_node->get_output_partial_shape(0);
    auto attention_mask_type = attention_mask_source_node->get_output_element_type(0);

    // 3. Create a new parameter for eagle_tree_mask with the same shape and type
    auto eagle_tree_mask_param = std::make_shared<ov::op::v0::Parameter>(attention_mask_type, attention_mask_shape);
    eagle_tree_mask_param->set_friendly_name("eagle_tree_mask");
    eagle_tree_mask_param->output(0).set_names({"eagle_tree_mask"});

    // 4. Create an Add operation to combine attention_mask with eagle_tree_mask
    // We need to add this Add op before the attention_mask reaches SDPA
    auto add_op =
        std::make_shared<ov::op::v1::Add>(attention_mask_source_node->output(0), eagle_tree_mask_param->output(0));
    add_op->set_friendly_name("eagle_tree_mask_add");

    // 5. Replace the attention_mask input in all SDPA nodes with the output of Add operation
    // We've already verified all SDPAs use the same attention_mask source, so we can safely replace all
    for (auto& sdpa : sdpa_nodes) {
        sdpa->input(SDPA_ATTENTION_MASK_INPUT_INDEX).replace_source_output(add_op->output(0));
    }

    // 6. Add the new parameter to the model
    model->add_parameters(ov::ParameterVector{std::move(eagle_tree_mask_param)});

    // 7. Validate the model
    model->validate_nodes_and_infer_types();
}

}  // namespace eagle3
}  // namespace utils
}  // namespace genai
}  // namespace ov

// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "speculative_decoding/draft_model_transforms.hpp"

#include <algorithm>
#include <unordered_set>

#include <nlohmann/json.hpp>

#include "logger.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/scatter_update.hpp"
#include "openvino/op/util/gather_base.hpp"
#include "speculative_decoding/eagle3_model_transforms.hpp"
#include "utils.hpp"

namespace ov::genai::utils::draft {

namespace {

constexpr const char* LAST_HIDDEN_STATE_OUTPUT_NAME = "last_hidden_state";
constexpr const char* MTP_HIDDEN_STATES_RT_INFO_KEY = "mtp_hidden_states";
constexpr const char* DFLASH_HIDDEN_STATES_RT_INFO_KEY = "hidden_states_decoder_layers";

ov::Output<ov::Node> find_result_source(const std::shared_ptr<ov::Model>& model, const std::string& tensor_name) {
    for (const auto& result : model->get_results()) {
        const auto source = result->input_value(0);
        if (result->output(0).get_names().count(tensor_name) != 0 ||
            source.get_names().count(tensor_name) != 0 ||
            result->get_friendly_name() == tensor_name) {
            return source;
        }
    }
    return {};
}

std::shared_ptr<ov::op::v0::Result> find_result_node(const std::shared_ptr<ov::Model>& model,
                                                     const std::string& tensor_name) {
    for (const auto& result : model->get_results()) {
        const auto source = result->input_value(0);
        if (result->output(0).get_names().count(tensor_name) != 0 ||
            source.get_names().count(tensor_name) != 0 ||
            result->get_friendly_name() == tensor_name) {
            return result;
        }
    }
    return nullptr;
}

std::shared_ptr<ov::op::v0::Parameter> find_named_parameter(const std::shared_ptr<ov::Model>& model,
                                                            const std::string& name) {
    for (const auto& parameter : model->get_parameters()) {
        if (parameter->get_friendly_name() == name || parameter->output(0).get_names().count(name) != 0) {
            return parameter;
        }
    }
    return nullptr;
}

std::vector<ov::Input<ov::Node>> get_live_consumers(const std::shared_ptr<ov::Model>& model,
                                                    const ov::Output<ov::Node>& output) {
    std::unordered_set<const ov::Node*> live_nodes;
    for (const auto& node : model->get_ordered_ops()) {
        live_nodes.insert(node.get());
    }

    std::vector<ov::Input<ov::Node>> consumers;
    for (auto consumer : output.get_target_inputs()) {
        if (live_nodes.count(consumer.get_node()) != 0) {
            consumers.push_back(consumer);
        }
    }
    return consumers;
}

ov::Output<ov::Node> apply_embedding_scale(const ov::Output<ov::Node>& embeddings, float input_embedding_scale) {
    if (input_embedding_scale == 1.0f) {
        return embeddings;
    }
    auto scale = ov::op::v0::Constant::create(embeddings.get_element_type(),
                                              ov::Shape{},
                                              std::vector<float>{input_embedding_scale});
    auto scaled = std::make_shared<ov::op::v1::Multiply>(embeddings, scale);
    scaled->set_friendly_name("dflash_draft_embedding_scale");
    return scaled;
}

bool traces_from_input_ids(const std::shared_ptr<ov::Node>& node) {
    std::vector<const ov::Node*> stack{node.get()};
    std::unordered_set<const ov::Node*> visited;
    while (!stack.empty()) {
        const ov::Node* cur = stack.back();
        stack.pop_back();
        if (!cur || !visited.insert(cur).second) {
            continue;
        }
        if (const auto* param = ov::as_type<const ov::op::v0::Parameter>(cur)) {
            if (param->get_friendly_name() == "input_ids" || param->output(0).get_names().count("input_ids") != 0) {
                return true;
            }
        }
        for (const auto& input : cur->input_values()) {
            stack.push_back(input.get_node());
        }
    }
    return false;
}

ov::Output<ov::Node> find_mtp_annotated_hidden_producer(const std::shared_ptr<ov::Model>& target_model) {
    if (!target_model->has_rt_info(MTP_HIDDEN_STATES_RT_INFO_KEY)) {
        return {};
    }
    const auto annotation = nlohmann::json::parse(target_model->get_rt_info<std::string>(MTP_HIDDEN_STATES_RT_INFO_KEY));
    const auto producer = annotation.at("producer").get<std::string>();
    const auto output_index = annotation.at("output_index").get<size_t>();
    std::shared_ptr<ov::Node> node;
    for (const auto& op : target_model->get_ordered_ops()) {
        if (op->get_friendly_name() == producer) {
            OPENVINO_ASSERT(!node, "MTP hidden-state producer ", producer, " is not unique in the main model.");
            node = op;
        }
    }
    OPENVINO_ASSERT(node && output_index < node->get_output_size(),
                    "Failed to locate MTP hidden-state producer ", producer, ":", output_index, " in the main model.");
    const auto& shape = node->get_output_partial_shape(output_index);
    if (annotation.contains("hidden_size")) {
        OPENVINO_ASSERT(
            shape.rank().is_static() &&
                shape[shape.size() - 1].compatible(annotation.at("hidden_size").get<int64_t>()),
            "MTP hidden-state producer ", producer, " has shape ", shape, ", expected hidden size ",
            annotation.at("hidden_size").get<int64_t>());
    }
    return node->output(output_index);
}

bool is_hidden_state_residual_node(const std::shared_ptr<ov::Node>& node) {
    if (const auto& add = ov::as_type_ptr<ov::op::v1::Add>(node)) {
        auto input1 = add->get_input_node_shared_ptr(1);
        auto matmul = ov::as_type_ptr<ov::op::v0::MatMul>(input1);
        if (!matmul) {
            return false;
        }
        auto matmul_input = matmul->get_input_node_shared_ptr(0);
        return matmul_input && ov::is_type<ov::op::v1::Multiply>(matmul_input);
    }
    return false;
}

std::vector<ov::Output<ov::Node>> find_residual_outputs_by_patterns(const std::shared_ptr<ov::Model>& model,
                                                                    const std::vector<std::string>& patterns) {
    std::vector<ov::Output<ov::Node>> residual_outputs(patterns.size());
    std::vector<bool> found_outputs(patterns.size(), false);
    for (const auto& node : model->get_ordered_ops()) {
        if (!is_hidden_state_residual_node(node)) {
            continue;
        }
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

bool is_rank3_hidden_output(const ov::Output<ov::Node>& output, std::optional<size_t> expected_hidden_size) {
    const auto shape = output.get_partial_shape();
    return shape.rank().is_static() && shape.rank().get_length() == 3 && shape[2].is_static() &&
           (!expected_hidden_size || static_cast<size_t>(shape[2].get_length()) == *expected_hidden_size);
}

ov::Output<ov::Node> resolve_live_annotated_output(const std::vector<std::shared_ptr<ov::Node>>& live_nodes,
                                                   const std::string& producer,
                                                   size_t output_index,
                                                   std::optional<size_t> expected_hidden_size) {
    std::shared_ptr<ov::Node> match;
    size_t node_count = 0;
    for (const auto& node : live_nodes) {
        if (node->get_friendly_name() == producer) {
            match = node;
            ++node_count;
        }
    }
    OPENVINO_ASSERT(node_count == 1, "Hidden-state producer ", producer, " resolved to ", node_count, " live nodes.");
    OPENVINO_ASSERT(output_index < match->get_output_size(),
                    "Hidden-state producer ", producer, " has no output ", output_index, ".");
    const auto output = match->output(output_index);
    OPENVINO_ASSERT(is_rank3_hidden_output(output, expected_hidden_size),
                    "Hidden-state producer ",
                    producer,
                    " output ",
                    output_index,
                    " must be rank-3 with a static hidden width",
                    expected_hidden_size ? " matching the retained hidden width." : ".");
    return output;
}

std::shared_ptr<ov::op::v0::MatMul> find_target_lm_head_matmul(const std::shared_ptr<ov::Model>& target_model) {
    const auto logits_source = find_result_source(target_model, "logits");
    if (logits_source.get_node()) {
        if (auto matmul = ov::as_type_ptr<ov::op::v0::MatMul>(logits_source.get_node_shared_ptr())) {
            return matmul;
        }
    }
    auto head = std::get<0>(ov::genai::utils::find_llm_matmul(target_model));
    return ov::as_type_ptr<ov::op::v0::MatMul>(head);
}

void add_last_hidden_state_result(const std::shared_ptr<ov::Model>& model, const ov::Output<ov::Node>& output) {
    auto hidden_result = std::make_shared<ov::op::v0::Result>(output);
    hidden_result->output(0).set_names({LAST_HIDDEN_STATE_OUTPUT_NAME});
    hidden_result->set_friendly_name(LAST_HIDDEN_STATE_OUTPUT_NAME);
    hidden_result->get_rt_info()["manually_added_output"] = true;
    model->add_results({hidden_result});
}

}  // namespace

std::shared_ptr<ov::Node> clone_weight_subgraph(
    const std::shared_ptr<ov::Node>& node,
    std::unordered_map<ov::Node*, std::shared_ptr<ov::Node>>& cloned_nodes,
    const std::string& name_suffix) {
    const auto it = cloned_nodes.find(node.get());
    if (it != cloned_nodes.end()) {
        return it->second;
    }

    std::shared_ptr<ov::Node> cloned;
    if (auto constant = ov::as_type_ptr<ov::op::v0::Constant>(node)) {
        cloned = std::make_shared<ov::op::v0::Constant>(constant->get_element_type(),
                                                        constant->get_shape(),
                                                        constant->get_data_ptr());
    } else {
        ov::OutputVector cloned_inputs;
        cloned_inputs.reserve(node->get_input_size());
        for (size_t i = 0; i < node->get_input_size(); ++i) {
            auto cloned_input = clone_weight_subgraph(node->get_input_node_shared_ptr(i), cloned_nodes, name_suffix);
            cloned_inputs.push_back(cloned_input->output(node->get_input_source_output(i).get_index()));
        }
        cloned = node->clone_with_new_inputs(cloned_inputs);
    }

    cloned->set_friendly_name(node->get_friendly_name() + name_suffix);
    cloned_nodes[node.get()] = cloned;
    return cloned;
}

std::shared_ptr<ov::Node> find_token_embedding_gather(const std::shared_ptr<ov::Model>& model) {
    if (!model) {
        return nullptr;
    }
    constexpr size_t MIN_VOCAB_SIZE_THRESHOLD = 1000;
    std::shared_ptr<ov::Node> input_ids_fallback;

    for (const auto& node : model->get_ordered_ops()) {
        auto gather = std::dynamic_pointer_cast<ov::op::util::GatherBase>(node);
        if (!gather) {
            continue;
        }
        auto data_node = gather->input_value(0).get_node_shared_ptr();
        auto indices_node = gather->input_value(1).get_node_shared_ptr();
        if (!data_node || !indices_node) {
            continue;
        }
        ov::PartialShape ps = data_node->get_output_partial_shape(0);
        if (ps.rank().is_static() && ps.rank().get_length() >= 2) {
            if (ps[0].is_static() && ps[0].get_length() > MIN_VOCAB_SIZE_THRESHOLD) {
                return gather;
            }
        }
        const std::string& fname = data_node->get_friendly_name();
        if (fname.find("embed_tokens") != std::string::npos || fname.find("embedding") != std::string::npos) {
            return gather;
        }
        if (!input_ids_fallback && ps.rank().is_static() && ps.rank().get_length() == 2 &&
            traces_from_input_ids(indices_node)) {
            input_ids_fallback = gather;
        }
    }
    return input_ids_fallback;
}

void scale_draft_inputs_embeds(const std::shared_ptr<ov::Model>& draft_model, float input_embedding_scale) {
    OPENVINO_ASSERT(draft_model, "Draft model cannot be null.");
    if (input_embedding_scale == 1.0f) {
        return;
    }
    auto inputs_embeds = find_named_parameter(draft_model, "inputs_embeds");
    OPENVINO_ASSERT(inputs_embeds, "Draft model must expose an 'inputs_embeds' input to scale embeddings.");
    auto original_consumers = get_live_consumers(draft_model, inputs_embeds->output(0));
    OPENVINO_ASSERT(!original_consumers.empty(), "Draft inputs_embeds input has no live consumers.");
    const auto scaled_embeddings = apply_embedding_scale(inputs_embeds->output(0), input_embedding_scale);
    for (auto consumer : original_consumers) {
        consumer.replace_source_output(scaled_embeddings);
    }
    draft_model->validate_nodes_and_infer_types();
}

void expose_target_hidden_layers(const std::shared_ptr<ov::Model>& target_model, const TargetHiddenLayerSpec& spec) {
    OPENVINO_ASSERT(target_model, "Target model cannot be null.");

    if (spec.mode == TargetHiddenLayerMode::LAST_OR_ANNOTATED) {
        if (find_result_source(target_model, LAST_HIDDEN_STATE_OUTPUT_NAME).get_node()) {
            return;
        }
        const auto logits_source = find_result_source(target_model, "logits");
        OPENVINO_ASSERT(logits_source.get_node(),
                        "Failed to locate `logits` output in the main model for MTP hidden-state graft.");
        auto matmul = ov::as_type_ptr<ov::op::v0::MatMul>(logits_source.get_node_shared_ptr());
        OPENVINO_ASSERT(matmul, "Expected the main model `logits` output to be produced by a MatMul (lm_head).");

        auto hidden_state = find_mtp_annotated_hidden_producer(target_model);
        if (!hidden_state.get_node()) {
            hidden_state = matmul->input_value(0);
        }
        add_last_hidden_state_result(target_model, hidden_state);
        target_model->validate_nodes_and_infer_types();
        return;
    }

    if (spec.layer_ids.empty()) {
        return;
    }

    std::vector<ov::Output<ov::Node>> outputs;
    if (spec.retained_locators) {
        OPENVINO_ASSERT(!spec.retained_locators->empty(), "DFlash hidden-state locators cannot be empty.");
        OPENVINO_ASSERT(spec.retained_locators->size() == spec.layer_ids.size(),
                        "DFlash hidden-state locator count does not match target_layer_ids.");
        const auto live_nodes = target_model->get_ordered_ops();
        outputs.reserve(spec.retained_locators->size());
        for (const auto& retained : *spec.retained_locators) {
            const auto current_output = resolve_live_annotated_output(live_nodes,
                                                                      retained.producer,
                                                                      retained.output.get_index(),
                                                                      retained.hidden_size);
            OPENVINO_ASSERT(current_output.get_node_shared_ptr() == retained.output.get_node_shared_ptr(),
                            "DFlash hidden-state producer ",
                            retained.producer,
                            " no longer resolves to the retained output identity.");
            outputs.push_back(retained.output);
        }
    } else {
        OPENVINO_ASSERT(!target_model->has_rt_info(DFLASH_HIDDEN_STATES_RT_INFO_KEY) || !spec.require_all_layers,
                        "DFlash hidden-state fallback cannot be used when target metadata is present.");
        if (spec.layer_ids.size() == 1 && spec.layer_ids[0] < 0) {
            outputs = find_residual_outputs_by_patterns(target_model, {spec.single_layer_pattern});
        } else {
            std::vector<std::string> patterns;
            patterns.reserve(spec.layer_ids.size());
            for (int32_t idx : spec.layer_ids) {
                patterns.emplace_back("layers." + std::to_string(idx) + "/");
            }
            outputs = find_residual_outputs_by_patterns(target_model, patterns);
        }
        if (outputs.empty() && !spec.require_all_layers) {
            return;
        }
        OPENVINO_ASSERT(outputs.size() == spec.layer_ids.size(),
                        "Target model has no hidden-state RT info and residual fallback found ",
                        outputs.size(),
                        " outputs for ",
                        spec.layer_ids.size(),
                        " requested target layers.");
    }

    ov::Output<ov::Node> output_to_expose;
    if (outputs.size() > 1) {
        auto concat = std::make_shared<ov::op::v0::Concat>(outputs, -1);
        concat->set_friendly_name(spec.concat_friendly_name);
        output_to_expose = concat->output(0);
    } else {
        output_to_expose = outputs[0];
    }
    add_last_hidden_state_result(target_model, output_to_expose);
}

ModelInputType attach_draft_token_embeddings(const std::shared_ptr<ov::Model>& draft_model,
                                             const DraftEmbeddingSource& source,
                                             float input_embedding_scale) {
    OPENVINO_ASSERT(draft_model, "Draft model cannot be null.");

    if (source.uses_external_embedder()) {
        OPENVINO_ASSERT(find_named_parameter(draft_model, "inputs_embeds") != nullptr,
                        "Draft model on the embeddings frontend must expose an 'inputs_embeds' input.");
        scale_draft_inputs_embeds(draft_model, input_embedding_scale);
        return ModelInputType::EMBEDDINGS;
    }

    OPENVINO_ASSERT(source.target_model, "Token-frontend draft embedding attachment requires a target model.");

    if (auto inputs_embeds_param = find_named_parameter(draft_model, "inputs_embeds")) {
        auto target_gather = find_token_embedding_gather(source.target_model);
        OPENVINO_ASSERT(target_gather,
                        "Could not find the target token-embedding Gather to attach onto the draft model.");

        auto weight_source = target_gather->input_value(0);
        std::unordered_map<ov::Node*, std::shared_ptr<ov::Node>> cloned_nodes;
        auto cloned_weight = clone_weight_subgraph(weight_source.get_node_shared_ptr(), cloned_nodes);
        OPENVINO_ASSERT(cloned_weight, "Failed to clone the target embedding weight subgraph.");
        auto cloned_weight_out = cloned_weight->output(weight_source.get_index());

        auto original_consumers = get_live_consumers(draft_model, inputs_embeds_param->output(0));
        OPENVINO_ASSERT(!original_consumers.empty(), "Draft inputs_embeds input has no live consumers.");

        const auto embeds_rank = inputs_embeds_param->get_partial_shape().rank();
        OPENVINO_ASSERT(embeds_rank.is_dynamic() || embeds_rank.get_length() == 2 || embeds_rank.get_length() == 3,
                        "Draft inputs_embeds input must have rank 2 (post-PA) or rank 3 (pre-PA), got shape ",
                        inputs_embeds_param->get_partial_shape());
        const ov::PartialShape input_ids_shape =
            (embeds_rank.is_static() && embeds_rank.get_length() == 2) ? ov::PartialShape{-1}
                                                                       : ov::PartialShape{-1, -1};
        auto input_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, input_ids_shape);
        input_ids->set_friendly_name("input_ids");
        input_ids->output(0).set_names({"input_ids"});

        auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, std::vector<int64_t>{0});
        auto embed_gather = std::make_shared<ov::op::v8::Gather>(cloned_weight_out, input_ids, axis);
        embed_gather->set_friendly_name("draft_attached_token_embedding");
        ov::Output<ov::Node> embedding_output = embed_gather->output(0);
        if (inputs_embeds_param->get_element_type().is_static() &&
            embedding_output.get_element_type() != inputs_embeds_param->get_element_type()) {
            embedding_output =
                std::make_shared<ov::op::v0::Convert>(embedding_output, inputs_embeds_param->get_element_type());
        }
        embedding_output = apply_embedding_scale(embedding_output, input_embedding_scale);

        for (auto consumer : original_consumers) {
            consumer.replace_source_output(embedding_output);
        }
        draft_model->add_parameters({input_ids});
        draft_model->remove_parameter(inputs_embeds_param);
        draft_model->validate_nodes_and_infer_types();
        return ModelInputType::TOKENS;
    }

    auto target_gather = find_token_embedding_gather(source.target_model);
    auto draft_gather = find_token_embedding_gather(draft_model);
    if (target_gather && draft_gather) {
        auto main_weight_node = target_gather->input_value(0).get_node_shared_ptr();
        auto draft_weight_node = draft_gather->input_value(0).get_node_shared_ptr();
        if (main_weight_node.get() != draft_weight_node.get()) {
            GENAI_INFO("Copying embedding weights from main to draft model for speculative decoding.");
            std::unordered_map<ov::Node*, std::shared_ptr<ov::Node>> cloned_nodes;
            auto cloned_weight_node = clone_weight_subgraph(main_weight_node, cloned_nodes);
            OPENVINO_ASSERT(cloned_weight_node,
                            "Failed to clone embedding weight node from main model to draft model.");
            auto replacement = cloned_weight_node->output(target_gather->input_value(0).get_index());
            if (input_embedding_scale != 1.0f) {
                replacement = apply_embedding_scale(replacement, input_embedding_scale);
            }
            draft_gather->input(0).replace_source_output(replacement);
            draft_model->validate_nodes_and_infer_types();
        }
    }
    return ModelInputType::TOKENS;
}

void attach_draft_lm_head(const std::shared_ptr<ov::Model>& draft_model,
                          const std::shared_ptr<ov::Model>& target_model,
                          bool keep_hidden_state,
                          const std::string& matmul_friendly_name) {
    OPENVINO_ASSERT(target_model && draft_model, "Draft lm_head graft requires both target and draft models.");
    if (find_result_source(draft_model, "logits").get_node()) {
        return;
    }

    auto hidden_result = find_result_node(draft_model, LAST_HIDDEN_STATE_OUTPUT_NAME);
    OPENVINO_ASSERT(hidden_result,
                    "Draft model must expose a 'last_hidden_state' output to graft the target lm_head.");

    auto target_matmul = find_target_lm_head_matmul(target_model);
    OPENVINO_ASSERT(target_matmul, "Could not locate the target lm_head MatMul to graft onto the draft.");

    auto weight_source = target_matmul->input_value(1);
    std::unordered_map<ov::Node*, std::shared_ptr<ov::Node>> cloned_nodes;
    auto cloned_weight = clone_weight_subgraph(weight_source.get_node_shared_ptr(), cloned_nodes, "_grafted_lm_head");
    OPENVINO_ASSERT(cloned_weight, "Failed to clone the target lm_head weight subgraph.");
    ov::Output<ov::Node> cloned_weight_out = cloned_weight->output(weight_source.get_index());
    const auto hidden_out = hidden_result->input_value(0);
    if (cloned_weight_out.get_element_type().is_static() && hidden_out.get_element_type().is_static() &&
        cloned_weight_out.get_element_type() != hidden_out.get_element_type()) {
        cloned_weight_out = std::make_shared<ov::op::v0::Convert>(cloned_weight_out, hidden_out.get_element_type());
    }

    auto logits_matmul = std::make_shared<ov::op::v0::MatMul>(hidden_out,
                                                              cloned_weight_out,
                                                              target_matmul->get_transpose_a(),
                                                              target_matmul->get_transpose_b());
    logits_matmul->set_friendly_name(matmul_friendly_name);

    auto logits_result = std::make_shared<ov::op::v0::Result>(logits_matmul);
    logits_result->output(0).set_names({"logits"});
    logits_result->set_friendly_name("logits");
    logits_result->get_rt_info()["manually_added_output"] = true;

    draft_model->add_results({logits_result});
    if (!keep_hidden_state) {
        draft_model->remove_result(hidden_result);
    }
    draft_model->validate_nodes_and_infer_types();
}

std::shared_ptr<ov::Model> build_tree_kv_compactor(const std::shared_ptr<ov::Model>& target_model) {
    OPENVINO_ASSERT(target_model, "KV compactor requires a non-null target model.");
    ov::ParameterVector inputs;
    auto params = target_model->get_parameters();
    std::vector<ov::Output<ov::Node>> key_caches;
    std::vector<ov::Output<ov::Node>> value_caches;

    for (const auto& param : params) {
        const std::string& name = param->get_friendly_name();
        const bool is_key_cache = name.find("key_cache") != std::string::npos;
        const bool is_value_cache = !is_key_cache && name.find("value_cache") != std::string::npos;
        if (!is_key_cache && !is_value_cache) {
            continue;
        }

        std::shared_ptr<ov::Node> paged_attention_op = nullptr;
        for (const auto& node : target_model->get_ordered_ops()) {
            if (node->get_friendly_name().find("PagedAttentionExtension") != std::string::npos) {
                for (size_t idx = 0; idx < node->get_input_size(); ++idx) {
                    if (node->get_input_node_shared_ptr(idx).get() == param.get()) {
                        paged_attention_op = node;
                        break;
                    }
                }
                if (paged_attention_op) {
                    break;
                }
            }
        }

        auto cache_precision = param->get_element_type();
        if (cache_precision.is_dynamic()) {
            cache_precision = ov::element::f16;
        }
        auto cloned_param = std::make_shared<ov::op::v0::Parameter>(cache_precision, param->get_partial_shape());
        cloned_param->set_friendly_name(name);
        cloned_param->output(0).set_names({name});
        cloned_param->get_rt_info() = param->get_rt_info();
        if (paged_attention_op) {
            for (const auto& [key, value] : paged_attention_op->get_rt_info()) {
                cloned_param->get_rt_info()[key] = value;
            }
        }
        inputs.push_back(cloned_param);
        if (is_key_cache) {
            key_caches.push_back(cloned_param);
        } else {
            value_caches.push_back(cloned_param);
        }
    }

    auto make_index_param = [](const char* name) {
        auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{-1});
        param->set_friendly_name(name);
        param->output(0).set_names({name});
        return param;
    };

    auto block_indices_begins = make_index_param("block_indices_begins");
    auto block_indices = make_index_param("block_indices");
    auto block_update_indices = make_index_param("block_update_indices");
    auto block_update_indices_begins = make_index_param("block_update_indices_begins");
    inputs.push_back(std::move(block_indices_begins));
    inputs.push_back(block_indices);
    inputs.push_back(block_update_indices);
    inputs.push_back(std::move(block_update_indices_begins));

    ov::ResultVector results;
    const size_t pair_count = std::min(key_caches.size(), value_caches.size());
    for (size_t i = 0; i < pair_count; ++i) {
        auto axis0_a = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{1}, 0);
        auto axis0_b = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{1}, 0);
        auto axis0_c = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{1}, 0);
        auto axis0_d = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{1}, 0);

        auto key_gather = std::make_shared<ov::op::v8::Gather>(key_caches[i], block_update_indices, axis0_a);
        key_gather->set_friendly_name("reordered_key_cache_" + std::to_string(i));
        auto key_scatter =
            std::make_shared<ov::op::v3::ScatterUpdate>(key_caches[i], block_indices, key_gather, axis0_b);
        key_scatter->set_friendly_name("updated_key_cache_" + std::to_string(i));

        auto value_gather = std::make_shared<ov::op::v8::Gather>(value_caches[i], block_update_indices, axis0_c);
        value_gather->set_friendly_name("reordered_value_cache_" + std::to_string(i));
        auto value_scatter =
            std::make_shared<ov::op::v3::ScatterUpdate>(value_caches[i], block_indices, value_gather, axis0_d);
        value_scatter->set_friendly_name("updated_value_cache_" + std::to_string(i));

        auto concat =
            std::make_shared<ov::op::v0::Concat>(ov::OutputVector{key_scatter->output(0), value_scatter->output(0)},
                                                 -1);
        concat->set_friendly_name("kv_cache_pair_concat_" + std::to_string(i));
        results.push_back(std::make_shared<ov::op::v0::Result>(concat));
    }

    return std::make_shared<ov::Model>(results, inputs, "kv_cache_reorder_model");
}

}  // namespace ov::genai::utils::draft

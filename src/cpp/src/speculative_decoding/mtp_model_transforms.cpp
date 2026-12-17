// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "mtp_model_transforms.hpp"

#include "openvino/op/matmul.hpp"
#include "openvino/op/result.hpp"
#include "speculative_decoding/draft_model_transforms.hpp"

namespace ov {
namespace genai {
namespace utils {
namespace mtp {

namespace {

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

}  // namespace

MtpRTInfo extract_mtp_info_from_config(ov::AnyMap& config) {
    MtpRTInfo mtp_rt_info;
    const auto it = config.find("mtp_mode");
    if (it != config.end()) {
        mtp_rt_info.mtp_mode = it->second.as<bool>();
        config.erase(it);
    }
    return mtp_rt_info;
}

void apply_mtp_rt_info(const std::shared_ptr<ov::Model>& model, ov::AnyMap& properties) {
    if (model->has_rt_info("mtp_mode") && model->get_rt_info<bool>("mtp_mode")) {
        properties["mtp_mode"] = true;
    }
}

ov::Output<ov::Node> extract_tied_lm_head_weight(const std::shared_ptr<ov::Model>& main_model,
                                                 bool& transpose_weight) {
    const auto logits_source = find_result_source(main_model, "logits");
    OPENVINO_ASSERT(logits_source.get_node(), "Failed to locate `logits` output in the main model for MTP lm_head graft.");

    auto matmul = ov::as_type_ptr<ov::op::v0::MatMul>(logits_source.get_node_shared_ptr());
    OPENVINO_ASSERT(matmul, "Expected the main model `logits` output to be produced by a MatMul (lm_head).");

    transpose_weight = matmul->get_transpose_b();
    return matmul->input_value(1);
}

void expose_last_hidden_state(const std::shared_ptr<ov::Model>& main_model) {
    utils::draft::TargetHiddenLayerSpec spec;
    spec.mode = utils::draft::TargetHiddenLayerMode::LAST_OR_ANNOTATED;
    utils::draft::expose_target_hidden_layers(main_model, spec);
}

void graft_lm_head_on_mtp(std::shared_ptr<ov::Model>& mtp_model, const std::shared_ptr<ov::Model>& main_model) {
    utils::draft::attach_draft_lm_head(mtp_model, main_model, /*keep_hidden_state=*/true, "mtp_lm_head_matmul");
}

}  // namespace mtp
}  // namespace utils
}  // namespace genai
}  // namespace ov

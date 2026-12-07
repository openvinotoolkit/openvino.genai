// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <fstream>
#include <memory>

#include "openvino/runtime/core.hpp"
#include "openvino/core/preprocess/pre_post_process.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/constant.hpp"

#include "utils.hpp"

#include "embedding_model.hpp"

namespace {
constexpr size_t kDecodeStagingTokens = 64;
constexpr size_t kOversizedCpuTensorBytes = 4 * 1024 * 1024;
}  // namespace

namespace ov {
namespace genai {

void EmbeddingsModel::init_requests_queue(ov::CompiledModel& compiled, const std::string& device) {
    const auto output_port = compiled.output();
    m_output_type = output_port.get_element_type();
    const auto& out_pshape = output_port.get_partial_shape();
    if (out_pshape.rank().is_static() && out_pshape.rank().get_length() >= 1 &&
        out_pshape[out_pshape.rank().get_length() - 1].is_static()) {
        m_hidden_size = static_cast<size_t>(out_pshape[out_pshape.rank().get_length() - 1].get_length());
    }

    try {
        m_remote_context = compiled.get_context();
    } catch (const ov::Exception&) {
        m_remote_context = ov::RemoteContext{};
    }

    // On single-GPU execution, SyncInferRequest serializes on m_graph->get_mutex(), so 1 request avoids
    // retaining multi-hundred-MB prefill output buffers across idle sibling requests during decode.
    const size_t optimal_nireq = static_cast<size_t>(std::max<uint32_t>(1u, compiled.get_property(ov::optimal_number_of_infer_requests)));
    const size_t queue_len = device.find("GPU") != std::string::npos ? size_t(1) : optimal_nireq;
    const size_t init_hidden = m_hidden_size > 0 ? m_hidden_size : size_t(1);
    ov::RemoteContext remote_ctx = m_remote_context;
    const ov::element::Type out_type = m_output_type;

    m_embeddings_requests_queue = std::make_unique<CircularBufferQueue<EmbeddingsRequest>>(
        queue_len,
        [&compiled, remote_ctx, init_hidden, out_type]() mutable -> EmbeddingsRequest {
            EmbeddingsRequest req;
            req.ireq = compiled.create_infer_request();
            req.cpu_tensor = req.ireq.get_output_tensor();
            if (!remote_ctx) {
                req.remote_tensor = req.cpu_tensor;
                return req;
            }
            try {
                req.remote_tensor = remote_ctx.create_tensor(out_type, {1, kDecodeStagingTokens, init_hidden});
            } catch (const ov::Exception&) {
                req.remote_tensor = req.cpu_tensor;
            }
            return req;
        });
}

EmbeddingsModel::EmbeddingsModel(const std::filesystem::path& model_dir,
                                 const float scale_emb,
                                 const std::string& device,
                                 const ov::AnyMap& properties) {
    ov::Core core = utils::singleton_core();
    const auto text_embeddings_props = utils::get_model_properties(properties, "text_embeddings", device);
    std::shared_ptr<ov::Model> m_model = core.read_model(model_dir / "openvino_text_embeddings_model.xml", {}, text_embeddings_props);
    // apply embedding postprocessing step by merging them into the model
    merge_postprocess(m_model, scale_emb);

    ov::CompiledModel compiled_model = core.compile_model(m_model, device, text_embeddings_props);
    ov::genai::utils::print_compiled_model_properties(compiled_model, "text embeddings model");
    init_requests_queue(compiled_model, device);
}

EmbeddingsModel::EmbeddingsModel(const std::string& model,
                                 const ov::Tensor& weights,
                                 const float scale_emb,
                                 const std::string& device,
                                 const ov::AnyMap& properties) {
    ov::Core core = utils::singleton_core();
    std::shared_ptr<ov::Model> m_model = core.read_model(model, weights);
    // apply embedding postprocessing step by merging them into the model
    merge_postprocess(m_model, scale_emb);

    ov::CompiledModel compiled_model = core.compile_model(
        m_model, device, utils::get_model_properties(properties, "text_embeddings", device));
    init_requests_queue(compiled_model, device);
}

std::unique_ptr<CircularBufferQueue<EmbeddingsRequest>>& EmbeddingsModel::get_request_queue() {
    return this->m_embeddings_requests_queue;
}

ov::Tensor EmbeddingsModel::infer(EmbeddingsRequest& req, const ov::Tensor& input_idx, bool return_remote_tensor) {
    OPENVINO_ASSERT(req.ireq, "Text embeddings decoder model must be compiled first. Cannot infer non-compiled model");
    const auto& in_shape = input_idx.get_shape();
    const bool has_known_2d_shape = m_hidden_size > 0 && in_shape.size() == 2;
    ov::Shape expected_out_shape;
    if (has_known_2d_shape) {
        expected_out_shape = {in_shape[0], in_shape[1], m_hidden_size};
    }

    if (input_idx.get_size() <= kDecodeStagingTokens && req.cpu_tensor &&
        req.cpu_tensor.get_byte_size() > kOversizedCpuTensorBytes) {
        const size_t init_hidden = m_hidden_size > 0 ? m_hidden_size : size_t(1);
        req.cpu_tensor = m_remote_context
                             ? m_remote_context.create_host_tensor(m_output_type, {1, kDecodeStagingTokens, init_hidden})
                             : ov::Tensor(m_output_type, {1, kDecodeStagingTokens, init_hidden});
    }

    req.ireq.set_input_tensor(input_idx);
    if (return_remote_tensor) {
        if (m_remote_context && has_known_2d_shape) {
            req.remote_tensor.set_shape(expected_out_shape);
        }
        req.ireq.set_output_tensor(req.remote_tensor);
        req.ireq.infer();
        return req.ireq.get_output_tensor();
    }

    // For large prefill prompts on GPU, DMA directly into cached host RAM instead of growing a pinned
    // write-combined USM host buffer that stalls subsequent CPU merges/copies and holds WDDM memory.
    if (m_remote_context && has_known_2d_shape && input_idx.get_size() > kDecodeStagingTokens) {
        ov::Tensor host_result(m_output_type, expected_out_shape);
        req.ireq.set_output_tensor(host_result);
        req.ireq.infer();
        return host_result;
    }

    if (has_known_2d_shape && req.cpu_tensor) {
        req.cpu_tensor.set_shape(expected_out_shape);
    }
    req.ireq.set_output_tensor(req.cpu_tensor);
    req.ireq.infer();
    return req.ireq.get_output_tensor();
}

void EmbeddingsModel::infer_into(EmbeddingsRequest& req, const ov::Tensor& input_idx, ov::Tensor& dst_output) {
    OPENVINO_ASSERT(req.ireq, "Text embeddings decoder model must be compiled first. Cannot infer non-compiled model");
    if (input_idx.get_size() <= kDecodeStagingTokens && req.cpu_tensor &&
        req.cpu_tensor.get_byte_size() > kOversizedCpuTensorBytes) {
        const size_t init_hidden = m_hidden_size > 0 ? m_hidden_size : size_t(1);
        req.cpu_tensor = m_remote_context
                             ? m_remote_context.create_host_tensor(m_output_type, {1, kDecodeStagingTokens, init_hidden})
                             : ov::Tensor(m_output_type, {1, kDecodeStagingTokens, init_hidden});
    }

    const auto& in_shape = input_idx.get_shape();
    if (m_hidden_size > 0 && in_shape.size() == 2) {
        const ov::Shape expected_out_shape{in_shape[0], in_shape[1], m_hidden_size};
        if (dst_output.get_shape() != expected_out_shape) {
            dst_output.set_shape(expected_out_shape);
        }
    }

    req.ireq.set_input_tensor(input_idx);
    req.ireq.set_output_tensor(dst_output);
    req.ireq.infer();
}

void EmbeddingsModel::merge_postprocess(std::shared_ptr<ov::Model> model, float scale_emb) const {
    ov::preprocess::PrePostProcessor ppp(model);

    ppp.output().postprocess().custom([scale_emb](const ov::Output<ov::Node>& node) {
        auto constant = std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{1}, scale_emb);
        return std::make_shared<ov::op::v1::Multiply>(node, constant);
    });

    ppp.build();
}

} // namespace genai
} // namespace ov

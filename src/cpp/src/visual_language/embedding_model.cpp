// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstring>
#include <fstream>
#include <memory>

#include "openvino/runtime/core.hpp"
#include "openvino/core/preprocess/pre_post_process.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/constant.hpp"

#include "utils.hpp"

#include "embedding_model.hpp"

namespace {

std::unique_ptr<ov::genai::CircularBufferQueue<ov::genai::EmbeddingsRequest>> init(ov::CompiledModel& compiled) {
    auto embeddings_requests_queue = std::make_unique<ov::genai::CircularBufferQueue<ov::genai::EmbeddingsRequest>>(
        compiled.get_property(ov::optimal_number_of_infer_requests),
        [&compiled]() -> ov::genai::EmbeddingsRequest {
            ov::genai::EmbeddingsRequest req;
            req.ireq = compiled.create_infer_request();
            req.cpu_tensor = req.ireq.get_output_tensor();
            ov::RemoteContext context;
            try {
                context = compiled.get_context();
            } catch (const ov::Exception&) {
                req.remote_tensor = req.cpu_tensor;
                return req;
            }
            req.remote_tensor = context.create_tensor(ov::element::f32, req.cpu_tensor.get_shape());
            return req;
        });
    return embeddings_requests_queue;
}

}  // namespace

namespace ov {
namespace genai {

EmbeddingsModel::EmbeddingsModel(const VLMModelSource& source,
                                 const float scale_emb,
                                 const std::string& device,
                                 const ov::AnyMap& properties) {
    ov::Core core = utils::singleton_core();
    const auto text_embeddings_props = utils::get_model_properties(properties, "text_embeddings", device);
    std::shared_ptr<ov::Model> m_model = source.read_model("text_embeddings", text_embeddings_props);
    // apply embedding postprocessing step by merging them into the model
    merge_postprocess(m_model, scale_emb);

    ov::CompiledModel compiled_model = core.compile_model(m_model, device, text_embeddings_props);
    ov::genai::utils::print_compiled_model_properties(compiled_model, "text embeddings model");
    m_embeddings_requests_queue = init(compiled_model);
}

std::unique_ptr<CircularBufferQueue<EmbeddingsRequest>>& EmbeddingsModel::get_request_queue() {
    return this->m_embeddings_requests_queue;
}

ov::Tensor EmbeddingsModel::infer(EmbeddingsRequest& req, const ov::Tensor& input_idx, bool return_remote_tensor) {
    OPENVINO_ASSERT(req.ireq, "Text embeddings decoder model must be compiled first. Cannot infer non-compiled model");

    // Long prompts: run the embedding model chunk by chunk along the sequence axis, so the plugin only needs
    // chunk-sized device/host output buffers instead of ones proportional to the whole prompt.
    // Only the host-tensor path is chunked; the remote tensor path keeps its single-shot semantics.
    constexpr size_t k_embeddings_chunk_size = 1024;
    const auto& in_shape = input_idx.get_shape();
    if (!return_remote_tensor && in_shape.size() == 2 && in_shape[1] > k_embeddings_chunk_size &&
        input_idx.get_element_type() == ov::element::i64) {
        const size_t batch = in_shape[0];
        const size_t seq_len = in_shape[1];
        ov::Tensor result;
        for (size_t start = 0; start < seq_len; start += k_embeddings_chunk_size) {
            const size_t end = std::min(start + k_embeddings_chunk_size, seq_len);
            // Copy the chunk ids: a strided ROI is not guaranteed to be accepted for batch > 1.
            ov::Tensor ids_chunk(input_idx.get_element_type(), ov::Shape{batch, end - start});
            for (size_t b = 0; b < batch; ++b) {
                std::copy(input_idx.data<const int64_t>() + b * seq_len + start,
                          input_idx.data<const int64_t>() + b * seq_len + end,
                          ids_chunk.data<int64_t>() + b * (end - start));
            }
            req.ireq.set_input_tensor(ids_chunk);
            req.ireq.set_output_tensor(req.cpu_tensor);
            req.ireq.infer();
            const ov::Tensor out_chunk = req.ireq.get_output_tensor();
            const auto& out_shape = out_chunk.get_shape();  // [batch, chunk, hidden]
            OPENVINO_ASSERT(out_shape.size() == 3 && out_shape[0] == batch && out_shape[1] == end - start,
                            "Unexpected text embeddings output shape for a chunk");
            const size_t hidden = out_shape[2];
            if (start == 0) {
                result = ov::Tensor(out_chunk.get_element_type(), ov::Shape{batch, seq_len, hidden});
            }
            const size_t elem = out_chunk.get_element_type().size();
            auto* dst = static_cast<char*>(result.data());
            const auto* src = static_cast<const char*>(out_chunk.data());
            for (size_t b = 0; b < batch; ++b) {
                std::memcpy(dst + (b * seq_len + start) * hidden * elem,
                            src + b * (end - start) * hidden * elem,
                            (end - start) * hidden * elem);
            }
        }
        return result;
    }

    req.ireq.set_input_tensor(input_idx);
    if (return_remote_tensor) {
        req.ireq.set_output_tensor(req.remote_tensor);
    } else {
        req.ireq.set_output_tensor(req.cpu_tensor);
    }
    req.ireq.infer();
    return req.ireq.get_output_tensor();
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

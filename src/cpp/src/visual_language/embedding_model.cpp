// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "embedding_model.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <memory>
#include <type_traits>

#include "openvino/core/preprocess/pre_post_process.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/runtime/core.hpp"
#include "utils.hpp"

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

using Constant = ov::op::v0::Constant;
using Convert = ov::op::v0::Convert;
using Multiply = ov::op::v1::Multiply;

// Only peel a single lossless conversion. In particular, f32 -> f16 -> f32 must still round.
std::shared_ptr<Constant> get_constant(const std::shared_ptr<ov::Node>& node) {
    if (auto convert = ov::as_type_ptr<Convert>(node)) {
        if (convert->get_destination_type() != ov::element::f32) {
            return nullptr;
        }
        return ov::as_type_ptr<Constant>(convert->get_input_node_shared_ptr(0));
    }
    return ov::as_type_ptr<Constant>(node);
}

bool is_float_table_type(const ov::element::Type& type) {
    return type == ov::element::f32 || type == ov::element::f16 || type == ov::element::bf16;
}

bool is_scalar_scale(const ov::Shape& shape, size_t data_rank) {
    // A [1, 1, 1] scale preserves a batched embedding, but expands an unbatched one.
    return shape.size() <= data_rank && ov::shape_size(shape) == 1;
}

bool supports_cpu_lookup(const ov::AnyMap& properties) {
    // Keep plugin-specific settings (including profiling, streams and caching) on the compiled path.
    if (properties.empty()) {
        return true;
    }
    if (properties.size() != 1 || properties.begin()->first != ov::hint::inference_precision.name()) {
        return false;
    }
    try {
        return properties.begin()->second.as<ov::element::Type>() == ov::element::f32;
    } catch (const ov::Exception&) {
        // Let the CPU plugin diagnose invalid precision hints with the property name.
        return false;
    }
}

}  // namespace

namespace ov {
namespace genai {

// Only immutable graph data is shared. Each caller holds its own output buffer via the existing request queue.
struct EmbeddingsModel::CpuLookup {
    std::shared_ptr<const Constant> table;
    std::vector<float> scales;
    std::vector<float> multipliers;
    ov::PartialShape input_shape;
    ov::element::Type input_type;
    bool narrow_to_i32 = false;

    bool match_table(const std::shared_ptr<ov::Node>& data) {
        if (auto weights = get_constant(data)) {
            table = weights;
            return is_float_table_type(table->get_element_type()) && table->get_shape().size() == 2 &&
                   ov::shape_size(table->get_shape()) != 0;
        }

        if (data->get_output_element_type(0) != ov::element::f32) {
            return false;
        }
        const auto widen = ov::as_type_ptr<Convert>(data);
        auto mul = ov::as_type_ptr<Multiply>(widen ? widen->get_input_node_shared_ptr(0) : data);
        if (!mul || mul->get_autob().m_type != ov::op::AutoBroadcastType::NUMPY) {
            return false;
        }
        std::shared_ptr<Constant> weights;
        std::shared_ptr<Constant> scale;
        if (widen) {
            // For Convert(Multiply(Convert(i8, f16), f16_scale), f32) before Gather, the CPU
            // GatherCompressed transformation widens the scale and computes the product in FP32.
            const auto convert = ov::as_type_ptr<Convert>(mul->get_input_node_shared_ptr(0));
            if (!convert || convert->get_destination_type() != ov::element::f16) {
                return false;
            }
            weights = ov::as_type_ptr<Constant>(convert->get_input_node_shared_ptr(0));
            scale = ov::as_type_ptr<Constant>(mul->get_input_node_shared_ptr(1));
        } else {
            weights = get_constant(mul->get_input_node_shared_ptr(0));
            scale = get_constant(mul->get_input_node_shared_ptr(1));
            if (scale && scale->get_element_type() == ov::element::i8) {
                std::swap(weights, scale);
            }
        }
        if (!weights || !scale) {
            return false;
        }
        const auto& shape = weights->get_shape();
        if (weights->get_element_type() != ov::element::i8 || shape.size() != 2 || ov::shape_size(shape) == 0 ||
            !is_float_table_type(scale->get_element_type()) || mul->get_output_shape(0) != shape) {
            return false;
        }
        // A 1-D [vocab] vector scales columns on a square table, even when its length matches the row count.
        if (!is_scalar_scale(scale->get_shape(), shape.size()) && scale->get_shape() != ov::Shape{shape[0], 1}) {
            return false;
        }
        table = weights;
        scales = scale->cast_vector<float>();
        return true;
    }

    static std::shared_ptr<const CpuLookup> match(const ov::Model& model, const ov::element::Type& precision) {
        if (model.get_parameters().size() != 1 || model.get_results().size() != 1 || !model.get_sinks().empty() ||
            model.output().get_element_type() != ov::element::f32) {
            return nullptr;
        }
        const auto& param = model.get_parameters().front();
        auto lookup = std::make_shared<CpuLookup>();
        lookup->input_type = param->get_element_type();
        lookup->input_shape = param->get_partial_shape();
        if (lookup->input_type != ov::element::i32 && lookup->input_type != ov::element::i64) {
            return nullptr;
        }

        // Walk back through the final embedding scale and any scalar post-ops in the export.
        auto node = model.get_results().front()->get_input_node_shared_ptr(0);
        while (auto mul = ov::as_type_ptr<Multiply>(node)) {
            if (mul->get_autob().m_type != ov::op::AutoBroadcastType::NUMPY ||
                mul->get_output_element_type(0) != ov::element::f32) {
                return nullptr;
            }
            size_t side = 1;
            auto scale = get_constant(mul->get_input_node_shared_ptr(side));
            if (!scale) {
                side = 0;
                scale = get_constant(mul->get_input_node_shared_ptr(side));
            }
            const auto rank = mul->get_input_partial_shape(1 - side).rank();
            if (!scale || !is_float_table_type(scale->get_element_type()) ||
                !is_scalar_scale(scale->get_shape(), static_cast<size_t>(rank.get_min_length()))) {
                return nullptr;
            }
            const float value = scale->cast_vector<float>().front();
            if (value != 1.0f) {
                lookup->multipliers.push_back(value);
            }
            node = mul->get_input_node_shared_ptr(1 - side);
        }
        // Preserve rounding at each Multiply, including the model's final scale.
        std::reverse(lookup->multipliers.begin(), lookup->multipliers.end());
        if (auto convert = ov::as_type_ptr<Convert>(node)) {
            const auto type = convert->get_input_element_type(0);
            if (convert->get_destination_type() != ov::element::f32 ||
                (type != ov::element::f16 && type != ov::element::bf16)) {
                return nullptr;
            }
            node = convert->get_input_node_shared_ptr(0);
        }

        auto gather = ov::as_type_ptr<ov::op::v8::Gather>(node);
        if (!gather || gather->get_batch_dims() != 0 || !ov::is_type<Constant>(gather->get_input_node_ptr(2)) ||
            gather->get_axis() != 0) {
            return nullptr;
        }
        auto indices = gather->get_input_node_shared_ptr(1);
        if (auto convert = ov::as_type_ptr<Convert>(indices)) {
            const auto type = convert->get_destination_type();
            if (type != ov::element::i32 && type != ov::element::i64) {
                return nullptr;
            }
            lookup->narrow_to_i32 = type == ov::element::i32 && lookup->input_type == ov::element::i64;
            indices = convert->get_input_node_shared_ptr(0);
        }
        if (indices != param || !lookup->match_table(gather->get_input_node_shared_ptr(0))) {
            return nullptr;
        }
        // The CPU may default to FP16 or BF16 even for FP32 outputs. Only an unscaled table
        // already in that precision can be widened directly without changing rounding.
        const bool unscaled = lookup->multipliers.empty() && lookup->scales.empty();
        if (precision != ov::element::f32 && (!unscaled || lookup->table->get_element_type() != precision)) {
            return nullptr;
        }
        return lookup;
    }

    template <typename Index, typename Weight>
    void gather_rows(const Index* ids, size_t count, const Weight* data, float* output) const {
        const auto vocab = static_cast<int64_t>(table->get_shape()[0]);
        const size_t width = table->get_shape()[1];
        for (size_t i = 0; i < count; ++i) {
            // Apply the graph's index conversion before Gather-8 wraps negatives and zero-fills invalid rows.
            int64_t row = narrow_to_i32 ? static_cast<int32_t>(ids[i]) : ids[i];
            if (row < 0) {
                row += vocab;
            }
            auto* dst = output + i * width;
            if (row < 0 || row >= vocab) {
                std::fill_n(dst, width, 0.0f);
            } else {
                const auto* src = data + static_cast<size_t>(row) * width;
                if constexpr (std::is_same_v<Weight, int8_t>) {
                    const float scale = scales.size() == 1 ? scales.front() : scales[row];
                    std::transform(src, src + width, dst, [scale](int8_t w) {
                        return w * scale;
                    });
                } else {
                    std::copy_n(src, width, dst);
                }
            }
        }
    }

    ov::Tensor infer(EmbeddingsRequest& req, const ov::Tensor& input) const {
        OPENVINO_ASSERT(input.get_element_type() == input_type, "Expected embedding indices of type ", input_type);
        OPENVINO_ASSERT(input_shape.compatible(input.get_shape()), "Expected embedding indices of shape ", input_shape);
        ov::Tensor ids = input;
        if (!input.is_continuous()) {
            ids = ov::Tensor(input_type, input.get_shape());
            input.copy_to(ids);
        }

        auto shape = ids.get_shape();
        shape.push_back(table->get_shape()[1]);
        // Reuse decode buffers without retaining a large prefill allocation after the shape shrinks.
        if (!req.cpu_tensor || req.cpu_tensor.get_shape() != shape) {
            req.cpu_tensor = ov::Tensor(ov::element::f32, shape);
            req.remote_tensor = req.cpu_tensor;
        }
        auto* output = req.cpu_tensor.data<float>();
        const auto gather = [&](const auto* weights) {
            if (input_type == ov::element::i64) {
                gather_rows(ids.data<const int64_t>(), ids.get_size(), weights, output);
            } else {
                gather_rows(ids.data<const int32_t>(), ids.get_size(), weights, output);
            }
        };
        const auto type = table->get_element_type();
        if (type == ov::element::i8) {
            gather(table->get_data_ptr<int8_t>());
        } else if (type == ov::element::f16) {
            gather(table->get_data_ptr<ov::float16>());
        } else if (type == ov::element::bf16) {
            gather(table->get_data_ptr<ov::bfloat16>());
        } else {
            gather(table->get_data_ptr<float>());
        }
        const size_t count = req.cpu_tensor.get_size();
        for (float scale : multipliers) {
            for (size_t i = 0; i < count; ++i) {
                output[i] *= scale;
            }
        }
        return req.cpu_tensor;
    }
};

EmbeddingsModel::EmbeddingsModel(const VLMModelSource& source,
                                 const float scale_emb,
                                 const std::string& device,
                                 const ov::AnyMap& properties) {
    ov::Core core = utils::singleton_core();
    const auto text_embeddings_props = utils::get_model_properties(properties, "text_embeddings", device);
    std::shared_ptr<ov::Model> m_model = source.read_model("text_embeddings", text_embeddings_props);
    // apply embedding postprocessing step by merging them into the model
    merge_postprocess(m_model, scale_emb);
    if (device == "CPU" && supports_cpu_lookup(text_embeddings_props)) {
        const auto precision = text_embeddings_props.empty() ? core.get_property(device, ov::hint::inference_precision)
                                                             : ov::element::f32;
        m_cpu_lookup = CpuLookup::match(*m_model, precision);
        if (m_cpu_lookup) {
            if (utils::env_setup_for_print_debug_info()) {
                std::cout << "Model: text embeddings model (direct CPU lookup)" << std::endl;
            }
            // No compiled model to query for the optimal count. Allocate the buffers lazily on first use.
            constexpr size_t num_requests = 4;
            m_embeddings_requests_queue = std::make_unique<CircularBufferQueue<EmbeddingsRequest>>(num_requests, [] {
                return EmbeddingsRequest{};
            });
            return;
        }
    }

    ov::CompiledModel compiled_model = core.compile_model(m_model, device, text_embeddings_props);
    ov::genai::utils::print_compiled_model_properties(compiled_model, "text embeddings model");
    m_embeddings_requests_queue = init(compiled_model);
}

std::unique_ptr<CircularBufferQueue<EmbeddingsRequest>>& EmbeddingsModel::get_request_queue() {
    return this->m_embeddings_requests_queue;
}

ov::Tensor EmbeddingsModel::infer(EmbeddingsRequest& req, const ov::Tensor& input_idx, bool return_remote_tensor) {
    if (m_cpu_lookup) {
        return m_cpu_lookup->infer(req, input_idx);
    }
    OPENVINO_ASSERT(req.ireq, "Text embeddings decoder model must be compiled first. Cannot infer non-compiled model");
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

}  // namespace genai
}  // namespace ov

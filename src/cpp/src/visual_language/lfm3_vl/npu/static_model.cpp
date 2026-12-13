// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "visual_language/lfm3_vl/npu/static_model.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <string_view>

#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/group_conv.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/runtime/properties.hpp"
#include "utils.hpp"

namespace ov::genai {

namespace {

constexpr const char* STATIC_VISION_GRIDS = "STATIC_VISION_GRIDS";
constexpr const char* ON_DEMAND_VISION_GRIDS = "ON_DEMAND_VISION_GRIDS";
// The NPU compiler (8.5) decomposes softmax only up to 8192 keys. Beyond that, f16 probabilities flush to zero:
// a 96x96 grid gives mean token cosine 0.88 against CPU f32, 128x64 gives 0.9996.
constexpr size_t NPU_MAX_GRID_PATCHES = 8192;

bool targets_npu(const ov::AnyMap& properties, const std::string& device) {
    const auto priorities = properties.find(ov::device::priorities.name());
    const std::string target =
        device.rfind("AUTO", 0) == 0 && priorities != properties.end() ? priorities->second.as<std::string>() : device;
    return target.rfind("NPU", 0) == 0;
}

std::vector<ImageSize> parse_grids(const char* option, const std::string& value, size_t merge_size) {
    const auto parse_side = [&](std::string_view text) {
        size_t side = 0;
        const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), side);
        OPENVINO_ASSERT(
            error == std::errc{} && end == text.data() + text.size() && side > 0 && side % merge_size == 0,
            option,
            " expects a comma-separated list of patch grids such as 64x64,48x86, with sides that are positive"
            " multiples of ",
            merge_size,
            ", got '",
            value,
            "'.");
        return side;
    };
    std::vector<ImageSize> grids;
    for (size_t begin = 0; begin <= value.size();) {
        const size_t end = std::min(value.find(',', begin), value.size());
        const std::string_view item = std::string_view(value).substr(begin, end - begin);
        const size_t separator = item.find('x');
        grids.push_back({parse_side(item.substr(0, separator)),
                         parse_side(separator == std::string_view::npos ? "" : item.substr(separator + 1))});
        begin = end + 1;
    }
    return grids;
}

}  // namespace

std::vector<ImageSize> pop_lfm3_vl_static_grids(ov::AnyMap& properties, const std::string& device, size_t merge_size) {
    const bool is_npu = targets_npu(properties, device);
    const auto option = utils::pop_option(properties, STATIC_VISION_GRIDS);
    if (!option && !is_npu) {
        return {};
    }
    auto grids = parse_grids(STATIC_VISION_GRIDS, option ? option->as<std::string>() : "64x64", merge_size);
    for (const ImageSize& grid : grids) {
        OPENVINO_ASSERT(!is_npu || grid.height * grid.width <= NPU_MAX_GRID_PATCHES,
                        STATIC_VISION_GRIDS,
                        " on NPU allows at most ",
                        NPU_MAX_GRID_PATCHES,
                        " patches per grid, got ",
                        grid.height,
                        "x",
                        grid.width,
                        ".");
    }
    std::sort(grids.begin(), grids.end(), [](const ImageSize& a, const ImageSize& b) {
        return a.height * a.width < b.height * b.width;
    });
    return grids;
}

std::vector<bool> pop_lfm3_vl_on_demand_grids(ov::AnyMap& properties,
                                              const std::vector<ImageSize>& grids,
                                              size_t merge_size) {
    std::vector<bool> on_demand(grids.size(), false);
    const auto option = utils::pop_option(properties, ON_DEMAND_VISION_GRIDS);
    if (!option) {
        return on_demand;
    }
    const std::string value = option->as<std::string>();
    for (const ImageSize& grid : parse_grids(ON_DEMAND_VISION_GRIDS, value, merge_size)) {
        const auto found = std::find_if(grids.begin(), grids.end(), [&](const ImageSize& static_grid) {
            return static_grid.height == grid.height && static_grid.width == grid.width;
        });
        OPENVINO_ASSERT(found != grids.end(),
                        ON_DEMAND_VISION_GRIDS,
                        " must name grids of STATIC_VISION_GRIDS, got '",
                        value,
                        "'.");
        on_demand[found - grids.begin()] = true;
    }
    const auto cache_dir = properties.find(ov::cache_dir.name());
    OPENVINO_ASSERT((cache_dir != properties.end() && !cache_dir->second.as<std::string>().empty()) ||
                        !utils::singleton_core().get_property(ov::cache_dir.name()).as<std::string>().empty(),
                    ON_DEMAND_VISION_GRIDS,
                    " needs CACHE_DIR: each image on such a grid loads the compiled model from the cache.");
    return on_demand;
}

std::shared_ptr<ov::Model> make_lfm3_vl_static_vision_model(const std::shared_ptr<ov::Model>& source,
                                                            const ImageSize& grid) {
    auto model = source->clone();
    const auto patch_dim = model->input("pixel_values").get_partial_shape()[3];
    model->reshape({{"pixel_values", ov::PartialShape{1, int64_t(grid.height), int64_t(grid.width), patch_dim}}});

    const size_t num_patches = grid.height * grid.width;
    const auto mask_input =
        std::make_shared<ov::op::v0::Parameter>(ov::element::i64,
                                                ov::PartialShape{1, int64_t(grid.height), int64_t(grid.width)});
    mask_input->output(0).set_names({lfm3_vl_pixel_attention_mask});
    const auto mask = std::make_shared<ov::op::v0::Convert>(mask_input, ov::element::f32);
    const auto reshape_mask = [&](const std::vector<size_t>& shape) {
        return std::make_shared<ov::op::v1::Reshape>(
            mask,
            ov::op::v0::Constant::create(ov::element::i64, {shape.size()}, shape),
            false);
    };
    const auto conv_mask = reshape_mask({1, 1, grid.height, grid.width});
    // 0 for real keys, -1e4 for padded keys.
    const auto key_bias = std::make_shared<ov::op::v1::Multiply>(
        std::make_shared<ov::op::v1::Subtract>(reshape_mask({1, 1, num_patches, 1}),
                                               ov::op::v0::Constant::create(ov::element::f32, {}, {1.0f})),
        ov::op::v0::Constant::create(ov::element::f32, {}, {1e4f}));
    const auto broadcast = [](const ov::Output<ov::Node>& value, const ov::Shape& shape) {
        return std::make_shared<ov::op::v3::Broadcast>(
            value,
            ov::op::v0::Constant::create(ov::element::i64, {shape.size()}, shape));
    };

    size_t num_convolutions = 0;
    size_t num_attentions = 0;
    for (const auto& node : model->get_ordered_ops()) {
        if (const auto conv = ov::as_type_ptr<ov::op::v1::GroupConvolution>(node)) {
            const auto& shape = conv->get_input_partial_shape(0);
            OPENVINO_ASSERT(shape.size() == 4 && shape[2] == int64_t(grid.height) && shape[3] == int64_t(grid.width),
                            "LFM3-VL vision convolutions must run over the patch grid, got input ",
                            shape,
                            ".");
            conv->input(0).replace_source_output(
                std::make_shared<ov::op::v1::Multiply>(conv->input_value(0), conv_mask));
            ++num_convolutions;
        } else if (const auto sdpa = ov::as_type_ptr<ov::op::v13::ScaledDotProductAttention>(node)) {
            OPENVINO_ASSERT(sdpa->get_input_size() == 3 && !sdpa->get_causal(),
                            "LFM3-VL vision attention must have no mask, scale or causal flag.");
            const auto query = sdpa->input_value(0);
            const auto key = sdpa->input_value(1);
            const ov::Shape q_shape = query.get_shape();
            const ov::Shape k_shape = key.get_shape();
            OPENVINO_ASSERT(query.get_element_type() == ov::element::f32 && q_shape.size() == 4 &&
                                q_shape[2] == num_patches && k_shape[2] == num_patches,
                            "LFM3-VL vision attention must be f32 [batch, heads, patches, head_size].");
            // shortcut: an SDPA mask input would be simpler, but with it the NPU compiler skips its softmax
            // decomposition and small f16 probabilities flush to zero (mean token cosine 0.973,
            // openvinotoolkit/npu_compiler#447), and a masked SDPA compiled after another model can lose the NPU
            // (openvinotoolkit/openvino#41060). Switch to a mask input once a driver fixes both. Until then the key
            // bias goes into Q.K^T through the first of 16 extra channels, which keep the head size aligned:
            // Q' = [Q * sqrt(E + 16) / sqrt(E), 1, 0...], K' = [K, bias, 0...], so the default scale
            // 1 / sqrt(E + 16) gives Q.K^T / sqrt(E) + bias / sqrt(E + 16).
            constexpr size_t extra = 16;
            const size_t head_size = q_shape[3];
            std::vector<float> query_tail(extra, 0.0f);
            query_tail[0] = 1.0f;
            const auto scaled_query = std::make_shared<ov::op::v1::Multiply>(
                query,
                ov::op::v0::Constant::create(
                    ov::element::f32,
                    {},
                    {std::sqrt(static_cast<float>(head_size + extra) / static_cast<float>(head_size))}));
            const auto new_query = std::make_shared<ov::op::v0::Concat>(
                ov::OutputVector{scaled_query,
                                 broadcast(ov::op::v0::Constant::create(ov::element::f32, {extra}, query_tail),
                                           {q_shape[0], q_shape[1], q_shape[2], extra})},
                -1);
            const auto new_key = std::make_shared<ov::op::v0::Concat>(
                ov::OutputVector{key,
                                 broadcast(key_bias, {k_shape[0], k_shape[1], k_shape[2], 1}),
                                 broadcast(ov::op::v0::Constant::create(ov::element::f32, {}, {0.0f}),
                                           {k_shape[0], k_shape[1], k_shape[2], extra - 1})},
                -1);
            const auto new_sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(new_query,
                                                                                           new_key,
                                                                                           sdpa->input_value(2),
                                                                                           false);
            new_sdpa->set_friendly_name(sdpa->get_friendly_name());
            ov::replace_node(sdpa, new_sdpa);
            ++num_attentions;
        }
    }
    OPENVINO_ASSERT(num_convolutions > 0 && num_attentions > 0,
                    "LFM3-VL vision model has no depthwise convolutions or attention to mask.");
    model->add_parameters({mask_input});
    model->validate_nodes_and_infer_types();
    return model;
}

}  // namespace ov::genai

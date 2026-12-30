// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>

#include "openvino/core/model.hpp"
#include "openvino/core/preprocess/pre_post_process.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/clamp.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/round.hpp"

namespace ov::genai::video_generation_utils {

/// @brief Merges the diffusers video post-processing into a VAE decoder model:
/// optional input scaling, (x / 2 + 0.5) -> clamp(0..1) -> *255 -> round() -> u8, [B, C, F, H, W] -> [B, F, H, W, C].
/// Applies to the first output: decoders with a cache have the video first and the caches after it.
inline void merge_vae_video_post_processing(const std::shared_ptr<ov::Model>& decoder_model, float scaling_factor) {
    ov::preprocess::PrePostProcessor ppp(decoder_model);

    if (scaling_factor != 1.0f)
        ppp.input("latent_sample").preprocess().scale(scaling_factor);

    ppp.output(0).postprocess().custom([](const ov::Output<ov::Node>& port) {
        auto c_0_5 = std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{1}, 0.5f);
        auto c_255 = std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{1}, 255.0f);

        auto scaled = std::make_shared<ov::op::v1::Multiply>(port, c_0_5);
        auto shifted = std::make_shared<ov::op::v1::Add>(scaled, c_0_5);
        auto clamped = std::make_shared<ov::op::v0::Clamp>(shifted, 0.0f, 1.0f);

        auto scaled_255 = std::make_shared<ov::op::v1::Multiply>(clamped, c_255);
        return std::make_shared<ov::op::v5::Round>(scaled_255, ov::op::v5::Round::RoundMode::HALF_TO_EVEN);
    });

    ppp.output(0).postprocess().convert_element_type(ov::element::u8);

    ppp.output(0).model().set_layout("NCDHW");
    ppp.output(0).tensor().set_layout("NDHWC");

    ppp.build();
}

}  // namespace ov::genai::video_generation_utils

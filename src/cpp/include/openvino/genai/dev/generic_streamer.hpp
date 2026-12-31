// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <functional>

#include "openvino/core/any.hpp"
#include "openvino/genai/streamer_base.hpp"

namespace ov {
namespace genai {
namespace dev {

/**
 * @brief Streaming callback of GenericPipeline made only of standard types. Header only: GenAI extensions include this
 * file without linking libopenvino_genai.
 *
 * `chunk` is a canonical AnyMap. Payload keys are defined by the pipeline's task (for example video generation sends
 * `{"video": ov::Tensor}` per chunk and `{"end": true}` at the end). Tensors in `chunk` own their memory. Returning
 * StreamingStatus::STOP or CANCEL asks the pipeline to stop. The callback is only valid during generate(); it is
 * invoked by at most one thread at a time. An exception thrown by it aborts the generation and is reported by
 * generate().
 */
using GenericStreamerCallback = std::function<StreamingStatus(const ov::AnyMap& chunk)>;

}  // namespace dev
}  // namespace genai
}  // namespace ov

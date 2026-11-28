// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <openvino/core/shape.hpp>
#include <openvino/core/type/element_type.hpp>
#include <openvino/runtime/tensor.hpp>
#include <string>
#include <vector>

#include "sequence_group.hpp"

namespace ov::genai {

struct ExtraInputTensorDesc {
    std::string name;
    ov::Shape shape;
    ov::element::Type element_type;
};

// Fills one family of extra LM inputs (e.g. per_layer_inputs) in the rows of a PA forward() call.
class ExtraInputFiller {
public:
    virtual ~ExtraInputFiller() = default;

    // Starts a forward() call: gets the scheduled groups in batch order and returns the request tensors
    // this call needs, or an empty vector when the filler has nothing to write.
    virtual std::vector<ExtraInputTensorDesc> plan(const std::vector<SequenceGroup::CPtr>& scheduled_groups,
                                                   size_t total_num_tokens) = 0;

    // Gets the sized tensors, in plan() order, before the first fill().
    virtual void bind(std::vector<ov::Tensor> tensors) = 0;

    // Writes the scheduled window of one running sequence; called for every running sequence in batch order.
    virtual void fill(const SequenceGroup::CPtr& sequence_group, const Sequence::CPtr& sequence) = 0;
};

}  // namespace ov::genai

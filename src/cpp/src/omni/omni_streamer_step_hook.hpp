// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>
#include <vector>

#include "continuous_batching/step_hook.hpp"
#include "openvino/genai/omni/streamer_base.hpp"

namespace ov::genai {

/// @brief Step payload of a request whose tokens and hidden states go to an omni streamer.
struct OmniStreamerPayload : StepRequestPayload {
    explicit OmniStreamerPayload(std::shared_ptr<OmniStreamerBase> streamer);

    std::shared_ptr<OmniStreamerBase> streamer;
};

/// @brief Writes the tokens and hidden states each step releases to the request's omni streamer, the write end of
/// the bridge to a talker. The talker reads on its own thread; this hook only writes.
class OmniStreamerStepHook : public IStepHook {
public:
    std::unique_ptr<StepRequestState> before_add_request(StepRequestInputs& request,
                                                         const std::shared_ptr<StepRequestPayload>& payload) override;
    void after_remove_request(StepRequestState& state,
                              const SequenceGroup::Ptr& request,
                              GenerationStatus status) override;
    std::vector<RequestOutcome> after_sampling(const std::vector<SequenceGroup::Ptr>& requests) override;
    HiddenStateExport hidden_state_export(const SequenceGroup& request) const override;

private:
    struct RequestState;
};

}  // namespace ov::genai

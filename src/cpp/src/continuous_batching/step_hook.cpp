// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "continuous_batching/step_hook.hpp"

#include "sampling/sampler.hpp"

namespace ov::genai {
namespace {

GenerationFinishReason model_stop_reason(GenerationFinishReason reason) {
    return reason == GenerationFinishReason::TOOL_CALL || reason == GenerationFinishReason::LENGTH
               ? reason
               : GenerationFinishReason::STOP;
}

void set_finish_reason(const std::vector<Sequence::Ptr>& sequences, GenerationFinishReason reason) {
    for (const auto& sequence : sequences) {
        sequence->set_finish_reason(reason);
    }
}

}  // namespace

void apply_model_ending(const SequenceGroup::Ptr& request,
                        const IStepHook::Ending& ending,
                        SamplerOutput& sampler_output) {
    OPENVINO_ASSERT(ending.status == GenerationStatus::FINISHED || ending.status == GenerationStatus::STOP ||
                        ending.status == GenerationStatus::CANCEL,
                    "A model can end a request only as FINISHED, STOP or CANCEL, got ",
                    static_cast<int>(ending.status));
    const bool sampler_finished = request->has_finished();
    const auto stream = request->get_generation_stream();
    if (ending.status == GenerationStatus::CANCEL) {
        stream->cancel();
        // Results read the sequence reason, which is NONE or the sampler's LENGTH here, not the model's.
        set_finish_reason(request->get_sequences(), ending.reason);
    } else if (ending.status == GenerationStatus::STOP) {
        const auto reason = model_stop_reason(ending.reason);
        stream->stop(reason);
        if (sampler_finished) {
            // A stop on the last allowed token: results read the sequence reason first, so LENGTH must not stay.
            set_finish_reason(request->get_sequences(), reason);
        }
    } else if (sampler_finished) {
        set_finish_reason(request->get_sequences(), ending.reason);
    } else {
        for (const auto& sequence : request->get_running_sequences()) {
            sequence->set_status(SequenceStatus::FINISHED);
            sequence->set_finish_reason(ending.reason);
            sampler_output.m_dropped_sequences.push_back(sequence->get_id());
        }
    }
}

}  // namespace ov::genai

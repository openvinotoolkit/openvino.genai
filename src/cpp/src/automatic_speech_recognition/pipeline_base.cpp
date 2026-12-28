// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "automatic_speech_recognition/pipeline_base.hpp"

#include <set>
#include <string>

#include "openvino/genai/automatic_speech_recognition/generation_config.hpp"
#include "openvino/genai/automatic_speech_recognition/pipeline.hpp"

namespace {

const std::set<std::string> allowed_asr_ctor_properties = {
    ov::genai::word_timestamps.name(),
    ov::genai::forced_aligner.name(),
};

}  // namespace

namespace ov::genai {

void erase_allowed_asr_ctor_properties(ov::AnyMap& properties) {
    for (const std::string& property_name : allowed_asr_ctor_properties) {
        properties.erase(property_name);
    }
}

ASRStreamingSessionSlot ASRPipelineImplBase::acquire_streaming_session_slot() {
    const size_t limit = max_streaming_sessions();
    size_t live = m_live_streaming_sessions.load();
    do {
        OPENVINO_ASSERT(live < limit,
                        "The selected ASR model and backend support ",
                        limit,
                        " concurrent streaming session(s). Finish or destroy an existing session first",
                        limit == 1 ? " or use a backend with batching support (ATTENTION_BACKEND=PA for Qwen3-ASR)." : ".");
    } while (!m_live_streaming_sessions.compare_exchange_weak(live, live + 1));
    return ASRStreamingSessionSlot{&m_live_streaming_sessions};
}

}  // namespace ov::genai

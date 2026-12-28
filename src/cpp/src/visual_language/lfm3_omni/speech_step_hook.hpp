// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>
#include <optional>
#include <vector>

#include "continuous_batching/step_hook.hpp"
#include "continuous_batching/threaded_streamer.hpp"
#include "omni/speech_streamer_utils.hpp"
#include "visual_language/lfm3_omni/speech_core.hpp"

namespace ov::genai {

/// @brief Speech settings of one request, built by the caller of generate(); after_remove_request() stores the result.
struct LFM3SpeechPayload final : StepRequestPayload {
    LFM3SpeechPayload(LFM3SpeechRequest request,
                      SpeechStreamerGuard& speech_streamer,
                      std::shared_ptr<ThreadedStreamerWrapper> text_streamer);

    ~LFM3SpeechPayload() override;
    void end_inline_streamer();
    void finish_generation(EncodedGenerationResult& generation) override;

    const LFM3SpeechRequest request;
    /// @brief Must outlive the request.
    SpeechStreamerGuard& speech_streamer;
    /// @brief Optional worker joined by the caller after the final speech chunk has been delivered.
    const std::shared_ptr<ThreadedStreamerWrapper> text_streamer;
    // SDPA needs the callback status before the next language step.
    std::shared_ptr<StreamerBase> inline_streamer;
    /// @brief Set once the request finished, stopped or was cancelled.
    std::optional<LFM3SpeechResult> result;
};

/// @brief LFM3-Omni speech on SDPA and continuous batching: the sampler draws text tokens, the hook makes speech frames
/// with the depth decoder and feeds them back as <|audio_out|>. Requests without an LFM3SpeechPayload are untouched.
class LFM3SpeechStepHook : public IStepHook {
public:
    /// @param embedding The language model's token embedding, for the prompt mode marker.
    LFM3SpeechStepHook(std::unique_ptr<LFM3SpeechModels> models, EmbeddingsModel::Ptr embedding);

    GenerationConfig sampling_config(const GenerationConfig& text_config) const;

    std::unique_ptr<StepRequestState> before_add_request(ov::Tensor& inputs_embeds,
                                                         std::optional<ov::Tensor>& prompt_ids,
                                                         SamplingOverrides& sampling_overrides,
                                                         const std::shared_ptr<StepRequestPayload>& payload) override;
    void after_remove_request(StepRequestState& state,
                              const SequenceGroup::Ptr& request,
                              GenerationStatus status) override;
    std::vector<RequestOutcome> after_sampling(const std::vector<SequenceGroup::Ptr>& requests) override;

private:
    struct RequestState;

    static RequestState& as_request_state(StepRequestState& state);
    static RequestState& as_request_state(const SequenceGroup& request);

    /// @brief Records the slot of request sampled this step, and ends the request once its speech state or the
    /// sampler ended it. A speech model or streamer exception fails only this request.
    RequestOutcome after_slot(const SequenceGroup& request);

    /// @brief Records a speech frame sampled from the last hidden state of sequence.
    /// @return The codes of the frame, or nothing when a text streamer status already ended the request.
    std::optional<std::vector<int64_t>> accept_frame_slot(RequestState& state, const Sequence& sequence);

    /// @brief Records the text token the sampler drew this step.
    void accept_text_slot(RequestState& state, const Sequence& sequence);

    std::unique_ptr<LFM3SpeechModels> m_models;
    EmbeddingsModel::Ptr m_embedding;
};

}  // namespace ov::genai

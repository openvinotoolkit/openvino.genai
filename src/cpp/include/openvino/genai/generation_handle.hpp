// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>
#include <unordered_map>
#include <utility>

#include "openvino/genai/generation_config.hpp"
#include "openvino/genai/visibility.hpp"
#include "openvino/genai/perf_metrics.hpp"
#include "openvino/genai/visual_language/perf_metrics.hpp"

namespace ov::genai {

class ContinuousBatchingPipeline;

enum class GenerationStatus {
    RUNNING = 0, // Default status for ongoing generation
    FINISHED = 1, // Status set when generation has been finished
    IGNORED = 2, // Status set when generation run into out-of-memory condition and could not be continued
    CANCEL = 3, // Status set when generation handle is cancelled. The last prompt and all generated tokens will be dropped from history, KV cache will include history but last step.
    STOP = 4, // Status set when generation handle is stopped. History will be kept, KV cache will include the last prompt and generated tokens.
    FAILED = 5, // Status set after an unexpected request failure. Queued outputs remain readable before read() rethrows the original failure.
};

enum class GenerationFinishReason {
    NONE = 0, // Default value, when generation is not yet finished
    STOP = 1, // Generation finished due to an external stop request or by reaching EOS/stop-sequence
    LENGTH = 2, // Generation finished by reaching max_new_tokens limit
    TOOL_CALL = 3 // Generation stop invoked by tool calling parser
};

/// @brief Log-probabilities GenerationConfig::top_logprobs requests for one generated token.
struct TokenLogprobs {
    /// Token ids, the most likely first. Empty if logprobs covers the whole vocabulary: logprobs[i] then belongs to token id i.
    std::vector<int64_t> token_ids;
    std::vector<float> logprobs;
};

struct EncodedGenerationResult {
    // request ID - obsolete when handle API is approved as handle will connect results with prompts.
    uint64_t m_request_id;

    // in a generic case we have multiple generation results per initial prompt
    // depending on sampling parameters (e.g. beam search or parallel sampling)
    std::vector<std::vector<int64_t>> m_generation_ids;
    // scores
    std::vector<float> m_scores;
    // per-sequence finish reasons aligned with m_generation_ids / m_scores
    std::vector<GenerationFinishReason> m_finish_reasons;

    // Status of generation
    GenerationStatus m_status = GenerationStatus::RUNNING;
    
    // PerfMetrics but with empty tokenization/detokenization durations.
    PerfMetrics perf_metrics;

    // PerfMetrics with pipeline specifics metrics and empty tokenization/detokenization durations.
    // Applicable for pipelines with implemented extended metrics: SpeculativeDecoding Pipeline
    // To get metrics, it should be cast to corresponding class for extended perf metrics from pipeline
    // Cast to SDPerModelsPerfMetrics for SpeculativeDecoding
    std::shared_ptr<ExtendedPerfMetrics> extended_perf_metrics;

    // Accumulated intermediate hidden states per sequence.
    // Outer vector: per return sequence. Inner vector: one tensor per generation step.
    std::vector<std::vector<ov::Tensor>> m_intermediate_hidden_states;

    // Full prompt + generated token IDs (needed for talker input construction).
    // Outer vector: per return sequence, aligned with m_intermediate_hidden_states.
    std::vector<std::vector<int64_t>> m_full_token_ids;

    // GenerationConfig::top_logprobs results: m_top_logprobs[i][j] belongs to m_generation_ids[i][j].
    std::vector<std::vector<TokenLogprobs>> m_top_logprobs;

    // GenerationConfig::logprob_token_ids results: m_token_id_logprobs[i][j][k] is the log-probability
    // of logprob_token_ids[k] at the position of m_generation_ids[i][j].
    std::vector<std::vector<std::vector<float>>> m_token_id_logprobs;
};

struct GenerationResult {
    // request ID - obsolete when handle API is approved as handle will connect results with prompts.
    uint64_t m_request_id = 0;

    // in a generic case we have multiple generation results per initial prompt
    // depending on sampling parameters (e.g. beam search or parallel sampling)
    std::vector<std::string> m_generation_ids;
    // scores
    std::vector<float> m_scores;
    // per-sequence finish reasons aligned with m_generation_ids / m_scores
    std::vector<GenerationFinishReason> m_finish_reasons;

    // Status of generation
    GenerationStatus m_status = GenerationStatus::RUNNING;

    // PerfMetrics
    PerfMetrics perf_metrics;

    // PerfMetrics with pipeline specifics
    // Applicable for pipelines with implemented extended metrics: SpeculativeDecoding Pipeline
    // To get metrics, it should be cast to corresponding class for extended perf metrics from pipeline
    // Cast to SDPerModelsPerfMetrics for SpeculativeDecoding
    std::shared_ptr<ExtendedPerfMetrics> extended_perf_metrics;
};

struct GenerationOutput {
    std::vector<int64_t> generated_ids;
    std::vector<float> generated_log_probs;
    float score = 0;
    GenerationFinishReason finish_reason = GenerationFinishReason::NONE;
    // Per-token hidden states collected for Qwen3-Omni speech generation. Preview API: subject to change.
    std::vector<ov::Tensor> intermediate_hidden_states;
    // GenerationConfig::top_logprobs results: top_logprobs[i] belongs to generated_ids[i].
    std::vector<TokenLogprobs> top_logprobs;
    // GenerationConfig::logprob_token_ids results: token_id_logprobs[i][k] is the log-probability of
    // logprob_token_ids[k] at the position of generated_ids[i].
    std::vector<std::vector<float>> token_id_logprobs;
};

using GenerationOutputs = std::unordered_map<uint64_t, GenerationOutput>;

class GenerationStream;

class OPENVINO_GENAI_EXPORTS 
GenerationHandleImpl {
    friend class ContinuousBatchingPipeline;

    std::shared_ptr<GenerationStream> m_generation_stream;
    ov::genai::GenerationConfig m_sampling_params; 

public:
    GenerationHandleImpl(std::shared_ptr<GenerationStream> generation_stream, const ov::genai::GenerationConfig& sampling_params) :
    m_generation_stream(std::move(generation_stream)),
    m_sampling_params(sampling_params) {};

    ~GenerationHandleImpl();

    // There can be only one handle for a request
    GenerationHandleImpl(const GenerationHandleImpl&) = delete;
    GenerationHandleImpl& operator=(const GenerationHandleImpl&) = delete;

    /** Returns the current status without propagating a stored generation failure. */
    GenerationStatus get_status();

    /** Returns true when output or a stored failure is ready to be observed. */
    bool can_read();

    bool is_stopped();

    bool is_cancelled();

    void stop(GenerationFinishReason finish_reason = GenerationFinishReason::STOP);

    void cancel();

    /** Reads one queued iteration, or rethrows the original failure after queued output is drained. */
    GenerationOutputs read();
    /** Reads all output through normal completion, or drains queued output and rethrows the original failure. */
    std::vector<GenerationOutput> read_all();

    PerfMetrics get_perf_metrics() const;
    VLMPerfMetrics get_vlm_perf_metrics() const;
};

using GenerationHandle = std::shared_ptr<GenerationHandleImpl>;
}

// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <chrono>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "openvino/core/model.hpp"
#include "openvino/genai/common_types.hpp"
#include "openvino/genai/generation_config.hpp"
#include "openvino/genai/omni/speech_streamer_base.hpp"
#include "openvino/genai/omni/talker.hpp"
#include "openvino/genai/omni/talker_speech_config.hpp"
#include "openvino/genai/omni/text_source_base.hpp"
#include "openvino/genai/scheduler_config.hpp"
#include "openvino/runtime/infer_request.hpp"
#include "openvino/runtime/tensor.hpp"
#include "visual_language/qwen3_omni/talker_step_hook.hpp"
#include "visual_language/vlm_config.hpp"

namespace ov::genai {

/// @brief Closes an active speech streamer exactly once, on every exit path. Defined in the .cpp.
class SpeechStreamerGuard;

/// @brief Configuration for Qwen3-Omni speech generation.
struct Qwen3OmniSpeechConfig {
    int64_t codec_bos_id = -1;
    int64_t codec_eos_token_id = -1;
    int64_t codec_pad_id = -1;
    int64_t codec_nothink_id = -1;
    int64_t codec_think_bos_id = -1;
    int64_t codec_think_eos_id = -1;
    int64_t tts_bos_token_id = -1;
    int64_t tts_eos_token_id = -1;
    int64_t tts_pad_token_id = -1;
    int64_t im_start_token_id = -1;
    int64_t system_token_id = -1;
    int64_t user_token_id = -1;
    int64_t assistant_token_id = -1;
    int64_t audio_token_id = -1;
    int64_t image_token_id = -1;
    int64_t video_token_id = -1;
    size_t num_code_groups = 16;
    /// Waveform samples one codec frame decodes to, once past the code2wav warmup.
    size_t code2wav_samples_per_frame = 1920;
    size_t talker_hidden_size = 1024;
    std::map<std::string, int64_t> speaker_ids;

    // Talker generation parameters (loaded from generation_config.json)
    float talker_temperature = 0.9f;
    size_t talker_top_k = 50;
    float talker_repetition_penalty = 1.0f;
    size_t talker_max_new_tokens = 4096;
    size_t talker_vocab_size = 3072;
    // Token IDs in [vocab_size-1024, vocab_size) except codec_eos are suppressed
    std::vector<int64_t> talker_suppress_tokens;

    // CodePredictor sampling parameters (defaults match reference Qwen3-Omni;
    // overridable via generation_config.json keys: cp_temperature, cp_top_k)
    float cp_temperature = 1.0f;
    size_t cp_top_k = 50;

    /// @brief Initialize from VLMConfig.
    static Qwen3OmniSpeechConfig from_vlm_config(const VLMConfig& config);
};

/// @brief Continuous batching core of the talker; defined in the .cpp.
class Qwen3OmniTalkerContinuousBatching;

/// @brief Whether code2wav runs at bucketed frame counts (code2wav_bucket_frames()) on @p execution_devices.
/// On GPU, code2wav's convolutions run on oneDNN primitives that are created for each input shape, which
/// takes seconds per new frame count, and streaming with the default settings gives code2wav a new frame
/// count in each of its first 8 chunks.
bool code2wav_uses_frame_buckets(const std::vector<std::string>& execution_devices);

/// @brief Frame count that code2wav runs at for @p frames frames: 32, the next power of two up to 256, and
/// past 256 the next multiple of 64, so that a long (non-streamed) decode runs at most 63 extra frames.
/// Every streamed chunk with the default settings (up to 25 frames of left context plus 4) maps to 32, the
/// bucket that runs at load. Larger chunk settings move to the next bucket, which is created on its first
/// use: with audio_chunk_frames = 10, chunks reach 35 frames and run at 64.
size_t code2wav_bucket_frames(size_t frames);

/// @brief Copy @p codes [1, groups, frames] into @p padded as [1, groups, bucket], repeating the last frame.
/// code2wav is causal, so the padded frames change only the samples after those of the real frames.
void pad_code2wav_codes(const ov::Tensor& codes, size_t bucket, ov::Tensor& padded);

/// @brief Copy of the code2wav @p waveform without its last @p padded_samples samples.
ov::Tensor trim_code2wav_waveform(const ov::Tensor& waveform, size_t padded_samples);

/// @brief Speech generation pipeline for Qwen3-Omni.
/// Runs Talker + CodePredictor + Code2Wav after the Thinker completes text generation.
/// The talker runs on continuous batching when the properties carry ATTENTION_BACKEND="PA" or a scheduler_config,
/// else on a stateful infer request.
class Qwen3OmniSpeechPipeline : public Qwen3OmniTalkerFrameModel {
public:
    Qwen3OmniSpeechPipeline(const std::filesystem::path& model_dir,
                            const VLMConfig& config,
                            const std::string& device,
                            const ov::AnyMap& properties);

    /// @brief Construct from in-memory model IRs (blob deployment / per-submodel device placement).
    /// @param models_map Model name -> (IR string, weights tensor). Keys: "text_embeddings",
    ///                    "talker", "talker_text_embeddings", "talker_projections",
    ///                    "code_predictor", "code2wav".
    /// @param config Parsed VLM config (codec/token IDs, speaker_ids) from config.json.
    /// @param config_dir_path Directory holding generation_config.json (optional sampling defaults).
    /// @param device_mapping Submodel name -> device. Missing entries fall back to `default_device`.
    /// @param default_device Device used for submodels absent from `device_mapping`.
    Qwen3OmniSpeechPipeline(const ModelsMap& models_map,
                            const VLMConfig& config,
                            const std::filesystem::path& config_dir_path,
                            const std::map<std::string, std::string>& device_mapping,
                            const std::string& default_device,
                            const ov::AnyMap& properties);

    ~Qwen3OmniSpeechPipeline() override;

    /// @brief Check if all speech models were loaded successfully.
    bool is_available() const {
        return m_talker_available;
    }

    /// @brief Generate speech from thinker generation results.
    /// @param full_token_ids All token IDs from the full sequence (prompt + generated).
    /// @param all_intermediate_hidden_states Accumulated layer-14 hidden states [one tensor per step].
    /// @param speech_streamer Callback or OmniSpeechStreamerBase for streaming (monostate = batch mode).
    /// @param talker_speech_config Speech generation knobs. Reads `audio_chunk_frames`, `speaker`
    ///                              (variant: name or embedding tensor), `max_new_tokens`, `rng_seed`,
    ///                              and the `talker_*` / `cp_*` optional sampling overrides. Unset
    ///                              overrides keep the checkpoint defaults from `generation_config.json`.
    /// @return TalkerResults with `waveforms` (the [1, 1, audio_samples] waveform; empty
    ///         on no-op or failure) and `perf_metrics` (talker-side timing + sample count).
    /// @note Not thread-safe per instance — shares the pipeline's owned std::mt19937 and
    ///       ov::InferRequests across talker and CodePredictor sampling.
    TalkerResults generate_speech(const std::vector<int64_t>& full_token_ids,
                                 const std::vector<ov::Tensor>& all_intermediate_hidden_states,
                                 const OmniSpeechStreamerVariant& speech_streamer,
                                 const OmniTalkerSpeechConfig& talker_speech_config);

    /// @brief Generate speech from a live thinker -> talker bridge instead of a finished result.
    ///
    /// Consumes the stream incrementally: it prefills the talker as soon as the prompt and the
    /// thinker's first generated token have arrived, then pulls one more token per decode step. The
    /// talker therefore starts emitting codec frames while the thinker is still generating, which is
    /// what makes streamed audio arrive early. Blocking is deliberate — a decode step that padded
    /// where a real token was still coming would shift every later row and change the waveform.
    ///
    /// Produces the same output as the overload above for the same thinker output, so a fixed
    /// `rng_seed` gives a bit-identical waveform either way: both build the talker prefix and the
    /// trailing text rows through the same helpers, only the timing differs.
    ///
    /// @param text_source Read end of the bridge. Must not be null. Read from the calling thread,
    ///                    which OmniPipeline runs separately from the thinker's.
    /// @param speech_streamer @see the overload above.
    /// @param talker_speech_config @see the overload above.
    TalkerResults generate_speech(const std::shared_ptr<OmniTextSourceBase>& text_source,
                                 const OmniSpeechStreamerVariant& speech_streamer,
                                 const OmniTalkerSpeechConfig& talker_speech_config);

    /// @brief Source of the projected text row the talker adds to its input at each decode step.
    ///
    /// The talker consumes one row of assistant text per generated codec frame. The batch path has
    /// every row up front; the streaming path projects each row as the thinker produces the token.
    /// Both are hidden behind this interface so the decode loop is written once.
    class TrailingSupply {
    public:
        virtual ~TrailingSupply() = default;

        /// @brief `talker_hidden_size` floats for decode step `t`, valid until the next call.
        /// The supply pads itself (tts_eos then tts_pad) once the text runs out, so the decode loop
        /// can keep asking for as many steps as the talker wants to take. Null only when the text
        /// ran out because the thinker died: there is no response left to finish, so the loop stops.
        virtual const float* row(size_t t) = 0;
    };

    /// @brief Return precomputed speaker embedding for the named speaker. Throws if the model
    /// has no `talker_config.speaker_id` or the name doesn't match. Tensor shape is
    /// `[1, 1, talker_hidden_size]`, f32. Use to blend voices: weight-sum two named embeddings
    /// and assign the result to `OmniTalkerSpeechConfig::speaker` (the Tensor alternative).
    ov::Tensor get_speaker_embedding(const std::string& name) const;

    /// @brief List names of speakers available in the loaded model's `talker_config.speaker_id`.
    /// Returns an empty vector when the model exposes no named speakers.
    std::vector<std::string> list_speakers() const;

private:
    /// @brief Accumulates the thinker -> talker bridge into absolutely-indexed token and hidden-state
    /// arrays, blocking on the bridge only when asked for something that has not arrived yet.
    /// Defined in the .cpp: it is the only place read() is called.
    class ThinkerStream;

    /// @brief TrailingSupply over the fully precomputed trailing tensor (batch path).
    class TensorTrailingSupply;

    /// @brief TrailingSupply that pulls one token per step off a ThinkerStream (streaming path).
    class StreamingTrailingSupply;

    /// @brief Streams codec frames as audio chunks and assembles the final waveform; shared by both talker loops.
    class AudioChunker;

    Qwen3OmniSpeechConfig m_config;
    bool m_talker_available = false;

    // Thinker text embeddings (for embedding TTS special tokens)
    ov::InferRequest m_thinker_text_embeddings;

    /// @brief Stateful talker; empty when the talker runs on continuous batching.
    ov::InferRequest m_talker;
    /// @brief Talker on continuous batching with a Qwen3OmniTalkerStepHook; null for the stateful talker.
    std::unique_ptr<Qwen3OmniTalkerContinuousBatching> m_talker_cb;
    ov::InferRequest m_talker_text_embeddings;
    ov::InferRequest m_talker_projections;  // dual-output: text_projection + hidden_projection
    ov::InferRequest m_code_predictor;
    ov::InferRequest m_code2wav;

    // Pre-allocated scratch buffers reused across generate_speech() calls
    std::vector<float> m_talker_buf;
    ov::Tensor m_cp_embed_sum;
    ov::Tensor m_stack_codes_buf;

    // Scratch buffer for code2wav inputs padded to a bucketed frame count (see codes_to_wav()).
    ov::Tensor m_code2wav_padded_codes;

    // Constant embeddings pre-computed at pipeline construction. TTS specials are in
    // talker space (thinker embed -> text projection). Codec specials and speaker IDs
    // are in talker-embedding space. All are invariant for the life of the pipeline.
    ov::Tensor m_tts_bos_embed;
    ov::Tensor m_tts_eos_embed;
    ov::Tensor m_tts_pad_embed;
    std::unordered_map<int64_t, ov::Tensor> m_codec_special_embed;
    std::unordered_map<int64_t, ov::Tensor> m_speaker_embed;

    // Lowercased speaker name -> codec id. Built once at ctor time so resolve_speaker_id
    // does not rescan-and-lowercase the whole map on every generate_speech() call.
    std::unordered_map<std::string, int64_t> m_lower_speaker_ids;

    // Owned RNG for deterministic sampling. Reseeded at generate_speech() entry from the
    // caller-supplied rng_seed; shared across talker first-code sampling and all CodePredictor
    // steps so a single seed fully reproduces the audio output.
    std::mt19937 m_rng{0};

    // Per-instance scratch buffers for sample_top_k(). Previously thread_local statics inside
    // the function; now members because the function is no longer static (needs m_rng).
    std::vector<float> m_sample_scaled;
    std::vector<size_t> m_sample_indices;
    std::vector<size_t> m_sample_topk_indices;
    std::vector<float> m_sample_topk_probs;

    /// @brief Post-load initialization shared by both constructors. Validates submodel IO,
    /// detects hidden/vocab sizes, loads generation params from generation_config.json (if
    /// present under `config_dir`), and precomputes constant embeddings. Requires the six
    /// InferRequest members to already be populated.
    void initialize(const std::filesystem::path& config_dir);

    /// @brief Compile the talker as a stateful infer request, or on continuous batching when scheduler_config is set,
    /// and derive the talker vocab size and suppressed first codes from its logits.
    void load_talker(const std::shared_ptr<ov::Model>& model,
                     const std::string& device,
                     const ov::AnyMap& properties,
                     const std::optional<SchedulerConfig>& scheduler_config);

    /// @brief Resolve speaker name to codec token ID.
    int64_t resolve_speaker_id(const std::string& speaker) const;

    /// @brief Resolve `talker_speech_config.speaker` to the `[1, 1, talker_hidden_size]` embedding
    /// summed into the talker prefix: a caller-supplied tensor is validated and taken as is, a name
    /// is looked up among the precomputed embeddings.
    ov::Tensor resolve_speaker_embedding(const OmniTalkerSpeechConfig& talker_speech_config) const;

    /// @brief Whether a token stands in for audio / image / video content rather than text.
    bool is_multimodal_token(int64_t token_id) const;

    /// @brief Embed a token via thinker word embeddings (for TTS special tokens).
    /// @return Tensor [1, 1, thinker_hidden_size].
    ov::Tensor embed_thinker_token(int64_t token_id);

    /// @brief Embed a single token via talker text embeddings.
    /// @return Tensor [1, 1, talker_hidden_size].
    ov::Tensor embed_talker_token(int64_t token_id);

    /// @brief Project thinker hidden state through text projection.
    /// @param hidden_state [1, seq_len, thinker_hidden_size]
    /// @return [1, seq_len, talker_hidden_size]
    ov::Tensor project_text(const ov::Tensor& hidden_state);

    /// @brief Project thinker intermediate hidden state through hidden projection.
    /// @param hidden_state [1, seq_len, thinker_hidden_size]
    /// @return [1, seq_len, talker_hidden_size]
    ov::Tensor project_hidden(const ov::Tensor& hidden_state);

    /// @brief Project one thinker token into talker space: word embedding -> text projection.
    /// @return Tensor [1, 1, talker_hidden_size].
    ov::Tensor project_thinker_token(int64_t token_id);

    /// @brief Locate the assistant segment the talker speaks — the last `<|im_start|>` followed by
    /// `assistant`.
    /// @return `{seg_start, seg_end}`, where `seg_start` indexes that `<|im_start|>` and `seg_end` is
    ///         the exclusive end of the segment: the next `<|im_start|>`, or `tokens.size()`. So a
    ///         `<|im_start|>` the thinker *generates* cuts the segment short — pathological input,
    ///         preserved from the original single-pass implementation. `nullopt` when the sequence
    ///         holds no assistant segment at all, which leaves the talker nothing to say.
    std::optional<std::pair<size_t, size_t>> find_last_assistant_segment(const std::vector<int64_t>& tokens) const;

    /// @brief Build the talker prefill input: every user segment that closes before `seg_start`,
    /// then the 9-row assistant block (3 header rows, the codec specials, the speaker, tts_bos, and
    /// the first generated token).
    /// @param tokens Must hold at least `seg_start + 3` entries; positions past the assistant header
    ///               are not read, so the streaming path can call this before the thinker finishes.
    /// @param hidden_states Thinker hidden states indexed by *absolute* token position. Only read for
    ///                      multimodal tokens inside user segments, all of which precede `seg_start`.
    /// @param row8_token The assistant segment's 4th token (its first generated one), or nullopt when
    ///                   the thinker has not produced any — then the block is 8 rows instead of 9.
    /// @param speaker_embed Speaker embedding `[1, 1, talker_hidden_size]` summed with tts_pad in
    ///                      the talker prefix. Caller owns shape validation.
    /// @return talker_input_embeds `[1, prefix_len, talker_hidden_size]`.
    ov::Tensor build_talker_prefix(const std::vector<int64_t>& tokens,
                                   const std::vector<ov::Tensor>& hidden_states,
                                   size_t seg_start,
                                   std::optional<int64_t> row8_token,
                                   const ov::Tensor& speaker_embed);

    /// @brief Project the assistant text the decode loop consumes one row per step: segment
    /// positions 4 and up (0-2 are the header, 3 is the prefix's last row), closed by tts_eos.
    /// @return trailing_text_hidden `[1, max(seg_len - 4, 0) + 1, talker_hidden_size]`.
    ov::Tensor build_trailing(const std::vector<int64_t>& tokens, size_t seg_start, size_t seg_end);

    /// @brief Build the talker input embeddings from thinker outputs.
    /// @param speaker_embed Speaker embedding `[1, 1, talker_hidden_size]` summed with tts_pad in
    ///                      the talker prefix. Caller owns shape validation.
    /// @return Pair of (talker_input_embeds, trailing_text_hidden). Both `[1, 0, hidden]` when the
    ///         sequence holds nothing speakable.
    std::pair<ov::Tensor, ov::Tensor> build_talker_input(const std::vector<int64_t>& full_token_ids,
                                                         const std::vector<ov::Tensor>& all_intermediate_hidden_states,
                                                         const ov::Tensor& speaker_embed);

    /// @brief Prefill the talker on `talker_input`, then run the codec decode loop until EOS, the
    /// token budget, or the speech streamer says to stop — pulling one text row per step from
    /// `trailing`. Shared by both generate_speech() overloads; everything that differs between them
    /// is decided before this is called.
    /// @param streamer_guard Owns the speech streamer for the enclosing generate_speech() call; closed
    ///                       here as soon as the last chunk is out, before the full waveform is assembled.
    /// @param start_time When the enclosing generate_speech() was entered, for the perf record.
    TalkerResults run_talker(const ov::Tensor& talker_input,
                             TrailingSupply& trailing,
                             SpeechStreamerGuard& streamer_guard,
                             const OmniTalkerSpeechConfig& talker_speech_config,
                             std::chrono::steady_clock::time_point start_time);

    /// @brief The decode loop of run_talker() on continuous batching: one request, one step() per frame, with the
    /// trailing row of the next frame handed over before each step.
    /// @param payload The request; codes and the code predictor settings are read and written by the step hook.
    /// @return False when the trailing supply ran dry because the thinker died.
    bool run_talker_on_continuous_batching(const std::shared_ptr<Qwen3OmniTalkerPayload>& payload,
                                           const GenerationConfig& generation_config,
                                           TrailingSupply& trailing,
                                           AudioChunker& chunker);

    /// @brief Run the CodePredictor mini-loop for one talker step.
    /// Drives the single-step stateful CodePredictor graph num_code_groups-1 times. Sampling and
    /// codec embedding are in-graph: each call returns the sampled code and its embedding, which is
    /// fed back as the next step's input.
    /// @param talker_hidden_state The last hidden state from talker [1, 1, talker_hidden_size].
    /// @param first_code The first codec code from talker sampling.
    /// @param cp_temperature Resolved CodePredictor temperature for this call.
    /// @param cp_top_k Resolved CodePredictor top-k for this call.
    /// @param rng Draws the seed of each CodePredictor step.
    /// @return Pair of (additional_codes, codec_embeddings_sum) where codec_embeddings_sum is the
    ///         first-code embedding plus all step-specific codec embeddings [1, 1, hidden_size].
    std::pair<std::vector<int64_t>, ov::Tensor> predict_codes(const ov::Tensor& talker_hidden_state,
                                                              int64_t first_code,
                                                              float cp_temperature,
                                                              size_t cp_top_k,
                                                              std::mt19937& rng) override;

    const std::vector<int64_t>& talker_suppress_tokens() const override {
        return m_config.talker_suppress_tokens;
    }

    /// @brief Whether code2wav runs at bucketed frame counts right now, see code2wav_uses_frame_buckets().
    /// Asked again for every decode instead of once at load: with an AUTO device, the execution device
    /// can be the CPU at load and change to the GPU later.
    bool code2wav_runs_bucketed();

    /// @brief Convert codec codes [1, num_code_groups, frames] to waveform.
    /// With code2wav_runs_bucketed(), the frames are padded to a bucketed count and the samples of
    /// the padded frames are trimmed. code2wav is causal, so the result is the unpadded decode up to
    /// the numeric differences between input shapes.
    ov::Tensor codes_to_wav(const ov::Tensor& codes);

    /// @brief Stack frames [begin, end) of codes into m_stack_codes_buf.
    /// @return m_stack_codes_buf with shape [1, num_code_groups, end - begin].
    ov::Tensor stack_codes_range(const std::vector<std::vector<int64_t>>& codes, size_t begin, size_t end);

    /// @brief Convert frames [begin, end) of codes to waveform for one streamed chunk.
    /// @param left_context_frames Up to this many frames before begin are decoded as context and then dropped.
    ov::Tensor decode_chunk(const std::vector<std::vector<int64_t>>& codes,
                            size_t begin,
                            size_t end,
                            size_t left_context_frames);

    /// @brief Reset talker KV cache state.
    void reset_talker();

    /// @brief Sample from logits with temperature, top-k, repetition penalty, and token suppression.
    /// @note Member function (mutates m_rng and scratch buffers). Uses this instance's RNG so
    ///       talker and CodePredictor draws come from a single seeded stream.
    int64_t sample_top_k(const float* logits,
                         size_t vocab_size,
                         float temperature,
                         size_t top_k,
                         float repetition_penalty,
                         const std::vector<int64_t>& generated_tokens,
                         const std::vector<int64_t>& suppress_tokens = {});
};

}  // namespace ov::genai

// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "visual_language/qwen3_omni/speech_pipeline.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <nlohmann/json.hpp>
#include <numeric>
#include <random>
#include <set>

#include "continuous_batching/pipeline_impl.hpp"
#include "json_utils.hpp"
#include "logger.hpp"
#include "omni/speech_streamer_utils.hpp"
#include "openvino/openvino.hpp"
#include "utils.hpp"

namespace {

/// @brief Compilation properties for one speech submodel.
ov::AnyMap speech_compilation_props(const ov::AnyMap& properties,
                                    const std::string& device,
                                    bool force_fp32,
                                    const std::string& model_name) {
    ov::AnyMap props = properties;
    if (force_fp32 && device.find("GPU") != std::string::npos) {
        props[ov::hint::inference_precision.name()] = ov::element::f32;
        GENAI_DEBUG("Speech: forcing f32 precision for %s on %s", model_name.c_str(), device.c_str());
    }
    return props;
}

/// @brief Plugin properties of the speech submodels, and the scheduler config of a talker that runs on continuous
/// batching.
struct SpeechBackend {
    ov::AnyMap plugin_properties;
    std::optional<ov::genai::SchedulerConfig> talker_scheduler_config;
};

SpeechBackend split_speech_backend(const ov::AnyMap& properties) {
    const bool talker_on_paged_attention = ov::genai::utils::explicitly_requires_paged_attention(properties);
    auto [plugin_properties, attention_backend] = ov::genai::utils::extract_attention_backend(properties);
    if (!talker_on_paged_attention) {
        return {std::move(plugin_properties), std::nullopt};
    }
    auto latency_config = ov::genai::utils::get_latency_oriented_scheduler_config();
    // A restored prefix recomputes the last prompt row alone, which changes its numerics against a full prefill;
    // talker prompts are rarely shared anyway.
    latency_config.enable_prefix_caching = false;
    auto [talker_properties, scheduler_config] =
        ov::genai::utils::extract_scheduler_config(plugin_properties, latency_config);
    return {std::move(talker_properties), scheduler_config};
}

/// @brief Wrap a finished waveform (or nothing) into TalkerResults, stamping how long the call took.
ov::genai::TalkerResults build_speech_result(ov::Tensor waveform,
                                            std::chrono::steady_clock::time_point start_time) {
    ov::genai::TalkerResults result;
    if (waveform && waveform.get_size() > 0) {
        result.perf_metrics.num_generated_samples = waveform.get_size();
        result.waveforms.push_back(std::move(waveform));
    }
    const auto duration_us =
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start_time).count();
    result.perf_metrics.generation_time_ms = static_cast<float>(duration_us) / 1000.0f;
    return result;
}

}  // namespace

namespace ov::genai {

/// @brief The talker on an embedder-less continuous batching core with a step hook. It derives from
/// ContinuousBatchingPipeline only to reach the protected core class and its request payloads.
class Qwen3OmniTalkerContinuousBatching final : public ContinuousBatchingPipeline {
public:
    Qwen3OmniTalkerContinuousBatching(const std::shared_ptr<ov::Model>& model,
                                      const SchedulerConfig& scheduler_config,
                                      const std::string& device,
                                      const ov::AnyMap& properties,
                                      const GenerationConfig& generation_config,
                                      std::shared_ptr<IStepHook> step_hook)
        : m_core(std::make_shared<Core>(model,
                                        /*inputs_embedder=*/nullptr,
                                        Tokenizer{},
                                        scheduler_config,
                                        device,
                                        properties,
                                        generation_config)) {
        m_core->set_step_hook(std::move(step_hook));
        m_impl = m_core;
    }

    /// @brief Queues the request of payload; step() runs it.
    GenerationHandle add_talker_request(uint64_t request_id,
                                        const std::shared_ptr<Qwen3OmniTalkerPayload>& payload,
                                        const GenerationConfig& generation_config) {
        // The pipeline holds no other request: each talker call adds one and steps until it is removed.
        return m_core->_add_request(request_id,
                                    payload->talker_input,
                                    generation_config,
                                    std::nullopt,
                                    std::nullopt,
                                    payload);
    }

private:
    class Core final : public ContinuousBatchingImpl {
    public:
        using ContinuousBatchingImpl::_add_request;
        using ContinuousBatchingImpl::ContinuousBatchingImpl;
    };

    std::shared_ptr<Core> m_core;
};

namespace {

/// @brief Give up on speech: close the speech streamer, if one is listening, and hand back an empty
/// but timed result. Whatever was generated so far is dropped. The caller logs why.
TalkerResults abandon_speech(SpeechStreamerGuard& streamer_guard,
                             std::chrono::steady_clock::time_point start_time) {
    streamer_guard.end();
    return build_speech_result(ov::Tensor{}, start_time);
}

}  // namespace

// --- code2wav frame buckets ---

bool code2wav_uses_frame_buckets(const std::vector<std::string>& execution_devices) {
    return std::any_of(execution_devices.begin(), execution_devices.end(), [](const std::string& device) {
        return device.find("GPU") != std::string::npos;
    });
}

size_t code2wav_bucket_frames(size_t frames) {
    size_t bucket = 32;
    while (bucket < frames && bucket < 256) {
        bucket *= 2;
    }
    if (bucket < frames) {
        bucket = (frames + 63) / 64 * 64;
    }
    return bucket;
}

void pad_code2wav_codes(const ov::Tensor& codes, size_t bucket, ov::Tensor& padded) {
    const auto shape = codes.get_shape();
    OPENVINO_ASSERT(shape.size() == 3 && shape[0] == 1, "code2wav codes must be [1, groups, frames], got ", shape);
    const size_t groups = shape[1];
    const size_t frames = shape[2];
    OPENVINO_ASSERT(frames > 0 && frames <= bucket, "Cannot pad ", frames, " code2wav frames to ", bucket);
    if (padded && padded.get_element_type() == ov::element::i64) {
        padded.set_shape({1, groups, bucket});  // reallocates only when it grows
    } else {
        padded = ov::Tensor(ov::element::i64, {1, groups, bucket});
    }
    const auto* src = codes.data<const int64_t>();
    auto* dst = padded.data<int64_t>();
    for (size_t group = 0; group < groups; group++) {
        const int64_t* row = src + group * frames;
        int64_t* out = dst + group * bucket;
        std::copy_n(row, frames, out);
        std::fill(out + frames, out + bucket, row[frames - 1]);
    }
}

ov::Tensor trim_code2wav_waveform(const ov::Tensor& waveform, size_t padded_samples) {
    const auto shape = waveform.get_shape();
    if (padded_samples == 0) {
        ov::Tensor result(waveform.get_element_type(), shape);
        waveform.copy_to(result);
        return result;
    }
    OPENVINO_ASSERT(shape.size() == 3 && shape[0] == 1 && shape[1] == 1 && shape[2] > padded_samples,
                    "code2wav returned a waveform of shape ",
                    shape,
                    ", which does not hold more than the ",
                    padded_samples,
                    " samples of the padded frames");
    ov::Tensor result(waveform.get_element_type(), {1, 1, shape[2] - padded_samples});
    std::memcpy(result.data(), waveform.data(), result.get_byte_size());
    return result;
}

// --- Qwen3OmniSpeechConfig ---

Qwen3OmniSpeechConfig Qwen3OmniSpeechConfig::from_vlm_config(const VLMConfig& config) {
    Qwen3OmniSpeechConfig sc;
    sc.codec_bos_id = config.talker_codec_bos_id;
    sc.codec_eos_token_id = config.talker_codec_eos_token_id;
    sc.codec_pad_id = config.talker_codec_pad_id;
    sc.codec_nothink_id = config.talker_codec_nothink_id;
    sc.codec_think_bos_id = config.talker_codec_think_bos_id;
    sc.codec_think_eos_id = config.talker_codec_think_eos_id;
    sc.tts_bos_token_id = config.tts_bos_token_id;
    sc.tts_eos_token_id = config.tts_eos_token_id;
    sc.tts_pad_token_id = config.tts_pad_token_id;
    sc.im_start_token_id = config.im_start_token_id;
    sc.system_token_id = config.system_token_id;
    sc.user_token_id = config.user_token_id;
    sc.assistant_token_id = config.assistant_token_id;
    sc.audio_token_id = config.audio_token_id;
    sc.image_token_id = config.image_token_id;
    sc.video_token_id = config.video_token_id;
    sc.num_code_groups = config.talker_num_code_groups;
    const auto& rates = config.code2wav_config_upsample_rates;
    const auto& ratios = config.code2wav_config_upsampling_ratios;
    sc.code2wav_samples_per_frame = std::accumulate(rates.begin(), rates.end(), size_t{1}, std::multiplies<>()) *
                                    std::accumulate(ratios.begin(), ratios.end(), size_t{1}, std::multiplies<>());
    sc.speaker_ids = config.speaker_ids;

    OPENVINO_ASSERT(sc.codec_bos_id >= 0 && sc.codec_eos_token_id >= 0 && sc.codec_pad_id >= 0 &&
                        sc.codec_nothink_id >= 0 && sc.codec_think_bos_id >= 0 && sc.codec_think_eos_id >= 0,
                    "Qwen3-Omni speech: talker_config codec IDs missing from config.json "
                    "(codec_bos_id / codec_eos_token_id / codec_pad_id / codec_nothink_id / "
                    "codec_think_bos_id / codec_think_eos_id are required for speech generation).");
    return sc;
}

// --- Qwen3OmniSpeechPipeline ---

Qwen3OmniSpeechPipeline::Qwen3OmniSpeechPipeline(const std::filesystem::path& model_dir,
                                                 const VLMConfig& config,
                                                 const std::string& device,
                                                 const ov::AnyMap& properties)
    : m_config(Qwen3OmniSpeechConfig::from_vlm_config(config)) {
    const SpeechBackend backend = split_speech_backend(properties);
    auto read_model = [&](const std::string& filename) -> std::shared_ptr<ov::Model> {
        auto path = model_dir / (filename + ".xml");
        if (!std::filesystem::exists(path)) {
            return nullptr;
        }
        return utils::singleton_core().read_model(path);
    };
    // Load all 6 speech sub-models (all optional). See speech_compilation_props() for the
    // per-submodel GPU precision rules.
    auto load_model = [&](const std::string& filename, bool force_fp32 = false) -> ov::InferRequest {
        auto model = read_model(filename);
        if (!model) {
            return {};
        }
        auto compilation_props = speech_compilation_props(backend.plugin_properties, device, force_fp32, filename);
        auto compiled = utils::singleton_core().compile_model(model, device, compilation_props);
        return compiled.create_infer_request();
    };

    // Load thinker text embeddings for TTS special token embedding
    m_thinker_text_embeddings = load_model("openvino_text_embeddings_model");

    load_talker(read_model("openvino_talker_model"),
                device,
                backend.plugin_properties,
                backend.talker_scheduler_config);
    m_talker_text_embeddings = load_model("openvino_talker_text_embeddings_model");
    m_talker_projections = load_model("openvino_talker_projections_model");
    m_code_predictor = load_model("openvino_code_predictor_model", true);
    m_code2wav = load_model("openvino_code2wav_model");

    initialize(model_dir);
}

Qwen3OmniSpeechPipeline::Qwen3OmniSpeechPipeline(const ModelsMap& models_map,
                                                 const VLMConfig& config,
                                                 const std::filesystem::path& config_dir_path,
                                                 const std::map<std::string, std::string>& device_mapping,
                                                 const std::string& default_device,
                                                 const ov::AnyMap& properties)
    : m_config(Qwen3OmniSpeechConfig::from_vlm_config(config)) {
    const SpeechBackend backend = split_speech_backend(properties);
    auto read_model = [&](const std::string& name) -> std::shared_ptr<ov::Model> {
        auto it = models_map.find(name);
        if (it == models_map.end()) {
            return nullptr;
        }
        const auto& [ir, weights] = it->second;
        return utils::singleton_core().read_model(ir, weights);
    };
    auto device_of = [&](const std::string& name) -> const std::string& {
        auto dev_it = device_mapping.find(name);
        return dev_it != device_mapping.end() ? dev_it->second : default_device;
    };
    // Compile each submodel from its in-memory IR + weights, placing it on the device named in
    // device_mapping (falling back to default_device). Submodels absent from models_map stay empty
    // and trip the availability check in initialize().
    auto load_model = [&](const std::string& name, bool force_fp32 = false) -> ov::InferRequest {
        auto model = read_model(name);
        if (!model) {
            return {};
        }
        const std::string& device = device_of(name);
        auto compilation_props = speech_compilation_props(backend.plugin_properties, device, force_fp32, name);
        auto compiled = utils::singleton_core().compile_model(model, device, compilation_props);
        return compiled.create_infer_request();
    };

    m_thinker_text_embeddings = load_model("text_embeddings");
    load_talker(read_model("talker"), device_of("talker"), backend.plugin_properties, backend.talker_scheduler_config);
    m_talker_text_embeddings = load_model("talker_text_embeddings");
    m_talker_projections = load_model("talker_projections");
    m_code_predictor = load_model("code_predictor", true);
    m_code2wav = load_model("code2wav");

    initialize(config_dir_path);
}

Qwen3OmniSpeechPipeline::~Qwen3OmniSpeechPipeline() = default;

void Qwen3OmniSpeechPipeline::load_talker(const std::shared_ptr<ov::Model>& model,
                                          const std::string& device,
                                          const ov::AnyMap& properties,
                                          const std::optional<SchedulerConfig>& scheduler_config) {
    if (!model) {
        return;
    }
    // Detect vocab_size from talker logits output and build suppress_tokens list
    // Suppress tokens in [vocab_size-1024, vocab_size) except codec_eos_token_id
    const auto logits_pshape = model->output("logits").get_partial_shape();
    if (logits_pshape.rank().is_static()) {
        auto vocab_dim = logits_pshape[logits_pshape.rank().get_length() - 1];
        if (vocab_dim.is_static()) {
            m_config.talker_vocab_size = static_cast<size_t>(vocab_dim.get_length());
            auto suppress_start = static_cast<int64_t>(m_config.talker_vocab_size) - 1024;
            if (suppress_start < 0)
                suppress_start = 0;
            for (int64_t i = suppress_start; i < static_cast<int64_t>(m_config.talker_vocab_size); i++) {
                if (i != m_config.codec_eos_token_id) {
                    m_config.talker_suppress_tokens.push_back(i);
                }
            }
            GENAI_INFO("Speech: suppressing %zu special tokens in range [%lld, %zu)",
                       m_config.talker_suppress_tokens.size(),
                       (long long)suppress_start,
                       m_config.talker_vocab_size);
        }
    }

    // FP32 on GPU stays required for the speech models (see speech_compilation_props()); the continuous batching
    // talker is not validated on GPU.
    const auto compilation_props = speech_compilation_props(properties, device, false, "talker");
    if (!scheduler_config) {
        m_talker = utils::singleton_core().compile_model(model, device, compilation_props).create_infer_request();
        return;
    }
    // The pipeline default EOS spares the empty tokenizer; the step hook ends a request on codec EOS itself.
    GenerationConfig talker_defaults;
    talker_defaults.set_eos_token_id(m_config.codec_eos_token_id);
    m_talker_cb = std::make_unique<Qwen3OmniTalkerContinuousBatching>(model,
                                                                      *scheduler_config,
                                                                      device,
                                                                      compilation_props,
                                                                      talker_defaults,
                                                                      std::make_shared<Qwen3OmniTalkerStepHook>(*this));
    GENAI_INFO("Speech: talker runs on continuous batching");
}

void Qwen3OmniSpeechPipeline::initialize(const std::filesystem::path& config_dir) {
    // All speech models must be present for speech generation
    m_talker_available = (m_talker || m_talker_cb) && m_talker_text_embeddings && m_talker_projections &&
                         m_code_predictor && m_code2wav && m_thinker_text_embeddings;

    if (!m_talker_available) {
        return;
    }
    auto output_pshape = m_talker_projections.get_compiled_model().output("text_projection").get_partial_shape();
    OPENVINO_ASSERT(output_pshape.rank().is_static() && output_pshape.rank().get_length() >= 2,
                    "Talker text projection output must have at least 2 dimensions");
    auto last_dim = output_pshape[output_pshape.rank().get_length() - 1];
    OPENVINO_ASSERT(last_dim.is_static(), "Talker text projection output last dimension must be static");
    m_config.talker_hidden_size = static_cast<size_t>(last_dim.get_length());
    OPENVINO_ASSERT(m_config.talker_hidden_size > 0,
                    "Failed to detect talker hidden size from text projection model");

    {
        auto cp_inputs = m_code_predictor.get_compiled_model().inputs();
        auto has_cp_input = [&](const std::string& name) {
            return std::any_of(cp_inputs.begin(), cp_inputs.end(), [&](const ov::Output<const ov::Node>& port) {
                return port.get_any_name() == name;
            });
        };
        auto cp_outputs = m_code_predictor.get_compiled_model().outputs();
        auto has_cp_output = [&](const std::string& name) {
            return std::any_of(cp_outputs.begin(), cp_outputs.end(), [&](const ov::Output<const ov::Node>& port) {
                return port.get_any_name() == name;
            });
        };

        // Single-step stateful CodePredictor API: the graph runs one inner step per infer() and
        // hides its KV cache as state; this pipeline drives the num_code_groups-1 step loop.
        // Sampling and codec embedding are in-graph, so the graph emits the sampled `code` and its
        // `token_embed` directly (no separate codec_embedding weights file needed).
        OPENVINO_ASSERT(has_cp_input("inputs_embeds"), "CodePredictor: missing 'inputs_embeds' input");
        OPENVINO_ASSERT(has_cp_input("attention_mask"), "CodePredictor: missing 'attention_mask' input");
        OPENVINO_ASSERT(has_cp_input("position_ids"), "CodePredictor: missing 'position_ids' input");
        OPENVINO_ASSERT(has_cp_input("step"), "CodePredictor: missing 'step' input (expected single-step API)");
        OPENVINO_ASSERT(has_cp_input("seed"), "CodePredictor: missing 'seed' input");
        OPENVINO_ASSERT(has_cp_input("temperature"), "CodePredictor: missing 'temperature' input");
        OPENVINO_ASSERT(has_cp_input("top_k"), "CodePredictor: missing 'top_k' input");
        OPENVINO_ASSERT(has_cp_output("code"), "CodePredictor: missing 'code' output");
        OPENVINO_ASSERT(has_cp_output("token_embed"), "CodePredictor: missing 'token_embed' output");
    }

    // Pre-allocate scratch buffers that are reused across generate_speech() calls
    m_cp_embed_sum = ov::Tensor(ov::element::f32, {1, 1, m_config.talker_hidden_size});

    if (m_config.speaker_ids.empty()) {
        m_talker_available = false;
    }

    // Load talker and CodePredictor generation parameters from generation_config.json.
    // CP defaults (1.0 / 50) match the reference Qwen3-Omni implementation; json keys
    // cp_temperature / cp_top_k may override them if present.
    auto gen_config_path = config_dir / "generation_config.json";
    if (std::filesystem::exists(gen_config_path)) {
        std::ifstream f(gen_config_path);
        auto gen_data = nlohmann::json::parse(f);
        utils::read_json_param(gen_data, "talker_temperature", m_config.talker_temperature);
        utils::read_json_param(gen_data, "talker_top_k", m_config.talker_top_k);
        utils::read_json_param(gen_data, "talker_repetition_penalty", m_config.talker_repetition_penalty);
        utils::read_json_param(gen_data, "talker_max_new_tokens", m_config.talker_max_new_tokens);
        utils::read_json_param(gen_data, "cp_temperature", m_config.cp_temperature);
        utils::read_json_param(gen_data, "cp_top_k", m_config.cp_top_k);
        GENAI_INFO("Speech: talker params: temp=%.2f, top_k=%zu, rep_penalty=%.2f, max_tokens=%zu",
                    m_config.talker_temperature,
                    m_config.talker_top_k,
                    m_config.talker_repetition_penalty,
                    m_config.talker_max_new_tokens);
        GENAI_INFO("Speech: code_predictor params: temp=%.2f, top_k=%zu", m_config.cp_temperature, m_config.cp_top_k);
    }

    // Pre-compute constant embeddings. These depend only on model weights and
    // static config, so hoisting them out of generate_speech() saves ~12 inference
    // calls per call at the cost of a one-shot warm-up during pipeline construction.
    if (m_talker_available) {
        m_tts_bos_embed = project_text(embed_thinker_token(m_config.tts_bos_token_id));
        m_tts_eos_embed = project_text(embed_thinker_token(m_config.tts_eos_token_id));
        m_tts_pad_embed = project_text(embed_thinker_token(m_config.tts_pad_token_id));

        const std::array<int64_t, 5> codec_specials{m_config.codec_nothink_id,
                                                    m_config.codec_think_bos_id,
                                                    m_config.codec_think_eos_id,
                                                    m_config.codec_pad_id,
                                                    m_config.codec_bos_id};
        for (auto id : codec_specials) {
            m_codec_special_embed.emplace(id, embed_talker_token(id));
        }

        for (const auto& [name, id] : m_config.speaker_ids) {
            m_speaker_embed.emplace(id, embed_talker_token(id));
            std::string lower_name = name;
            std::transform(lower_name.begin(), lower_name.end(), lower_name.begin(), [](unsigned char c) {
                return std::tolower(c);
            });
            m_lower_speaker_ids.emplace(std::move(lower_name), id);
        }

        // On GPU, run the smallest code2wav bucket once now, so that its one-time primitive creation
        // happens at load and not when the first audio chunk is due. With the default chunk settings,
        // every streamed chunk runs at this bucket.
        if (code2wav_runs_bucketed()) {
            ov::Tensor warmup_codes(ov::element::i64, {1, m_config.num_code_groups, code2wav_bucket_frames(1)});
            std::fill_n(warmup_codes.data<int64_t>(), warmup_codes.get_size(), int64_t{0});
            m_code2wav.set_tensor("codes", warmup_codes);
            m_code2wav.infer();
        }
    }
}

ov::Tensor Qwen3OmniSpeechPipeline::get_speaker_embedding(const std::string& name) const {
    OPENVINO_ASSERT(!m_lower_speaker_ids.empty(),
                    "Talker::get_speaker_embedding: model has no named speakers; "
                    "ensure 'talker_config.speaker_id' is defined in config.json");
    std::string lower = name;
    std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) {
        return std::tolower(c);
    });
    auto it = m_lower_speaker_ids.find(lower);
    OPENVINO_ASSERT(it != m_lower_speaker_ids.end(),
                    "Talker::get_speaker_embedding: unknown speaker '",
                    name,
                    "'. Use list_speakers() to enumerate available names.");
    // Copy so caller can blend without mutating our internal cache.
    const auto& cached = m_speaker_embed.at(it->second);
    ov::Tensor copy(cached.get_element_type(), cached.get_shape());
    cached.copy_to(copy);
    return copy;
}

std::vector<std::string> Qwen3OmniSpeechPipeline::list_speakers() const {
    std::vector<std::string> names;
    names.reserve(m_config.speaker_ids.size());
    for (const auto& [name, id] : m_config.speaker_ids) {
        names.push_back(name);
    }
    return names;
}

int64_t Qwen3OmniSpeechPipeline::resolve_speaker_id(const std::string& speaker) const {
    if (!speaker.empty() && !m_lower_speaker_ids.empty()) {
        std::string lower_speaker = speaker;
        std::transform(lower_speaker.begin(), lower_speaker.end(), lower_speaker.begin(), [](unsigned char c) {
            return std::tolower(c);
        });
        auto it = m_lower_speaker_ids.find(lower_speaker);
        if (it != m_lower_speaker_ids.end()) {
            return it->second;
        }
    }
    // Fallback: use first available speaker
    if (!m_config.speaker_ids.empty()) {
        return m_config.speaker_ids.begin()->second;
    }
    OPENVINO_THROW("No speaker IDs available in model config. "
                   "Ensure 'talker_config.speaker_id' is defined in config.json");
}

ov::Tensor Qwen3OmniSpeechPipeline::resolve_speaker_embedding(
    const OmniTalkerSpeechConfig& talker_speech_config) const {
    if (std::holds_alternative<ov::Tensor>(talker_speech_config.speaker)) {
        const auto& tensor = std::get<ov::Tensor>(talker_speech_config.speaker);
        const auto& shape = tensor.get_shape();
        OPENVINO_ASSERT(shape.size() == 3 && shape[0] == 1 && shape[1] == 1 &&
                            shape[2] == m_config.talker_hidden_size,
                        "speaker embedding must have shape [1, 1, ",
                        m_config.talker_hidden_size,
                        "], got ",
                        shape);
        return tensor;
    }
    const auto& speaker_name = std::get<std::string>(talker_speech_config.speaker);
    return m_speaker_embed.at(resolve_speaker_id(speaker_name));
}

bool Qwen3OmniSpeechPipeline::is_multimodal_token(int64_t token_id) const {
    return token_id == m_config.audio_token_id || token_id == m_config.image_token_id ||
           token_id == m_config.video_token_id;
}

ov::Tensor Qwen3OmniSpeechPipeline::embed_thinker_token(int64_t token_id) {
    ov::Tensor input(ov::element::i64, {1, 1});
    input.data<int64_t>()[0] = token_id;
    m_thinker_text_embeddings.set_tensor("input", input);
    m_thinker_text_embeddings.infer();
    auto result = m_thinker_text_embeddings.get_tensor("inputs_embeds");
    ov::Tensor copy(result.get_element_type(), result.get_shape());
    result.copy_to(copy);
    return copy;
}

ov::Tensor Qwen3OmniSpeechPipeline::embed_talker_token(int64_t token_id) {
    ov::Tensor input(ov::element::i64, {1, 1});
    input.data<int64_t>()[0] = token_id;
    m_talker_text_embeddings.set_tensor("input", input);
    m_talker_text_embeddings.infer();
    auto result = m_talker_text_embeddings.get_tensor("inputs_embeds");
    ov::Tensor copy(result.get_element_type(), result.get_shape());
    result.copy_to(copy);
    return copy;
}

ov::Tensor Qwen3OmniSpeechPipeline::project_text(const ov::Tensor& hidden_state) {
    m_talker_projections.set_tensor("hidden_state", hidden_state);
    m_talker_projections.infer();
    auto result = m_talker_projections.get_tensor("text_projection");
    ov::Tensor copy(result.get_element_type(), result.get_shape());
    result.copy_to(copy);
    return copy;
}

ov::Tensor Qwen3OmniSpeechPipeline::project_thinker_token(int64_t token_id) {
    return project_text(embed_thinker_token(token_id));
}

ov::Tensor Qwen3OmniSpeechPipeline::project_hidden(const ov::Tensor& hidden_state) {
    m_talker_projections.set_tensor("hidden_state", hidden_state);
    m_talker_projections.infer();
    auto result = m_talker_projections.get_tensor("hidden_projection");
    ov::Tensor copy(result.get_element_type(), result.get_shape());
    result.copy_to(copy);
    return copy;
}

void Qwen3OmniSpeechPipeline::reset_talker() {
    if (m_talker) {
        for (auto& state : m_talker.query_state()) {
            state.reset();
        }
    }
}

int64_t Qwen3OmniSpeechPipeline::sample_top_k(const float* logits,
                                              size_t vocab_size,
                                              float temperature,
                                              size_t top_k,
                                              float repetition_penalty,
                                              const std::vector<int64_t>& generated_tokens,
                                              const std::vector<int64_t>& suppress_tokens) {
    OPENVINO_ASSERT(vocab_size > 0, "Logits tensor has zero vocab dimension");
    OPENVINO_ASSERT(temperature > 0.0f, "sample_top_k: temperature must be > 0");
    OPENVINO_ASSERT(top_k > 0, "sample_top_k: top_k must be > 0");
    OPENVINO_ASSERT(static_cast<size_t>(top_k) <= vocab_size, "sample_top_k: top_k exceeds logits size");

    // Per-instance scratch buffers — not thread-safe, matching the contract of the rest of the
    // pipeline (single-threaded per Qwen3OmniSpeechPipeline instance).
    m_sample_scaled.assign(logits, logits + vocab_size);
    m_sample_indices.resize(vocab_size);

    // Suppress forbidden tokens (set to -inf before any other processing)
    for (auto token_id : suppress_tokens) {
        if (token_id >= 0 && static_cast<size_t>(token_id) < vocab_size) {
            m_sample_scaled[token_id] = -std::numeric_limits<float>::infinity();
        }
    }

    // Apply repetition penalty to previously generated tokens
    if (repetition_penalty != 1.0f && !generated_tokens.empty()) {
        // Each unique id is penalized once, however often it repeats, matching RepetitionPenaltyTransform
        const std::set<int64_t> unique_generated_tokens(generated_tokens.begin(), generated_tokens.end());
        for (auto token_id : unique_generated_tokens) {
            if (token_id < 0 || static_cast<size_t>(token_id) >= vocab_size)
                continue;
            if (m_sample_scaled[token_id] >= 0.0f) {
                m_sample_scaled[token_id] /= repetition_penalty;
            } else {
                m_sample_scaled[token_id] *= repetition_penalty;
            }
        }
    }

    // Apply temperature
    for (size_t i = 0; i < vocab_size; i++) {
        m_sample_scaled[i] /= temperature;
    }

    // Find top-k threshold using nth_element (O(n) vs O(n + k log k) for partial_sort)
    size_t k = std::min(top_k, vocab_size);
    std::iota(m_sample_indices.begin(), m_sample_indices.end(), 0);
    auto* scaled_ptr = m_sample_scaled.data();
    std::nth_element(m_sample_indices.begin(),
                     m_sample_indices.begin() + k - 1,
                     m_sample_indices.end(),
                     [scaled_ptr](size_t a, size_t b) {
                         return scaled_ptr[a] > scaled_ptr[b];
                     });
    float threshold = m_sample_scaled[m_sample_indices[k - 1]];

    // Collect top-k indices (values >= threshold) and compute softmax only over them
    m_sample_topk_indices.clear();
    for (size_t i = 0; i < vocab_size; i++) {
        if (m_sample_scaled[i] >= threshold) {
            m_sample_topk_indices.push_back(i);
        }
    }

    float max_val = m_sample_scaled[m_sample_topk_indices[0]];
    for (size_t i = 1; i < m_sample_topk_indices.size(); i++) {
        max_val = std::max(max_val, m_sample_scaled[m_sample_topk_indices[i]]);
    }

    m_sample_topk_probs.resize(m_sample_topk_indices.size());
    float sum = 0.0f;
    for (size_t i = 0; i < m_sample_topk_indices.size(); i++) {
        m_sample_topk_probs[i] = std::exp(m_sample_scaled[m_sample_topk_indices[i]] - max_val);
        sum += m_sample_topk_probs[i];
    }
    OPENVINO_ASSERT(sum > 0.0f, "sample_top_k: sum of probabilities is zero");
    for (size_t i = 0; i < m_sample_topk_probs.size(); i++) {
        m_sample_topk_probs[i] /= sum;
    }

    // Multinomial sampling over top-k entries using the pipeline's seeded RNG
    std::discrete_distribution<size_t> dist(m_sample_topk_probs.begin(), m_sample_topk_probs.end());
    return static_cast<int64_t>(m_sample_topk_indices[dist(m_rng)]);
}

std::optional<std::pair<size_t, size_t>> Qwen3OmniSpeechPipeline::find_last_assistant_segment(
    const std::vector<int64_t>& tokens) const {
    std::optional<size_t> seg_start;
    for (size_t pos = tokens.size(); pos-- > 0;) {
        if (tokens[pos] == m_config.im_start_token_id && pos + 1 < tokens.size() &&
            tokens[pos + 1] == m_config.assistant_token_id) {
            seg_start = pos;
            break;
        }
    }
    if (!seg_start) {
        return std::nullopt;
    }
    size_t seg_end = tokens.size();
    for (size_t pos = *seg_start + 1; pos < tokens.size(); pos++) {
        if (tokens[pos] == m_config.im_start_token_id) {
            seg_end = pos;
            break;
        }
    }
    return std::pair<size_t, size_t>{*seg_start, seg_end};
}

ov::Tensor Qwen3OmniSpeechPipeline::build_talker_prefix(const std::vector<int64_t>& tokens,
                                                       const std::vector<ov::Tensor>& hidden_states,
                                                       size_t seg_start,
                                                       std::optional<int64_t> row8_token,
                                                       const ov::Tensor& speaker_embed) {
    OPENVINO_ASSERT(seg_start + 3 <= tokens.size(),
                    "build_talker_prefix: the assistant segment needs its 3 header tokens, got ",
                    tokens.size() - std::min(seg_start, tokens.size()));

    const auto hidden_size = m_config.talker_hidden_size;

    // TTS special embeddings were pre-computed at pipeline construction (see ctor).
    const auto& tts_bos_embed = m_tts_bos_embed;
    const auto& tts_pad_embed = m_tts_pad_embed;

    // Reuse pre-allocated member buffer (avoids heap allocation per call)
    m_talker_buf.clear();
    m_talker_buf.reserve((seg_start + 9) * hidden_size);

    // Append a projected tensor's data to the flat buffer
    auto append_tensor = [this, hidden_size](const ov::Tensor& t) {
        const auto* data = t.data<const float>();
        m_talker_buf.insert(m_talker_buf.end(), data, data + hidden_size);
    };

    // Element-wise addition of two embedding tensors, appended to flat buffer
    auto add_embeddings = [this, hidden_size](const ov::Tensor& a, const ov::Tensor& b) {
        size_t offset = m_talker_buf.size();
        m_talker_buf.resize(offset + hidden_size);
        const auto* a_data = a.data<const float>();
        const auto* b_data = b.data<const float>();
        for (size_t i = 0; i < hidden_size; i++) {
            m_talker_buf[offset + i] = a_data[i] + b_data[i];
        }
    };

    // Every segment that closes before the assistant one. `user` is the only role that contributes
    // rows: system segments are skipped, so are assistant segments other than the last, and a
    // segment opened by anything else falls through without appending anything.
    for (size_t pos = 0; pos < seg_start; pos++) {
        if (tokens[pos] != m_config.im_start_token_id) {
            continue;
        }
        size_t seg_end = seg_start;
        for (size_t next = pos + 1; next < seg_start; next++) {
            if (tokens[next] == m_config.im_start_token_id) {
                seg_end = next;
                break;
            }
        }
        if (pos + 1 >= tokens.size() || tokens[pos + 1] != m_config.user_token_id) {
            continue;
        }

        // User segment: text tokens use word_embedding -> text_projection,
        // multimodal tokens use LLM intermediate hidden states -> hidden_projection
        size_t mm_count = 0, mm_with_hs = 0, mm_without_hs = 0;
        for (size_t tok = pos; tok < seg_end; tok++) {
            const bool is_multimodal = is_multimodal_token(tokens[tok]);

            ov::Tensor projected;
            if (is_multimodal && tok < hidden_states.size()) {
                projected = project_hidden(hidden_states[tok]);
                mm_with_hs++;
            } else if (is_multimodal) {
                // Multimodal token but no hidden state — fall back to word embedding
                projected = project_thinker_token(tokens[tok]);
                mm_without_hs++;
            } else {
                projected = project_thinker_token(tokens[tok]);
            }
            if (is_multimodal)
                mm_count++;

            append_tensor(projected);
        }
        GENAI_DEBUG("Speech: user seg [%zu, %zu): %zu tokens, %zu multimodal (%zu with HS, %zu without)",
                    pos,
                    seg_end,
                    seg_end - pos,
                    mm_count,
                    mm_with_hs,
                    mm_without_hs);
    }

    // Last assistant segment: build input with codec tokens
    // Positions in assistant segment (relative to seg_start):
    // 0: <|im_start|>, 1: assistant, 2: \n, 3+: text tokens

    // Positions 0-2: projected header tokens + zeros (no codec)
    for (size_t i = 0; i < 3; i++) {
        append_tensor(project_thinker_token(tokens[seg_start + i]));
    }

    // Positions 3-6: tts_pad + codec token embeddings
    add_embeddings(tts_pad_embed, m_codec_special_embed.at(m_config.codec_nothink_id));
    add_embeddings(tts_pad_embed, m_codec_special_embed.at(m_config.codec_think_bos_id));
    add_embeddings(tts_pad_embed, m_codec_special_embed.at(m_config.codec_think_eos_id));
    add_embeddings(tts_pad_embed, speaker_embed);

    // Position 7: tts_bos + codec_pad
    add_embeddings(tts_bos_embed, m_codec_special_embed.at(m_config.codec_pad_id));

    // Position 8: first text token + codec_bos. Absent when the assistant segment stops at its
    // header — the thinker generated nothing, so there is no first text token to condition on.
    if (row8_token) {
        add_embeddings(project_thinker_token(*row8_token), m_codec_special_embed.at(m_config.codec_bos_id));
    }

    // Build the talker input tensor from flat buffer (already contiguous)
    size_t total_len = m_talker_buf.size() / hidden_size;
    ov::Tensor talker_input(ov::element::f32, {1, total_len, hidden_size});
    std::memcpy(talker_input.data<float>(), m_talker_buf.data(), m_talker_buf.size() * sizeof(float));
    return talker_input;
}

ov::Tensor Qwen3OmniSpeechPipeline::build_trailing(const std::vector<int64_t>& tokens,
                                                  size_t seg_start,
                                                  size_t seg_end) {
    const auto hidden_size = m_config.talker_hidden_size;
    const size_t trailing_start = 4;  // Skip im_start, assistant, \n, first_text
    const size_t assistant_len = seg_end - seg_start;
    const size_t trailing_len =
        (assistant_len > trailing_start ? assistant_len - trailing_start : 0) + 1;  // +1 for tts_eos

    ov::Tensor trailing_hidden(ov::element::f32, {1, trailing_len, hidden_size});
    auto* trailing_ptr = trailing_hidden.data<float>();
    size_t t_idx = 0;
    for (size_t pos = seg_start + trailing_start; pos < seg_end; pos++) {
        auto projected = project_thinker_token(tokens[pos]);
        std::memcpy(trailing_ptr + t_idx * hidden_size, projected.data<float>(), hidden_size * sizeof(float));
        t_idx++;
    }
    std::memcpy(trailing_ptr + t_idx * hidden_size, m_tts_eos_embed.data<float>(), hidden_size * sizeof(float));
    return trailing_hidden;
}

std::pair<ov::Tensor, ov::Tensor> Qwen3OmniSpeechPipeline::build_talker_input(
    const std::vector<int64_t>& full_token_ids,
    const std::vector<ov::Tensor>& all_intermediate_hidden_states,
    const ov::Tensor& speaker_embed) {
    const auto hidden_size = m_config.talker_hidden_size;
    auto nothing_to_say = [hidden_size]() {
        // Empty input (should not happen with valid ChatML)
        return std::pair<ov::Tensor, ov::Tensor>{ov::Tensor(ov::element::f32, {1, 0, hidden_size}),
                                                 ov::Tensor(ov::element::f32, {1, 0, hidden_size})};
    };

    const auto segment = find_last_assistant_segment(full_token_ids);
    if (!segment) {
        GENAI_DEBUG("Speech: no assistant segment among %zu tokens", full_token_ids.size());
        return nothing_to_say();
    }
    const auto [seg_start, seg_end] = *segment;
    GENAI_DEBUG("Speech: assistant segment [%zu, %zu), total_tokens=%zu, intermediate_hs=%zu",
                seg_start,
                seg_end,
                full_token_ids.size(),
                all_intermediate_hidden_states.size());
    if (seg_end - seg_start < 3) {
        return nothing_to_say();
    }

    const std::optional<int64_t> row8_token =
        seg_end - seg_start > 3 ? std::optional<int64_t>(full_token_ids[seg_start + 3]) : std::nullopt;

    // Order matters only for the shared m_talker_buf scratch, which the prefix owns until it returns.
    auto talker_input =
        build_talker_prefix(full_token_ids, all_intermediate_hidden_states, seg_start, row8_token, speaker_embed);
    return {std::move(talker_input), build_trailing(full_token_ids, seg_start, seg_end)};
}

std::pair<std::vector<int64_t>, ov::Tensor> Qwen3OmniSpeechPipeline::predict_codes(
    const ov::Tensor& talker_hidden_state,
    int64_t first_code,
    float cp_temperature,
    size_t cp_top_k,
    std::mt19937& rng) {
    const size_t num_cp_steps = m_config.num_code_groups - 1;
    std::vector<int64_t> codes;
    codes.reserve(num_cp_steps);

    auto hs_size = talker_hidden_state.get_shape().back();

    // codec_hiddens_sum starts from the first-code embedding; each step's codec embedding is added.
    // Mirrors the reference accumulation (first_code_embed + sum(step codec embeds)).
    auto first_code_embed = embed_talker_token(first_code);
    auto* sum_data = m_cp_embed_sum.data<float>();
    std::memcpy(sum_data, first_code_embed.data<float>(), hs_size * sizeof(float));

    // Fresh KV state per talker step: the single-step graph grows its cache across the inner loop.
    for (auto& state : m_code_predictor.query_state()) {
        state.reset();
    }

    // Prefill input: [1, 2, hidden] = [talker_hidden_state, embed(first_code)].
    // Decode inputs (steps > 0): [1, 1, hidden] = previous step's codec embedding (from the graph).
    ov::Tensor prefill_embeds(ov::element::f32, {1, 2, hs_size});
    auto* pf_data = prefill_embeds.data<float>();
    std::memcpy(pf_data, talker_hidden_state.data<float>(), hs_size * sizeof(float));
    std::memcpy(pf_data + hs_size, first_code_embed.data<float>(), hs_size * sizeof(float));

    ov::Tensor beam_idx(ov::element::i32, {1});
    beam_idx.data<int32_t>()[0] = 0;

    // Sampling is in-graph (Gumbel-max); these scalars parameterize it per step.
    ov::Tensor step_tensor(ov::element::i64, {});
    ov::Tensor seed_tensor(ov::element::i64, {});
    ov::Tensor temp_tensor(ov::element::f32, {});
    temp_tensor.data<float>()[0] = cp_temperature;
    ov::Tensor topk_tensor(ov::element::i64, {});
    topk_tensor.data<int64_t>()[0] = static_cast<int64_t>(cp_top_k);

    // step_embeds is filled from the graph's token_embed output and fed back as the next input.
    ov::Tensor step_embeds(ov::element::f32, {1, 1, hs_size});

    size_t history_len = 0;  // KV positions already cached
    for (size_t step = 0; step < num_cp_steps; step++) {
        const auto& input_embeds = (step == 0) ? prefill_embeds : step_embeds;
        const size_t seq_len = input_embeds.get_shape()[1];

        ov::Tensor attn_mask(ov::element::i64, {1, history_len + seq_len});
        std::fill_n(attn_mask.data<int64_t>(), history_len + seq_len, 1);

        ov::Tensor pos_ids(ov::element::i64, {1, seq_len});
        auto* pos_data = pos_ids.data<int64_t>();
        for (size_t i = 0; i < seq_len; i++) {
            pos_data[i] = static_cast<int64_t>(history_len + i);
        }

        step_tensor.data<int64_t>()[0] = static_cast<int64_t>(step);
        // Per-step seed drawn from the caller's RNG so one rng_seed reproduces the whole audio.
        seed_tensor.data<int64_t>()[0] = static_cast<int64_t>(rng());

        m_code_predictor.set_tensor("inputs_embeds", input_embeds);
        m_code_predictor.set_tensor("attention_mask", attn_mask);
        m_code_predictor.set_tensor("position_ids", pos_ids);
        m_code_predictor.set_tensor("step", step_tensor);
        m_code_predictor.set_tensor("seed", seed_tensor);
        m_code_predictor.set_tensor("temperature", temp_tensor);
        m_code_predictor.set_tensor("top_k", topk_tensor);
        m_code_predictor.set_tensor("beam_idx", beam_idx);
        m_code_predictor.infer();
        history_len += seq_len;

        // Graph emits the sampled code and its codec embedding (baked-in codec_embedding weights).
        codes.push_back(m_code_predictor.get_tensor("code").data<int64_t>()[0]);

        auto token_embed = m_code_predictor.get_tensor("token_embed");
        const auto* te_data = token_embed.data<float>();
        auto* se_data = step_embeds.data<float>();
        for (size_t i = 0; i < hs_size; i++) {
            se_data[i] = te_data[i];
            sum_data[i] += te_data[i];
        }
    }

    return {codes, m_cp_embed_sum};
}

bool Qwen3OmniSpeechPipeline::code2wav_runs_bucketed() {
    return code2wav_uses_frame_buckets(m_code2wav.get_compiled_model().get_property(ov::execution_devices));
}

ov::Tensor Qwen3OmniSpeechPipeline::codes_to_wav(const ov::Tensor& codes) {
    auto codes_shape = codes.get_shape();
    GENAI_DEBUG("Speech: code2wav input codes shape=[%zu, %zu, %zu]",
                codes_shape[0], codes_shape[1], codes_shape[2]);

    const size_t frames = codes_shape[2];
    const size_t bucket = frames > 0 && code2wav_runs_bucketed() ? code2wav_bucket_frames(frames) : frames;
    if (bucket == frames) {
        m_code2wav.set_tensor("codes", codes);
    } else {
        pad_code2wav_codes(codes, bucket, m_code2wav_padded_codes);
        m_code2wav.set_tensor("codes", m_code2wav_padded_codes);
    }
    m_code2wav.infer();

    // The output tensor is reused by the next inference, so the result is always a copy.
    auto waveform = trim_code2wav_waveform(m_code2wav.get_tensor("waveform"),
                                           (bucket - frames) * m_config.code2wav_samples_per_frame);
    const auto wav_shape = waveform.get_shape();
    GENAI_INFO("Speech: code2wav output waveform shape=[%zu, %zu, %zu], total_samples=%zu",
               wav_shape[0], wav_shape[1], wav_shape[2], waveform.get_size());
    return waveform;
}

/// @brief Pulls the thinker -> talker bridge into absolutely-indexed arrays, blocking only when
/// asked for something that has not been written yet.
///
/// Both arrays are indexed by absolute position across the whole stream, exactly as the batch path
/// indexes `full_token_ids` and `intermediate_hidden_states`, so the two paths agree on what row 8
/// or trailing row t is. They end at different lengths on purpose: a hidden state is what predicted
/// the *next* token, so the last generated token never gets one (see OmniStreamerBase).
///
/// The bridge carries the prompt length so a chunked prefill can be fully buffered before locating the
/// assistant segment. This preserves the batch path's segment selection when the prompt spans writes.
class Qwen3OmniSpeechPipeline::ThinkerStream {
public:
    explicit ThinkerStream(const std::shared_ptr<OmniTextSourceBase>& source) : m_source(source) {
        OPENVINO_ASSERT(m_source, "Speech: thinker stream source is null");
    }

    /// @brief Block until at least `count` tokens have arrived.
    /// @return false when the thinker finished before producing that many — final, so the caller can
    ///         stop waiting and pad instead.
    bool ensure_tokens(size_t count) {
        while (m_tokens.size() < count && pump()) {
        }
        return m_tokens.size() >= count;
    }

    /// @brief Buffer the complete prompt, waiting through every chunk of a split prefill.
    bool ensure_prompt() {
        while (!m_prompt_length && pump()) {
        }
        return m_prompt_length && ensure_tokens(*m_prompt_length);
    }

    /// @brief Block until at least `count` prompt hidden states have arrived, or the first generated
    /// token has: a hidden state is written no later than the token it predicted, so once the thinker
    /// has sampled past the prompt, every prompt hidden state it will ever provide is already here.
    /// Waiting for the count alone would drain the stream to its end when the thinker caps how many
    /// hidden states it keeps and the prompt is longer than that cap.
    /// @return Whether `count` hidden states arrived; false means the missing positions stay uncaptured.
    bool ensure_prompt_hidden_states(size_t count) {
        OPENVINO_ASSERT(m_collect_hidden_states,
                        "ThinkerStream: hidden states were already released; nothing waits for them twice");
        OPENVINO_ASSERT(m_prompt_length && count <= *m_prompt_length,
                        "ThinkerStream: only prompt positions can be waited for, got ",
                        count,
                        " with prompt_length ",
                        m_prompt_length ? std::to_string(*m_prompt_length) : "unknown");
        while (m_hidden_states.size() < count && m_tokens.size() <= *m_prompt_length && pump()) {
        }
        return m_hidden_states.size() >= count;
    }

    const std::vector<int64_t>& tokens() const {
        return m_tokens;
    }

    const std::vector<ov::Tensor>& hidden_states() const {
        return m_hidden_states;
    }

    bool ended() const {
        return m_ended;
    }

    /// @brief Whether the stream ended because the thinker threw. Only set once ended().
    bool truncated() const {
        return m_truncated;
    }

    /// @brief Drop the hidden states and stop collecting more. Only the talker prefix reads them, and
    /// only at prompt positions, so everything the rest of the run needs is already projected by the
    /// time this is called — holding the tail of a long generation would be pure memory growth.
    void release_hidden_states() {
        m_collect_hidden_states = false;
        m_hidden_states.clear();
        m_hidden_states.shrink_to_fit();
    }

private:
    /// @brief Take one step off the bridge. The single read() call site: an abort/error signal on the
    /// channel, once there is one, is handled here and nowhere else.
    /// @return false once the stream is over.
    bool pump() {
        if (m_ended) {
            return false;
        }
        const std::optional<ov::AnyMap> step = m_source->read();
        if (!step) {
            m_ended = true;
            m_truncated = m_source->truncated();
            return false;
        }
        const auto tokens_it = step->find(omni_stream::tokens.name());
        if (tokens_it != step->end()) {
            const auto step_tokens = tokens_it->second.as<std::vector<int64_t>>();
            m_tokens.insert(m_tokens.end(), step_tokens.begin(), step_tokens.end());
        }
        const auto prompt_length_it = step->find(omni_stream::prompt_length.name());
        if (prompt_length_it != step->end()) {
            const size_t prompt_length = prompt_length_it->second.as<size_t>();
            OPENVINO_ASSERT(!m_prompt_length || *m_prompt_length == prompt_length,
                            "ThinkerStream: prompt_length changed from ",
                            m_prompt_length.value_or(prompt_length),
                            " to ",
                            prompt_length);
            m_prompt_length = prompt_length;
        }
        if (m_collect_hidden_states) {
            const auto hidden_states_it = step->find(omni_stream::hidden_states.name());
            if (hidden_states_it != step->end()) {
                // Already one [1, 1, hidden_size] tensor per token; appending keeps them in token
                // order. Ref-counted handles, so this does not copy.
                const auto step_hidden_states = hidden_states_it->second.as<std::vector<ov::Tensor>>();
                m_hidden_states.insert(m_hidden_states.end(), step_hidden_states.begin(), step_hidden_states.end());
            }
        }
        return true;
    }

    std::shared_ptr<OmniTextSourceBase> m_source;
    std::vector<int64_t> m_tokens;
    std::vector<ov::Tensor> m_hidden_states;
    std::optional<size_t> m_prompt_length;
    bool m_collect_hidden_states = true;
    bool m_ended = false;
    bool m_truncated = false;
};

/// @brief Trailing rows straight out of the tensor build_trailing() precomputed.
class Qwen3OmniSpeechPipeline::TensorTrailingSupply : public Qwen3OmniSpeechPipeline::TrailingSupply {
public:
    TensorTrailingSupply(const ov::Tensor& trailing, const ov::Tensor& tts_pad_embed)
        : m_trailing{trailing},
          m_len{trailing.get_shape()[1]},
          m_hidden_size{trailing.get_shape()[2]},
          m_pad{tts_pad_embed.data<const float>()} {}

    const float* row(size_t t) override {
        return t < m_len ? m_trailing.data<const float>() + t * m_hidden_size : m_pad;
    }

private:
    ov::Tensor m_trailing;
    size_t m_len;
    size_t m_hidden_size;
    const float* m_pad;
};

/// @brief Trailing rows projected on demand, one thinker token per decode step.
///
/// Waits for the token when it has not arrived yet: padding a step whose real token was merely late
/// would shift every later row against the codes the talker has already committed to, and the
/// waveform would differ from the batch path's. So the talker runs exactly as far ahead of the
/// thinker as the text allows, and no further.
///
/// Projecting per step costs one small embedding lookup plus one matmul — negligible beside the
/// talker step it feeds, and it saves buffering every projection.
class Qwen3OmniSpeechPipeline::StreamingTrailingSupply : public Qwen3OmniSpeechPipeline::TrailingSupply {
public:
    StreamingTrailingSupply(Qwen3OmniSpeechPipeline& pipeline, ThinkerStream& stream, size_t seg_start)
        : m_pipeline{pipeline}, m_stream{stream}, m_seg_start{seg_start} {}

    const float* row(size_t t) override {
        // Decode step t consumes assistant-segment position t + 4: 0-2 are the header and 3 is the
        // prefix's last row, which is build_trailing()'s trailing_start.
        const size_t pos = m_seg_start + 4 + t;
        if (m_stream.ensure_tokens(pos + 1)) {
            m_row = m_pipeline.project_thinker_token(m_stream.tokens()[pos]);
            return m_row.data<const float>();
        }

        // The thinker threw or was cancelled, so the text stops mid-sentence and will never be
        // completed. Padding it out would speak a plausible ending to a response the caller does not
        // get, and delay generate()'s return by a whole talker inference.
        if (m_stream.truncated()) {
            return nullptr;
        }

        // The thinker is done and the text is spent. tts_eos closes the trailing where the batch path
        // puts it — at trailing_len - 1 — and every step past that is padded. Derived from
        // trailing_len rather than from the number of generated tokens so that a thinker which
        // produced nothing at all still gets tts_eos at step 0, as `max(G, 1)` gives it there.
        const size_t assistant_len = m_stream.tokens().size() - m_seg_start;
        const size_t trailing_len = (assistant_len > 4 ? assistant_len - 4 : 0) + 1;
        return t == trailing_len - 1 ? m_pipeline.m_tts_eos_embed.data<const float>()
                                     : m_pipeline.m_tts_pad_embed.data<const float>();
    }

private:
    Qwen3OmniSpeechPipeline& m_pipeline;
    ThinkerStream& m_stream;
    size_t m_seg_start;
    // Owns the row handed out by the last row() call. The decode loop consumes it before asking for
    // the next one.
    ov::Tensor m_row;
};

ov::Tensor Qwen3OmniSpeechPipeline::stack_codes_range(const std::vector<std::vector<int64_t>>& codes,
                                                      size_t begin,
                                                      size_t end) {
    const size_t num_quantizers = m_config.num_code_groups;
    const size_t n_steps = end - begin;
    m_stack_codes_buf.set_shape({1, num_quantizers, n_steps});
    auto* data = m_stack_codes_buf.data<int64_t>();
    for (size_t s = 0; s < n_steps; s++) {
        const auto& frame = codes[begin + s];
        for (size_t q = 0; q < num_quantizers && q < frame.size(); q++) {
            data[q * n_steps + s] = frame[q];
        }
    }
    return m_stack_codes_buf;
}

ov::Tensor Qwen3OmniSpeechPipeline::decode_chunk(const std::vector<std::vector<int64_t>>& codes,
                                                 size_t begin,
                                                 size_t end,
                                                 size_t left_context_frames) {
    // A chunk decoded alone loses the code2wav warmup at every seam and its first samples see
    // no history. Decode it after up to left_context_frames earlier frames, then keep only the
    // samples of [begin, end).
    const auto context = std::min(begin, left_context_frames);
    auto wav = codes_to_wav(stack_codes_range(codes, begin - context, end));
    if (context == 0) {
        return wav;
    }
    const auto chunk_samples = (end - begin) * m_config.code2wav_samples_per_frame;
    OPENVINO_ASSERT(wav.get_size() >= chunk_samples,
                    "code2wav returned ",
                    wav.get_size(),
                    " samples for ",
                    context + end - begin,
                    " frames, fewer than the ",
                    chunk_samples,
                    " expected for the chunk");
    ov::Tensor chunk(ov::element::f32, {1, 1, chunk_samples});
    std::memcpy(chunk.data<float>(),
                wav.data<float>() + (wav.get_size() - chunk_samples),
                chunk_samples * sizeof(float));
    return chunk;
}

TalkerResults Qwen3OmniSpeechPipeline::generate_speech(const std::vector<int64_t>& full_token_ids,
                                                       const std::vector<ov::Tensor>& all_intermediate_hidden_states,
                                                       const OmniSpeechStreamerVariant& speech_streamer,
                                                       const OmniTalkerSpeechConfig& talker_speech_config) {
    // Stamp start_time for the speech-side perf record.
    const auto speech_start_time = std::chrono::steady_clock::now();

    // Construct the guard before any validation below, so a rejected config still closes the stream.
    SpeechStreamerGuard streamer_guard(speech_streamer, is_speech_streamer_active(speech_streamer));

    OPENVINO_ASSERT(talker_speech_config.audio_chunk_frames >= 1,
                    "audio_chunk_frames must be >= 1 (got ", talker_speech_config.audio_chunk_frames, ")");

    if (!m_talker_available) {
        GENAI_WARN("Speech: talker not available");
        return abandon_speech(streamer_guard, speech_start_time);
    }

    GENAI_DEBUG("Speech: tokens=%zu, intermediate=%zu",
                full_token_ids.size(),
                all_intermediate_hidden_states.size());

    auto [talker_input, trailing_text_hidden] =
        build_talker_input(full_token_ids, all_intermediate_hidden_states, resolve_speaker_embedding(talker_speech_config));

    OPENVINO_ASSERT(talker_input.get_shape()[1] != 0,
                    "Speech generation produced no talker input: none of the ",
                    full_token_ids.size(),
                    " thinker tokens matched im_start_token_id=",
                    m_config.im_start_token_id,
                    ", so the conversation could not be segmented. The role token ids in the model's "
                    "config.json must be the ids its tokenizer actually emits.");

    GENAI_DEBUG("Speech: trailing=[1, %zu, ...]", trailing_text_hidden.get_shape()[1]);

    TensorTrailingSupply trailing(trailing_text_hidden, m_tts_pad_embed);
    return run_talker(talker_input, trailing, streamer_guard, talker_speech_config, speech_start_time);
}

TalkerResults Qwen3OmniSpeechPipeline::generate_speech(const std::shared_ptr<OmniTextSourceBase>& text_source,
                                                       const OmniSpeechStreamerVariant& speech_streamer,
                                                       const OmniTalkerSpeechConfig& talker_speech_config) {
    // Stamp start_time for the speech-side perf record.
    const auto speech_start_time = std::chrono::steady_clock::now();

    // Construct the guard before any validation below, so a rejected config still closes the stream.
    SpeechStreamerGuard streamer_guard(speech_streamer, is_speech_streamer_active(speech_streamer));

    OPENVINO_ASSERT(text_source, "Speech: text source is null");
    OPENVINO_ASSERT(talker_speech_config.audio_chunk_frames >= 1,
                    "audio_chunk_frames must be >= 1 (got ", talker_speech_config.audio_chunk_frames, ")");

    if (!m_talker_available) {
        GENAI_WARN("Speech: talker not available");
        return abandon_speech(streamer_guard, speech_start_time);
    }

    ThinkerStream stream(text_source);

    if (!stream.ensure_prompt()) {
        if (stream.truncated()) {
            return abandon_speech(streamer_guard, speech_start_time);
        }
        OPENVINO_ASSERT(false, "Thinker stream ended before providing the complete prompt boundary");
    }
    const auto segment = find_last_assistant_segment(stream.tokens());
    OPENVINO_ASSERT(segment.has_value(),
                    "Speech generation could not find an assistant segment in the thinker prompt. "
                    "Configured im_start_token_id=",
                    m_config.im_start_token_id,
                    ", assistant_token_id=",
                    m_config.assistant_token_id,
                    "; verify these role token IDs in the model's config.json match its tokenizer.");
    const size_t seg_start = segment->first;

    // The three header rows are the least the talker can be prefilled on. This only blocks when the
    // prompt was cut off inside the header, which generated tokens can still complete — hence the
    // wait rather than an immediate exit.
    if (!stream.ensure_tokens(seg_start + 3)) {
        GENAI_WARN("Speech: assistant segment shorter than 3 tokens, cannot generate speech");
        return abandon_speech(streamer_guard, speech_start_time);
    }

    // Multimodal prompt tokens are projected from thinker hidden states, indexed by absolute
    // position; every such position is below seg_start. A chunked prefill spreads those states over
    // several writes, so wait for them instead of falling back to word embeddings on a state that is
    // merely late. The wait ends with the first generated token at the latest: the thinker caps the
    // hidden states it keeps, so a prompt past that cap never reaches seg_start states and the
    // uncaptured positions take the word-embedding fallback, exactly as on the batch path. Skipped
    // entirely when the prompt has no multimodal tokens, so a text-only prompt never waits — not even
    // on a thinker that reports no hidden states at all.
    const auto& prompt_tokens = stream.tokens();
    const bool prompt_has_multimodal =
        std::any_of(prompt_tokens.begin(), prompt_tokens.begin() + seg_start, [this](int64_t token_id) {
            return is_multimodal_token(token_id);
        });
    if (prompt_has_multimodal) {
        stream.ensure_prompt_hidden_states(seg_start);
    }

    // Row 8 is the thinker's first generated token. This is the one place the talker waits for the
    // thinker to actually say something; from here on it stays one token ahead of what it speaks.
    // A thinker that produced nothing leaves it unset, and the prefix is 8 rows instead of 9.
    const std::optional<int64_t> row8_token = stream.ensure_tokens(seg_start + 4)
                                                  ? std::optional<int64_t>(stream.tokens()[seg_start + 3])
                                                  : std::nullopt;
    // The first frame is sampled from the prefix alone, before the decode loop asks for more text.
    if (stream.truncated()) {
        return abandon_speech(streamer_guard, speech_start_time);
    }

    auto talker_input = build_talker_prefix(stream.tokens(),
                                           stream.hidden_states(),
                                           seg_start,
                                           row8_token,
                                           resolve_speaker_embedding(talker_speech_config));
    stream.release_hidden_states();

    GENAI_DEBUG("Speech: streaming prefix from assistant segment at %zu, %zu tokens so far, row8=%s",
                seg_start,
                stream.tokens().size(),
                row8_token ? "yes" : "no");

    StreamingTrailingSupply trailing(*this, stream, seg_start);
    return run_talker(talker_input, trailing, streamer_guard, talker_speech_config, speech_start_time);
}

class Qwen3OmniSpeechPipeline::AudioChunker {
public:
    AudioChunker(Qwen3OmniSpeechPipeline& pipeline,
                 SpeechStreamerGuard& streamer_guard,
                 const OmniTalkerSpeechConfig& talker_speech_config,
                 size_t max_frames,
                 std::chrono::steady_clock::time_point start_time)
        : m_pipeline(pipeline),
          m_streamer_guard(streamer_guard),
          m_chunk_frames(talker_speech_config.audio_chunk_frames),
          m_left_context_frames(talker_speech_config.audio_chunk_left_context_frames),
          m_streaming(is_speech_streamer_active(streamer_guard.streamer())),
          m_max_frames(max_frames),
          m_start_time(start_time) {}

    /// @brief Streams the frames not streamed yet once they fill a chunk.
    /// @return Whether the speech streamer said to stop or cancel.
    bool on_frame(const std::vector<std::vector<int64_t>>& codes) {
        if (!m_streaming || codes.size() - m_cursor < m_chunk_frames) {
            return false;
        }
        auto chunk_wav = m_pipeline.decode_chunk(codes, m_cursor, codes.size(), m_left_context_frames);
        m_cursor = codes.size();
        m_chunks.push_back(chunk_wav);

        const auto status = invoke_speech_streamer(m_streamer_guard.streamer(), chunk_wav);
        if (status == StreamingStatus::STOP || status == StreamingStatus::CANCEL) {
            GENAI_INFO("Speech: streaming %s at step %zu",
                       status == StreamingStatus::STOP ? "stopped" : "cancelled",
                       codes.size() - 1);
            m_stopped = true;
        }
        return m_stopped;
    }

    /// @brief Flushes the last chunk, closes the speech streamer and builds the waveform of all frames.
    TalkerResults finish(const std::vector<std::vector<int64_t>>& codes) {
        if (m_streaming && m_cursor < codes.size() && !m_stopped) {
            auto chunk_wav = m_pipeline.decode_chunk(codes, m_cursor, codes.size(), m_left_context_frames);
            m_chunks.push_back(chunk_wav);
            invoke_speech_streamer(m_streamer_guard.streamer(), chunk_wav);
        }

        // Close the stream here rather than at scope exit: the consumer should not wait
        // while the full waveform is assembled below.
        m_streamer_guard.end();

        if (codes.size() == m_max_frames) {
            GENAI_WARN("Speech: reached max tokens (%zu) without EOS", m_max_frames);
        }

        if (codes.empty()) {
            GENAI_WARN("Speech: no codes generated");
            return build_speech_result(ov::Tensor{}, m_start_time);
        }

        if (m_streaming) {
            size_t total_samples = 0;
            for (const auto& chunk : m_chunks) {
                total_samples += chunk.get_size();
            }
            if (total_samples == 0) {
                return build_speech_result(ov::Tensor{}, m_start_time);
            }
            ov::Tensor full_wav(ov::element::f32, {1, 1, total_samples});
            auto* dst = full_wav.data<float>();
            for (const auto& chunk : m_chunks) {
                std::memcpy(dst, chunk.data<float>(), chunk.get_size() * sizeof(float));
                dst += chunk.get_size();
            }
            GENAI_INFO("Speech: %zu codec steps generated, %zu streamed chunks -> %zu samples",
                       codes.size(),
                       m_chunks.size(),
                       total_samples);
            return build_speech_result(std::move(full_wav), m_start_time);
        }

        GENAI_INFO("Speech: %zu codec steps generated, converting to waveform...", codes.size());

        auto full_codes = m_pipeline.stack_codes_range(codes, 0, codes.size());
        return build_speech_result(m_pipeline.codes_to_wav(full_codes), m_start_time);
    }

    TalkerResults abandon() {
        return abandon_speech(m_streamer_guard, m_start_time);
    }

private:
    Qwen3OmniSpeechPipeline& m_pipeline;
    SpeechStreamerGuard& m_streamer_guard;
    const size_t m_chunk_frames;
    const size_t m_left_context_frames;
    const bool m_streaming;
    const size_t m_max_frames;
    const std::chrono::steady_clock::time_point m_start_time;
    // Index into the codes of the next chunk start.
    size_t m_cursor = 0;
    std::vector<ov::Tensor> m_chunks;
    bool m_stopped = false;
};

bool Qwen3OmniSpeechPipeline::run_talker_on_continuous_batching(const std::shared_ptr<Qwen3OmniTalkerPayload>& payload,
                                                                const GenerationConfig& generation_config,
                                                                TrailingSupply& trailing,
                                                                AudioChunker& chunker) {
    const size_t hidden_size = payload->talker_input.get_shape()[2];
    constexpr uint64_t request_id = 0;
    const GenerationHandle handle = m_talker_cb->add_talker_request(request_id, payload, generation_config);
    ov::Tensor trailing_row(ov::element::f32, {1, 1, hidden_size});
    bool thinker_alive = true;
    try {
        while (m_talker_cb->has_non_finished_requests()) {
            // The next frame adds row codes.size() to its successor's input; the frame that spends the budget needs
            // none.
            const size_t frame = payload->codes.size();
            if (!handle->is_stopped() && !handle->is_cancelled() && !payload->has_next_trailing_row() &&
                frame + 1 < payload->max_frames) {
                // May block on the thinker in the streaming path; this is the talker's thread.
                const float* row = trailing.row(frame);
                if (!row) {
                    GENAI_WARN("Speech: thinker stream truncated at step %zu, discarding the speech", frame);
                    thinker_alive = false;
                    handle->cancel();
                } else {
                    std::memcpy(trailing_row.data<float>(), row, hidden_size * sizeof(float));
                    payload->set_next_trailing_row(trailing_row);
                }
            }
            m_talker_cb->step();
            if (payload->codes.size() > frame && !handle->is_stopped() && chunker.on_frame(payload->codes)) {
                handle->stop();
            }
        }
    } catch (...) {
        // Remove the request, so the next call starts on an empty pipeline.
        handle->cancel();
        while (m_talker_cb->has_non_finished_requests()) {
            m_talker_cb->step();
        }
        throw;
    }
    const GenerationStatus status = handle->get_status();
    if (status == GenerationStatus::FAILED) {
        // Rethrows the failure of the step hook or of the pipeline.
        handle->read_all();
    }
    utils::assert_request_was_scheduled(status, request_id);
    return thinker_alive;
}

TalkerResults Qwen3OmniSpeechPipeline::run_talker(const ov::Tensor& talker_input,
                                                  TrailingSupply& trailing,
                                                  SpeechStreamerGuard& streamer_guard,
                                                  const OmniTalkerSpeechConfig& talker_speech_config,
                                                  std::chrono::steady_clock::time_point speech_start_time) {
    // Resolve sampling overrides up front: caller-supplied std::optional<...> takes precedence
    // over the JSON-loaded checkpoint defaults at m_config.{talker,cp}_*.
    const float talker_temp = talker_speech_config.talker_temperature.value_or(m_config.talker_temperature);
    const size_t talker_top_k_resolved = talker_speech_config.talker_top_k.value_or(m_config.talker_top_k);
    const float talker_rep_penalty =
        talker_speech_config.talker_repetition_penalty.value_or(m_config.talker_repetition_penalty);
    const float cp_temp = talker_speech_config.cp_temperature.value_or(m_config.cp_temperature);
    const size_t cp_top_k_resolved = talker_speech_config.cp_top_k.value_or(m_config.cp_top_k);

    // Reseed at every entry so output depends only on inputs + seed, not prior call history.
    // Single shared stream across talker first-code sampling and all CodePredictor steps — one
    // seed fully reproduces the generated audio. Matches the reference torch.Generator contract.
    // Nothing above this point draws from it: building the prefix only runs embeddings and
    // projections, so the streaming path's extra waiting cannot perturb the sampling stream.
    m_rng.seed(static_cast<std::mt19937::result_type>(talker_speech_config.rng_seed));

    GENAI_DEBUG("Speech: talker_input=[1, %zu, %zu], streaming=%s, chunk_frames=%zu",
                talker_input.get_shape()[1],
                talker_input.get_shape()[2],
                is_speech_streamer_active(streamer_guard.streamer()) ? "true" : "false",
                talker_speech_config.audio_chunk_frames);

    auto input_len = talker_input.get_shape()[1];
    auto hidden_size = talker_input.get_shape()[2];

    // Use talker generation parameters from config
    auto talker_max_tokens = talker_speech_config.max_new_tokens;
    if (talker_max_tokens == std::numeric_limits<std::size_t>::max()) {
        talker_max_tokens = m_config.talker_max_new_tokens;
    } else if (talker_max_tokens > m_config.talker_max_new_tokens) {
        GENAI_WARN("Speech: max_new_tokens (%zu) exceeds model maximum (%zu) — may degrade output quality or produce excess tokens",
                   talker_max_tokens, m_config.talker_max_new_tokens);
    }

    auto num_quantizers = m_config.num_code_groups;
    // Pre-allocate codes stacking buffer at max possible size, then use set_shape per call
    m_stack_codes_buf = ov::Tensor(ov::element::i64, {1, num_quantizers, talker_max_tokens});

    AudioChunker chunker(*this, streamer_guard, talker_speech_config, talker_max_tokens, speech_start_time);

    GENAI_INFO("Speech: generating codec tokens (max %zu steps, temp=%.2f, top_k=%zu, rep_penalty=%.2f)...",
               talker_max_tokens,
               talker_temp,
               talker_top_k_resolved,
               talker_rep_penalty);

    if (m_talker_cb) {
        auto payload = std::make_shared<Qwen3OmniTalkerPayload>();
        payload->talker_input = talker_input;
        payload->cp_temperature = cp_temp;
        payload->cp_top_k = cp_top_k_resolved;
        payload->codec_eos_token_id = m_config.codec_eos_token_id;
        payload->max_frames = talker_max_tokens;
        payload->rng_seed = talker_speech_config.rng_seed;

        GenerationConfig generation_config;
        generation_config.max_new_tokens = talker_max_tokens;
        generation_config.repetition_penalty = talker_rep_penalty;
        // Top-k 1 makes the stateful sampler an argmax, which greedy decoding matches.
        if (talker_top_k_resolved != 1) {
            generation_config.do_sample = true;
            generation_config.temperature = talker_temp;
            generation_config.top_k = talker_top_k_resolved;
            generation_config.rng_seed = talker_speech_config.rng_seed;
        }
        if (!run_talker_on_continuous_batching(payload, generation_config, trailing, chunker)) {
            return chunker.abandon();
        }
        return chunker.finish(payload->codes);
    }

    reset_talker();

    // Prefill: run talker on constructed input
    m_talker.set_tensor("inputs_embeds", talker_input);

    // F2: Pre-allocate attention mask at max size (input_len + talker_max_tokens)
    auto talker_max_len = input_len + talker_max_tokens;
    ov::Tensor talker_attn_mask(ov::element::i64, {1, talker_max_len});
    std::fill_n(talker_attn_mask.data<int64_t>(), talker_max_len, 1);

    talker_attn_mask.set_shape({1, input_len});
    m_talker.set_tensor("attention_mask", talker_attn_mask);

    ov::Tensor pos_ids(ov::element::i64, {1, input_len});
    auto* pos_data = pos_ids.data<int64_t>();
    for (size_t i = 0; i < input_len; i++) {
        pos_data[i] = static_cast<int64_t>(i);
    }
    m_talker.set_tensor("position_ids", pos_ids);

    ov::Tensor beam_idx(ov::element::i32, {1});
    beam_idx.data<int32_t>()[0] = 0;
    m_talker.set_tensor("beam_idx", beam_idx);

    m_talker.infer();

    // Collect all codec codes: [num_steps, num_code_groups]
    std::vector<std::vector<int64_t>> all_codes;
    all_codes.reserve(talker_max_tokens);

    auto history_len = input_len;

    // talker_temp / talker_top_k_resolved / talker_rep_penalty resolved at function entry
    // from the OmniTalkerSpeechConfig overrides (or m_config defaults if unset).
    const auto& suppress_tokens = m_config.talker_suppress_tokens;
    std::vector<int64_t> generated_first_codes;

    // Reusable tensors for decode steps
    ov::Tensor next_input(ov::element::f32, {1, 1, hidden_size});
    ov::Tensor next_pos(ov::element::i64, {1, 1});

    for (size_t step = 0; step < talker_max_tokens; step++) {
        auto logits = m_talker.get_tensor("logits");
        auto talker_hidden = m_talker.get_tensor("hidden_states");

        // Sample first codec token from talker with repetition penalty
        auto vocab_size = logits.get_shape().back();
        const auto* logits_data = logits.data<float>() + (logits.get_size() - vocab_size);
        auto first_code = sample_top_k(logits_data,
                                       vocab_size,
                                       talker_temp,
                                       talker_top_k_resolved,
                                       talker_rep_penalty,
                                       generated_first_codes,
                                       suppress_tokens);

        if (step < 3 || step % 100 == 0) {
            GENAI_DEBUG("Speech: step %zu, code=%lld (EOS=%lld)", step, (long long)first_code, (long long)m_config.codec_eos_token_id);
        }

        if (first_code == m_config.codec_eos_token_id) {
            GENAI_INFO("Speech: completed at step %zu (code=%lld matched EOS=%lld)", step, (long long)first_code, (long long)m_config.codec_eos_token_id);
            break;
        }

        generated_first_codes.push_back(first_code);

        // Get talker's last hidden state for CodePredictor
        auto hs_size = talker_hidden.get_shape().back();
        ov::Tensor last_hidden(ov::element::f32, {1, 1, hs_size});
        const auto* hs_data = talker_hidden.data<float>() + (talker_hidden.get_size() - hs_size);
        std::memcpy(last_hidden.data<float>(), hs_data, hs_size * sizeof(float));

        // Run CodePredictor for additional code groups
        auto [additional_codes, cp_embed_sum] =
            predict_codes(last_hidden, first_code, cp_temp, cp_top_k_resolved, m_rng);

        // F8: Emplace directly into all_codes (no intermediate step_codes copy)
        all_codes.emplace_back();
        auto& current_codes = all_codes.back();
        current_codes.reserve(1 + additional_codes.size());
        current_codes.push_back(first_code);
        current_codes.insert(current_codes.end(), additional_codes.begin(), additional_codes.end());

        if (chunker.on_frame(all_codes)) {
            break;
        }

        // The budget is spent, so the next input would never be used: don't wait for its text token.
        if (all_codes.size() == talker_max_tokens) {
            break;
        }

        auto* next_data = next_input.data<float>();
        auto* cp_data = cp_embed_sum.data<float>();
        for (size_t i = 0; i < hidden_size; i++) {
            next_data[i] = cp_data[i];
        }

        // One text row per step, in lockstep with `step`: the loop takes exactly one row per
        // iteration and never skips this point (every break above leaves the loop). The supply
        // pads itself past the end of the text, so there is nothing to bound here.
        const auto* trail_data = trailing.row(step);
        if (!trail_data) {
            GENAI_WARN("Speech: thinker stream truncated at step %zu, discarding the speech", step);
            return chunker.abandon();
        }
        for (size_t i = 0; i < hidden_size; i++) {
            next_data[i] += trail_data[i];
        }

        // F2: Reuse pre-allocated attention mask with set_shape
        history_len++;
        talker_attn_mask.set_shape({1, history_len});
        m_talker.set_tensor("attention_mask", talker_attn_mask);

        next_pos.data<int64_t>()[0] = static_cast<int64_t>(history_len - 1);
        m_talker.set_tensor("position_ids", next_pos);

        m_talker.set_tensor("inputs_embeds", next_input);
        m_talker.set_tensor("beam_idx", beam_idx);
        m_talker.infer();
    }

    return chunker.finish(all_codes);
}

}  // namespace ov::genai

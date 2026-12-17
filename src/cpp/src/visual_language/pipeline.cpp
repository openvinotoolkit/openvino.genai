// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "openvino/genai/visual_language/pipeline.hpp"

#include <algorithm>
#include <array>
#include <optional>
#include <random>

#include "lm_encoding.hpp"
#include "logger.hpp"
#include "lora/helper.hpp"
#include "openvino/genai/text_streamer.hpp"
#include "openvino/genai/tokenizer.hpp"
#include "openvino/genai/visual_language/perf_metrics.hpp"
#include "openvino/runtime/auto/properties.hpp"
#include "openvino/runtime/properties.hpp"
#include "sampling/sampler.hpp"
#include "utils.hpp"
#include "speculative_decoding/dflash_model_transforms.hpp"
#include "visual_language/continuous_batching_adapter.hpp"
#include "visual_language/embedding_model.hpp"
#include "visual_language/inputs_embedder.hpp"
#include "visual_language/lfm3_omni/speech_engine.hpp"
#include "visual_language/pipeline_base.hpp"
#include "visual_language/embeddings_registry.hpp"
#include "visual_language/vlm_chat_context.hpp"
#include "visual_language/vlm_config.hpp"
#include "visual_language/vlm_utils.hpp"
#ifdef ENABLE_GGUF
#    include "gguf_utils/gguf_multimodal.hpp"
#endif

using namespace ov::genai;

namespace {
[[noreturn]] void throw_omni_streaming_not_implemented() {
    OPENVINO_THROW_NOT_IMPLEMENTED(
        "This VLM backend does not implement streaming the thinker's output to a talker. "
        "Implementing this generate() overload is optional: it is needed only to support "
        "GenerationConfig::stream_text2speech. A backend without it still produces speech "
        "normally, because OmniPipeline then runs the talker over the finished text instead.");
}

void abandon_omni_streamer(const std::shared_ptr<OmniStreamerBase>& streamer) noexcept {
    try {
        streamer->abandon();
    } catch (...) {
    }
}

void update_npu_properties(const std::filesystem::path& models_dir, ov::AnyMap& properties) {
    auto vlm_config = utils::from_config_json_if_exists<VLMConfig>(models_dir, "config.json");
    switch (vlm_config.model_type) {
        case VLMModelType::GEMMA3:
            properties.insert({"NPUW_LLM_PREFILL_HINT", "STATIC"});
            break;
        default:
            break;
    }
}

void npu_auto_default_properties(ov::AnyMap& device_properties) {
    auto auto_properties = utils::pop_or_default<ov::AnyMap>(device_properties, "AUTO", {});
    auto_properties.insert(ov::device::priorities("CPU"));
    auto_properties.insert(ov::intel_auto::enable_startup_fallback(false));

    device_properties["AUTO"] = auto_properties;
}

constexpr std::array<const char*, 3> LFM3_SPEECH_MODELS{"depth_decoder", "audio_out_embeddings", "audio_decoder"};

SchedulerConfig get_vlm_scheduler_config(const ov::AnyMap& user_properties, bool bidirectional_image_attention) {
    const auto requested_scheduler = user_properties.find(ov::genai::scheduler_config.name());
    if (bidirectional_image_attention && requested_scheduler != user_properties.end()) {
        const auto& scheduler_config = requested_scheduler->second.as<SchedulerConfig>();
        OPENVINO_ASSERT(!scheduler_config.enable_prefix_caching,
                        "Prefix caching is not supported for VLMs with bidirectional image attention; "
                        "set scheduler_config.enable_prefix_caching to false");
        OPENVINO_ASSERT(!scheduler_config.dynamic_split_fuse,
                        "Chunked prefill is not supported for VLMs with bidirectional image attention; "
                        "set scheduler_config.dynamic_split_fuse to false");
    }

    auto default_scheduler = utils::get_latency_oriented_scheduler_config();
    if (bidirectional_image_attention) {
        default_scheduler.enable_prefix_caching = false;
        default_scheduler.dynamic_split_fuse = false;
    }
    return default_scheduler;
}
}

VLMDecodedResults VLMPipelineBase::generate(const std::string& prompt,
                                          const std::vector<ov::Tensor>& images,
                                          const std::vector<ov::Tensor>& videos,
                                          const std::vector<ov::Tensor>& audios,
                                          const std::vector<VideoMetadata>& videos_metadata,
                                          const GenerationConfig& generation_config,
                                          const StreamerVariant& streamer,
                                          const std::shared_ptr<OmniStreamerBase>& omni_streamer) {
    if (omni_streamer) {
        abandon_omni_streamer(omni_streamer);
        throw_omni_streaming_not_implemented();
    }
    return generate(prompt, images, videos, audios, videos_metadata, generation_config, streamer);
}

VLMDecodedResults VLMPipelineBase::generate(const ChatHistory& history,
                                          const std::vector<ov::Tensor>& images,
                                          const std::vector<ov::Tensor>& videos,
                                          const std::vector<ov::Tensor>& audios,
                                          const std::vector<VideoMetadata>& videos_metadata,
                                          const GenerationConfig& generation_config,
                                          const StreamerVariant& streamer,
                                          const std::shared_ptr<OmniStreamerBase>& omni_streamer) {
    if (omni_streamer) {
        abandon_omni_streamer(omni_streamer);
        throw_omni_streaming_not_implemented();
    }
    return generate(history, images, videos, audios, videos_metadata, generation_config, streamer);
}

class VLMPipeline::VLMPipelineImpl : public VLMBackend{
    // A config to follow for text generation.
    GenerationConfig m_generation_config;
    // VLM model config (model_type, enable_audio_output, etc.); loaded from config.json.
    VLMConfig m_vlm_config;
    // A tokenizer encoding a prompt.
    Tokenizer m_tokenizer;
    // A model to compute token embeddings.
    // Input shape: [N, conversation length].
    // Output shape: [1, conversation length, hidden_size].
    EmbeddingsModel::Ptr m_embedding;
    // A language model used to generate a response.
    // Input shapes: inputs_embeds[N, conversation length, hidden_size],
    // position_ids[N, conversation length], beam_idx[N].
    // Output shape: logits[N, conversation length, vocab_size] for NPU,
    // or logits[N, 1, vocab_size] for non-NPU if slice_before_matmul transformation
    // is successfully applied (pattern may not match all model architectures).
    ov::InferRequest m_language;
    // LoRA adapter controller
    std::optional<AdapterController> m_adapter_controller;
    // True if chat mode is activated to save conversation
    // history between generate() calls.
    bool m_is_chat_conversation = false;
    // True if generate(ChatHistory) put m_inputs_embedder into chat mode and finish_chat() hasn't reset it.
    bool m_embedder_has_chat_history = false;
    // InputsEmbedder
    std::shared_ptr<InputsEmbedder> m_inputs_embedder;
    // Component for applying sampling to lm outputs
    Sampler m_sampler;
    size_t m_max_prompt_len = std::numeric_limits<size_t>::max();
    bool m_is_npu = false;
    bool m_has_position_ids = true;
    size_t m_image_id = 0;
    size_t m_video_id = 0;
    size_t m_audio_id = 0;
    ChatHistory m_history;
    // Set when a failed chat turn dropped the KV cache while earlier turns had media. Their embeddings
    // are already released, so the history cannot be prefilled again.
    bool m_chat_state_lost = false;
    // Set once a chat turn starts to change the KV cache. A turn that fails before that keeps the whole
    // history in the KV cache.
    bool m_kv_cache_changed = false;

    // if True, full history will be used as prompt on each chat generation
    bool m_use_full_chat_history = false;
    std::weak_ptr<ChatHistoryInternalState> m_active_history;
    // It stores encoded images, videos and vision count in case when m_use_full_chat_history is true
    std::vector<ov::genai::EncodedImage> m_encoded_images;
    std::vector<ov::genai::EncodedVideo> m_encoded_videos;
    std::vector<ov::genai::EncodedAudio> m_encoded_audios;
    std::vector<size_t> m_history_image_sequence;
    std::vector<size_t> m_history_video_sequence;
    // Prompt-order audio ids across turns. Unlike 0..N, keeps reversed and repeated tags.
    std::vector<size_t> m_history_audio_sequence;
    std::vector<std::pair<std::size_t, std::size_t>> m_history_vision_count;  // pair<video count, image count>

    std::string m_system_message;
    std::shared_ptr<EmbeddingsRegistry> m_embeddings_registry;

    // LFM3-Omni speaks in the language model stream: the engine replaces the text decode loop. It is unset when the
    // export has no speech models, and a speech request then throws.
    std::unique_ptr<LFM3OmniSpeechEngine> m_speech_engine;
private:
    // Slice-before-matmul rewrites LM logits to be produced only for the last token.
    // After this transformation, default path returns logits with seq_len == 1,
    // i.e. [N, 1, vocab_size], not [N, conversation length, vocab_size].
    void compile_language_model(const std::shared_ptr<ov::Model>& language_model,
                                const std::string& device,
                                const ov::AnyMap& properties) {
        utils::apply_slice_before_matmul_transformation(language_model);
        m_language = utils::singleton_core().compile_model(
            language_model, device, properties).create_infer_request();
        m_language.get_tensor("attention_mask").set_shape({1, 0});
        if (m_adapter_controller) {
            // Initialize LoRA state before the first generation and reuse constructor-prepared tensors.
            // Subsequent unchanged applies on this request can then skip state uploads.
            m_adapter_controller->apply(m_language);
        }
    }

    void finalize_initialization(
        const std::shared_ptr<ov::Model>& language_model,
        const utils::KVAxesPosition& kv_pos
    ) {
        m_tokenizer = m_inputs_embedder->get_tokenizer();
        m_embedding = m_inputs_embedder->get_embedding_model();

        utils::CacheState& cache_state = m_inputs_embedder->get_cache_state();
        cache_state.set_cache_types(utils::get_cache_types(*language_model));
        cache_state.seq_length_axis = kv_pos.seq_len;
        m_has_position_ids = utils::has_input(language_model, "position_ids");

        if (m_generation_config.eos_token_id == -1) {
            m_generation_config.set_eos_token_id(m_tokenizer.get_eos_token_id());
        }

        m_sampler.set_tokenizer(m_tokenizer);
        m_sampler.set_seed(m_generation_config.rng_seed);
        m_sampler.set_suppressed_token_ids(m_inputs_embedder->get_suppressed_token_ids());

        m_embeddings_registry = std::make_shared<EmbeddingsRegistry>();

        // NPU does not support history, so use full chat history on each chat iteration.
        // Linear attention forces full KV cache reset, need to provide all image/video embeddings.
        // The Molmo2 chat template places the media of all turns in front of the conversation, so a new image or video
        // goes before the text of earlier turns and the KV cache cannot be reused past the first image.
        m_use_full_chat_history =
            m_is_npu || cache_state.has_linear() || m_vlm_config.model_type == VLMModelType::MOLMO2;
    }

    void initialize_from_model_and_dir(
        const std::shared_ptr<ov::Model>& language_model,
        const std::filesystem::path& models_dir,
        const std::string& device,
        const ov::AnyMap& properties
    ) {
        m_is_npu = device.find("NPU") != std::string::npos;

        utils::validate_vlm_model_properties(properties);

        auto filtered_properties = extract_adapters_from_properties(properties, &m_generation_config.adapters);
        auto& properties_copy = filtered_properties.fork();
        if (m_generation_config.adapters) {
            // Forward the adapters to InputsEmbedder sub-models before the language model prefix is set below.
            properties_copy[utils::FORWARDED_ADAPTERS_PROPERTY] = *m_generation_config.adapters;
        }
        auto kv_pos = ov::genai::utils::get_kv_axes_pos(language_model);

        // In case user provided properties per-device
        // {
        //     ov::device::properties("NPU", ...),
        //     ov::device::properties("CPU", ...)
        // }
        // or properties per model role
        // {
        //     MODEL_PROPERTIES: { "language_model": {...}, "vision_embeddings": {...} }
        // }
        auto lm_properties = utils::get_model_properties(properties_copy, "language_model", device);
        // Adapters addressed to the language model role, resolved the same way continuous batching does.
        update_adapters_from_properties(lm_properties, m_generation_config.adapters);
        lm_properties.erase(AdaptersProperty::name());

        auto device_properties = utils::pop_or_default<ov::AnyMap>(
            properties_copy, ov::device::properties.name(), { }
        );

        const auto embedder_device = m_is_npu ? "AUTO" : device;
        if (m_is_npu) {
            npu_auto_default_properties(device_properties);
        }
        if (!device_properties.empty()) {
            properties_copy[ov::device::properties.name()] = device_properties;
        }
        m_inputs_embedder = std::make_shared<InputsEmbedder>(models_dir, embedder_device, properties_copy);

        if (m_generation_config.adapters) {
            m_generation_config.adapters->set_tensor_name_prefix("base_model.model.");
            set_foreign_tensor_name_prefix(*m_generation_config.adapters, m_inputs_embedder->get_lora_tensor_prefix());
            m_adapter_controller = AdapterController(language_model, *m_generation_config.adapters, device);
        }

        ov::CompiledModel compiled_language_model;
        if (m_is_npu) {
            utils::KVDesc kv_desc;
            update_npu_properties(models_dir, lm_properties);
            std::tie(compiled_language_model, kv_desc) = utils::compile_decoder_for_npu(
                language_model,
                lm_properties,
                kv_pos);
            m_max_prompt_len = kv_desc.max_prompt_len;
        } else {
            // Slice-before-matmul rewrites LM logits to be produced only for the last token.
            // After this transformation, the non-NPU path returns logits with seq_len == 1,
            // i.e. [N, 1, vocab_size], not [N, conversation length, vocab_size].
            utils::apply_slice_before_matmul_transformation(language_model);
            compiled_language_model = utils::singleton_core().compile_model(
                language_model, device, lm_properties);
        }
        ov::genai::utils::print_compiled_model_properties(compiled_language_model, "VLM language model");

        m_language = compiled_language_model.create_infer_request();
        m_language.get_tensor("attention_mask").set_shape({1, 0});
        if (m_adapter_controller) {
            // Initialize LoRA state before the first generation and reuse constructor-prepared tensors.
            // Subsequent unchanged applies on this request can then skip state uploads.
            m_adapter_controller->apply(m_language);
        }

        finalize_initialization(language_model, kv_pos);
        if (m_vlm_config.model_type == VLMModelType::LFM3_OMNI && !m_is_npu &&
            std::all_of(LFM3_SPEECH_MODELS.begin(), LFM3_SPEECH_MODELS.end(), [&models_dir](const char* name) {
                return std::filesystem::exists(models_dir / ("openvino_" + std::string(name) + "_model.xml"));
            })) {
            m_speech_engine =
                std::make_unique<LFM3OmniSpeechEngine>(models_dir, m_language, m_embedding, device, properties_copy);
        }
    }

    void initialize_from_model_and_map(
        const std::shared_ptr<ov::Model>& language_model,
        const ModelsMap& models_map,
        const Tokenizer& tokenizer,
        const std::filesystem::path& config_dir_path,
        const std::string& device,
        const ov::AnyMap& properties
    ) {
        m_is_npu = device.find("NPU") != std::string::npos;
        OPENVINO_ASSERT(!m_is_npu,
            "VLMPipeline initialization from string isn't supported for NPU device");

        utils::validate_vlm_model_properties(properties);

        auto filtered_properties = extract_adapters_from_properties(properties, &m_generation_config.adapters);
        auto& properties_copy = filtered_properties.fork();
        if (m_generation_config.adapters) {
            // Forward the adapters to InputsEmbedder sub-models before the language model prefix is set below.
            properties_copy[utils::FORWARDED_ADAPTERS_PROPERTY] = *m_generation_config.adapters;
        }

        auto lm_properties = utils::get_model_properties(properties_copy, "language_model", device);
        update_adapters_from_properties(lm_properties, m_generation_config.adapters);
        lm_properties.erase(AdaptersProperty::name());

        m_inputs_embedder = std::make_shared<InputsEmbedder>(models_map, tokenizer, config_dir_path, device, properties_copy);

        m_tokenizer = m_inputs_embedder->get_tokenizer();
        m_embedding = m_inputs_embedder->get_embedding_model();

        const auto kv_pos = ov::genai::utils::get_kv_axes_pos(language_model);

        if (m_generation_config.adapters) {
            m_generation_config.adapters->set_tensor_name_prefix("base_model.model.");
            set_foreign_tensor_name_prefix(*m_generation_config.adapters, m_inputs_embedder->get_lora_tensor_prefix());
            m_adapter_controller = AdapterController(language_model, *m_generation_config.adapters, device);
        }

        compile_language_model(language_model, device, lm_properties);
        finalize_initialization(language_model, kv_pos);
        if (m_vlm_config.model_type == VLMModelType::LFM3_OMNI &&
            std::all_of(LFM3_SPEECH_MODELS.begin(), LFM3_SPEECH_MODELS.end(), [&models_map](const char* name) {
                return models_map.count(name) > 0;
            })) {
            m_speech_engine = std::make_unique<LFM3OmniSpeechEngine>(models_map,
                                                                     config_dir_path,
                                                                     m_language,
                                                                     m_embedding,
                                                                     device,
                                                                     properties_copy);
        }
    }
public:
    VLMPipelineImpl(const std::shared_ptr<ov::Model>& language_model,
                    const VLMConfig& vlm_config,
                    std::shared_ptr<InputsEmbedder> embedder,
                    const GenerationConfig& generation_config,
                    const std::string& device,
                    const ov::AnyMap& properties)
        : m_generation_config(generation_config),
          m_vlm_config(vlm_config) {
        m_inputs_embedder = std::move(embedder);
        const auto kv_pos = utils::get_kv_axes_pos(language_model);
        auto filtered_properties = extract_adapters_from_properties(properties, &m_generation_config.adapters);
        auto lm_properties = utils::get_model_properties(*filtered_properties, "language_model", device);
        update_adapters_from_properties(lm_properties, m_generation_config.adapters);
        lm_properties.erase(AdaptersProperty::name());
        if (m_generation_config.adapters) {
            m_generation_config.adapters->set_tensor_name_prefix(
                m_generation_config.adapters->get_tensor_name_prefix().value_or("base_model.model."));
            set_foreign_tensor_name_prefix(*m_generation_config.adapters, m_inputs_embedder->get_lora_tensor_prefix());
            m_adapter_controller = AdapterController(language_model, *m_generation_config.adapters, device);
        }
        compile_language_model(language_model, device, lm_properties);
        finalize_initialization(language_model, kv_pos);
    }

    // TODO: Route directory and ModelsMap loading through this source-based backend selection path.
    static std::shared_ptr<VLMBackend> create_vlm_backend(const VLMModelSource& model_source,
                                                          const Tokenizer& tokenizer,
                                                          const GenerationConfig& generation_config,
                                                          const std::string& device,
                                                          const ov::AnyMap& properties,
                                                          const ov::AnyMap& user_properties,
                                                          const std::string& attention_backend) {
        const auto vlm_config =
            utils::from_config_json_if_exists<VLMConfig>(model_source.get_config_dir(), "config.json");
        auto language_model = model_source.read_model("language");
        const auto default_scheduler =
            get_vlm_scheduler_config(user_properties, utils::has_input(language_model, "token_type_ids"));
        const auto scheduled = utils::extract_scheduler_config(properties, default_scheduler);
        const auto& plugin_properties = scheduled.first;
        auto embedder_properties = forward_adapters_to_submodels(plugin_properties, std::nullopt);
        embedder_properties.erase(ov::genai::prompt_lookup.name());
        auto embedder = std::make_shared<InputsEmbedder>(model_source, tokenizer, device, embedder_properties);
        const auto paged = [&]() {
            return std::make_shared<VLMContinuousBatchingAdapter>(language_model,
                                                                  embedder,
                                                                  tokenizer,
                                                                  vlm_config,
                                                                  scheduled.second,
                                                                  device,
                                                                  plugin_properties,
                                                                  generation_config);
        };
        if (utils::explicitly_requires_paged_attention(user_properties))
            return paged();
#if defined(OPENVINO_ARCH_X86_64) || defined(OPENVINO_ARCH_ARM64)
        if (attention_backend == PA_BACKEND) {
            // The paged attention conversion rewrites its model.
            try {
                return paged();
            } catch (const ov::Exception& exception) {
                utils::log_paged_attention_fallback(exception);
                language_model = model_source.read_model("language");
            }
        }
#endif
        return std::make_shared<VLMPipelineImpl>(language_model,
                                                 vlm_config,
                                                 embedder,
                                                 generation_config,
                                                 device,
                                                 plugin_properties);
    }

    VLMPipelineImpl(
        const std::filesystem::path& models_dir,
        const std::string& device,
        const ov::AnyMap& properties
    ) :
        m_generation_config{
            utils::from_config_json_if_exists<GenerationConfig>(
                models_dir, "generation_config.json"
            )
        },
        m_vlm_config{
            utils::from_config_json_if_exists<VLMConfig>(models_dir, "config.json")
        } {
        auto language_model_path = models_dir / "openvino_language_model.xml";
        auto properties_copy = properties;

        utils::extract_extensions_to_core(properties_copy);
        auto language_model = utils::singleton_core().read_model(
            language_model_path, {}, utils::get_model_properties(properties_copy, "language_model"));
        initialize_from_model_and_dir(language_model, models_dir, device, properties_copy);
    }

    VLMPipelineImpl(
        const ModelsMap& models_map,
        const Tokenizer& tokenizer,
        const std::filesystem::path& config_dir_path,
        const std::string& device,
        const ov::AnyMap& properties,
        const GenerationConfig& generation_config
    ) :
        m_generation_config{generation_config},
        m_vlm_config{
            utils::from_config_json_if_exists<VLMConfig>(config_dir_path, "config.json")
        } {
        auto properties_copy = properties;
        utils::extract_extensions_to_core(properties_copy);
        const auto& language_pair = utils::get_model_weights_pair(models_map, "language");
        auto language_model = utils::singleton_core().read_model(language_pair.first, language_pair.second);
        initialize_from_model_and_map(language_model, models_map, tokenizer, config_dir_path, device, properties_copy);
    }

    VLMPipelineImpl(
        const std::shared_ptr<ov::Model>& language_model,
        const std::filesystem::path& models_dir,
        const std::string& device,
        const ov::AnyMap& properties
    ) :
        m_generation_config{
            utils::from_config_json_if_exists<GenerationConfig>(
                models_dir, "generation_config.json"
            )
        },
        m_vlm_config{
            utils::from_config_json_if_exists<VLMConfig>(models_dir, "config.json")
        } {
        initialize_from_model_and_dir(language_model, models_dir, device, properties);
    }

    VLMPipelineImpl(
        const std::shared_ptr<ov::Model>& language_model,
        const ModelsMap& models_map,
        const Tokenizer& tokenizer,
        const std::filesystem::path& config_dir_path,
        const std::string& device,
        const ov::AnyMap& properties,
        const GenerationConfig& generation_config
    ) :
        m_generation_config{generation_config},
        m_vlm_config{
            utils::from_config_json_if_exists<VLMConfig>(config_dir_path, "config.json")
        } {
        initialize_from_model_and_map(language_model, models_map, tokenizer, config_dir_path, device, properties);
    }

    VLMDecodedResults generate(
        const std::string& prompt,
        const std::vector<ov::Tensor>& images,
        const GenerationConfig& generation_config,
        const StreamerVariant& streamer
    ) override {
        return generate(prompt, images, {}, generation_config, streamer);
    }

    VLMDecodedResults generate(
        const std::string& prompt,
        const std::vector<ov::Tensor>& images,
        const std::vector<ov::Tensor>& videos,
        const GenerationConfig& generation_config,
        const StreamerVariant& streamer
    ) override {
        return generate(prompt, images, videos, {}, {}, generation_config, streamer);
    }

    VLMDecodedResults generate(
        const std::string& prompt,
        const std::vector<ov::Tensor>& images,
        const std::vector<ov::Tensor>& videos,
        const std::vector<ov::Tensor>& audios,
        const std::vector<VideoMetadata>& videos_metadata,
        const GenerationConfig& generation_config,
        const StreamerVariant& streamer
    ) override {
        return generate_with_speech(
            prompt, images, videos, audios, videos_metadata, generation_config, streamer, std::nullopt);
    }

    VLMDecodedResults generate_with_speech(
        const std::string& prompt,
        const std::vector<ov::Tensor>& images,
        const std::vector<ov::Tensor>& videos,
        const std::vector<ov::Tensor>& audios,
        const std::vector<VideoMetadata>& videos_metadata,
        const GenerationConfig& generation_config_in,
        const StreamerVariant& streamer,
        const std::optional<SpeechRequest>& speech_request
    ) override {
        // Local mutable copy: setup_generation_config(...) and downstream callees mutate fields
        // (rng_seed, eos_token_id, ...). The public-base signature is const-ref by contract.
        m_active_history.reset();
        GenerationConfig generation_config = generation_config_in;
        auto generate_start_time = std::chrono::steady_clock::now();
        VLMPerfMetrics perf_metrics;
        auto& raw_counters = perf_metrics.raw_metrics;

        OPENVINO_ASSERT(!m_chat_state_lost,
                        "A failed chat turn dropped the KV cache, and the media of earlier turns is no longer "
                        "available to prefill the history again. Call finish_chat() and start a new chat.");

        if (!m_is_chat_conversation) {
            reset_language_state();
            m_language.get_tensor("attention_mask").set_shape({1, 0});
            // A previous generate() that threw after tokenization skipped the cache_state.reset_state() at the end of
            // generate().
            m_inputs_embedder->get_cache_state().reset_state();
            if (m_embedder_has_chat_history) {
                m_inputs_embedder->finish_chat();
                m_embedder_has_chat_history = false;
            }
        }

        setup_generation_config(generation_config);

        bool intermediate_remote_tensor = true;
        if (m_is_npu) {
            validate_inputs_for_npu(images, videos, generation_config);
            intermediate_remote_tensor = false;
        }

        m_inputs_embedder->set_vision_token_pruning_config(generation_config.pruning_ratio,
                                                           generation_config.relevance_weight);
        m_inputs_embedder->set_adapters(generation_config.adapters);

        const auto embeddings_start_time = std::chrono::steady_clock::now();
        
        // Guarded so the metric holds one entry per actual encode: an unconditional emplace
        // reports an audio encode for text-only requests too.
        std::vector<ov::genai::EncodedAudio> encoded_audios;
        if (!audios.empty()) {
            const auto audio_encoding_start = std::chrono::steady_clock::now();
            encoded_audios = m_inputs_embedder->encode_audios(audios);
            PerfMetrics::emplace_duration(perf_metrics.vlm_raw_metrics.audio_encoding_durations,
                                          audio_encoding_start);
        }

        const auto vision_encoding_start = std::chrono::steady_clock::now();
        auto encoded_images = m_inputs_embedder->encode_images(images);
        auto encoded_videos = m_inputs_embedder->encode_videos(videos, videos_metadata);
        PerfMetrics::emplace_duration(perf_metrics.vlm_raw_metrics.vision_encoding_durations, vision_encoding_start);

        vlm_utils::update_image_slice_counts(perf_metrics, encoded_images);

        auto [unified_prompt, image_sequence, video_sequence, audio_sequence] = m_inputs_embedder->normalize_prompt(prompt, m_image_id, m_video_id, m_audio_id, encoded_images, encoded_videos, encoded_audios);

        const size_t new_image_count = encoded_images.size();
        // Restores the chat history on CANCEL or on any exception thrown during this turn.
        // CANCEL leaves the KV cache to update_chat_history(); an exception also restores it here.
        struct ChatTurnRollback {
            VLMPipelineImpl& pipe;
            const size_t history = pipe.m_history.size();
            const size_t images = pipe.m_encoded_images.size();
            const size_t videos = pipe.m_encoded_videos.size();
            const size_t audios = pipe.m_encoded_audios.size();
            const size_t image_sequence = pipe.m_history_image_sequence.size();
            const size_t video_sequence = pipe.m_history_video_sequence.size();
            const size_t audio_sequence = pipe.m_history_audio_sequence.size();
            const size_t vision_count = pipe.m_history_vision_count.size();
            // Only chat with KV cache reuse restores from the snapshot, so other modes skip the copy.
            utils::CacheState cache_state = pipe.m_is_chat_conversation && !pipe.m_use_full_chat_history
                                                ? pipe.m_inputs_embedder->get_cache_state()
                                                : utils::CacheState{};
            bool active = true;

            explicit ChatTurnRollback(VLMPipelineImpl& pipe) : pipe(pipe) {
                pipe.m_kv_cache_changed = false;
            }
            ~ChatTurnRollback() {
                if (active) {
                    restore();
                    pipe.recover_cache_after_failed_turn(cache_state);
                }
            }

            void restore() {
                while (pipe.m_history.size() > history) {
                    pipe.m_history.pop_back();
                }
                pipe.m_encoded_images.resize(images);
                pipe.m_encoded_videos.resize(videos);
                pipe.m_encoded_audios.resize(audios);
                pipe.m_history_image_sequence.resize(image_sequence);
                pipe.m_history_video_sequence.resize(video_sequence);
                pipe.m_history_audio_sequence.resize(audio_sequence);
                pipe.m_history_vision_count.resize(vision_count);
                active = false;
            }
        } chat_turn_rollback{*this};

        if (m_is_chat_conversation) {
            m_history.push_back({{"role", "user"}, {"content", unified_prompt}});

            const auto template_start = std::chrono::steady_clock::now();
            unified_prompt = m_tokenizer.apply_chat_template(m_history, true);
            PerfMetrics::emplace_duration(raw_counters.chat_template_durations, template_start);

            if (m_use_full_chat_history) {
                m_history_vision_count.emplace_back(std::make_pair(video_sequence.size(), image_sequence.size()));

                m_encoded_images.reserve(m_encoded_images.size() + encoded_images.size());
                m_encoded_images.insert(m_encoded_images.end(), encoded_images.begin(), encoded_images.end());
                m_history_image_sequence.insert(m_history_image_sequence.end(),
                                                image_sequence.begin(), image_sequence.end());
                image_sequence = m_history_image_sequence;
                encoded_images = m_encoded_images;

                m_encoded_videos.reserve(m_encoded_videos.size() + encoded_videos.size());
                m_encoded_videos.insert(m_encoded_videos.end(), encoded_videos.begin(), encoded_videos.end());
                m_history_video_sequence.insert(m_history_video_sequence.end(),
                                                video_sequence.begin(), video_sequence.end());
                video_sequence = m_history_video_sequence;
                encoded_videos = m_encoded_videos;

                m_encoded_audios.reserve(m_encoded_audios.size() + encoded_audios.size());
                m_encoded_audios.insert(m_encoded_audios.end(), encoded_audios.begin(), encoded_audios.end());
                // Ids are absolute, so they index m_encoded_audios directly.
                m_history_audio_sequence.insert(m_history_audio_sequence.end(),
                                                audio_sequence.begin(),
                                                audio_sequence.end());
                audio_sequence = m_history_audio_sequence;
                encoded_audios = m_encoded_audios;

                m_inputs_embedder->start_chat(m_system_message);
            } else {
                vlm_utils::rebase_media_sequence(image_sequence, m_image_id);
                vlm_utils::rebase_media_sequence(video_sequence, m_video_id);
                vlm_utils::rebase_media_sequence(audio_sequence, m_audio_id);
            }
        } else {
            m_inputs_embedder->set_prompt_formatting(
                generation_config.apply_chat_template ? PromptFormatting::NeedsTemplate : PromptFormatting::Raw);
        }

        auto finish_info = prepare_inputs_and_generate(
            unified_prompt,
            encoded_images,
            encoded_videos,
            encoded_audios,
            image_sequence,
            video_sequence,
            audio_sequence,
            m_history_vision_count,
            generation_config,
            perf_metrics,
            streamer,
            speech_request,
            intermediate_remote_tensor,
            embeddings_start_time
        );

        EncodedResults& encoded_result = finish_info.results;

        auto decode_start_time = std::chrono::steady_clock::now();
        VLMDecodedResults decoded;
        for (size_t idx = 0; idx < encoded_result.tokens.size(); ++idx) {
            decoded.texts.push_back(m_tokenizer.decode(encoded_result.tokens.at(idx)));
            decoded.scores.push_back(encoded_result.scores.at(idx));
        }
        decoded.finish_reasons = encoded_result.finish_reasons;
        auto decode_end_time = std::chrono::steady_clock::now();

        std::string decoded_results = decoded.texts.at(0);
        if (m_is_chat_conversation) {
            // Update m_history with pruned content if pruning is enabled
            if (generation_config.pruning_ratio > 0) {
                auto history_state = ChatHistoryInternalState::get_or_create(m_history, m_embeddings_registry);
                size_t last_user_idx = history_state->get_last_user_message_index();

                // Replace the original prompt with the pruned prompt after CDPruner
                auto user_message = m_history[last_user_idx];
                std::string original_prompt = user_message["content"].get_string();
                user_message["content"] = m_inputs_embedder->get_last_pruned_prompt(original_prompt);
                m_history[last_user_idx] = user_message;
            }

            m_inputs_embedder->update_chat_history(decoded_results, finish_info.streaming_finish_status);

            if (finish_info.streaming_finish_status != ov::genai::GenerationStatus::CANCEL) {
                // Tail of chat template is missing in KV cache.
                // Find the tail to concatenate it with the next input prompt.
                m_history.push_back({{"role", "assistant"}, {"content", decoded_results}});
                m_image_id += new_image_count;
                m_video_id += videos.size();
                m_audio_id += audios.size();
            } else {
                chat_turn_rollback.restore();
            }
        } else {
            utils::CacheState& cache_state = m_inputs_embedder->get_cache_state();
            cache_state.reset_state();
        }
        chat_turn_rollback.active = false;

        if (!(m_is_chat_conversation && m_use_full_chat_history)) {
            m_encoded_images.clear();
            m_encoded_videos.clear();
            m_encoded_audios.clear();
            m_history_image_sequence.clear();
            m_history_video_sequence.clear();
            m_history_audio_sequence.clear();
            m_history_vision_count.clear();
        }

        auto generate_end_time = std::chrono::steady_clock::now();
        decoded.perf_metrics = VLMPerfMetrics(encoded_result.perf_metrics);
        if (speech_request) {
            // Speech and text come from one decode loop, so the speech time is the whole call.
            auto& speech_metrics = decoded.speech_result.perf_metrics;
            speech_metrics.generation_time_ms =
                PerfMetrics::get_microsec(generate_end_time - generate_start_time) / 1000.0f;
            if (finish_info.speech_waveform) {
                speech_metrics.num_generated_samples = finish_info.speech_waveform.get_size();
                decoded.speech_result.waveforms.push_back(std::move(finish_info.speech_waveform));
            }
        }

        // Common perf metrics
        auto& res_raw_counters = decoded.perf_metrics.raw_metrics;
        decoded.perf_metrics.num_input_tokens = perf_metrics.num_input_tokens;
        decoded.perf_metrics.load_time = this->get_load_time();
        PerfMetrics::emplace_duration(res_raw_counters.generate_durations, generate_start_time, generate_end_time);
        PerfMetrics::emplace_duration(res_raw_counters.detokenization_durations, decode_start_time, decode_end_time);
        
        res_raw_counters.tokenization_durations.insert(res_raw_counters.tokenization_durations.end(), raw_counters.tokenization_durations.begin(), raw_counters.tokenization_durations.end());
        res_raw_counters.chat_template_durations.insert(res_raw_counters.chat_template_durations.end(), raw_counters.chat_template_durations.begin(), raw_counters.chat_template_durations.end());

        // VLM specific perf metrics
        decoded.perf_metrics.vlm_raw_metrics.prepare_embeddings_durations.insert(
            decoded.perf_metrics.vlm_raw_metrics.prepare_embeddings_durations.end(),
            perf_metrics.vlm_raw_metrics.prepare_embeddings_durations.begin(),
            perf_metrics.vlm_raw_metrics.prepare_embeddings_durations.end()
        );

        decoded.perf_metrics.vlm_raw_metrics.vision_encoding_durations.insert(
            decoded.perf_metrics.vlm_raw_metrics.vision_encoding_durations.end(),
            perf_metrics.vlm_raw_metrics.vision_encoding_durations.begin(),
            perf_metrics.vlm_raw_metrics.vision_encoding_durations.end()
        );

        decoded.perf_metrics.vlm_raw_metrics.audio_encoding_durations.insert(
            decoded.perf_metrics.vlm_raw_metrics.audio_encoding_durations.end(),
            perf_metrics.vlm_raw_metrics.audio_encoding_durations.begin(),
            perf_metrics.vlm_raw_metrics.audio_encoding_durations.end()
        );

        decoded.perf_metrics.vlm_raw_metrics.text_embedding_durations.insert(
            decoded.perf_metrics.vlm_raw_metrics.text_embedding_durations.end(),
            perf_metrics.vlm_raw_metrics.text_embedding_durations.begin(),
            perf_metrics.vlm_raw_metrics.text_embedding_durations.end()
        );
        
        decoded.perf_metrics.vlm_raw_metrics.per_image_slice_counts.insert(
            decoded.perf_metrics.vlm_raw_metrics.per_image_slice_counts.end(),
            perf_metrics.vlm_raw_metrics.per_image_slice_counts.begin(),
            perf_metrics.vlm_raw_metrics.per_image_slice_counts.end()
        );

        // Evaluate statistics
        decoded.perf_metrics.m_evaluated = false;
        decoded.perf_metrics.evaluate_statistics(generate_start_time);

        return decoded;
    }

    VLMDecodedResults generate(
        const ChatHistory& history,
        const std::vector<ov::Tensor>& images,
        const GenerationConfig& generation_config,
        const StreamerVariant& streamer
    ) override {
        return generate(history, images, {}, generation_config, streamer);
    }

    VLMDecodedResults generate(
        const ChatHistory& history,
        const std::vector<ov::Tensor>& images,
        const std::vector<ov::Tensor>& videos,
        const GenerationConfig& generation_config,
        const StreamerVariant& streamer
    ) override {
        return generate(history, images, videos, {}, {}, generation_config, streamer);
    }

    VLMDecodedResults generate(
        const ChatHistory& history,
        const std::vector<ov::Tensor>& images,
        const std::vector<ov::Tensor>& videos,
        const std::vector<ov::Tensor>& audios,
        const std::vector<VideoMetadata>& videos_metadata,
        const GenerationConfig& generation_config,
        const StreamerVariant& streamer
    ) override {
        return generate_with_speech(
            history, images, videos, audios, videos_metadata, generation_config, streamer, std::nullopt);
    }

    VLMDecodedResults generate_with_speech(
        const ChatHistory& history,
        const std::vector<ov::Tensor>& images,
        const std::vector<ov::Tensor>& videos,
        const std::vector<ov::Tensor>& audios,
        const std::vector<VideoMetadata>& videos_metadata,
        const GenerationConfig& generation_config_in,
        const StreamerVariant& streamer,
        const std::optional<SpeechRequest>& speech_request
    ) override {
        GenerationConfig generation_config = generation_config_in;
        auto generate_start_time = std::chrono::steady_clock::now();
        VLMPerfMetrics perf_metrics;
        auto& raw_counters = perf_metrics.raw_metrics;

        // ChatHistory carries the conversation, so a later string generate() must not continue it.
        const bool was_chat_conversation = m_is_chat_conversation;
        struct ChatModeGuard {
            bool& flag;
            const bool saved;
            ~ChatModeGuard() {
                flag = saved;
            }
        } chat_mode_guard{m_is_chat_conversation, was_chat_conversation};
        m_is_chat_conversation = true;

        setup_generation_config(generation_config);

        bool intermediate_remote_tensor = true;
        if (m_is_npu) {
            validate_inputs_for_npu(images, videos, generation_config);
            intermediate_remote_tensor = false;
        }

        m_inputs_embedder->set_vision_token_pruning_config(generation_config.pruning_ratio,
                                                           generation_config.relevance_weight);
        m_inputs_embedder->set_adapters(generation_config.adapters);

        const auto embeddings_start_time = std::chrono::steady_clock::now();
        VLMChatContext chat_context(history, m_embeddings_registry, *m_inputs_embedder);

        std::vector<ov::Tensor> single_images;
        single_images.reserve(images.size());
        for (const auto& image : images) {
            const auto& shape = image.get_shape();
            if (shape.size() == 4) {
                OPENVINO_ASSERT(shape[0] > 0, "Image batches must contain at least one image.");
                for (size_t batch_idx = 0; batch_idx < shape[0]; ++batch_idx) {
                    single_images.emplace_back(image,
                                               ov::Coordinate{batch_idx, 0, 0, 0},
                                               ov::Coordinate{batch_idx + 1, shape[1], shape[2], shape[3]});
                }
            } else {
                single_images.push_back(image);
            }
        }

        // A failed call drops the KV cache. An empty token cache then makes the next call prefill
        // the whole history, since the KV cache no longer holds any of it. Armed before process(),
        // which truncates an edited history before it can throw.
        struct ChatHistoryCallRollback {
            VLMPipelineImpl& pipe;
            VLMChatContext& chat_context;
            bool active = true;
            ~ChatHistoryCallRollback() {
                if (active) {
                    chat_context.rollback();
                    pipe.drop_kv_cache();
                }
            }
        } chat_history_call_rollback{*this, chat_context};

        auto processed_chat_data = chat_context.process(single_images, videos, videos_metadata, audios);

        perf_metrics.vlm_raw_metrics.vision_encoding_durations.emplace_back(processed_chat_data.vision_encoding_duration);
        auto& audio_durations = perf_metrics.vlm_raw_metrics.audio_encoding_durations;
        audio_durations.insert(audio_durations.end(),
                               processed_chat_data.audio_encoding_durations.begin(),
                               processed_chat_data.audio_encoding_durations.end());

        const auto history_state = ChatHistoryInternalState::get_or_create(history, m_embeddings_registry);
        bool use_full_history = processed_chat_data.needs_kv_cache_reset || m_use_full_chat_history ||
                                m_active_history.lock() != history_state ||
                                m_inputs_embedder->get_cache_state().get_state().empty();
        m_active_history = history_state;

        if (use_full_history) {
            reset_language_state();
            m_language.get_tensor("attention_mask").set_shape({1, 0});
            m_inputs_embedder->get_cache_state().reset_state();
            m_inputs_embedder->start_chat("");
            m_embedder_has_chat_history = true;
        }

        const auto template_start = std::chrono::steady_clock::now();
        std::string templated_history = m_tokenizer.apply_chat_template(
            processed_chat_data.normalized_history,
            true
        );
        PerfMetrics::emplace_duration(raw_counters.chat_template_durations, template_start);

        ov::genai::utils::GenerationFinishInfo generation_finish_info;

        const auto& images_embeds = use_full_history
            ? processed_chat_data.encoded_images
            : processed_chat_data.new_encoded_images;
        const auto& videos_embeds = use_full_history
            ? processed_chat_data.encoded_videos
            : processed_chat_data.new_encoded_videos;
        const auto& image_seq = use_full_history
            ? processed_chat_data.image_sequence
            : processed_chat_data.new_image_sequence;
        const auto& video_seq = use_full_history
            ? processed_chat_data.video_sequence
            : processed_chat_data.new_video_sequence;
        const auto& audios_embeds = use_full_history
            ? processed_chat_data.encoded_audios
            : processed_chat_data.new_encoded_audios;
        const auto& audio_seq = use_full_history
            ? processed_chat_data.audio_sequence
            : processed_chat_data.new_audio_sequence;
        const auto& vision_counts = use_full_history
            ? processed_chat_data.vision_counts
            : std::vector<std::pair<std::size_t, std::size_t>>{ {video_seq.size(), image_seq.size()} };

        vlm_utils::update_image_slice_counts(perf_metrics, images_embeds);

        generation_finish_info = prepare_inputs_and_generate(
            templated_history,
            images_embeds,
            videos_embeds,
            audios_embeds,
            image_seq,
            video_seq,
            audio_seq,
            vision_counts,
            generation_config,
            perf_metrics,
            streamer,
            speech_request,
            intermediate_remote_tensor,
            embeddings_start_time
        );

        EncodedResults& encoded_result = generation_finish_info.results;

        // Update pruned content after generation (CDPruner has run during prepare_inputs_and_generate)
        if (generation_config.pruning_ratio > 0) {
            chat_context.apply_pruning_to_last_message();
        }

        auto decode_start_time = std::chrono::steady_clock::now();
        VLMDecodedResults decoded;
        for (size_t idx = 0; idx < encoded_result.tokens.size(); ++idx) {
            decoded.texts.push_back(m_tokenizer.decode(encoded_result.tokens.at(idx)));
            decoded.scores.push_back(encoded_result.scores.at(idx));
        }
        decoded.finish_reasons = encoded_result.finish_reasons;
        auto decode_end_time = std::chrono::steady_clock::now();

        std::string decoded_text = decoded.texts.at(0);

        m_inputs_embedder->update_chat_history(decoded_text, generation_finish_info.streaming_finish_status);

        if (generation_finish_info.streaming_finish_status == ov::genai::GenerationStatus::CANCEL) {
            chat_context.rollback();
        }
        chat_history_call_rollback.active = false;

        auto generate_end_time = std::chrono::steady_clock::now();
        decoded.perf_metrics = VLMPerfMetrics(encoded_result.perf_metrics);
        if (speech_request) {
            // Speech and text come from one decode loop, so the speech time is the whole call.
            auto& speech_metrics = decoded.speech_result.perf_metrics;
            speech_metrics.generation_time_ms =
                PerfMetrics::get_microsec(generate_end_time - generate_start_time) / 1000.0f;
            if (generation_finish_info.speech_waveform) {
                speech_metrics.num_generated_samples = generation_finish_info.speech_waveform.get_size();
                decoded.speech_result.waveforms.push_back(std::move(generation_finish_info.speech_waveform));
            }
        }

        // Common perf metrics
        auto& res_raw_counters = decoded.perf_metrics.raw_metrics;
        decoded.perf_metrics.num_input_tokens = perf_metrics.num_input_tokens;
        decoded.perf_metrics.load_time = this->get_load_time();
        PerfMetrics::emplace_duration(res_raw_counters.generate_durations, generate_start_time, generate_end_time);
        PerfMetrics::emplace_duration(res_raw_counters.detokenization_durations, decode_start_time, decode_end_time);
        res_raw_counters.tokenization_durations.insert(res_raw_counters.tokenization_durations.end(), raw_counters.tokenization_durations.begin(), raw_counters.tokenization_durations.end());
        res_raw_counters.chat_template_durations.insert(res_raw_counters.chat_template_durations.end(), raw_counters.chat_template_durations.begin(), raw_counters.chat_template_durations.end());

        // VLM specific perf metrics
        decoded.perf_metrics.vlm_raw_metrics.prepare_embeddings_durations.insert(
            decoded.perf_metrics.vlm_raw_metrics.prepare_embeddings_durations.end(),
            perf_metrics.vlm_raw_metrics.prepare_embeddings_durations.begin(),
            perf_metrics.vlm_raw_metrics.prepare_embeddings_durations.end()
        );

        decoded.perf_metrics.vlm_raw_metrics.vision_encoding_durations.insert(
            decoded.perf_metrics.vlm_raw_metrics.vision_encoding_durations.end(),
            perf_metrics.vlm_raw_metrics.vision_encoding_durations.begin(),
            perf_metrics.vlm_raw_metrics.vision_encoding_durations.end()
        );

        decoded.perf_metrics.vlm_raw_metrics.audio_encoding_durations.insert(
            decoded.perf_metrics.vlm_raw_metrics.audio_encoding_durations.end(),
            perf_metrics.vlm_raw_metrics.audio_encoding_durations.begin(),
            perf_metrics.vlm_raw_metrics.audio_encoding_durations.end()
        );

        decoded.perf_metrics.vlm_raw_metrics.text_embedding_durations.insert(
            decoded.perf_metrics.vlm_raw_metrics.text_embedding_durations.end(),
            perf_metrics.vlm_raw_metrics.text_embedding_durations.begin(),
            perf_metrics.vlm_raw_metrics.text_embedding_durations.end()
        );

        decoded.perf_metrics.vlm_raw_metrics.per_image_slice_counts.insert(
            decoded.perf_metrics.vlm_raw_metrics.per_image_slice_counts.end(),
            perf_metrics.vlm_raw_metrics.per_image_slice_counts.begin(),
            perf_metrics.vlm_raw_metrics.per_image_slice_counts.end()
        );

        // Evaluate statistics
        decoded.perf_metrics.m_evaluated = false;
        decoded.perf_metrics.evaluate_statistics(generate_start_time);

        return decoded;
    }

    void start_chat(const std::string& system_message) override {
        m_active_history.reset();
        m_is_chat_conversation = true;
        m_system_message = system_message;
        m_inputs_embedder->start_chat(m_system_message);
        if (system_message.empty()) {
            return;
        }
        m_history.clear();
        m_history.push_back({{"role", "system"}, {"content", m_system_message}});
    }

    void finish_chat() override {
        m_active_history.reset();
        m_is_chat_conversation = false;
        m_chat_state_lost = false;
        m_image_id = 0;
        m_video_id = 0;
        m_audio_id = 0;
        // Resetting state may be slow.
        reset_language_state();
        m_language.get_tensor("attention_mask").set_shape({0, 0});
        // clear all chat history
        m_inputs_embedder->finish_chat();
        m_embedder_has_chat_history = false;
        m_history.clear();
        m_encoded_images.clear();
        m_encoded_videos.clear();
        m_encoded_audios.clear();
        m_history_image_sequence.clear();
        m_history_video_sequence.clear();
        m_history_audio_sequence.clear();
        m_history_vision_count.clear();
    }

    Tokenizer get_tokenizer() const override {
        return m_tokenizer;
    }

    void set_chat_template(const std::string& new_template) override {
        OPENVINO_ASSERT(!m_is_chat_conversation, "Chat template cannot be changed once start_chat() is called. Please, finish current chat via finish_chat()");
        m_tokenizer.set_chat_template(new_template);
    }

    GenerationConfig get_generation_config() const override {
        return m_generation_config;
    }

    void set_generation_config(const GenerationConfig& new_config) override {
        int64_t default_eos_token_id = m_generation_config.eos_token_id;
        auto default_stop_token_ids = m_generation_config.stop_token_ids;
        m_generation_config = new_config;

        // If stop_token_ids were not provided, take value from default config
        if (m_generation_config.stop_token_ids.empty())
            m_generation_config.stop_token_ids = default_stop_token_ids;
        // if eos_token_id was not provided in config forward from default config
        if (m_generation_config.eos_token_id == -1)
            m_generation_config.set_eos_token_id(default_eos_token_id);

        m_generation_config.validate();
    }

    bool supports_hidden_states_collection() const override {
        return false;
    }

    bool is_audio_output_enabled() const override {
        return m_vlm_config.enable_audio_output;
    }

private:
    void reset_language_state() {
        if (m_adapter_controller) {
            // Preserve adapter-owned state variables
            for (auto& state : m_language.query_state()) {
                if (!m_adapter_controller->has_state_name(state.get_name())) {
                    state.reset();
                }
            }
        } else {
            m_language.reset_state();
        }
    }

    size_t get_kv_cache_length(size_t seq_length_axis) {
        for (auto& state : m_language.query_state()) {
            if (!m_adapter_controller || !m_adapter_controller->has_state_name(state.get_name())) {
                return state.get_state().get_shape().at(seq_length_axis);
            }
        }
        return 0;
    }

    // Runs while a failed turn unwinds, so it must not throw.
    void recover_cache_after_failed_turn(utils::CacheState& snapshot) noexcept {
        // A turn that failed before it changed the KV cache leaves the whole history there. Keeping only a
        // prefix would make the next turn prefill earlier media, whose features are already released.
        auto& history_tokens = snapshot.get_state();
        size_t kept_length = history_tokens.size();
        if (m_kv_cache_changed) {
            // align_cache_and_history() may have trimmed inside the old history, and the turn then wrote
            // its own tokens there. Only the prefix still shared with the live token cache holds the old
            // tokens. Measured before update_chat_history() resizes the live cache.
            const auto& live_tokens = m_inputs_embedder->get_cache_state().get_state();
            kept_length =
                std::mismatch(history_tokens.begin(), history_tokens.end(), live_tokens.begin(), live_tokens.end())
                    .first -
                history_tokens.begin();
        }
        try {
            // Undoes model-specific embedder state the same way as a cancelled turn. Its token cache
            // changes do not matter: every path below overwrites the cache state.
            m_inputs_embedder->update_chat_history("", ov::genai::GenerationStatus::CANCEL);
        } catch (const std::exception& error) {
            GENAI_ERR("Failed to roll back the inputs embedder after a failed chat turn: %s", error.what());
        }
        utils::CacheState& cache_state = m_inputs_embedder->get_cache_state();
        if (!m_is_chat_conversation || m_use_full_chat_history) {
            // Nothing in the cache outlives such a call: the next one prefills from scratch.
            cache_state.reset_state();
            return;
        }
        if (snapshot.get_state().empty()) {
            // A failed first turn: trimming the whole KV cache would build a zero-size tensor, see
            // update_chat_history(). Drop it instead.
            drop_kv_cache();
            return;
        }
        try {
            // Whatever lies past the kept prefix is trimmed by the next turn, like a cancelled answer.
            const size_t kv_length = get_kv_cache_length(snapshot.seq_length_axis);
            if (kept_length > 0 && kv_length >= kept_length) {
                history_tokens.resize(kept_length);
                cache_state = snapshot;
                cache_state.num_tokens_to_trim = kv_length - kept_length;
                m_language.get_tensor("attention_mask").set_shape({1, kv_length});
                return;
            }
            GENAI_ERR("KV cache holds %zu tokens after a failed chat turn, %zu of them match the chat history.",
                      kv_length,
                      kept_length);
        } catch (const std::exception& error) {
            GENAI_ERR("Failed to restore the KV cache after a failed chat turn: %s", error.what());
        }
        drop_kv_cache();
        // Media ids advance only after a successful turn, so they count the media of earlier turns.
        m_chat_state_lost = m_image_id > 0 || m_video_id > 0 || m_audio_id > 0;
    }

    // Runs while a failed call unwinds: throwing here would call std::terminate and hide the original error.
    void drop_kv_cache() noexcept {
        try {
            reset_language_state();
            m_language.get_tensor("attention_mask").set_shape({1, 0});
        } catch (const std::exception& error) {
            GENAI_ERR("Failed to reset the KV cache after a failed call: %s", error.what());
        }
        m_inputs_embedder->get_cache_state().reset_state();
    }

    void setup_generation_config(GenerationConfig& generation_config) {
        // If stop_token_ids were not provided, take value from default m_generation_config
        if (generation_config.stop_token_ids.empty())
            generation_config.stop_token_ids = m_generation_config.stop_token_ids;

        // If eos_token_id was not provided, take value from default m_generation_config
        if (generation_config.eos_token_id == -1)
            generation_config.set_eos_token_id(m_generation_config.eos_token_id);
        generation_config.validate();
        utils::assert_no_token_logprobs_for_text(generation_config);
        // Beam search selects tokens without the LogitProcessor, so it would sample suppressed ids
        OPENVINO_ASSERT(!generation_config.is_beam_search() || m_inputs_embedder->get_suppressed_token_ids().empty(),
                        "Beam search is not supported for this model because it has suppressed token ids");
    }

    void validate_inputs_for_npu(
        const std::vector<ov::Tensor>& images,
        const std::vector<ov::Tensor>& videos,
        const GenerationConfig& generation_config
    ) {
        OPENVINO_ASSERT(generation_config.is_greedy_decoding() || generation_config.is_multinomial(),
            "Currently only greedy and multinomial decoding are supported for NPU device!");
        OPENVINO_ASSERT(generation_config.num_return_sequences == 1u,
            "Currently only \"num_return_sequences\" equal to 1 is supported for NPU device!");
        if (m_is_chat_conversation)
            OPENVINO_ASSERT(videos.empty(), "Chat mode is currently not supported with video input for NPU device!");
    }

    ov::genai::utils::GenerationFinishInfo prepare_inputs_and_generate(
        const std::string& unified_prompt,
        const std::vector<ov::genai::EncodedImage>& encoded_images,
        const std::vector<ov::genai::EncodedVideo>& encoded_videos,
        const std::vector<ov::genai::EncodedAudio>& encoded_audios,
        const std::vector<size_t>& image_sequence,
        const std::vector<size_t>& video_sequence,
        const std::vector<size_t>& audio_sequence,
        const std::vector<std::pair<std::size_t, std::size_t>>& history_vision_count,
        GenerationConfig& generation_config,
        VLMPerfMetrics& perf_metrics,
        const StreamerVariant& streamer,
        const std::optional<SpeechRequest>& speech_request,
        const bool use_intermediate_remote_tensor,
        const std::chrono::steady_clock::time_point& embeddings_start_time
    ) {
        ov::Tensor inputs_embeds;
        bool recalculate_merged_embeddings = encoded_images.size() > 0 || encoded_videos.size() > 0;

        inputs_embeds = m_inputs_embedder->get_inputs_embeds(
            unified_prompt,
            encoded_images,
            encoded_videos,
            encoded_audios,
            perf_metrics,
            recalculate_merged_embeddings,
            image_sequence,
            video_sequence,
            audio_sequence,
            history_vision_count
        );
        PerfMetrics::emplace_duration(perf_metrics.vlm_raw_metrics.prepare_embeddings_durations, embeddings_start_time);

        if (m_is_npu) {
            // Prefill model in NPU is reshaped to NPUW_LLM_MAX_PROMPT_LEN x NPUW_LLM_MAX_PROMPT_LEN
            OPENVINO_ASSERT(inputs_embeds.get_shape().at(1) <= m_max_prompt_len,
                "VLM pipeline on NPU may only process input embeddings up to ", m_max_prompt_len,
                " tokens. ", inputs_embeds.get_shape().at(1), " is passed.\nSet the \"MAX_PROMPT_LEN\""
                " config option to increase the limit.");
        }

        utils::CacheState& cache_state = m_inputs_embedder->get_cache_state();

        if (m_is_chat_conversation) {
            if (m_use_full_chat_history) {
                cache_state.reset_state();
                // Keep LoRA state: reset_state() would clear it and apply() below does not restore it.
                reset_language_state();
                m_language.get_tensor("attention_mask").set_shape({1, 0});
            } else {
                bool needs_full_reset = cache_state.needs_reset();
                m_kv_cache_changed = true;
                utils::trim_kv_cache(m_language, cache_state, m_adapter_controller);
                if (needs_full_reset) {
                    m_language.get_tensor("attention_mask").set_shape({1, 0});
                }
            }
        }

        if (m_adapter_controller) {
            m_adapter_controller->apply(m_language, generation_config.adapters);
        }

        std::vector<SequenceGroup::Ptr> requests;
        size_t request_id = 0;

        const size_t history_size = m_language.get_tensor("attention_mask").get_shape().at(1) - cache_state.num_tokens_to_trim;
        const size_t inputs_embeds_size = inputs_embeds.get_shape().at(1);

        std::vector<int64_t> tokenized_history = cache_state.get_state();
        ov::Tensor prompt_ids(ov::element::i64, { history_size + inputs_embeds_size });
        OPENVINO_ASSERT(prompt_ids.get_size() >= tokenized_history.size(), "Prompt ids size is less than tokenized history size");
        std::fill_n(prompt_ids.data<int64_t>(), prompt_ids.get_size(), m_tokenizer.get_pad_token_id());
        std::copy(tokenized_history.begin(), tokenized_history.end(), prompt_ids.data<int64_t>());

        // Update perf metrics with num_input_tokens
        perf_metrics.num_input_tokens = prompt_ids.get_size();

        SequenceGroup::Ptr sequence_group = std::make_shared<SequenceGroup>(request_id, prompt_ids, generation_config);
        requests.push_back(std::move(sequence_group));

        std::shared_ptr<StreamerBase> streamer_ptr = utils::create_streamer(streamer, m_tokenizer);

        OPENVINO_ASSERT(streamer_ptr == nullptr || generation_config.num_return_sequences == 1 &&
            (generation_config.is_greedy_decoding() || generation_config.is_multinomial()),
            "Currently streaming is possible only with batch size=1 and only for greedy or multinomial decoding");

        ov::Tensor new_atten_mask = ov::Tensor{ov::element::i64, { 1, history_size + inputs_embeds_size }};
        std::fill_n(new_atten_mask.data<int64_t>(), new_atten_mask.get_size(), 1);

        if (speech_request) {
            // Only a raw prompt can end with a mode marker: a chat template always ends with the assistant header.
            const bool raw_prompt = !m_is_chat_conversation && !generation_config.apply_chat_template;
            const int64_t last_prompt_token = raw_prompt && !tokenized_history.empty() ? tokenized_history.back() : -1;
            return decode_with_speech(inputs_embeds,
                                      new_atten_mask,
                                      last_prompt_token,
                                      generation_config,
                                      streamer_ptr,
                                      *speech_request,
                                      cache_state);
        }

        ov::Tensor position_ids;
        std::optional<int64_t> rope_delta;
        std::tie(position_ids, rope_delta) = m_inputs_embedder->get_position_ids(inputs_embeds_size, history_size);

        const auto& lm_extra_inputs = m_inputs_embedder->get_lm_extra_inputs();

        auto per_layer_callback = m_inputs_embedder->get_per_layer_embeddings_callback();
        auto ngram_embeddings_callback = m_inputs_embedder->get_ngram_embeddings_callback();

        if (m_sampler.get_seed() != generation_config.rng_seed) {
            m_sampler.set_seed(generation_config.rng_seed);
        }

        size_t max_kv_cache_size = std::numeric_limits<size_t>::max();
        if (m_is_npu) {
            max_kv_cache_size = ov::genai::utils::get_npu_kv_cache_capacity(m_language.get_compiled_model());
        }
        return ov::genai::get_lm_encoded_results(
            m_language,
            inputs_embeds,
            new_atten_mask,
            streamer_ptr,
            m_sampler,
            std::move(requests),
            m_has_position_ids ? std::optional<ov::Tensor>{position_ids} : std::nullopt,
            cache_state,
            m_embedding,
            rope_delta,
            max_kv_cache_size,
            use_intermediate_remote_tensor,
            lm_extra_inputs,
            std::move(per_layer_callback),
            std::move(ngram_embeddings_callback)
        );
    }

    void check_speech_in_stream(const OmniTalkerSpeechConfig& speech_config) const override {
        if (m_vlm_config.model_type != VLMModelType::LFM3_OMNI || m_is_npu) {
            VLMBackend::check_speech_in_stream(speech_config);
        }
        OPENVINO_ASSERT(
            m_speech_engine,
            "LFM3-Omni speech output needs openvino_depth_decoder_model, openvino_audio_out_embeddings_model "
            "and openvino_audio_decoder_model");
        LFM3SpeechRequest::validate(speech_config);
    }

    utils::GenerationFinishInfo decode_with_speech(const ov::Tensor& inputs_embeds,
                                                   const ov::Tensor& attention_mask,
                                                   int64_t last_prompt_token,
                                                   const GenerationConfig& generation_config,
                                                   const std::shared_ptr<StreamerBase>& streamer,
                                                   const SpeechRequest& speech_request,
                                                   utils::CacheState& cache_state) {
        const LFM3SpeechRequest request(speech_request.config, generation_config);
        const LFM3SpeechResult speech = m_speech_engine->generate(inputs_embeds,
                                                                  attention_mask,
                                                                  last_prompt_token,
                                                                  request,
                                                                  streamer,
                                                                  speech_request.streamer);
        // The language model has consumed every slot but the last sampled one.
        if (speech.slot_tokens.size() > 1) {
            ov::Tensor consumed(ov::element::i64, {1, speech.slot_tokens.size() - 1});
            std::copy_n(speech.slot_tokens.begin(), consumed.get_size(), consumed.data<int64_t>());
            cache_state.add_inputs(consumed);
        }
        utils::GenerationFinishInfo finish_info;
        finish_info.results.tokens = {speech.text_tokens};
        finish_info.results.scores = {speech.text_log_prob};
        finish_info.results.finish_reasons = {speech.finish_reason};
        finish_info.results.perf_metrics.raw_metrics = speech.raw_perf_metrics;
        finish_info.streaming_finish_status = speech.status;
        finish_info.speech_waveform = speech.waveform;
        return finish_info;
    }
};

bool requires_sdpa(const std::filesystem::path& models_dir) {
    // Force models to use SDPA backend by default until PA is supported. An explicit PA request still gets PA.
    // LFM3-Omni speech output is decoded in the stateful language model loop, which only SDPA provides.
    const auto vlm_config = utils::from_config_json_if_exists<VLMConfig>(models_dir, "config.json");
    return vlm_config.model_type == VLMModelType::LFM3_OMNI;
}

VLMPipeline::VLMPipeline(
    const std::filesystem::path& models_dir,
    const std::string& device,
    const ov::AnyMap& user_properties
) {
    auto start_time = std::chrono::steady_clock::now();

    auto [properties, attention_backend] = utils::extract_attention_backend(user_properties);
    if (is_gguf_model(models_dir)) {
#ifdef ENABLE_GGUF
        OPENVINO_ASSERT(device.find("NPU") == std::string::npos,
                        "GGUF VLMPipeline is currently supported on CPU and GPU devices only");
        const auto models = read_gguf_multimodal(models_dir, properties);
        m_pimpl = VLMPipelineImpl::create_vlm_backend(*models.source,
                                                      models.tokenizer,
                                                      models.generation_config(),
                                                      device,
                                                      properties,
                                                      user_properties,
                                                      attention_backend);
        utils::log_attention_backend(m_pimpl->get_attention_backend());
        m_pimpl->set_load_time(
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start_time)
                .count());
        return;
#else
        OPENVINO_THROW("GGUF support is disabled; rebuild GenAI with ENABLE_GGUF=ON");
#endif
    }
    utils::clear_false_prompt_lookup_from_config(properties);
    utils::validate_vlm_model_properties(properties);
    utils::dflash::reject_dflash_draft_on_npu(utils::is_npu_requested(device, properties), properties);
    if (device == "NPU") {
        auto it = properties.find("scheduler_config");
        OPENVINO_ASSERT(it == properties.end(), "scheduler_config should be removed for VLMPipeline initialization");
        m_pimpl = std::make_shared<VLMPipelineImpl>(models_dir, device, properties);
    } else {
        utils::extract_extensions_to_core(properties);
        auto language_model_path = models_dir / "openvino_language_model.xml";
        auto language_model = utils::singleton_core().read_model(
            language_model_path, {}, utils::get_model_properties(properties, "language_model"));
        const auto default_scheduler =
            get_vlm_scheduler_config(user_properties, utils::has_input(language_model, "token_type_ids"));

        // If CB is invoked explicitly, create CB adapter as is and re-throw in case if internal issues
        if (utils::explicitly_requires_paged_attention(user_properties)) {
            auto [plugin_properties, scheduler_config] = utils::extract_scheduler_config(properties, default_scheduler);
            m_pimpl = std::make_shared<VLMContinuousBatchingAdapter>(language_model,
                                                                     models_dir,
                                                                     scheduler_config,
                                                                     device,
                                                                     plugin_properties);
        } else if (attention_backend == PA_BACKEND && !requires_sdpa(models_dir)) {
            // try to call CB adapter one more time, but with safe guard to silent exception
            try {
                auto [plugin_properties, scheduler_config] =
                    utils::extract_scheduler_config(properties, default_scheduler);
                // We need CB only for x86 and arm64. Other architectures can create a PA model but cannot run it.
#if defined(OPENVINO_ARCH_X86_64) || defined(OPENVINO_ARCH_ARM64)
                m_pimpl = std::make_shared<VLMContinuousBatchingAdapter>(language_model,
                                                                         models_dir,
                                                                         scheduler_config,
                                                                         device,
                                                                         plugin_properties);
#endif
            } catch (const ov::Exception& exception) {
                utils::log_paged_attention_fallback(exception);
                language_model = utils::singleton_core().read_model(language_model_path, {}, properties);
            }
        }

        if (m_pimpl == nullptr) {
            m_pimpl = std::make_shared<VLMPipelineImpl>(language_model, models_dir, device, properties);
        }
    }

    utils::log_attention_backend(m_pimpl->get_attention_backend());
    auto stop_time = std::chrono::steady_clock::now();
    m_pimpl->set_load_time(std::chrono::duration_cast<std::chrono::milliseconds>(stop_time - start_time).count());
}

VLMPipeline::VLMPipeline(
    const ModelsMap& models_map,
    const Tokenizer& tokenizer,
    const std::filesystem::path& config_dir_path,
    const std::string& device,
    const ov::AnyMap& user_properties,
    const GenerationConfig& generation_config
) {
    auto start_time = std::chrono::steady_clock::now();

    auto [properties, attention_backend] = utils::extract_attention_backend(user_properties);
    utils::clear_false_prompt_lookup_from_config(properties);
    utils::validate_vlm_model_properties(properties);
    utils::dflash::reject_dflash_draft_on_npu(utils::is_npu_requested(device, properties), properties);
    if (device == "NPU") {
        auto it = properties.find("scheduler_config");
        OPENVINO_ASSERT(it == properties.end(), "scheduler_config should be removed for VLMPipeline initialization");
        m_pimpl = std::make_shared<VLMPipelineImpl>(models_map, tokenizer, config_dir_path, device, properties, generation_config);
    } else {
        utils::extract_extensions_to_core(properties);
        const auto& [model_str, weights] = utils::get_model_weights_pair(models_map, "language");
        auto language_model = utils::singleton_core().read_model(model_str, weights);
        const auto default_scheduler =
            get_vlm_scheduler_config(user_properties, utils::has_input(language_model, "token_type_ids"));

        // If CB is invoked explicitly, create CB adapter as is and re-throw in case if internal issues
        if (utils::explicitly_requires_paged_attention(user_properties)) {
            auto [plugin_properties, scheduler_config] = utils::extract_scheduler_config(properties, default_scheduler);
            m_pimpl = std::make_shared<VLMContinuousBatchingAdapter>(language_model,
                                                                     models_map,
                                                                     tokenizer,
                                                                     config_dir_path,
                                                                     scheduler_config,
                                                                     device,
                                                                     plugin_properties,
                                                                     generation_config);
        } else if (attention_backend == PA_BACKEND && !requires_sdpa(config_dir_path)) {
            // try to call CB adapter one more time, but with safe guard to silent exception
            try {
                auto [plugin_properties, scheduler_config] =
                    utils::extract_scheduler_config(properties, default_scheduler);
                // We need CB only for x86 and arm64. Other architectures can create a PA model but cannot run it.
#if defined(OPENVINO_ARCH_X86_64) || defined(OPENVINO_ARCH_ARM64)
                m_pimpl = std::make_shared<VLMContinuousBatchingAdapter>(language_model,
                                                                         models_map,
                                                                         tokenizer,
                                                                         config_dir_path,
                                                                         scheduler_config,
                                                                         device,
                                                                         plugin_properties,
                                                                         generation_config);
#endif
            } catch (const ov::Exception& exception) {
                utils::log_paged_attention_fallback(exception);
                language_model = utils::singleton_core().read_model(model_str, weights);
            }
        }

        if (m_pimpl == nullptr) {
            m_pimpl = std::make_shared<VLMPipelineImpl>(language_model, models_map, tokenizer, config_dir_path, device, properties, generation_config);
        }

    }

    utils::log_attention_backend(m_pimpl->get_attention_backend());
    auto stop_time = std::chrono::steady_clock::now();
    m_pimpl->set_load_time(std::chrono::duration_cast<std::chrono::milliseconds>(stop_time - start_time).count());
}

VLMPipeline::~VLMPipeline() = default;

VLMDecodedResults VLMPipeline::generate(
    const std::string& prompt,
    const std::vector<ov::Tensor>& images,
    const std::vector<ov::Tensor>& videos,
    const GenerationConfig& generation_config,
    const StreamerVariant& streamer
) {
    return m_pimpl->generate(prompt, images, videos, generation_config, streamer);
}

VLMDecodedResults VLMPipeline::generate(
    const std::string& prompt,
    const std::vector<ov::Tensor>& images,
    const GenerationConfig& generation_config,
    const StreamerVariant& streamer
) {
    return m_pimpl->generate(prompt, images, generation_config, streamer);
}

VLMDecodedResults VLMPipeline::generate(
    const std::string& prompt,
    const ov::Tensor& image,
    const GenerationConfig& generation_config,
    const StreamerVariant& streamer
) {
    return m_pimpl->generate(prompt, std::vector<ov::Tensor>{image}, generation_config, streamer);
}

VLMDecodedResults VLMPipeline::generate(
    const std::string& prompt,
    const std::vector<ov::Tensor>& images,
    const std::vector<ov::Tensor>& videos,
    const std::vector<ov::Tensor>& audios,
    const std::vector<VideoMetadata>& videos_metadata,
    const GenerationConfig& generation_config,
    const StreamerVariant& streamer
) {
    return m_pimpl->generate(prompt, images, videos, audios, videos_metadata, generation_config, streamer);
}

VLMDecodedResults VLMPipeline::generate(
    const std::string& prompt,
    const std::vector<ov::Tensor>& images,
    const std::vector<ov::Tensor>& videos,
    const std::vector<ov::Tensor>& audios,
    const std::vector<VideoMetadata>& videos_metadata,
    const GenerationConfig& generation_config,
    const StreamerVariant& streamer,
    const std::shared_ptr<OmniStreamerBase>& omni_streamer
) {
    return m_pimpl->generate(prompt, images, videos, audios, videos_metadata, generation_config, streamer, omni_streamer);
}

VLMDecodedResults VLMPipeline::generate(
    const std::string& prompt,
    const ov::AnyMap& config_map
) {
    return m_pimpl->generate(prompt, config_map);
}

VLMDecodedResults VLMPipeline::generate(
    const ChatHistory& history,
    const std::vector<ov::Tensor>& images,
    const std::vector<ov::Tensor>& videos,
    const GenerationConfig& generation_config,
    const StreamerVariant& streamer
) {
    return m_pimpl->generate(history, images, videos, generation_config, streamer);
}

VLMDecodedResults VLMPipeline::generate(
    const ChatHistory& history,
    const std::vector<ov::Tensor>& images,
    const GenerationConfig& generation_config,
    const StreamerVariant& streamer
) {
    return m_pimpl->generate(history, images, generation_config, streamer);
}

VLMDecodedResults VLMPipeline::generate(
    const ChatHistory& history,
    const ov::Tensor& image,
    const GenerationConfig& generation_config,
    const StreamerVariant& streamer
) {
    return m_pimpl->generate(history, std::vector<ov::Tensor>{image}, generation_config, streamer);
}

VLMDecodedResults VLMPipeline::generate(
    const ChatHistory& history,
    const std::vector<ov::Tensor>& images,
    const std::vector<ov::Tensor>& videos,
    const std::vector<ov::Tensor>& audios,
    const std::vector<VideoMetadata>& videos_metadata,
    const GenerationConfig& generation_config,
    const StreamerVariant& streamer
) {
    return m_pimpl->generate(history, images, videos, audios, videos_metadata, generation_config, streamer);
}

VLMDecodedResults VLMPipeline::generate(
    const ChatHistory& history,
    const std::vector<ov::Tensor>& images,
    const std::vector<ov::Tensor>& videos,
    const std::vector<ov::Tensor>& audios,
    const std::vector<VideoMetadata>& videos_metadata,
    const GenerationConfig& generation_config,
    const StreamerVariant& streamer,
    const std::shared_ptr<OmniStreamerBase>& omni_streamer
) {
    return m_pimpl->generate(history, images, videos, audios, videos_metadata, generation_config, streamer, omni_streamer);
}

VLMDecodedResults VLMPipeline::generate(
    const ChatHistory& history,
    const ov::AnyMap& config_map
) {
    return m_pimpl->generate(history, config_map);
}

void VLMPipeline::start_chat(const std::string& system_message) {
    m_pimpl->finish_chat();
    m_pimpl->start_chat(system_message);
}

void VLMPipeline::finish_chat() {
    m_pimpl->finish_chat();
}

void VLMPipeline::set_chat_template(const std::string& new_template) {
    m_pimpl->set_chat_template(new_template);
}

Tokenizer VLMPipeline::get_tokenizer() const {
    return m_pimpl->get_tokenizer();
}

GenerationConfig VLMPipeline::get_generation_config() const {
    return m_pimpl->get_generation_config();
}

void VLMPipeline::set_generation_config(const GenerationConfig& new_config) {
    m_pimpl->set_generation_config(new_config);
}

bool VLMPipeline::supports_hidden_states_collection() const {
    return m_pimpl->supports_hidden_states_collection();
}

bool VLMPipeline::is_audio_output_enabled() const {
    return m_pimpl->is_audio_output_enabled();
}

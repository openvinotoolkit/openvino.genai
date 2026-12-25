// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "vlm_config.hpp"

#include <fstream>

#include "json_utils.hpp"

namespace ov::genai {

namespace {

VLMModelType to_vlm_model_type(const std::string& value) {
    static const std::unordered_map<std::string, VLMModelType> model_types_map = {
        {"minicpmv", VLMModelType::MINICPM},
        {"minicpmo", VLMModelType::MINICPM},
        {"minicpmv4_6", VLMModelType::MINICPMV4_6},
        {"minicpm_ocr", VLMModelType::MINICPM_OCR},
        {"llava", VLMModelType::LLAVA},
        {"llava-qwen2", VLMModelType::NANOLLAVA},
        {"llava_next", VLMModelType::LLAVA_NEXT},
        {"llava_next_video", VLMModelType::LLAVA_NEXT_VIDEO},
        {"internvl_chat", VLMModelType::INTERNVL_CHAT},
        {"phi3_v", VLMModelType::PHI3_V},
        {"phi4mm", VLMModelType::PHI4MM},
        {"qwen2_vl", VLMModelType::QWEN2_VL},
        {"qwen2_5_vl", VLMModelType::QWEN2_5_VL},
        {"qwen3_vl", VLMModelType::QWEN3_VL},
        {"qwen3_5", VLMModelType::QWEN3_5},
        {"qwen3_5_moe", VLMModelType::QWEN3_5_MOE},
        {"qwen4", VLMModelType::QWEN4},
        {"qwen4_exp", VLMModelType::QWEN4_EXP},
        {"qwen4_moe", VLMModelType::QWEN4_MOE},
        {"gemma3", VLMModelType::GEMMA3},
        {"gemma3n", VLMModelType::GEMMA3N},
        {"gemma4", VLMModelType::GEMMA4},
        {"gemma4_unified", VLMModelType::GEMMA4_UNIFIED},
        {"videochat_flash_qwen", VLMModelType::VIDEOCHAT_FLASH_QWEN},
        {"qwen3_omni", VLMModelType::QWEN3_OMNI},
        {"qwen3_omni_moe", VLMModelType::QWEN3_OMNI},
        {"qwen3_asr", VLMModelType::QWEN3_ASR},
        {"deepseek_ocr2", VLMModelType::DEEPSEEK_OCR2},
        {"muse_glimmer", VLMModelType::MUSE_GLIMMER},
        {"minicpmv4_7", VLMModelType::MINICPMV4_7},
        {"mistral3", VLMModelType::MISTRAL3},
        {"lfm3_vl", VLMModelType::LFM3_VL},
        {"lfm3_omni", VLMModelType::LFM3_OMNI},
        {"molmo2", VLMModelType::MOLMO2},
        {"bagel", VLMModelType::BAGEL},
    };

    auto it = model_types_map.find(value);
    if (it != model_types_map.end()) {
        return it->second;
    }
    OPENVINO_THROW("Unsupported '", value, "' VLM model type");
}

void assert_size(size_t size, VLMModelType model_type) {
    if (model_type == VLMModelType::PHI3_V) {
        OPENVINO_ASSERT(size == 4096, "Expected size 4096 for PHI3_V model type");
    }
}

}  // namespace

VLMConfig::VLMConfig(const std::filesystem::path& json_path) {
    std::ifstream stream(json_path);
    OPENVINO_ASSERT(stream.is_open(), "Failed to open '", json_path, "' with processor config");
    nlohmann::json parsed = nlohmann::json::parse(stream);
    using ov::genai::utils::read_json_param;
    model_type = to_vlm_model_type(parsed.at("model_type"));
    read_json_param(parsed, "hidden_size", hidden_size);
    read_json_param(parsed, "scale_emb", scale_emb);
    read_json_param(parsed, "query_num", query_num);
    read_json_param(parsed, "use_image_id", use_image_id);

    read_json_param(parsed, "image_newline", image_newline);
    read_json_param(parsed, "vision_config.patch_size", vision_config_patch_size);

    // phi3_v and phi4mm
    if (parsed.contains("sub_GN") && parsed.at("sub_GN").is_array()) {
        sub_GN = parsed.at("sub_GN").get<std::vector<std::vector<std::vector<std::vector<float>>>>>().at(0).at(0).at(0);
    }
    assert_size(sub_GN.size(), model_type);
    if (parsed.contains("glb_GN") && parsed.at("glb_GN").is_array()) {
        glb_GN = parsed.at("glb_GN").get<std::vector<std::vector<std::vector<float>>>>().at(0).at(0);
    }
    assert_size(glb_GN.size(), model_type);

    // Qwen2.5VL
    read_json_param(parsed, "vision_config.window_size", vision_config_window_size);
    read_json_param(parsed, "vision_config.tokens_per_second", vision_config_tokens_per_second);

    // Qwen3-VL
    read_json_param(parsed, "vision_config.num_position_embeddings", vision_config_num_position_embeddings);
    read_json_param(parsed, "vision_config.deepstack_visual_indexes", vision_config_deepstack_visual_indexes);

    // qwen4
    if (
        model_type == VLMModelType::QWEN4 ||
        model_type == VLMModelType::QWEN4_EXP ||
        model_type == VLMModelType::QWEN4_MOE
    ) {
        read_json_param(parsed, "text_config.eos_token_id", text_config_eos_token_id);
    }

    // gemma4
    read_json_param(parsed, "text_config.hidden_size_per_layer_input", hidden_size_per_layer_input);
    read_json_param(parsed, "audio_token_id", audio_token_id);

    // molmo2 (allenai/MolmoWeb-4B): image special token ids are stored at the top level of config.json
    if (model_type == VLMModelType::MOLMO2) {
        read_json_param(parsed, "text_config.hidden_size", hidden_size);
        // The ViT patch size; InputsEmbedderMolmo2::encode_images passes it to the image preprocessing.
        read_json_param(parsed, "vit_config.image_patch_size", vision_config_patch_size);
        read_json_param(parsed, "image_patch_id", molmo2_image_patch_id);
        read_json_param(parsed, "image_col_id", molmo2_image_col_id);
        read_json_param(parsed, "image_start_token_id", molmo2_image_start_token_id);
        read_json_param(parsed, "image_end_token_id", molmo2_image_end_token_id);
        read_json_param(parsed, "low_res_image_start_token_id", molmo2_low_res_image_start_token_id);
        read_json_param(parsed, "image_low_res_id", molmo2_image_low_res_id);
        read_json_param(parsed, "frame_start_token_id", molmo2_frame_start_token_id);
        read_json_param(parsed, "frame_end_token_id", molmo2_frame_end_token_id);
    }

    // BAGEL: image token ids at the top level, ViT grid in vision_config
    if (model_type == VLMModelType::BAGEL) {
        read_json_param(parsed, "text_config.hidden_size", hidden_size);
        read_json_param(parsed, "start_of_image_token_id", bagel_start_of_image_token_id);
        read_json_param(parsed, "end_of_image_token_id", bagel_end_of_image_token_id);
        read_json_param(parsed, "image_token_id", bagel_image_token_id);
        read_json_param(parsed, "vision_config.patch_size", bagel_vit_patch_size);
        read_json_param(parsed, "vision_config.max_num_patches_per_side", bagel_max_num_patches_per_side);
        OPENVINO_ASSERT(bagel_vit_patch_size > 0, "BAGEL: vision_config.patch_size must be positive");
        OPENVINO_ASSERT(bagel_max_num_patches_per_side > 0,
                        "BAGEL: vision_config.max_num_patches_per_side must be positive");
    }

    // For gemma3 `text_config.use_bidirectional_attention` can be absent or boolean
    if (parsed.contains("text_config") && parsed.at("text_config").contains("use_bidirectional_attention") &&
        parsed.at("text_config").at("use_bidirectional_attention").is_string()) {
        read_json_param(parsed, "text_config.use_bidirectional_attention", use_bidirectional_attention);
    }

    // DeepSeek-OCR-2
    read_json_param(parsed, "view_separator", view_separator);
    read_json_param(parsed, "image_token_id", image_token_id);
    read_json_param(parsed, "video_token_id", video_token_id);

    // InternVL (internvl_chat): tiles are resized to vision_config.image_size, as in the remote-code
    // preprocessing. preprocessor_config.json may not carry it (e.g. GotOcr2 format with size.height/width).
    if (model_type == VLMModelType::INTERNVL_CHAT) {
        read_json_param(parsed, "vision_config.image_size", vision_config_image_size);
    }

    // MiniCPM-V 4.6 / OCR / 4.7
    if (model_type == VLMModelType::MINICPMV4_6 || model_type == VLMModelType::MINICPM_OCR ||
        model_type == VLMModelType::MINICPMV4_7) {
        read_json_param(parsed, "vision_config.image_size", vision_config_image_size);
        std::vector<size_t> window_kernel_size_vec;
        read_json_param(parsed, "vision_config.window_kernel_size", window_kernel_size_vec);
        if (!window_kernel_size_vec.empty()) {
            vision_config_window_kernel_size = window_kernel_size_vec.front();
        }
        std::vector<size_t> merge_kernel_size_vec;
        read_json_param(parsed, "merge_kernel_size", merge_kernel_size_vec);
        if (!merge_kernel_size_vec.empty()) {
            merge_kernel_size = merge_kernel_size_vec.front();
        }
    }

    // Qwen3-Omni: vision/audio configs are nested under thinker_config
    if (model_type == VLMModelType::QWEN3_OMNI || model_type == VLMModelType::QWEN3_ASR) {
        read_json_param(parsed, "thinker_config.text_config.hidden_size", hidden_size);
        read_json_param(parsed, "thinker_config.audio_config.num_mel_bins", audio_config_num_mel_bins);
        read_json_param(parsed, "thinker_config.audio_config.n_window", audio_config_n_window);
        read_json_param(parsed, "thinker_config.audio_config.n_window_infer", audio_config_n_window_infer);
        read_json_param(parsed, "thinker_config.audio_token_id", audio_token_id);
    }

    // Qwen3-Omni: vision/audio configs are nested under thinker_config
    if (model_type == VLMModelType::QWEN3_OMNI) {
        read_json_param(parsed, "thinker_config.vision_config.num_position_embeddings", vision_config_num_position_embeddings);
        read_json_param(parsed, "thinker_config.vision_config.deepstack_visual_indexes", vision_config_deepstack_visual_indexes);
        read_json_param(parsed, "enable_audio_output", enable_audio_output);
        read_json_param(parsed, "tts_bos_token_id", tts_bos_token_id);
        read_json_param(parsed, "tts_eos_token_id", tts_eos_token_id);
        read_json_param(parsed, "tts_pad_token_id", tts_pad_token_id);
        read_json_param(parsed, "im_start_token_id", im_start_token_id);
        read_json_param(parsed, "system_token_id", system_token_id);
        read_json_param(parsed, "user_token_id", user_token_id);
        read_json_param(parsed, "assistant_token_id", assistant_token_id);
        read_json_param(parsed, "thinker_config.image_token_id", image_token_id);
        read_json_param(parsed, "thinker_config.video_token_id", video_token_id);
        read_json_param(parsed, "talker_config.num_code_groups", talker_num_code_groups);
        read_json_param(parsed, "code2wav_config.upsample_rates", code2wav_config_upsample_rates);
        read_json_param(parsed, "code2wav_config.upsampling_ratios", code2wav_config_upsampling_ratios);
        read_json_param(parsed, "talker_config.codec_bos_id", talker_codec_bos_id);
        read_json_param(parsed, "talker_config.codec_eos_token_id", talker_codec_eos_token_id);
        read_json_param(parsed, "talker_config.codec_pad_id", talker_codec_pad_id);
        read_json_param(parsed, "talker_config.codec_nothink_id", talker_codec_nothink_id);
        read_json_param(parsed, "talker_config.codec_think_bos_id", talker_codec_think_bos_id);
        read_json_param(parsed, "talker_config.codec_think_eos_id", talker_codec_think_eos_id);
        if (parsed.contains("talker_config") && parsed["talker_config"].contains("speaker_id")) {
            for (auto& [key, val] : parsed["talker_config"]["speaker_id"].items()) {
                speaker_ids[key] = val.get<int64_t>();
            }
        }
    }
}

}  // namespace ov::genai

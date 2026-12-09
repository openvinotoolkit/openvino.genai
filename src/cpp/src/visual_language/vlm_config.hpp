// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>
#include <map>

#include <openvino/runtime/properties.hpp>

#include "openvino/genai/visibility.hpp"

namespace ov::genai {

enum class VLMModelType {
    MINICPM,
    MINICPMV4_6,
    MINICPM_OCR,
    LLAVA,
    NANOLLAVA,
    LLAVA_NEXT,
    LLAVA_NEXT_VIDEO,
    INTERNVL_CHAT,
    PHI3_V,
    PHI4MM,
    QWEN2_VL,
    QWEN2_5_VL,
    QWEN3_VL,
    QWEN3_5,
    QWEN3_5_MOE,
    QWEN4_EXP,
    GEMMA3,
    GEMMA3N,
    GEMMA4,
    GEMMA4_UNIFIED,
    VIDEOCHAT_FLASH_QWEN,
    QWEN3_OMNI,
    QWEN3_ASR,
    DEEPSEEK_OCR2,
    MUSE_GLIMMER,
    MINICPMV4_7,
    MISTRAL3,
    LFM3_VL,
    LFM3_OMNI,
    MOLMO2,
    BAGEL,
};

/// @brief A Configuration class passed to VLMPipeline and used to
/// change VLMPipeline's behavior. Corresponds to config.json.
class VLMConfig {
public:
    /// @brief A enum denoting model type.
    VLMModelType model_type;
    /// @brief A size of a single embedding returned by a resampler.
    /// Used to initialize positional embeddings for resampler input.
    size_t hidden_size = 3584;
    /// @brief Multiply embeddings by this value.
    float scale_emb = 1.0f;
    /// @brief A number of embedding vectors representing an image
    /// slice.
    size_t query_num = 64;
    /// @brief A string token denoting start of image embeddings for an
    /// LLM.
    std::string im_start = "<image>";
    /// @brief A string token denoting end of image embeddings for an
    /// LLM.
    std::string im_end = "</image>";
    /// @brief A string token denoting start of image slices row
    /// embeddings for an LLM.
    std::string slice_start = "<slice>";
    /// @brief A string token denoting end of image slices row
    /// embeddings for LLM.
    std::string slice_end = "</slice>";
    /// @brief Start each image (not a slice) with
    /// <image_id>i</image_id>. i is a number.
    bool use_image_id = true;
    /// @brief A string token denoting start of image number region.
    std::string im_id_start = "<image_id>";
    /// @brief A string token denoting end of image number region.
    std::string im_id_end = "</image_id>";
    /// @brief A placeholder for image embeddings in text.
    std::string unk = "<unk>";

    // llava_next specific config params
    std::vector<float> image_newline;
    size_t vision_config_patch_size = 14;

    /// @brief A string token denoting start of image embeddings for InternVL2 model.
    std::string image_start_token = "<img>";
    /// @brief A placeholder for image embeddings in text for InternVL2 model.
    std::string image_context_token = "<IMG_CONTEXT>";
    /// @brief A string token denoting end of image embeddings for InternVL2 model.
    std::string image_end_token = "</img>";
    /// @brief phi3_v and phi4mm new line token embedding to separate images.
    std::vector<float> sub_GN = std::vector(4096, 0.0f);
    std::vector<float> glb_GN = std::vector(4096, 0.0f);

    /// @brief A string token denoting start of vision embeddings for Qwen2VL model.
    std::string vision_start_token = "<|vision_start|>";
    /// @brief A placeholder for image embeddings in text for Qwen2VL model.
    std::string image_pad_token = "<|image_pad|>";
    std::string video_pad_token = "<|video_pad|>";
    /// @brief A string token denoting end of vision embeddings for Qwen2VL model.
    std::string vision_end_token = "<|vision_end|>";

    /// @brief A size of a window for Qwen2.5VL model, used in window attention.
    size_t vision_config_window_size = 112;

    /// @brief A token id per second for Qwen2.5VL model, used in calc position_ids.
    size_t vision_config_tokens_per_second = 2;

    /// @brief A string token denoting start of vision embeddings for gemma3-4b-it model.
    std::string start_of_image = "<start_of_image>";
    /// @brief A placeholder for image embeddings in text for gemma3-4b-it model.
    std::string image_soft_token = "<image_soft_token>";
    /// @brief A string token denoting end of vision embeddings for gemma3-4b-it model.
    std::string end_of_image = "<end_of_image>";

    /// @brief A string token denoting start of image embeddings for Gemma4 model.
    std::string boi_token = "<|image>";
    /// @brief A placeholder for image embeddings in text for Gemma4 model.
    std::string image_token = "<|image|>";
    /// @brief A placeholder for video embeddings in text for Gemma4 model.
    std::string video_token = "<|video|>";
    /// @brief A string token denoting end of image embeddings for Gemma4 model.
    std::string eoi_token = "<image|>";
    /// @brief A string token denoting start of audio embeddings for Gemma4 model.
    std::string boa_token = "<|audio>";
    /// @brief A placeholder for audio embeddings in text for Gemma4 model.
    std::string audio_token = "<|audio|>";
    /// @brief A string token denoting end of audio embeddings for Gemma4 model.
    std::string eoa_token = "<audio|>";

    /// @brief Hidden size of Gemma4 per-layer embedding input used during inference.
    size_t hidden_size_per_layer_input = 0;

    /// @brief Learnable separator appended after DeepSeek-OCR-2 image features.
    std::vector<float> view_separator;

    /// @brief Selects bidirectional attention scope for Gemma4 (e.g. "vision" enables
    /// bidirectional masking for image tokens which requires `token_type_ids` as an LM input).
    std::string use_bidirectional_attention;

    /// @brief A string token denoting start of video embeddings
    std::string video_start = "<video>";

    // MiniCPM-V 4.7 and InternVL specific config
    /// @brief Vision encoder input image size: used for num_patches_per_side calculation in vision embeddings
    /// (MiniCPM-V) and as the image tile size (InternVL).
    size_t vision_config_image_size = 980;
    /// @brief Window kernel size for ViT window attention merge.
    size_t vision_config_window_kernel_size = 2;
    /// @brief Merge kernel size for downsample MLP merge.
    size_t merge_kernel_size = 2;

    // Qwen3-VL specific config
    /// @brief Number of position embeddings in vision encoder for Qwen3-VL model.
    size_t vision_config_num_position_embeddings = 2304;
    /// @brief DeepStack visual indexes for Qwen3-VL model.
    std::vector<size_t> vision_config_deepstack_visual_indexes;

    // qwen4_exp specific config
    /// @brief EOS token ID for qwen4_exp model.
    int64_t text_config_eos_token_id = -1;

    // Qwen3-Omni specific config
    /// @brief Whether audio output (speech) is enabled.
    bool enable_audio_output = false;
    /// @brief Audio encoder: number of mel spectrogram bins.
    size_t audio_config_num_mel_bins = 128;
    /// @brief Audio encoder: window size for training.
    size_t audio_config_n_window = 50;
    /// @brief Audio encoder: window size for inference.
    size_t audio_config_n_window_infer = 200;
    /// @brief Talker: number of codec quantizer groups.
    size_t talker_num_code_groups = 16;
    /// @brief Code2Wav: upsampling factors. Their product is the number of waveform samples per codec frame.
    std::vector<size_t> code2wav_config_upsample_rates = {8, 5, 4, 3};
    std::vector<size_t> code2wav_config_upsampling_ratios = {2, 2};
    // Codec special token IDs (model-specific; -1 until loaded from talker_config in config.json)
    int64_t talker_codec_bos_id = -1;
    int64_t talker_codec_eos_token_id = -1;
    int64_t talker_codec_pad_id = -1;
    int64_t talker_codec_nothink_id = -1;
    int64_t talker_codec_think_bos_id = -1;
    int64_t talker_codec_think_eos_id = -1;
    // TTS special token IDs (in thinker vocabulary)
    int64_t tts_bos_token_id = -1;
    int64_t tts_eos_token_id = -1;
    int64_t tts_pad_token_id = -1;
    // ChatML role token IDs for talker input construction
    int64_t im_start_token_id = -1;
    int64_t system_token_id = -1;
    int64_t user_token_id = -1;
    int64_t assistant_token_id = -1;
    int64_t audio_token_id = -1;
    int64_t image_token_id = -1;
    int64_t video_token_id = -1;
    // Speaker name-to-codec-token mapping
    std::map<std::string, int64_t> speaker_ids;

    // ---- Molmo2 (allenai/MolmoWeb-4B) specific config ----
    /// @brief Image special token strings inserted into the prompt during normalization.
    /// The image processor expands the "<|image|>" placeholder into a run of these tokens
    /// (low-resolution section followed by high-resolution section).
    std::string molmo2_im_start = "<im_start>";
    std::string molmo2_im_end = "<im_end>";
    std::string molmo2_im_patch = "<im_patch>";
    std::string molmo2_im_col = "<im_col>";
    std::string molmo2_low_res_im_start = "<low_res_im_start>";
    /// @brief Image special token ids (read from config.json). Vision embeddings are added at
    /// `molmo2_image_patch_id` positions; all image special token ids receive token_type_ids == 1.
    int64_t molmo2_image_patch_id = 151938;      // <im_patch> (== image_high_res_id)
    int64_t molmo2_image_col_id = 151939;        // <im_col>
    int64_t molmo2_image_start_token_id = 151936;// <im_start>
    int64_t molmo2_image_end_token_id = 151937;  // <im_end>
    int64_t molmo2_low_res_image_start_token_id = 151940;// <low_res_im_start>
    int64_t molmo2_image_low_res_id = 151942;    // <im_low>
    int64_t molmo2_frame_start_token_id = 151943;// <frame_start>
    int64_t molmo2_frame_end_token_id = 151944;  // <frame_end>

    /// @brief BAGEL image special token ids and ViT patch grid
    int64_t bagel_start_of_image_token_id = 151652;
    int64_t bagel_end_of_image_token_id = 151653;
    int64_t bagel_image_token_id = 151655;
    size_t bagel_vit_patch_size = 14;
    size_t bagel_max_num_patches_per_side = 70;

    /// @brief Default constructor.
    VLMConfig() = default;
    /// @brief Construct VLMConfig from values in json_path.
    /// Keys in the file must match the VLMConfig's members.
    /// @param json_path A path to a file to extract the values from.
    explicit VLMConfig(const std::filesystem::path& config_path);
    /// @brief Default copy constructor.
    /// @param A config to copy from.
    VLMConfig(const VLMConfig&) = default;
};
}  // namespace ov::genai

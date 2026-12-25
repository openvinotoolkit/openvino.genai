// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "visual_language/bagel/classes.hpp"

#include <cmath>
#include <cstring>
#include <fstream>
#include <nlohmann/json.hpp>

#include "continuous_batching/timer.hpp"
#include "openvino/genai/perf_metrics.hpp"
#include "utils.hpp"
#include "visual_language/clip.hpp"
#include "visual_language/vlm_utils.hpp"

namespace ov::genai {
namespace {

// Python round(): half to even
int py_round(double v) {
    return static_cast<int>(std::nearbyint(v));
}

int make_divisible(int value, int stride) {
    return std::max(stride, py_round(static_cast<double>(value) / stride) * stride);
}

std::pair<int, int> apply_scale(int w, int h, double scale, int stride) {
    return {make_divisible(py_round(w * scale), stride), make_divisible(py_round(h * scale), stride)};
}

// BagelImageProcessor.get_resize_output_size: (height, width)
std::pair<int, int> bagel_resize_output_size(int height,
                                             int width,
                                             int max_size,
                                             int min_size,
                                             int stride,
                                             double max_pixels) {
    double scale = std::min(static_cast<double>(max_size) / std::max(width, height), 1.0);
    scale = std::max(scale, static_cast<double>(min_size) / std::min(width, height));
    auto [new_w, new_h] = apply_scale(width, height, scale, stride);
    if (static_cast<double>(new_w) * new_h > max_pixels) {
        std::tie(new_w, new_h) = apply_scale(new_w, new_h, max_pixels / (static_cast<double>(new_w) * new_h), stride);
    }
    if (std::max(new_w, new_h) > max_size) {
        std::tie(new_w, new_h) =
            apply_scale(new_w, new_h, static_cast<double>(max_size) / std::max(new_w, new_h), stride);
    }
    return {new_h, new_w};
}

// [C, H, W] -> [(H / p) * (W / p), p * p * C] in (row, col, py, px, c) order
ov::Tensor bagel_patchify(const float* src, size_t c, size_t h, size_t w, size_t p, size_t grid_h, size_t grid_w) {
    ov::Tensor out(ov::element::f32, {grid_h * grid_w, p * p * c});
    float* o = out.data<float>();
    for (size_t gh = 0; gh < grid_h; ++gh) {
        for (size_t gw = 0; gw < grid_w; ++gw) {
            for (size_t py = 0; py < p; ++py) {
                for (size_t px = 0; px < p; ++px) {
                    for (size_t ch = 0; ch < c; ++ch) {
                        *o++ = src[(ch * h + gh * p + py) * w + gw * p + px];
                    }
                }
            }
        }
    }
    return out;
}

// The BagelImageProcessor defaults, as the image pipelines use, for the entries the export does not set. The file
// is picked like VisionEncoder::resolve_processor_configs() does: processor_config.json with an image_processor entry,
// else preprocessor_config.json.
void apply_bagel_image_processor_defaults(ProcessorConfig& config, const std::filesystem::path& config_dir) {
    const auto read = [&](const char* file) {
        std::ifstream stream(config_dir / file);
        return stream.is_open() ? nlohmann::json::parse(stream, nullptr, false) : nlohmann::json();
    };
    nlohmann::json parsed = read("processor_config.json");
    parsed = parsed.is_object() && parsed.contains("image_processor") ? parsed["image_processor"]
                                                                      : read("preprocessor_config.json");
    const bool is_object = parsed.is_object();
    const nlohmann::json size = is_object ? parsed.value("size", nlohmann::json::object()) : nlohmann::json();
    const auto get = [&](const nlohmann::json& source, const char* name, size_t fallback) {
        return source.is_object() && source.contains(name) && source[name].is_number() ? source[name].get<size_t>()
                                                                                       : fallback;
    };
    config.longest_edge = get(size, "longest_edge", 980);
    config.size_shortest_edge = get(size, "shortest_edge", 224);
    config.patch_size = get(parsed, "patch_size", 14);
    config.max_pixels = get(parsed, "max_pixels", 14 * 14 * 9 * 1024);
    // the generic defaults of ProcessorConfig (mean 0, std 1) would feed [0, 1] pixels instead of [-1, 1]
    if (!(is_object && parsed.contains("image_mean"))) {
        config.image_mean = {0.5f, 0.5f, 0.5f};
    }
    if (!(is_object && parsed.contains("image_std"))) {
        config.image_std = {0.5f, 0.5f, 0.5f};
    }
    for (size_t c = 0; c < 3; ++c) {
        OPENVINO_ASSERT(
            std::isfinite(config.image_mean[c]) && std::isfinite(config.image_std[c]) && config.image_std[c] > 0.0f,
            "BAGEL: image processor image_mean must be finite and image_std finite and positive");
    }
}

}  // namespace

VisionEncoderBagel::VisionEncoderBagel(const VLMModelSource& source,
                                       const std::string& device,
                                       const ov::AnyMap properties)
    : VisionEncoder(source, device, properties) {
    apply_bagel_image_processor_defaults(m_processor_config, source.get_config_dir());
}

EncodedImage VisionEncoderBagel::encode(const ov::Tensor& image, const ov::AnyMap& config_map) {
    CircularBufferQueueElementGuard<ov::InferRequest> infer_request_guard(this->m_ireq_queue_vision_encoder.get());
    ov::InferRequest& encoder = infer_request_guard.get();

    ProcessorConfig config = ProcessorConfig::from_any_map(config_map, m_processor_config);
    const int patch = static_cast<int>(config.patch_size);
    OPENVINO_ASSERT(patch > 0, "BAGEL: the ViT patch size must be positive");
    const double max_pixels = static_cast<double>(config.max_pixels);

    const auto& image_shape = image.get_shape();
    OPENVINO_ASSERT(image.get_element_type() == ov::element::u8 && image_shape.size() == 4 && image_shape[0] == 1 &&
                        image_shape[1] > 0 && image_shape[2] > 0 && image_shape[3] == 3,
                    "BAGEL expects a non-empty u8 RGB image with [1, H, W, 3] layout, got ",
                    image.get_element_type(),
                    " ",
                    image_shape);

    clip_image_u8 src = tensor_to_clip_image_u8(image);
    auto [resized_h, resized_w] = bagel_resize_output_size(src.ny,
                                                           src.nx,
                                                           static_cast<int>(config.longest_edge),
                                                           static_cast<int>(config.size_shortest_edge),
                                                           patch,
                                                           max_pixels);
    {
        const auto limit = config_map.find("max_num_patches_per_side");
        const size_t max_per_side = limit == config_map.end() ? 70 : limit->second.as<size_t>();
        OPENVINO_ASSERT(resized_h > 0 && resized_w > 0 &&
                            static_cast<size_t>(resized_h) / patch <= max_per_side &&
                            static_cast<size_t>(resized_w) / patch <= max_per_side,
                        "BAGEL: resized ViT dimensions ", resized_h, "x", resized_w,
                        " exceed max_num_patches_per_side ", max_per_side,
                        " with patch size ", patch, " or are not positive");
    }
    clip_image_u8 resized;
    bicubic_resize(src, resized, resized_w, resized_h);

    // normalize_and_convert_to_chw works on 0..255 pixels: fold the 1/255 rescale into mean and std
    clip_ctx_double mean_std;
    for (size_t c = 0; c < 3; ++c) {
        mean_std.image_mean[c] = config.image_mean[c] * 255.0;
        mean_std.image_std[c] = config.image_std[c] * 255.0;
    }
    clip_image_f32 normalized = normalize_and_convert_to_chw(resized, mean_std);
    const size_t grid_h = static_cast<size_t>(resized_h) / patch;
    const size_t grid_w = static_cast<size_t>(resized_w) / patch;
    ov::Tensor pixel_values = bagel_patchify(normalized.buf.data(),
                                             3,
                                             static_cast<size_t>(resized_h),
                                             static_cast<size_t>(resized_w),
                                             static_cast<size_t>(patch),
                                             grid_h,
                                             grid_w);

    // passed by InputsEmbedderBagel::encode_images from config.json
    size_t max_per_side = 70;
    if (auto it = config_map.find("max_num_patches_per_side"); it != config_map.end()) {
        max_per_side = it->second.as<size_t>();
    }
    // position ids are row * max_per_side + column, a larger grid would alias the positions of other rows
    OPENVINO_ASSERT(grid_h <= max_per_side && grid_w <= max_per_side,
                    "BAGEL: the ViT grid ",
                    grid_h,
                    "x",
                    grid_w,
                    " exceeds max_num_patches_per_side ",
                    max_per_side);
    ov::Tensor position_ids(ov::element::i64, {grid_h * grid_w});
    int64_t* pos = position_ids.data<int64_t>();
    for (size_t r = 0; r < grid_h; ++r) {
        for (size_t c = 0; c < grid_w; ++c) {
            pos[r * grid_w + c] = static_cast<int64_t>(r * max_per_side + c);
        }
    }

    encoder.set_tensor("pixel_values", pixel_values);
    encoder.set_tensor("position_ids", position_ids);
    encoder.infer();

    const ov::Tensor& infer_output = encoder.get_tensor("image_embeds");  // [n_patches, hidden]
    OPENVINO_ASSERT(infer_output.get_shape().size() == 2 && infer_output.get_shape()[0] == grid_h * grid_w,
                    "BAGEL: the vision encoder must output [",
                    grid_h * grid_w,
                    " patches, hidden], got ",
                    infer_output.get_shape());
    const size_t n_patches = infer_output.get_shape().at(0);
    const size_t hidden = infer_output.get_shape().at(1);
    ov::Tensor image_embeds(infer_output.get_element_type(), {1, n_patches, hidden});
    std::memcpy(image_embeds.data(), infer_output.data(), infer_output.get_byte_size());

    EncodedImage encoded;
    encoded.resized_source = std::move(image_embeds);
    encoded.resized_source_size = ImageSize{static_cast<size_t>(resized_h), static_cast<size_t>(resized_w)};
    encoded.patches_grid = {static_cast<int>(grid_h), static_cast<int>(grid_w)};
    encoded.num_image_tokens = n_patches;
    return encoded;
}

InputsEmbedderBagel::InputsEmbedderBagel(const VLMConfig& vlm_config,
                                         const VLMModelSource& source,
                                         const Tokenizer& tokenizer,
                                         const std::string& device,
                                         const ov::AnyMap device_config)
    : IInputsEmbedder(vlm_config, source, tokenizer, device, device_config) {
    init_special_token_text(source.get_config_dir());
}

// The checkpoint has no tokenizer bos_token: <|im_start|>/<|im_end|> come from generation_config.json
void InputsEmbedderBagel::init_special_token_text(const std::filesystem::path& config_dir) {
    const ov::AnyMap keep_special_tokens = {ov::genai::skip_special_tokens(false)};
    m_start_of_image_text =
        m_tokenizer.decode(std::vector<int64_t>{m_vlm_config.bagel_start_of_image_token_id}, keep_special_tokens);
    m_image_pad_text = m_tokenizer.decode(std::vector<int64_t>{m_vlm_config.bagel_image_token_id}, keep_special_tokens);
    m_end_of_image_text =
        m_tokenizer.decode(std::vector<int64_t>{m_vlm_config.bagel_end_of_image_token_id}, keep_special_tokens);

    int64_t bos = m_tokenizer.get_bos_token_id();
    int64_t eos = m_tokenizer.get_eos_token_id();
    const auto generation_config_path = config_dir / "generation_config.json";
    if (bos < 0 || eos < 0) {
        std::ifstream stream(generation_config_path);
        OPENVINO_ASSERT(stream.is_open(),
                        "BAGEL requires either a tokenizer with bos_token_id and "
                        "eos_token_id set, or ",
                        generation_config_path);
        const nlohmann::json parsed = nlohmann::json::parse(stream);
        if (bos < 0) {
            bos = parsed.at("bos_token_id").get<int64_t>();
        }
        if (eos < 0) {
            eos = parsed.at("eos_token_id").get<int64_t>();
        }
    }
    m_im_start_text = m_tokenizer.decode(std::vector<int64_t>{bos}, keep_special_tokens);
    m_im_end_text = m_tokenizer.decode(std::vector<int64_t>{eos}, keep_special_tokens);

    OPENVINO_ASSERT(!m_start_of_image_text.empty() && !m_image_pad_text.empty() && !m_end_of_image_text.empty() &&
                        !m_im_start_text.empty() && !m_im_end_text.empty(),
                    "BAGEL: a special token id decoded to an empty string; check the tokenizer's special tokens");
}

std::vector<ov::genai::EncodedImage> InputsEmbedderBagel::encode_images(const std::vector<ov::Tensor>& images) {
    std::vector<EncodedImage> embeds;
    ov::AnyMap vision_config = {{"patch_size", m_vlm_config.bagel_vit_patch_size},
                                {"max_num_patches_per_side", m_vlm_config.bagel_max_num_patches_per_side}};
    std::vector<ov::Tensor> dense_images;
    dense_images.reserve(images.size());
    for (const auto& image : images) {
        if (image.is_continuous()) {
            dense_images.push_back(image);
        } else {
            // to_single_image_tensors() reads the data pointer as dense, so a strided region has to be packed first
            ov::Tensor dense(image.get_element_type(), image.get_shape());
            image.copy_to(dense);
            dense_images.push_back(std::move(dense));
        }
    }
    std::vector<ov::Tensor> single_images = to_single_image_tensors(dense_images);
    embeds.reserve(single_images.size());
    for (const ov::Tensor& image : single_images) {
        embeds.emplace_back(m_vision_encoder->encode(image, vision_config));
    }
    return embeds;
}

NormalizedPrompt InputsEmbedderBagel::normalize_prompt(const std::string& prompt,
                                                       size_t base_id,
                                                       const std::vector<EncodedImage>& images) const {
    auto [with_images, images_sequence] = normalize(prompt, m_image_pad_text, m_image_pad_text, base_id, images.size());

    // <|im_end|> and <|im_start|> around an image: the checkpoint template leaves images outside the text wrap
    std::string unified_prompt;
    size_t search_offset = 0;
    for (size_t new_image_id : images_sequence) {
        const size_t num_patches = images.at(new_image_id - base_id).resized_source.get_shape().at(1);
        size_t pos = with_images.find(m_image_pad_text, search_offset);
        OPENVINO_ASSERT(pos != std::string::npos, "BAGEL: failed to find the image token in the prompt");
        unified_prompt.append(with_images, search_offset, pos - search_offset);

        std::string expanded;
        expanded.reserve(m_im_end_text.size() + m_start_of_image_text.size() + num_patches * m_image_pad_text.size() +
                         m_end_of_image_text.size() + m_im_start_text.size());
        expanded += m_im_end_text;
        expanded += m_start_of_image_text;
        for (size_t i = 0; i < num_patches; i++) {
            expanded += m_image_pad_text;
        }
        expanded += m_end_of_image_text;
        expanded += m_im_start_text;
        unified_prompt += expanded;

        search_offset = pos + m_image_pad_text.size();
    }
    unified_prompt.append(with_images, search_offset, std::string::npos);
    return {std::move(unified_prompt), std::move(images_sequence), {}};
}

ov::Tensor InputsEmbedderBagel::apply_chat_template_tokenize(const std::string& prompt, VLMPerfMetrics& metrics) {
    const bool add_special_tokens = m_add_special_tokens_is_set
                                        ? m_add_special_tokens
                                        : !m_is_chat_conversation && m_prompt_formatting == PromptFormatting::Raw;
    ManualTimer encode_timer("Encode");
    encode_timer.start();

    std::string text = prompt;
    bool apply_template = false;
    TimePoint template_end_time;
    if (!m_is_chat_conversation && m_prompt_formatting == PromptFormatting::NeedsTemplate) {
        ChatHistory history({{{"role", "user"}, {"content", prompt}}});
        constexpr bool add_generation_prompt = true;
        text = m_tokenizer.apply_chat_template(history, add_generation_prompt);
        template_end_time = std::chrono::steady_clock::now();
        apply_template = true;
    }
    // drop the empty <|im_start|><|im_end|> pairs left where an image starts or ends the message
    if (m_is_chat_conversation || m_prompt_formatting != PromptFormatting::Raw) {
        const std::string empty_wrap = m_im_start_text + m_im_end_text;
        for (size_t pos = text.find(empty_wrap); pos != std::string::npos; pos = text.find(empty_wrap, pos)) {
            text.erase(pos, empty_wrap.size());
        }
    }

    ov::Tensor encoded = m_tokenizer.encode(text, ov::genai::add_special_tokens(add_special_tokens)).input_ids;
    encode_timer.end();
    if (apply_template) {
        metrics.raw_metrics.chat_template_durations.emplace_back(
            PerfMetrics::get_microsec(template_end_time - encode_timer.get_start_time()));
        metrics.raw_metrics.tokenization_durations.emplace_back(
            PerfMetrics::get_microsec(encode_timer.get_end_time() - template_end_time));
    } else {
        metrics.raw_metrics.tokenization_durations.emplace_back(encode_timer.get_duration_microsec());
    }
    return encoded;
}

const std::unordered_map<std::string, ov::Tensor>& InputsEmbedderBagel::get_lm_extra_inputs() const {
    return m_lm_extra_inputs;
}

std::pair<ov::Tensor, std::optional<int64_t>> InputsEmbedderBagel::get_position_ids(size_t inputs_embeds_size,
                                                                                    size_t history_size) {
    OPENVINO_ASSERT(m_position_ids.get_shape().at(1) == inputs_embeds_size,
                    "BAGEL: get_position_ids expects the full prompt get_inputs_embeds just embedded "
                    "(packed positions require reprocessing the whole prompt every turn)");
    return {m_position_ids, m_rope_delta};
}

std::pair<ov::Tensor, std::optional<int64_t>> InputsEmbedderBagel::get_generation_phase_position_ids(
    size_t inputs_embeds_size,
    size_t history_size,
    int64_t rope_delta) {
    OPENVINO_ASSERT(inputs_embeds_size == 1, "BAGEL: expected token-by-token decoding");
    ov::Tensor position_ids(ov::element::i64, {1, 1});
    position_ids.data<int64_t>()[0] = static_cast<int64_t>(history_size) + rope_delta;
    return {position_ids, rope_delta};
}

ov::Tensor InputsEmbedderBagel::get_inputs_embeds(const std::string& prompt,
                                                  const std::vector<EncodedImage>& images,
                                                  VLMPerfMetrics& metrics,
                                                  bool recalculate_merged_embeddings,
                                                  const std::vector<size_t>& image_sequence) {
    ov::Tensor input_ids = get_encoded_input_ids(prompt, metrics);
    const size_t seq_len = input_ids.get_size();
    const int64_t* ids = input_ids.data<const int64_t>();

    CircularBufferQueueElementGuard<EmbeddingsRequest> embeddings_request_guard(m_embedding->get_request_queue().get());
    EmbeddingsRequest& req = embeddings_request_guard.get();
    ov::Tensor text_embeds = get_text_embedding(req, input_ids, metrics);  // [1, seq_len, hidden]
    const size_t hidden = text_embeds.get_shape().at(2);
    OPENVINO_ASSERT(text_embeds.get_element_type() == ov::element::f32, "BAGEL: the text embeddings must be f32");
    ov::Tensor inputs_embeds(text_embeds.get_element_type(), text_embeds.get_shape());
    std::memcpy(inputs_embeds.data(), text_embeds.data(), text_embeds.get_byte_size());
    float* dst = inputs_embeds.data<float>();

    // as optimum-intel _OVBagelForCausalLM._image_inputs
    ov::Tensor token_type_ids(ov::element::i64, {1, seq_len});
    int64_t* tt = token_type_ids.data<int64_t>();
    ov::Tensor position_ids(ov::element::i64, {1, seq_len});
    int64_t* pos_data = position_ids.data<int64_t>();

    int64_t block = 0;
    bool in_block = false;
    int64_t pos = 0;
    size_t next_image = 0;
    const ov::Tensor* cur_image = nullptr;
    size_t patch_row = 0;
    for (size_t i = 0; i < seq_len; ++i) {
        const int64_t id = ids[i];
        if (id == m_vlm_config.bagel_start_of_image_token_id) {
            OPENVINO_ASSERT(!in_block, "BAGEL: nested image blocks are not supported");
            OPENVINO_ASSERT(next_image < image_sequence.size(), "BAGEL: more image blocks than images provided");
            ++block;
            in_block = true;
            cur_image = &images.at(image_sequence.at(next_image++)).resized_source;
            OPENVINO_ASSERT(cur_image->get_element_type() == ov::element::f32 && cur_image->get_shape().size() == 3 &&
                                cur_image->get_shape()[2] == hidden,
                            "BAGEL: the vision encoder output must be an f32 tensor of shape [1, patches, ",
                            hidden,
                            "], got ",
                            cur_image->get_element_type(),
                            " ",
                            cur_image->get_shape());
            patch_row = 0;
            tt[i] = block;
            pos_data[i] = pos;
        } else if (id == m_vlm_config.bagel_image_token_id) {
            OPENVINO_ASSERT(in_block, "BAGEL: an image patch token outside an image block");
            OPENVINO_ASSERT(patch_row < cur_image->get_shape().at(1),
                            "BAGEL: the prompt has more image patch tokens than the vision encoder produced");
            std::memcpy(dst + i * hidden, cur_image->data<const float>() + patch_row * hidden, hidden * sizeof(float));
            ++patch_row;
            tt[i] = block;
            pos_data[i] = pos;
        } else if (id == m_vlm_config.bagel_end_of_image_token_id) {
            OPENVINO_ASSERT(in_block, "BAGEL: an image end token outside an image block");
            OPENVINO_ASSERT(patch_row == cur_image->get_shape().at(1),
                            "BAGEL: the prompt has fewer image patch tokens than the vision encoder produced");
            in_block = false;
            tt[i] = block;
            pos_data[i] = pos++;
        } else {
            OPENVINO_ASSERT(!in_block, "BAGEL: a non-image token inside an image block");
            tt[i] = 0;
            pos_data[i] = pos++;
        }
    }
    OPENVINO_ASSERT(!in_block, "BAGEL: an unterminated image block");
    OPENVINO_ASSERT(next_image == image_sequence.size(), "BAGEL: not every image was referenced in the prompt");

    m_lm_extra_inputs["token_type_ids"] = token_type_ids;
    m_position_ids = position_ids;
    m_rope_delta = pos - static_cast<int64_t>(seq_len);
    return inputs_embeds;
}

}  // namespace ov::genai

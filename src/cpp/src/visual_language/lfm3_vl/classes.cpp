// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "visual_language/lfm3_vl/classes.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>

#include "openvino/core/graph_util.hpp"
#include "openvino/genai/visual_language/perf_metrics.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/transpose.hpp"
#include "utils.hpp"
#include "visual_language/clip.hpp"
#include "visual_language/qwen2vl/classes.hpp"
#include "visual_language/qwen3_vl/classes.hpp"

namespace ov::genai {

namespace {

constexpr const char* RAW_FRAMES_INPUT = "raw_frames";

bool use_ov_vision_preprocess() {
    const char* env = std::getenv("VISION_PREPROCESS");
    return !(env && std::string(env) == "CPP");
}

std::shared_ptr<ov::Node> i64_constant(const std::vector<int64_t>& values) {
    return ov::op::v0::Constant::create(ov::element::i64, ov::Shape{values.size()}, values);
}

bool same_preprocessing(const ProcessorConfig& a, const ProcessorConfig& b) {
    return a.patch_size == b.patch_size && a.temporal_patch_size == b.temporal_patch_size &&
           a.image_mean == b.image_mean && a.image_std == b.image_std;
}

// Replaces the f32 pixel_values input [groups, H / patch, W / patch, 3 * temporal * patch * patch] with u8 frames
// [frames, H, W, 3] and builds pixel_values [1, H / patch, W / patch, ...] in the graph, in the element order of the
// CPU loop in encode_frames_with_config: (x - mean) / std, then (channel, temporal, y, x) inside each patch. Each
// infer takes one image (frames = 1, which fills every temporal slot) or one temporal group of a video
// (frames = temporal). Ranks stay <= 6 because the GPU plugin has no 7D broadcast layout.
//
// Normalization gathers from a per-channel table of the f32 values that the CPU loop computes, instead of using
// Subtract / Divide nodes. The plugin then rounds the same f32 numbers to its inference precision as it does for an
// f32 pixel_values input, so the vision output equals VISION_PREPROCESS=CPP bit for bit. Subtract / Divide run in
// f16 on GPU and change about 15% of the inputs by up to 4 ulps; the f16 vision encoder amplifies such changes
// (WWB similarity 0.924 instead of 0.949 for LFM3-VL-2B).
std::shared_ptr<ov::Model> patch_preprocess_into_model(const std::shared_ptr<ov::Model>& model,
                                                       const ProcessorConfig& config) {
    using namespace ov::op;
    // This runs when the model is compiled, before encode_frames_with_config checks the config: the patch sizes must
    // be positive, and patch_dim = 3 * temporal * patch * patch must fit in int64_t.
    constexpr auto max_dim = static_cast<size_t>(std::numeric_limits<int64_t>::max());
    OPENVINO_ASSERT(config.patch_size > 0 && config.temporal_patch_size > 0 &&
                        config.patch_size <= max_dim / 3 / config.temporal_patch_size / config.patch_size,
                    "LFM3-VL patch_size and temporal_patch_size must be positive, with 3 * temporal_patch_size * "
                    "patch_size^2 within int64, got patch_size ",
                    config.patch_size,
                    " and temporal_patch_size ",
                    config.temporal_patch_size);
    const auto patch = static_cast<int64_t>(config.patch_size);
    const auto temporal = static_cast<int64_t>(config.temporal_patch_size);
    const int64_t patch_dim = 3 * temporal * patch * patch;

    OPENVINO_ASSERT(model->get_parameters().size() == 1, "LFM3-VL vision model is expected to have one input.");
    const auto pixel_values = model->get_parameters().front();
    const auto& pv_shape = pixel_values->get_partial_shape();
    OPENVINO_ASSERT(pixel_values->get_element_type() == ov::element::f32 && pv_shape.rank().is_static() &&
                        pv_shape.size() == 4 && pv_shape[3].compatible(ov::Dimension(patch_dim)),
                    "Unexpected LFM3-VL pixel_values input: ",
                    pv_shape);

    auto frames_u8 = std::make_shared<v0::Parameter>(ov::element::u8, ov::PartialShape{-1, -1, -1, 3});
    frames_u8->set_friendly_name(RAW_FRAMES_INPUT);
    frames_u8->output(0).get_tensor().set_names({RAW_FRAMES_INPUT});

    constexpr int32_t levels = 256;
    std::vector<float> table(3 * levels);
    for (size_t channel = 0; channel < 3; ++channel) {
        // Same expression as the CPU loop in encode_frames_with_config.
        const float mean = config.image_mean[channel] * 255.0f;
        const float stddev = config.image_std[channel] * 255.0f;
        // The table becomes a constant of the compiled model: a zero, negative or non-finite image_std would put
        // invalid values into every vision input.
        OPENVINO_ASSERT(std::isfinite(mean) && std::isfinite(stddev) && stddev > 0.0f,
                        "LFM3-VL image_mean must be finite and image_std finite and positive, got image_mean [",
                        config.image_mean[0],
                        ", ",
                        config.image_mean[1],
                        ", ",
                        config.image_mean[2],
                        "] and image_std [",
                        config.image_std[0],
                        ", ",
                        config.image_std[1],
                        ", ",
                        config.image_std[2],
                        "]");
        for (int32_t value = 0; value < levels; ++value) {
            table[channel * levels + value] = (static_cast<float>(value) - mean) / stddev;
        }
    }
    // Index of u8 value v of channel c: c * levels + v.
    const auto index = std::make_shared<v1::Add>(
        std::make_shared<v0::Convert>(frames_u8, ov::element::i32),
        v0::Constant::create(ov::element::i32, ov::Shape{1, 1, 1, 3}, std::vector<int32_t>{0, levels, 2 * levels}));
    ov::Output<ov::Node> x =
        std::make_shared<v8::Gather>(v0::Constant::create(ov::element::f32, ov::Shape{table.size()}, table),
                                     index,
                                     i64_constant({0}));

    const auto shape = std::make_shared<v3::ShapeOf>(frames_u8, ov::element::i64);
    const auto axis0 = i64_constant({0});
    const auto num_frames = std::make_shared<v8::Gather>(shape, i64_constant({0}), axis0);
    const auto height = std::make_shared<v8::Gather>(shape, i64_constant({1}), axis0);
    const auto width = std::make_shared<v8::Gather>(shape, i64_constant({2}), axis0);
    const auto grid_h = std::make_shared<v1::Divide>(height, i64_constant({patch}));
    const auto grid_w = std::make_shared<v1::Divide>(width, i64_constant({patch}));
    const auto concat = [](const ov::OutputVector& parts) {
        return std::make_shared<v0::Concat>(parts, 0);
    };

    // [1, frames, grid_h, y, W * 3] -> [1, grid_h, frames, y, W * 3]
    x = std::make_shared<v1::Reshape>(
        x,
        concat({i64_constant({1}), num_frames, grid_h, i64_constant({patch}), i64_constant({-1})}),
        false);
    x = std::make_shared<v1::Transpose>(x, i64_constant({0, 2, 1, 3, 4}));
    // [grid_h, frames, y, grid_w, x, c] -> [grid_h, grid_w, c, frames, y, x]
    x = std::make_shared<v1::Reshape>(
        x,
        concat({grid_h, num_frames, i64_constant({patch}), grid_w, i64_constant({patch}), i64_constant({3})}),
        false);
    x = std::make_shared<v1::Transpose>(x, i64_constant({0, 3, 5, 1, 2, 4}));
    // One image fills every temporal slot; a video group already has them.
    x = std::make_shared<v3::Broadcast>(x,
                                        i64_constant({1, 1, 1, temporal, 1, 1}),
                                        ov::op::BroadcastType::BIDIRECTIONAL);
    // The batch is the constant 1, so the vision model sees a static batch. With the dynamic batch of the exported
    // model, the GPU vision infer takes 1-7 ms longer for the same image (512x512 to 1536x1536).
    x = std::make_shared<v1::Reshape>(x, concat({i64_constant({1}), grid_h, grid_w, i64_constant({patch_dim})}), false);

    ov::replace_node(pixel_values, x.get_node_shared_ptr());
    model->remove_parameter(pixel_values);
    model->add_parameters({frames_u8});
    model->validate_nodes_and_infer_types();
    return model;
}

}  // namespace

VisionEncoderLFM3VL::VisionEncoderLFM3VL(const std::filesystem::path& model_dir,
                                         const std::string& device,
                                         const ov::AnyMap properties)
    : VisionEncoder(model_dir, ConfigOnlyTag{}),
      m_use_ov_vision_preprocess(use_ov_vision_preprocess()) {
    compile_vision_encoder(utils::singleton_core().read_model(model_dir / "openvino_vision_embeddings_model.xml"),
                           device,
                           properties);
}

VisionEncoderLFM3VL::VisionEncoderLFM3VL(const ModelsMap& models_map,
                                         const std::filesystem::path& config_dir_path,
                                         const std::string& device,
                                         const ov::AnyMap device_config)
    : VisionEncoder(models_map, config_dir_path, ConfigOnlyTag{}),
      m_use_ov_vision_preprocess(use_ov_vision_preprocess()) {
    const auto& [model, weights] = utils::get_model_weights_pair(models_map, "vision_embeddings");
    compile_vision_encoder(utils::singleton_core().read_model(model, weights), device, device_config);
}

void VisionEncoderLFM3VL::compile_vision_encoder(const std::shared_ptr<ov::Model>& model,
                                                 const std::string& device,
                                                 const ov::AnyMap& properties) {
    std::shared_ptr<ov::Model> vision_model = model;
    if (m_use_ov_vision_preprocess) {
        OPENVINO_ASSERT(same_preprocessing(m_processor_config, m_video_processor_config),
                        "LFM3-VL image and video normalize / patch options differ; set VISION_PREPROCESS=CPP.");
        vision_model = patch_preprocess_into_model(vision_model, m_processor_config);
    }
    auto compiled_model =
        utils::singleton_core().compile_model(vision_model,
                                              device,
                                              utils::get_model_properties(properties, "vision_embeddings", device));
    ov::genai::utils::print_compiled_model_properties(compiled_model, "VLM vision embeddings model");
    m_ireq_queue_vision_encoder = std::make_unique<CircularBufferQueue<ov::InferRequest>>(
        compiled_model.get_property(ov::optimal_number_of_infer_requests),
        [&compiled_model]() -> ov::InferRequest {
            return compiled_model.create_infer_request();
        });
}

EncodedImage VisionEncoderLFM3VL::encode(const ov::Tensor& image, const ov::AnyMap& config_map) {
    const ProcessorConfig config = ProcessorConfig::from_any_map(config_map, m_processor_config);
    const ov::Shape& shape = image.get_shape();
    OPENVINO_ASSERT(shape.size() == 4 && shape[0] == 1 && shape[1] > 0 && shape[2] > 0 && shape[3] == 3,
                    "LFM3-VL expects a non-empty RGB image with shape [1, height, width, 3].");
    auto encoded = encode_frames_with_config({image}, config, false);
    EncodedImage result{std::move(encoded.video_features), encoded.resized_source_size};
    result.num_image_tokens = encoded.num_video_tokens;
    return result;
}

EncodedVideo VisionEncoderLFM3VL::encode_frames(const std::vector<ov::Tensor>& frames) {
    return encode_frames_with_config(frames, m_video_processor_config, true);
}

EncodedVideo VisionEncoderLFM3VL::encode_frames_with_config(const std::vector<ov::Tensor>& frames,
                                                          const ProcessorConfig& config,
                                                          bool is_video) {
    OPENVINO_ASSERT(!frames.empty(), "LFM3-VL vision encoding requires at least one frame.");
    OPENVINO_ASSERT(config.patch_size > 0 && config.merge_size > 0 && config.temporal_patch_size > 0 &&
                        config.min_pixels > 0 && config.max_pixels >= config.min_pixels,
                    "LFM3-VL patch sizes and pixel limits must be positive and ordered.");
    const auto& shape = frames.front().get_shape();
    OPENVINO_ASSERT(shape.size() == 4 && shape[0] == 1 && shape[1] > 0 && shape[2] > 0 && shape[3] == 3,
                    "LFM3-VL frames must have shape [1, height, width, 3].");
    const size_t factor = config.patch_size * config.merge_size;
    size_t height = shape[1];
    size_t width = shape[2];
    if (height < factor || width < factor) {
        const double scale = std::max(static_cast<double>(factor) / height, static_cast<double>(factor) / width);
        height = static_cast<size_t>(height * scale);
        width = static_cast<size_t>(width * scale);
    }
    OPENVINO_ASSERT(static_cast<double>(std::max(height, width)) / std::min(height, width) <= 200.0,
                    "LFM3-VL aspect ratio must not exceed 200.");
    // Image limits are spatial; video limits cover all temporally padded frames.
    const size_t temporal_factor = is_video ? config.temporal_patch_size : 1;
    const size_t num_frames = std::max(frames.size(), temporal_factor);
    const size_t rounded_frames =
        static_cast<size_t>(std::nearbyint(static_cast<double>(num_frames) / temporal_factor)) * temporal_factor;
    ImageSize target{
        static_cast<size_t>(std::nearbyint(static_cast<double>(height) / factor)) * factor,
        static_cast<size_t>(std::nearbyint(static_cast<double>(width) / factor)) * factor,
    };
    if (rounded_frames * target.height * target.width > config.max_pixels) {
        const double beta = std::sqrt(static_cast<double>(num_frames) * height * width / config.max_pixels);
        target.height = std::max(factor, static_cast<size_t>(std::floor(height / beta / factor)) * factor);
        target.width = std::max(factor, static_cast<size_t>(std::floor(width / beta / factor)) * factor);
    } else if (rounded_frames * target.height * target.width < config.min_pixels) {
        const double beta = std::sqrt(config.min_pixels / (static_cast<double>(num_frames) * height * width));
        target.height = static_cast<size_t>(std::ceil(height * beta / factor)) * factor;
        target.width = static_cast<size_t>(std::ceil(width * beta / factor)) * factor;
    }
    for (const auto& frame : frames) {
        OPENVINO_ASSERT(frame.get_shape() == shape && frame.get_element_type() == ov::element::u8,
                        "LFM3-VL frames must have the same shape and uint8 element type.");
    }
    const bool needs_resize = target.height != shape[1] || target.width != shape[2];

    const size_t grid_h = target.height / config.patch_size;
    const size_t grid_w = target.width / config.patch_size;
    const size_t num_groups = (frames.size() + config.temporal_patch_size - 1) / config.temporal_patch_size;
    const size_t num_tokens = grid_h * grid_w / (config.merge_size * config.merge_size);
    EncodedVideo result;
    result.frame_num = num_groups;
    result.num_video_tokens = num_groups * num_tokens;
    result.resized_source_size = {grid_h, grid_w};

    if (m_use_ov_vision_preprocess) {
        OPENVINO_ASSERT(same_preprocessing(config, m_processor_config),
                        "LFM3-VL processor options that change normalize / patchify need VISION_PREPROCESS=CPP.");
        // One infer per image or per temporal group keeps the vision model batch at 1 (see
        // patch_preprocess_into_model); the outputs equal those of one batched infer.
        const size_t group_frames = frames.size() == 1 ? 1 : config.temporal_patch_size;
        const size_t frame_bytes = target.height * target.width * 3;
        // Must outlive infer(): the input of a resized image points into it.
        clip_image_u8 resized;
        ov::Tensor group_input;
        CircularBufferQueueElementGuard<ov::InferRequest> guard(m_ireq_queue_vision_encoder.get());
        ov::InferRequest& encoder = guard.get();
        for (size_t group = 0; group < num_groups; ++group) {
            ov::Tensor input;
            if (frames.size() == 1 && !needs_resize) {
                input = frames.front();
            } else if (frames.size() == 1) {
                bicubic_resize(frames.front(),
                               resized,
                               static_cast<int>(target.width),
                               static_cast<int>(target.height));
                input = ov::Tensor(ov::element::u8, {1, target.height, target.width, 3}, resized.buf.data());
            } else {
                if (!group_input) {
                    group_input = ov::Tensor(ov::element::u8, {group_frames, target.height, target.width, 3});
                }
                uint8_t* dst = group_input.data<uint8_t>();
                for (size_t t = 0; t < group_frames; ++t) {
                    const size_t index = group * group_frames + t;
                    if (index >= frames.size()) {
                        // The last group repeats its last frame, as the CPU loop does (t > 0 here).
                        std::memcpy(dst + t * frame_bytes, dst + (t - 1) * frame_bytes, frame_bytes);
                    } else if (needs_resize) {
                        bicubic_resize(frames[index],
                                       resized,
                                       static_cast<int>(target.width),
                                       static_cast<int>(target.height));
                        std::memcpy(dst + t * frame_bytes, resized.buf.data(), frame_bytes);
                    } else {
                        std::memcpy(dst + t * frame_bytes, frames[index].data<const uint8_t>(), frame_bytes);
                    }
                }
                input = group_input;
            }
            encoder.set_tensor(RAW_FRAMES_INPUT, input);
            encoder.infer();
            const ov::Tensor output = encoder.get_output_tensor();
            OPENVINO_ASSERT(
                output.get_shape().size() == 3 && output.get_shape()[0] == 1 && output.get_shape()[1] == num_tokens,
                "LFM3-VL vision output shape does not match the spatial patch grid.");
            if (group == 0) {
                result.video_features =
                    ov::Tensor(output.get_element_type(), {1, result.num_video_tokens, output.get_shape()[2]});
            }
            std::memcpy(static_cast<uint8_t*>(result.video_features.data()) + group * output.get_byte_size(),
                        output.data(),
                        output.get_byte_size());
        }
        return result;
    }

    std::vector<clip_image_u8> resized_frames;
    resized_frames.reserve(frames.size());
    for (const auto& frame : frames) {
        clip_image_u8 resized;
        bicubic_resize(frame, resized, static_cast<int>(target.width), static_cast<int>(target.height));
        resized_frames.emplace_back(std::move(resized));
    }
    const size_t patch_dim = 3 * config.temporal_patch_size * config.patch_size * config.patch_size;
    ov::Tensor pixel_values(ov::element::f32, {num_groups, grid_h, grid_w, patch_dim});
    float* dst = pixel_values.data<float>();
    // Optimum undoes Qwen's merge-block ordering before invoking the exported vision model.
    for (size_t group = 0; group < num_groups; ++group) {
        for (size_t row = 0; row < grid_h; ++row) {
            for (size_t col = 0; col < grid_w; ++col) {
                for (size_t channel = 0; channel < 3; ++channel) {
                    // Match Torchvision's fused rescaling and normalization.
                    const float mean = config.image_mean[channel] * 255.0f;
                    const float stddev = config.image_std[channel] * 255.0f;
                    for (size_t temporal = 0; temporal < config.temporal_patch_size; ++temporal) {
                        const auto& resized =
                            resized_frames[std::min(group * config.temporal_patch_size + temporal, frames.size() - 1)];
                        for (size_t y = 0; y < config.patch_size; ++y) {
                            const size_t src_offset = ((row * config.patch_size + y) * target.width +
                                                       col * config.patch_size) * 3 + channel;
                            for (size_t x = 0; x < config.patch_size; ++x) {
                                *dst++ = (static_cast<float>(resized.buf[src_offset + x * 3]) - mean) / stddev;
                            }
                        }
                    }
                }
            }
        }
    }
    CircularBufferQueueElementGuard<ov::InferRequest> guard(m_ireq_queue_vision_encoder.get());
    ov::InferRequest& encoder = guard.get();
    encoder.set_tensor("pixel_values", pixel_values);
    encoder.infer();
    const ov::Tensor output = encoder.get_output_tensor();
    OPENVINO_ASSERT(output.get_shape().size() == 3 && output.get_shape()[0] == num_groups &&
                        output.get_shape()[1] == num_tokens,
                    "LFM3-VL vision output shape does not match the temporal and spatial patch grid.");
    result.video_features = ov::Tensor(output.get_element_type(), output.get_shape());
    output.copy_to(result.video_features);
    result.video_features.set_shape({1, result.num_video_tokens, output.get_shape()[2]});
    return result;
}

InputsEmbedderLFM3VL::InputsEmbedderLFM3VL(const VLMConfig& vlm_config,
                                           const VLMModelSource& source,
                                           const Tokenizer& tokenizer,
                                           const std::string& device,
                                           const ov::AnyMap device_config)
    : IInputsEmbedder(vlm_config, source, tokenizer, device, device_config) {}

std::vector<EncodedImage> InputsEmbedderLFM3VL::encode_images(const std::vector<ov::Tensor>& images) {
    const auto single_images = to_single_image_tensors(images);
    std::vector<EncodedImage> encoded_images;
    encoded_images.reserve(single_images.size());
    for (const ov::Tensor& image : single_images) {
        encoded_images.emplace_back(m_vision_encoder->encode(image));
    }
    return encoded_images;
}

std::vector<EncodedVideo> InputsEmbedderLFM3VL::encode_videos(const std::vector<ov::Tensor>& videos,
                                                           const std::vector<VideoMetadata>& videos_metadata) {
    OPENVINO_ASSERT(videos_metadata.empty() || videos_metadata.size() == videos.size(),
                    "Number of videos and video metadata entries must match.");
    std::vector<EncodedVideo> encoded_videos;
    encoded_videos.reserve(videos.size());
    for (size_t i = 0; i < videos.size(); ++i) {
        const auto& video = videos[i];
        const auto& shape = video.get_shape();
        OPENVINO_ASSERT(shape.size() == 4 && shape[0] > 0 && shape[1] > 0 && shape[2] > 0 && shape[3] == 3 &&
                            video.get_element_type() == ov::element::u8,
                        "LFM3-VL videos must be non-empty uint8 RGB tensors with shape [frames, height, width, 3].");
        EncodedVideo sampled;
        sampled.metadata = videos_metadata.empty() ? VideoMetadata{} : videos_metadata[i];
        OPENVINO_ASSERT(std::isfinite(sampled.metadata.fps) && sampled.metadata.fps >= 0.0f,
                        "LFM3-VL video FPS must be finite and non-negative.");
        fill_video_metadata(sampled, shape[0], m_vision_encoder->get_video_processor_config());
        const auto sampled_video = sample_video_if_needed(video, sampled.metadata);
        const auto frames = to_single_image_tensors({sampled_video});
        auto encoded = m_vision_encoder->encode_frames(frames);
        encoded.metadata = std::move(sampled.metadata);
        encoded_videos.emplace_back(std::move(encoded));
    }
    return encoded_videos;
}

NormalizedPrompt InputsEmbedderLFM3VL::normalize_prompt(const std::string& prompt,
                                                      size_t base_id,
                                                      const std::vector<EncodedImage>& images) const {
    const std::string native_tag =
        m_vlm_config.vision_start_token + m_vlm_config.image_token + m_vlm_config.vision_end_token;
    auto [unified_prompt, images_sequence] = normalize(prompt, native_tag, native_tag, base_id, images.size());
    size_t offset = 0;
    for (size_t image_id : images_sequence) {
        const auto& image = images.at(image_id - base_id);
        std::string expanded_tag = m_vlm_config.vision_start_token;
        for (size_t idx = 0; idx < image.num_image_tokens; ++idx) {
            expanded_tag += m_vlm_config.image_token;
        }
        expanded_tag += m_vlm_config.vision_end_token;
        const size_t pos = unified_prompt.find(native_tag, offset);
        OPENVINO_ASSERT(pos != std::string::npos, "LFM3-VL image tag is missing during prompt normalization.");
        unified_prompt.replace(pos, native_tag.size(), expanded_tag);
        offset = pos + expanded_tag.size();
    }
    return {std::move(unified_prompt), std::move(images_sequence), {}};
}

NormalizedPrompt InputsEmbedderLFM3VL::normalize_prompt(const std::string& prompt,
                                                      size_t base_image_id,
                                                      size_t base_video_id,
                                                      const std::vector<EncodedImage>& images,
                                                      const std::vector<EncodedVideo>& videos) const {
    const std::string native_tag =
        m_vlm_config.vision_start_token + m_vlm_config.video_token + m_vlm_config.vision_end_token;
    // Videos go first, so untagged images are prepended before them, as in the processor's [image, video, text].
    auto [unified_prompt, video_sequence] =
        normalize(prompt, native_tag, native_tag, base_video_id, videos.size(), ModalityType::VIDEO);
    size_t offset = 0;
    for (size_t video_id : video_sequence) {
        const auto& video = videos.at(video_id - base_video_id);
        const auto timestamps =
            calculate_video_timestamps(video.metadata,
                                       m_vision_encoder->get_video_processor_config().temporal_patch_size);
        OPENVINO_ASSERT(video.frame_num > 0 && timestamps.size() == video.frame_num &&
                            video.num_video_tokens % video.frame_num == 0,
                        "LFM3-VL video timestamps and token counts must match the encoded temporal groups.");
        std::ostringstream expanded;
        expanded.imbue(std::locale::classic());
        expanded << std::fixed << std::setprecision(1);
        expanded << m_vlm_config.vision_start_token;
        for (double timestamp : timestamps) {
            expanded << '<' << timestamp << " seconds>" << m_vlm_config.vision_start_token;
            for (size_t token = 0; token < video.num_video_tokens / video.frame_num; ++token) {
                expanded << m_vlm_config.video_token;
            }
            expanded << m_vlm_config.vision_end_token;
        }
        expanded << m_vlm_config.vision_end_token;
        const std::string expanded_tag = expanded.str();
        const size_t pos = unified_prompt.find(native_tag, offset);
        OPENVINO_ASSERT(pos != std::string::npos, "LFM3-VL video tag is missing during prompt normalization.");
        unified_prompt.replace(pos, native_tag.size(), expanded_tag);
        offset = pos + expanded_tag.size();
    }
    auto normalized = normalize_prompt(unified_prompt, base_image_id, images);
    normalized.videos_sequence = std::move(video_sequence);
    return normalized;
}

ov::Tensor InputsEmbedderLFM3VL::get_inputs_embeds(const std::string& prompt,
                                                 const std::vector<EncodedImage>& images,
                                                 VLMPerfMetrics& metrics,
                                                 bool recalculate_merged_embeddings,
                                                 const std::vector<size_t>& image_sequence) {
    return get_inputs_embeds(prompt, images, {}, metrics, recalculate_merged_embeddings, image_sequence, {});
}

ov::Tensor InputsEmbedderLFM3VL::get_inputs_embeds(const std::string& prompt,
                                                   const std::vector<EncodedImage>& images,
                                                   const std::vector<EncodedVideo>& videos,
                                                   VLMPerfMetrics& metrics,
                                                   bool recalculate_merged_embeddings,
                                                   const std::vector<size_t>& image_sequence,
                                                   const std::vector<size_t>& videos_sequence,
                                                   const std::vector<std::pair<size_t, size_t>>& history_vision_count) {
    const ov::Tensor input_ids = get_encoded_input_ids(prompt, metrics);
    m_last_input_ids = input_ids;
    CircularBufferQueueElementGuard<EmbeddingsRequest> guard(m_embedding->get_request_queue().get());
    ov::Tensor text_embeds = get_text_embedding(guard.get(), input_ids, metrics);

    std::vector<ov::Tensor> image_embeds;
    for (size_t image_id : image_sequence) {
        image_embeds.push_back(images.at(image_id).resized_source);
    }
    std::vector<ov::Tensor> video_embeds;
    for (size_t video_id : videos_sequence) {
        video_embeds.push_back(videos.at(video_id).video_features);
    }
    const size_t hidden_size = text_embeds.get_shape()[2];
    const int64_t* ids = input_ids.data<const int64_t>();
    auto prepare_features = [&](std::vector<ov::Tensor>& features, int64_t token_id, const char* modality) {
        size_t num_tokens = 0;
        for (auto& feature : features) {
            const auto& shape = feature.get_shape();
            OPENVINO_ASSERT(shape.size() == 3 && shape[0] == 1 && shape[2] == hidden_size,
                            "LFM3-VL vision embeddings must have shape [1, tokens, text hidden size].");
            num_tokens += shape[1];
            // Encoded images and videos own the buffers until embedding insertion completes.
            feature = ov::Tensor(feature.get_element_type(), {shape[1], hidden_size}, feature.data());
        }
        OPENVINO_ASSERT(static_cast<size_t>(std::count(ids, ids + input_ids.get_size(), token_id)) == num_tokens,
                        "LFM3-VL ", modality, " token count does not match the number of vision embeddings.");
        return features.empty() ? ov::Tensor(text_embeds.get_element_type(), {0, hidden_size})
                                : qwen2_vl_utils::concatenate_video_image_embeds({}, features);
    };
    const auto flat_images = prepare_features(image_embeds, m_vlm_config.image_token_id, "image");
    const auto flat_videos = prepare_features(video_embeds, m_vlm_config.video_token_id, "video");
    return qwen2_vl_utils::merge_text_and_video_image_embeddings(input_ids,
                                                                 text_embeds,
                                                                 flat_images,
                                                                 flat_videos,
                                                                 m_vlm_config.image_token_id,
                                                                 m_vlm_config.video_token_id);
}

}  // namespace ov::genai

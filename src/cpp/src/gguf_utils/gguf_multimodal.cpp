// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "gguf_multimodal.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <optional>
#include <sstream>
#include <stdexcept>

#include "gguf_frontend_extensions.hpp"
#include "gguf_modeling.hpp"
#include "gguf_tokenizer.hpp"
#include "gguf_utils.hpp"
#include "openvino/frontend/gguf/adapt_to_genai.hpp"
#include "openvino/frontend/gguf/frontend.hpp"
#include "openvino/frontend/manager.hpp"
#include "openvino/genai/extensions.hpp"
#include "openvino/genai/gguf.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/select.hpp"
#include "openvino/opsets/opset13.hpp"
#include "utils.hpp"
#include "visual_language/vlm_config.hpp"

namespace ov::genai {
namespace {
template <typename T>
ov::Tensor append_element(const ov::Tensor& tensor, T value) {
    ov::Tensor extended(tensor.get_element_type(), {tensor.get_size() + 1});
    std::copy_n(tensor.data<const T>(), tensor.get_size(), extended.data<T>());
    extended.data<T>()[tensor.get_size()] = value;
    return extended;
}

bool is_clip_projector(const std::string& projector) {
    return projector == "mlp" || projector == "internvl";
}

bool is_gemma4_pair(const std::string& architecture, const std::string& projector) {
    return architecture == "gemma4" && (projector == "gemma4v" || projector == "gemma4uv");
}
}  // namespace

size_t add_gguf_image_token(ov::AnyMap& metadata, const std::string& token) {
    auto& tokens = metadata.at("tokens").as<std::vector<std::string>>();
    auto types = metadata.at("token_type").as<ov::Tensor>();
    OPENVINO_ASSERT(types.get_element_type() == ov::element::i32 && types.get_size() == tokens.size(),
                    "GGUF tokenizer token_type must contain one int32 per token");
    const auto existing = std::find(tokens.begin(), tokens.end(), token);
    if (existing != tokens.end()) {
        const size_t id = existing - tokens.begin();
        const int32_t type = types.data<const int32_t>()[id];
        OPENVINO_ASSERT(is_atomic_token(type), "GGUF image token must be a control or user-defined token: ", token);
        return id;
    }

    const size_t id = tokens.size();
    metadata["token_type"] = append_element<int32_t>(types, GGUF_TOKEN_CONTROL);
    if (const auto it = metadata.find("scores"); it != metadata.end()) {
        const auto scores = it->second.as<ov::Tensor>();
        OPENVINO_ASSERT(scores.get_element_type() == ov::element::f32 && scores.get_size() == id,
                        "GGUF tokenizer scores must contain one float per token");
        metadata["scores"] = append_element(scores, 0.f);
    }
    tokens.push_back(token);
    return id;
}

void map_gguf_image_token_for_embeddings(const std::shared_ptr<ov::Model>& model, size_t token_id) {
    const auto input = model->input(0);
    const auto type = input.get_element_type();
    OPENVINO_ASSERT(type == ov::element::i64 || type == ov::element::i32,
                    "GGUF text embeddings require int32 or int64 token IDs");
    const auto consumers = input.get_target_inputs();
    const auto marker = ov::op::v0::Constant::create(type, {}, {token_id});
    const auto replacement = ov::op::v0::Constant::create(type, {}, {0});
    const auto selected = std::make_shared<ov::op::v1::Select>(
        std::make_shared<ov::op::v1::Equal>(input, marker), replacement, input);
    for (auto consumer : consumers)
        consumer.replace_source_output(selected);
    model->validate_nodes_and_infer_types();
}

void extend_gguf_language_logits_for_token(const std::shared_ptr<ov::Model>& model, size_t token_id) {
    OPENVINO_ASSERT(model && !model->get_results().empty(), "GGUF language model must have a logits output");
    const auto result = model->get_results().front();
    const auto logits = result->input_value(0);
    const auto shape = logits.get_partial_shape();
    OPENVINO_ASSERT(shape.rank().is_static() && shape.rank().get_length() == 3 && shape[2].is_static() &&
                        shape[2].get_length() > 0,
                    "GGUF language logits must have a static vocabulary dimension and rank 3");
    const size_t vocab_size = static_cast<size_t>(shape[2].get_length());
    if (token_id < vocab_size)
        return;
    OPENVINO_ASSERT(token_id == vocab_size,
                    "GGUF image token ID ",
                    token_id,
                    " is not contiguous with the language vocabulary of size ",
                    vocab_size);

    const auto shape_of_logits = std::make_shared<ov::op::v3::ShapeOf>(logits);
    const auto batch_and_sequence_indices =
        std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{0, 1});
    const auto axis = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{}, 0);
    const auto batch_and_sequence_shape =
        std::make_shared<ov::op::v8::Gather>(shape_of_logits, batch_and_sequence_indices, axis);
    const auto vocab_extension_shape =
        std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, 1);
    const auto fill_shape =
        std::make_shared<ov::op::v0::Concat>(ov::OutputVector{batch_and_sequence_shape, vocab_extension_shape}, 0);
    const auto fill_value = ov::op::v0::Constant::create(
        logits.get_element_type(),
        ov::Shape{},
        {-std::numeric_limits<float>::infinity()});
    const auto fill = std::make_shared<ov::op::v3::Broadcast>(fill_value, fill_shape);
    const auto extended_logits = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{logits, fill}, 2);
    extended_logits->get_rt_info()[gguf_utils::LOGITS_VOCAB_EXTENSION] = true;
    result->input(0).replace_source_output(extended_logits);
    model->validate_nodes_and_infer_types();
}

bool is_supported_gguf_language_projector(const std::string& architecture,
                                          const std::string& projector,
                                          bool has_audio_projector) {
    if (is_gemma4_pair(architecture, projector))
        return true;
    if (has_audio_projector)
        return false;
    return is_clip_projector(projector) || (architecture == "gemma3" && projector == "gemma3") ||
           ((architecture == "qwen35" || architecture == "qwen35moe" || architecture == "qwen3vl" ||
             architecture == "qwen3vlmoe") &&
            projector == "qwen3vl_merger") ||
           (architecture == "lfm3" && projector == "lfm3vl") ||
           (architecture == "muse-glimmer" && (projector == "muse-glimmer" || projector == "muse-glimmer-1.5"));
}

namespace {
using nlohmann::json;

class MmprojMetadata {
public:
    explicit MmprojMetadata(const std::shared_ptr<ov::Model>& mmproj) {
        OPENVINO_ASSERT(mmproj->has_rt_info("gguf_mmproj"), "mmproj_path must point to a GGUF mmproj file");
        m_metadata = mmproj->get_rt_info<ov::AnyMap>("gguf_mmproj");
    }
    bool has(const std::string& key) const {
        return m_metadata.count(key) != 0;
    }
    std::string text(const std::string& key) const {
        const auto it = m_metadata.find(key);
        OPENVINO_ASSERT(it != m_metadata.end(), "GGUF mmproj metadata has no ", key);
        return it->second.as<std::string>();
    }
    size_t integer(const std::string& key) const {
        const auto value_text = text(key);
        size_t value = 0;
        const auto [end, error] = std::from_chars(value_text.data(), value_text.data() + value_text.size(), value);
        OPENVINO_ASSERT(!value_text.empty() && error == std::errc{} && end == value_text.data() + value_text.size(),
                        "GGUF mmproj metadata ",
                        key,
                        " must be a non-negative integer: ",
                        value_text);
        return value;
    }
    size_t integer(const std::string& key, size_t fallback) const {
        return has(key) ? integer(key) : fallback;
    }
    std::vector<float> floats(const std::string& key) const {
        std::vector<float> values;
        std::istringstream stream(text(key));
        for (std::string field; std::getline(stream, field, ',');) {
            size_t parsed = 0;
            float value = 0.0f;
            try {
                value = std::stof(field, &parsed);
            } catch (const std::invalid_argument&) {
                OPENVINO_THROW("GGUF mmproj metadata ", key, " must contain floats: ", field);
            } catch (const std::out_of_range&) {
                OPENVINO_THROW("GGUF mmproj metadata ", key, " float is out of range: ", field);
            }
            OPENVINO_ASSERT(std::all_of(field.begin() + parsed,
                                        field.end(),
                                        [](unsigned char ch) {
                                            return std::isspace(ch);
                                        }),
                            "GGUF mmproj metadata ",
                            key,
                            " must contain floats: ",
                            field);
            values.push_back(value);
        }
        return values;
    }

private:
    ov::AnyMap m_metadata;
};

void write_json(const std::filesystem::path& path, const json& value) {
    std::ofstream stream(path);
    OPENVINO_ASSERT(stream.is_open(), "Failed to open '", path.string(), "' for writing");
    stream << value.dump(2);
    OPENVINO_ASSERT(stream.good(), "Failed to write '", path.string(), "'");
}

struct Configs {
    json config = json::object();
    json image = json::object();
    json video = json::object();
    json processor = json::object();

    void write(const std::filesystem::path& dir) const {
        write_json(dir / "config.json", config);
        write_json(dir / "preprocessor_config.json", image);
        write_json(dir / "video_preprocessor_config.json", video);
        write_json(dir / "processor_config.json", processor);
    }

    // Videos use the image settings, with the frames passed through unsampled.
    void unsampled_video_from_image() {
        video = image;
        video["do_sample_frames"] = false;
    }
};

// GGUF mmproj files do not carry the Hugging Face processor configs. Limits absent from the
// metadata mirror llama.cpp mtmd (tools/mtmd/mtmd-model.cpp and mtmd-image.cpp) so GGUF pairs
// preprocess media as llama.cpp does; they can differ from the Hugging Face processor defaults.
Configs gguf_configs(const std::string& architecture,
                     const std::string& projector,
                     const MmprojMetadata& meta,
                     const std::shared_ptr<ov::Model>& language,
                     const OVModelPtrMap& vlm_models) {
    Configs c;
    c.config["hidden_size"] = language->input("inputs_embeds").get_partial_shape()[2].get_length();
    const auto patch = meta.integer("clip.vision.patch_size");
    c.config["vision_config"]["patch_size"] = patch;
    c.image["patch_size"] = patch;
    c.image["image_mean"] = meta.floats("clip.vision.image_mean");
    const auto image_std = meta.floats("clip.vision.image_std");
    OPENVINO_ASSERT(image_std.size() == 3 &&
                        std::all_of(image_std.begin(), image_std.end(), [](float value) {
                            return std::isfinite(value) && value > 0.0f;
                        }),
                    "GGUF mmproj image_std must contain three finite positive values");
    c.image["image_std"] = image_std;
    if (architecture == "gemma4" && meta.has("audio.projector") && meta.text("audio.projector") == "gemma4a")
        c.processor["feature_extractor"]["feature_size"] = meta.integer("clip.audio.num_mel_bins");
    if (is_clip_projector(projector)) {
        const auto size = meta.integer("clip.vision.image_size");
        OPENVINO_ASSERT(size > 0 && patch > 0 && size % patch == 0,
                        "GGUF LLaVA and InternVL image size must be a positive patch multiple");
        c.config["model_type"] = projector == "mlp" ? "llava" : "internvl_chat";
        c.config["vision_config"]["image_size"] = size;
        c.image["crop_size"] = {{"height", size}, {"width", size}};
        c.image["size"]["shortest_edge"] = size;
        c.video = c.image;
        return c;
    }
    if (architecture == "gemma3") {
        const auto size = meta.integer("clip.vision.image_size");
        c.config["model_type"] = "gemma3";
        c.image["size"] = {{"height", size}, {"width", size}};
        c.video = c.image;
        return c;
    }
    if (architecture == "gemma4") {
        const bool unified = projector == "gemma4uv";
        c.config["model_type"] = unified ? "gemma4_unified" : "gemma4";
        if (const auto per_layer = vlm_models.find("text_embeddings_per_layer"); per_layer != vlm_models.end())
            c.config["text_config"]["hidden_size_per_layer_input"] =
                per_layer->second->output().get_partial_shape()[3].get_length();
        if (utils::has_input(language, "token_type_ids"))
            c.config["text_config"]["use_bidirectional_attention"] = "vision";
        c.image["pooling_kernel_size"] = meta.integer("clip.vision.projector.scale_factor", 3);
        // mtmd PROJECTOR_TYPE_GEMMA4V: set_limit_image_tokens(70, 1120); Hugging Face defaults to 280.
        c.image["max_soft_tokens"] = 1120;
        c.unsampled_video_from_image();
        return c;
    }
    const auto merge = meta.integer("vision.merge");
    c.image["merge_size"] = merge;
    if (architecture == "lfm3") {
        c.config["model_type"] = "lfm3_vl";
        c.image["temporal_patch_size"] = meta.integer("vision.temporal_patch_size");
        // Required by mtmd PROJECTOR_TYPE_LFM3VL; the converter writes the processor values.
        const auto min_pixels = meta.integer("clip.vision.image_min_pixels");
        const auto max_pixels = meta.integer("clip.vision.image_max_pixels");
        OPENVINO_ASSERT(min_pixels > 0 && max_pixels >= min_pixels,
                        "GGUF LFM3 image pixel limits must be positive and ordered");
        c.image["min_pixels"] = min_pixels;
        c.image["max_pixels"] = max_pixels;
        c.unsampled_video_from_image();
        // Lfm3VlVideoProcessor size, as in mtmd get_video_frame_size.
        c.video["min_pixels"] = 4096;
        c.video["max_pixels"] = 25165824;
        return c;
    }
    if (architecture == "muse-glimmer") {
        c.config["model_type"] = "muse_glimmer";
        const bool frame_pairs = projector == "muse-glimmer-1.5";
        // 1.0 GGUF collapses HF's two-frame patch kernel; 1.5 keeps both temporal slabs.
        c.image["temporal_patch_size"] = frame_pairs ? 2 : 1;
        // mtmd PROJECTOR_TYPE_MUSE_GLIMMER(_1_5): set_limit_image_tokens(1, 4096).
        c.image["max_image_tokens"] = 4096;
        c.unsampled_video_from_image();
        if (frame_pairs) {
            // mtmd 1.5 video: 2x2 frame pooling, 256 tokens per frame pair.
            c.video["pool_size"] = 2;
            c.video["max_video_frame_tokens"] = 256;
        } else {
            c.video["max_video_frame_tokens"] = 4096;
        }
        return c;
    }
    const bool qwen3vl = architecture == "qwen3vl" || architecture == "qwen3vlmoe";
    c.config["model_type"] = qwen3vl ? "qwen3_vl" : architecture == "qwen35moe" ? "qwen3_5_moe" : "qwen3_5";
    if (qwen3vl) {
        const auto shape =
            vlm_models.at("vision_embeddings_merger")->output("deepstack_feature_lists").get_partial_shape();
        OPENVINO_ASSERT(shape.rank().is_static() && shape.rank().get_length() == 3 && shape[0].is_static() &&
                            shape[0].get_length() > 0,
                        "Qwen3-VL requires a static positive DeepStack layer count");
        c.config["vision_config"]["deepstack_visual_indexes"] =
            std::vector<size_t>(static_cast<size_t>(shape[0].get_length()), 0);
    }
    const auto side = meta.integer("clip.vision.image_size") / patch;
    c.config["vision_config"]["num_position_embeddings"] = side * side;
    c.image["temporal_patch_size"] = 2;
    // mtmd PROJECTOR_TYPE_QWEN3VL: set_limit_image_tokens(8, 4096); metadata may override the minimum.
    const auto merged_patch = patch * merge;
    const auto min_pixels = meta.integer("clip.vision.image_min_pixels", 8 * merged_patch * merged_patch);
    const auto max_pixels = 4096 * merged_patch * merged_patch;
    OPENVINO_ASSERT(min_pixels > 0 && min_pixels <= max_pixels,
                    "GGUF image pixel limits must satisfy 0 < min_pixels <= max_pixels; got ",
                    min_pixels,
                    " and ",
                    max_pixels);
    c.image["min_pixels"] = min_pixels;
    c.image["max_pixels"] = max_pixels;
    c.unsampled_video_from_image();
    return c;
}
}  // namespace

void validate_gguf_clip_language(const std::shared_ptr<ov::Model>& model) {
    const auto positions = model->input("position_ids");
    OPENVINO_ASSERT(positions.get_element_type() == ov::element::i64 && positions.get_partial_shape().rank() == 2,
                    "GGUF LLaVA and InternVL require rank-2 int64 language position_ids [batch, tokens]");
    for (const auto& input : model->inputs()) {
        const auto& names = input.get_names();
        OPENVINO_ASSERT(names.count("inputs_embeds") || names.count("attention_mask") || names.count("position_ids") ||
                            names.count("beam_idx"),
                        "GGUF LLaVA and InternVL do not support additional language input ",
                        input.get_any_name());
    }
}

void validate_gguf_multimodal_dimensions(const std::shared_ptr<ov::Model>& language, const OVModelPtrMap& models) {
    const auto& inputs_shape = language->input("inputs_embeds").get_partial_shape();
    OPENVINO_ASSERT(inputs_shape.rank().is_static() && inputs_shape.rank().get_length() == 3 &&
                        inputs_shape[2].is_static() && inputs_shape[2].get_length() > 0,
                    "GGUF language inputs_embeds requires a static positive hidden size");
    const auto hidden_size = inputs_shape[2].get_length();
    const auto check_width = [&](const ov::Output<const ov::Node>& output, const std::string& role) {
        const auto& shape = output.get_partial_shape();
        OPENVINO_ASSERT(shape.rank().is_static() && shape.rank().get_length() >= 2,
                        "GGUF ",
                        role,
                        " requires an embedding output with static rank");
        const auto& width = shape[shape.rank().get_length() - 1];
        OPENVINO_ASSERT(width.is_static() && width.get_length() == hidden_size,
                        "GGUF ",
                        role,
                        " embedding width ",
                        width,
                        " does not match language inputs_embeds hidden size ",
                        hidden_size);
    };
    check_width(models.at("text_embeddings")->output(0), "text_embeddings");
    const auto merger = models.find("vision_embeddings_merger");
    const auto& vision = merger != models.end() ? merger->second : models.at("vision_embeddings");
    for (const auto& output : vision->outputs())
        check_width(output, merger != models.end() ? "vision_embeddings_merger" : "vision_embeddings");
    if (const auto audio = models.find("audio_embeddings"); audio != models.end())
        check_width(audio->second->output(0), "audio_embeddings");

    const auto per_layer = models.find("text_embeddings_per_layer");
    OPENVINO_ASSERT((per_layer != models.end()) == utils::has_input(language, "per_layer_inputs"),
                    "GGUF per-layer embeddings must match language per_layer_inputs presence");
    if (per_layer != models.end()) {
        const auto& expected = language->input("per_layer_inputs").get_partial_shape();
        const auto& actual = per_layer->second->output(0).get_partial_shape();
        OPENVINO_ASSERT(expected.rank().is_static() && expected.rank().get_length() == 4 && actual.rank().is_static() &&
                            actual.rank().get_length() == 4,
                        "GGUF per-layer embeddings require rank 4 [batch, tokens, layers, width]");
        for (size_t axis : {2, 3})
            OPENVINO_ASSERT(expected[axis].is_static() && expected[axis].get_length() > 0 && actual[axis].is_static() &&
                                actual[axis] == expected[axis],
                            "GGUF text_embeddings_per_layer shape ",
                            actual,
                            " does not match language per_layer_inputs shape ",
                            expected);
    }
}

GGUFMultimodalModels read_gguf_multimodal(const std::filesystem::path& language, ov::AnyMap& properties) {
    // The draft is resolved by the continuous batching backend, which supports DFlash drafts.
    std::optional<ov::Any> draft_model;
    if (const auto draft = properties.find(utils::DRAFT_MODEL_ARG_NAME); draft != properties.end()) {
        draft_model = draft->second;
        properties.erase(draft);
    }
    const auto it = properties.find(mmproj_path.name());
    OPENVINO_ASSERT(it != properties.end(), "A language GGUF requires mmproj_path for VLMPipeline");
    std::string mmproj;
    if (it->second.is<std::filesystem::path>()) {
        mmproj = it->second.as<std::filesystem::path>().string();
    } else {
        OPENVINO_ASSERT(it->second.is<std::string>(), "mmproj_path must be a string or filesystem path");
        mmproj = it->second.as<std::string>();
    }
    properties.erase(it);
    auto gguf_properties = gguf_utils::extract_gguf_properties(properties);
    OPENVINO_ASSERT(!gguf_properties.legacy_reader.value_or(false),
                    "GGUF multimodal generation requires GGUF_READER=FRONTEND");
    OPENVINO_ASSERT(!gguf_properties.enable_save_ov_model,
                    "enable_save_ov_model is not supported for GGUF VLMPipeline because it does not create a "
                    "reloadable VLM model directory");
    properties = std::move(gguf_properties.rest);
    utils::clear_false_prompt_lookup_from_config(properties);
    utils::validate_vlm_model_properties(properties);
    if (draft_model)
        properties[utils::DRAFT_MODEL_ARG_NAME] = *draft_model;

    namespace gguf = ov::frontend::gguf;
    GGUFMultimodalModels result;
    const auto frontend_extensions = utils::extract_extensions_to_core(properties, true);
    ov::frontend::FrontEndManager frontend_manager;
    auto language_frontend = load_gguf_frontend(frontend_manager, frontend_extensions);
    const auto language_path = language.string();
    auto language_models = convert_gguf_with_frontend(*language_frontend,
                                                      language_path,
                                                      {gguf::pass::AdaptToGenAI::InputMode::EMBEDS_TO_LOGITS});
    auto language_model = get_gguf_language_model(language_models, language_path);
    language_model->set_rt_info(ov::element::f16, {"runtime_options", ov::hint::kv_cache_precision.name()});
    auto tokenizer_metadata = take_gguf_tokenizer_metadata(language_model);
    result.stop_token_ids = gguf_stop_token_ids(tokenizer_metadata);
    auto projector_frontend = load_gguf_frontend(frontend_manager, frontend_extensions);
    auto combined = projector_frontend->convert(projector_frontend->load(mmproj));
    const MmprojMetadata meta(combined);
    const auto architecture = language_model->get_rt_info<std::string>("gguf_architecture");
    const auto projector = meta.text("vision.projector");
    OPENVINO_ASSERT(is_supported_gguf_language_projector(architecture, projector, meta.has("audio.projector")),
                    "Unsupported GGUF language/projector pair: ",
                    architecture,
                    " / ",
                    projector);
    const bool clip = is_clip_projector(projector);
    const bool gemma4 = is_gemma4_pair(architecture, projector);
    std::optional<size_t> image_token_id;
    if (projector == "mlp") {
        if (const auto it = tokenizer_metadata.find("add_eos_token"); it != tokenizer_metadata.end()) {
            const auto flag = it->second.as<ov::Tensor>();
            OPENVINO_ASSERT(flag.get_element_type() == ov::element::boolean && flag.get_size() == 1,
                            "GGUF LLaVA add_eos_token must be a single boolean value");
        }
        const auto aspect_ratio =
            meta.has("clip.vision.image_aspect_ratio") ? meta.text("clip.vision.image_aspect_ratio") : "square";
        OPENVINO_ASSERT(!meta.has("clip.vision.image_grid_pinpoints") &&
                            !meta.has("clip.vision.image_crop_resolution") &&
                            !meta.has("clip.vision.image_split_resolution") &&
                            (!meta.has("clip.vision.mm_patch_merge_type") ||
                             meta.text("clip.vision.mm_patch_merge_type") == "flat") &&
                            aspect_ratio == "square",
                        "Unsupported GGUF LLaVA variant: only fixed-resolution LLaVA 1.5 is supported; "
                        "LLaVA Next, any-resolution image inputs and image padding are not supported");
        if (const auto it = tokenizer_metadata.find("unknown_token_id"); it != tokenizer_metadata.end()) {
            const auto unknown = it->second.as<ov::Tensor>();
            OPENVINO_ASSERT(unknown.get_element_type() == ov::element::u32 && unknown.get_size() == 1,
                            "GGUF LLaVA unknown_token_id must be a single uint32 value");
            const auto image_padding_id = unknown.data<const uint32_t>()[0];
            OPENVINO_ASSERT(image_padding_id < tokenizer_metadata.at("tokens").as<std::vector<std::string>>().size(),
                            "GGUF LLaVA unknown_token_id is outside the vocabulary");
        } else {
            const auto token_types = tokenizer_metadata.at("token_type").as<ov::Tensor>();
            const auto end = token_types.data<const int32_t>() + token_types.get_size();
            const auto unknown = std::find(token_types.data<const int32_t>(), end, GGUF_TOKEN_UNKNOWN);
            OPENVINO_ASSERT(unknown != end, "GGUF LLaVA requires an unknown token for image padding");
        }
        image_token_id = add_gguf_image_token(tokenizer_metadata, "<image>");
    }
    if (architecture == "gemma3" && projector == "gemma3")
        image_token_id = add_gguf_image_token(tokenizer_metadata, "<image_soft_token>");
    if (projector == "internvl" && !tokenizer_metadata.count("eos_token_id")) {
        OPENVINO_ASSERT(!result.stop_token_ids.empty(), "GGUF InternVL requires an EOS or end-of-generation token");
        ov::Tensor eos(ov::element::u32, {});
        eos.data<uint32_t>()[0] = static_cast<uint32_t>(*result.stop_token_ids.begin());
        tokenizer_metadata["eos_token_id"] = eos;
    }
    if (image_token_id)
        extend_gguf_language_logits_for_token(language_model, *image_token_id);
    result.tokenizer = GGUFTokenizer(GGUFTokenizerParameters(std::move(tokenizer_metadata)), properties);
    if (clip)
        validate_gguf_clip_language(language_model);

    auto encoders = gguf::adapt_to_genai(combined);
    combined.reset();

    OVModelPtrMap vlm;
    for (auto& [name, model] : encoders) {
        if (name.rfind("vision_embeddings", 0) == 0)
            vlm[name] = std::move(model);
    }
    if (gemma4 && meta.has("audio.projector")) {
        // The vision projector selects the audio preprocessing: gemma4uv uses raw audio, gemma4v mel features.
        const auto audio_projector = meta.text("audio.projector");
        OPENVINO_ASSERT(projector == "gemma4uv"
                            ? audio_projector == "gemma4ua"
                            : audio_projector == "gemma4a" && meta.integer("clip.audio.num_mel_bins") == 128,
                        "Unsupported GGUF Gemma4 audio configuration: vision projector ",
                        projector,
                        " cannot be paired with audio projector ",
                        audio_projector);
        vlm["audio_embeddings"] = encoders.at("audio_embeddings");
    }
    vlm["text_embeddings"] = language_models.at("text_embeddings");
    if (image_token_id)
        map_gguf_image_token_for_embeddings(vlm["text_embeddings"], *image_token_id);
    if (const auto it = language_models.find("text_embeddings_per_layer"); it != language_models.end())
        vlm["text_embeddings_per_layer"] = it->second;

    validate_gguf_multimodal_dimensions(language_model, vlm);
    auto configs = gguf_configs(architecture, projector, meta, language_model, vlm);
    const auto placeholder_id = [&](const std::string& token, const char* error) {
        const auto ids = result.tokenizer.encode(token, add_special_tokens(false)).input_ids;
        OPENVINO_ASSERT(ids.get_size() == 1, error);
        return ids.data<const int64_t>()[0];
    };
    if (architecture == "lfm3") {
        const char* error = "GGUF LFM3 requires single-token image and video placeholders";
        configs.config["image_token_id"] = placeholder_id(VLMConfig{}.image_token, error);
        configs.config["video_token_id"] = placeholder_id(VLMConfig{}.video_token, error);
    }
    if (vlm.find("audio_embeddings") != vlm.end())
        configs.config["audio_token_id"] =
            placeholder_id(VLMConfig{}.audio_token, "GGUF Gemma4 requires a single audio placeholder token");
    vlm["language"] = std::move(language_model);
    TemporaryDirectory config_dir("openvino_genai_vlm_");
    configs.write(config_dir.path());
    result.source = std::make_unique<VLMModelPtrMapSource>(std::move(vlm), std::move(config_dir));
    return result;
}
}  // namespace ov::genai

// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "bagel/pipeline.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <nlohmann/json.hpp>
#include <numeric>
#include <random>
#include <set>
#include <tuple>

#include "bagel/npu/npu_config.hpp"
#include "openvino/genai/tokenizer.hpp"
#include "openvino/runtime/core.hpp"
#include "utils.hpp"
#include "visual_language/clip.hpp"

namespace ov::genai {
namespace {

using Clock = std::chrono::steady_clock;

float ms_since(Clock::time_point t0) {
    return std::chrono::duration<float, std::milli>(Clock::now() - t0).count();
}

// numpy.random.RandomState(seed).randn: MT19937 with the legacy polar Box-Muller transform
class NumpyRandomState {
public:
    explicit NumpyRandomState(uint32_t seed) : m_mt(seed) {}

    double gauss() {
        if (m_has_gauss) {
            m_has_gauss = false;
            return m_gauss;
        }
        double x1, x2, r2;
        do {
            x1 = 2.0 * next_double() - 1.0;
            x2 = 2.0 * next_double() - 1.0;
            r2 = x1 * x1 + x2 * x2;
        } while (r2 >= 1.0 || r2 == 0.0);
        const double f = std::sqrt(-2.0 * std::log(r2) / r2);
        m_gauss = f * x1;
        m_has_gauss = true;
        return f * x2;
    }

private:
    double next_double() {
        const uint32_t a = m_mt() >> 5;
        const uint32_t b = m_mt() >> 6;
        return (a * 67108864.0 + b) / 9007199254740992.0;
    }

    std::mt19937 m_mt;
    bool m_has_gauss = false;
    double m_gauss = 0.0;
};

// Python round(): half to even
int py_round(double v) {
    return static_cast<int>(std::nearbyint(v));
}

// BAGEL ImageTransform: MaxLongEdgeMinShortEdgeResize (bicubic), then ToTensor and Normalize(0.5, 0.5)
struct ImageTransform {
    int max_size;
    int min_size;
    int stride;
    double max_pixels;

    int make_divisible(int v) const {
        return std::max(stride, py_round(static_cast<double>(v) / stride) * stride);
    }

    std::pair<int, int> apply_scale(int w, int h, double scale) const {
        return {make_divisible(py_round(w * scale)), make_divisible(py_round(h * scale))};
    }

    clip_image_u8 resize(const clip_image_u8& src) const {
        const int w = src.nx, h = src.ny;
        double scale = std::min(static_cast<double>(max_size) / std::max(w, h), 1.0);
        scale = std::max(scale, static_cast<double>(min_size) / std::min(w, h));
        auto [nw, nh] = apply_scale(w, h, scale);
        if (static_cast<double>(nw) * nh > max_pixels) {
            std::tie(nw, nh) = apply_scale(nw, nh, max_pixels / (static_cast<double>(nw) * nh));
        }
        if (std::max(nw, nh) > max_size) {
            std::tie(nw, nh) = apply_scale(nw, nh, static_cast<double>(max_size) / std::max(nw, nh));
        }
        clip_image_u8 dst;
        bicubic_resize(src, dst, nw, nh);
        return dst;
    }
};

clip_image_u8 to_clip_image(const ov::Tensor& image) {
    const auto& shape = image.get_shape();
    OPENVINO_ASSERT(image.get_element_type() == ov::element::u8 &&
                        (shape.size() == 3 || (shape.size() == 4 && shape[0] == 1)) && shape.back() == 3,
                    "BAGEL expects a u8 RGB image with [1, H, W, 3] or [H, W, 3] layout");
    const int h = static_cast<int>(shape[shape.size() - 3]);
    const int w = static_cast<int>(shape[shape.size() - 2]);
    OPENVINO_ASSERT(h > 0 && w > 0, "BAGEL expects a non-empty image");
    ov::Tensor dense = image;
    if (!image.is_continuous()) {
        dense = ov::Tensor(image.get_element_type(), shape);
        image.copy_to(dense);
    }
    return {w, h, {dense.data<uint8_t>(), dense.data<uint8_t>() + dense.get_size()}};
}

// BagelImageProcessor image_mean / image_std; both ViT and VAE inputs use them
struct ImageNormalization {
    std::array<float, 3> mean{0.5f, 0.5f, 0.5f};
    std::array<float, 3> stddev{0.5f, 0.5f, 0.5f};
};

// [3, H, W] f32, (pixel / 255 - mean) / std per channel
ov::Tensor to_normalized_tensor(const clip_image_u8& img, const ImageNormalization& normalization) {
    ov::Tensor out(ov::element::f32, {3, static_cast<size_t>(img.ny), static_cast<size_t>(img.nx)});
    float* o = out.data<float>();
    const size_t plane = static_cast<size_t>(img.ny) * img.nx;
    for (size_t i = 0; i < plane; ++i) {
        for (size_t c = 0; c < 3; ++c) {
            o[c * plane + i] =
                (static_cast<float>(img.buf[i * 3 + c]) / 255.0f - normalization.mean[c]) / normalization.stddev[c];
        }
    }
    return out;
}

// [C, H, W] -> [(H / p) * (W / p), p * p * C] in (row, col, py, px, c) order; crops to the given grid
ov::Tensor patchify(const float* src, size_t c, size_t h, size_t w, size_t p, size_t grid_h, size_t grid_w) {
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

std::vector<int64_t> flat_position_ids(size_t grid_h, size_t grid_w, size_t max_per_side) {
    // position ids are row * max_per_side + column, a larger grid would alias the positions of other rows
    OPENVINO_ASSERT(grid_h <= max_per_side && grid_w <= max_per_side,
                    "BAGEL: the ViT patch grid ",
                    grid_h,
                    "x",
                    grid_w,
                    " exceeds max_num_patches_per_side ",
                    max_per_side);
    std::vector<int64_t> ids;
    ids.reserve(grid_h * grid_w);
    for (size_t r = 0; r < grid_h; ++r) {
        for (size_t c = 0; c < grid_w; ++c) {
            ids.push_back(static_cast<int64_t>(r * max_per_side + c));
        }
    }
    return ids;
}

ov::Tensor i64_tensor(const std::vector<int64_t>& values) {
    ov::Tensor t(ov::element::i64, {values.size()});
    std::copy(values.begin(), values.end(), t.data<int64_t>());
    return t;
}

std::vector<int64_t> iota_i64(int64_t begin, int64_t end) {
    std::vector<int64_t> v(static_cast<size_t>(std::max<int64_t>(end - begin, 0)));
    std::iota(v.begin(), v.end(), begin);
    return v;
}

ov::Tensor copy_tensor(const ov::Tensor& src) {
    ov::Tensor dst(src.get_element_type(), src.get_shape());
    if (src.get_size() > 0) {
        std::memcpy(dst.data(), src.data(), src.get_byte_size());
    }
    return dst;
}

ov::Tensor causal_mask(size_t q, size_t past) {
    ov::Tensor m(ov::element::f32, {1, 1, q, past + q});
    float* d = m.data<float>();
    std::fill_n(d, m.get_size(), 0.0f);
    for (size_t r = 0; r < q; ++r) {
        std::fill(d + r * (past + q) + past + r + 1, d + (r + 1) * (past + q), -std::numeric_limits<float>::infinity());
    }
    return m;
}

ov::Tensor full_mask(size_t q, size_t past) {
    ov::Tensor m(ov::element::f32, {1, 1, q, past + q});
    std::fill_n(m.data<float>(), m.get_size(), 0.0f);
    return m;
}

// Scales `guided` to at most the L2 norm of `v` (at least by min_scale), over all values or per token of `dim` values
void renorm(std::vector<float>& guided, const std::vector<float>& v, size_t dim, bool per_token, float min_scale) {
    const size_t group = per_token ? dim : v.size();
    for (size_t begin = 0; begin < v.size(); begin += group) {
        double norm_v = 0.0, norm_guided = 0.0;
        for (size_t k = begin; k < begin + group; ++k) {
            norm_v += static_cast<double>(v[k]) * v[k];
            norm_guided += static_cast<double>(guided[k]) * guided[k];
        }
        const float ratio =
            static_cast<float>(std::sqrt(norm_v)) / (static_cast<float>(std::sqrt(norm_guided)) + 1e-8f);
        const float scale = std::min(std::max(ratio, min_scale), 1.0f);
        for (size_t k = begin; k < begin + group; ++k) {
            guided[k] *= scale;
        }
    }
}

nlohmann::json read_json(const std::filesystem::path& path) {
    std::ifstream f(path);
    OPENVINO_ASSERT(f.is_open(), "Failed to open ", path.string());
    return nlohmann::json::parse(f);
}

// optimum-intel exports name the models openvino_<name>; the original BAGEL IR set uses <name> directly
std::string model_file(const std::filesystem::path& models_dir, const std::string& name) {
    return std::filesystem::exists(models_dir / ("openvino_" + name)) ? "openvino_" + name : name;
}

constexpr char CONFIG_FILE[] = "BAGEL_CONFIG_FILE";
constexpr char SPLIT_COMPILE_TIME[] = "BAGEL_SPLIT_COMPILE_TIME";

// AUTO:NPU,CPU and HETERO:NPU,... compile through their own plugins, without NPUW_BAGEL
bool is_npu_device(const std::string& device) {
    return device == "NPU" || device.rfind("NPU.", 0) == 0;
}

// NPU-only properties (NPU_*, NPUW_*) are rejected by the CPU plugin; the text embedding lookup runs on CPU on NPU
ov::AnyMap cpu_properties(const ov::AnyMap& properties) {
    ov::AnyMap out;
    for (const auto& [key, value] : properties) {
        if (key.rfind("NPU_", 0) != 0 && key.rfind("NPUW_", 0) != 0) {
            out.emplace(key, value);
        }
    }
    return out;
}

ov::Any json_property(const std::string& key, const nlohmann::json& value) {
    if (value.is_string()) {
        return value.get<std::string>();
    }
    if (value.is_boolean()) {
        return value.get<bool>();
    }
    OPENVINO_ASSERT(value.is_number(), CONFIG_FILE, ": ", key, " must be a string, a number or a boolean");
    if (value.is_number_integer()) {
        return value.get<int64_t>();
    }
    return value.get<double>();
}

// Moves BAGEL_CONFIG_FILE out of `properties`. Its top-level entries apply to all models, below the properties given
// to the pipeline; an object named after a model (language_model, vae_decoder_3img, ...) applies to that model only
std::map<std::string, ov::AnyMap> read_config_file(ov::AnyMap& properties) {
    std::map<std::string, ov::AnyMap> per_model;
    const auto it = properties.find(CONFIG_FILE);
    if (it == properties.end()) {
        return per_model;
    }
    const std::filesystem::path path = it->second.as<std::string>();
    properties.erase(it);
    const auto config = read_json(path);
    OPENVINO_ASSERT(config.is_object(), CONFIG_FILE, " must hold a JSON object: ", path.string());
    static const std::set<std::string> models{"text_embeddings",
                                              "vision_embeddings",
                                              "language_model",
                                              "vae_encoder",
                                              "vae_decoder"};
    for (const auto& [key, value] : config.items()) {
        if (!value.is_object()) {
            properties.emplace(key, json_property(key, value));
            continue;
        }
        const auto frames = key.rfind("img") == key.size() - 3 ? key.rfind('_') : std::string::npos;
        const auto model = frames != std::string::npos ? key.substr(0, frames) : key;
        OPENVINO_ASSERT(models.count(model), CONFIG_FILE, ": unknown model '", key, "' in ", path.string());
        for (const auto& [name, property] : value.items()) {
            per_model[key][name] = json_property(name, property);
        }
    }
    return per_model;
}

struct BagelConfig {
    size_t hidden, layers, kv_heads, head_dim, latent_channel, latent_patch, latent_downsample, vit_patch, vit_max_side,
        max_latent;
    int64_t bos, eos, soi, eoi;
    // BagelImageProcessor defaults; an optimum-intel export stores its own
    ImageTransform vit_transform{980, 224, 14, 14.0 * 14 * 9 * 1024};
    ImageTransform vae_transform{1024, 512, 16, 14.0 * 14 * 9 * 1024};
    ImageNormalization normalization;
};

// The image_processor entry of processor_config.json, else preprocessor_config.json: the precedence of the VLM path
void read_image_processor(const std::filesystem::path& models_dir, BagelConfig& c) {
    nlohmann::json cfg;
    bool found = false;
    if (std::filesystem::exists(models_dir / "processor_config.json")) {
        const auto processor = read_json(models_dir / "processor_config.json");
        if (processor.contains("image_processor")) {
            cfg = processor["image_processor"];
            found = true;
        }
    }
    if (!found && std::filesystem::exists(models_dir / "preprocessor_config.json")) {
        cfg = read_json(models_dir / "preprocessor_config.json");
        found = true;
    }
    if (!found) {
        return;
    }
    const double max_pixels = cfg.value("max_pixels", c.vit_transform.max_pixels);
    const auto& size = cfg.value("size", nlohmann::json::object());
    c.vit_transform = {size.value("longest_edge", c.vit_transform.max_size),
                       size.value("shortest_edge", c.vit_transform.min_size),
                       cfg.value("patch_size", c.vit_transform.stride),
                       max_pixels};
    c.vae_transform = {cfg.value("vae_max_size", c.vae_transform.max_size),
                       cfg.value("vae_min_size", c.vae_transform.min_size),
                       cfg.value("vae_stride", c.vae_transform.stride),
                       max_pixels};
    for (const auto& [key, values] :
         {std::pair{"image_mean", &c.normalization.mean}, std::pair{"image_std", &c.normalization.stddev}}) {
        if (!cfg.contains(key)) {
            continue;
        }
        const auto parsed = cfg.at(key).get<std::vector<float>>();
        OPENVINO_ASSERT(parsed.size() == 3, "BAGEL: image processor ", key, " must have 3 values, got ", parsed.size());
        std::copy(parsed.begin(), parsed.end(), values->begin());
    }
    for (size_t i = 0; i < 3; ++i) {
        OPENVINO_ASSERT(std::isfinite(c.normalization.mean[i]) && std::isfinite(c.normalization.stddev[i]) &&
                            c.normalization.stddev[i] > 0.0f,
                        "BAGEL: image processor image_mean must be finite and image_std finite and positive");
    }
}

// Image generation parameters are checked before any model call
void validate(const BagelImageGenerationConfig& config) {
    OPENVINO_ASSERT(config.num_inference_steps >= 2,
                    "num_inference_steps must be at least 2, got ",
                    config.num_inference_steps);
    OPENVINO_ASSERT(std::isfinite(config.timestep_shift) && config.timestep_shift > 0.0f,
                    "timestep_shift must be finite and positive, got ",
                    config.timestep_shift);
    OPENVINO_ASSERT(std::isfinite(config.cfg_text_scale) && config.cfg_text_scale >= 1.0f,
                    "cfg_text_scale must be finite and at least 1.0, got ",
                    config.cfg_text_scale);
    OPENVINO_ASSERT(std::isfinite(config.cfg_img_scale) && config.cfg_img_scale >= 1.0f,
                    "cfg_img_scale must be finite and at least 1.0, got ",
                    config.cfg_img_scale);
    OPENVINO_ASSERT(std::isfinite(config.cfg_renorm_min) && config.cfg_renorm_min >= 0.0f,
                    "cfg_renorm_min must be finite and at least 0.0, got ",
                    config.cfg_renorm_min);
    if (config.cfg_interval) {
        const auto [low, high] = *config.cfg_interval;
        OPENVINO_ASSERT(std::isfinite(low) && std::isfinite(high) && low >= 0.0f && high <= 1.0f && low <= high,
                        "cfg_interval must be (low, high) within [0, 1], got (",
                        low,
                        ", ",
                        high,
                        ")");
    }
    if (config.cfg_renorm_type) {
        const auto& type = *config.cfg_renorm_type;
        OPENVINO_ASSERT(type == "global" || type == "channel" || type == "text_channel",
                        "cfg_renorm_type must be global, channel or text_channel, got ",
                        type);
    }
}

// Guidance defaults of BAGEL's inferencer for text-to-image and for image editing (also used for frames)
struct GuidanceDefaults {
    std::pair<float, float> interval;
    const char* renorm_type;
};
constexpr GuidanceDefaults T2I_GUIDANCE{{0.4f, 1.0f}, "global"};
constexpr GuidanceDefaults EDIT_GUIDANCE{{0.0f, 1.0f}, "text_channel"};

// {"Frame 1 (t-2):", "Frame 2 (t-1):", "Frame 3 (t, current):"} for 3 frames, as the original OpenVINO BAGEL world
// model demo
std::vector<std::string> default_frame_labels(size_t num_frames) {
    std::vector<std::string> labels;
    for (size_t i = 1; i <= num_frames; ++i) {
        labels.push_back("Frame " + std::to_string(i) +
                         (i == num_frames ? " (t, current):" : " (t-" + std::to_string(num_frames - i) + "):"));
    }
    return labels;
}

// Sizes from the model files are used as divisors, strides and allocation sizes
void validate(const BagelConfig& c) {
    OPENVINO_ASSERT(c.hidden > 0 && c.layers > 0 && c.kv_heads > 0 && c.head_dim > 0,
                    "BAGEL language model sizes must be positive");
    OPENVINO_ASSERT(c.latent_channel > 0 && c.latent_patch > 0 && c.latent_downsample > 0 && c.max_latent > 0,
                    "BAGEL latent sizes must be positive");
    OPENVINO_ASSERT(c.vit_patch > 0 && c.vit_max_side > 0, "BAGEL vision sizes must be positive");
    for (const auto* t : {&c.vit_transform, &c.vae_transform}) {
        OPENVINO_ASSERT(t->stride > 0 && t->min_size > 0 && t->max_size >= t->min_size && t->max_pixels > 0,
                        "BAGEL image processor sizes must be positive, with max_size >= min_size");
    }
}

// A dimension is read as an integer before any conversion, so that a negative value cannot wrap around to a huge size_t
size_t dimension(const nlohmann::json& object, const char* key) {
    constexpr uint64_t MAX_DIMENSION = uint64_t{1} << 20;
    const auto& value = object.at(key);
    OPENVINO_ASSERT(value.is_number_unsigned() && value.get<uint64_t>() <= MAX_DIMENSION,
                    "BAGEL config: ",
                    key,
                    " must be an integer between 0 and ",
                    MAX_DIMENSION,
                    ", got ",
                    value.dump());
    return static_cast<size_t>(value.get<uint64_t>());
}

// bagel_ov_config.json of the original IR set, or the Hugging Face config.json of an optimum-intel export
BagelConfig read_bagel_config(const std::filesystem::path& models_dir) {
    BagelConfig c;
    if (std::filesystem::exists(models_dir / "bagel_ov_config.json")) {
        const auto cfg = read_json(models_dir / "bagel_ov_config.json");
        const auto& ids = cfg.at("new_token_ids");
        c = {dimension(cfg, "hidden_size"),
             dimension(cfg, "num_layers"),
             dimension(cfg, "num_kv_heads"),
             dimension(cfg, "head_dim"),
             dimension(cfg, "latent_channel"),
             dimension(cfg, "latent_patch_size"),
             dimension(cfg, "latent_downsample"),
             dimension(cfg, "vit_patch_size"),
             dimension(cfg, "vit_max_num_patch_per_side"),
             dimension(cfg, "max_latent_size"),
             ids.at("bos_token_id").get<int64_t>(),
             ids.at("eos_token_id").get<int64_t>(),
             ids.at("start_of_image").get<int64_t>(),
             ids.at("end_of_image").get<int64_t>()};
        validate(c);
        return c;
    }
    const auto cfg = read_json(models_dir / "config.json");
    OPENVINO_ASSERT(cfg.value("model_type", "") == "bagel",
                    "Expected a BAGEL model, got model_type '",
                    cfg.value("model_type", ""),
                    "' in ",
                    (models_dir / "config.json").string());
    const auto& text = cfg.at("text_config");
    const auto& vision = cfg.at("vision_config");
    const auto& vae = cfg.at("vae_config");
    const auto hidden = dimension(text, "hidden_size");
    const bool has_head_dim = text.contains("head_dim") && !text.at("head_dim").is_null();
    const auto num_heads = has_head_dim ? size_t{1} : dimension(text, "num_attention_heads");
    OPENVINO_ASSERT(num_heads > 0, "text_config.num_attention_heads must be positive");
    const auto head_dim = has_head_dim ? dimension(text, "head_dim") : hidden / num_heads;
    const auto latent_patch = dimension(cfg, "latent_patch_size");
    const auto num_resolutions = vae.at("channel_multiplier").size();
    OPENVINO_ASSERT(num_resolutions > 0 && num_resolutions < 16,
                    "vae_config.channel_multiplier must have 1..15 entries, got ",
                    num_resolutions);
    const size_t vae_downsample = size_t{1} << (num_resolutions - 1);
    // <|im_start|> / <|im_end|> wrap every prompt; the converted checkpoint stores them as bos / eos
    const auto generation = read_json(models_dir / "generation_config.json");
    c = {hidden,
         dimension(text, "num_hidden_layers"),
         dimension(text, "num_key_value_heads"),
         head_dim,
         dimension(vae, "latent_channels"),
         latent_patch,
         vae_downsample * latent_patch,
         dimension(vision, "patch_size"),
         dimension(vision, "max_num_patches_per_side"),
         dimension(cfg, "max_latent_size"),
         generation.at("bos_token_id").get<int64_t>(),
         generation.at("eos_token_id").get<int64_t>(),
         cfg.at("start_of_image_token_id").get<int64_t>(),
         cfg.at("end_of_image_token_id").get<int64_t>()};
    read_image_processor(models_dir, c);
    validate(c);
    return c;
}

}  // namespace

class BagelEngine::Impl {
public:
    Impl(const std::filesystem::path& models_dir, const std::string& device, const ov::AnyMap& properties)
        : m_npu(is_npu_device(device)),
          m_models_dir(models_dir),
          m_device(device),
          m_tokenizer(models_dir) {
        const auto cfg = read_bagel_config(models_dir);
        m_hidden = cfg.hidden;
        m_layers = cfg.layers;
        m_kv_heads = cfg.kv_heads;
        m_head_dim = cfg.head_dim;
        m_latent_channel = cfg.latent_channel;
        m_latent_patch = cfg.latent_patch;
        m_latent_downsample = cfg.latent_downsample;
        m_vit_patch = cfg.vit_patch;
        m_vit_max_side = cfg.vit_max_side;
        m_max_latent = cfg.max_latent;
        m_bos = cfg.bos;
        m_eos = cfg.eos;
        m_soi = cfg.soi;
        m_eoi = cfg.eoi;
        m_vit_transform = cfg.vit_transform;
        m_vae_transform = cfg.vae_transform;
        m_normalization = cfg.normalization;

        auto& core = utils::singleton_core();
        auto properties_ = properties;
        if (const auto split = properties_.find(SPLIT_COMPILE_TIME); split != properties_.end()) {
            m_split_compile_time = split->second.as<bool>();
            properties_.erase(split);
        }
        for (const auto& [key, value] : properties_) {
            m_caller_properties.insert(key);
        }
        m_model_properties = read_config_file(properties_);
        if (m_npu) {
            auto lm_properties = properties_;
            for (const auto& [key, value] : m_model_properties["language_model"]) {
                if (!m_caller_properties.count(key)) {
                    lm_properties[key] = value;
                }
            }
            m_user_kv_buckets = lm_properties.count("NPUW_BAGEL_KV_BUCKETS") > 0;
            m_npu_variants = bagel::npu::VariantNames(core, device, lm_properties);
        }
        // the text embedding lookup stays on CPU on NPU, like in the GenAI VLMs
        m_config = m_npu ? bagel::npu::compile_properties(properties_) : properties_;
        const auto& config = m_config;
        m_text_emb = m_npu ? compile("text_embeddings_model.xml", "CPU", cpu_properties(properties_))
                           : compile("text_embeddings_model.xml", device, properties_);
        ov::AnyMap lm_config = config;
        if (device.find("GPU") != std::string::npos) {
            // BAGEL's outlier activations break GPU dynamic quantization of compressed weights (INT4 rel err 0.4)
            lm_config.emplace(ov::hint::dynamic_quantization_group_size.name(), uint64_t{0});
        }
        // a VLMPipeline export keeps the understanding-only language model next to the denoising transformer
        const bool split = std::filesystem::exists(models_dir / "openvino_transformer_model.xml");
        // NPUW_BAGEL already leaves the logits out of the variants that do not decode
        m_lm = compile(split ? "transformer_model.xml" : "language_model.xml",
                       device,
                       lm_config,
                       "language_model",
                       !m_npu);
        m_text_emb_rank = m_text_emb.get_compiled_model().input().get_partial_shape().size();
        m_vae_dec = compile("vae_decoder_model.xml", device, config);
        // exports before the dynamic decoder batch decode one image per call; on NPU (driver 1.38) a batched VAE
        // decoder returns NaN for all but the first image, so NPU also decodes one image per call
        m_batched_decode = !m_npu && m_vae_dec.get_compiled_model().input().get_partial_shape()[0].is_dynamic();
        // the image-block boundary embeddings are the same for every call
        load_soi_eoi();
    }

    // Shares the compiled models of `other` with infer requests of its own, so the clone keeps no state of `other`
    explicit Impl(const Impl& other)
        : m_npu(other.m_npu),
          m_batched_decode(other.m_batched_decode),
          m_text_emb_rank(other.m_text_emb_rank),
          m_models_dir(other.m_models_dir),
          m_device(other.m_device),
          m_config(other.m_config),
          m_caller_properties(other.m_caller_properties),
          m_model_properties(other.m_model_properties),
          m_tokenizer(other.m_tokenizer),
          m_text_emb(new_request(other.m_text_emb)),
          m_lm(new_request(other.m_lm)),
          m_vae_dec(new_request(other.m_vae_dec)),
          m_compiled(other.m_compiled),
          m_vit_model(other.m_vit_model),
          m_vae_enc_model(other.m_vae_enc_model),
          m_npu_variants(other.m_npu_variants),
          m_vit_transform(other.m_vit_transform),
          m_vae_transform(other.m_vae_transform),
          m_normalization(other.m_normalization),
          m_soi_emb(other.m_soi_emb),
          m_eoi_emb(other.m_eoi_emb),
          m_hidden(other.m_hidden),
          m_layers(other.m_layers),
          m_kv_heads(other.m_kv_heads),
          m_head_dim(other.m_head_dim),
          m_latent_channel(other.m_latent_channel),
          m_latent_patch(other.m_latent_patch),
          m_latent_downsample(other.m_latent_downsample),
          m_vit_patch(other.m_vit_patch),
          m_vit_max_side(other.m_vit_max_side),
          m_max_latent(other.m_max_latent),
          m_bos(other.m_bos),
          m_eos(other.m_eos),
          m_soi(other.m_soi),
          m_eoi(other.m_eoi),
          m_split_compile_time(other.m_split_compile_time),
          m_user_kv_buckets(other.m_user_kv_buckets),
          m_kv_state(other.m_kv_state) {
        for (const auto& [file, request] : other.m_frames_models) {
            m_frames_models.emplace(file,
                                    request ? std::optional<ov::InferRequest>(new_request(*request)) : std::nullopt);
        }
    }

    size_t text_tokens(const std::string& text) {
        return m_tokenizer.encode(text).input_ids.get_size() + 2;
    }

    // Sets a tight 2-bucket KV schedule ("256,<aligned max_kv>") unless the caller explicitly configured
    // NPUW_BAGEL_KV_BUCKETS, avoiding both intermediate-bucket recompiles and over-padding. Pipelines cloned from this
    // one share the compiled model, so the schedule only grows: a smaller call never takes away the sizes another
    // generation is running with.
    void set_auto_kv_buckets(size_t max_kv) {
        if (!m_npu || m_user_kv_buckets) {
            return;
        }
        const size_t top = bagel::npu::aligned_kv_top(max_kv);
        std::lock_guard<std::mutex> lock(m_kv_state->mutex);
        if (top > m_kv_state->top) {
            const std::string buckets = bagel::npu::kv_buckets_for(top);
            try {
                m_lm.get_compiled_model().set_property({{"NPUW_BAGEL_KV_BUCKETS", buckets}});
            } catch (const ov::Exception&) {
                // Older NPU plugin builds that don't accept runtime NPUW_BAGEL_KV_BUCKETS updates keep their defaults
                return;
            }
            m_kv_state->top = top;
            m_kv_state->buckets = buckets;
        }
        m_npu_variants.set_kv_buckets(m_kv_state->buckets);
    }

    ov::Tensor generate_image(const std::string& prompt, const BagelImageGenerationConfig& config) {
        validate(config);
        set_auto_kv_buckets(text_tokens(prompt));
        const size_t default_size = std::min<size_t>(512 / m_latent_downsample, m_max_latent) * m_latent_downsample;
        const size_t height = config.height ? config.height : default_size;
        const size_t width = config.width ? config.width : default_size;
        for (const size_t size : {height, width}) {
            OPENVINO_ASSERT(size % m_latent_downsample == 0 && size / m_latent_downsample <= m_max_latent,
                            "height and width must be multiples of ",
                            m_latent_downsample,
                            " in [",
                            m_latent_downsample,
                            ", ",
                            m_latent_downsample * m_max_latent,
                            "], got ",
                            height,
                            "x",
                            width);
        }
        const size_t h = height / m_latent_downsample, w = width / m_latent_downsample;
        reset();
        prefill_text(prompt);
        const Context main = m_ctx;
        std::optional<Context> cfg_text;
        if (config.cfg_text_scale > 1.0f) {
            cfg_text = Context{empty_kv(), 0, 0};
        }
        const auto x = denoise(h, w, main, cfg_text, std::nullopt, config, T2I_GUIDANCE);
        return x ? decode({*x}, h, w) : canceled();
    }

    // The image processor's VAE transform, with the per-call sizes of the config
    ImageTransform vae_transform_for(const BagelImageGenerationConfig& config) const {
        auto transform = m_vae_transform;
        transform.min_size = config.vae_min_size.value_or(transform.min_size);
        transform.max_size = config.vae_max_size.value_or(transform.max_size);
        OPENVINO_ASSERT(transform.min_size > 0 && transform.max_size >= transform.min_size,
                        "vae_min_size must be positive and at most vae_max_size, got ",
                        transform.min_size,
                        " and ",
                        transform.max_size);
        const size_t largest = m_max_latent * m_latent_downsample;
        OPENVINO_ASSERT(static_cast<size_t>(transform.max_size) <= largest,
                        "vae_max_size ",
                        transform.max_size,
                        " exceeds the ",
                        largest,
                        " pixels of the model's largest latent grid");
        return transform;
    }

    // As BAGEL's interleaved inference: each image adds a VAE and a ViT block, the output takes the last image's size
    ov::Tensor edit_image(const std::vector<ov::Tensor>& images,
                          const std::string& prompt,
                          const BagelImageGenerationConfig& config) {
        OPENVINO_ASSERT(!images.empty(), "edit_image needs at least one image");
        validate(config);
        const auto vae_transform = vae_transform_for(config);
        std::vector<clip_image_u8> vae_images;
        vae_images.reserve(images.size());
        size_t max_kv = text_tokens(prompt);
        for (const auto& image : images) {
            // as BagelImageProcessor, the ViT sees the image after the VAE resize
            vae_images.push_back(vae_transform.resize(to_clip_image(image)));
            const auto& vae_img = vae_images.back();
            const size_t lh = static_cast<size_t>(vae_img.ny) / m_latent_downsample;
            const size_t lw = static_cast<size_t>(vae_img.nx) / m_latent_downsample;
            const auto vit_img = m_vit_transform.resize(vae_img);
            const size_t vh = static_cast<size_t>(vit_img.ny) / m_vit_patch;
            const size_t vw = static_cast<size_t>(vit_img.nx) / m_vit_patch;
            max_kv += (lh * lw + 2) + (vh * vw + 2);
        }
        set_auto_kv_buckets(max_kv);
        reset();
        std::pair<size_t, size_t> hw;
        for (const auto& vae_image : vae_images) {
            std::tie(m_ctx, hw) = vae_prefill(vae_image, m_ctx);
            prefill_image(vae_image);
        }
        const Context img_ctx = m_ctx;
        prefill_text(prompt);
        const Context main = m_ctx;

        std::optional<Context> cfg_text, cfg_img;
        if (config.cfg_text_scale > 1.0f) {
            cfg_text = img_ctx;
        }
        if (config.cfg_text_scale > 1.0f && config.cfg_img_scale > 1.0f) {
            reset();
            prefill_text(prompt);
            cfg_img = m_ctx;
        }
        const auto x = denoise(hw.first, hw.second, main, cfg_text, cfg_img, config, EDIT_GUIDANCE);
        return x ? decode({*x}, hw.first, hw.second) : canceled();
    }

    ov::Tensor generate_frames(const std::vector<ov::Tensor>& frames,
                               const std::string& prompt,
                               size_t num_frames,
                               const BagelImageGenerationConfig& config) {
        OPENVINO_ASSERT(!frames.empty(), "generate_frames needs at least one input frame");
        OPENVINO_ASSERT(num_frames > 0, "num_frames must be positive");
        validate(config);
        const auto labels = config.frame_labels.value_or(default_frame_labels(frames.size()));
        OPENVINO_ASSERT(labels.empty() || labels.size() == frames.size(),
                        "frame_labels needs one label per input frame, got ",
                        labels.size(),
                        " labels for ",
                        frames.size(),
                        " frames");
        const auto vae_transform = vae_transform_for(config);
        std::vector<clip_image_u8> vae_images;
        for (const auto& frame : frames) {
            vae_images.push_back(vae_transform.resize(to_clip_image(frame)));
        }
        // the input frames are encoded once; a generated frame has no ViT block
        auto window = encode_frames(vae_images);
        const auto [h, w] = window.back().hw;

        // a generated frame replaces the oldest one of the window and has no ViT block, at the size of the last input
        // frame, so the context of a later frame can be larger than the one of the first
        size_t fixed_tokens = text_tokens(prompt);
        for (const auto& label : labels) {
            fixed_tokens += text_tokens(label);
        }
        std::vector<size_t> window_tokens;
        for (const auto& frame : window) {
            window_tokens.push_back(frame.hw.first * frame.hw.second + 2 +
                                    (frame.vit ? frame.vit->get_shape()[0] + 2 : 0));
        }
        set_auto_kv_buckets(bagel::npu::max_frames_context(window_tokens, h * w + 2, fixed_tokens, num_frames));

        std::optional<Context> cfg_img;
        if (config.cfg_text_scale > 1.0f && config.cfg_img_scale > 1.0f) {
            reset();
            std::vector<std::string> texts = labels;
            texts.push_back(prompt);
            prefill_texts(texts);
            cfg_img = m_ctx;
        }
        std::vector<ov::Tensor> latents;
        for (size_t k = 0; k < num_frames; ++k) {
            reset();
            std::optional<Context> cfg_text;
            bool prompt_prefilled = false;
            for (size_t i = 0; i < window.size(); ++i) {
                if (!labels.empty() && (i == 0 || !window[i - 1].vit)) {
                    prefill_text(labels[i]);
                }
                m_ctx = latent_prefill(window[i].latent, window[i].hw, m_ctx);
                if (window[i].vit) {
                    if (i + 1 < window.size() && !labels.empty()) {
                        prefill_vit_and_text(*window[i].vit, labels[i + 1]);
                    } else if (i + 1 == window.size()) {
                        const size_t len_before_prompt = m_ctx.len + window[i].vit->get_shape()[0] + 2;
                        const int64_t rope_before_prompt = m_ctx.rope + 1;
                        prefill_vit_and_text(*window[i].vit, prompt);
                        if (config.cfg_text_scale > 1.0f) {
                            cfg_text =
                                Context{slice_kv(m_ctx.kv, len_before_prompt), rope_before_prompt, len_before_prompt};
                        }
                        prompt_prefilled = true;
                    } else {
                        prefill_vit_embeds(*window[i].vit);
                    }
                }
            }
            if (!prompt_prefilled) {
                if (config.cfg_text_scale > 1.0f) {
                    cfg_text = m_ctx;
                }
                prefill_text(prompt);
            }
            auto frame_config = config;
            frame_config.seed = config.seed + static_cast<uint32_t>(k);
            auto latent = denoise(h, w, m_ctx, cfg_text, cfg_img, frame_config, EDIT_GUIDANCE);
            if (!latent) {
                return canceled();
            }
            latents.push_back(*latent);
            window.pop_front();
            window.push_back({latents.back(), {h, w}, std::nullopt});
        }
        return decode(latents, h, w);
    }

    BagelPerfMetrics perf_metrics() const {
        std::lock_guard<std::mutex> lock(m_perf_mutex);
        return m_perf;
    }

    void reset_perf_metrics() {
        std::lock_guard<std::mutex> lock(m_perf_mutex);
        m_perf = {};
    }

private:
    // [layer * 2 + {0: key, 1: value}], each [1, kv_heads, len, head_dim]; tensors are never written after creation
    using KVCache = std::vector<ov::Tensor>;

    // A model compiled on first use and shared by the clones, which each get an infer request of their own
    struct LazyModel {
        std::mutex mutex;
        std::optional<ov::CompiledModel> compiled;
    };

    // The image encoders are only needed by editing and frame generation, so text-to-image never compiles them
    ov::InferRequest& lazy_request(ov::InferRequest& request, LazyModel& lazy, const std::string& file) {
        if (request) {
            return request;
        }
        std::lock_guard<std::mutex> lock(lazy.mutex);
        if (lazy.compiled) {
            request = lazy.compiled->create_infer_request();
        } else {
            request = compile(file, m_device, m_config);
            lazy.compiled = request.get_compiled_model();
        }
        return request;
    }

    // `key` selects the BAGEL_CONFIG_FILE entry; the file name without "_model.xml" by default
    ov::InferRequest compile(const std::string& name,
                             const std::string& device,
                             const ov::AnyMap& config,
                             const std::string& key = {},
                             bool without_logits = false) {
        const auto model = key.empty() ? name.substr(0, name.find("_model.xml")) : key;
        auto model_config = config;
        for (const auto& [key, value] : m_model_properties[model]) {
            if (!m_caller_properties.count(key)) {
                model_config[key] = value;
            }
        }
        const auto t0 = Clock::now();
        ov::CompiledModel compiled;
        try {
            const auto path = (m_models_dir / model_file(m_models_dir, name)).string();
            if (without_logits) {
                // No call reads the logits, and they would cost the LM head for every position of each prefill
                auto model = utils::singleton_core().read_model(path);
                for (const auto& result : model->get_results()) {
                    if (result->output(0).get_names().count("logits")) {
                        model->remove_result(result);
                        break;
                    }
                }
                compiled = utils::singleton_core().compile_model(model, device, model_config);
            } else {
                compiled = utils::singleton_core().compile_model(path, device, model_config);
            }
        } catch (const ov::Exception& e) {
            OPENVINO_ASSERT(!m_npu || std::string(e.what()).find("NPUW_BAGEL") == std::string::npos,
                            "BAGEL on NPU needs an OpenVINO build whose NPU plugin supports NPUW_BAGEL "
                            "(openvinotoolkit/openvino#39661, not in a release yet): ",
                            e.what());
            throw;
        }
        add_compile_ms("compile_model " + model, ms_since(t0));
        return compiled.create_infer_request();
    }

    // `<name>_<n>img`: the n-frame models of the original OpenVINO BAGEL export (also exported by optimum-intel with
    // `num_frames`), one input and output port per frame; compiled on first use, nullptr if the export has none
    ov::InferRequest* frames_model(const std::string& name, size_t n) {
        const auto file = name + "_" + std::to_string(n) + "img_model.xml";
        auto it = m_frames_models.find(file);
        if (it == m_frames_models.end()) {
            std::optional<ov::InferRequest> request;
            if (std::filesystem::exists(m_models_dir / model_file(m_models_dir, file))) {
                request = compile(file, m_device, m_config);
            }
            it = m_frames_models.emplace(file, std::move(request)).first;
        }
        return it->second ? &*it->second : nullptr;
    }

    struct Context {
        KVCache kv;
        int64_t rope = 0;
        size_t len = 0;
    };

    struct Frame {
        ov::Tensor latent;
        std::pair<size_t, size_t> hw;
        std::optional<ov::Tensor> vit;
    };

    // Latent tokens and ViT embeddings of the VAE-resized frames, through the n-frame models if the export has them
    // and the frames have the same size, as the batch decode of the original OpenVINO BAGEL world model demo
    std::deque<Frame> encode_frames(const std::vector<clip_image_u8>& images) {
        const size_t n = images.size();
        const bool same_size = std::all_of(images.begin(), images.end(), [&](const clip_image_u8& image) {
            return image.nx == images[0].nx && image.ny == images[0].ny;
        });
        auto* vit = n > 1 && same_size ? frames_model("vision_embeddings", n) : nullptr;
        auto* enc = vit ? frames_model("vae_encoder", n) : nullptr;
        std::deque<Frame> window;
        if (!vit || !enc) {
            for (const auto& image : images) {
                auto [latent, hw] = vae_encode(image);
                window.push_back({std::move(latent), hw, vit_embed(image)});
            }
            return window;
        }
        const auto suffix = "_" + std::to_string(n) + "img ";
        std::vector<std::pair<ov::Tensor, ov::Tensor>> vit_in;
        for (const auto& image : images) {
            vit_in.push_back(vit_inputs(image));
        }
        timed("vit", "vision" + suffix + std::to_string(vit_in[0].second.get_size()) + " patches", [&] {
            for (size_t i = 0; i < n; ++i) {
                vit->set_tensor("pixel_values_" + std::to_string(i), vit_in[i].first);
                vit->set_tensor("position_ids_" + std::to_string(i), vit_in[i].second);
            }
            vit->infer();
        });
        const size_t img_h = images[0].ny, img_w = images[0].nx;
        timed("vae_enc", "vae_encoder" + suffix + std::to_string(img_h) + "x" + std::to_string(img_w), [&] {
            for (size_t i = 0; i < n; ++i) {
                enc->set_tensor("image_" + std::to_string(i), vae_input(images[i]));
            }
            enc->infer();
        });
        for (size_t i = 0; i < n; ++i) {
            auto [latent, hw] = latent_tokens(enc->get_tensor("latent_" + std::to_string(i)), img_h, img_w);
            window.push_back(
                {std::move(latent), hw, copy_tensor(vit->get_tensor("image_embeds_" + std::to_string(i)))});
        }
        return window;
    }

    struct LmOutputs {
        ov::Tensor v_t;
        KVCache present;
    };

    KVCache empty_kv() const {
        KVCache kv;
        for (size_t i = 0; i < m_layers * 2; ++i) {
            kv.emplace_back(ov::element::f32, ov::Shape{1, m_kv_heads, 0, m_head_dim});
        }
        return kv;
    }

    void reset() {
        m_ctx = Context{empty_kv(), 0, 0};
    }

    void record(const std::string& stage, Clock::time_point t0) {
        add_infer_ms(stage, ms_since(t0));
    }

    // Generation runs without the GIL in Python, so metrics can be read or reset concurrently
    void add_compile_ms(const std::string& name, float ms) {
        std::lock_guard<std::mutex> lock(m_perf_mutex);
        m_perf.compile_ms.emplace_back(name, ms);
    }

    void add_infer_ms(const std::string& stage, float ms) {
        std::lock_guard<std::mutex> lock(m_perf_mutex);
        m_perf.infer_ms.emplace_back(stage, ms);
    }

    // A not-yet-compiled NPU variant compiles on its first call, reported as compile time. With
    // BAGEL_SPLIT_COMPILE_TIME that call runs twice to split compile and inference time (benchmarks).
    template <typename Fn>
    void timed(const std::string& stage, const std::string& variant, Fn&& fn) {
        if (m_npu && m_compiled.insert(variant).second) {
            auto t0 = Clock::now();
            fn();
            const float first = ms_since(t0);
            m_first_call_total_ms += first;
            float infer = 0.0f;
            if (m_split_compile_time) {
                t0 = Clock::now();
                fn();
                infer = ms_since(t0);
            }
            std::lock_guard<std::mutex> lock(m_perf_mutex);
            m_perf.first_call_ms += first;
            m_perf.compile_ms.emplace_back(variant, first - infer);
            if (m_split_compile_time) {
                m_perf.infer_ms.emplace_back(stage, infer);
            }
            return;
        }
        const auto t0 = Clock::now();
        fn();
        record(stage, t0);
    }

    // [n, hidden] f32
    ov::Tensor embed(const std::vector<int64_t>& ids) {
        const auto t0 = Clock::now();
        auto input = i64_tensor(ids);
        if (m_text_emb_rank == 2) {
            input.set_shape({1, ids.size()});
        }
        m_text_emb.set_input_tensor(input);
        m_text_emb.infer();
        auto out = copy_tensor(m_text_emb.get_output_tensor());
        out.set_shape({ids.size(), m_hidden});
        record("text_emb", t0);
        return out;
    }

    LmOutputs forward(const ov::Tensor& embeds,
                      const std::vector<int64_t>& und_idx,
                      const std::vector<int64_t>& gen_idx,
                      const ov::Tensor& x_t,
                      float timestep,
                      const std::vector<int64_t>& vae_pos,
                      const ov::Tensor& mask,
                      const std::vector<int64_t>& pos,
                      const KVCache& past,
                      bool need_kv,
                      const std::string& stage) {
        ov::Tensor ts(ov::element::f32, {1});
        ts.data<float>()[0] = timestep;
        m_lm.set_tensor("inputs_embeds", embeds);
        m_lm.set_tensor("und_index", i64_tensor(und_idx));
        m_lm.set_tensor("gen_index", i64_tensor(gen_idx));
        m_lm.set_tensor("x_t", x_t);
        m_lm.set_tensor("timestep", ts);
        m_lm.set_tensor("vae_position_ids", i64_tensor(vae_pos));
        m_lm.set_tensor("attention_mask", mask);
        m_lm.set_tensor("position_ids", i64_tensor(pos));
        for (size_t i = 0; i < m_layers; ++i) {
            m_lm.set_tensor("past_key_values." + std::to_string(i) + ".key", past[i * 2]);
            m_lm.set_tensor("past_key_values." + std::to_string(i) + ".value", past[i * 2 + 1]);
        }

        // Only the needed outputs are read: NPUW_BAGEL crops an output on first access
        timed("lm." + stage + ".infer",
              m_npu_variants.language(embeds.get_shape()[0], gen_idx.size(), past[0].get_shape()[2]),
              [&] {
                  m_lm.start_async();
                  m_lm.wait();
              });

        const auto t0 = Clock::now();
        LmOutputs out;
        const size_t expected_len = past[0].get_shape()[2] + embeds.get_shape()[0];
        if (need_kv) {
            for (size_t i = 0; i < m_layers; ++i) {
                for (const char* part : {"key", "value"}) {
                    auto kv = copy_tensor(m_lm.get_tensor("present." + std::to_string(i) + "." + part));
                    const auto& s = kv.get_shape();
                    OPENVINO_ASSERT(s.size() == 4 && s[0] == 1 && s[2] >= expected_len,
                                    "BAGEL: present.",
                                    i,
                                    ".",
                                    part,
                                    " must have the shape [1, heads, >= ",
                                    expected_len,
                                    ", head_dim], got ",
                                    s);
                    out.present.push_back(std::move(kv));
                }
            }
        }
        out.v_t = copy_tensor(m_lm.get_tensor("v_t"));
        record("lm." + stage + ".outputs", t0);
        return out;
    }

    // Understanding-only call on the current context; updates its KV cache
    void lm(const ov::Tensor& embeds,
            const std::vector<int64_t>& pos,
            const ov::Tensor& mask,
            const std::string& stage) {
        const auto s = static_cast<int64_t>(embeds.get_shape()[0]);
        auto out = forward(embeds,
                           iota_i64(0, s),
                           {},
                           ov::Tensor(ov::element::f32, {0, latent_dim()}),
                           0.0f,
                           {},
                           mask,
                           pos,
                           m_ctx.kv,
                           true,
                           stage);
        m_ctx.kv = std::move(out.present);
    }

    // Generation call: [soi, N latent tokens, eoi] on top of the given context
    LmOutputs gen(const ov::Tensor& x_t,
                  float t,
                  const Context& ctx,
                  const std::vector<int64_t>& vae_pos,
                  bool need_kv,
                  const std::string& stage) {
        const size_t n = x_t.get_shape()[0];
        const size_t s = n + 2;
        ov::Tensor embeds(ov::element::f32, {s, m_hidden});
        float* e = embeds.data<float>();
        std::fill_n(e, embeds.get_size(), 0.0f);
        std::copy_n(m_soi_emb.data<const float>(), m_hidden, e);
        std::copy_n(m_eoi_emb.data<const float>(), m_hidden, e + (s - 1) * m_hidden);
        return forward(embeds,
                       {0, static_cast<int64_t>(s - 1)},
                       iota_i64(1, static_cast<int64_t>(s - 1)),
                       x_t,
                       t,
                       vae_pos,
                       full_mask(s, ctx.len),
                       std::vector<int64_t>(s, ctx.rope),
                       ctx.kv,
                       need_kv,
                       stage);
    }

    void load_soi_eoi() {
        m_soi_emb = embed({m_soi});
        m_eoi_emb = embed({m_eoi});
    }

    void prefill_text(const std::string& text) {
        prefill_texts({text});
    }

    // Prefills consecutive text blocks ([bos, ...tokens..., eos] each) in one causal LM call
    void prefill_texts(const std::vector<std::string>& texts) {
        std::vector<int64_t> ids;
        for (const auto& text : texts) {
            const auto tokenized = m_tokenizer.encode(text).input_ids;
            const int64_t* tok = tokenized.data<const int64_t>();
            ids.push_back(m_bos);
            ids.insert(ids.end(), tok, tok + tokenized.get_size());
            ids.push_back(m_eos);
        }
        if (ids.empty()) {
            return;
        }
        const size_t t = ids.size();
        lm(embed(ids),
           iota_i64(m_ctx.rope, m_ctx.rope + static_cast<int64_t>(t)),
           causal_mask(t, m_ctx.len),
           "text_prefill");
        m_ctx.len += t;
        m_ctx.rope += static_cast<int64_t>(t);
    }

    static KVCache slice_kv(const KVCache& kv, size_t prefix_len) {
        KVCache out;
        out.reserve(kv.size());
        for (const auto& t : kv) {
            const auto& s = t.get_shape();
            OPENVINO_ASSERT(s.size() == 4 && s[0] == 1 && s[2] >= prefix_len,
                            "BAGEL: a KV tensor must have the shape [1, heads, >= ",
                            prefix_len,
                            ", head_dim], got ",
                            s);
            ov::Tensor dst(t.get_element_type(), {s[0], s[1], prefix_len, s[3]});
            const size_t row_bytes = s[3] * t.get_element_type().size();
            const auto* src_bytes = static_cast<const uint8_t*>(t.data());
            auto* dst_bytes = static_cast<uint8_t*>(dst.data());
            for (size_t h = 0; h < s[1]; ++h) {
                std::memcpy(dst_bytes + h * prefix_len * row_bytes,
                            src_bytes + h * s[2] * row_bytes,
                            prefix_len * row_bytes);
            }
            out.push_back(std::move(dst));
        }
        return out;
    }

    // Prefills [soi, vit, eoi] (full attention) + [bos, text, eos] (causal attention) in one LM call
    void prefill_vit_and_text(const ov::Tensor& img_emb, const std::string& text) {
        OPENVINO_ASSERT(img_emb.get_element_type() == ov::element::f32 && img_emb.get_shape().size() == 2 &&
                            img_emb.get_shape()[1] == m_hidden,
                        "BAGEL: the ViT output must be an f32 tensor of shape [patches, ",
                        m_hidden,
                        "], got ",
                        img_emb.get_element_type(),
                        " ",
                        img_emb.get_shape());
        const auto tokenized = m_tokenizer.encode(text).input_ids;
        const int64_t* tok = tokenized.data<const int64_t>();
        std::vector<int64_t> ids{m_bos};
        ids.insert(ids.end(), tok, tok + tokenized.get_size());
        ids.push_back(m_eos);
        const auto text_emb = embed(ids);

        const size_t n = img_emb.get_shape()[0];
        const size_t v = n + 2;
        const size_t t = ids.size();
        const size_t total = v + t;
        ov::Tensor seq(ov::element::f32, {total, m_hidden});
        float* d = seq.data<float>();
        std::copy_n(m_soi_emb.data<const float>(), m_hidden, d);
        std::copy_n(img_emb.data<const float>(), n * m_hidden, d + m_hidden);
        std::copy_n(m_eoi_emb.data<const float>(), m_hidden, d + (v - 1) * m_hidden);
        std::copy_n(text_emb.data<const float>(), t * m_hidden, d + v * m_hidden);

        std::vector<int64_t> pos(v, m_ctx.rope);
        pos.reserve(total);
        for (size_t i = 0; i < t; ++i) {
            pos.push_back(m_ctx.rope + 1 + static_cast<int64_t>(i));
        }

        const size_t cols = m_ctx.len + total;
        ov::Tensor mask(ov::element::f32, {1, 1, total, cols});
        float* md = mask.data<float>();
        std::fill_n(md, mask.get_size(), 0.0f);
        const float neg_inf = -std::numeric_limits<float>::infinity();
        for (size_t r = 0; r < v; ++r) {
            std::fill(md + r * cols + m_ctx.len + v, md + (r + 1) * cols, neg_inf);
        }
        for (size_t r = 0; r < t; ++r) {
            std::fill(md + (v + r) * cols + m_ctx.len + v + r + 1, md + (v + r + 1) * cols, neg_inf);
        }

        lm(seq, pos, mask, "image_prefill");
        m_ctx.len += total;
        m_ctx.rope += 1 + static_cast<int64_t>(t);
    }

    void prefill_image(const clip_image_u8& image) {
        prefill_vit_embeds(vit_embed(image));
    }

    // [patches, hidden] ViT embeddings of the image
    ov::Tensor vit_embed(const clip_image_u8& image) {
        const auto [patches, pos] = vit_inputs(image);
        lazy_request(m_vit, *m_vit_model, "vision_embeddings_model.xml");
        timed("vit", "vision " + std::to_string(pos.get_size()) + " patches", [&] {
            m_vit.set_tensor("pixel_values", patches);
            m_vit.set_tensor("position_ids", pos);
            m_vit.infer();
        });
        return copy_tensor(m_vit.get_output_tensor());
    }

    // ViT patches and their position ids
    std::pair<ov::Tensor, ov::Tensor> vit_inputs(const clip_image_u8& image) const {
        const auto img = to_normalized_tensor(m_vit_transform.resize(image), m_normalization);
        const size_t h = img.get_shape()[1], w = img.get_shape()[2];
        const size_t gh = h / m_vit_patch, gw = w / m_vit_patch;
        return {patchify(img.data<const float>(), 3, h, w, m_vit_patch, gh, gw),
                i64_tensor(flat_position_ids(gh, gw, m_vit_max_side))};
    }

    void prefill_vit_embeds(const ov::Tensor& img_emb) {
        OPENVINO_ASSERT(img_emb.get_element_type() == ov::element::f32 && img_emb.get_shape().size() == 2 &&
                            img_emb.get_shape()[1] == m_hidden,
                        "BAGEL: the ViT output must be an f32 tensor of shape [patches, ",
                        m_hidden,
                        "], got ",
                        img_emb.get_element_type(),
                        " ",
                        img_emb.get_shape());
        const size_t n = img_emb.get_shape()[0];
        const size_t s = n + 2;
        ov::Tensor seq(ov::element::f32, {s, m_hidden});
        float* d = seq.data<float>();
        std::copy_n(m_soi_emb.data<const float>(), m_hidden, d);
        std::copy_n(img_emb.data<const float>(), n * m_hidden, d + m_hidden);
        std::copy_n(m_eoi_emb.data<const float>(), m_hidden, d + (s - 1) * m_hidden);
        lm(seq, std::vector<int64_t>(s, m_ctx.rope), full_mask(s, m_ctx.len), "image_prefill");
        m_ctx.len += s;
        m_ctx.rope += 1;
    }

    size_t latent_dim() const {
        return m_latent_patch * m_latent_patch * m_latent_channel;
    }

    std::vector<int64_t> vae_position_ids(size_t h, size_t w) const {
        OPENVINO_ASSERT(h <= m_max_latent && w <= m_max_latent,
                        "The latent grid ",
                        h,
                        "x",
                        w,
                        " is larger than max_latent_size ",
                        m_max_latent,
                        ", lower vae_max_size of the image processor config");
        return flat_position_ids(h, w, m_max_latent);
    }

    // Encodes the VAE-resized image into a [soi, latent, eoi] context; returns it with the latent grid
    std::pair<Context, std::pair<size_t, size_t>> vae_prefill(const clip_image_u8& vae_image, const Context& ctx) {
        const auto [x_t, hw] = vae_encode(vae_image);
        return {latent_prefill(x_t, hw, ctx), hw};
    }

    // [h * w, p * p * c] latent tokens of the VAE-resized image, with the latent grid
    std::pair<ov::Tensor, std::pair<size_t, size_t>> vae_encode(const clip_image_u8& vae_image) {
        const auto img = vae_input(vae_image);
        const size_t img_h = img.get_shape()[2], img_w = img.get_shape()[3];
        lazy_request(m_vae_enc, *m_vae_enc_model, "vae_encoder_model.xml");
        timed("vae_enc", "vae_encoder " + std::to_string(img_h) + "x" + std::to_string(img_w), [&] {
            m_vae_enc.set_input_tensor(img);
            m_vae_enc.infer();
        });
        return latent_tokens(m_vae_enc.get_output_tensor(), img_h, img_w);
    }

    // [1, 3, H, W] f32 in [-1, 1]
    ov::Tensor vae_input(const clip_image_u8& vae_image) const {
        const auto img = to_normalized_tensor(vae_image, m_normalization);
        const auto& s = img.get_shape();
        ov::Tensor out(ov::element::f32, {1, s[0], s[1], s[2]});
        std::memcpy(out.data(), img.data(), img.get_byte_size());
        return out;
    }

    std::pair<ov::Tensor, std::pair<size_t, size_t>> latent_tokens(const ov::Tensor& latent,
                                                                   size_t img_h,
                                                                   size_t img_w) const {
        const auto& ls = latent.get_shape();
        const size_t h = img_h / m_latent_downsample, w = img_w / m_latent_downsample;
        OPENVINO_ASSERT(latent.get_element_type() == ov::element::f32 && ls.size() == 4 && ls[0] == 1 &&
                            ls[1] == m_latent_channel && ls[2] >= h * m_latent_patch && ls[3] >= w * m_latent_patch,
                        "BAGEL: the VAE latent must be an f32 tensor of shape [1, ",
                        m_latent_channel,
                        ", >= ",
                        h * m_latent_patch,
                        ", >= ",
                        w * m_latent_patch,
                        "], got ",
                        latent.get_element_type(),
                        " ",
                        ls);
        return {patchify(latent.data<const float>(), m_latent_channel, ls[2], ls[3], m_latent_patch, h, w), {h, w}};
    }

    // Clean (timestep 0) latent tokens as a [soi, latent, eoi] block on top of the context
    Context latent_prefill(const ov::Tensor& x_t, std::pair<size_t, size_t> hw, const Context& ctx) {
        auto out = gen(x_t, 0.0f, ctx, vae_position_ids(hw.first, hw.second), true, "vae_prefill");
        return Context{std::move(out.present), ctx.rope + 1, ctx.len + hw.first * hw.second + 2};
    }

    std::vector<float> velocity(const ov::Tensor& x_t,
                                float t,
                                const Context& cond,
                                const std::vector<int64_t>& vae_pos) {
        const auto v = gen(x_t, t, cond, vae_pos, false, "denoise").v_t;
        OPENVINO_ASSERT(v.get_element_type() == ov::element::f32 && v.get_shape() == x_t.get_shape(),
                        "BAGEL: the language model's v_t must be f32 with the shape of x_t ",
                        x_t.get_shape(),
                        ", got ",
                        v.get_element_type(),
                        " ",
                        v.get_shape());
        return {v.data<const float>(), v.data<const float>() + v.get_size()};
    }

    // Flow-matching denoising; returns the [h * w, p * p * c] latent tokens
    // The empty result of a generation that the callback cancelled, as the other image generation pipelines
    static ov::Tensor canceled() {
        return ov::Tensor(ov::element::u8, ov::Shape{});
    }

    static ov::InferRequest new_request(ov::InferRequest request) {
        return request.get_compiled_model().create_infer_request();
    }

    // nullopt if the callback cancelled the generation
    std::optional<ov::Tensor> denoise(size_t h,
                                      size_t w,
                                      const Context& main,
                                      const std::optional<Context>& cfg_text,
                                      const std::optional<Context>& cfg_img,
                                      const BagelImageGenerationConfig& config,
                                      const GuidanceDefaults& defaults) {
        const size_t n = h * w;
        const size_t dim = latent_dim();
        const auto vae_pos = vae_position_ids(h, w);
        const auto interval = config.cfg_interval.value_or(defaults.interval);
        const std::string renorm_type = config.cfg_renorm_type.value_or(defaults.renorm_type);

        ov::Tensor x(ov::element::f32, {n, dim});
        float* xd = x.data<float>();
        NumpyRandomState rng(config.seed);
        for (size_t i = 0; i < n * dim; ++i) {
            xd[i] = static_cast<float>(rng.gauss());
        }

        // np.linspace(1, 0, steps, dtype=float32) with the timestep shift applied in f32
        const size_t steps = config.num_inference_steps;
        std::vector<float> ts(steps);
        for (size_t i = 0; i < steps; ++i) {
            ts[i] = i + 1 == steps ? 0.0f : static_cast<float>(i * (-1.0 / (steps - 1)) + 1.0);
            const float shift = config.timestep_shift;
            ts[i] = shift * ts[i] / ((1.0f - ts[i]) + shift * ts[i]);
        }

        for (size_t i = 0; i + 1 < steps; ++i) {
            const auto t0 = Clock::now();
            const float first0 = m_first_call_total_ms;
            const float t = ts[i];
            const bool use_cfg = interval.first < t && t <= interval.second;
            auto v = velocity(x, t, main, vae_pos);
            if (use_cfg && cfg_text && config.cfg_text_scale > 1.0f) {
                // as BAGEL, image guidance only refines text guidance
                const auto vt = velocity(x, t, *cfg_text, vae_pos);
                std::vector<float> guided(v.size());
                for (size_t k = 0; k < v.size(); ++k) {
                    guided[k] = vt[k] + config.cfg_text_scale * (v[k] - vt[k]);
                }
                const bool text_channel = renorm_type == "text_channel";
                if (text_channel) {
                    renorm(guided, v, dim, true, config.cfg_renorm_min);
                }
                if (cfg_img && config.cfg_img_scale > 1.0f) {
                    const auto vi = velocity(x, t, *cfg_img, vae_pos);
                    for (size_t k = 0; k < v.size(); ++k) {
                        guided[k] = vi[k] + config.cfg_img_scale * (guided[k] - vi[k]);
                    }
                }
                if (!text_channel) {
                    renorm(guided, v, dim, renorm_type == "channel", config.cfg_renorm_min);
                }
                v = std::move(guided);
            }
            const float dt = ts[i] - ts[i + 1];
            for (size_t k = 0; k < v.size(); ++k) {
                xd[k] = xd[k] - v[k] * dt;
            }
            add_infer_ms(use_cfg ? "step.cfg" : "step.nocfg", ms_since(t0) - (m_first_call_total_ms - first0));
            if (config.callback && config.callback(i, steps - 1, x)) {
                return std::nullopt;
            }
        }
        return x;
    }

    // N x [h * w, p * p * c] latent tokens -> u8 [N, H, W, 3] images, in chunks of the largest N-frame VAE decoder the
    // export has (also on NPU), else in one call of the VAE decoder if its batch is dynamic
    ov::Tensor decode(const std::vector<ov::Tensor>& xs, size_t h, size_t w) {
        const size_t p = m_latent_patch, c = m_latent_channel;
        const size_t lh = h * p, lw = w * p;
        const size_t frame = c * lh * lw;
        ov::Tensor lat(ov::element::f32, {xs.size(), c, lh, lw});
        for (size_t b = 0; b < xs.size(); ++b) {
            const float* src = xs[b].data<const float>();
            float* dst = lat.data<float>() + b * frame;
            for (size_t gh = 0; gh < h; ++gh) {
                for (size_t gw = 0; gw < w; ++gw) {
                    for (size_t py = 0; py < p; ++py) {
                        for (size_t px = 0; px < p; ++px) {
                            for (size_t ch = 0; ch < c; ++ch) {
                                dst[(ch * lh + gh * p + py) * lw + gw * p + px] = *src++;
                            }
                        }
                    }
                }
            }
        }
        const size_t batch = m_batched_decode ? xs.size() : 1;
        std::optional<ov::Tensor> out;
        // [batch, 3, H, W] in [-1, 1] -> u8 frames from index b
        const auto write = [&](const ov::Tensor& img, size_t b, size_t count) {
            const auto& shape = img.get_shape();
            OPENVINO_ASSERT(
                img.get_element_type() == ov::element::f32 && shape.size() == 4 && shape[1] == 3 && shape[0] >= count,
                "BAGEL: the VAE decoder must output f32 [N, 3, H, W] with at least ",
                count,
                " images, got ",
                img.get_element_type(),
                " ",
                shape);
            const size_t oh = shape[2], ow = shape[3];
            if (!out) {
                out = ov::Tensor(ov::element::u8, {xs.size(), oh, ow, 3});
            }
            OPENVINO_ASSERT(out->get_shape()[1] == oh && out->get_shape()[2] == ow,
                            "BAGEL: the VAE decoder outputs differ in size: ",
                            out->get_shape()[1],
                            "x",
                            out->get_shape()[2],
                            " and ",
                            oh,
                            "x",
                            ow);
            const float* in = img.data<const float>();
            uint8_t* o = out->data<uint8_t>() + b * oh * ow * 3;
            for (size_t i = 0; i < count * oh * ow; ++i) {
                const size_t plane = i / (oh * ow) * 3 * oh * ow + i % (oh * ow);
                for (size_t ch = 0; ch < 3; ++ch) {
                    const float v = std::clamp((in[plane + ch * oh * ow] + 1.0f) / 2.0f, 0.0f, 1.0f);
                    o[i * 3 + ch] = static_cast<uint8_t>(v * 255.0f);
                }
            }
        };
        // the largest N-frame decoder for up to xs.size() frames
        size_t n = xs.size();
        ov::InferRequest* dec = nullptr;
        for (; n > 1 && !(dec = frames_model("vae_decoder", n)); --n) {
        }
        if (dec) {
            const auto variant =
                "vae_decoder_" + std::to_string(n) + "img " + std::to_string(lh) + "x" + std::to_string(lw);
            for (size_t b = 0; b < xs.size(); b += n) {
                const size_t count = std::min(n, xs.size() - b);
                timed("vae_dec", variant, [&] {
                    // a partial last chunk repeats its last latent, so every call keeps the compiled N-frame shape
                    for (size_t k = 0; k < n; ++k) {
                        float* src = lat.data<float>() + (b + std::min(k, count - 1)) * frame;
                        dec->set_tensor("latent_" + std::to_string(k),
                                        ov::Tensor(ov::element::f32, {1, c, lh, lw}, src));
                    }
                    dec->infer();
                });
                for (size_t k = 0; k < count; ++k) {
                    write(dec->get_tensor("image_" + std::to_string(k)), b + k, 1);
                }
            }
            return *out;
        }
        for (size_t b = 0; b < xs.size(); b += batch) {
            ov::Tensor part(ov::element::f32, {batch, c, lh, lw}, lat.data<float>() + b * frame);
            const auto variant =
                "vae_decoder " + std::to_string(batch) + "x" + std::to_string(lh) + "x" + std::to_string(lw);
            timed("vae_dec", variant, [&] {
                m_vae_dec.set_input_tensor(part);
                m_vae_dec.infer();
            });
            write(m_vae_dec.get_output_tensor(), b, batch);
        }
        return *out;
    }

    bool m_npu;
    bool m_batched_decode = false;
    size_t m_text_emb_rank = 1;
    std::filesystem::path m_models_dir;
    std::string m_device;
    ov::AnyMap m_config;
    // the keys of the properties given to the pipeline, which BAGEL_CONFIG_FILE entries do not override
    std::set<std::string> m_caller_properties;
    std::map<std::string, ov::AnyMap> m_model_properties;
    std::map<std::string, std::optional<ov::InferRequest>> m_frames_models;
    Tokenizer m_tokenizer;
    ov::InferRequest m_text_emb, m_vit, m_lm, m_vae_enc, m_vae_dec;
    std::set<std::string> m_compiled;
    std::shared_ptr<LazyModel> m_vit_model = std::make_shared<LazyModel>();
    std::shared_ptr<LazyModel> m_vae_enc_model = std::make_shared<LazyModel>();
    bagel::npu::VariantNames m_npu_variants;
    ImageTransform m_vit_transform{}, m_vae_transform{};
    ImageNormalization m_normalization{};
    Context m_ctx;
    ov::Tensor m_soi_emb, m_eoi_emb;

    size_t m_hidden = 0, m_layers = 0, m_kv_heads = 0, m_head_dim = 0;
    size_t m_latent_channel = 0, m_latent_patch = 0, m_latent_downsample = 0;
    size_t m_vit_patch = 0, m_vit_max_side = 0, m_max_latent = 0;
    int64_t m_bos = 0, m_eos = 0, m_soi = 0, m_eoi = 0;

    mutable std::mutex m_perf_mutex;
    BagelPerfMetrics m_perf;
    // Not reset with the metrics, so a step can subtract first-call time across a concurrent reset
    float m_first_call_total_ms = 0.0f;
    bool m_split_compile_time = false;
    bool m_user_kv_buckets = false;
    // The KV schedule set on the compiled language model, shared with the pipelines cloned from this one
    struct KvBucketState {
        std::mutex mutex;
        size_t top = 0;
        std::string buckets;
    };
    std::shared_ptr<KvBucketState> m_kv_state = std::make_shared<KvBucketState>();
};

BagelEngine::BagelEngine(const std::filesystem::path& models_path,
                         const std::string& device,
                         const ov::AnyMap& properties)
    : m_impl(std::make_unique<Impl>(models_path, device, properties)) {}

BagelEngine::BagelEngine(std::unique_ptr<Impl> impl) : m_impl(std::move(impl)) {}

BagelEngine::~BagelEngine() = default;

std::shared_ptr<BagelEngine> BagelEngine::clone() const {
    return std::shared_ptr<BagelEngine>(new BagelEngine(std::make_unique<Impl>(*m_impl)));
}

ov::Tensor BagelEngine::generate_image(const std::string& prompt, const BagelImageGenerationConfig& config) {
    return m_impl->generate_image(prompt, config);
}

ov::Tensor BagelEngine::edit_image(const std::vector<ov::Tensor>& images,
                                   const std::string& prompt,
                                   const BagelImageGenerationConfig& config) {
    return m_impl->edit_image(images, prompt, config);
}

ov::Tensor BagelEngine::generate_frames(const std::vector<ov::Tensor>& frames,
                                        const std::string& prompt,
                                        size_t num_frames,
                                        const BagelImageGenerationConfig& config) {
    return m_impl->generate_frames(frames, prompt, num_frames, config);
}

BagelPerfMetrics BagelEngine::get_perf_metrics() const {
    return m_impl->perf_metrics();
}

void BagelEngine::reset_perf_metrics() {
    m_impl->reset_perf_metrics();
}

bool is_bagel_model_dir(const std::filesystem::path& models_dir) {
    if (std::filesystem::exists(models_dir / "bagel_ov_config.json")) {
        return true;
    }
    const auto config = models_dir / "config.json";
    // an unrelated or malformed config.json is not a BAGEL export, not an error
    std::ifstream file(config);
    if (!file.is_open()) {
        return false;
    }
    const auto parsed = nlohmann::json::parse(file, nullptr, false);
    return parsed.is_object() && parsed.contains("model_type") && parsed["model_type"].is_string() &&
           parsed["model_type"].get<std::string>() == "bagel";
}

}  // namespace ov::genai

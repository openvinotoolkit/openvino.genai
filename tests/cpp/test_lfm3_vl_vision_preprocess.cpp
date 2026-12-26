// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// LFM3-VL normalizes and patchifies u8 frames inside the vision model unless VISION_PREPROCESS=CPP selects
// the CPU loop that fills the f32 pixel_values input. These tests encode the same frames on both paths with a
// stand-in vision model that only regroups pixel_values, so the outputs are the preprocessed values themselves
// and must be bit-identical.

#include <gtest/gtest.h>

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/pass/serialize.hpp"
#include "openvino/runtime/properties.hpp"
#include "visual_language/clip.hpp"
#include "visual_language/lfm3_vl/classes.hpp"
#include "visual_language/processor_config.hpp"
#include "visual_language/vlm_model_source.hpp"

namespace {

constexpr int64_t PATCH_SIZE = 2;
constexpr int64_t MERGE_SIZE = 2;
constexpr int64_t TEMPORAL_PATCH_SIZE = 2;
constexpr int64_t PATCH_DIM = 3 * TEMPORAL_PATCH_SIZE * PATCH_SIZE * PATCH_SIZE;

class ScopedVisionPreprocessEnv {
public:
    explicit ScopedVisionPreprocessEnv(const char* value) {
        if (const char* previous = std::getenv("VISION_PREPROCESS")) {
            m_previous = previous;
        }
        set(value);
    }

    ~ScopedVisionPreprocessEnv() {
        set(m_previous ? m_previous->c_str() : nullptr);
    }

private:
    static void set(const char* value) {
#ifdef _WIN32
        _putenv_s("VISION_PREPROCESS", value ? value : "");
#else
        if (value) {
            setenv("VISION_PREPROCESS", value, 1);
        } else {
            unsetenv("VISION_PREPROCESS");
        }
#endif
    }

    std::optional<std::string> m_previous;
};

std::pair<std::string, ov::Tensor> serialize_model(const std::shared_ptr<ov::Model>& model) {
    std::ostringstream xml;
    std::ostringstream bin;
    ov::pass::Serialize(xml, bin).run_on_model(model);
    const std::string weights_data = bin.str();
    ov::Tensor weights(ov::element::u8, ov::Shape{weights_data.size()});
    std::memcpy(weights.data(), weights_data.data(), weights_data.size());
    return {xml.str(), weights};
}

// Stands in for the exported vision model: pixel_values [groups, H / patch, W / patch, patch_dim] becomes
// [groups, tokens, merge * merge * patch_dim] without changing any value.
std::shared_ptr<ov::Model> make_vision_model() {
    auto pixel_values =
        std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, -1, PATCH_DIM});
    pixel_values->output(0).get_tensor().set_names({"pixel_values"});
    const std::vector<int64_t> pattern{0, -1, MERGE_SIZE * MERGE_SIZE * PATCH_DIM};
    auto tokens = std::make_shared<ov::op::v1::Reshape>(
        pixel_values,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{pattern.size()}, pattern),
        true);
    return std::make_shared<ov::Model>(ov::OutputVector{tokens}, ov::ParameterVector{pixel_values});
}

// Each channel steps through the u8 values with stride 111 (odd), so 256 pixels cover all of them.
ov::Tensor make_frame(size_t height, size_t width, size_t seed) {
    ov::Tensor frame(ov::element::u8, {1, height, width, 3});
    uint8_t* data = frame.data<uint8_t>();
    for (size_t i = 0; i < frame.get_size(); ++i) {
        data[i] = static_cast<uint8_t>(i * 37 + seed * 101);
    }
    return frame;
}

void expect_same_bits(const ov::Tensor& ov_path, const ov::Tensor& cpp_path) {
    ASSERT_EQ(ov_path.get_element_type(), ov::element::f32);
    ASSERT_EQ(cpp_path.get_element_type(), ov::element::f32);
    ASSERT_EQ(ov_path.get_shape(), cpp_path.get_shape());
    const float* actual = ov_path.data<const float>();
    const float* expected = cpp_path.data<const float>();
    for (size_t i = 0; i < cpp_path.get_size(); ++i) {
        ASSERT_EQ(std::memcmp(actual + i, expected + i, sizeof(float)), 0)
            << "first mismatch at flat index " << i << ": " << actual[i] << " vs " << expected[i];
    }
}

class LFM3VLVisionPreprocess : public testing::Test {
protected:
    static void SetUpTestSuite() {
        config_dir =
            std::filesystem::temp_directory_path() /
            ("genai-lfm3-vl-preprocess-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        ASSERT_TRUE(std::filesystem::create_directory(config_dir));
        write_preprocessor_config(config_dir);
    }

    static void TearDownTestSuite() {
        std::filesystem::remove_all(config_dir);
    }

    // CLIP mean / std by default, so that the normalization does not reduce to a power-of-two scale.
    static void write_preprocessor_config(const std::filesystem::path& dir,
                                          const std::string& patch_size = "2",
                                          const std::string& image_std = "[0.26862954, 0.26130258, 0.27577711]") {
        std::ofstream(dir / "preprocessor_config.json") << R"({
            "patch_size": )" << patch_size << R"(,
            "temporal_patch_size": 2,
            "merge_size": 2,
            "min_pixels": 16,
            "max_pixels": 1048576,
            "image_mean": [0.48145466, 0.4578275, 0.40821073],
            "image_std": )" << image_std << R"(
        })";
    }

    static std::unique_ptr<ov::genai::VisionEncoderLFM3VL> make_encoder(const char* vision_preprocess,
                                                                        const std::filesystem::path& dir = config_dir) {
        ScopedVisionPreprocessEnv env(vision_preprocess);
        const ov::genai::ModelsMap models{{"vision_embeddings", serialize_model(make_vision_model())}};
        // f32 keeps CPUs that default to bf16 from rounding the preprocessed values.
        return std::make_unique<ov::genai::VisionEncoderLFM3VL>(
            ov::genai::VLMModelsMapSource{models, dir},
            "CPU",
            ov::AnyMap{ov::hint::inference_precision(ov::element::f32)});
    }

    static inline std::filesystem::path config_dir;
};

}  // namespace

TEST_F(LFM3VLVisionPreprocess, ImagesMatchCppPath) {
    const auto ov_encoder = make_encoder(nullptr);
    const auto cpp_encoder = make_encoder("CPP");

    struct ImageCase {
        size_t height;
        size_t width;
        size_t grid_height;
        size_t grid_width;
    };
    const ImageCase cases[] = {
        {8, 12, 4, 6},   // multiple of patch * merge: the tensor goes to the model without a resize
        {10, 14, 4, 8},  // resized down in height and up in width
        {2, 7, 2, 8},    // smaller than patch * merge: scaled up first
        {16, 16, 8, 8},  // every u8 value in every channel
    };
    for (const auto& image_case : cases) {
        SCOPED_TRACE(std::to_string(image_case.height) + "x" + std::to_string(image_case.width));
        const ov::Tensor frame = make_frame(image_case.height, image_case.width, 1);

        const auto from_ov = ov_encoder->encode(frame, {});
        const auto from_cpp = cpp_encoder->encode(frame, {});

        EXPECT_EQ(from_ov.resized_source_size.height, image_case.grid_height);
        EXPECT_EQ(from_ov.resized_source_size.width, image_case.grid_width);
        EXPECT_EQ(from_ov.num_image_tokens, image_case.grid_height * image_case.grid_width / 4);
        EXPECT_EQ(from_cpp.resized_source_size.height, image_case.grid_height);
        EXPECT_EQ(from_cpp.resized_source_size.width, image_case.grid_width);
        EXPECT_EQ(from_cpp.num_image_tokens, from_ov.num_image_tokens);
        expect_same_bits(from_ov.resized_source, from_cpp.resized_source);
    }
}

TEST_F(LFM3VLVisionPreprocess, VideosMatchCppPath) {
    const auto ov_encoder = make_encoder(nullptr);
    const auto cpp_encoder = make_encoder("CPP");

    struct VideoCase {
        size_t num_frames;
        size_t height;
        size_t width;
        size_t num_groups;
        size_t grid_height;
        size_t grid_width;
    };
    const VideoCase cases[] = {
        {1, 8, 12, 1, 4, 6},   // one frame fills both temporal slots
        {2, 8, 12, 1, 4, 6},   // one temporal group
        {4, 8, 12, 2, 4, 6},   // two temporal groups
        {3, 10, 14, 2, 4, 8},  // resized frames; the last group repeats the last frame
    };
    for (const auto& video_case : cases) {
        SCOPED_TRACE(std::to_string(video_case.num_frames) + " frames of " + std::to_string(video_case.height) + "x" +
                     std::to_string(video_case.width));
        std::vector<ov::Tensor> frames;
        for (size_t i = 0; i < video_case.num_frames; ++i) {
            // Distinct frames, so that a wrong temporal order changes the output.
            frames.push_back(make_frame(video_case.height, video_case.width, i + 1));
        }

        const auto from_ov = ov_encoder->encode_frames(frames);
        const auto from_cpp = cpp_encoder->encode_frames(frames);

        EXPECT_EQ(from_ov.frame_num, video_case.num_groups);
        EXPECT_EQ(from_ov.resized_source_size.height, video_case.grid_height);
        EXPECT_EQ(from_ov.resized_source_size.width, video_case.grid_width);
        EXPECT_EQ(from_ov.num_video_tokens, video_case.num_groups * video_case.grid_height * video_case.grid_width / 4);
        EXPECT_EQ(from_cpp.frame_num, from_ov.frame_num);
        EXPECT_EQ(from_cpp.num_video_tokens, from_ov.num_video_tokens);
        expect_same_bits(from_ov.video_features, from_cpp.video_features);
    }
}

TEST_F(LFM3VLVisionPreprocess, OvPathRejectsPatchSizeOverride) {
    const auto ov_encoder = make_encoder(nullptr);

    // The in-graph patchify is built for the patch size of preprocessor_config.json.
    EXPECT_THROW(ov_encoder->encode(make_frame(8, 12, 1), {{"patch_size", size_t{4}}}), ov::Exception);
}

TEST_F(LFM3VLVisionPreprocess, ImageMeanOverrideNeedsCppPath) {
    const auto ov_encoder = make_encoder(nullptr);
    const auto cpp_encoder = make_encoder("CPP");
    ov::genai::ProcessorConfig config = cpp_encoder->get_processor_config();
    config.image_mean = {0.5f, 0.5f, 0.5f};
    const ov::AnyMap overrides{{"processor_config", config}};
    const ov::Tensor frame = make_frame(8, 12, 1);

    // The in-graph normalization is fixed when the model is compiled, while the CPU loop reads image_mean on every
    // call. This also shows that the two encoders in the tests above run different paths.
    EXPECT_THROW(ov_encoder->encode(frame, overrides), ov::Exception);
    const ov::Tensor overridden = cpp_encoder->encode(frame, overrides).resized_source;
    const ov::Tensor reference = cpp_encoder->encode(frame, {}).resized_source;
    ASSERT_EQ(overridden.get_byte_size(), reference.get_byte_size());
    EXPECT_NE(std::memcmp(overridden.data(), reference.data(), reference.get_byte_size()), 0);
}

TEST_F(LFM3VLVisionPreprocess, OvPathRejectsInvalidPatchSizeOrImageStd) {
    struct ConfigCase {
        std::string patch_size;
        std::string image_std;
        std::string expected_error;
    };
    // The in-graph path checks the config when the model is compiled: 3 * 2 * patch_size^2 exceeds INT64_MAX in the
    // first case, and a zero image_std would put infinities into the graph in the second.
    const std::vector<ConfigCase> config_cases{
        {"2147483648", "[0.26862954, 0.26130258, 0.27577711]", "got patch_size 2147483648"},
        {"2", "[0.26862954, 0.0, 0.27577711]", "image_std finite and positive"},
    };
    for (size_t i = 0; i < config_cases.size(); ++i) {
        const ConfigCase& config_case = config_cases[i];
        SCOPED_TRACE("patch_size " + config_case.patch_size + ", image_std " + config_case.image_std);
        const std::filesystem::path dir = config_dir / ("invalid_config_" + std::to_string(i));
        std::filesystem::create_directories(dir);
        write_preprocessor_config(dir, config_case.patch_size, config_case.image_std);
        try {
            make_encoder(nullptr, dir);
            ADD_FAILURE() << "the encoder was created";
        } catch (const ov::Exception& error) {
            EXPECT_NE(std::string(error.what()).find(config_case.expected_error), std::string::npos) << error.what();
        }
    }
}

TEST(ClipBicubicResize, TensorOverloadMatchesImageOverload) {
    struct ResizeCase {
        size_t height;
        size_t width;
        int target_height;
        int target_width;
    };
    const ResizeCase cases[] = {
        {8, 12, 8, 12},   // copy only
        {10, 14, 8, 16},  // down in height, up in width
        {7, 5, 13, 9},    // up in both
        {9, 16, 9, 7},    // width only
    };
    for (const auto& resize_case : cases) {
        SCOPED_TRACE(std::to_string(resize_case.height) + "x" + std::to_string(resize_case.width) + " -> " +
                     std::to_string(resize_case.target_height) + "x" + std::to_string(resize_case.target_width));
        const ov::Tensor frame = make_frame(resize_case.height, resize_case.width, 3);

        clip_image_u8 from_tensor;
        bicubic_resize(frame, from_tensor, resize_case.target_width, resize_case.target_height);
        clip_image_u8 from_image;
        bicubic_resize(tensor_to_clip_image_u8(frame), from_image, resize_case.target_width, resize_case.target_height);

        EXPECT_EQ(from_tensor.nx, resize_case.target_width);
        EXPECT_EQ(from_tensor.ny, resize_case.target_height);
        EXPECT_EQ(from_tensor.nx, from_image.nx);
        EXPECT_EQ(from_tensor.ny, from_image.ny);
        EXPECT_EQ(from_tensor.buf, from_image.buf);
    }
}

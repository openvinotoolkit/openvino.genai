// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <string>
#include <vector>

#include "openvino/core/except.hpp"
#include "openvino/runtime/properties.hpp"
#include "visual_language/lfm3_vl/classes.hpp"
#include "visual_language/lfm3_vl/npu/static_model.hpp"

using ov::genai::ImageSize;

namespace {

// LFM3-VL processor values: patch_size 16, merge_size 2, min_pixels 65536, max_pixels 16777216.
constexpr size_t PATCH = 16;
constexpr size_t MERGE = 2;
constexpr size_t FACTOR = PATCH * MERGE;

std::vector<std::pair<size_t, size_t>> sides(const std::vector<ImageSize>& grids) {
    std::vector<std::pair<size_t, size_t>> result;
    for (const auto& grid : grids) {
        result.emplace_back(grid.height, grid.width);
    }
    return result;
}

std::vector<std::pair<size_t, size_t>> pop(ov::AnyMap properties, const std::string& device) {
    return sides(ov::genai::pop_lfm3_vl_static_grids(properties, device, MERGE));
}

std::pair<size_t, std::pair<size_t, size_t>> fit(size_t height, size_t width, const std::vector<ImageSize>& grids) {
    const ImageSize target = ov::genai::lfm3_vl_smart_resize(height, width, FACTOR, 1, 1, 65536, 16777216);
    const auto [index, size] = ov::genai::lfm3_vl_fit_static_grid(height, width, FACTOR, PATCH, target, grids);
    return {index, {size.height, size.width}};
}

}  // namespace

TEST(LFM3VLStaticGrids, DefaultsToOneGridOnlyForNpu) {
    using Grids = std::vector<std::pair<size_t, size_t>>;
    EXPECT_EQ(pop({}, "CPU"), Grids{});
    EXPECT_EQ(pop({}, "GPU"), Grids{});
    EXPECT_EQ(pop({}, "NPU"), (Grids{{64, 64}}));
    // VLMPipeline on NPU compiles the vision model on AUTO; the role's priorities decide.
    EXPECT_EQ(pop({{ov::device::priorities.name(), "CPU"}}, "AUTO"), Grids{});
    EXPECT_EQ(pop({{ov::device::priorities.name(), "NPU"}}, "AUTO"), (Grids{{64, 64}}));
    EXPECT_EQ(pop({{ov::device::priorities.name(), "NPU,CPU"}}, "AUTO"), (Grids{{64, 64}}));
}

TEST(LFM3VLStaticGrids, ParsesSortsAndRemovesTheOption) {
    ov::AnyMap properties{{"STATIC_VISION_GRIDS", "64x64,8x8,48x86"}, {"NUM_STREAMS", 1}};
    const auto grids = sides(ov::genai::pop_lfm3_vl_static_grids(properties, "CPU", MERGE));
    EXPECT_EQ(grids, (std::vector<std::pair<size_t, size_t>>{{8, 8}, {64, 64}, {48, 86}}));
    EXPECT_EQ(properties.count("STATIC_VISION_GRIDS"), 0u);
    EXPECT_EQ(properties.size(), 1u);
}

TEST(LFM3VLStaticGrids, RejectsBadGrids) {
    for (const std::string value : {"",
                                    ",",
                                    "64",
                                    "63x64",
                                    "0x64",
                                    "x64",
                                    "64x",
                                    "64x64x2",
                                    "64x64abc",
                                    "64x64,",
                                    ",64x64",
                                    "64x64,,32x32",
                                    " 64x64",
                                    "+64x64",
                                    "-64x64",
                                    "64X64",
                                    "99999999999999999999999x64"}) {
        for (const std::string device : {"CPU", "NPU"}) {
            try {
                pop({{"STATIC_VISION_GRIDS", value}}, device);
                ADD_FAILURE() << "'" << value << "' on " << device << " was accepted";
            } catch (const ov::Exception& error) {
                EXPECT_NE(std::string(error.what()).find("STATIC_VISION_GRIDS"), std::string::npos) << error.what();
                EXPECT_NE(std::string(error.what()).find("'" + value + "'"), std::string::npos) << error.what();
            }
        }
    }
    // More than 8192 patches loses accuracy on NPU, so it is rejected there only.
    EXPECT_EQ(pop({{"STATIC_VISION_GRIDS", "128x64"}}, "NPU").size(), 1u);
    EXPECT_THROW(pop({{"STATIC_VISION_GRIDS", "96x96"}}, "NPU"), ov::Exception);
    EXPECT_EQ(pop({{"STATIC_VISION_GRIDS", "96x96"}}, "CPU").size(), 1u);
}

TEST(LFM3VLStaticGrids, FlagsOnDemandGridsAndNeedsACacheDir) {
    const std::vector<ImageSize> grids{{32, 32}, {64, 64}, {80, 80}};
    const auto on_demand = [&](ov::AnyMap properties) {
        return ov::genai::pop_lfm3_vl_on_demand_grids(properties, grids, MERGE);
    };
    const std::string cache = ov::cache_dir.name();
    EXPECT_EQ(on_demand({}), (std::vector<bool>{false, false, false}));
    ov::AnyMap properties{{"ON_DEMAND_VISION_GRIDS", "80x80,32x32"}, {cache, "cache"}};
    EXPECT_EQ(ov::genai::pop_lfm3_vl_on_demand_grids(properties, grids, MERGE), (std::vector<bool>{true, false, true}));
    EXPECT_EQ(properties.count("ON_DEMAND_VISION_GRIDS"), 0u);
    EXPECT_EQ(properties.size(), 1u);
    for (const ov::AnyMap& bad : std::vector<ov::AnyMap>{{{"ON_DEMAND_VISION_GRIDS", "48x48"}, {cache, "cache"}},
                                                         {{"ON_DEMAND_VISION_GRIDS", "80"}, {cache, "cache"}},
                                                         {{"ON_DEMAND_VISION_GRIDS", "80x80"}},
                                                         {{"ON_DEMAND_VISION_GRIDS", "80x80"}, {cache, ""}}}) {
        try {
            on_demand(bad);
            ADD_FAILURE() << "accepted " << bad.at("ON_DEMAND_VISION_GRIDS").as<std::string>();
        } catch (const ov::Exception& error) {
            EXPECT_NE(std::string(error.what()).find("ON_DEMAND_VISION_GRIDS"), std::string::npos) << error.what();
        }
    }
}

TEST(LFM3VLStaticGrids, TakesTheSmallestGridThatHoldsTheImage) {
    const std::vector<ImageSize> grids{{32, 32}, {64, 64}, {48, 86}};
    // 640x480 keeps its 480x640 size (30x40 patches): the 64x64 grid holds it.
    EXPECT_EQ(fit(480, 640, grids), (std::pair<size_t, std::pair<size_t, size_t>>{1, {480, 640}}));
    // 750x1334 rounds to 1344x736 (84x46 patches): too tall for 64x64, held by 86x48 at its own size.
    EXPECT_EQ(fit(1334, 750, {{64, 64}, {86, 48}}), (std::pair<size_t, std::pair<size_t, size_t>>{1, {1344, 736}}));
    EXPECT_EQ(fit(250, 250, grids), (std::pair<size_t, std::pair<size_t, size_t>>{0, {256, 256}}));
}

TEST(LFM3VLStaticGrids, DownscalesImagesLargerThanEveryGrid) {
    // 1920x1080 rounds to 1088x1920: the 64x64 grid gets 576x1024, the 48x86 grid keeps more as 768x1344.
    EXPECT_EQ(fit(1080, 1920, {{64, 64}}), (std::pair<size_t, std::pair<size_t, size_t>>{0, {576, 1024}}));
    EXPECT_EQ(fit(1080, 1920, {{64, 64}, {48, 86}, {86, 48}}),
              (std::pair<size_t, std::pair<size_t, size_t>>{1, {768, 1344}}));
    // Every result fits the grid on both sides and stays a multiple of 32, including thin images up to 200:1.
    const std::vector<ImageSize> grids{{64, 64}};
    for (size_t height = FACTOR; height <= 8000; height += 37) {
        for (size_t width = FACTOR; width <= 8000; width += 41) {
            if (std::max(height, width) > 200 * std::min(height, width)) {
                continue;
            }
            const auto [index, size] = fit(height, width, grids);
            ASSERT_EQ(index, 0u);
            ASSERT_LE(size.first, 64 * PATCH) << height << "x" << width;
            ASSERT_LE(size.second, 64 * PATCH) << height << "x" << width;
            ASSERT_EQ(size.first % FACTOR, 0u);
            ASSERT_EQ(size.second % FACTOR, 0u);
        }
    }
}

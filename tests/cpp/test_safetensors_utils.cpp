// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

#include "safetensors/safetensors_utils.hpp"

namespace {

using ov::genai::safetensors_utils::safetensor_to_constant_map;

// A buffer in safetensors format: 8-byte little-endian header length, JSON header, tensor data.
// `header_length` overrides the length field (e.g. larger than the buffer).
ov::Tensor make_buffer(const std::string& header,
                       const std::vector<float>& data,
                       std::optional<uint64_t> header_length = std::nullopt) {
    const uint64_t length = header_length.value_or(header.size());
    const size_t byte_size = sizeof(length) + header.size() + data.size() * sizeof(float);
    ov::Tensor buffer(ov::element::u8, {byte_size});
    auto* p = buffer.data<uint8_t>();
    std::memcpy(p, &length, sizeof(length));
    std::memcpy(p + sizeof(length), header.data(), header.size());
    std::memcpy(p + sizeof(length) + header.size(), data.data(), data.size() * sizeof(float));
    return buffer;
}

const std::vector<float> DATA{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};

}  // namespace

TEST(SafetensorsUtils, ReadsTensorsWithoutCopy) {
    auto buffer = make_buffer(R"({"a":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]},)"
                              R"("b":{"dtype":"F32","shape":[2],"data_offsets":[16,24]}})",
                              DATA);
    const auto tensors = safetensor_to_constant_map(buffer);
    ASSERT_EQ(tensors.size(), 2u);
    EXPECT_EQ(tensors.at("a")->get_shape(), (ov::Shape{2, 2}));
    EXPECT_EQ(tensors.at("a")->cast_vector<float>(), (std::vector<float>{1, 2, 3, 4}));
    EXPECT_EQ(tensors.at("b")->cast_vector<float>(), (std::vector<float>{5, 6}));
    // the constants point into the buffer
    const auto* begin = buffer.data<uint8_t>();
    const auto* data = static_cast<const uint8_t*>(tensors.at("b")->get_data_ptr());
    EXPECT_TRUE(data > begin && data < begin + buffer.get_byte_size());
}

TEST(SafetensorsUtils, RejectsBufferShorterThanLengthField) {
    ov::Tensor buffer(ov::element::u8, {4});
    std::memset(buffer.data(), 0, 4);
    EXPECT_THROW(safetensor_to_constant_map(buffer), ov::Exception);
}

TEST(SafetensorsUtils, RejectsHeaderBeyondBuffer) {
    const std::string header = R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})";
    auto buffer = make_buffer(header, {}, uint64_t{1} << 20);  // the length field claims 1 MiB
    EXPECT_THROW(safetensor_to_constant_map(buffer), ov::Exception);
}

TEST(SafetensorsUtils, RejectsOffsetsBeyondData) {
    auto buffer = make_buffer(R"({"a":{"dtype":"F32","shape":[8],"data_offsets":[0,32]}})", DATA);  // 24 bytes of data
    EXPECT_THROW(safetensor_to_constant_map(buffer), ov::Exception);
}

TEST(SafetensorsUtils, RejectsShapeNotMatchingOffsets) {
    // [0, 8) holds 2 floats, the shape needs 1000
    auto buffer = make_buffer(R"({"a":{"dtype":"F32","shape":[1000],"data_offsets":[0,8]}})", DATA);
    EXPECT_THROW(safetensor_to_constant_map(buffer), ov::Exception);
}

TEST(SafetensorsUtils, RejectsShapeOverflow) {
    auto buffer = make_buffer(
        R"({"a":{"dtype":"F32","shape":[4294967296,4294967296,4294967296],"data_offsets":[0,8]}})", DATA);
    EXPECT_THROW(safetensor_to_constant_map(buffer), ov::Exception);
}

// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "openvino/genai/lora_adapter.hpp"

namespace {

// Builds a safetensors file in memory where every tensor is a 1x1 f32 matrix.
ov::Tensor make_safetensors(const std::vector<std::string>& names) {
    std::string header = "{";
    for (size_t i = 0; i < names.size(); ++i) {
        header += (i ? ",\"" : "\"") + names[i] + "\":{\"dtype\":\"F32\",\"shape\":[1,1],\"data_offsets\":[" +
                  std::to_string(i * sizeof(float)) + "," + std::to_string((i + 1) * sizeof(float)) + "]}";
    }
    header += "}";

    const uint64_t header_size = header.size();
    ov::Tensor file(ov::element::u8, {sizeof(header_size) + header.size() + names.size() * sizeof(float)});
    auto* data = file.data<uint8_t>();
    std::memset(data, 0, file.get_byte_size());
    std::memcpy(data, &header_size, sizeof(header_size));
    std::memcpy(data + sizeof(header_size), header.data(), header.size());
    return file;
}

const std::string LAYER = "base_model.model.model.layers.0.self_attn.q_proj";
const std::vector<std::string> LORA = {LAYER + ".lora_A.weight", LAYER + ".lora_B.weight"};

std::vector<std::string> lora_with(const std::string& name) {
    std::vector<std::string> names = LORA;
    names.push_back(name);
    return names;
}

}  // namespace

TEST(LoRAAdapterTest, loads_lora) {
    EXPECT_NO_THROW(ov::genai::Adapter(make_safetensors(LORA)));
}

TEST(LoRAAdapterTest, ignores_unrelated_tensors) {
    EXPECT_NO_THROW(ov::genai::Adapter(make_safetensors(lora_with("text_encoder_3.some_layer.weight"))));
}

class UnsupportedLoRATensorTest : public testing::TestWithParam<std::string> {};

TEST_P(UnsupportedLoRATensorTest, throws) {
    try {
        ov::genai::Adapter adapter(make_safetensors(lora_with(GetParam())));
        FAIL() << "Expected an exception for " << GetParam();
    } catch (const ov::Exception& e) {
        EXPECT_NE(std::string(e.what()).find(GetParam()), std::string::npos) << e.what();
    }
}

INSTANTIATE_TEST_SUITE_P(PeftNames,
                         UnsupportedLoRATensorTest,
                         testing::Values(LAYER + ".lora_magnitude_vector",
                                         LAYER + ".dora_scale",
                                         LAYER + ".lora_B.bias",
                                         "base_model.model.model.embed_tokens.lora_embedding_A",
                                         "base_model.model.model.embed_tokens.lora_embedding_B"));

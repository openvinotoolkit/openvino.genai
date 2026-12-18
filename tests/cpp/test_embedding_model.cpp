// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <sstream>
#include <vector>

#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/pass/serialize.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/properties.hpp"
#include "visual_language/embedding_model.hpp"
#include "visual_language/vlm_model_source.hpp"

using namespace ov::genai;

namespace {

struct TempModelDir {
    std::filesystem::path dir;
    explicit TempModelDir(const std::string& tag) {
        static std::atomic<uint64_t> counter{0};
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        do {
            const auto id = counter.fetch_add(1, std::memory_order_relaxed);
            dir = std::filesystem::temp_directory_path() /
                  ("ov_genai_test_embed_" + tag + "_" + std::to_string(stamp) + "_" + std::to_string(id));
        } while (!std::filesystem::create_directory(dir));
    }
    ~TempModelDir() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

void save_embed_model(const std::shared_ptr<ov::Model>& model, const std::filesystem::path& dir) {
    ov::serialize(model, (dir / "openvino_text_embeddings_model.xml").string());
}

// Pin both sides of graph-matching tests to FP32. Pass {} to test the CPU's actual default.
const ov::AnyMap fp32_properties{ov::hint::inference_precision(ov::element::f32)};

// Destroy the model source and its weights before inference, as in the pipeline constructor.
EmbeddingsModel::Ptr from_memory(const std::shared_ptr<ov::Model>& model,
                                 float scale_emb,
                                 const ov::AnyMap& properties = fp32_properties) {
    std::ostringstream xml, bin;
    ov::pass::Serialize(xml, bin).run_on_model(model);
    const auto bytes = bin.str();
    ov::Tensor weights(ov::element::u8, {bytes.size()});
    std::memcpy(weights.data(), bytes.data(), bytes.size());
    ModelsMap models{{"text_embeddings", {xml.str(), weights}}};
    return EmbeddingsModel::create(VLMModelsMapSource{models, {}}, scale_emb, "CPU", properties);
}

bool uses_lookup(const EmbeddingsModel::Ptr& model) {
    CircularBufferQueueElementGuard<EmbeddingsRequest> guard(model->get_request_queue().get());
    return !guard.get().ireq;
}

std::vector<float> run_reference_cpu(const std::shared_ptr<ov::Model>& model,
                                     const ov::Tensor& input_ids,
                                     float scale_emb,
                                     const ov::AnyMap& properties = fp32_properties) {
    auto scale = ov::op::v0::Constant::create(ov::element::f32, {1}, {scale_emb});
    auto post = std::make_shared<ov::op::v1::Multiply>(model->get_results().front()->input_value(0), scale);
    auto reference = std::make_shared<ov::Model>(ov::OutputVector{post}, model->get_parameters());
    ov::Core core;
    auto compiled = core.compile_model(reference, "CPU", properties);
    auto req = compiled.create_infer_request();
    req.set_input_tensor(input_ids);
    req.infer();
    const auto out = req.get_output_tensor();
    const float* ptr = out.data<const float>();
    return {ptr, ptr + out.get_size()};
}

std::shared_ptr<ov::Model> make_int8_row_scaled_model(size_t vocab,
                                                      size_t hidden,
                                                      float extra_mul,
                                                      ov::element::Type input_et = ov::element::i64) {
    auto input_ids = std::make_shared<ov::op::v0::Parameter>(input_et, ov::PartialShape::dynamic(2));
    std::vector<int8_t> weights(vocab * hidden);
    for (size_t i = 0; i < weights.size(); ++i) {
        weights[i] = static_cast<int8_t>(static_cast<int>(i % 251) - 125);
    }
    std::vector<ov::float16> scales(vocab);
    for (size_t v = 0; v < vocab; ++v) {
        scales[v] = ov::float16(0.01f * static_cast<float>(v + 1));
    }
    auto w_const = ov::op::v0::Constant::create(ov::element::i8, {vocab, hidden}, weights);
    auto w_f32 = std::make_shared<ov::op::v0::Convert>(w_const, ov::element::f32);
    auto s_const = ov::op::v0::Constant::create(ov::element::f16, {vocab, 1}, scales);
    auto s_f32 = std::make_shared<ov::op::v0::Convert>(s_const, ov::element::f32);
    auto dequant = std::make_shared<ov::op::v1::Multiply>(w_f32, s_f32);
    auto axis = ov::op::v0::Constant::create(ov::element::i64, {}, {0});
    auto gather = std::make_shared<ov::op::v8::Gather>(dequant, input_ids, axis);
    auto extra = ov::op::v0::Constant::create(ov::element::f32, {1}, {extra_mul});
    auto scaled = std::make_shared<ov::op::v1::Multiply>(gather, extra);
    auto result = std::make_shared<ov::op::v0::Result>(scaled);
    return std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{input_ids});
}

std::shared_ptr<ov::Model> make_direct_table_model(ov::element::Type table_et, size_t vocab, size_t hidden) {
    auto input_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape::dynamic(2));
    std::vector<float> values(vocab * hidden);
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = 0.25f * static_cast<float>(i) - 3.0f;
    }
    std::shared_ptr<ov::Node> data = ov::op::v0::Constant::create(table_et, {vocab, hidden}, values);
    if (table_et != ov::element::f32) {
        data = std::make_shared<ov::op::v0::Convert>(data, ov::element::f32);
    }
    auto axis = ov::op::v0::Constant::create(ov::element::i64, {}, {0});
    auto gather = std::make_shared<ov::op::v8::Gather>(data, input_ids, axis);
    auto result = std::make_shared<ov::op::v0::Result>(gather);
    return std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{input_ids});
}

TEST(EmbeddingsModelFastCpuTest, HonorsDefaultCpuPrecision) {
    const auto precision = ov::Core().get_property("CPU", ov::hint::inference_precision);
    const bool full_precision = precision == ov::element::f32;
    int64_t ids[] = {0, 3, -1, 7};
    ov::Tensor input(ov::element::i64, {1, 4}, ids);
    const auto check_default = [&](const std::shared_ptr<ov::Model>& model, float factor, bool expect_lookup) {
        auto embed = from_memory(model, factor, {});
        EXPECT_EQ(uses_lookup(embed), expect_lookup) << precision;
        const auto ref = run_reference_cpu(model, input, factor, {});
        CircularBufferQueueElementGuard<EmbeddingsRequest> guard(embed->get_request_queue().get());
        const auto out = embed->infer(guard.get(), input);
        ASSERT_EQ(out.get_size(), ref.size());
        const auto* data = out.data<const float>();
        EXPECT_EQ(std::vector<float>(data, data + out.get_size()), ref);
    };

    // A plain FP16 lookup needs no arithmetic. Even a single scale can introduce rounding.
    auto half = make_direct_table_model(ov::element::f16, 16, 12);
    check_default(half, 1.0f, full_precision || precision == ov::element::f16);
    check_default(half, 1.0137f, full_precision);
    check_default(make_direct_table_model(ov::element::f32, 16, 12), 1.0137f, full_precision);
    check_default(make_int8_row_scaled_model(16, 12, 1.0f), 1.0f, full_precision);
}

TEST(EmbeddingsModelFastCpuTest, RespectsCpuPrecisionHintsAndDeviceProperties) {
    auto model = make_direct_table_model(ov::element::f32, 4, 2);
    for (const auto precision : {ov::element::f16, ov::element::bf16}) {
        EXPECT_FALSE(uses_lookup(from_memory(model, 1.0f, {ov::hint::inference_precision(precision)})));
    }
    const ov::AnyMap device_props{
        {ov::device::properties.name(), ov::AnyMap{{"CPU", ov::AnyMap{ov::num_streams(1)}}}}};
    EXPECT_FALSE(uses_lookup(from_memory(model, 1.0f, device_props)));

    const auto key = ov::hint::inference_precision.name();
    EXPECT_TRUE(uses_lookup(from_memory(model, 1.0f, {{key, std::string("f32")}})));
    for (const auto& invalid : {ov::Any(std::string("invalid")), ov::Any(123)}) {
        try {
            from_memory(model, 1.0f, {{key, invalid}});
            FAIL() << "The CPU plugin should reject an invalid precision";
        } catch (const ov::Exception& error) {
            EXPECT_NE(std::string(error.what()).find(key), std::string::npos) << error.what();
        }
    }
}

TEST(EmbeddingsModelFastCpuTest, Int8RowScaledMatchesCompiledReference) {
    const size_t vocab = 16;
    const size_t hidden = 12;
    const float scale_emb = 2.5f;
    const float extra_mul = 1.5f;
    auto model = make_int8_row_scaled_model(vocab, hidden, extra_mul, ov::element::i64);

    TempModelDir tmp("int8");
    save_embed_model(model, tmp.dir);

    auto embed = EmbeddingsModel::create(VLMDirectoryModelSource{tmp.dir}, scale_emb, "CPU", fp32_properties);
    EXPECT_TRUE(uses_lookup(embed));

    std::vector<int64_t> ids = {0, 3, -1, 15, -16, 7};
    ov::Tensor input(ov::element::i64, {2, 3}, ids.data());
    const auto ref = run_reference_cpu(model, input, scale_emb);

    CircularBufferQueueElementGuard<EmbeddingsRequest> guard(embed->get_request_queue().get());
    ov::Tensor fast = embed->infer(guard.get(), input);
    ASSERT_EQ(fast.get_shape(), (ov::Shape{2, 3, hidden}));
    const float* fast_ptr = fast.data<const float>();
    for (size_t i = 0; i < ref.size(); ++i) {
        EXPECT_NEAR(fast_ptr[i], ref[i], 1e-5f) << "mismatch at index " << i;
    }

    auto embed_mem = from_memory(model, scale_emb);
    EXPECT_TRUE(uses_lookup(embed_mem));
    CircularBufferQueueElementGuard<EmbeddingsRequest> mem_guard(embed_mem->get_request_queue().get());
    ov::Tensor fast_mem = embed_mem->infer(mem_guard.get(), input);
    ASSERT_EQ(fast_mem.get_shape(), (ov::Shape{2, 3, hidden}));
    for (size_t i = 0; i < ref.size(); ++i) {
        EXPECT_NEAR(fast_mem.data<const float>()[i], ref[i], 1e-5f);
    }
}

TEST(EmbeddingsModelFastCpuTest, Int32ParameterAndNonContiguousInputMatchReference) {
    const size_t vocab = 12;
    const size_t hidden = 8;
    const float scale_emb = 1.25f;
    auto model = make_int8_row_scaled_model(vocab, hidden, 1.0f, ov::element::i32);

    auto embed = from_memory(model, scale_emb);
    EXPECT_TRUE(uses_lookup(embed));

    // Create a non-contiguous ROI view [2, 2] sliced from a [2, 4] tensor.
    std::vector<int32_t> backing = {1, 2, 3, 4, 5, -1, 10, 7};
    ov::Tensor full(ov::element::i32, {2, 4}, backing.data());
    ov::Tensor roi(full, {0, 1}, {2, 3});
    ASSERT_FALSE(roi.is_continuous());

    const auto ref = run_reference_cpu(model, roi, scale_emb);
    CircularBufferQueueElementGuard<EmbeddingsRequest> guard(embed->get_request_queue().get());
    ov::Tensor fast = embed->infer(guard.get(), roi);
    ASSERT_EQ(fast.get_shape(), (ov::Shape{2, 2, hidden}));
    for (size_t i = 0; i < ref.size(); ++i) {
        EXPECT_NEAR(fast.data<const float>()[i], ref[i], 1e-5f);
    }
}

TEST(EmbeddingsModelFastCpuTest, InvalidIndicesClearEntireRowsInReusedBuffers) {
    // Gather-8 specifies zero fill. Check it directly, since some CPU compressed Gather kernels
    // leave part of an invalid row unchanged. Start with nonzero data in every output position.
    for (const auto type : {ov::element::i32, ov::element::i64}) {
        auto embed = from_memory(make_int8_row_scaled_model(16, 12, 1.5f, type), 2.5f);
        ASSERT_TRUE(uses_lookup(embed));
        CircularBufferQueueElementGuard<EmbeddingsRequest> guard(embed->get_request_queue().get());
        ov::Tensor backing(type, {2, 4});
        ov::Tensor roi(backing, {0, 1}, {2, 3});
        std::memset(backing.data(), 0, backing.get_byte_size());
        const auto valid = embed->infer(guard.get(), roi);
        ASSERT_EQ(valid.get_shape(), (ov::Shape{2, 2, 12}));
        for (size_t i = 0; i < valid.get_size(); ++i) {
            ASSERT_NE(valid.data<const float>()[i], 0.0f);
        }
        if (type == ov::element::i32) {
            backing.data<int32_t>()[1] = 16;
            backing.data<int32_t>()[6] = -17;
        } else {
            backing.data<int64_t>()[1] = 99;
            backing.data<int64_t>()[6] = -100;
        }
        const auto mixed = embed->infer(guard.get(), roi);
        ASSERT_EQ(mixed.get_shape(), (ov::Shape{2, 2, 12}));
        for (size_t i = 0; i < mixed.get_size(); ++i) {
            const bool invalid = i < 12 || i >= 36;
            EXPECT_EQ(mixed.data<const float>()[i] == 0.0f, invalid) << i;
        }
    }
}

TEST(EmbeddingsModelFastCpuTest, DirectFloatingPointTablesMatchCompiledReference) {
    const size_t vocab = 10;
    const size_t hidden = 8;
    const float scale_emb = 1.75f;
    std::vector<int64_t> ids = {9, 0, 4, -2};
    ov::Tensor input(ov::element::i64, {1, 4}, ids.data());

    for (const auto et : {ov::element::f32, ov::element::f16, ov::element::bf16}) {
        auto model = make_direct_table_model(et, vocab, hidden);
        auto embed = from_memory(model, scale_emb);
        EXPECT_TRUE(uses_lookup(embed)) << "expected fast path for " << et;

        const auto ref = run_reference_cpu(model, input, scale_emb);
        CircularBufferQueueElementGuard<EmbeddingsRequest> guard(embed->get_request_queue().get());
        ov::Tensor fast = embed->infer(guard.get(), input);
        ASSERT_EQ(fast.get_shape(), (ov::Shape{1, 4, hidden}));
        for (size_t i = 0; i < ref.size(); ++i) {
            EXPECT_NEAR(fast.data<const float>()[i], ref[i], 1e-5f) << "et=" << et << " idx=" << i;
        }
    }
}

TEST(EmbeddingsModelFastCpuTest, WidenedInt8DequantizationMatchesCompressedCpuGather) {
    // Gemma 4 exports a half-precision dequantization widened before Gather, then a [1, 1, 1] scale.
    auto ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape::dynamic(2));
    auto indices = std::make_shared<ov::op::v0::Convert>(ids, ov::element::i32);
    auto table = ov::op::v0::Constant::create(ov::element::i8, {2, 4}, {127, -61, 0, 5, -128, 3, 9, -7});
    auto weights = std::make_shared<ov::op::v0::Convert>(table, ov::element::f16);
    auto scale = ov::op::v0::Constant::create(ov::element::f16, {2, 1}, {-0.001f, 0.003f});
    auto dequant = std::make_shared<ov::op::v1::Multiply>(weights, scale);
    auto widened = std::make_shared<ov::op::v0::Convert>(dequant, ov::element::f32);
    auto axis = ov::op::v0::Constant::create(ov::element::i32, {}, {0});
    auto gather = std::make_shared<ov::op::v8::Gather>(widened, indices, axis);
    auto factor = ov::op::v0::Constant::create(ov::element::f32, {1, 1, 1}, {62.0f});
    auto scaled = std::make_shared<ov::op::v1::Multiply>(gather, factor);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{scaled}, ov::ParameterVector{ids});

    int64_t tokens[] = {0, 1, -1, (int64_t{1} << 32) + 1, 0, -2};
    ov::Tensor input(ov::element::i64, {2, 3}, tokens);
    auto default_embed = from_memory(model, 1.0f, {});
    CircularBufferQueueElementGuard<EmbeddingsRequest> default_guard(default_embed->get_request_queue().get());
    const auto default_out = default_embed->infer(default_guard.get(), input);
    const auto* values = default_out.data<const float>();
    EXPECT_EQ(std::vector<float>(values, values + default_out.get_size()), run_reference_cpu(model, input, 1.0f, {}));

    const auto ref = run_reference_cpu(model, input, 1.0f);
    ASSERT_EQ(ref.size(), 24u);
    // ConvertGatherToGatherCompressed widens the row scale before the FP32 product.
    const float product = 127.0f * static_cast<float>(ov::float16(-0.001f));
    ASSERT_NE(product, static_cast<float>(ov::float16(product)));
    EXPECT_EQ(ref[0], product * 62.0f);
    auto embed = from_memory(model, 1.0f);
    ASSERT_TRUE(uses_lookup(embed));
    CircularBufferQueueElementGuard<EmbeddingsRequest> guard(embed->get_request_queue().get());
    const auto out = embed->infer(guard.get(), input);
    ASSERT_EQ(out.get_shape(), (ov::Shape{2, 3, 4}));
    for (size_t i = 0; i < ref.size(); ++i) {
        EXPECT_EQ(out.data<const float>()[i], ref[i]) << i;
    }
}

TEST(EmbeddingsModelFastCpuTest, HalfDequantizationWithDifferentRoundingOrBroadcastStaysCompiled) {
    auto ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape::dynamic(2));
    auto table = ov::op::v0::Constant::create(ov::element::i8, {2, 2}, {127, -3, 0, -11});
    auto weights = std::make_shared<ov::op::v0::Convert>(table, ov::element::f16);
    auto row = ov::op::v0::Constant::create(ov::element::f16, {2, 1}, {0.001f, 0.003f});
    auto col = ov::op::v0::Constant::create(ov::element::f16, {2}, {0.001f, 0.003f});
    auto axis = ov::op::v0::Constant::create(ov::element::i32, {}, {0});
    auto rows = std::make_shared<ov::op::v1::Multiply>(weights, row);
    auto cols = std::make_shared<ov::op::v1::Multiply>(weights, col);
    auto half_gather = std::make_shared<ov::op::v8::Gather>(rows, ids, axis);
    auto late_convert = std::make_shared<ov::op::v0::Convert>(half_gather, ov::element::f32);
    auto wide_cols = std::make_shared<ov::op::v0::Convert>(cols, ov::element::f32);
    auto col_gather = std::make_shared<ov::op::v8::Gather>(wide_cols, ids, axis);
    for (const auto& output : ov::OutputVector{late_convert, col_gather}) {
        auto model = std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{ids});
        EXPECT_FALSE(uses_lookup(from_memory(model, 1.0f)));
    }
}

TEST(EmbeddingsModelFastCpuTest, SquareTableColumnScaleFallsBackToCompiledModel) {
    // Each all-ones row must produce the full column-scale vector.
    const size_t dim = 4;
    auto input_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape::dynamic(2));
    std::vector<int8_t> weights(dim * dim, 1);
    std::vector<float> col_scales = {2.0f, 3.0f, 5.0f, 7.0f};
    auto w_f32 =
        std::make_shared<ov::op::v0::Convert>(ov::op::v0::Constant::create(ov::element::i8, {dim, dim}, weights),
                                              ov::element::f32);
    auto s_1d = ov::op::v0::Constant::create(ov::element::f32, {dim}, col_scales);
    auto dequant = std::make_shared<ov::op::v1::Multiply>(w_f32, s_1d);
    auto axis = ov::op::v0::Constant::create(ov::element::i64, {}, {0});
    auto gather = std::make_shared<ov::op::v8::Gather>(dequant, input_ids, axis);
    auto model = std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(gather)},
                                             ov::ParameterVector{input_ids});

    auto embed = from_memory(model, 1.0f);
    EXPECT_FALSE(uses_lookup(embed));

    std::vector<int64_t> ids = {0, 1};
    ov::Tensor input(ov::element::i64, {1, 2}, ids.data());
    const auto ref = run_reference_cpu(model, input, 1.0f);
    EXPECT_EQ(ref, (std::vector<float>{2, 3, 5, 7, 2, 3, 5, 7}));
    CircularBufferQueueElementGuard<EmbeddingsRequest> guard(embed->get_request_queue().get());
    ov::Tensor out = embed->infer(guard.get(), input);
    ASSERT_EQ(out.get_shape(), (ov::Shape{1, 2, dim}));
    for (size_t i = 0; i < ref.size(); ++i) {
        EXPECT_NEAR(out.data<const float>()[i], ref[i], 1e-5f);
    }
}

TEST(EmbeddingsModelFastCpuTest, DoesNotNarrowInt64IndicesWithoutConvert) {
    auto embed = from_memory(make_direct_table_model(ov::element::f32, 4, 2), 1.0f);
    ASSERT_TRUE(uses_lookup(embed));
    // These out-of-range IDs would alias valid rows if narrowed to 32 bits.
    int64_t ids[] = {(int64_t{1} << 32) + 1, -(int64_t{1} << 32) - 1, int64_t{1} << 31, -1};
    CircularBufferQueueElementGuard<EmbeddingsRequest> guard(embed->get_request_queue().get());
    const auto out = embed->infer(guard.get(), ov::Tensor(ov::element::i64, {1, 4}, ids));
    ASSERT_EQ(out.get_shape(), (ov::Shape{1, 4, 2}));
    const auto* data = out.data<const float>();
    EXPECT_EQ(std::vector<float>(data, data + out.get_size()), (std::vector<float>{0, 0, 0, 0, 0, 0, -1.5f, -1.25f}));
}

TEST(EmbeddingsModelFastCpuTest, PreservesIndexNarrowingAndRejectsLossyWeightConversion) {
    auto ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape::dynamic(2));
    auto table = ov::op::v0::Constant::create(ov::element::f32, {2, 2}, {0.5001f, 1.0002f, 2.0003f, 3.0004f});
    auto axis = ov::op::v0::Constant::create(ov::element::i64, {}, {0});
    auto narrowed = std::make_shared<ov::op::v0::Convert>(ids, ov::element::i32);
    auto narrowing_gather = std::make_shared<ov::op::v8::Gather>(table, narrowed, axis);
    auto direct_gather = std::make_shared<ov::op::v8::Gather>(table, ids, axis);
    auto half = std::make_shared<ov::op::v0::Convert>(direct_gather, ov::element::f16);
    auto widened = std::make_shared<ov::op::v0::Convert>(half, ov::element::f32);

    for (const auto& output : ov::OutputVector{narrowing_gather, widened}) {
        SCOPED_TRACE(output.get_node()->get_type_name());
        auto model = std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{ids});
        auto embed = from_memory(model, 1.0f, {ov::hint::inference_precision(ov::element::f32)});
        EXPECT_EQ(uses_lookup(embed), output.get_node() == narrowing_gather.get());

        int64_t tokens[] = {1, (int64_t{1} << 32) + 1, -(int64_t{1} << 32) - 1, int64_t{1} << 31};
        ov::Tensor input(ov::element::i64, {1, 4}, tokens);
        const auto ref = run_reference_cpu(model, input, 1.0f);
        CircularBufferQueueElementGuard<EmbeddingsRequest> guard(embed->get_request_queue().get());
        const auto out = embed->infer(guard.get(), input);
        ASSERT_EQ(out.get_size(), ref.size());
        for (size_t i = 0; i < ref.size(); ++i) {
            EXPECT_NEAR(out.data<const float>()[i], ref[i], 1e-5f);
        }
    }
}

TEST(EmbeddingsModelFastCpuTest, RankExpandingMultiplyAndCustomPropertiesFallBack) {
    // 1) Rank-4 [1, 1, 1, 1] scalar Multiply changes output rank and must not take the fast path.
    auto input_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape::dynamic(2));
    std::vector<float> vals(8 * 4, 1.0f);
    auto table = ov::op::v0::Constant::create(ov::element::f32, {8, 4}, vals);
    auto axis = ov::op::v0::Constant::create(ov::element::i64, {}, {0});
    auto gather = std::make_shared<ov::op::v8::Gather>(table, input_ids, axis);
    auto rank4_scale = ov::op::v0::Constant::create(ov::element::f32, {1, 1, 1, 1}, {2.0f});
    auto mul4 = std::make_shared<ov::op::v1::Multiply>(gather, rank4_scale);
    auto rank4_model = std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(mul4)},
                                                   ov::ParameterVector{input_ids});

    auto embed_rank4 = from_memory(rank4_model, 1.0f);
    EXPECT_FALSE(uses_lookup(embed_rank4));

    // 2) An explicit CPU stream count must bypass the fast path.
    auto direct_model = make_direct_table_model(ov::element::f32, 8, 4);
    auto embed_prop = from_memory(direct_model, 1.0f, {ov::num_streams(1)});
    EXPECT_FALSE(uses_lookup(embed_prop));
    const ov::AnyMap per_model{
        {"MODEL_PROPERTIES", ov::AnyMap{{"text_embeddings", ov::AnyMap{ov::enable_profiling(true)}}}}};
    EXPECT_FALSE(uses_lookup(from_memory(direct_model, 1.0f, per_model)));
    auto other_role = fp32_properties;
    other_role["MODEL_PROPERTIES"] = ov::AnyMap{{"language_model", ov::AnyMap{ov::num_streams(1)}}};
    EXPECT_TRUE(uses_lookup(from_memory(direct_model, 1.0f, other_role)));
}

TEST(EmbeddingsModelFastCpuTest, UnsupportedGraphFallsBackToCompiledModel) {
    auto input_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape::dynamic(2));
    std::vector<float> vals(8 * 4, 1.0f);
    auto table = ov::op::v0::Constant::create(ov::element::f32, {8, 4}, vals);
    auto axis = ov::op::v0::Constant::create(ov::element::i64, {}, {0});
    auto gather = std::make_shared<ov::op::v8::Gather>(table, input_ids, axis);
    auto bias = ov::op::v0::Constant::create(ov::element::f32, {1, 4}, {0.5f, 1.0f, 1.5f, 2.0f});
    auto added = std::make_shared<ov::op::v1::Add>(gather, bias);
    auto result = std::make_shared<ov::op::v0::Result>(added);
    auto model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{input_ids});

    auto embed = from_memory(model, 2.0f);
    EXPECT_FALSE(uses_lookup(embed));

    std::vector<int64_t> ids = {0, 3};
    ov::Tensor input(ov::element::i64, {1, 2}, ids.data());
    const auto ref = run_reference_cpu(model, input, 2.0f);
    CircularBufferQueueElementGuard<EmbeddingsRequest> guard(embed->get_request_queue().get());
    ov::Tensor out = embed->infer(guard.get(), input);
    ASSERT_EQ(out.get_shape(), (ov::Shape{1, 2, 4}));
    for (size_t i = 0; i < ref.size(); ++i) {
        EXPECT_NEAR(out.data<const float>()[i], ref[i], 1e-5f);
    }
}

TEST(EmbeddingsModelFastCpuTest, AcceptsScalarInt8ScaleAndWidenedIndices) {
    auto ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape::dynamic(2));
    auto indices = std::make_shared<ov::op::v0::Convert>(ids, ov::element::i64);
    auto data = ov::op::v0::Constant::create(ov::element::i8, {2, 2}, {-1, 2, 3, -4});
    auto weights = std::make_shared<ov::op::v0::Convert>(data, ov::element::f32);
    auto scale = ov::op::v0::Constant::create(ov::element::f32, {}, {0.25f});
    auto dequant = std::make_shared<ov::op::v1::Multiply>(scale, weights);
    auto axis = ov::op::v0::Constant::create(ov::element::i32, {}, {0});
    auto gather = std::make_shared<ov::op::v8::Gather>(dequant, indices, axis);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{gather}, ov::ParameterVector{ids});
    auto embed = from_memory(model, 2.0f);
    ASSERT_TRUE(uses_lookup(embed));

    int32_t tokens[] = {-2, -1, 2, -3};
    ov::Tensor input(ov::element::i32, {1, 4}, tokens);
    CircularBufferQueueElementGuard<EmbeddingsRequest> guard(embed->get_request_queue().get());
    const auto out = embed->infer(guard.get(), input);
    const std::vector<float> ref = {-0.5f, 1.0f, 1.5f, -2.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ASSERT_EQ(out.get_size(), ref.size());
    for (size_t i = 0; i < ref.size(); ++i) {
        EXPECT_FLOAT_EQ(out.data<const float>()[i], ref[i]);
    }
}

TEST(EmbeddingsModelFastCpuTest, KeepsRequestOutputsIndependentAcrossShapeChanges) {
    auto embed = from_memory(make_direct_table_model(ov::element::f32, 4, 2), 1.0f);
    ASSERT_TRUE(uses_lookup(embed));
    CircularBufferQueueElementGuard<EmbeddingsRequest> first(embed->get_request_queue().get());
    CircularBufferQueueElementGuard<EmbeddingsRequest> second(embed->get_request_queue().get());
    int64_t tokens[] = {0, 1, 2, 3};
    const auto held = embed->infer(first.get(), ov::Tensor(ov::element::i64, {1, 1}, tokens));
    for (size_t count : {1, 3, 2}) {
        const auto out = embed->infer(second.get(), ov::Tensor(ov::element::i64, {1, count}, tokens + 1), true);
        EXPECT_EQ(out.get_shape(), (ov::Shape{1, count, 2}));
        EXPECT_NE(out.data(), held.data());
        EXPECT_FLOAT_EQ(out.data<const float>()[0], -2.5f);
        EXPECT_EQ(held.get_shape(), (ov::Shape{1, 1, 2}));
        EXPECT_FLOAT_EQ(held.data<const float>()[0], -3.0f);
    }
}

TEST(EmbeddingsModelFastCpuTest, ChecksIndexTypeAndShape) {
    auto model = make_direct_table_model(ov::element::f32, 4, 2);
    model->reshape(ov::PartialShape{1, -1});
    auto embed = from_memory(model, 1.0f);
    ASSERT_TRUE(uses_lookup(embed));
    CircularBufferQueueElementGuard<EmbeddingsRequest> guard(embed->get_request_queue().get());
    EXPECT_THROW(embed->infer(guard.get(), ov::Tensor(ov::element::i32, {1, 2})), ov::Exception);
    EXPECT_THROW(embed->infer(guard.get(), ov::Tensor(ov::element::i64, {2, 1})), ov::Exception);
    EXPECT_THROW(embed->infer(guard.get(), ov::Tensor(ov::element::i64, {2})), ov::Exception);
    const auto empty = embed->infer(guard.get(), ov::Tensor(ov::element::i64, {1, 0}));
    EXPECT_EQ(empty.get_shape(), (ov::Shape{1, 0, 2}));
}

TEST(EmbeddingsModelFastCpuTest, AsymmetricDequantizationStaysCompiled) {
    auto ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape::dynamic(2));
    auto table = ov::op::v0::Constant::create(ov::element::i8, {2, 2}, {-4, 2, 0, 3});
    auto weights = std::make_shared<ov::op::v0::Convert>(table, ov::element::f32);
    auto zero = ov::op::v0::Constant::create(ov::element::f32, {}, {1.0f});
    auto centered = std::make_shared<ov::op::v1::Subtract>(weights, zero);
    auto scale = ov::op::v0::Constant::create(ov::element::f32, {2, 1}, {0.5f, 0.25f});
    auto dequant = std::make_shared<ov::op::v1::Multiply>(centered, scale);
    auto axis = ov::op::v0::Constant::create(ov::element::i64, {}, {0});
    auto gather = std::make_shared<ov::op::v8::Gather>(dequant, ids, axis);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{gather}, ov::ParameterVector{ids});
    auto embed = from_memory(model, 1.0f);
    ASSERT_FALSE(uses_lookup(embed));
    int64_t index = 1;
    CircularBufferQueueElementGuard<EmbeddingsRequest> guard(embed->get_request_queue().get());
    const auto out = embed->infer(guard.get(), ov::Tensor(ov::element::i64, {1, 1}, &index));
    ASSERT_EQ(out.get_size(), 2u);
    EXPECT_FLOAT_EQ(out.data<const float>()[0], -0.25f);
    EXPECT_FLOAT_EQ(out.data<const float>()[1], 0.5f);
}

TEST(EmbeddingsModelFastCpuTest, OtherGatherVersionsAndAxesStayCompiled) {
    auto ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape::dynamic(2));
    auto table = ov::op::v0::Constant::create(ov::element::f32, {2, 2}, {1, 2, 3, 4});
    auto axis_zero = ov::op::v0::Constant::create(ov::element::i64, {}, {0});
    auto axis_one = ov::op::v0::Constant::create(ov::element::i64, {}, {1});
    auto old_gather = std::make_shared<ov::op::v7::Gather>(table, ids, axis_zero);
    auto columns = std::make_shared<ov::op::v8::Gather>(table, ids, axis_one);
    for (const auto& output : ov::OutputVector{old_gather, columns}) {
        auto model = std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{ids});
        EXPECT_FALSE(uses_lookup(from_memory(model, 1.0f)));
    }
}

TEST(EmbeddingsModelFastCpuTest, WidensHalfAfterGatherAndPreservesPostOpOrder) {
    auto ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape::dynamic(2));
    auto table = ov::op::v0::Constant::create(ov::element::f16, {2, 2}, {1, 2, 3, 4});
    auto axis = ov::op::v0::Constant::create(ov::element::i64, {}, {0});
    auto gather = std::make_shared<ov::op::v8::Gather>(table, ids, axis);
    auto widened = std::make_shared<ov::op::v0::Convert>(gather, ov::element::f32);
    // For row 1, (3 * 0.3f) * 1.02f differs from 3 * (0.3f * 1.02f) by one ULP.
    auto factor = ov::op::v0::Constant::create(ov::element::f32, {}, {0.3f});
    auto scaled = std::make_shared<ov::op::v1::Multiply>(factor, widened);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{scaled}, ov::ParameterVector{ids});
    auto embed = from_memory(model, 1.02f);
    ASSERT_TRUE(uses_lookup(embed));
    int64_t index = 1;
    CircularBufferQueueElementGuard<EmbeddingsRequest> guard(embed->get_request_queue().get());
    const auto out = embed->infer(guard.get(), ov::Tensor(ov::element::i64, {1, 1}, &index));
    ASSERT_EQ(out.get_size(), 2u);
    EXPECT_EQ(out.data<const float>()[0], (3.0f * 0.3f) * 1.02f);
    EXPECT_EQ(out.data<const float>()[1], (4.0f * 0.3f) * 1.02f);
}

}  // namespace

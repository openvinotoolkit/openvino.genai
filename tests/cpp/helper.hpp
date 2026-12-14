// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <typeinfo>
#include <vector>

#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/runtime/core.hpp"

std::shared_ptr<ov::Model> get_dummy_model(ov::Core core, size_t num_layers);

std::shared_ptr<ov::Model> get_dummy_hybrid_model(ov::Core core, size_t kv_num_layers, size_t la_num_layers);

inline ov::Tensor i64_tensor(const std::vector<int64_t>& values, const ov::Shape& shape) {
    ov::Tensor tensor(ov::element::i64, shape);
    std::copy(values.begin(), values.end(), tensor.data<int64_t>());
    return tensor;
}

inline std::shared_ptr<ov::op::v0::Parameter> add_parameter(ov::ParameterVector& parameters,
                                                             const std::string& name,
                                                             const ov::element::Type& type,
                                                             const ov::PartialShape& shape) {
    auto parameter = std::make_shared<ov::op::v0::Parameter>(type, shape);
    parameter->output(0).get_tensor().set_names({name});
    parameters.push_back(parameter);
    return parameter;
}

// Logits [row_tokens.size(), 1, vocab_size] whose row r is one-hot on row_tokens[r].
inline std::shared_ptr<ov::op::v0::Constant> make_one_hot_logits(const std::vector<int64_t>& row_tokens,
                                                                 size_t vocab_size) {
    std::vector<float> rows(row_tokens.size() * vocab_size, 0.0f);
    for (size_t row = 0; row < row_tokens.size(); ++row) {
        rows[row * vocab_size + static_cast<size_t>(row_tokens[row])] = 1.0f;
    }
    auto logits = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{row_tokens.size(), 1, vocab_size}, rows);
    logits->output(0).get_tensor().set_names({"logits"});
    return logits;
}

// The first input (input_ids or inputs_embeds), then the paged attention inputs every test model takes.
inline ov::ParameterVector make_paged_attention_parameters(
    const std::string& input_name = "input_ids",
    const ov::element::Type& input_type = ov::element::i64,
    const ov::PartialShape& input_shape = ov::PartialShape::dynamic(1),
    const ov::PartialShape& position_ids_shape = ov::PartialShape::dynamic(1)) {
    ov::ParameterVector parameters;
    add_parameter(parameters, input_name, input_type, input_shape);
    add_parameter(parameters, "position_ids", ov::element::i64, position_ids_shape);
    for (const char* name : {"past_lens", "subsequence_begins", "block_indices", "block_indices_begins"}) {
        add_parameter(parameters, name, ov::element::i32, ov::PartialShape::dynamic(1));
    }
    add_parameter(parameters, "max_context_len", ov::element::i32, ov::PartialShape{});
    return parameters;
}

// Same exception type and message: failures crossing threads or handles may be copies of the original.
inline void expect_same_exception(const std::exception_ptr& actual, const std::exception_ptr& expected) {
    ASSERT_NE(actual, nullptr);
    ASSERT_NE(expected, nullptr);
    try {
        std::rethrow_exception(expected);
    } catch (const std::exception& expected_error) {
        try {
            std::rethrow_exception(actual);
        } catch (const std::exception& actual_error) {
            EXPECT_EQ(typeid(actual_error), typeid(expected_error));
            EXPECT_STREQ(actual_error.what(), expected_error.what());
        } catch (...) {
            FAIL() << "Actual failure is not a std::exception";
        }
    } catch (...) {
        FAIL() << "Expected failure is not a std::exception";
    }
}

inline std::exception_ptr capture_failure(const std::function<void()>& operation) {
    try {
        operation();
    } catch (...) {
        return std::current_exception();
    }
    return nullptr;
}

// A loose substring of the assert message, so a test fails if some other check fired first.
inline void expect_ov_failure_mentioning(const std::exception_ptr& failure, const std::string& message_part) {
    ASSERT_NE(failure, nullptr);
    try {
        std::rethrow_exception(failure);
    } catch (const ov::Exception& error) {
        EXPECT_NE(std::string{error.what()}.find(message_part), std::string::npos) << error.what();
    } catch (...) {
        FAIL() << "Expected an ov::Exception";
    }
}

// Sets OPENVINO_LOG_LEVEL for one test and restores the previous value, even when the test throws.
class ScopedLogLevel {
public:
    explicit ScopedLogLevel(const char* value) {
        if (const char* previous = std::getenv("OPENVINO_LOG_LEVEL")) {
            m_previous = previous;
        }
        set(value);
    }
    ~ScopedLogLevel() {
        set(m_previous ? m_previous->c_str() : nullptr);
    }

private:
    static void set(const char* value) {
#ifdef _WIN32
        _putenv_s("OPENVINO_LOG_LEVEL", value ? value : "");
#else
        if (value) {
            setenv("OPENVINO_LOG_LEVEL", value, 1);
        } else {
            unsetenv("OPENVINO_LOG_LEVEL");
        }
#endif
    }

    std::optional<std::string> m_previous;
};

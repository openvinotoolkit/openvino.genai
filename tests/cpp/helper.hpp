// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <gtest/gtest.h>

#include <exception>
#include <cstdlib>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <typeinfo>
#include <vector>

#include "openvino/runtime/core.hpp"

std::shared_ptr<ov::Model> get_dummy_model(ov::Core core, size_t num_layers);

std::shared_ptr<ov::Model> get_dummy_hybrid_model(ov::Core core, size_t kv_num_layers, size_t la_num_layers);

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

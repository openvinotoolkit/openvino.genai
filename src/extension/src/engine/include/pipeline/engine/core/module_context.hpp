// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Stable, read-only module authoring views.

#pragma once

#include "pipeline/engine/schema/module_desc.hpp"

#include "openvino/core/except.hpp"

#include <algorithm>
#include <cctype>
#include <optional>
#include <sstream>
#include <string>
#include <type_traits>

namespace ov {
namespace pipeline {

namespace detail {

template <typename T>
struct always_false : std::false_type {};

inline std::string to_lower_ascii(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    return value;
}

template <typename T>
std::optional<T> parse_param_value(const std::string& raw) {
    if constexpr (std::is_same_v<T, std::string>) {
        return raw;
    } else if constexpr (std::is_same_v<T, bool>) {
        const std::string normalized = to_lower_ascii(raw);
        if (normalized == "1" || normalized == "true" || normalized == "yes" || normalized == "on") {
            return true;
        }
        if (normalized == "0" || normalized == "false" || normalized == "no" || normalized == "off") {
            return false;
        }
        return std::nullopt;
    } else if constexpr (std::is_integral_v<T>) {
        std::istringstream stream(raw);
        T value{};
        char tail = 0;
        if (!(stream >> value) || (stream >> tail)) {
            return std::nullopt;
        }
        return value;
    } else if constexpr (std::is_floating_point_v<T>) {
        std::istringstream stream(raw);
        T value{};
        char tail = 0;
        if (!(stream >> value) || (stream >> tail)) {
            return std::nullopt;
        }
        return value;
    } else {
        static_assert(always_false<T>::value, "Unsupported ModuleConfigView::param_as<T>() type");
    }
}

}  // namespace detail

class ModuleConfigView {
public:
    explicit ModuleConfigView(const IBaseModuleDesc* desc = nullptr) : m_desc(desc) {}

    const std::string& module_name() const { return desc().name; }
    const std::string& declared_type_name() const { return desc().type_name; }
    const std::string& model_type() const { return desc().model_type; }
    const std::string& device() const { return desc().device; }
    ExecutionMode execution_mode() const { return desc().execution_mode; }
    size_t parse_index() const { return desc().parse_index; }
    const std::vector<InputPort>& inputs() const { return desc().inputs; }
    const std::vector<OutputPort>& outputs() const { return desc().outputs; }
    const std::unordered_map<std::string, std::string>& params() const { return desc().params; }

    bool has_input(const std::string& name) const { return desc().has_input(name); }
    bool has_output(const std::string& name) const { return desc().has_output(name); }
    bool has_param(const std::string& name) const { return desc().params.find(name) != desc().params.end(); }

    std::optional<std::string> param(const std::string& name) const {
        const auto it = desc().params.find(name);
        if (it == desc().params.end()) {
            return std::nullopt;
        }
        return it->second;
    }

    template <typename T>
    std::optional<T> param_as(const std::string& name) const {
        const auto value = param(name);
        if (!value.has_value()) {
            return std::nullopt;
        }
        return detail::parse_param_value<T>(*value);
    }

private:
    const IBaseModuleDesc& desc() const {
        OPENVINO_ASSERT(m_desc != nullptr, "ModuleConfigView is not initialized");
        return *m_desc;
    }

    const IBaseModuleDesc* m_desc;
};

class ModuleContext {
public:
    ModuleContext(const IBaseModuleDesc* module_desc = nullptr, const PipelineDesc* pipeline_desc = nullptr)
        : m_config(module_desc), m_pipeline_desc(pipeline_desc) {}

    const ModuleConfigView& config() const { return m_config; }
    const std::string& pipeline_model_type() const { return pipeline().model_type; }
    ExecutionMode pipeline_execution_mode() const { return pipeline().execution_mode; }

private:
    const PipelineDesc& pipeline() const {
        OPENVINO_ASSERT(m_pipeline_desc != nullptr, "ModuleContext is not initialized");
        return *m_pipeline_desc;
    }

    ModuleConfigView m_config;
    const PipelineDesc* m_pipeline_desc;
};

}  // namespace pipeline
}  // namespace ov

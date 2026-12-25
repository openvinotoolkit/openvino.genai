// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "engine/utils/compile_cache_resolver.hpp"

#include "openvino/runtime/properties.hpp"
#include "pipeline/engine/core/exceptions.hpp"

#include <algorithm>
#include <filesystem>

namespace ov {
namespace pipeline {
namespace utils {

ov::AnyMap with_cache_dir_property(const IBaseModuleDesc& desc, ov::AnyMap properties) {
    const auto it = desc.params.find("cache_dir");
    if (it == desc.params.end() || it->second.empty()) {
        return properties;
    }
    std::filesystem::path dir(it->second);
    if (dir.is_relative()) {
        dir = (desc.config_root_path / dir).lexically_normal();
    }
    properties[ov::cache_dir.name()] = dir.string();
    return properties;
}

void check_bundle_cache_dir(const std::filesystem::path& bundle_dir, const std::string& value) {
    namespace fs = std::filesystem;
    if (value.empty()) {
        return;
    }
    const fs::path dir(value);
    bool inside = !dir.has_root_name() && !dir.has_root_directory();
    if (inside) {
        fs::path root = fs::weakly_canonical(fs::absolute(bundle_dir));
        if (!root.has_filename()) {
            root = root.parent_path();  // "<dir>/" keeps an empty last element, which would fail the prefix comparison
        }
        // lexically_normal() first: in "nonexist/../linked/cache" the ".." only cancels the part of the path that does not
        // exist, so a weakly_canonical() of the whole path never reaches the symbolic link `linked` -- and the directory
        // it points to, outside the bundle, would pass for the link itself.
        const fs::path normalized = (fs::absolute(bundle_dir) / dir).lexically_normal();
        const fs::path target = fs::weakly_canonical(normalized);
        inside = std::mismatch(root.begin(), root.end(), target.begin(), target.end()).first == root.end();
    }
    if (!inside) {
        throw PipelineException("'cache_dir' = '" + value + "' leaves the model directory '" + bundle_dir.string() +
                                "' and was rejected");
    }
}

}  // namespace utils
}  // namespace pipeline
}  // namespace ov

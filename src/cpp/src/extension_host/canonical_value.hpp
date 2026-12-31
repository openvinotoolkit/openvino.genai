// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "openvino/core/any.hpp"

namespace ov {
namespace genai {
namespace detail {

/**
 * Validates `value` against the canonical value set and returns a normalized copy: narrow integers become int64_t /
 * uint64_t, float becomes double, containers are rebuilt recursively. Throws ov::Exception with the key path
 * (rooted at `path`) for any other type. GenericStreamerCallback is accepted here.
 */
ov::AnyMap canonicalize_inputs(const ov::AnyMap& value, const std::string& path);

/**
 * Validates and re-creates the extension output inside the host DSO: every ov::Any wrapper is rebuilt and empty
 * tensors are dropped from maps. Extension libraries are never unloaded, so tensors need no keep-alive. Callbacks are
 * rejected.
 */
ov::AnyMap rewrap_outputs(const ov::AnyMap& value, const std::string& path);

/** Host memory ranges of every tensor of a canonical map, recursively. */
using ByteRanges = std::vector<std::pair<const uint8_t*, const uint8_t*>>;

ByteRanges tensor_ranges(const ov::AnyMap& map);

/**
 * Replaces every tensor of `map` (recursively) that overlaps a range of `borrowed` by an owning copy. A tensor the
 * caller still owns -- an input handed back by the extension, a chunk the callback may keep -- must not be released with
 * the caller's buffer.
 */
void detach_borrowed(ov::AnyMap& map, const ByteRanges& borrowed);

}  // namespace detail
}  // namespace genai
}  // namespace ov

// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "extension_host/canonical_value.hpp"

#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>

#if defined(__GNUC__) || defined(__clang__)
#    include <cxxabi.h>
#endif

#include "openvino/core/except.hpp"
#include "openvino/genai/dev/generic_streamer.hpp"
#include "openvino/runtime/remote_tensor.hpp"
#include "openvino/runtime/tensor.hpp"

namespace ov {
namespace genai {
namespace detail {

namespace {

struct Context {
    bool outputs;  // false: inputs (callbacks allowed), true: outputs (re-wrap)
};

std::string type_name(const ov::Any& value) {
    const char* raw = value.type_info().name();
#if defined(__GNUC__) || defined(__clang__)
    int status = 0;
    std::unique_ptr<char, void (*)(void*)> demangled(abi::__cxa_demangle(raw, nullptr, nullptr, &status), std::free);
    if (status == 0 && demangled) {
        return demangled.get();
    }
#endif
    return raw;
}

template <typename Src, typename Dst>
bool convert_scalar(const ov::Any& value, ov::Any& out) {
    if (!value.is<Src>()) {
        return false;
    }
    out = ov::Any(static_cast<Dst>(value.as<Src>()));
    return true;
}

template <typename Src, typename Dst>
bool convert_vector(const ov::Any& value, ov::Any& out) {
    if (!value.is<std::vector<Src>>()) {
        return false;
    }
    const auto& src = value.as<std::vector<Src>>();
    std::vector<Dst> dst;
    dst.reserve(src.size());
    for (const auto& item : src) {
        dst.push_back(static_cast<Dst>(item));
    }
    out = ov::Any(std::move(dst));
    return true;
}

ov::Any canonicalize_any(const ov::Any& value, const std::string& path, const Context& ctx);

// The bytes a plain tensor occupies. A remote tensor has no host pointer, and an empty one has no range at all.
std::pair<const uint8_t*, const uint8_t*> byte_range(const ov::Tensor& tensor) {
    if (!tensor || tensor.is<ov::RemoteTensor>() || tensor.get_size() == 0) {
        return {nullptr, nullptr};
    }
    const auto type = tensor.get_element_type();
    const uint8_t* begin;
    size_t bytes = tensor.get_byte_size();
    if (type == ov::element::string) {
        begin = reinterpret_cast<const uint8_t*>(tensor.data<std::string>());
    } else {
        begin = static_cast<const uint8_t*>(tensor.data());
        if (type.bitwidth() >= 8) {
            // A strided (ROI) view spans more than get_byte_size(), which covers the elements of the innermost rows only.
            const auto& shape = tensor.get_shape();
            const auto strides = tensor.get_strides();
            bytes = type.size();
            for (size_t i = 0; i < shape.size(); ++i) {
                bytes += (shape[i] - 1) * strides[i];
            }
        }
    }
    return {begin, begin + bytes};
}

void collect_ranges(const ov::Tensor& tensor, ByteRanges& ranges) {
    const auto range = byte_range(tensor);
    if (range.first != nullptr) {
        ranges.push_back(range);
    }
}

// A nested map -- in a map value or in an element of a std::vector<ov::AnyMap> -- is walked by the ov::AnyMap overload.
// Declared before the ov::Any overload so that the std::vector<ov::AnyMap> element call below resolves to the map
// overload (a forward declaration only; `using MapWalker = void(ov::AnyMap&, ...)` would bind it to the Any value).
void collect_ranges(const ov::AnyMap& map, ByteRanges& ranges);

void collect_ranges(const ov::Any& value, ByteRanges& ranges) {
    if (value.is<ov::Tensor>()) {
        collect_ranges(value.as<ov::Tensor>(), ranges);
    } else if (value.is<std::vector<ov::Tensor>>()) {
        for (const auto& tensor : value.as<std::vector<ov::Tensor>>()) {
            collect_ranges(tensor, ranges);
        }
    } else if (value.is<ov::AnyMap>()) {
        collect_ranges(value.as<ov::AnyMap>(), ranges);
    } else if (value.is<std::vector<ov::AnyMap>>()) {
        for (const auto& map : value.as<std::vector<ov::AnyMap>>()) {
            collect_ranges(map, ranges);
        }
    }
}

void collect_ranges(const ov::AnyMap& map, ByteRanges& ranges) {
    for (const auto& [key, value] : map) {
        collect_ranges(value, ranges);
    }
}

ov::Tensor detach(const ov::Tensor& tensor, const ByteRanges& borrowed) {
    const auto range = byte_range(tensor);
    for (const auto& [from, to] : borrowed) {
        if (range.first != nullptr && range.first < to && from < range.second) {
            ov::Tensor copy(tensor.get_element_type(), tensor.get_shape());
            tensor.copy_to(copy);
            return copy;
        }
    }
    return tensor;
}

// Returns nullopt when the value holds no tensor and no nested map: it needs no rebuild then. A map in a value is copied,
// detached and returned, so a nested tensor is detached wherever it sits.
std::optional<ov::Any> detach_value(const ov::Any& value, const ByteRanges& borrowed) {
    if (value.is<ov::Tensor>()) {
        return ov::Any(detach(value.as<ov::Tensor>(), borrowed));
    }
    if (value.is<std::vector<ov::Tensor>>()) {
        std::vector<ov::Tensor> tensors;
        for (const auto& tensor : value.as<std::vector<ov::Tensor>>()) {
            tensors.push_back(detach(tensor, borrowed));
        }
        return ov::Any(std::move(tensors));
    }
    if (value.is<ov::AnyMap>()) {
        ov::AnyMap map = value.as<ov::AnyMap>();
        for (auto& [key, item] : map) {
            if (auto detached = detach_value(item, borrowed)) {
                item = std::move(*detached);
            }
        }
        return ov::Any(std::move(map));
    }
    if (value.is<std::vector<ov::AnyMap>>()) {
        auto maps = value.as<std::vector<ov::AnyMap>>();
        for (auto& map : maps) {
            for (auto& [key, item] : map) {
                if (auto detached = detach_value(item, borrowed)) {
                    item = std::move(*detached);
                }
            }
        }
        return ov::Any(std::move(maps));
    }
    return std::nullopt;
}

ov::AnyMap canonicalize_map(const ov::AnyMap& map, const std::string& path, const Context& ctx) {
    ov::AnyMap result;
    for (const auto& [key, item] : map) {
        const std::string item_path = path.empty() ? key : path + "." + key;
        if (ctx.outputs && (item.empty() || (item.is<ov::Tensor>() && !item.as<ov::Tensor>()))) {
            continue;  // empty value / tensor means "not produced" (e.g. streaming mode)
        }
        result.emplace(key, canonicalize_any(item, item_path, ctx));
    }
    return result;
}

ov::Any canonicalize_any(const ov::Any& value, const std::string& path, const Context& ctx) {
    ov::Any out;
    if (value.empty() || value.is<std::monostate>()) {
        return ov::Any{};
    }

    // `long` / `unsigned long` are distinct ov::Any alternatives from `long long` / `unsigned long long` (MSVC: 32 bit,
    // LP64 Unix: 64 bit). On LP64 they are the very same types as int64_t / uint64_t, which the branches below already
    // cover: skipping them there keeps every ov::Any type reachable exactly once (and the chain a few checks shorter).
    [[maybe_unused]] constexpr bool kHasDistinctLong = !std::is_same<long, int64_t>::value;
    [[maybe_unused]] constexpr bool kHasDistinctUnsignedLong = !std::is_same<unsigned long, uint64_t>::value;

    // scalars
    if (convert_scalar<bool, bool>(value, out) || convert_scalar<std::string, std::string>(value, out) ||
        convert_scalar<int64_t, int64_t>(value, out) || convert_scalar<int32_t, int64_t>(value, out) ||
        convert_scalar<int16_t, int64_t>(value, out) || convert_scalar<int8_t, int64_t>(value, out) ||
        convert_scalar<long long, int64_t>(value, out) || convert_scalar<uint64_t, uint64_t>(value, out) ||
        convert_scalar<uint32_t, uint64_t>(value, out) || convert_scalar<uint16_t, uint64_t>(value, out) ||
        convert_scalar<uint8_t, uint64_t>(value, out) || convert_scalar<unsigned long long, uint64_t>(value, out) ||
        (kHasDistinctLong && convert_scalar<long, int64_t>(value, out)) ||
        (kHasDistinctUnsignedLong && convert_scalar<unsigned long, uint64_t>(value, out)) ||
        convert_scalar<double, double>(value, out) || convert_scalar<float, double>(value, out)) {
        return out;
    }
    if (value.is<const char*>()) {
        return ov::Any(std::string(value.as<const char*>()));
    }

    // arrays
    if (convert_vector<bool, bool>(value, out) || convert_vector<std::string, std::string>(value, out) ||
        convert_vector<int64_t, int64_t>(value, out) || convert_vector<int32_t, int64_t>(value, out) ||
        convert_vector<int16_t, int64_t>(value, out) || convert_vector<int8_t, int64_t>(value, out) ||
        convert_vector<long long, int64_t>(value, out) || convert_vector<uint64_t, uint64_t>(value, out) ||
        convert_vector<uint32_t, uint64_t>(value, out) || convert_vector<uint16_t, uint64_t>(value, out) ||
        convert_vector<uint8_t, uint64_t>(value, out) ||
        convert_vector<unsigned long long, uint64_t>(value, out) || convert_vector<double, double>(value, out) ||
        (kHasDistinctLong && convert_vector<long, int64_t>(value, out)) ||
        (kHasDistinctUnsignedLong && convert_vector<unsigned long, uint64_t>(value, out)) ||
        convert_vector<float, double>(value, out)) {
        return out;
    }

    // tensors
    if (value.is<ov::Tensor>()) {
        return ov::Any(value.as<ov::Tensor>());
    }
    if (value.is<std::vector<ov::Tensor>>()) {
        return ov::Any(value.as<std::vector<ov::Tensor>>());
    }

    // nested maps
    if (value.is<ov::AnyMap>()) {
        return ov::Any(canonicalize_map(value.as<ov::AnyMap>(), path, ctx));
    }
    if (value.is<std::vector<ov::AnyMap>>()) {
        std::vector<ov::AnyMap> maps;
        size_t index = 0;
        for (const auto& map : value.as<std::vector<ov::AnyMap>>()) {
            maps.push_back(canonicalize_map(map, path + "[" + std::to_string(index++) + "]", ctx));
        }
        return ov::Any(std::move(maps));
    }

    // callbacks (inputs only)
    if (value.is<dev::GenericStreamerCallback>()) {
        OPENVINO_ASSERT(!ctx.outputs, path, ": callbacks are not allowed in outputs");
        return ov::Any(value.as<dev::GenericStreamerCallback>());
    }

    OPENVINO_THROW(path, ": unsupported type '", type_name(value), "' (not in the canonical value set)");
}

}  // namespace

ov::AnyMap canonicalize_inputs(const ov::AnyMap& value, const std::string& path) {
    return canonicalize_map(value, path, Context{false});
}

ov::AnyMap rewrap_outputs(const ov::AnyMap& value, const std::string& path) {
    return canonicalize_map(value, path, Context{true});
}

ByteRanges tensor_ranges(const ov::AnyMap& map) {
    ByteRanges ranges;
    collect_ranges(map, ranges);
    return ranges;
}

void detach_borrowed(ov::AnyMap& map, const ByteRanges& borrowed) {
    // In place: a tensor is only ever replaced by a copy, and rebuilding the map would drop the callbacks it holds (an
    // ov::Any carrying a std::function is not one of the canonical alternatives it can be stored in).
    for (auto& [key, value] : map) {
        if (auto detached = detach_value(value, borrowed)) {
            value = std::move(*detached);
        }
    }
}

}  // namespace detail
}  // namespace genai
}  // namespace ov

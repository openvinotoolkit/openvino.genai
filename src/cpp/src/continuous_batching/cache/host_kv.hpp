// Copyright (C) 2026
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>

#include "openvino/core/except.hpp"
#include "openvino/core/partial_shape.hpp"
#include "openvino/core/type/element_type.hpp"

namespace ov::genai::host_kv {

// Cache ordinals are the compiled key_cache.N/value_cache.N pairs, not transformer layer IDs.
struct Placement {
    size_t pairs = 0;
    bool accelerated = false;

    bool on_host(size_t index, size_t count) const {
        OPENVINO_ASSERT(pairs <= count && index < count, "Invalid indexed K/V pair count or ordinal");
        return index >= count - pairs;
    }

    // Raw keys and raw rotary data follow the active host policy across the whole index.
    // The reduced summaries used to score every block stay on the device.
    bool on_host(const std::string& port) const {
        return pairs && (port.rfind("index_key_cache.", 0) == 0 || port.rfind("index_block_rope_cache.", 0) == 0);
    }
};

inline size_t add(size_t a, size_t b) {
    OPENVINO_ASSERT(b <= (std::numeric_limits<size_t>::max)() - a, "K/V byte sum overflow");
    return a + b;
}

inline size_t mul(size_t a, size_t b) {
    OPENVINO_ASSERT(!a || b <= (std::numeric_limits<size_t>::max)() / a, "K/V byte product overflow");
    return a * b;
}

struct Limits {
    size_t physical_free, commit_free, granularity, max_allocation, device_capacity;
};

Limits query_limits(const std::string& device);

inline size_t bytes(size_t rows, const ov::PartialShape& shape, ov::element::Type type) {
    OPENVINO_ASSERT(rows && shape.rank().is_static() && shape.size() > 1, "Invalid cache rank or rows");
    size_t elements = rows;
    for (size_t d = 1; d < shape.size(); ++d) {
        OPENVINO_ASSERT(shape[d].is_static() && shape[d].get_length() > 0, "Invalid cache shape ", shape);
        elements = mul(elements, static_cast<size_t>(shape[d].get_length()));
    }
    // GPU packed ports expose byte containers including scale and zero-point storage.
    OPENVINO_ASSERT(type.bitwidth() && type.bitwidth() % 8 == 0, "Expected byte-addressed cache ports");
    return mul(elements, type.size());
}

struct Plan {
    Limits limits;
    size_t host = 0, device = 0, stage = 0, candidates = 0;

    size_t allocation(size_t n) const {
        OPENVINO_ASSERT(n && limits.granularity, "Missing cache size or allocation granularity");
        // The indexed kernels still have 32-bit byte offsets.
        OPENVINO_ASSERT(n <= (std::numeric_limits<uint32_t>::max)(), "Cache exceeds kernel addressing");
        size_t aligned = mul(1 + (n - 1) / limits.granularity, limits.granularity);
        OPENVINO_ASSERT(aligned <= limits.max_allocation, "Cache exceeds maximum allocation");
        return aligned;
    }

    void charge(size_t n, bool in_host = false) {
        auto& pool = in_host ? host : device;
        pool = add(pool, allocation(n));
    }

    void pair(size_t k, size_t v, bool in_host, bool accelerated) {
        charge(k, in_host);
        charge(v, in_host);
        if (accelerated) {
            // At most one device K/V pair shared by all prefill readers.
            if (in_host)
                stage = (std::max)(stage, add(allocation(k), allocation(v)));
            // Upper bound per indexer, 32 tiles x 512 candidates x (f32 score, i32 ordinal).
            candidates = add(candidates, mul(2, allocation(32 * 512 * sizeof(uint32_t))));
        }
    }

    size_t device_total() const {
        return add(add(device, stage), candidates);
    }

    void check_host() const {
        constexpr uint64_t reserve = uint64_t{8} << 30;
        OPENVINO_ASSERT(host && limits.physical_free > reserve && limits.commit_free > reserve &&
                            host <= limits.physical_free - reserve && host <= limits.commit_free - reserve,
                        "Host K/V needs ", host, " bytes plus ", reserve, " reserve. Physical free ",
                        limits.physical_free, ", commit free ", limits.commit_free);
    }

    void check(size_t available) const {
        check_host();
        // The existing GPU budget already accounts for driver/kernel margin. Reject wraparound.
        OPENVINO_ASSERT(available <= limits.device_capacity, "Invalid GPU cache budget");
        OPENVINO_ASSERT(device_total() <= available, "Device cache needs ", device, " + ", stage,
                        " prefill + ", candidates, " candidate bytes, available ", available,
                        ". Separately budgeted host cache: ", host, " bytes.");
    }
};

}  // namespace ov::genai::host_kv

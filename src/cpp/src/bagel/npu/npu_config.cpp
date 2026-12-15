// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "bagel/npu/npu_config.hpp"

#include <algorithm>
#include <sstream>

#include "openvino/core/except.hpp"

namespace ov::genai::bagel::npu {
namespace {

std::vector<size_t> parse_buckets(const std::string& text) {
    std::vector<size_t> buckets;
    std::stringstream ss(text);
    for (std::string item; std::getline(ss, item, ',');) {
        if (item.find_first_not_of(' ') == std::string::npos) {
            continue;
        }
        try {
            buckets.push_back(std::stoul(item));
        } catch (const std::exception&) {
            OPENVINO_THROW("Invalid bucket '",
                           item,
                           "' in the bucket list '",
                           text,
                           "', expected comma-separated sizes");
        }
    }
    // as NPUW_BAGEL, which picks the smallest bucket that fits
    std::sort(buckets.begin(), buckets.end());
    return buckets;
}

size_t pick_seq_bucket(const std::vector<size_t>& buckets, size_t n) {
    if (buckets.empty()) {
        if (n <= 2) {
            return 2;
        }
        if (n <= 256) {
            return 256;
        }
        constexpr size_t kAlign = 128;
        return ((n + kAlign - 1) / kAlign) * kAlign;
    }
    const auto it = std::find_if(buckets.begin(), buckets.end(), [n](size_t b) {
        return b >= n;
    });
    return it == buckets.end() ? n : *it;
}

size_t pick_bucket(const std::vector<size_t>& buckets, size_t n) {
    const auto it = std::find_if(buckets.begin(), buckets.end(), [n](size_t b) {
        return b >= n;
    });
    return it == buckets.end() ? n : *it;
}

}  // namespace

ov::AnyMap compile_properties(const ov::AnyMap& properties) {
    ov::AnyMap config{{"NPU_USE_NPUW", "YES"},
                      {"NPUW_BAGEL", "YES"},
                      // f16 RMSNorm overflows on the BAGEL residual stream (~1e4 outliers), which corrupts the KV
                      // cache from the second layer on; the same default as VLMPipeline's BAGEL case.
                      {"NPU_COMPILATION_MODE_PARAMS", "compute-layers-with-higher-precision=Power,ReduceMean"},
                      // NPUW keeps every static language model variant it compiles. With guidance on, the
                      // CFG contexts of edit and frames otherwise grow until the host runs out of memory and
                      // the process is killed; cap the variants at 6 so multi-frame runs keep their full
                      // prefill + denoise working set resident without thrashing while bounding memory.
                      // Callers may raise the cap or disable it (0 = unlimited).
                      {"NPUW_BAGEL_MAX_LM_VARIANTS", "6"}};
    for (const auto& [key, value] : properties) {
        config[key] = value;
    }
    return config;
}

VariantNames::VariantNames(ov::Core& core, const std::string& device, const ov::AnyMap& properties) {
    const auto buckets = [&](const std::string& key) {
        const auto it = properties.find(key);
        return parse_buckets(it != properties.end() ? it->second.as<std::string>()
                                                    : core.get_property(device, key).as<std::string>());
    };
    try {
        m_seq_buckets = buckets("NPUW_BAGEL_SEQ_BUCKETS");
        m_kv_buckets = buckets("NPUW_BAGEL_KV_BUCKETS");
    } catch (const ov::Exception& e) {
        OPENVINO_THROW("BAGEL on NPU needs an OpenVINO build whose NPU plugin supports NPUW_BAGEL and "
                       "NPUW_BAGEL_MAX_LM_VARIANTS (openvinotoolkit/openvino#39661, commit 262725d6 or later, not in "
                       "a release yet): ",
                       e.what());
    }
}

void VariantNames::set_kv_buckets(const std::string& text) {
    m_kv_buckets = parse_buckets(text);
}

std::string VariantNames::language(size_t seq_len, size_t gen_len, size_t kv_len) const {
    if (gen_len == 0) {
        seq_len = pick_seq_bucket(m_seq_buckets, seq_len + 1);
        gen_len = 1;
    }
    return "language S=" + std::to_string(seq_len) + " gen=" + std::to_string(gen_len) +
           " kv=" + std::to_string(pick_bucket(m_kv_buckets, std::max<size_t>(kv_len, 1)));
}

}  // namespace ov::genai::bagel::npu

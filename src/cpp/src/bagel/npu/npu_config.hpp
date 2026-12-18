// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string>
#include <vector>

#include "openvino/core/any.hpp"
#include "openvino/runtime/core.hpp"

namespace ov::genai::bagel::npu {

// NPUW_BAGEL properties for the language, vision and VAE models, user properties applied on top
ov::AnyMap compile_properties(const ov::AnyMap& properties);

// The largest KV-cache bucket (a multiple of 256, at least 256) that holds a context of max_kv tokens, and the tight
// two-bucket schedule "256,<top>" NPUW_BAGEL_KV_BUCKETS takes for it
size_t aligned_kv_top(size_t max_kv);
std::string kv_buckets_for(size_t top);

// The largest context a generate_frames() call prefills: fixed_tokens (prompt and frame labels) plus the frame window,
// where each generated frame replaces the oldest one of the window and has generated_tokens tokens
size_t max_frames_context(std::vector<size_t> window_tokens,
                          size_t generated_tokens,
                          size_t fixed_tokens,
                          size_t num_frames);

// Static sequence / KV-cache sizes NPUW_BAGEL compiles a language model variant for
class VariantNames {
public:
    VariantNames() = default;
    VariantNames(ov::Core& core, const std::string& device, const ov::AnyMap& properties);

    // Name of the static variant a language model call runs; calls without latent tokens get one dummy token
    std::string language(size_t seq_len, size_t gen_len, size_t kv_len) const;
    void set_kv_buckets(const std::string& text);

private:
    std::vector<size_t> m_seq_buckets, m_kv_buckets;
};

}  // namespace ov::genai::bagel::npu

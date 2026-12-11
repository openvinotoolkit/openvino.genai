// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

#include "openvino/core/except.hpp"

namespace ov::genai {

/**
 * @brief Tracks in which decode pass each byte of a streaming transcript's unstable tail was first seen.
 *
 * Text is committed one or more passes after the pass that first decoded it, because the last tokens of every pass are
 * held back as unstable. A word that left the audio window is therefore still tagged with the later pass that committed
 * it, unless it is tagged with the pass that first produced it.
 *
 * `text` is the tail of the current pass (text beyond the committed prefix) and `previous_text` the tail of the pass
 * before it, with `previous_first_seen` holding the pass in which each of its bytes was first seen. A byte of `text`
 * that continues the unchanged beginning of `previous_text` keeps that byte's first-seen pass. Every byte after the
 * first difference was produced by this pass, so it is first seen in `current_pass`. The unchanged beginning always
 * ends at a UTF-8 character boundary.
 *
 * @return one first-seen pass per byte of `text`.
 */
inline std::vector<size_t> assign_first_seen_passes(const std::string& previous_text,
                                                    const std::vector<size_t>& previous_first_seen,
                                                    const std::string& text,
                                                    size_t current_pass) {
    OPENVINO_ASSERT(previous_first_seen.size() == previous_text.size(),
                    "Every byte of the previous tail must have a first-seen pass.");

    const size_t max_common = std::min(previous_text.size(), text.size());
    size_t common = 0;
    while (common < max_common && previous_text[common] == text[common]) {
        ++common;
    }
    // Never keep half of a character: the rest of it differs, so the whole character belongs to this pass.
    const auto is_utf8_continuation_byte = [](char byte) {
        return (static_cast<unsigned char>(byte) & 0xC0) == 0x80;
    };
    while (common > 0 && common < text.size() && is_utf8_continuation_byte(text[common])) {
        --common;
    }

    std::vector<size_t> first_seen(text.size(), current_pass);
    std::copy_n(previous_first_seen.begin(), static_cast<std::ptrdiff_t>(common), first_seen.begin());
    return first_seen;
}

}  // namespace ov::genai

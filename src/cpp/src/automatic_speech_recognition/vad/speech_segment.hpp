// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>

namespace ov::genai {

constexpr size_t VAD_SAMPLE_RATE = 16000;

/**
 * @brief Speech region as 16 kHz sample indices [start_sample, end_sample).
 */
struct SpeechSegment {
    size_t start_sample = 0;
    size_t end_sample = 0;
};

}  // namespace ov::genai

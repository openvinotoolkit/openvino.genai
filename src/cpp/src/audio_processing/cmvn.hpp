// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <filesystem>
#include <vector>

namespace ov::genai::audio_processing {

/**
 * Applies (feature + shift) * scale using per-dimension statistics
 * from a FunASR Kaldi Nnet text file, such as am.mvn.
 */
class CMVN {
public:
    /**
     * Throws ov::Exception if the file cannot be opened or either statistics
     * vector is missing or has an unexpected size.
     * Numeric parsing exceptions from std::stof are propagated.
     */
    CMVN(const std::filesystem::path& cmvn_file, size_t feature_size);

    /**
     * @param rows Caller-owned buffer of row_count * feature_size values,
     * normalized in place. Its size is not checked.
     */
    void apply(float* rows, size_t row_count) const;

private:
    std::vector<float> m_shifts;
    std::vector<float> m_scales;
};

}  // namespace ov::genai::audio_processing

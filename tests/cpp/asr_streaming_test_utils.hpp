// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <gtest/gtest.h>

#include <filesystem>
#include <memory>
#include <optional>

#include "automatic_speech_recognition/pipeline_base.hpp"

// Minimal test-only ASRPipelineImplBase. No real model is loaded (the Tokenizer-taking constructor overload
// bypasses tokenizer file loading, and a nonexistent models_path just means no generation_config.json is found),
// so these tests only exercise the default (not-supported) streaming hooks and the slot bookkeeping, never
// generate() itself.
class NullASRPipelineImpl : public ov::genai::ASRPipelineImplBase {
public:
    NullASRPipelineImpl()
        : ASRPipelineImplBase(std::filesystem::path{"__nonexistent_asr_streaming_test_model__"},
                              ov::genai::Tokenizer{}) {}

    ov::genai::ASRDecodedResults generate(const ov::genai::AudiosView&,
                                          const std::optional<ov::genai::ASRGenerationConfig>&,
                                          const std::shared_ptr<ov::genai::StreamerBase>) override {
        ADD_FAILURE() << "generate() should not be called by these tests.";
        return {};
    }
};

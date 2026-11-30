// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>
#include <memory>
#include <string>

#include "openvino/core/any.hpp"

namespace ov::genai {

struct SchedulerConfig;
class Text2SpeechPipelineImpl;
class Tokenizer;

std::shared_ptr<Text2SpeechPipelineImpl> make_qwen3_tts_sync_cb_adapter(
    const std::filesystem::path& models_path,
    const std::string& device,
    const ov::AnyMap& properties,
    const SchedulerConfig& scheduler_config,
    const Tokenizer& tokenizer);

}  // namespace ov::genai

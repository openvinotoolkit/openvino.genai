// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <napi.h>

#include <memory>

#include "openvino/genai/chat_history.hpp"

class ChatHistoryWrap : public Napi::ObjectWrap<ChatHistoryWrap> {
public:
    static Napi::Function get_class(Napi::Env env);
    
    ChatHistoryWrap(const Napi::CallbackInfo& info);
    
    ov::genai::ChatHistory get_value();

    /**
     * @brief The history of this JS object. Pipelines generate from a copy (get_value()) and hand the state they
     * keep in the history back to it with adopt_chat_history_state() when the generation finishes.
     */
    std::shared_ptr<ov::genai::ChatHistory> get_shared_value();

private:
    Napi::Value push_back(const Napi::CallbackInfo& info);
    void pop_back(const Napi::CallbackInfo& info);
    Napi::Value get_messages(const Napi::CallbackInfo& info);
    Napi::Value set_messages(const Napi::CallbackInfo& info);
    void clear(const Napi::CallbackInfo& info);
    Napi::Value size(const Napi::CallbackInfo& info);
    Napi::Value empty(const Napi::CallbackInfo& info);
    Napi::Value set_tools(const Napi::CallbackInfo& info);
    Napi::Value get_tools(const Napi::CallbackInfo& info);
    Napi::Value set_extra_context(const Napi::CallbackInfo& info);
    Napi::Value get_extra_context(const Napi::CallbackInfo& info);
    
    // Shared so that a finished generation can update the history even if the JS object was garbage collected.
    std::shared_ptr<ov::genai::ChatHistory> m_chat_history = std::make_shared<ov::genai::ChatHistory>();
};

/**
 * @brief Gives ``target`` the internal state a pipeline stored in ``generated``, a copy of ``target`` it generated from.
 *
 * VLM pipelines keep per-history state in the ChatHistory, e.g. which images belong to which message, so that later
 * turns can refer to the media of the earlier ones. Copies of a history share this state only once it exists, and
 * the pipeline creates it in the copy, so without this the next generation from ``target`` would lose the images of
 * the previous turns. The messages, tools and extra context of ``target`` are kept.
 */
void adopt_chat_history_state(ov::genai::ChatHistory& target, const ov::genai::ChatHistory& generated);

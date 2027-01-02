// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <mutex>
#include <unordered_map>

#include "openvino/runtime/tensor.hpp"

namespace ov::genai {

// Produces prompt embeddings on demand instead of holding a [1, prompt_len, hidden_size] f32 tensor for the whole
// prompt. For a 128K prompt that tensor is ~3.5 GB, and it stays alive for the entire prefill.
struct LazyPromptEmbeds {
    size_t hidden_size = 0;
    size_t num_tokens = 0;
    // Writes the embeddings of prompt tokens [begin, begin + count) to `dst` (count * hidden_size floats).
    // Must be callable repeatedly (e.g. again after a preemption) and from the pipeline thread.
    std::function<void(size_t begin, size_t count, float* dst)> fill;
};

// The pipelines pass prompts around as std::vector<ov::Tensor>, so a lazy prompt travels as its i64 token ids
// tensor [1, prompt_len]. The registry maps that tensor's data pointer to the provider, which lets every pipeline
// that receives the tensor (including both pipelines of speculative decoding) find it in add_request().
class LazyPromptEmbedsRegistry {
public:
    static void add(const ov::Tensor& token_ids, std::shared_ptr<LazyPromptEmbeds> embeds) {
        std::lock_guard<std::mutex> lock(mutex());
        map()[token_ids.data()] = std::move(embeds);
    }

    static std::shared_ptr<LazyPromptEmbeds> find(const ov::Tensor& token_ids) {
        if (!token_ids || token_ids.get_element_type() != ov::element::i64) {
            return nullptr;
        }
        std::lock_guard<std::mutex> lock(mutex());
        auto it = map().find(token_ids.data());
        return it == map().end() ? nullptr : it->second;
    }

    static void remove(const ov::Tensor& token_ids) {
        std::lock_guard<std::mutex> lock(mutex());
        map().erase(token_ids.data());
    }

    // Unregisters the prompt when generate() returns or throws.
    class Guard {
    public:
        explicit Guard(ov::Tensor token_ids) : m_token_ids(std::move(token_ids)) {}
        Guard(const Guard&) = delete;
        Guard& operator=(const Guard&) = delete;
        Guard(Guard&&) = default;
        ~Guard() {
            if (m_token_ids) {
                remove(m_token_ids);
            }
        }

    private:
        ov::Tensor m_token_ids;
    };

private:
    static std::mutex& mutex() {
        static std::mutex m;
        return m;
    }
    static std::unordered_map<const void*, std::shared_ptr<LazyPromptEmbeds>>& map() {
        static std::unordered_map<const void*, std::shared_ptr<LazyPromptEmbeds>> m;
        return m;
    }
};

}  // namespace ov::genai

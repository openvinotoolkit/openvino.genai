// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <utility>

#include "openvino/core/except.hpp"

namespace ov::genai {

/**
 * @brief An allocator for `ov::Tensor` that keeps one freed block for the next allocation.
 *
 * The merged embeddings of a prompt are a new [seq_len, hidden_size] f32 tensor for every request (8 MB per 1K tokens
 * at hidden size 2048). Fresh memory of that size is page-faulted when it is first written (on Windows the heap maps
 * new pages for blocks above 512 KB), which costs more than writing the rows.
 *
 * The allocator keeps the largest freed block of at most `max_retained_bytes` and serves the next allocation from it
 * when it is large enough. A block comes back only when the last tensor that uses it is destroyed, so a tensor that is
 * still referenced is never handed out again. The content of a block is not cleared, as for any new tensor.
 * Copies of the allocator share the kept block; it is released with the last copy.
 */
class RecyclingAllocator {
public:
    // 64 MiB hold the merge output of 4096 tokens at hidden size 4096.
    static constexpr size_t DEFAULT_MAX_RETAINED_BYTES = size_t{64} << 20;

    explicit RecyclingAllocator(const size_t max_retained_bytes = DEFAULT_MAX_RETAINED_BYTES)
        : m_state{std::make_shared<State>(max_retained_bytes)} {}

    void* allocate(const size_t bytes, const size_t alignment = alignof(std::max_align_t)) {
        OPENVINO_ASSERT(alignment <= alignof(std::max_align_t), "Unsupported alignment ", alignment);
        OPENVINO_ASSERT(bytes <= std::numeric_limits<size_t>::max() - HEADER_SIZE,
                        "Allocation size ",
                        bytes,
                        " is too large");
        {
            std::lock_guard<std::mutex> lock(m_state->mutex);
            if (m_state->free_block && capacity(m_state->free_block) >= bytes) {
                return std::exchange(m_state->free_block, nullptr) + HEADER_SIZE;
            }
        }
        char* block = static_cast<char*>(::operator new(HEADER_SIZE + bytes));
        *reinterpret_cast<size_t*>(block) = bytes;
        return block + HEADER_SIZE;
    }

    void deallocate(void* handle, const size_t, const size_t = alignof(std::max_align_t)) noexcept {
        if (!handle) {
            return;
        }
        char* block = static_cast<char*>(handle) - HEADER_SIZE;
        if (capacity(block) <= m_state->max_retained_bytes) {
            std::lock_guard<std::mutex> lock(m_state->mutex);
            if (!m_state->free_block || capacity(block) > capacity(m_state->free_block)) {
                // Keep this block; the previously kept one (if any) is released below.
                std::swap(block, m_state->free_block);
            }
        }
        ::operator delete(block);
    }

    bool is_equal(const RecyclingAllocator& other) const noexcept {
        return m_state == other.m_state;
    }

    // The capacity of the block that is kept for the next allocation, 0 if there is none.
    size_t retained_bytes() const {
        std::lock_guard<std::mutex> lock(m_state->mutex);
        return m_state->free_block ? capacity(m_state->free_block) : 0;
    }

private:
    // Every block starts with its capacity, so that a larger block can serve a smaller tensor. The header is 64 bytes
    // to keep the data as aligned as the block.
    static constexpr size_t HEADER_SIZE = 64;

    static size_t capacity(const char* block) {
        return *reinterpret_cast<const size_t*>(block);
    }

    struct State {
        explicit State(const size_t max_retained_bytes) : max_retained_bytes{max_retained_bytes} {}
        State(const State&) = delete;
        State& operator=(const State&) = delete;
        ~State() {
            ::operator delete(free_block);
        }

        const size_t max_retained_bytes;
        mutable std::mutex mutex;
        char* free_block = nullptr;
    };

    std::shared_ptr<State> m_state;
};

}  // namespace ov::genai

// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#else
#    include <fcntl.h>
#    include <sys/file.h>
#    include <unistd.h>
#endif

#include "continuous_batching/cache/kv_cache_store.hpp"
#include "logger.hpp"
#include "openvino/core/except.hpp"

namespace ov::genai {

namespace default_file_store_detail {

constexpr size_t STRIDE_ALIGNMENT = 4096;
constexpr const char* ROOT_DIRECTORY_NAME = "ov_kvcache_v1";
/// Names the directories of stores that are deleted with their pipeline.
constexpr const char* PRIVATE_DIRECTORY_PREFIX = "run_";

/// Reserves @p size bytes of disk for the file, so that a full disk is found when the store opens and not by a failed write.
/// A file system without the call (e.g. tmpfs) and macOS, which has no posix_fallocate, leave the file sparse.
inline void reserve_file_space(const std::filesystem::path& path, size_t size) {
    std::error_code error;
    std::filesystem::resize_file(path, size, error);
    OPENVINO_ASSERT(!error, "Failed to reserve ", size, " bytes in '", path.string(), "': ", error.message());
#if !defined(_WIN32) && !defined(__APPLE__)
    const int fd = ::open(path.c_str(), O_RDWR);
    if (fd >= 0) {
        const int result = ::posix_fallocate(fd, 0, static_cast<off_t>(size));
        ::close(fd);
        OPENVINO_ASSERT(result == 0 || result == EOPNOTSUPP || result == EINVAL,
                        "Failed to reserve ", size, " bytes in '", path.string(), "': ", std::strerror(result));
    }
#endif
}

/// A file read and written at explicit offsets, so that several threads can use it at once without a shared file position.
class PositionalFile {
public:
    PositionalFile() = default;
    ~PositionalFile() {
        close();
    }
    PositionalFile(const PositionalFile&) = delete;
    PositionalFile& operator=(const PositionalFile&) = delete;

    bool open(const std::filesystem::path& path) {
#ifdef _WIN32
        m_handle = ::CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                                 OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        return m_handle != INVALID_HANDLE_VALUE;
#else
        m_fd = ::open(path.c_str(), O_RDWR);
        return m_fd >= 0;
#endif
    }

    bool read_at(uint64_t offset, void* data, size_t size) const {
        auto* bytes = static_cast<uint8_t*>(data);
        while (size > 0) {
#ifdef _WIN32
            OVERLAPPED position{};
            position.Offset = static_cast<DWORD>(offset & 0xFFFFFFFFull);
            position.OffsetHigh = static_cast<DWORD>(offset >> 32);
            DWORD done = 0;
            if (!::ReadFile(m_handle, bytes, static_cast<DWORD>(std::min<size_t>(size, 1u << 30)), &done, &position) || done == 0) {
                return false;
            }
#else
            const ssize_t done = ::pread(m_fd, bytes, size, static_cast<off_t>(offset));
            if (done <= 0) {
                return false;
            }
#endif
            bytes += done;
            offset += static_cast<uint64_t>(done);
            size -= static_cast<size_t>(done);
        }
        return true;
    }

    bool write_at(uint64_t offset, const void* data, size_t size) const {
        const auto* bytes = static_cast<const uint8_t*>(data);
        while (size > 0) {
#ifdef _WIN32
            OVERLAPPED position{};
            position.Offset = static_cast<DWORD>(offset & 0xFFFFFFFFull);
            position.OffsetHigh = static_cast<DWORD>(offset >> 32);
            DWORD done = 0;
            if (!::WriteFile(m_handle, bytes, static_cast<DWORD>(std::min<size_t>(size, 1u << 30)), &done, &position) || done == 0) {
                return false;
            }
#else
            const ssize_t done = ::pwrite(m_fd, bytes, size, static_cast<off_t>(offset));
            if (done <= 0) {
                return false;
            }
#endif
            bytes += done;
            offset += static_cast<uint64_t>(done);
            size -= static_cast<size_t>(done);
        }
        return true;
    }

private:
    void close() {
#ifdef _WIN32
        if (m_handle != INVALID_HANDLE_VALUE) {
            ::CloseHandle(m_handle);
        }
#else
        if (m_fd >= 0) {
            ::close(m_fd);
        }
#endif
    }

#ifdef _WIN32
    HANDLE m_handle = INVALID_HANDLE_VALUE;
#else
    int m_fd = -1;
#endif
};

/// Holds an exclusive lock on a file until destroyed; the lock is dropped by the OS when the process dies.
class ExclusiveFileLock {
public:
    explicit ExclusiveFileLock(const std::filesystem::path& path) {
#ifdef _WIN32
        m_handle = ::CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_ALWAYS,
                                 FILE_ATTRIBUTE_NORMAL, nullptr);
        OPENVINO_ASSERT(m_handle != INVALID_HANDLE_VALUE,
                        "The KV cache directory '", path.parent_path().string(),
                        "' is in use by another pipeline or process (cannot lock '", path.string(), "')");
#else
        m_fd = ::open(path.c_str(), O_RDWR | O_CREAT, 0600);
        OPENVINO_ASSERT(m_fd >= 0, "Failed to open the KV cache lock file '", path.string(), "'");
        if (::flock(m_fd, LOCK_EX | LOCK_NB) != 0) {
            ::close(m_fd);
            OPENVINO_THROW("The KV cache directory '", path.parent_path().string(),
                           "' is in use by another pipeline or process (cannot lock '", path.string(), "')");
        }
#endif
    }

    ~ExclusiveFileLock() {
#ifdef _WIN32
        ::CloseHandle(m_handle);
#else
        ::close(m_fd);
#endif
    }

    ExclusiveFileLock(const ExclusiveFileLock&) = delete;
    ExclusiveFileLock& operator=(const ExclusiveFileLock&) = delete;

private:
#ifdef _WIN32
    HANDLE m_handle = INVALID_HANDLE_VALUE;
#else
    int m_fd = -1;
#endif
};

/// The private directory of one pipeline, locked for as long as any group store uses it and deleted with it.
class StoreDirectory {
public:
    /// @param root The user's `kv_cache_dir`, which has to exist.
    explicit StoreDirectory(const std::filesystem::path& root) {
        OPENVINO_ASSERT(!root.empty() && std::filesystem::is_directory(root),
                        "KV cache offload kv_cache_dir '", root.string(), "' is not an existing directory");
        const std::filesystem::path parent = root / ROOT_DIRECTORY_NAME;
        std::error_code error;
        std::filesystem::create_directories(parent, error);
        OPENVINO_ASSERT(!error, "Failed to create '", parent.string(), "': ", error.message());
        remove_abandoned_directories(parent);
        m_path = parent / make_name();
        std::filesystem::create_directories(m_path, error);
        OPENVINO_ASSERT(!error, "Failed to create '", m_path.string(), "': ", error.message());
        m_lock = std::make_unique<ExclusiveFileLock>(m_path / "LOCK");
    }

    ~StoreDirectory() {
        m_lock.reset();
        std::error_code error;
        std::filesystem::remove_all(m_path, error);
    }

    StoreDirectory(const StoreDirectory&) = delete;
    StoreDirectory& operator=(const StoreDirectory&) = delete;

    const std::filesystem::path& path() const {
        return m_path;
    }

private:
    /// The directory is deleted by its destructor, which a crashed process never ran. Its lock is gone with the
    /// process, so a directory that can be locked belongs to nobody and its pre-allocated slot files are freed.
    static void remove_abandoned_directories(const std::filesystem::path& parent) noexcept {
        std::error_code error;
        for (std::filesystem::directory_iterator it(parent, error), end; !error && it != end; it.increment(error)) {
            if (!it->is_directory(error) || it->path().filename().string().rfind(PRIVATE_DIRECTORY_PREFIX, 0) != 0) {
                continue;
            }
            try {
                ExclusiveFileLock owner(it->path() / "LOCK");
            } catch (const std::exception&) {
                continue;  // its pipeline is still running
            }
            std::filesystem::remove_all(it->path(), error);
            GENAI_INFO("Removed the abandoned KV cache directory '%s'", it->path().string().c_str());
            error.clear();
        }
    }

    static std::string make_name() {
        static std::atomic<uint64_t> counter{0};
        std::random_device random_device;
        return std::string(PRIVATE_DIRECTORY_PREFIX) + std::to_string(counter.fetch_add(1)) + "_" + std::to_string(random_device()) + "_" +
               std::to_string(random_device());
    }

    std::filesystem::path m_path;
    std::unique_ptr<ExclusiveFileLock> m_lock;
};

}  // namespace default_file_store_detail

/**
 * @brief The in-tree store of one cache group: fixed-size slots in a file of the SSD tier, with an LRU of its own.
 *
 * The store is private to its pipeline: its file is deleted with it, and a block is addressed by its size_t hash.
 * It evicts the least recently used block when it is full, so writing never fails for lack of capacity.
 */
class DefaultFileGroupStore final : public IKVCacheStore {
public:
    DefaultFileGroupStore(std::shared_ptr<default_file_store_detail::StoreDirectory> directory,
                          const std::string& file_stem,
                          size_t block_bytes,
                          size_t capacity_blocks)
        : m_directory(std::move(directory)),
          m_block_bytes(block_bytes),
          m_capacity_blocks(capacity_blocks),
          m_stride(align_up(block_bytes, default_file_store_detail::STRIDE_ALIGNMENT)) {
        using namespace default_file_store_detail;
        OPENVINO_ASSERT(m_block_bytes > 0, "KV cache offload slot size must be greater than 0");
        OPENVINO_ASSERT(m_capacity_blocks > 0, "KV cache offload capacity is smaller than a single cache block of ", m_block_bytes, " bytes");

        const std::filesystem::path path = m_directory->path() / (file_stem + ".slots");
        std::ofstream(path, std::ios::binary | std::ios::trunc);
        OPENVINO_ASSERT(m_capacity_blocks <= std::numeric_limits<size_t>::max() / m_stride,
                        "KV cache offload capacity of ", m_capacity_blocks, " blocks of ", m_stride, " bytes does not fit a file");
        reserve_file_space(path, m_capacity_blocks * m_stride);
        OPENVINO_ASSERT(m_file.open(path), "Failed to open '", path.string(), "'");

        for (size_t slot = m_capacity_blocks; slot > 0; --slot) {
            m_free_slots.push_back(slot - 1);
        }
        GENAI_INFO("[KV_TRACE] DefaultFileStore '%s' capacity_blocks=%zu", path.string().c_str(), m_capacity_blocks);
    }

    std::vector<bool> has_blocks(const std::vector<PrefixKey>& chain) const noexcept override {
        std::lock_guard<std::mutex> lock(m_mutex);
        std::vector<bool> present;
        present.reserve(chain.size());
        for (const PrefixKey& key : chain) {
            present.push_back(m_index.find(key.hash) != m_index.end());
        }
        return present;
    }

    /// The disk is read and written with no lock held: the mutex covers the index only, so a batch of writes does not
    /// make a restore wait.
    std::vector<bool> write_blocks(const std::vector<PrefixKey>& keys,
                                   const std::vector<const std::vector<uint8_t>*>& data) noexcept override {
        std::vector<bool> written;
        written.reserve(keys.size());
        for (size_t i = 0; i < keys.size(); ++i) {
            written.push_back(i < data.size() && data[i]->size() == m_block_bytes && write_block(keys[i].hash, *data[i]));
        }
        return written;
    }

    /// A slot is only reused after its block left the index, so a block that is still in the index with the sequence
    /// number it had when it was claimed was not touched while it was read.
    std::vector<bool> read_blocks(const std::vector<PrefixKey>& keys,
                                  std::vector<std::vector<uint8_t>>& data) const noexcept override {
        struct Claim {
            size_t position;
            size_t slot;
            uint64_t seq;
        };
        std::vector<bool> found(keys.size(), false);
        data.assign(keys.size(), {});
        std::vector<Claim> claims;
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            for (size_t i = 0; i < keys.size(); ++i) {
                const auto it = m_index.find(keys[i].hash);
                if (it != m_index.end()) {
                    m_recency.splice(m_recency.end(), m_recency, it->second.position);
                    claims.push_back({i, it->second.slot, it->second.seq});
                }
            }
        }
        std::vector<bool> read(claims.size(), false);
        for (size_t i = 0; i < claims.size(); ++i) {
            data[claims[i].position].resize(m_block_bytes);
            read[i] = m_file.read_at(slot_offset(claims[i].slot), data[claims[i].position].data(), m_block_bytes);
        }
        std::lock_guard<std::mutex> lock(m_mutex);
        for (size_t i = 0; i < claims.size(); ++i) {
            const size_t position = claims[i].position;
            const auto it = m_index.find(keys[position].hash);
            if (read[i] && it != m_index.end() && it->second.seq == claims[i].seq) {
                found[position] = true;
            } else {
                data[position].clear();
            }
        }
        return found;
    }

    void invalidate(const PrefixKey& key) noexcept override {
        std::lock_guard<std::mutex> lock(m_mutex);
        discard_locked(key.hash);
    }

    size_t block_bytes() const override {
        return m_block_bytes;
    }

    size_t capacity_blocks_hint() const override {
        return m_capacity_blocks;
    }

    /// How many slots hold no block; informational.
    size_t get_num_free_blocks() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_free_slots.size();
    }

private:
    using Recency = std::list<size_t>;  // least recently used first
    struct Entry {
        size_t slot;
        Recency::iterator position;
        uint64_t seq;
    };

    static size_t align_up(size_t value, size_t alignment) {
        return (value + alignment - 1) / alignment * alignment;
    }

    uint64_t slot_offset(size_t slot) const {
        return static_cast<uint64_t>(slot) * m_stride;
    }

    /// Frees the slot of @p hash, if it has one.
    void discard_locked(size_t hash) const {
        const auto it = m_index.find(hash);
        if (it == m_index.end()) {
            return;
        }
        m_free_slots.push_back(it->second.slot);
        m_recency.erase(it->second.position);
        m_index.erase(it);
    }

    /// Stores a block. Its slot belongs to this call until it is entered into the index, so no reader is sent to a slot
    /// that is being written.
    bool write_block(size_t hash, const std::vector<uint8_t>& data) {
        size_t slot = 0;
        uint64_t seq = 0;
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            const auto it = m_index.find(hash);
            if (it != m_index.end()) {
                // Blocks are content-addressed, so the stored copy is the same bytes.
                m_recency.splice(m_recency.end(), m_recency, it->second.position);
                return true;
            }
            if (!m_free_slots.empty()) {
                slot = m_free_slots.back();
                m_free_slots.pop_back();
            } else {
                if (m_recency.empty()) {
                    return false;  // every slot is being written by another call
                }
                const size_t oldest = m_recency.front();
                slot = m_index.at(oldest).slot;
                m_recency.pop_front();
                m_index.erase(oldest);
            }
            seq = m_next_seq++;
        }

        const bool stored = m_file.write_at(slot_offset(slot), data.data(), data.size());
        std::lock_guard<std::mutex> lock(m_mutex);
        if (!stored) {
            GENAI_WARN("DefaultFileStore failed to write slot %zu", slot);
            m_free_slots.push_back(slot);
            return false;
        }
        discard_locked(hash);  // a write of the same block that entered it meanwhile
        m_recency.push_back(hash);
        m_index.emplace(hash, Entry{slot, std::prev(m_recency.end()), seq});
        return true;
    }

    std::shared_ptr<default_file_store_detail::StoreDirectory> m_directory;
    size_t m_block_bytes;
    size_t m_capacity_blocks;
    size_t m_stride;
    mutable std::mutex m_mutex;
    default_file_store_detail::PositionalFile m_file;
    mutable std::unordered_map<size_t, Entry> m_index;
    mutable Recency m_recency;
    mutable std::vector<size_t> m_free_slots;
    uint64_t m_next_seq = 1;
};

/// The group stores of one pipeline directory; see DefaultFileGroupStore.
class DefaultFileStore final : public IGroupedKVCacheStore {
public:
    struct Group {
        std::string file_stem;
        size_t block_bytes;
        size_t capacity_blocks;
    };

    DefaultFileStore(const std::filesystem::path& kv_cache_dir, const std::vector<Group>& groups) {
        auto directory = std::make_shared<default_file_store_detail::StoreDirectory>(kv_cache_dir);
        for (const Group& group : groups) {
            m_views.push_back(std::make_unique<DefaultFileGroupStore>(directory,
                                                                      group.file_stem,
                                                                      group.block_bytes,
                                                                      group.capacity_blocks));
        }
    }

    size_t group_count() const override {
        return m_views.size();
    }

    std::unique_ptr<IKVCacheStore> group(size_t index) override {
        return std::move(m_views.at(index));
    }

private:
    std::vector<std::unique_ptr<DefaultFileGroupStore>> m_views;
};

}  // namespace ov::genai

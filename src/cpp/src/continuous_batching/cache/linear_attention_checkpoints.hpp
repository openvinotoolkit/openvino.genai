// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

#include "continuous_batching/cache/block_manager.hpp"
#include "sequence_group.hpp"

namespace ov::genai {

/**
 * @brief Strategy that decides where a request saves its linear-attention state while it processes its prompt.
 * LinearAttentionCheckpointCache also saves the state at the end of every request.
 */
class ILinearAttentionCheckpointPlacement {
public:
    virtual ~ILinearAttentionCheckpointPlacement() = default;

    /**
     * @param group Request whose prompt is restored from the prefix cache up to @p restored tokens.
     * @param kv_hit Number of leading prompt tokens the KV prefix cache holds, at least @p restored.
     * @return Prompt positions after @p restored, in ascending order, where the request saves its state.
     */
    virtual std::vector<size_t> get_prompt_checkpoints(const SequenceGroup& group,
                                                       size_t restored,
                                                       size_t kv_hit) const = 0;
};

/**
 * @brief Places checkpoints at message boundaries of a chat-template prompt:
 *  - where the generation prompt starts: the next turn of the conversation repeats the prompt up to there;
 *  - where the first message ends (usually the system prompt): requests that share it continue from there;
 *  - where the request's KV prefix cache hit ends: later requests that share that prefix continue from there.
 * Positions are rounded down to a KV cache block, so a checkpoint and the KV blocks before it are restored together.
 */
class MessageBoundaryPlacement final : public ILinearAttentionCheckpointPlacement {
public:
    explicit MessageBoundaryPlacement(size_t block_size) : m_block_size{block_size} {
        OPENVINO_ASSERT(block_size > 0, "Linear-attention checkpoint placement requires a positive block size");
    }

    /// @param generation_prompt Tokens the chat template appends to start a reply, e.g. "<|im_start|>assistant\n".
    void set_generation_prompt(std::vector<int64_t> generation_prompt) {
        m_generation_prompt = std::move(generation_prompt);
    }

    std::vector<size_t> get_prompt_checkpoints(const SequenceGroup& group,
                                               size_t restored,
                                               size_t kv_hit) const override {
        std::vector<size_t> positions;
        const size_t prompt_len = group.get_prompt_len();
        const auto add = [&](size_t position) {
            const size_t aligned = position / m_block_size * m_block_size;
            if (aligned > restored && aligned <= prompt_len) {
                positions.push_back(aligned);
            }
        };
        add(kv_hit);
        const TokenIds& prompt = group.get_prompt_ids();
        if (!m_generation_prompt.empty() && prompt.size() == prompt_len) {
            const int64_t message_start = m_generation_prompt.front();
            if (const auto first_message_end = find_message_start(prompt, 1, message_start)) {
                add(*first_message_end);
            }
            if (const auto generation_start = find_generation_prompt(prompt)) {
                add(*generation_start);
            }
        }
        std::sort(positions.begin(), positions.end());
        positions.erase(std::unique(positions.begin(), positions.end()), positions.end());
        return positions;
    }

private:
    /// @return Position of the first @p message_start token at or after @p from.
    static std::optional<size_t> find_message_start(const TokenIds& prompt, size_t from, int64_t message_start) {
        const auto it = std::find(prompt.begin() + std::min(from, prompt.size()), prompt.end(), message_start);
        return it == prompt.end() ? std::nullopt : std::optional<size_t>(it - prompt.begin());
    }

    /// @return Where the prompt ends with the generation prompt, otherwise the last occurrence of its first token:
    /// templates render options such as disabled thinking after that token.
    std::optional<size_t> find_generation_prompt(const TokenIds& prompt) const {
        if (prompt.size() >= m_generation_prompt.size() &&
            std::equal(m_generation_prompt.begin(), m_generation_prompt.end(),
                       prompt.end() - m_generation_prompt.size())) {
            return prompt.size() - m_generation_prompt.size();
        }
        const auto it = std::find(prompt.rbegin(), prompt.rend(), m_generation_prompt.front());
        return it == prompt.rend() ? std::nullopt : std::optional<size_t>(prompt.rend() - it - 1);
    }

    size_t m_block_size;
    std::vector<int64_t> m_generation_prompt;
};

/**
 * @brief Saved linear-attention states of LinearAttentionCheckpointMode::MESSAGE_BOUNDARY, and the rows each step
 * of a sequence reads and writes.
 *
 * Each sequence owns one live row in the linear-attention BlockManager. A step reads the state from one row and
 * writes the state after the step to another (block indices {read, write} with cache interval 0), so saving a
 * state copies nothing:
 *  - a step that ends at a checkpoint writes a fresh row, which keeps the state at that position;
 *  - the next step reads that row and writes the live row again;
 *  - a request restored from a saved state reads it in its first step.
 * Every step that ends at a KV block boundary also keeps its state as the sequence's end checkpoint, which is saved
 * when the sequence is freed. Saved states are identified by the prefix hash of their position. The cache keeps
 * up to `capacity` of them, evicts the least recently used one first and gives rows back to sequences that need
 * them (IBlockReclaimer).
 */
class LinearAttentionCheckpointCache final : public IBlockReclaimer {
    struct PendingWrite {
        CacheBlock::Ptr block;
        size_t position;
    };

    struct SequenceState {
        std::vector<size_t> prompt_checkpoints;
        CacheBlock::Ptr read_row;
        std::optional<PendingWrite> pending_write;
        CacheBlock::Ptr end_row;
        size_t end_position = 0;
        uint64_t end_hash = 0;
        // Saved states the sequence restored from or saved; they get its retention hold when it finishes.
        std::vector<uint64_t> saved_hashes;
    };

public:
    LinearAttentionCheckpointCache(BlockManager& rows,
                                   size_t block_size,
                                   size_t capacity,
                                   std::unique_ptr<ILinearAttentionCheckpointPlacement> placement)
        : m_rows{rows},
          m_block_size{block_size},
          m_capacity{capacity},
          m_placement{std::move(placement)} {
        OPENVINO_ASSERT(block_size > 0, "Linear-attention checkpoints require a positive block size");
        OPENVINO_ASSERT(m_placement, "Linear-attention checkpoints require a placement strategy");
        m_rows.set_block_reclaimer(this);
    }

    LinearAttentionCheckpointCache(const LinearAttentionCheckpointCache&) = delete;
    LinearAttentionCheckpointCache& operator=(const LinearAttentionCheckpointCache&) = delete;

    /// Returns all rows to the BlockManager, which must still exist.
    ~LinearAttentionCheckpointCache() override {
        clear();
        m_rows.set_block_reclaimer(nullptr);
    }

    class PreparedRestore {
    public:
        PreparedRestore(PreparedRestore&&) = default;
        PreparedRestore(const PreparedRestore&) = delete;

        void apply() {
            OPENVINO_ASSERT(m_lock.owns_lock() && !m_applied,
                            "Prepared checkpoint restore was already applied or moved");
            auto& saved = m_owner.m_saved.at(m_hash);
            m_owner.touch(saved, m_hash);
            m_owner.m_sequences.merge(m_new_state);
            auto& state = m_owner.m_sequences.at(m_seq_id);
            saved.row->increment();
            state.read_row = saved.row;
            state.saved_hashes.push_back(m_hash);
            m_applied = true;
        }

    private:
        friend class LinearAttentionCheckpointCache;
        PreparedRestore(LinearAttentionCheckpointCache& owner, uint64_t seq_id, uint64_t hash,
                        std::unique_lock<std::mutex>&& lock)
            : m_owner(owner), m_seq_id(seq_id), m_hash(hash), m_lock(std::move(lock)) {
            if (m_owner.m_sequences.count(seq_id) == 0) {
                m_new_state.try_emplace(seq_id);
            }
        }

        LinearAttentionCheckpointCache& m_owner;
        uint64_t m_seq_id;
        uint64_t m_hash;
        std::unique_lock<std::mutex> m_lock;
        std::map<uint64_t, SequenceState> m_new_state;
        bool m_applied = false;
    };

    /// @return The latest position up to @p max_position with a saved state for the tokens of @p sequence, or 0.
    size_t find(const Sequence::Ptr& sequence, size_t max_position) const {
        std::lock_guard<std::mutex> lock(m_rows.m_cached_blocks_map_mutex);
        const size_t limit = max_position / m_block_size * m_block_size;
        for (auto it = m_position_counts.upper_bound(limit); it != m_position_counts.begin();) {
            --it;
            const auto saved = m_saved.find(sequence->get_hash(it->first, m_block_size));
            if (saved != m_saved.end() && saved->second.position == it->first) {
                return it->first;
            }
        }
        return 0;
    }

    /// Validates and locks the checkpoint until the caller commits both KV and LA restores.
    std::optional<PreparedRestore> prepare_restore(const Sequence::Ptr& sequence, size_t position) {
        std::unique_lock<std::mutex> lock(m_rows.m_cached_blocks_map_mutex);
        const uint64_t hash = sequence->get_hash(position, m_block_size);
        const auto saved = m_saved.find(hash);
        if (saved == m_saved.end() || saved->second.position != position) {
            return std::nullopt;
        }
        const auto state = m_sequences.find(sequence->get_id());
        OPENVINO_ASSERT(state == m_sequences.end() ||
                            (!state->second.read_row && !state->second.pending_write && !state->second.end_row),
                        "Checkpoint restore requires a sequence without live checkpoint state, got ", sequence->get_id());
        // A restore must leave room for a live block, even after the checkpoint becomes pinned.
        if (!m_rows.can_increase_block_count_to(m_rows.get_total_block_count() + 1)) {
            auto& block = saved->second.row;
            block->increment();
            const bool can_admit = m_rows.can_allocate_blocks(1);
            block->release();
            if (!can_admit) {
                return std::nullopt;
            }
        }
        return PreparedRestore(*this, sequence->get_id(), hash, std::move(lock));
    }

    /// Plans where the prompt of @p group saves its state, after its prefix is restored up to @p restored tokens.
    void plan_prompt_checkpoints(const SequenceGroup::Ptr& group, size_t restored, size_t kv_hit) {
        if (group->num_total_seqs() != 1) {
            return;
        }
        auto positions = m_placement->get_prompt_checkpoints(*group, restored, kv_hit);
        std::lock_guard<std::mutex> lock(m_rows.m_cached_blocks_map_mutex);
        m_sequences[group->get_sequences().front()->get_id()].prompt_checkpoints = std::move(positions);
    }

    /// @return The number of tokens @p group schedules out of @p num_tokens so the step ends at its next checkpoint.
    size_t limit_scheduled_tokens(const SequenceGroup::CPtr& group, size_t num_tokens) const {
        if (group->num_total_seqs() != 1) {
            return num_tokens;
        }
        std::lock_guard<std::mutex> lock(m_rows.m_cached_blocks_map_mutex);
        const auto state = m_sequences.find(group->get_sequences().front()->get_id());
        if (state == m_sequences.end()) {
            return num_tokens;
        }
        const size_t processed = group->get_num_processed_tokens();
        for (size_t position : state->second.prompt_checkpoints) {
            if (position > processed) {
                return std::min(num_tokens, position - processed);
            }
        }
        return num_tokens;
    }

    /**
     * Chooses the rows the scheduled step of @p seq_id reads and writes; the step writes a fresh row when it ends at
     * a checkpoint.
     * @param live_row The sequence's row in the linear-attention BlockManager.
     * @return Block indices {read, write}.
     */
    std::pair<int, int> get_step_rows(const SequenceGroup::CPtr& group, uint64_t seq_id, int live_row) {
        std::lock_guard<std::mutex> lock(m_rows.m_cached_blocks_map_mutex);
        SequenceState& state = m_sequences[seq_id];
        const int read_row = state.read_row ? state.read_row->get_index() : live_row;
        OPENVINO_ASSERT(!state.pending_write, "Linear-attention sequence ", seq_id, " is scheduled twice in one step");
        if (group->num_total_seqs() != 1) {
            return {read_row, live_row};
        }
        const size_t processed = group->get_num_processed_tokens();
        const size_t processed_after = processed + group->get_num_scheduled_tokens();
        auto& checkpoints = state.prompt_checkpoints;
        checkpoints.erase(checkpoints.begin(),
                          std::upper_bound(checkpoints.begin(), checkpoints.end(), processed));
        const bool is_prompt_checkpoint = !checkpoints.empty() && checkpoints.front() == processed_after;
        if (!is_prompt_checkpoint && processed_after % m_block_size != 0) {
            return {read_row, live_row};
        }
        auto block = m_rows.allocate_detached_block_unlocked();
        if (!block) {
            return {read_row, live_row};
        }
        state.pending_write.emplace(PendingWrite{std::move(block), processed_after});
        return {read_row, state.pending_write->block->get_index()};
    }

    /// Records that the step get_step_rows() planned for @p sequence has run and processed @p processed_after tokens.
    void complete_step(const Sequence::Ptr& sequence, size_t processed_after) {
        std::lock_guard<std::mutex> lock(m_rows.m_cached_blocks_map_mutex);
        const auto it = m_sequences.find(sequence->get_id());
        if (it == m_sequences.end()) {
            return;
        }
        SequenceState& state = it->second;
        release(state.read_row);
        if (!state.pending_write) {
            return;
        }
        auto& pending = *state.pending_write;
        OPENVINO_ASSERT(pending.position == processed_after,
                        "Linear-attention checkpoint of sequence ", sequence->get_id(), " was planned at ",
                        pending.position, " tokens, but the step processed ", processed_after);
        const uint64_t hash = sequence->get_hash(processed_after, m_block_size);
        auto& checkpoints = state.prompt_checkpoints;
        if (!checkpoints.empty() && checkpoints.front() == processed_after) {
            save(hash, processed_after, pending.block);
            state.saved_hashes.push_back(hash);
            checkpoints.erase(checkpoints.begin());
        }
        if (processed_after % m_block_size == 0) {
            release(state.end_row);
            pending.block->increment();
            state.end_row = pending.block;
            state.end_position = processed_after;
            state.end_hash = hash;
        }
        // The row now holds the sequence's state, so the next step reads it.
        state.read_row = std::move(pending.block);
        state.pending_write.reset();
    }

    /**
     * Saves the end checkpoint of @p seq_id and drops its rows; called when the sequence is freed. With @p retention
     * (GenerationConfig::cache_retention of a finished request), the saved states the sequence restored from or saved
     * get a hold, as its KV blocks do.
     */
    void free_sequence(uint64_t seq_id,
                       bool publish_end = true,
                       const std::optional<CacheRetentionConfig>& retention = std::nullopt) {
        std::lock_guard<std::mutex> lock(m_rows.m_cached_blocks_map_mutex);
        const auto it = m_sequences.find(seq_id);
        if (it == m_sequences.end()) {
            return;
        }
        SequenceState& state = it->second;
        if (publish_end && state.end_row) {
            save(state.end_hash, state.end_position, state.end_row);
            state.saved_hashes.push_back(state.end_hash);
        }
        if (retention) {
            const auto now = std::chrono::steady_clock::now();
            std::optional<BlockRetention::TimePoint> expiry;
            if (retention->ttl) {
                expiry = now + *retention->ttl;
            }
            for (const uint64_t hash : state.saved_hashes) {
                if (const auto saved = m_saved.find(hash); saved != m_saved.end()) {
                    saved->second.retention.add(retention->priority, expiry, now);
                }
            }
        }
        release_sequence_state(state);
        m_sequences.erase(it);
    }

    /// Drops every saved state and sequence row.
    void clear() {
        std::lock_guard<std::mutex> lock(m_rows.m_cached_blocks_map_mutex);
        for (auto& [seq_id, state] : m_sequences) {
            release_sequence_state(state);
        }
        m_sequences.clear();
        while (evict_one()) {
        }
    }

    size_t num_saved_states() const {
        std::lock_guard<std::mutex> lock(m_rows.m_cached_blocks_map_mutex);
        return m_saved.size();
    }

private:
    // The block manager holds the same mutex when calling the reclaimer.
    size_t num_reclaimable_blocks() const override {
        return static_cast<size_t>(std::count_if(m_saved.begin(), m_saved.end(), [](const auto& saved) {
            return saved.second.row->get_references_count() == 1;
        }));
    }

    CacheBlock::Ptr take_reclaimable_block() override {
        const auto saved = next_victim([](const SavedState& state) {
            return state.row->get_references_count() == 1;
        });
        if (saved == m_saved.end()) {
            return nullptr;
        }
        CacheBlock::Ptr row = saved->second.row;
        forget(saved);
        return row;
    }

    struct SavedState {
        CacheBlock::Ptr row;
        size_t position = 0;
        uint64_t last_use = 0;
        BlockRetention retention;
    };

    /// @return Among the saved states @p eligible accepts, the one eviction takes first: the lowest retention priority,
    /// then the least recently used, the order is_evicted_before() gives KV blocks. m_saved.end() when there is none.
    template <typename Eligible>
    std::map<uint64_t, SavedState>::iterator next_victim(Eligible eligible) {
        const auto now = std::chrono::steady_clock::now();
        auto victim = m_saved.end();
        int64_t victim_priority = 0;
        // In least recently used order, so the first state of the lowest priority wins.
        for (const auto& [use, hash] : m_lru) {
            const auto saved = m_saved.find(hash);
            if (!eligible(saved->second)) {
                continue;
            }
            const int64_t priority = saved->second.retention.get_priority(now);
            if (victim == m_saved.end() || priority < victim_priority) {
                victim = saved;
                victim_priority = priority;
            }
        }
        return victim;
    }

    void release(CacheBlock::Ptr& row) {
        if (row) {
            m_rows.release_detached_block_unlocked(row);
            row.reset();
        }
    }

    void release_sequence_state(SequenceState& state) {
        release(state.end_row);
        release(state.read_row);
        if (state.pending_write) {
            release(state.pending_write->block);
            state.pending_write.reset();
        }
    }

    void touch(SavedState& saved, uint64_t hash) {
        auto node = m_lru.extract(saved.last_use);
        saved.last_use = ++m_use_counter;
        OPENVINO_ASSERT(!node.empty() && node.mapped() == hash, "Invalid linear-attention checkpoint LRU entry");
        node.key() = saved.last_use;
        m_lru.insert(std::move(node));
    }

    void save(uint64_t hash, size_t position, const CacheBlock::Ptr& row) {
        const auto existing = m_saved.find(hash);
        if (existing != m_saved.end()) {
            touch(existing->second, hash);
            return;
        }
        if (m_capacity == 0) {
            return;
        }
        const uint64_t use = m_use_counter + 1;
        // Stage the index entries before changing block ownership.
        std::map<uint64_t, SavedState> saved{{hash, SavedState{row, position, use}}};
        std::map<uint64_t, uint64_t> lru{{use, hash}};
        std::map<size_t, size_t> positions{{position, 0}};
        while (m_saved.size() >= m_capacity && evict_one()) {
        }
        row->increment();
        m_use_counter = use;
        m_saved.merge(saved);
        m_lru.merge(lru);
        m_position_counts.merge(positions);
        ++m_position_counts.at(position);
    }

    /// Removes @p saved from the index; its row reference passes to the caller.
    void forget(std::map<uint64_t, SavedState>::iterator saved) {
        m_lru.erase(saved->second.last_use);
        const auto count = m_position_counts.find(saved->second.position);
        if (--count->second == 0) {
            m_position_counts.erase(count);
        }
        m_saved.erase(saved);
    }

    /// Evicts the saved state next_victim() picks. @return Whether there was one.
    bool evict_one() {
        const auto saved = next_victim([](const SavedState&) {
            return true;
        });
        if (saved == m_saved.end()) {
            return false;
        }
        CacheBlock::Ptr row = saved->second.row;
        release(row);
        forget(saved);
        return true;
    }

    BlockManager& m_rows;
    const size_t m_block_size;
    const size_t m_capacity;
    std::unique_ptr<ILinearAttentionCheckpointPlacement> m_placement;

    std::map<uint64_t, SavedState> m_saved;
    std::map<uint64_t, uint64_t> m_lru;  // last use -> prefix hash
    std::map<size_t, size_t> m_position_counts;
    uint64_t m_use_counter = 0;
    std::map<uint64_t, SequenceState> m_sequences;
};

}  // namespace ov::genai

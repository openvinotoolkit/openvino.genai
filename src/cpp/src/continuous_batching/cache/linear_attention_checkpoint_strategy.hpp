// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <limits>

#include "continuous_batching/cache/linear_attention_checkpoints.hpp"
#include "logger.hpp"

namespace ov::genai {

namespace detail {
inline int32_t checked_linear_attention_block_index(int index, uint64_t seq_id) {
    OPENVINO_ASSERT(index >= 0,
                    "Linear attention paging block index for sequence ", seq_id, " must be non-negative: ", index);
    OPENVINO_ASSERT(static_cast<uint64_t>(index) <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max()),
                    "Linear attention paging block index for sequence ", seq_id, " exceeds int32_t maximum: ", index);
    return static_cast<int32_t>(index);
}

inline void assert_linear_attention_row_is_exclusive(uint64_t seq_id, const CacheBlock::Ptr& block) {
    OPENVINO_ASSERT(!block->copy_on_write(),
                    "Linear-attention sequence ", seq_id,
                    " cannot publish shared row ", block->get_index(),
                    " for writing; cache row copy-on-write is required before constructing paging data");
}

struct HybridPrefixRestoreResult {
    size_t restored = 0;
    size_t kv_hit = 0;
};

template <typename FindCheckpoint, typename PrepareCheckpoint>
HybridPrefixRestoreResult restore_hybrid_prefix(const SequenceGroup::Ptr& group,
                                                size_t max_processed_tokens,
                                                BlockManager& kv,
                                                FindCheckpoint&& find_checkpoint,
                                                PrepareCheckpoint&& prepare_checkpoint) {
    auto kv_plan = kv.get_prefix_restore_plan(group, max_processed_tokens);
    HybridPrefixRestoreResult result{0, kv_plan.cache_token_position};
    // Always compute the last prompt token to produce generation logits.
    const size_t prompt_len = group->get_prompt_len();
    const size_t restore_ceiling = prompt_len > 0 ? prompt_len - 1 : 0;
    while (!kv_plan.empty()) {
        const auto la_plan = find_checkpoint(std::min(kv_plan.cache_token_position, restore_ceiling));
        if (la_plan.cache_token_position == 0) {
            break;
        }
        if (la_plan.cache_token_position != kv_plan.cache_token_position) {
            kv_plan = kv.get_prefix_restore_plan(group, la_plan.cache_token_position);
            if (kv_plan.cache_token_position != la_plan.cache_token_position) {
                continue;
            }
        }

        auto prepared_kv = kv.prepare_prefix_restore(group, kv_plan);
        if (!prepared_kv) {
            break;
        }
        auto prepared_la = prepare_checkpoint(la_plan, kv_plan);
        if (!prepared_la) {
            break;
        }
        prepared_kv->apply();
        prepared_la->apply();
        result.restored = std::min(kv_plan.processed_tokens, la_plan.processed_tokens);
        group->update_processed_tokens_num(result.restored);
        GENAI_DEBUG("Hybrid prefix restore: request=%llu endpoint=%zu",
                    static_cast<unsigned long long>(group->get_request_id()), la_plan.cache_token_position);
        break;
    }
    return result;
}
}  // namespace detail

struct LinearAttentionCheckpointPaging {
    // The kernel expects the read row followed by one or more write rows.
    std::vector<int32_t> block_indices;
    size_t cache_interval = 0;
};

class ILinearAttentionCheckpointStrategy {
public:
    virtual ~ILinearAttentionCheckpointStrategy() = default;

    virtual void restore_prefix(const SequenceGroup::Ptr& group, size_t max_processed_tokens, BlockManager& kv) = 0;
    virtual LinearAttentionCheckpointPaging make_step_paging(const SequenceGroup::CPtr& group,
                                                             uint64_t seq_id,
                                                             const BlocksPerLayer& rows,
                                                             size_t logical_start) = 0;
    virtual void complete_step(const Sequence::Ptr& sequence, size_t processed_before, size_t processed_after) = 0;
    /// @param retention The retention hint of a request that finished (GenerationConfig::cache_retention), or nothing.
    virtual void free_sequence(uint64_t, const std::optional<CacheRetentionConfig>&) {}
    /// @return The cache of saved states that live outside the block manager's prefix cache (MESSAGE_BOUNDARY), or
    /// nullptr when checkpoints are prefix-cache blocks.
    virtual LinearAttentionCheckpointCache* get_checkpoint_cache() {
        return nullptr;
    }
    virtual void abort_sequence(uint64_t) {}
    virtual void clear() {}

    virtual size_t limit_scheduled_tokens(const SequenceGroup::CPtr&, size_t num_tokens) const {
        return num_tokens;
    }

    virtual bool needs_prompt_ids() const {
        return false;
    }
    virtual void set_generation_prompt(std::vector<int64_t>&&) {
        OPENVINO_THROW("Linear-attention message-boundary checkpoints are disabled");
    }
    virtual bool supports_verification() const {
        return true;
    }
    virtual bool requires_static_greedy_verification() const {
        return false;
    }
    virtual bool requires_checkpoint_for_partial_preemption() const {
        return false;
    }
    virtual std::optional<size_t> plan_partial_preemption(const SequenceGroup::Ptr&,
                                                          const SequenceGroup::CPtr&,
                                                          BlockManager*) {
        return std::nullopt;
    }
    virtual void rewind_to_checkpoint(uint64_t, size_t) {
        OPENVINO_THROW("Linear-attention checkpoint rewind is unsupported");
    }
};

class IntervalCheckpointStrategy final : public ILinearAttentionCheckpointStrategy {
public:
    explicit IntervalCheckpointStrategy(BlockManager& rows) : m_rows{rows} {}

    void restore_prefix(const SequenceGroup::Ptr& group, size_t max_processed_tokens, BlockManager& kv) override {
        detail::restore_hybrid_prefix(
            group, max_processed_tokens, kv,
            [&](size_t ceiling) { return m_rows.get_prefix_restore_plan(group, ceiling); },
            [&](const BlockManager::PrefixRestorePlan& la_plan, const BlockManager::PrefixRestorePlan&) {
                return m_rows.prepare_prefix_restore(group, la_plan);
            });
    }

    LinearAttentionCheckpointPaging make_step_paging(const SequenceGroup::CPtr& group,
                                                     uint64_t seq_id,
                                                     const BlocksPerLayer& rows,
                                                     size_t logical_start) override {
        const size_t processed = group->get_num_processed_tokens();
        const size_t scheduled = group->get_num_scheduled_tokens();
        const size_t interval = m_rows.get_block_size();
        OPENVINO_ASSERT(scheduled > 0, "Linear attention paging requires scheduled tokens for sequence ", seq_id);
        OPENVINO_ASSERT(interval > 0,
                        "Internal error: linear attention cache interval must be greater than 0 when prefix caching is enabled");
        const size_t read_position = processed == 0 ? 0 : (processed - 1) / interval;
        const size_t write_begin = processed / interval;
        const size_t write_count = (processed % interval + scheduled + interval - 1) / interval;
        OPENVINO_ASSERT(read_position >= logical_start,
                        "Linear attention read block precedes restored block table for sequence ", seq_id,
                        ": read position ", read_position, ", table starts at ", logical_start);
        OPENVINO_ASSERT(write_begin >= logical_start,
                        "Linear attention write blocks precede restored block table for sequence ", seq_id,
                        ": write position ", write_begin, ", table starts at ", logical_start);
        const size_t write_table_begin = write_begin - logical_start;
        const size_t write_table_end = write_table_begin + write_count;
        OPENVINO_ASSERT(write_table_end <= rows.size(),
                        "Linear attention block table has insufficient writable blocks for sequence ", seq_id,
                        ": expected at least ", write_table_end, " blocks from logical start ", logical_start,
                        ", got ", rows.size());

        LinearAttentionCheckpointPaging paging;
        paging.cache_interval = interval;
        paging.block_indices.reserve(1 + write_count);
        paging.block_indices.push_back(
            detail::checked_linear_attention_block_index(rows[read_position - logical_start]->get_index(), seq_id));
        for (size_t i = write_table_begin; i < write_table_end; ++i) {
            detail::assert_linear_attention_row_is_exclusive(seq_id, rows[i]);
            paging.block_indices.push_back(detail::checked_linear_attention_block_index(rows[i]->get_index(), seq_id));
        }
        return paging;
    }

    void complete_step(const Sequence::Ptr& sequence, size_t processed_before, size_t processed_after) override {
        m_rows.publish_completed_blocks(sequence, processed_before, processed_after);
        m_rows.advance_linear_attention_live_state(sequence->get_id(), processed_after);
    }

    bool requires_static_greedy_verification() const override {
        return true;
    }

    bool requires_checkpoint_for_partial_preemption() const override {
        return true;
    }

    std::optional<size_t> plan_partial_preemption(const SequenceGroup::Ptr& victim,
                                                 const SequenceGroup::CPtr& target,
                                                 BlockManager* kv) override {
        if (victim->get_sampling_parameters().is_beam_search() || victim->get_num_scheduled_tokens() != 0) {
            return std::nullopt;
        }
        const size_t processed_tokens = victim->get_num_processed_tokens();
        const auto sequences = victim->get_not_finished_sequences();
        if (processed_tokens == 0 || sequences.empty()) {
            return std::nullopt;
        }

        const auto block_deficit = [&](BlockManager& manager) {
            const size_t required = manager.required_blocks_count(target);
            const size_t free_blocks = manager.num_free_blocks();
            return required > free_blocks ? required - free_blocks : 0;
        };
        const size_t interval = m_rows.get_block_size();
        const size_t la_deficit = block_deficit(m_rows);
        size_t kv_deficit = 0;
        if (kv) {
            OPENVINO_ASSERT(interval % kv->get_block_size() == 0,
                            "Linear attention cache interval ", interval,
                            " must be a multiple of the KV cache block size ", kv->get_block_size());
            kv_deficit = block_deficit(*kv);
        }
        if (la_deficit == 0 && kv_deficit == 0) {
            return std::nullopt;
        }

        size_t latest_resume_position = processed_tokens - 1;
        size_t min_resume_position = 0;
        for (const auto& sequence : sequences) {
            const uint64_t seq_id = sequence->get_id();
            const size_t la_start = m_rows.get_block_table_logical_start(seq_id);
            const size_t la_stored = m_rows.get_num_stored_blocks(seq_id);
            if (la_stored == 0) {
                return std::nullopt;
            }
            latest_resume_position = std::min(latest_resume_position, (la_start + la_stored) * interval);
            min_resume_position = std::max(min_resume_position, m_rows.get_earliest_complete_checkpoint(seq_id));
            if (kv) {
                const size_t kv_block_size = kv->get_block_size();
                const size_t kv_start = kv->get_block_table_logical_start(seq_id);
                const size_t kv_stored = kv->get_num_stored_blocks(seq_id);
                if (kv_stored == 0) {
                    return std::nullopt;
                }
                latest_resume_position = std::min(latest_resume_position, (kv_start + kv_stored) * kv_block_size);
                min_resume_position = std::max(min_resume_position, (kv_start + 1) * kv_block_size);
            }
        }

        size_t resume_position = latest_resume_position / interval * interval;
        const auto la_positions = m_rows.get_releasable_block_positions(victim);
        const auto kv_positions = kv ? kv->get_releasable_block_positions(victim) : std::vector<size_t>{};
        while (resume_position >= min_resume_position) {
            const size_t la_released = static_cast<size_t>(la_positions.end() -
                std::lower_bound(la_positions.begin(), la_positions.end(), resume_position));
            const size_t kv_released = static_cast<size_t>(kv_positions.end() -
                std::lower_bound(kv_positions.begin(), kv_positions.end(), resume_position));
            if (la_released >= la_deficit && kv_released >= kv_deficit) {
                return resume_position;
            }
            if (resume_position < interval) {
                break;
            }
            resume_position -= interval;
        }
        return std::nullopt;
    }

    void rewind_to_checkpoint(uint64_t seq_id, size_t position) override {
        m_rows.rewind_linear_attention_to_checkpoint(seq_id, position);
    }

private:
    BlockManager& m_rows;
};

class MessageBoundaryCheckpointStrategy final : public ILinearAttentionCheckpointStrategy {
public:
    MessageBoundaryCheckpointStrategy(BlockManager& rows, size_t block_size, size_t capacity)
        : MessageBoundaryCheckpointStrategy(rows, block_size, capacity,
                                            std::make_unique<MessageBoundaryPlacement>(block_size)) {}

    bool needs_prompt_ids() const override {
        return true;
    }

    void set_generation_prompt(std::vector<int64_t>&& generation_prompt) override {
        m_placement.set_generation_prompt(std::move(generation_prompt));
    }

    bool supports_verification() const override {
        return false;
    }

    void restore_prefix(const SequenceGroup::Ptr& group, size_t max_processed_tokens, BlockManager& kv) override {
        struct CheckpointPosition {
            size_t cache_token_position;
            size_t processed_tokens;
        };
        const auto result = detail::restore_hybrid_prefix(
            group, max_processed_tokens, kv,
            [&](size_t ceiling) {
                const size_t position = m_cache.find(group->get_not_finished_sequences().front(), ceiling);
                return CheckpointPosition{position, position};
            },
            [&](const CheckpointPosition& la_plan, const BlockManager::PrefixRestorePlan& kv_plan) {
                OPENVINO_ASSERT(kv_plan.processed_tokens == la_plan.processed_tokens,
                                "Linear-attention checkpoint restore expects to process ", la_plan.processed_tokens,
                                " tokens, KV restore processes ", kv_plan.processed_tokens);
                return m_cache.prepare_restore(group->get_not_finished_sequences().front(), la_plan.processed_tokens);
            });
        m_cache.plan_prompt_checkpoints(group, result.restored, result.kv_hit);
    }

    size_t limit_scheduled_tokens(const SequenceGroup::CPtr& group, size_t num_tokens) const override {
        return m_cache.limit_scheduled_tokens(group, num_tokens);
    }

    LinearAttentionCheckpointPaging make_step_paging(const SequenceGroup::CPtr& group,
                                                     uint64_t seq_id,
                                                     const BlocksPerLayer& rows,
                                                     size_t) override {
        OPENVINO_ASSERT(!m_rows.has_temporary_blocks(seq_id),
                        "Non-speculative linear-attention sequence ", seq_id, " still owns temporary rows");
        detail::assert_linear_attention_row_is_exclusive(seq_id, rows.back());
        const int live_row = m_rows.get_latest_represented_block(seq_id, 0)->get_index();
        const auto [read, write] = m_cache.get_step_rows(group, seq_id, live_row);
        return {{detail::checked_linear_attention_block_index(read, seq_id),
                 detail::checked_linear_attention_block_index(write, seq_id)}};
    }

    void complete_step(const Sequence::Ptr& sequence, size_t, size_t processed_after) override {
        m_rows.advance_linear_attention_live_state(sequence->get_id(), processed_after);
        m_cache.complete_step(sequence, processed_after);
    }

    void free_sequence(uint64_t seq_id, const std::optional<CacheRetentionConfig>& retention) override {
        m_cache.free_sequence(seq_id, /*publish_end=*/true, retention);
    }

    LinearAttentionCheckpointCache* get_checkpoint_cache() override {
        return &m_cache;
    }

    void abort_sequence(uint64_t seq_id) override {
        m_cache.free_sequence(seq_id, /*publish_end=*/false);
    }

    void clear() override {
        m_cache.clear();
    }

private:
    MessageBoundaryCheckpointStrategy(BlockManager& rows,
                                      size_t block_size,
                                      size_t capacity,
                                      std::unique_ptr<MessageBoundaryPlacement> placement)
        : m_rows{rows},
          m_placement{*placement},
          m_cache{rows, block_size, capacity, std::move(placement)} {}

    BlockManager& m_rows;
    MessageBoundaryPlacement& m_placement;
    LinearAttentionCheckpointCache m_cache;
};

}  // namespace ov::genai

// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <chrono>
#include <numeric>
#include <set>
#include <thread>

#include "continuous_batching/cache/linear_attention_checkpoints.hpp"
#include "sequence_group.hpp"
#include "utils.hpp"

namespace {

using namespace ov::genai;

constexpr size_t BLOCK_SIZE = 4;

SequenceGroup::Ptr make_group(std::vector<int64_t> tokens, uint64_t request_id) {
    return std::make_shared<SequenceGroup>(request_id,
                                           ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
                                           utils::get_greedy_config());
}

std::vector<int64_t> make_tokens(size_t length, int64_t first) {
    std::vector<int64_t> tokens(length);
    std::iota(tokens.begin(), tokens.end(), first);
    return tokens;
}

/// Places checkpoints at fixed positions, so the tests below check LinearAttentionCheckpointCache on its own.
class FixedPlacement final : public ILinearAttentionCheckpointPlacement {
public:
    explicit FixedPlacement(std::vector<size_t> positions) : m_positions{std::move(positions)} {}

    std::vector<size_t> get_prompt_checkpoints(const SequenceGroup&, size_t restored, size_t) const override {
        std::vector<size_t> positions;
        std::copy_if(m_positions.begin(), m_positions.end(), std::back_inserter(positions), [restored](size_t position) {
            return position > restored;
        });
        return positions;
    }

private:
    std::vector<size_t> m_positions;
};

struct StepRows {
    int read;
    int write;
};

/// Runs one step of @p num_tokens for @p group whose live row is @p live_row.
StepRows run_step(LinearAttentionCheckpointCache& cache, const SequenceGroup::Ptr& group, size_t num_tokens,
                  int live_row) {
    const Sequence::Ptr sequence = group->get_sequences().front();
    group->schedule_tokens(cache.limit_scheduled_tokens(group, num_tokens));
    const auto [read, write] = cache.get_step_rows(group, sequence->get_id(), live_row);
    group->finish_iteration();
    cache.complete_step(sequence, group->get_num_processed_tokens());
    return {read, write};
}

int allocate_live_row(BlockManager& rows, const SequenceGroup::Ptr& group) {
    const Sequence::Ptr sequence = group->get_sequences().front();
    rows.allocate_tokens(sequence, group, 1, group->get_prompt_len());
    return rows.get_block_table(sequence->get_id(), 0).front()->get_index();
}

}  // namespace

TEST(MessageBoundaryPlacement, saves_at_message_boundaries_and_kv_hit_rounded_down_to_blocks) {
    constexpr int64_t message_start = 100;
    MessageBoundaryPlacement placement(BLOCK_SIZE);
    placement.set_generation_prompt({message_start, 50, 51});
    // System message [0, 7), user message [7, 15), generation prompt [15, 18).
    const auto group = make_group({message_start, 1, 2, 3, 4, 5, 6, message_start, 7, 8, 9, 10, 11, 12, 13,
                                   message_start, 50, 51},
                                  0);

    EXPECT_EQ(placement.get_prompt_checkpoints(*group, 0, 9), (std::vector<size_t>{4, 8, 12}));
    // Only positions after the restored prefix are saved again.
    EXPECT_EQ(placement.get_prompt_checkpoints(*group, 8, 9), (std::vector<size_t>{12}));
}

TEST(MessageBoundaryPlacement, finds_generation_prompt_rendered_with_other_options) {
    constexpr int64_t message_start = 100;
    MessageBoundaryPlacement placement(BLOCK_SIZE);
    placement.set_generation_prompt({message_start, 50, 51});
    // The template rendered disabled thinking (60, 61) after the generation prompt's first token.
    const auto group = make_group({message_start, 1, 2, 3, 4, 5, 6, 7, 8, 9, message_start, 50, 60, 61}, 0);

    EXPECT_EQ(placement.get_prompt_checkpoints(*group, 0, 0), (std::vector<size_t>{8}));
}

TEST(LinearAttentionCheckpointCache, saves_state_at_prompt_checkpoint_in_a_fresh_row_and_reads_it_next_step) {
    BlockManager rows(8, false, 1, 1, 1);
    LinearAttentionCheckpointCache cache(rows, BLOCK_SIZE, 8, std::make_unique<FixedPlacement>(std::vector<size_t>{6}));
    const auto group = make_group(make_tokens(10, 0), 0);
    const int live_row = allocate_live_row(rows, group);
    cache.plan_prompt_checkpoints(group, 0, 0);

    // The step stops at the checkpoint and writes its state to a fresh row instead of the live row.
    const StepRows first = run_step(cache, group, 10, live_row);
    EXPECT_EQ(group->get_num_processed_tokens(), 6);
    EXPECT_EQ(first.read, live_row);
    EXPECT_NE(first.write, live_row);
    EXPECT_EQ(cache.num_saved_states(), 1);

    // The next step continues from the saved row and writes the live row again.
    const StepRows second = run_step(cache, group, 4, live_row);
    EXPECT_EQ(second.read, first.write);
    EXPECT_EQ(second.write, live_row);

    // A request with the same first 6 tokens finds the state, one with other tokens does not.
    auto same_prefix = make_tokens(12, 0);
    same_prefix[8] = 1000;
    EXPECT_EQ(cache.find(make_group(same_prefix, 1)->get_sequences().front(), 11), 6);
    EXPECT_EQ(cache.find(make_group(make_tokens(12, 1), 2)->get_sequences().front(), 11), 0);

    cache.free_sequence(group->get_sequences().front()->get_id());
    rows.free_sequence(group->get_sequences().front()->get_id());
}

TEST(LinearAttentionCheckpointCache, saves_state_at_last_block_boundary_when_sequence_is_freed) {
    BlockManager rows(8, false, 1, 1, 1);
    LinearAttentionCheckpointCache cache(rows, BLOCK_SIZE, 8, std::make_unique<FixedPlacement>(std::vector<size_t>{}));
    const auto group = make_group(make_tokens(11, 0), 0);
    const int live_row = allocate_live_row(rows, group);
    cache.plan_prompt_checkpoints(group, 0, 0);

    for (size_t num_tokens : {4, 4, 3}) {
        run_step(cache, group, num_tokens, live_row);
    }
    EXPECT_EQ(cache.num_saved_states(), 0);

    cache.free_sequence(group->get_sequences().front()->get_id());
    rows.free_sequence(group->get_sequences().front()->get_id());

    EXPECT_EQ(cache.num_saved_states(), 1);
    EXPECT_EQ(cache.find(make_group(make_tokens(12, 0), 1)->get_sequences().front(), 11), 8);
}

TEST(LinearAttentionCheckpointCache, restored_sequence_reads_saved_state_in_its_first_step) {
    BlockManager rows(8, false, 1, 1, 1);
    LinearAttentionCheckpointCache cache(rows, BLOCK_SIZE, 8, std::make_unique<FixedPlacement>(std::vector<size_t>{8}));
    const auto writer = make_group(make_tokens(10, 0), 0);
    const int writer_row = allocate_live_row(rows, writer);
    cache.plan_prompt_checkpoints(writer, 0, 0);
    const StepRows saved = run_step(cache, writer, 10, writer_row);

    const auto reader = make_group(make_tokens(12, 0), 1);
    const Sequence::Ptr reader_sequence = reader->get_sequences().front();
    ASSERT_EQ(cache.find(reader_sequence, 11), 8);
    {
        auto restore = cache.prepare_restore(reader_sequence, 8);
        ASSERT_TRUE(restore);
        restore->apply();
    }
    reader->update_processed_tokens_num(8);
    const int reader_row = allocate_live_row(rows, reader);
    cache.plan_prompt_checkpoints(reader, 8, 8);

    // The step ends inside a block, so it writes the live row.
    const StepRows first = run_step(cache, reader, 3, reader_row);
    EXPECT_EQ(first.read, saved.write);
    EXPECT_EQ(first.write, reader_row);

    for (const auto& group : {writer, reader}) {
        cache.free_sequence(group->get_sequences().front()->get_id());
        rows.free_sequence(group->get_sequences().front()->get_id());
    }
}

TEST(LinearAttentionCheckpointCache, gives_saved_rows_back_to_sequences_when_pool_is_full) {
    BlockManager rows(1, false, 1, 1, 1, false, /*max_total_blocks=*/2);
    LinearAttentionCheckpointCache cache(rows, BLOCK_SIZE, 8, std::make_unique<FixedPlacement>(std::vector<size_t>{4}));
    const auto writer = make_group(make_tokens(6, 0), 0);
    const int writer_row = allocate_live_row(rows, writer);
    cache.plan_prompt_checkpoints(writer, 0, 0);
    run_step(cache, writer, 6, writer_row);
    run_step(cache, writer, 2, writer_row);
    // The writer's end checkpoint holds the saved row until the writer's checkpoint state is freed.
    cache.free_sequence(writer->get_sequences().front()->get_id());
    ASSERT_EQ(cache.num_saved_states(), 1);
    ASSERT_EQ(rows.num_free_blocks(), 0);

    // The pool is at its ceiling; the saved state, held by the cache only, gives its row to a new sequence.
    const auto reader = make_group(make_tokens(6, 50), 1);
    EXPECT_TRUE(rows.can_allocate_tokens(reader, 1));
    allocate_live_row(rows, reader);
    EXPECT_EQ(cache.num_saved_states(), 0);

    rows.free_sequence(writer->get_sequences().front()->get_id());
    rows.free_sequence(reader->get_sequences().front()->get_id());
}

TEST(LinearAttentionCheckpointCache, evicts_least_recently_used_state_at_capacity) {
    BlockManager rows(8, false, 1, 1, 1);
    LinearAttentionCheckpointCache cache(rows, BLOCK_SIZE, 1, std::make_unique<FixedPlacement>(std::vector<size_t>{4}));
    for (uint64_t request_id : {0, 1}) {
        const auto group = make_group(make_tokens(6, static_cast<int64_t>(request_id) * 100), request_id);
        const int live_row = allocate_live_row(rows, group);
        cache.plan_prompt_checkpoints(group, 0, 0);
        run_step(cache, group, 6, live_row);
        cache.free_sequence(group->get_sequences().front()->get_id());
        rows.free_sequence(group->get_sequences().front()->get_id());
    }

    EXPECT_EQ(cache.num_saved_states(), 1);
    EXPECT_EQ(cache.find(make_group(make_tokens(6, 0), 2)->get_sequences().front(), 5), 0);
    EXPECT_EQ(cache.find(make_group(make_tokens(6, 100), 3)->get_sequences().front(), 5), 4);
}

TEST(LinearAttentionCheckpointCache, failed_step_discards_reserved_block_without_publishing) {
    BlockManager rows(2, false, 1, 1, 1, false, /*max_total_blocks=*/2);
    LinearAttentionCheckpointCache cache(rows, BLOCK_SIZE, 2, std::make_unique<FixedPlacement>(std::vector<size_t>{4}));
    const auto group = make_group(make_tokens(6, 0), 0);
    const auto seq_id = group->get_sequences().front()->get_id();
    const int live = allocate_live_row(rows, group);
    cache.plan_prompt_checkpoints(group, 0, 0);
    group->schedule_tokens(4);
    const auto [read, write] = cache.get_step_rows(group, seq_id, live);
    ASSERT_NE(read, write);
    ASSERT_EQ(rows.num_free_blocks(), 0);

    cache.free_sequence(seq_id, /*publish_end=*/false);
    EXPECT_EQ(cache.find(group->get_sequences().front(), 4), 0);
    EXPECT_EQ(rows.num_free_blocks(), 1);
    rows.free_sequence(seq_id);
}

TEST(LinearAttentionCheckpointCache, readers_keep_an_evicted_block_until_both_release_it) {
    BlockManager rows(4, false, 1, 1, 1, false, /*max_total_blocks=*/4);
    LinearAttentionCheckpointCache cache(rows, BLOCK_SIZE, 1, std::make_unique<FixedPlacement>(std::vector<size_t>{4}));
    const auto first = make_group(make_tokens(6, 0), 0);
    const int first_live = allocate_live_row(rows, first);
    cache.plan_prompt_checkpoints(first, 0, 0);
    run_step(cache, first, 6, first_live);
    cache.free_sequence(first->get_sequences().front()->get_id());
    rows.free_sequence(first->get_sequences().front()->get_id());

    const auto group_a = make_group(make_tokens(6, 0), 1);
    const auto group_b = make_group(make_tokens(6, 0), 2);
    const auto reader_a = group_a->get_sequences().front();
    const auto reader_b = group_b->get_sequences().front();
    for (const auto& reader : {reader_a, reader_b}) {
        auto restore = cache.prepare_restore(reader, 4);
        ASSERT_TRUE(restore);
        restore->apply();
    }
    EXPECT_EQ(rows.num_free_blocks(), 3);

    const auto second = make_group(make_tokens(6, 100), 3);
    const int second_live = allocate_live_row(rows, second);
    cache.plan_prompt_checkpoints(second, 0, 0);
    run_step(cache, second, 6, second_live);
    EXPECT_EQ(cache.find(reader_a, 4), 0);
    EXPECT_EQ(rows.num_free_blocks(), 1);
    cache.free_sequence(reader_a->get_id(), /*publish_end=*/false);
    EXPECT_EQ(rows.num_free_blocks(), 1);
    cache.free_sequence(reader_b->get_id(), /*publish_end=*/false);
    EXPECT_EQ(rows.num_free_blocks(), 2);
    cache.free_sequence(second->get_sequences().front()->get_id());
    rows.free_sequence(second->get_sequences().front()->get_id());
}

TEST(LinearAttentionCheckpointCache, restore_does_not_pin_the_last_block_needed_for_admission) {
    BlockManager rows(2, false, 1, 1, 1, false, /*max_total_blocks=*/2);
    LinearAttentionCheckpointCache cache(rows, BLOCK_SIZE, 2, std::make_unique<FixedPlacement>(std::vector<size_t>{4}));
    const auto writer = make_group(make_tokens(6, 0), 0);
    const int live = allocate_live_row(rows, writer);
    cache.plan_prompt_checkpoints(writer, 0, 0);
    run_step(cache, writer, 6, live);
    cache.free_sequence(writer->get_sequences().front()->get_id());

    const auto reader = make_group(make_tokens(6, 0), 1);
    const auto sequence = reader->get_sequences().front();
    ASSERT_EQ(cache.find(sequence, 4), 4);
    EXPECT_FALSE(cache.prepare_restore(sequence, 4));
    EXPECT_TRUE(rows.can_allocate_tokens(reader, 1));
    allocate_live_row(rows, reader);
    EXPECT_EQ(rows.get_total_block_count(), 2);
    rows.free_sequence(writer->get_sequences().front()->get_id());
    rows.free_sequence(sequence->get_id());
}

namespace {

/// Saves the state at token 4 of a request whose prompt starts with @p first, then frees it with @p retention.
void save_and_finish(BlockManager& rows,
                     LinearAttentionCheckpointCache& cache,
                     int64_t first,
                     uint64_t request_id,
                     const std::optional<CacheRetentionConfig>& retention) {
    const auto group = make_group(make_tokens(6, first), request_id);
    const int live_row = allocate_live_row(rows, group);
    cache.plan_prompt_checkpoints(group, 0, 0);
    run_step(cache, group, 6, live_row);
    cache.free_sequence(group->get_sequences().front()->get_id(), /*publish_end=*/true, retention);
    rows.free_sequence(group->get_sequences().front()->get_id());
}

size_t find_saved(LinearAttentionCheckpointCache& cache, int64_t first, uint64_t request_id) {
    return cache.find(make_group(make_tokens(6, first), request_id)->get_sequences().front(), 5);
}

}  // namespace

TEST(LinearAttentionCheckpointCache, evicts_lower_retention_priority_before_less_recently_used_states) {
    BlockManager rows(8, false, 1, 1, 1);
    LinearAttentionCheckpointCache cache(rows, BLOCK_SIZE, 2, std::make_unique<FixedPlacement>(std::vector<size_t>{4}));
    save_and_finish(rows, cache, 0, 0, CacheRetentionConfig{10});
    save_and_finish(rows, cache, 100, 1, CacheRetentionConfig{});
    // At capacity: the state without a hint goes, although the kept one was used less recently.
    save_and_finish(rows, cache, 200, 2, std::nullopt);

    EXPECT_EQ(find_saved(cache, 0, 3), 4);
    EXPECT_EQ(find_saved(cache, 100, 4), 0);
    EXPECT_EQ(find_saved(cache, 200, 5), 4);
}

TEST(LinearAttentionCheckpointCache, expired_retention_falls_back_to_least_recently_used_order) {
    BlockManager rows(8, false, 1, 1, 1);
    LinearAttentionCheckpointCache cache(rows, BLOCK_SIZE, 2, std::make_unique<FixedPlacement>(std::vector<size_t>{4}));
    save_and_finish(rows, cache, 0, 0, CacheRetentionConfig{10, std::chrono::milliseconds(1)});
    save_and_finish(rows, cache, 100, 1, CacheRetentionConfig{});
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    save_and_finish(rows, cache, 200, 2, std::nullopt);

    EXPECT_EQ(find_saved(cache, 0, 3), 0);
    EXPECT_EQ(find_saved(cache, 100, 4), 4);
    EXPECT_EQ(find_saved(cache, 200, 5), 4);
}

namespace {

/// Records what LinearAttentionCheckpointCache hands to the KV cache offload tier.
struct RecordingOffloadObserver final : public IOverwrittenBlockObserver {
    std::vector<uint64_t> stored;
    std::vector<uint64_t> published;

    void on_blocks_overwritten(size_t, const BlocksPerLayer&) override {}
    void on_checkpoint_stored(size_t hash, const std::optional<ContentHash>&, const BlocksPerLayer&) override {
        stored.push_back(hash);
    }
    void on_checkpoint_published(size_t hash, const std::optional<ContentHash>&, const BlocksPerLayer&) override {
        published.push_back(hash);
    }
};

/// An offload store holding the checkpoints of @p held hashes.
struct FakeCheckpointStore final : public IExternalPrefixSource {
    std::set<size_t> held;
    std::vector<size_t> probed;
    std::vector<std::pair<size_t, size_t>> loaded;

    bool contains(size_t hash) const override {
        return held.count(hash) != 0;
    }
    std::vector<bool> probe(const std::vector<size_t>& chain) override {
        probed = chain;
        return IExternalPrefixSource::probe(chain);
    }
    bool load_into(size_t hash, size_t block_index) override {
        loaded.emplace_back(hash, block_index);
        return contains(hash);
    }
};

uint64_t hash_at(int64_t first, size_t length, size_t position) {
    return make_group(make_tokens(length, first), 99)->get_sequences().front()->get_hash(position, BLOCK_SIZE);
}

}  // namespace

TEST(LinearAttentionCheckpointCache, offload_observer_stores_an_evicted_state_and_gets_finished_ones_offered) {
    BlockManager rows(8, false, 1, 1, 1);
    LinearAttentionCheckpointCache cache(rows, BLOCK_SIZE, 1, std::make_unique<FixedPlacement>(std::vector<size_t>{4}));
    RecordingOffloadObserver observer;
    cache.set_offload_observer(&observer);

    save_and_finish(rows, cache, 0, 0, std::nullopt);
    EXPECT_TRUE(observer.stored.empty());
    EXPECT_EQ(observer.published, std::vector<uint64_t>{hash_at(0, 6, 4)});

    // At capacity, the first state leaves device memory through the store.
    save_and_finish(rows, cache, 100, 1, std::nullopt);
    EXPECT_EQ(observer.stored, std::vector<uint64_t>{hash_at(0, 6, 4)});

    // clear() drops the states without storing them.
    cache.clear();
    EXPECT_EQ(observer.stored.size(), 1u);
    cache.set_offload_observer(nullptr);
}

TEST(LinearAttentionCheckpointCache, offload_follows_the_retention_hint_of_the_request) {
    BlockManager rows(8, false, 1, 1, 1);
    LinearAttentionCheckpointCache cache(rows, BLOCK_SIZE, 2, std::make_unique<FixedPlacement>(std::vector<size_t>{4}));
    RecordingOffloadObserver observer;
    cache.set_offload_observer(&observer);

    // A kept state is stored as soon as its request finishes.
    save_and_finish(rows, cache, 0, 0, CacheRetentionConfig{10});
    EXPECT_EQ(observer.stored, std::vector<uint64_t>{hash_at(0, 6, 4)});
    EXPECT_TRUE(observer.published.empty());

    // A state marked to be evicted first is neither offered nor stored when the next state takes its place.
    save_and_finish(rows, cache, 100, 1, CacheRetentionConfig{-1});
    save_and_finish(rows, cache, 200, 2, std::nullopt);
    EXPECT_EQ(find_saved(cache, 100, 3), 0u);
    EXPECT_EQ(observer.stored, std::vector<uint64_t>{hash_at(0, 6, 4)});
    EXPECT_EQ(observer.published, std::vector<uint64_t>{hash_at(200, 6, 4)});
    cache.set_offload_observer(nullptr);
}

TEST(LinearAttentionCheckpointCache, warm_from_store_reads_the_latest_stored_checkpoint_into_a_free_row) {
    BlockManager rows(4, false, 1, 1, 1, false, /*max_total_blocks=*/4);
    LinearAttentionCheckpointCache cache(rows, BLOCK_SIZE, 4, std::make_unique<FixedPlacement>(std::vector<size_t>{}));
    FakeCheckpointStore store;
    store.held = {hash_at(500, 10, 4), hash_at(500, 10, 8)};
    const auto reader_group = make_group(make_tokens(10, 500), 1);
    const auto reader = reader_group->get_sequences().front();

    WarmupStats stats;
    EXPECT_EQ(cache.warm_from_store(reader, /*max_position=*/9, store, {}, &stats), 8u);

    // The whole chain is asked in order, as a store numbers the entries by their place in the query.
    EXPECT_EQ(store.probed, (std::vector<size_t>{hash_at(500, 10, 4), hash_at(500, 10, 8)}));
    ASSERT_EQ(store.loaded.size(), 1u);
    EXPECT_EQ(store.loaded.front().first, hash_at(500, 10, 8));
    EXPECT_EQ(cache.find(reader, 9), 8u);
    EXPECT_EQ(stats.store_hit_tokens, 8u);
    EXPECT_EQ(stats.device_hit_tokens, 0u);
    EXPECT_EQ(rows.get_total_block_count(), 4u);

    // Now in device memory, so the next warm-up reads nothing.
    store.loaded.clear();
    EXPECT_EQ(cache.warm_from_store(reader, 9, store, {}, &stats), 8u);
    EXPECT_TRUE(store.loaded.empty());
    EXPECT_EQ(stats.device_hit_tokens, 8u);
}

TEST(LinearAttentionCheckpointCache, warm_from_store_takes_the_row_of_a_saved_state_without_growing_the_pool) {
    BlockManager rows(1, false, 1, 1, 1, false, /*max_total_blocks=*/2);
    LinearAttentionCheckpointCache cache(rows, BLOCK_SIZE, 4, std::make_unique<FixedPlacement>(std::vector<size_t>{4}));
    RecordingOffloadObserver observer;
    cache.set_offload_observer(&observer);
    save_and_finish(rows, cache, 0, 0, std::nullopt);
    // Another sequence holds the only other row.
    const auto live = make_group(make_tokens(6, 300), 1);
    allocate_live_row(rows, live);
    ASSERT_EQ(rows.num_free_blocks(), 0u);
    ASSERT_EQ(rows.get_total_block_count(), 2u);

    FakeCheckpointStore store;
    store.held = {hash_at(500, 10, 8)};
    const auto reader_group = make_group(make_tokens(10, 500), 2);
    const auto reader = reader_group->get_sequences().front();
    EXPECT_EQ(cache.warm_from_store(reader, 9, store, {}, nullptr), 8u);

    // The saved state went to the store before its row took the checkpoint read back.
    EXPECT_EQ(observer.stored, std::vector<uint64_t>{hash_at(0, 6, 4)});
    EXPECT_EQ(find_saved(cache, 0, 3), 0u);
    EXPECT_EQ(cache.find(reader, 9), 8u);
    EXPECT_EQ(rows.get_total_block_count(), 2u);

    cache.set_offload_observer(nullptr);
    rows.free_sequence(live->get_sequences().front()->get_id());
}

// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <numeric>
#include <vector>

#include "continuous_batching/cache/cache_orchestrator.hpp"
#include "continuous_batching/scheduler.hpp"
#include "openvino/genai/generation_config.hpp"
#include "scheduler_test_utils.hpp"
#include "sequence_group.hpp"
#include "utils.hpp"

using namespace ov::genai;

namespace {
constexpr size_t HIDDEN_SIZE = 3;

SequenceGroup::Ptr make_deferred_group(uint64_t request_id, std::vector<int64_t> tokens) {
    return std::make_shared<SequenceGroup>(request_id,
                                           ov::Tensor(ov::element::i64, {1, tokens.size()}, tokens.data()),
                                           utils::get_greedy_config(),
                                           std::nullopt,
                                           std::nullopt,
                                           std::nullopt,
                                           std::nullopt,
                                           HIDDEN_SIZE);
}

// The embedding of token t is {t, t, t}.
ov::Tensor embed(const TokenIds& tokens, size_t begin, size_t end) {
    ov::Tensor embeds(ov::element::f32, {1, end - begin, HIDDEN_SIZE});
    for (size_t i = 0; i < embeds.get_size(); ++i) {
        embeds.data<float>()[i] = static_cast<float>(tokens[begin + i / HIDDEN_SIZE]);
    }
    return embeds;
}

SchedulerConfig make_config(size_t max_num_batched_tokens) {
    SchedulerConfig config;
    config.max_num_batched_tokens = max_num_batched_tokens;
    config.num_kv_blocks = 16;
    config.enable_prefix_caching = true;
    config.dynamic_split_fuse = true;
    config.max_num_seqs = 4;
    return config;
}
}  // namespace

TEST(TestDeferredPromptEmbeds, keeps_the_shape_of_an_embeddings_request) {
    const auto group = make_deferred_group(0, {5, 6, 7});
    EXPECT_EQ(group->get_sequence_group_type(), SequenceGroupType::EMBEDDINGS);
    EXPECT_TRUE(group->has_deferred_embeds());
    EXPECT_EQ(group->get_prompt_len(), 3);
    EXPECT_EQ(group->get_hidden_size(), HIDDEN_SIZE);
    EXPECT_EQ(group->get_prompt_ids(), (TokenIds{5, 6, 7}));
}

TEST(TestDeferredPromptEmbeds, only_scheduled_rows_are_missing) {
    const auto group = make_deferred_group(0, {10, 11, 12, 13, 14, 15, 16, 17, 18, 19});
    const auto config = make_config(4);
    ContinuousBatchingScheduler scheduler(init_cache_orchestrator(config), config);
    std::vector<SequenceGroup::Ptr> requests = {group};

    // The prompt runs in chunks of 4, 4 and 2 tokens, and each step needs the rows of its own chunk only.
    const std::vector<std::pair<size_t, size_t>> chunks = {{0, 4}, {4, 8}, {8, 10}};
    for (const auto& [begin, end] : chunks) {
        std::ignore = scheduler.schedule(requests);
        ASSERT_EQ(group->get_missing_input_embeds_range(), std::make_pair(begin, end));
        group->set_input_embeds(begin, embed(group->get_prompt_ids(), begin, end));
        const auto filled = group->get_missing_input_embeds_range();
        EXPECT_EQ(filled.first, filled.second);
        EXPECT_EQ(group->get_input_embeds().at(begin), std::vector<float>(HIDDEN_SIZE, 10.f + begin));
        group->finish_iteration();
    }
    scheduler.free_sequence(group->get_sequences().front()->get_id());
}

TEST(TestDeferredPromptEmbeds, restored_prefix_is_never_embedded) {
    const auto config = make_config(32);
    ContinuousBatchingScheduler scheduler(init_cache_orchestrator(config), config);

    const auto first = make_deferred_group(0, {0, 1, 2, 3, 4, 5, 6, 7});
    std::vector<SequenceGroup::Ptr> requests = {first};
    std::ignore = scheduler.schedule(requests);
    first->finish_iteration();

    const auto second = make_deferred_group(1, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9});
    scheduler.restore_cached_blocks(second);
    ASSERT_EQ(second->get_num_processed_tokens(), 2 * TEST_BLOCK_SIZE);
    requests = {second};
    std::ignore = scheduler.schedule(requests);
    EXPECT_EQ(second->get_missing_input_embeds_range(), std::make_pair(2 * TEST_BLOCK_SIZE, size_t{10}));

    // A different token must not match the cached prefix.
    const auto other = make_deferred_group(2, {0, 1, 2, 3, 4, 5, 6, 100, 8, 9});
    scheduler.restore_cached_blocks(other);
    EXPECT_EQ(other->get_num_processed_tokens(), TEST_BLOCK_SIZE);

    for (const auto& group : {first, second, other}) {
        scheduler.free_sequence(group->get_sequences().front()->get_id());
    }
}

TEST(TestDeferredPromptEmbeds, rows_stay_filled_when_a_request_starts_again) {
    const auto group = make_deferred_group(0, {0, 1, 2, 3, 4, 5});
    group->schedule_tokens(4);
    group->set_input_embeds(0, embed(group->get_prompt_ids(), 0, 4));
    group->finish_iteration();
    group->preempt_tokens(4);
    group->schedule_tokens(6);
    EXPECT_EQ(group->get_missing_input_embeds_range(), std::make_pair(size_t{4}, size_t{6}));
}

TEST(TestDeferredPromptEmbeds, rejects_rows_of_a_wrong_shape) {
    const auto group = make_deferred_group(0, {0, 1, 2});
    EXPECT_THROW(group->set_input_embeds(0, ov::Tensor(ov::element::f32, {1, 1, HIDDEN_SIZE + 1})), ov::Exception);
    EXPECT_THROW(group->set_input_embeds(2, ov::Tensor(ov::element::f32, {1, 2, HIDDEN_SIZE})), ov::Exception);
}

TEST(TestDeferredPromptEmbeds, given_embeddings_are_not_deferred) {
    const SequenceGroup group(0, ov::Tensor(ov::element::f32, {1, 4, HIDDEN_SIZE}), utils::get_greedy_config());
    EXPECT_FALSE(group.has_deferred_embeds());
    EXPECT_EQ(group.get_hidden_size(), HIDDEN_SIZE);
    const auto range = group.get_missing_input_embeds_range();
    EXPECT_EQ(range.first, range.second);
}

TEST(TestDeferredPromptEmbeds, shared_rows_are_embedded_once) {
    const auto main = make_deferred_group(0, {10, 11, 12, 13, 14, 15});
    const auto draft = make_deferred_group(0, {11, 12, 13, 14, 15});
    draft->share_input_embeds(main, 1);

    main->schedule_tokens(4);
    main->set_input_embeds(0, embed(main->get_prompt_ids(), 0, 4));
    draft->schedule_tokens(5);
    // Tokens 11, 12 and 13 already have rows, and token 10 isn't a token of the draft.
    EXPECT_EQ(draft->get_missing_input_embeds_range(), std::make_pair(size_t{3}, size_t{5}));
    EXPECT_EQ(draft->get_input_embeds_row(0), std::vector<float>(HIDDEN_SIZE, 11.f));

    draft->set_input_embeds(3, embed(draft->get_prompt_ids(), 3, 5));
    main->finish_iteration();
    main->schedule_tokens(2);
    const auto range = main->get_missing_input_embeds_range();
    EXPECT_EQ(range.first, range.second);
    EXPECT_EQ(main->get_input_embeds_row(5), std::vector<float>(HIDDEN_SIZE, 15.f));
}

TEST(TestDeferredPromptEmbeds, rejects_sharing_rows_of_other_tokens) {
    const auto main = make_deferred_group(0, {10, 11, 12});
    EXPECT_THROW(make_deferred_group(0, {11, 13})->share_input_embeds(main, 1), ov::Exception);
    EXPECT_THROW(make_deferred_group(0, {11})->share_input_embeds(main, 1), ov::Exception);
}

TEST(TestDeferredPromptEmbeds, text_prompt_has_one_cache_key) {
    std::vector<int64_t> tokens = {0, 1, 2, 3, 4, 5, 6, 7};
    const ov::Tensor ids(ov::element::i64, {1, tokens.size()}, tokens.data());
    const auto deferred = make_deferred_group(0, tokens);
    const auto make_eager = [&](bool is_text) {
        const auto group = std::make_shared<SequenceGroup>(1, embed(deferred->get_prompt_ids(), 0, tokens.size()),
                                                           utils::get_greedy_config(), std::nullopt, std::nullopt,
                                                           std::nullopt, ids);
        if (is_text) {
            group->set_identified_by_prompt_ids();
        }
        return group;
    };
    const auto text = make_eager(true);
    const auto media = make_eager(false);
    const auto hash = [&](const SequenceGroup::Ptr& group) {
        const auto sequence = group->get_sequences().front();
        sequence->set_prefix_cache_policy(tokens.size());
        return sequence->get_hash(tokens.size(), TEST_BLOCK_SIZE);
    };
    const auto expected = hash(deferred);
    EXPECT_EQ(hash(text), expected);
    EXPECT_NE(hash(media), expected);
}

TEST(TestDeferredPromptEmbeds, skips_rows_already_filled_by_the_shifted_draft) {
    const auto main = make_deferred_group(0, {10, 11, 12, 13, 14, 15});
    const auto draft = make_deferred_group(0, {11, 12, 13, 14, 15});
    draft->share_input_embeds(main, 1);

    draft->schedule_tokens(3);
    draft->set_input_embeds(0, embed(draft->get_prompt_ids(), 0, 3));
    main->schedule_tokens(6);
    // The draft filled rows 1..3. Neither missing span should cross them.
    ASSERT_EQ(main->get_missing_input_embeds_range(), std::make_pair(size_t{0}, size_t{1}));
    main->set_input_embeds(0, embed(main->get_prompt_ids(), 0, 1));
    ASSERT_EQ(main->get_missing_input_embeds_range(), std::make_pair(size_t{4}, size_t{6}));
    main->set_input_embeds(4, embed(main->get_prompt_ids(), 4, 6));
    const auto range = main->get_missing_input_embeds_range();
    EXPECT_EQ(range.first, range.second);
    for (size_t i = 0; i < 6; ++i) {
        EXPECT_EQ(main->get_input_embeds_row(i), std::vector<float>(HIDDEN_SIZE, 10.f + i));
    }
}

TEST(TestDeferredPromptEmbeds, draft_releases_its_unused_row_table) {
    constexpr size_t length = 131072;
    const auto main = make_deferred_group(0, TokenIds(length + 1, 42));
    const auto draft = make_deferred_group(0, TokenIds(length, 42));
    const auto bytes = [&] { return draft->get_input_embeds().capacity() * sizeof(std::vector<float>); };
    const size_t before = bytes();
    draft->share_input_embeds(main, 1);
    RecordProperty("draft_table_bytes_before", std::to_string(before));
    RecordProperty("draft_table_bytes_after", std::to_string(bytes()));
    EXPECT_EQ(bytes(), 0u);
    EXPECT_EQ(draft->get_hidden_size(), HIDDEN_SIZE);
    EXPECT_EQ(draft->get_prompt_len(), length);
    draft->set_input_embeds(length - 1, embed(draft->get_prompt_ids(), length - 1, length));
    EXPECT_EQ(main->get_input_embeds_row(length), std::vector<float>(HIDDEN_SIZE, 42.f));
    EXPECT_THROW(draft->set_input_embeds(length, embed(draft->get_prompt_ids(), 0, 1)), ov::Exception);
}

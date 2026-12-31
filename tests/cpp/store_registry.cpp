// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <atomic>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "continuous_batching/cache/default_file_store.hpp"
#include "continuous_batching/cache/kv_cache_disk_layout.hpp"
#include "continuous_batching/cache/store_registry.hpp"
#include "logger.hpp"

using namespace ov::genai;

namespace {

constexpr size_t BLOCK_SIZE = 32;
constexpr size_t NUM_BLOCKS = 4;

OffloadSettings make_config() {
    OffloadSettings config;
    config.kv_cache_dir = std::filesystem::temp_directory_path().string();
    config.capacity_bytes = BLOCK_SIZE * NUM_BLOCKS;
    return config;
}

KVCacheDiskLayout make_layout() {
    return KVCacheDiskLayout({BLOCK_SIZE}, {0});
}

std::vector<uint8_t> make_block(uint8_t seed) {
    std::vector<uint8_t> data(BLOCK_SIZE);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<uint8_t>(seed + i);
    }
    return data;
}

// Tests that name a block by one number give it a digest made of that number, which every store takes.
PrefixKey hash_key(size_t hash) {
    return PrefixKey{hash, ContentHash{hash, hash}};
}

bool has_hash(const IKVCacheStore& store, size_t hash) {
    return store.has_blocks({hash_key(hash)})[0];
}

bool write_hash(IKVCacheStore& store, size_t hash, const std::vector<uint8_t>& data) {
    return store.write_blocks({hash_key(hash)}, {&data})[0];
}

bool read_hash(const IKVCacheStore& store, size_t hash, std::vector<uint8_t>& data) {
    std::vector<std::vector<uint8_t>> blocks;
    if (!store.read_blocks({hash_key(hash)}, blocks)[0]) {
        return false;
    }
    data = std::move(blocks[0]);
    return true;
}

void drop_hash(IKVCacheStore& store, size_t hash) {
    store.invalidate(hash_key(hash));
}

/// How many more blocks the store has room for without evicting; informational.
size_t free_blocks(const IKVCacheStore& store) {
    return dynamic_cast<const DefaultFileGroupStore&>(store).get_num_free_blocks();
}

void expect_store_is_usable(IKVCacheStore& store) {
    EXPECT_EQ(store.block_bytes(), BLOCK_SIZE);
    EXPECT_EQ(store.capacity_blocks_hint(), NUM_BLOCKS);
    EXPECT_FALSE(has_hash(store, 1));

    const auto expected = make_block(/*seed=*/5);
    ASSERT_TRUE(write_hash(store, 1, expected));
    ASSERT_TRUE(has_hash(store, 1));

    std::vector<uint8_t> actual;
    ASSERT_TRUE(read_hash(store, 1, actual));
    EXPECT_EQ(actual, expected);
}

}  // namespace

TEST(TestStoreRegistry, DefaultConfigUsesTheInTreeFileStoreDirectly) {
    auto store = open_kv_cache_store(make_layout(), make_config(), "CPU", "kv");
    ASSERT_NE(store, nullptr);
    expect_store_is_usable(*store);
}

namespace {

// A KV group of one-block slots and a linear-attention group of slots twice that size, as a hybrid model has.
std::vector<StoreGroupSpec> make_group_specs(const std::string& tag, uint64_t kv_capacity_bytes, uint64_t la_capacity_bytes) {
    return {StoreGroupSpec{"kv", "kv_" + tag, make_layout(), kv_capacity_bytes},
            StoreGroupSpec{"la", "la_" + tag, KVCacheDiskLayout({2 * BLOCK_SIZE}, {0}), la_capacity_bytes}};
}

}  // namespace

TEST(TestStoreRegistry, GroupedStoreOfTheDefaultBackendHasAnIndependentStorePerGroup) {
    const auto specs = make_group_specs("default", NUM_BLOCKS * BLOCK_SIZE, NUM_BLOCKS * 2 * BLOCK_SIZE);
    auto stores = open_grouped_kv_cache_store(specs, make_config(), "CPU", "kv+la");
    ASSERT_NE(stores, nullptr);
    ASSERT_EQ(stores->group_count(), 2u);
    auto kv = stores->group(0);
    auto la = stores->group(1);

    EXPECT_EQ(kv->block_bytes(), BLOCK_SIZE);
    EXPECT_EQ(la->block_bytes(), 2 * BLOCK_SIZE);
    ASSERT_TRUE(write_hash(*kv, 1, make_block(/*seed=*/3)));
    EXPECT_FALSE(has_hash(*la, 1));
}

namespace {

PrefixKey digest_key(uint64_t number) {
    return PrefixKey{static_cast<size_t>(number), ContentHash{number, number * 7 + 1}};
}

std::filesystem::path fresh_directory(const std::string& name) {
    const auto directory = std::filesystem::temp_directory_path() / name;
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    return directory;
}

OffloadSettings make_default_store_config(const std::filesystem::path& directory) {
    OffloadSettings config = make_config();
    config.kv_cache_dir = directory.string();
    config.persistent = true;
    return config;
}

bool write_one(IKVCacheStore& store, const PrefixKey& key, const std::vector<uint8_t>& data) {
    return store.write_blocks({key}, {&data})[0];
}

bool has_one(const IKVCacheStore& store, const PrefixKey& key) {
    return store.has_blocks({key})[0];
}

std::filesystem::path find_slots_file(const std::filesystem::path& directory) {
    for (const auto& entry : std::filesystem::recursive_directory_iterator(directory)) {
        if (entry.path().extension() == ".slots") {
            return entry.path();
        }
    }
    return {};
}

}  // namespace

// A persistent store is kept in kv_cache_dir for the next run.
TEST(TestStoreRegistry, DefaultStoreKeepsBlocksOfAModelAcrossReopening) {
    const auto directory = fresh_directory("openvino_genai_default_store_reopen");
    const OffloadSettings config = make_default_store_config(directory);
    {
        auto store = open_kv_cache_store(make_layout(), config, "CPU", "kv:model_a");
        ASSERT_TRUE(store->is_persistent());
        ASSERT_TRUE(write_one(*store, digest_key(1), make_block(1)));
        ASSERT_TRUE(write_one(*store, digest_key(2), make_block(2)));
    }

    auto reopened = open_kv_cache_store(make_layout(), config, "CPU", "kv:model_a");
    EXPECT_TRUE(has_one(*reopened, digest_key(1)));
    EXPECT_EQ(free_blocks(*reopened), NUM_BLOCKS - 2);
    std::vector<std::vector<uint8_t>> data;
    ASSERT_TRUE(reopened->read_blocks({digest_key(2)}, data)[0]);
    EXPECT_EQ(data[0], make_block(2));

    auto other_model = open_kv_cache_store(make_layout(), config, "CPU", "kv:model_b");
    EXPECT_FALSE(has_one(*other_model, digest_key(1)));
    reopened.reset();
    other_model.reset();
    std::filesystem::remove_all(directory);
}

TEST(TestStoreRegistry, DefaultStoreDropsTheCacheOfAnEarlierRunWhenNotReused) {
    const auto directory = fresh_directory("openvino_genai_default_store_purge");
    OffloadSettings config = make_default_store_config(directory);
    {
        auto store = open_kv_cache_store(make_layout(), config, "CPU", "kv:model_a");
        ASSERT_TRUE(write_one(*store, digest_key(1), make_block(1)));
    }

    config.reuse_ssd_cache = false;
    auto purged = open_kv_cache_store(make_layout(), config, "CPU", "kv:model_a");
    EXPECT_FALSE(has_one(*purged, digest_key(1)));
    EXPECT_EQ(free_blocks(*purged), NUM_BLOCKS);
    purged.reset();
    std::filesystem::remove_all(directory);
}

TEST(TestStoreRegistry, DefaultStoreEvictsTheLeastRecentlyUsedBlock) {
    const auto directory = fresh_directory("openvino_genai_default_store_lru");
    auto store = open_kv_cache_store(make_layout(), make_default_store_config(directory), "CPU", "kv:model_a");
    for (uint64_t number = 1; number <= NUM_BLOCKS; ++number) {
        ASSERT_TRUE(write_one(*store, digest_key(number), make_block(static_cast<uint8_t>(number))));
    }

    std::vector<std::vector<uint8_t>> data;
    ASSERT_TRUE(store->read_blocks({digest_key(1)}, data)[0]);  // a hit makes block 1 the most recent
    ASSERT_TRUE(write_one(*store, digest_key(5), make_block(5)));      // never fails for lack of capacity

    EXPECT_TRUE(has_one(*store, digest_key(1)));
    EXPECT_FALSE(has_one(*store, digest_key(2)));
    EXPECT_TRUE(has_one(*store, digest_key(5)));
    store.reset();
    std::filesystem::remove_all(directory);
}

TEST(TestStoreRegistry, DefaultStoreRestoresTheEvictionOrderAfterReopening) {
    const auto directory = fresh_directory("openvino_genai_default_store_order");
    const OffloadSettings config = make_default_store_config(directory);
    {
        auto store = open_kv_cache_store(make_layout(), config, "CPU", "kv:model_a");
        for (uint64_t number = 1; number <= NUM_BLOCKS; ++number) {
            ASSERT_TRUE(write_one(*store, digest_key(number), make_block(static_cast<uint8_t>(number))));
        }
    }

    auto reopened = open_kv_cache_store(make_layout(), config, "CPU", "kv:model_a");
    ASSERT_TRUE(write_one(*reopened, digest_key(5), make_block(5)));
    EXPECT_FALSE(has_one(*reopened, digest_key(1)));  // written first, so least recent
    EXPECT_TRUE(has_one(*reopened, digest_key(2)));
    reopened.reset();
    std::filesystem::remove_all(directory);
}

TEST(TestStoreRegistry, DefaultStoreTreatsADamagedBlockAsMissing) {
    const auto directory = fresh_directory("openvino_genai_default_store_damage");
    const OffloadSettings config = make_default_store_config(directory);
    {
        auto store = open_kv_cache_store(make_layout(), config, "CPU", "kv:model_a");
        ASSERT_TRUE(write_one(*store, digest_key(1), make_block(1)));
    }
    {
        const auto slots = find_slots_file(directory);
        ASSERT_FALSE(slots.empty());
        std::fstream file(slots, std::ios::in | std::ios::out | std::ios::binary);
        file.seekp(64 + 3);  // inside the payload of the first slot, behind its 64 byte header
        const char flipped = 0x5A;
        file.write(&flipped, 1);
    }

    auto reopened = open_kv_cache_store(make_layout(), config, "CPU", "kv:model_a");
    ASSERT_TRUE(has_one(*reopened, digest_key(1)));
    std::vector<std::vector<uint8_t>> data;
    EXPECT_FALSE(reopened->read_blocks({digest_key(1)}, data)[0]);
    EXPECT_FALSE(has_one(*reopened, digest_key(1)));
    EXPECT_EQ(free_blocks(*reopened), NUM_BLOCKS);
    reopened.reset();
    std::filesystem::remove_all(directory);
}

TEST(TestStoreRegistry, DefaultStoreRefusesToOpenADirectoryInUse) {
    const auto directory = fresh_directory("openvino_genai_default_store_lock");
    const OffloadSettings config = make_default_store_config(directory);
    auto first = open_kv_cache_store(make_layout(), config, "CPU", "kv:model_a");
    EXPECT_THROW(open_kv_cache_store(make_layout(), config, "CPU", "kv:model_a"), ov::Exception);
    EXPECT_NO_THROW(open_kv_cache_store(make_layout(), config, "CPU", "kv:model_b"));
    first.reset();
    EXPECT_NO_THROW(open_kv_cache_store(make_layout(), config, "CPU", "kv:model_a"));
    std::filesystem::remove_all(directory);
}

TEST(TestStoreRegistry, PersistentDefaultStoreSkipsABlockWithoutADigest) {
    const auto directory = fresh_directory("openvino_genai_default_store_no_digest");
    auto store = open_kv_cache_store(make_layout(), make_default_store_config(directory), "CPU", "kv:model_a");
    EXPECT_FALSE(write_one(*store, PrefixKey{5, std::nullopt}, make_block(5)));
    EXPECT_FALSE(has_one(*store, PrefixKey{5, std::nullopt}));
    store.reset();
    std::filesystem::remove_all(directory);
}

TEST(TestStoreRegistry, DefaultStoreWithoutAModelIdentityLeavesNothingBehind) {
    const auto directory = fresh_directory("openvino_genai_default_store_private");
    {
        OffloadSettings config = make_default_store_config(directory);
        config.persistent = false;
        auto store = open_kv_cache_store(make_layout(), config, "CPU", "kv");
        EXPECT_FALSE(store->is_persistent());
        ASSERT_TRUE(write_one(*store, PrefixKey{5, std::nullopt}, make_block(5)));
    }
    EXPECT_TRUE(find_slots_file(directory).empty());
    std::filesystem::remove_all(directory);
}

TEST(TestStoreRegistry, DefaultStoreRequiresAnExistingKvCacheDirectory) {
    OffloadSettings config = make_config();
    config.kv_cache_dir.clear();
    EXPECT_THROW(open_kv_cache_store(make_layout(), config, "CPU", "kv:model_a"), ov::Exception);
    config.kv_cache_dir = (std::filesystem::temp_directory_path() / "openvino_genai_default_store_missing").string();
    EXPECT_THROW(open_kv_cache_store(make_layout(), config, "CPU", "kv:model_a"), ov::Exception);
}

TEST(TestStoreRegistry, DefaultStoreRejectsACapacityWhoseFileSizeOverflows) {
    const auto directory = std::filesystem::temp_directory_path() / "openvino_genai_overflow_test";
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    EXPECT_THROW(DefaultFileStore(directory, "kv", {{"kv", BLOCK_SIZE, std::numeric_limits<size_t>::max() / 2}},
                                  /*persistent=*/false, /*reuse_existing=*/false),
                 ov::Exception);
    std::filesystem::remove_all(directory);
}

// A restore reads while the writer thread stores and evicts; what it finds must be the block it asked for.
TEST(TestStoreRegistry, DefaultStoreServesReadsWhileAnotherThreadWritesAndEvicts) {
    auto store = open_kv_cache_store(make_layout(), make_config(), "CPU", "kv");
    ASSERT_NE(store, nullptr);
    constexpr size_t num_hashes = 400;
    std::atomic<bool> done{false};
    std::atomic<size_t> wrong{0};

    std::thread writer([&] {
        for (size_t hash = 1; hash <= num_hashes; ++hash) {
            write_hash(*store, hash, make_block(static_cast<uint8_t>(hash)));
        }
        done = true;
    });
    std::thread reader([&] {
        for (size_t round = 0; !done; ++round) {
            const size_t hash = 1 + round % num_hashes;
            std::vector<uint8_t> data;
            if (read_hash(*store, hash, data) && data != make_block(static_cast<uint8_t>(hash))) {
                ++wrong;
            }
        }
    });
    writer.join();
    reader.join();

    EXPECT_EQ(wrong.load(), 0u);
    std::vector<uint8_t> newest;
    ASSERT_TRUE(read_hash(*store, num_hashes, newest));
    EXPECT_EQ(newest, make_block(static_cast<uint8_t>(num_hashes)));
}

// A block that is stored again with other bytes is replaced as a whole: a reader meets the old bytes or the new ones,
// and the block is never dropped as damaged while the rewrite is under way.
TEST(TestStoreRegistry, RewritingABlockNeverDropsItOrShowsAHalfWrittenOneToAReader) {
    const auto directory = fresh_directory("openvino_genai_default_store_rewrite");
    auto store = open_kv_cache_store(make_layout(), make_default_store_config(directory), "CPU", "kv:model_a");
    ASSERT_TRUE(write_one(*store, digest_key(1), make_block(1)));
    std::atomic<bool> done{false};
    std::atomic<size_t> dropped{0};
    std::atomic<size_t> wrong{0};

    std::thread writer([&] {
        for (size_t round = 0; round < 2000; ++round) {
            write_one(*store, digest_key(1), make_block(round % 2 == 0 ? 2 : 1));
        }
        done = true;
    });
    std::thread reader([&] {
        while (!done) {
            std::vector<std::vector<uint8_t>> data;
            if (store->read_blocks({digest_key(1)}, data)[0] && data[0] != make_block(1) && data[0] != make_block(2)) {
                ++wrong;
            }
            if (!has_one(*store, digest_key(1))) {
                ++dropped;
            }
        }
    });
    writer.join();
    reader.join();

    EXPECT_EQ(dropped.load(), 0u);
    EXPECT_EQ(wrong.load(), 0u);
    std::vector<std::vector<uint8_t>> last;
    EXPECT_TRUE(store->read_blocks({digest_key(1)}, last)[0]);
    EXPECT_EQ(free_blocks(*store), NUM_BLOCKS - 1);
    store.reset();
    std::filesystem::remove_all(directory);
}

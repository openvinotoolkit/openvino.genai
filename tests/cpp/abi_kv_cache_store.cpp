// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <atomic>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "abi_file_store_provider.hpp"
#include "continuous_batching/cache/abi_kv_cache_store.hpp"
#include "openvino/core/except.hpp"

using namespace ov::genai;

namespace {

constexpr size_t BLOCK_SIZE = 64;

std::unique_ptr<AbiKVCacheStore> open_store(size_t num_blocks, bool pass_capabilities = true) {
    const OvKVCacheStoreModuleInfo* module_info = get_file_store_provider_module_info();
    const OvKVCacheStoreProviderDescriptor* provider = module_info->get_provider(0);

    const std::string block_size_str = std::to_string(BLOCK_SIZE);
    const OvKVCacheProperty properties[] = {{"block_size_bytes", block_size_str.c_str()}};

    OvKVCacheStoreOpenOptions options{};
    options.directory = nullptr;  // system temp directory
    options.capacity_bytes = BLOCK_SIZE * num_blocks;
    options.properties = properties;
    options.property_count = 1;

    OvKVCacheStoreOpenResult result{};
    const OvKVCacheStatus status = provider->vtable->open(provider->self, nullptr, &options, &result);
    EXPECT_EQ(status, OV_KVCACHE_OK);
    EXPECT_EQ(result.status, OV_KVCACHE_OK);
    EXPECT_NE(result.vtable, nullptr);
    EXPECT_NE(result.store, nullptr);

    AbiKVCacheStore::StoreInfo info;
    if (pass_capabilities) {
        info.capabilities = provider->capabilities;
        if (result.has_semantics_fingerprint != 0) {
            info.semantics_fingerprint = result.store_semantics_fingerprint;
        }
    }
    return std::make_unique<AbiKVCacheStore>(result.vtable, result.store, "kv", BLOCK_SIZE, num_blocks, info);
}

std::vector<uint8_t> make_block(uint8_t seed) {
    std::vector<uint8_t> data(BLOCK_SIZE);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<uint8_t>(seed + i);
    }
    return data;
}


// The plugin is addressed by digest, so the tests that name a block by one number give it a digest made of that number.
PrefixKey key_of(size_t hash) {
    return PrefixKey{hash, ContentHash{hash, hash}};
}

bool has_one(const AbiKVCacheStore& store, size_t hash) {
    return store.has_blocks({key_of(hash)})[0];
}

bool write_one(AbiKVCacheStore& store, size_t hash, const std::vector<uint8_t>& data) {
    return store.write_blocks({key_of(hash)}, {&data})[0];
}

bool read_one(const AbiKVCacheStore& store, size_t hash, std::vector<uint8_t>& data) {
    std::vector<std::vector<uint8_t>> blocks;
    if (!store.read_blocks({key_of(hash)}, blocks)[0]) {
        return false;
    }
    data = std::move(blocks[0]);
    return true;
}

void drop_one(AbiKVCacheStore& store, size_t hash) {
    store.invalidate(key_of(hash));
}

std::vector<PrefixKey> keys_of(const std::vector<size_t>& hashes) {
    std::vector<PrefixKey> keys;
    for (const size_t hash : hashes) {
        keys.push_back(key_of(hash));
    }
    return keys;
}

std::vector<bool> has_many(const AbiKVCacheStore& store, const std::vector<size_t>& hashes) {
    return store.has_blocks(keys_of(hashes));
}

std::vector<bool> write_many(AbiKVCacheStore& store,
                             const std::vector<size_t>& hashes,
                             const std::vector<const std::vector<uint8_t>*>& data) {
    return store.write_blocks(keys_of(hashes), data);
}

std::vector<bool> read_many(const AbiKVCacheStore& store,
                            const std::vector<size_t>& hashes,
                            std::vector<std::vector<uint8_t>>& data) {
    return store.read_blocks(keys_of(hashes), data);
}

}  // namespace

TEST(TestAbiFileStoreProvider, ModuleHandshakeIsWellFormed) {
    const OvKVCacheStoreModuleInfo* module_info = get_file_store_provider_module_info();
    ASSERT_NE(module_info, nullptr);
    EXPECT_EQ(module_info->abi_major, static_cast<uint32_t>(OV_KVCACHE_STORE_ABI_MAJOR));
    EXPECT_LE(module_info->abi_minor, static_cast<uint32_t>(OV_KVCACHE_STORE_ABI_MINOR));
    ASSERT_EQ(module_info->provider_count, 1u);

    const OvKVCacheStoreProviderDescriptor* provider = module_info->get_provider(0);
    ASSERT_NE(provider, nullptr);
    EXPECT_STREQ(provider->name, "file");
    EXPECT_NE(provider->vtable, nullptr);
    EXPECT_EQ(provider->vtable->struct_bytes, sizeof(OvKVCacheStoreProviderVTable));
    EXPECT_EQ(module_info->get_provider(1), nullptr);
}

TEST(TestAbiFileStoreProvider, WriteThenReadRoundTripsBytesThroughTheAbi) {
    auto store = open_store(/*num_blocks=*/4);
    const auto expected = make_block(/*seed=*/7);

    EXPECT_FALSE(has_one(*store, 42));
    EXPECT_TRUE(write_one(*store, 42, expected));
    EXPECT_TRUE(has_one(*store, 42));

    std::vector<uint8_t> actual;
    ASSERT_TRUE(read_one(*store, 42, actual));
    EXPECT_EQ(actual, expected);
}

TEST(TestAbiFileStoreProvider, HasBlocksAnswersForTheWholeChainInOrder) {
    auto store = open_store(/*num_blocks=*/4);
    ASSERT_TRUE(write_one(*store, 1, make_block(1)));
    ASSERT_TRUE(write_one(*store, 3, make_block(3)));

    EXPECT_EQ(has_many(*store, {1, 2, 3, 4}), (std::vector<bool>{true, false, true, false}));
    EXPECT_TRUE(has_many(*store, {}).empty());
}

TEST(TestAbiFileStoreProvider, AdvertisesAsyncIoAndASemanticsFingerprint) {
    const OvKVCacheStoreProviderDescriptor* provider = get_file_store_provider_module_info()->get_provider(0);
    EXPECT_NE(provider->capabilities & OV_KVCACHE_CAP_ASYNC_IO, 0u);
    EXPECT_NE(provider->capabilities & OV_KVCACHE_CAP_SEMANTICS_FINGERPRINT, 0u);

    auto store = open_store(/*num_blocks=*/2);
    EXPECT_TRUE(store->uses_async_io());
    EXPECT_TRUE(store->get_info().semantics_fingerprint.has_value());
}

TEST(TestAbiFileStoreProvider, StaysOnSynchronousIoWhenTheCapabilityIsNotPassed) {
    auto store = open_store(/*num_blocks=*/2, /*pass_capabilities=*/false);
    EXPECT_FALSE(store->uses_async_io());

    ASSERT_TRUE(write_one(*store, 1, make_block(1)));
    std::vector<uint8_t> actual;
    ASSERT_TRUE(read_one(*store, 1, actual));
    EXPECT_EQ(actual, make_block(1));
}

TEST(TestAbiFileStoreProvider, ReadBlocksReportsEveryBlockOfTheBatchInOrder) {
    auto store = open_store(/*num_blocks=*/4);
    ASSERT_TRUE(write_one(*store, 1, make_block(1)));
    ASSERT_TRUE(write_one(*store, 3, make_block(3)));

    std::vector<std::vector<uint8_t>> data;
    EXPECT_EQ(read_many(*store, {1, 2, 3}, data), (std::vector<bool>{true, false, true}));
    ASSERT_EQ(data.size(), 3u);
    EXPECT_EQ(data[0], make_block(1));
    EXPECT_TRUE(data[1].empty());
    EXPECT_EQ(data[2], make_block(3));

    EXPECT_TRUE(read_many(*store, {}, data).empty());
    EXPECT_TRUE(data.empty());
}

namespace {

/// Wraps the file provider's store vtable to count the async batches and to make every first `wait` answer PENDING.
struct AsyncSpy {
    static inline const OvKVCacheStoreVTable* inner = nullptr;
    static inline size_t submitted = 0;
    static inline size_t terminal_waits = 0;
    static inline size_t sync_reads = 0;
    static inline size_t sync_writes = 0;
    static inline OvKVCacheAsyncToken pending_once = 0;

    static OvKVCacheStatus read_blocks(void* self, const OvKVCacheStoreReadRequest* r, OvKVCacheStoreReadResult* o, size_t n) {
        ++sync_reads;
        return inner->read_blocks(self, r, o, n);
    }
    static OvKVCacheStatus write_blocks(void* self, const OvKVCacheStoreWriteRequest* r, OvKVCacheStoreWriteResult* o, size_t n) {
        ++sync_writes;
        return inner->write_blocks(self, r, o, n);
    }
    static OvKVCacheStatus read_async(void* self,
                                      const OvKVCacheStoreReadRequest* r,
                                      OvKVCacheStoreReadResult* o,
                                      size_t n,
                                      OvKVCacheAsyncToken* token) {
        ++submitted;
        return inner->read_blocks_async(self, r, o, n, token);
    }
    static OvKVCacheStatus write_async(void* self,
                                       const OvKVCacheStoreWriteRequest* r,
                                       OvKVCacheStoreWriteResult* o,
                                       size_t n,
                                       OvKVCacheAsyncToken* token) {
        ++submitted;
        return inner->write_blocks_async(self, r, o, n, token);
    }
    static OvKVCacheStatus wait(void* self, OvKVCacheAsyncToken token, uint32_t timeout_ms) {
        if (pending_once != token) {
            pending_once = token;
            return OV_KVCACHE_PENDING;
        }
        pending_once = 0;
        ++terminal_waits;
        return inner->wait(self, token, timeout_ms);
    }
};

}  // namespace

TEST(TestAbiFileStoreProvider, EveryAsyncBatchIsWaitedOnUntilItIsTerminal) {
    const OvKVCacheStoreProviderDescriptor* provider = get_file_store_provider_module_info()->get_provider(0);
    const std::string block_size_str = std::to_string(BLOCK_SIZE);
    const OvKVCacheProperty properties[] = {{"block_size_bytes", block_size_str.c_str()}};
    OvKVCacheStoreOpenOptions options{};
    options.capacity_bytes = BLOCK_SIZE * 4;
    options.properties = properties;
    options.property_count = 1;
    OvKVCacheStoreOpenResult opened{};
    ASSERT_EQ(provider->vtable->open(provider->self, nullptr, &options, &opened), OV_KVCACHE_OK);

    AsyncSpy::inner = opened.vtable;
    AsyncSpy::submitted = AsyncSpy::terminal_waits = AsyncSpy::sync_reads = AsyncSpy::sync_writes = 0;
    AsyncSpy::pending_once = 0;
    OvKVCacheStoreVTable spied = *opened.vtable;
    spied.read_blocks = &AsyncSpy::read_blocks;
    spied.write_blocks = &AsyncSpy::write_blocks;
    spied.read_blocks_async = &AsyncSpy::read_async;
    spied.write_blocks_async = &AsyncSpy::write_async;
    spied.wait = &AsyncSpy::wait;

    {
        AbiKVCacheStore store(&spied, opened.store, "kv", BLOCK_SIZE, 4, {provider->capabilities, std::nullopt});
        ASSERT_TRUE(store.uses_async_io());
        ASSERT_TRUE(write_one(store, 1, make_block(1)));
        ASSERT_TRUE(write_one(store, 2, make_block(2)));
        std::vector<std::vector<uint8_t>> data;
        EXPECT_EQ(read_many(store, {1, 2}, data), (std::vector<bool>{true, true}));
        EXPECT_EQ(data[1], make_block(2));
        std::vector<uint8_t> single;
        EXPECT_TRUE(read_one(store, 1, single));
    }

    EXPECT_EQ(AsyncSpy::submitted, 4u);
    EXPECT_EQ(AsyncSpy::terminal_waits, 4u) << "each submitted batch must be waited on until it reports a terminal status";
    EXPECT_EQ(AsyncSpy::sync_reads + AsyncSpy::sync_writes, 0u) << "the synchronous entries are not used when async is advertised";
}

TEST(TestAbiFileStoreProvider, ReadReportsMissForUnknownHash) {
    auto store = open_store(/*num_blocks=*/4);
    std::vector<uint8_t> data;
    EXPECT_FALSE(read_one(*store, 1234, data));
}

namespace {

/// A plugin whose every entry fails, to check that the store turns it into misses instead of exceptions.
struct FailingPlugin {
    static OvKVCacheStatus has_blocks(void*, const OvKVCacheBlockKey*, uint8_t*, size_t) {
        return OV_KVCACHE_ERR_IO;
    }
    static OvKVCacheStatus read_blocks(void*, const OvKVCacheStoreReadRequest*, OvKVCacheStoreReadResult*, size_t) {
        return OV_KVCACHE_ERR_IO;
    }
    static OvKVCacheStatus write_blocks(void*, const OvKVCacheStoreWriteRequest*, OvKVCacheStoreWriteResult*, size_t) {
        return OV_KVCACHE_ERR_IO;
    }
    static OvKVCacheStatus drop_blocks(void*, const OvKVCacheBlockKey*, size_t) {
        return OV_KVCACHE_ERR_IO;
    }
    static OvKVCacheStatus flush(void*) {
        return OV_KVCACHE_ERR_IO;
    }
};

}  // namespace

TEST(TestAbiFileStoreProvider, AFailingPluginMakesMissesAndFailedWritesButNeverThrows) {
    const OvKVCacheStoreProviderDescriptor* provider = get_file_store_provider_module_info()->get_provider(0);
    const std::string block_size_str = std::to_string(BLOCK_SIZE);
    const OvKVCacheProperty properties[] = {{"block_size_bytes", block_size_str.c_str()}};
    OvKVCacheStoreOpenOptions options{};
    options.capacity_bytes = BLOCK_SIZE * 4;
    options.properties = properties;
    options.property_count = 1;
    OvKVCacheStoreOpenResult opened{};
    ASSERT_EQ(provider->vtable->open(provider->self, nullptr, &options, &opened), OV_KVCACHE_OK);

    OvKVCacheStoreVTable failing = *opened.vtable;
    failing.has_blocks = &FailingPlugin::has_blocks;
    failing.read_blocks = &FailingPlugin::read_blocks;
    failing.write_blocks = &FailingPlugin::write_blocks;
    failing.drop_blocks = &FailingPlugin::drop_blocks;
    failing.flush = &FailingPlugin::flush;

    AbiKVCacheStore store(&failing, opened.store, "kv", BLOCK_SIZE, 4, {0, std::nullopt});
    ASSERT_FALSE(store.uses_async_io());

    const auto block = make_block(1);
    EXPECT_EQ(has_many(store, {1, 2}), (std::vector<bool>{false, false}));
    EXPECT_EQ(write_many(store, {1, 2}, {&block, &block}), (std::vector<bool>{false, false}));
    std::vector<std::vector<uint8_t>> data;
    EXPECT_EQ(read_many(store, {1, 2}, data), (std::vector<bool>{false, false}));
    ASSERT_EQ(data.size(), 2u);
    EXPECT_TRUE(data[0].empty());
    drop_one(store, 1);
    store.flush();
}

TEST(TestAbiFileStoreProvider, ABlockOfTheWrongSizeIsNotWrittenAndTheRestOfTheBatchIs) {
    auto store = open_store(/*num_blocks=*/4);
    const auto good = make_block(1);
    const std::vector<uint8_t> too_short(BLOCK_SIZE - 1, 0);

    EXPECT_EQ(write_many(*store, {1, 2}, {&too_short, &good}), (std::vector<bool>{false, true}));
    EXPECT_TRUE(has_one(*store, 2));
    EXPECT_FALSE(has_one(*store, 1));
}

namespace {

/// Returns the stored blocks with a damaged witness, the way a corrupted store would.
struct CorruptWitnessPlugin {
    static inline const OvKVCacheStoreVTable* inner = nullptr;

    static OvKVCacheStatus read_blocks(void* self, const OvKVCacheStoreReadRequest* r, OvKVCacheStoreReadResult* o, size_t n) {
        const OvKVCacheStatus status = inner->read_blocks(self, r, o, n);
        for (size_t i = 0; i < n; ++i) {
            if (o[i].status == OV_KVCACHE_OK && o[i].witness.len > 0) {
                static_cast<uint8_t*>(r[i].witness_out.data)[0] ^= 0xFF;
            }
        }
        return status;
    }
};

}  // namespace

TEST(TestAbiFileStoreProvider, ABlockWhoseWitnessDoesNotMatchIsDroppedAndReadAsAMiss) {
    const OvKVCacheStoreProviderDescriptor* provider = get_file_store_provider_module_info()->get_provider(0);
    const std::string block_size_str = std::to_string(BLOCK_SIZE);
    const OvKVCacheProperty properties[] = {{"block_size_bytes", block_size_str.c_str()}};
    OvKVCacheStoreOpenOptions options{};
    options.capacity_bytes = BLOCK_SIZE * 4;
    options.properties = properties;
    options.property_count = 1;
    OvKVCacheStoreOpenResult opened{};
    ASSERT_EQ(provider->vtable->open(provider->self, nullptr, &options, &opened), OV_KVCACHE_OK);

    CorruptWitnessPlugin::inner = opened.vtable;
    OvKVCacheStoreVTable corrupting = *opened.vtable;
    corrupting.read_blocks = &CorruptWitnessPlugin::read_blocks;

    AbiKVCacheStore store(&corrupting, opened.store, "kv", BLOCK_SIZE, 4, AbiKVCacheStore::StoreInfo{});
    ASSERT_FALSE(store.uses_async_io());
    ASSERT_TRUE(write_one(store, 1, make_block(1)));
    ASSERT_TRUE(has_one(store, 1));

    std::vector<std::vector<uint8_t>> data;
    EXPECT_NO_THROW(EXPECT_EQ(read_many(store, {1}, data), (std::vector<bool>{false})));
    EXPECT_TRUE(data[0].empty());
    EXPECT_FALSE(has_one(store, 1)) << "a block that failed its witness check is dropped from the store";
}

namespace {

/// A plugin whose async batches never finish on their own: `wait` reports PENDING until the host cancels the token.
struct StalledPlugin {
    static inline size_t waits = 0;
    static inline size_t cancels = 0;

    static OvKVCacheStatus wait(void* /*self*/, OvKVCacheAsyncToken /*token*/, uint32_t /*timeout_ms*/) {
        ++waits;
        return cancels == 0 ? OV_KVCACHE_PENDING : OV_KVCACHE_ERR_CANCELLED;
    }
    static OvKVCacheStatus cancel(void* /*self*/, OvKVCacheAsyncToken /*token*/) {
        ++cancels;
        return OV_KVCACHE_OK;
    }
};

}  // namespace

TEST(TestAbiFileStoreProvider, ABatchThatStallsIsCancelledAndFailsInsteadOfBlocking) {
    const OvKVCacheStoreProviderDescriptor* provider = get_file_store_provider_module_info()->get_provider(0);
    const std::string block_size_str = std::to_string(BLOCK_SIZE);
    const OvKVCacheProperty properties[] = {{"block_size_bytes", block_size_str.c_str()}};
    OvKVCacheStoreOpenOptions options{};
    options.capacity_bytes = BLOCK_SIZE * 4;
    options.properties = properties;
    options.property_count = 1;
    OvKVCacheStoreOpenResult opened{};
    ASSERT_EQ(provider->vtable->open(provider->self, nullptr, &options, &opened), OV_KVCACHE_OK);

    StalledPlugin::waits = StalledPlugin::cancels = 0;
    OvKVCacheStoreVTable stalled = *opened.vtable;
    stalled.wait = &StalledPlugin::wait;
    stalled.cancel = &StalledPlugin::cancel;

    AbiKVCacheStore store(&stalled, opened.store, "kv", BLOCK_SIZE, 4, {provider->capabilities, std::nullopt},
                          /*io_timeout_ms=*/20);
    ASSERT_TRUE(store.uses_async_io());
    EXPECT_FALSE(write_one(store, 1, make_block(1))) << "a cancelled batch writes nothing and is not an error";
    EXPECT_EQ(StalledPlugin::cancels, 1u);
    EXPECT_EQ(StalledPlugin::waits, 2u) << "one wait that times out, then the wait for the cancelled token";

    StalledPlugin::waits = StalledPlugin::cancels = 0;
    std::vector<std::vector<uint8_t>> data;
    EXPECT_EQ(read_many(store, {1}, data), (std::vector<bool>{false})) << "a cancelled batch reads nothing";
    EXPECT_EQ(StalledPlugin::cancels, 1u);
    EXPECT_FALSE(store.is_given_up()) << "a cancelled batch that ends in time leaves the store usable";
}

namespace {

/// A plugin that never ends an async batch, even after a cancel, and keeps the buffers of the batch it was given.
struct UnresponsivePlugin {
    static inline const OvKVCacheStoreVTable* inner = nullptr;
    static inline size_t submitted = 0;
    static inline size_t waits = 0;
    static inline size_t cancels = 0;
    static inline size_t probes = 0;
    static inline size_t flushes = 0;
    static inline size_t destroys = 0;
    static inline void* held_buffer = nullptr;
    static inline size_t held_bytes = 0;
    static inline const void* held_source = nullptr;

    static void reset() {
        submitted = waits = cancels = probes = flushes = destroys = 0;
        held_buffer = nullptr;
        held_bytes = 0;
        held_source = nullptr;
    }

    static OvKVCacheStatus read_async(void* /*self*/,
                                      const OvKVCacheStoreReadRequest* reqs,
                                      OvKVCacheStoreReadResult* /*out*/,
                                      size_t /*count*/,
                                      OvKVCacheAsyncToken* token) {
        ++submitted;
        held_buffer = reqs[0].target.base;
        held_bytes = reqs[0].target.bytes;
        *token = 1;
        return OV_KVCACHE_OK;
    }
    static OvKVCacheStatus write_async(void* /*self*/,
                                       const OvKVCacheStoreWriteRequest* reqs,
                                       OvKVCacheStoreWriteResult* /*out*/,
                                       size_t /*count*/,
                                       OvKVCacheAsyncToken* token) {
        ++submitted;
        held_source = reqs[0].source;
        *token = 1;
        return OV_KVCACHE_OK;
    }
    static OvKVCacheStatus wait(void* /*self*/, OvKVCacheAsyncToken /*token*/, uint32_t /*timeout_ms*/) {
        ++waits;
        return OV_KVCACHE_PENDING;
    }
    static OvKVCacheStatus cancel(void* /*self*/, OvKVCacheAsyncToken /*token*/) {
        ++cancels;
        return OV_KVCACHE_OK;
    }
    static OvKVCacheStatus has_blocks(void* self, const OvKVCacheBlockKey* keys, uint8_t* present, size_t count) {
        ++probes;
        return inner->has_blocks(self, keys, present, count);
    }
    static OvKVCacheStatus flush(void* self) {
        ++flushes;
        return inner->flush(self);
    }
    static void destroy(void* self) {
        ++destroys;
        inner->destroy(self);
    }
};

struct OpenedFileStore {
    const OvKVCacheStoreProviderDescriptor* provider = nullptr;
    OvKVCacheStoreOpenResult opened{};
};

OpenedFileStore open_file_store(size_t num_blocks) {
    OpenedFileStore result;
    result.provider = get_file_store_provider_module_info()->get_provider(0);
    const std::string block_size_str = std::to_string(BLOCK_SIZE);
    const OvKVCacheProperty properties[] = {{"block_size_bytes", block_size_str.c_str()}};
    OvKVCacheStoreOpenOptions options{};
    options.capacity_bytes = BLOCK_SIZE * num_blocks;
    options.properties = properties;
    options.property_count = 1;
    EXPECT_EQ(result.provider->vtable->open(result.provider->self, nullptr, &options, &result.opened), OV_KVCACHE_OK);
    return result;
}

}  // namespace

TEST(TestAbiFileStoreProvider, APluginThatIgnoresCancelLeavesAMissAndAGivenUpStoreInsteadOfHanging) {
    auto file_store = open_file_store(/*num_blocks=*/4);
    UnresponsivePlugin::reset();
    UnresponsivePlugin::inner = file_store.opened.vtable;
    OvKVCacheStoreVTable unresponsive = *file_store.opened.vtable;
    unresponsive.read_blocks_async = &UnresponsivePlugin::read_async;
    unresponsive.wait = &UnresponsivePlugin::wait;
    unresponsive.cancel = &UnresponsivePlugin::cancel;
    unresponsive.has_blocks = &UnresponsivePlugin::has_blocks;
    unresponsive.flush = &UnresponsivePlugin::flush;
    unresponsive.destroy = &UnresponsivePlugin::destroy;

    {
        AbiKVCacheStore store(&unresponsive, file_store.opened.store, "kv", BLOCK_SIZE, 4,
                              {file_store.provider->capabilities, std::nullopt}, /*io_timeout_ms=*/20);
        ASSERT_TRUE(store.uses_async_io());

        std::vector<std::vector<uint8_t>> data;
        EXPECT_EQ(read_many(store, {1}, data), (std::vector<bool>{false}));
        EXPECT_TRUE(data[0].empty());
        EXPECT_TRUE(store.is_given_up());
        EXPECT_EQ(UnresponsivePlugin::cancels, 1u);
        EXPECT_EQ(UnresponsivePlugin::waits, 2u) << "one wait that times out, then one for the cancelled token";

        // Nothing reaches the plugin any more, and nothing throws.
        const size_t probes_before = UnresponsivePlugin::probes;
        EXPECT_FALSE(has_one(store, 1));
        EXPECT_EQ(has_many(store, {1, 2}), (std::vector<bool>{false, false}));
        EXPECT_EQ(write_many(store, {1}, {&data[0]}), (std::vector<bool>{false}));
        EXPECT_EQ(read_many(store, {1}, data), (std::vector<bool>{false}));
        EXPECT_NO_THROW(drop_one(store, 1));
        EXPECT_NO_THROW(store.flush());
        EXPECT_EQ(store.get_num_free_blocks(), 0u);
        EXPECT_EQ(UnresponsivePlugin::probes, probes_before);
        EXPECT_EQ(UnresponsivePlugin::submitted, 1u);
    }

    EXPECT_EQ(UnresponsivePlugin::flushes, 0u) << "a store the plugin still uses is not flushed";
    EXPECT_EQ(UnresponsivePlugin::destroys, 0u) << "a store the plugin still uses is not destroyed";

    // The plugin may finish the batch long after the host stopped waiting, so its buffer has to be still there.
    ASSERT_NE(UnresponsivePlugin::held_buffer, nullptr);
    std::memset(UnresponsivePlugin::held_buffer, 0xAB, UnresponsivePlugin::held_bytes);

    file_store.opened.vtable->destroy(file_store.opened.store);
}

TEST(TestAbiFileStoreProvider, AnUnresponsiveWriteIsAMissToo) {
    auto file_store = open_file_store(/*num_blocks=*/4);
    UnresponsivePlugin::reset();
    UnresponsivePlugin::inner = file_store.opened.vtable;
    OvKVCacheStoreVTable unresponsive = *file_store.opened.vtable;
    unresponsive.write_blocks_async = &UnresponsivePlugin::write_async;
    unresponsive.wait = &UnresponsivePlugin::wait;
    unresponsive.cancel = &UnresponsivePlugin::cancel;
    unresponsive.destroy = &UnresponsivePlugin::destroy;

    const std::vector<uint8_t> block = make_block(5);
    {
        AbiKVCacheStore store(&unresponsive, file_store.opened.store, "kv", BLOCK_SIZE, 4,
                              {file_store.provider->capabilities, std::nullopt}, /*io_timeout_ms=*/20);
        EXPECT_EQ(write_many(store, {1}, {&block}), (std::vector<bool>{false}));
        EXPECT_TRUE(store.is_given_up());
    }

    EXPECT_EQ(UnresponsivePlugin::destroys, 0u);
    // The plugin reads a copy that outlives the caller's block, not the caller's block itself.
    EXPECT_NE(UnresponsivePlugin::held_source, block.data());
    ASSERT_NE(UnresponsivePlugin::held_source, nullptr);
    EXPECT_EQ(std::memcmp(UnresponsivePlugin::held_source, block.data(), BLOCK_SIZE), 0);

    file_store.opened.vtable->destroy(file_store.opened.store);
}

TEST(TestAbiFileStoreProvider, AsyncIoIsNotUsedWhenThePluginHasNoCancelEntry) {
    auto file_store = open_file_store(/*num_blocks=*/4);
    OvKVCacheStoreVTable without_cancel = *file_store.opened.vtable;
    without_cancel.cancel = nullptr;

    AbiKVCacheStore store(&without_cancel, file_store.opened.store, "kv", BLOCK_SIZE, 4,
                          {file_store.provider->capabilities, std::nullopt});
    EXPECT_FALSE(store.uses_async_io());
    ASSERT_TRUE(write_one(store, 1, make_block(1)));
    std::vector<uint8_t> actual;
    ASSERT_TRUE(read_one(store, 1, actual));
    EXPECT_EQ(actual, make_block(1));
}

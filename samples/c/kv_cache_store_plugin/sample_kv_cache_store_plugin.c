// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Minimal, illustrative third-party KV cache store plugin.
//
// Implements the full ABI surface declared in kv_cache_store_provider_abi.h. It exports these providers:
//   - "sample-in-memory": a process-local, in-memory linked list - NOT meant for production use (no
//     persistence, no real I/O, naive O(n) key lookup, unbounded memory growth) but enough to show exactly what
//     a vendor plugin needs to implement and how the host drives it.
//   - "sample-persistent-file": keeps every block in its own file under `CacheOffloadConfig::kv_cache_dir`, so blocks
//     survive the process. This is what reuse of the blocks in another process needs. It is still a
//     reference (one file per block, no eviction, no locking across processes), not a production store.
//   - "sample-self-evict-memory": the in-memory store with its own eviction and the other ABI 1.3 capabilities.
//   - "sample-single-group-memory": the in-memory store without OV_KVCACHE_CAP_MULTI_GROUP, which the host rejects.
// The host opens a provider once for all cache groups (OV_KVCACHE_CAP_MULTI_GROUP), so every provider has to serve the
// groups "kv" and "la" from one instance.
// A real plugin would replace the storage in store_read_blocks/store_write_blocks/store_drop_blocks with its own
// I/O and would track its own capacity/eviction instead of growing forever.
//
// Build as a shared library (see CMakeLists.txt in this directory) and point a host's
// `store_library_path` configuration at the resulting .dll/.so; the host discovers it purely
// through the single exported entry symbol at the bottom of this file. This file has no
// dependency beyond the one ABI header - that is the point.

#include "openvino/genai/c/kv_cache_store_provider_abi.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#    include <direct.h>
#    include <io.h>
#    include <windows.h>
typedef CRITICAL_SECTION sample_mutex_t;
static void sample_mutex_init(sample_mutex_t* m) {
    InitializeCriticalSection(m);
}
static void sample_mutex_lock(sample_mutex_t* m) {
    EnterCriticalSection(m);
}
static void sample_mutex_unlock(sample_mutex_t* m) {
    LeaveCriticalSection(m);
}
#else
#    include <dirent.h>
#    include <pthread.h>
#    include <sys/stat.h>
#    include <unistd.h>
typedef pthread_mutex_t sample_mutex_t;
static void sample_mutex_init(sample_mutex_t* m) {
    pthread_mutex_init(m, NULL);
}
static void sample_mutex_lock(sample_mutex_t* m) {
    pthread_mutex_lock(m);
}
static void sample_mutex_unlock(sample_mutex_t* m) {
    pthread_mutex_unlock(m);
}
#endif

/* --------------------------------------------------------------------------
 * Async completion. A batch's work runs inside the submit call here, so a token only carries the final batch status
 * until the host waits on it; a real plugin would hand the batch to its own I/O threads instead and make `wait` block.
 * Tokens come from one monotonic counter and are never reused, so a stale token can only fail with INVALID_ARG.
 * ----------------------------------------------------------------------- */
#define SAMPLE_MAX_TOKENS 256

typedef struct SampleToken {
    OvKVCacheAsyncToken token; /* 0 = free slot */
    void* store;
    OvKVCacheStatus status;
} SampleToken;

static SampleToken g_tokens[SAMPLE_MAX_TOKENS];
static OvKVCacheAsyncToken g_next_token = 1;
static sample_mutex_t g_token_mutex; /* initialised by ensure_registry_mutex() before any store is handed out */

static OvKVCacheStatus sample_reserve_token(void* store, OvKVCacheAsyncToken* out_token) {
    size_t i;
    OvKVCacheStatus status = OV_KVCACHE_ERR_CAPACITY;
    *out_token = 0;
    sample_mutex_lock(&g_token_mutex);
    for (i = 0; i < SAMPLE_MAX_TOKENS; ++i) {
        if (g_tokens[i].token == 0) {
            g_tokens[i].token = g_next_token++;
            g_tokens[i].store = store;
            g_tokens[i].status = OV_KVCACHE_PENDING;
            *out_token = g_tokens[i].token;
            status = OV_KVCACHE_OK;
            break;
        }
    }
    sample_mutex_unlock(&g_token_mutex);
    return status;
}

static void sample_complete_token(OvKVCacheAsyncToken token, OvKVCacheStatus status) {
    size_t i;
    sample_mutex_lock(&g_token_mutex);
    for (i = 0; i < SAMPLE_MAX_TOKENS; ++i) {
        if (g_tokens[i].token == token) {
            g_tokens[i].status = status;
            break;
        }
    }
    sample_mutex_unlock(&g_token_mutex);
}

/* Terminal OK/PARTIAL releases the token; anything else would too, so a wait never has to be repeated. */
static OvKVCacheStatus sample_wait(void* self, OvKVCacheAsyncToken token, uint32_t timeout_ms) {
    size_t i;
    OvKVCacheStatus status = OV_KVCACHE_ERR_INVALID_ARG;
    (void)timeout_ms; /* the batch has finished before its token is returned */
    sample_mutex_lock(&g_token_mutex);
    for (i = 0; i < SAMPLE_MAX_TOKENS; ++i) {
        if (g_tokens[i].token == token && g_tokens[i].store == self) {
            status = g_tokens[i].status;
            g_tokens[i].token = 0;
            break;
        }
    }
    sample_mutex_unlock(&g_token_mutex);
    return status;
}

static OvKVCacheStatus sample_cancel(void* self, OvKVCacheAsyncToken token) {
    (void)self;
    (void)token; /* nothing is ever in flight */
    return OV_KVCACHE_OK;
}

/* ABI 1.2: the host reports what one prefix restore found, once per request. A real plugin prints or exports its
 * reuse metrics here, since its own read_blocks calls only see the rounds of the restore, not the request. */
static void sample_on_restore_finish(void* self, const OvKVCacheRestoreStats* stats) {
    (void)self;
    if (stats == NULL || stats->struct_bytes < sizeof(OvKVCacheRestoreStats)) {
        return;
    }
    /* ABI 1.3: the group tells the reports of the KV and the linear-attention blocks apart when one instance serves both. */
    fprintf(stderr,
            "sample: restore prompt=%llu device_hit=%llu store_hit=%llu reused=%llu group=%.*s\n",
            (unsigned long long)stats->prompt_tokens,
            (unsigned long long)stats->device_hit_tokens,
            (unsigned long long)stats->store_hit_tokens,
            (unsigned long long)stats->reused_tokens,
            (int)stats->group_len,
            stats->group != NULL ? stats->group : "");
}

/* ABI 1.3: before the host probes or writes linear-attention checkpoints it says which tokens each one covers. A plugin
 * that keeps the KV blocks and the checkpoints of a request together would use them to place a checkpoint among the
 * KV blocks (a checkpoint at `token_count` follows block token_count / block_tokens - 1); this sample only reports
 * what it was told. */
static OvKVCacheStatus sample_announce_prefix_tokens(void* self, const OvKVCachePrefixTokens* items, size_t count) {
    size_t i;
    (void)self;
    for (i = 0; i < count; ++i) {
        const OvKVCachePrefixTokens* item = &items[i];
        fprintf(stderr,
                "sample: prefix tokens count=%llu first=%lld last=%lld\n",
                (unsigned long long)item->token_count,
                item->token_count > 0 ? (long long)item->token_ids[0] : 0LL,
                item->token_count > 0 ? (long long)item->token_ids[item->token_count - 1] : 0LL);
    }
    return OV_KVCACHE_OK;
}

/* --------------------------------------------------------------------------
 * A single stored block: payload + the witness the host asked us to keep verbatim, plus a copy of
 * the key's group so unrelated callers sharing one store instance (e.g. KV cache offload vs.
 * linear-attention offload) never collide on a bare hash match.
 * ----------------------------------------------------------------------- */
typedef struct SampleEntry {
    OvKVCacheContentHash hash;
    char* group;
    uint32_t group_len;
    void* data;
    uint64_t bytes;
    void* witness;
    uint64_t witness_len;
    struct SampleEntry* next;
} SampleEntry;

typedef struct SampleStore {
    SampleEntry* head;
    sample_mutex_t mutex;
    uint64_t max_bytes; /* 0 = unbounded; otherwise the oldest blocks are evicted by write_blocks (self-evict provider) */
} SampleStore;

static int hash_equal(const OvKVCacheContentHash* a, const OvKVCacheContentHash* b) {
    return a->lo == b->lo && a->hi == b->hi;
}

static int key_matches_entry(const SampleEntry* entry, const OvKVCacheBlockKey* key) {
    return hash_equal(&entry->hash, &key->hash) && entry->group_len == key->group_len &&
           (key->group_len == 0 || memcmp(entry->group, key->group, key->group_len) == 0);
}

/* Caller must hold store->mutex. */
static SampleEntry* find_locked(SampleStore* store, const OvKVCacheBlockKey* key) {
    SampleEntry* entry;
    for (entry = store->head; entry != NULL; entry = entry->next) {
        if (key_matches_entry(entry, key)) {
            return entry;
        }
    }
    return NULL;
}

/* Caller must hold store->mutex. Not an error if the key is not present. */
static void remove_locked(SampleStore* store, const OvKVCacheBlockKey* key) {
    SampleEntry** link = &store->head;
    while (*link != NULL) {
        if (key_matches_entry(*link, key)) {
            SampleEntry* dead = *link;
            *link = dead->next;
            free(dead->group);
            free(dead->data);
            free(dead->witness);
            free(dead);
            return;
        }
        link = &(*link)->next;
    }
}

/* --------------------------------------------------------------------------
 * Store instance vtable
 * ----------------------------------------------------------------------- */

/* Caller must hold store->mutex. New entries go to the head, so the tail is the oldest one. */
static void evict_oldest_locked(SampleStore* store) {
    SampleEntry** link = &store->head;
    SampleEntry* dead;
    if (*link == NULL) {
        return;
    }
    while ((*link)->next != NULL) {
        link = &(*link)->next;
    }
    dead = *link;
    *link = NULL;
    free(dead->group);
    free(dead->data);
    free(dead->witness);
    free(dead);
}

static uint64_t bytes_locked(const SampleStore* store) {
    uint64_t bytes = 0;
    const SampleEntry* entry;
    for (entry = store->head; entry != NULL; entry = entry->next) {
        bytes += entry->bytes;
    }
    return bytes;
}

static void store_destroy(void* self) {
    /* Store instances are shared across open() calls for the same directory (see provider_open),
     * so destroying one handle must not free data a sibling handle might still read - this sample
     * simply leaks the shared instance for the lifetime of the process, same as a real plugin
     * would leave its on-disk files alone when a caller merely closes its handle. */
    (void)self;
}

static OvKVCacheStatus store_has_blocks(void* self,
                                        const OvKVCacheBlockKey* keys,
                                        uint8_t* out_present,
                                        size_t count) {
    SampleStore* store = (SampleStore*)self;
    size_t i;
    sample_mutex_lock(&store->mutex);
    for (i = 0; i < count; ++i) {
        out_present[i] = find_locked(store, &keys[i]) != NULL ? 1 : 0;
    }
    sample_mutex_unlock(&store->mutex);
    return OV_KVCACHE_OK;
}

static OvKVCacheStatus store_read_blocks(void* self,
                                         const OvKVCacheStoreReadRequest* reqs,
                                         OvKVCacheStoreReadResult* out,
                                         size_t count) {
    SampleStore* store = (SampleStore*)self;
    int any_failed = 0;
    size_t i;
    sample_mutex_lock(&store->mutex);
    for (i = 0; i < count; ++i) {
        const OvKVCacheStoreReadRequest* req = &reqs[i];
        OvKVCacheStoreReadResult* result = &out[i];
        SampleEntry* entry;
        memset(result, 0, sizeof(*result));

        if (req->target.kind != OV_KVCACHE_TARGET_HOST || req->target.base == NULL) {
            result->status = OV_KVCACHE_ERR_UNSUPPORTED;
            any_failed = 1;
            continue;
        }
        entry = find_locked(store, &req->key);
        if (entry == NULL) {
            result->status = OV_KVCACHE_ERR_NOT_FOUND;
            any_failed = 1;
            continue;
        }
        if (entry->bytes != req->target.bytes) {
            result->status = OV_KVCACHE_ERR_INTERNAL;
            any_failed = 1;
            continue;
        }
        memcpy(req->target.base, entry->data, (size_t)entry->bytes);

        if (req->witness_out.data != NULL && entry->witness_len > 0) {
            if (entry->witness_len > req->witness_out.capacity) {
                result->status = OV_KVCACHE_ERR_BUFFER_TOO_SMALL;
                any_failed = 1;
                continue;
            }
            memcpy(req->witness_out.data, entry->witness, (size_t)entry->witness_len);
            result->witness.data = req->witness_out.data;
            result->witness.len = entry->witness_len;
        }
        result->status = OV_KVCACHE_OK;
        result->bytes_read = entry->bytes;
    }
    sample_mutex_unlock(&store->mutex);
    return any_failed ? OV_KVCACHE_PARTIAL : OV_KVCACHE_OK;
}

static OvKVCacheStatus store_write_blocks(void* self,
                                          const OvKVCacheStoreWriteRequest* reqs,
                                          OvKVCacheStoreWriteResult* out,
                                          size_t count) {
    SampleStore* store = (SampleStore*)self;
    int any_failed = 0;
    size_t i;
    sample_mutex_lock(&store->mutex);
    for (i = 0; i < count; ++i) {
        const OvKVCacheStoreWriteRequest* req = &reqs[i];
        OvKVCacheStoreWriteResult* result = &out[i];
        void* data_copy;
        void* witness_copy;
        char* group_copy;
        SampleEntry* entry;
        memset(result, 0, sizeof(*result));

        data_copy = malloc((size_t)req->bytes);
        witness_copy = req->witness.len > 0 ? malloc((size_t)req->witness.len) : NULL;
        group_copy = req->key.group_len > 0 ? malloc(req->key.group_len) : NULL;
        if (data_copy == NULL || (req->witness.len > 0 && witness_copy == NULL) ||
            (req->key.group_len > 0 && group_copy == NULL)) {
            free(data_copy);
            free(witness_copy);
            free(group_copy);
            result->status = OV_KVCACHE_ERR_CAPACITY;
            any_failed = 1;
            continue;
        }
        memcpy(data_copy, req->source, (size_t)req->bytes);
        if (witness_copy != NULL) {
            memcpy(witness_copy, req->witness.data, (size_t)req->witness.len);
        }
        if (group_copy != NULL) {
            memcpy(group_copy, req->key.group, req->key.group_len);
        }

        entry = (SampleEntry*)malloc(sizeof(SampleEntry));
        if (entry == NULL) {
            free(data_copy);
            free(witness_copy);
            free(group_copy);
            result->status = OV_KVCACHE_ERR_CAPACITY;
            any_failed = 1;
            continue;
        }

        /* Idempotent overwrite: drop any existing entry for this key first. */
        remove_locked(store, &req->key);
        while (store->max_bytes > 0 && store->head != NULL && bytes_locked(store) + req->bytes > store->max_bytes) {
            evict_oldest_locked(store);
        }

        entry->hash = req->key.hash;
        entry->group = group_copy;
        entry->group_len = req->key.group_len;
        entry->data = data_copy;
        entry->bytes = req->bytes;
        entry->witness = witness_copy;
        entry->witness_len = req->witness.len;
        entry->next = store->head;
        store->head = entry;

        result->status = OV_KVCACHE_OK;
        result->bytes_written = req->bytes;
    }
    sample_mutex_unlock(&store->mutex);
    return any_failed ? OV_KVCACHE_PARTIAL : OV_KVCACHE_OK;
}

static OvKVCacheStatus store_drop_blocks(void* self, const OvKVCacheBlockKey* keys, size_t count) {
    SampleStore* store = (SampleStore*)self;
    size_t i;
    sample_mutex_lock(&store->mutex);
    for (i = 0; i < count; ++i) {
        remove_locked(store, &keys[i]);
    }
    sample_mutex_unlock(&store->mutex);
    return OV_KVCACHE_OK;
}

static OvKVCacheStatus store_flush(void* self) {
    (void)self; /* Everything lives in memory; nothing to flush. */
    return OV_KVCACHE_OK;
}

static OvKVCacheStatus store_stats(void* self, OvKVCacheStoreStats* out) {
    SampleStore* store = (SampleStore*)self;
    uint64_t blocks = 0;
    uint64_t bytes = 0;
    SampleEntry* entry;
    sample_mutex_lock(&store->mutex);
    for (entry = store->head; entry != NULL; entry = entry->next) {
        ++blocks;
        bytes += entry->bytes;
    }
    sample_mutex_unlock(&store->mutex);
    out->blocks = blocks;
    out->bytes = bytes;
    out->chunks = 0;
    return OV_KVCACHE_OK;
}

static OvKVCacheStatus store_read_blocks_async(void* self,
                                               const OvKVCacheStoreReadRequest* reqs,
                                               OvKVCacheStoreReadResult* out,
                                               size_t count,
                                               OvKVCacheAsyncToken* out_token) {
    const OvKVCacheStatus submitted = sample_reserve_token(self, out_token);
    if (submitted != OV_KVCACHE_OK) {
        return submitted;
    }
    sample_complete_token(*out_token, store_read_blocks(self, reqs, out, count));
    return OV_KVCACHE_OK;
}

static OvKVCacheStatus store_write_blocks_async(void* self,
                                                const OvKVCacheStoreWriteRequest* reqs,
                                                OvKVCacheStoreWriteResult* out,
                                                size_t count,
                                                OvKVCacheAsyncToken* out_token) {
    const OvKVCacheStatus submitted = sample_reserve_token(self, out_token);
    if (submitted != OV_KVCACHE_OK) {
        return submitted;
    }
    sample_complete_token(*out_token, store_write_blocks(self, reqs, out, count));
    return OV_KVCACHE_OK;
}

static const OvKVCacheStoreVTable g_store_vtable = {
    sizeof(OvKVCacheStoreVTable),
    0,
    &store_destroy,
    &store_has_blocks,
    &store_read_blocks,
    &store_write_blocks,
    &store_drop_blocks,
    &store_flush,
    &store_stats,
    &store_read_blocks_async,
    &store_write_blocks_async,
    &sample_wait,
    &sample_cancel,
    &sample_on_restore_finish,
    &sample_announce_prefix_tokens,
};

/* --------------------------------------------------------------------------
 * Provider vtable
 * ----------------------------------------------------------------------- */

static void provider_destroy(void* self) {
    (void)self; /* Stateless: nothing was allocated for the provider itself. */
}

static const char* provider_name(void* self) {
    (void)self;
    return "sample-in-memory";
}

/* --------------------------------------------------------------------------
 * Directory registry: shares one SampleStore per (`directory`, namespace) across open() calls, so
 * a caller that closes its handle and later reopens the same directory still finds what was
 * written - what any real on-disk backend would do. A NULL/empty directory shares one
 * process-wide default instance. The namespace is part of the key because one host process can open stores of
 * several models (each with its own namespace) against the same directory. Entries are never removed (same
 * "nothing is ever deleted behind the host's back" spirit as store_destroy being a no-op); this is
 * a reference sample, not a long-running service.
 * ----------------------------------------------------------------------- */
typedef struct DirectoryStore {
    char* directory;
    uint8_t* ns_bytes;
    uint64_t ns_len;
    SampleStore* store;
    struct DirectoryStore* next;
} DirectoryStore;

static DirectoryStore* g_directories = NULL;
static sample_mutex_t g_registry_mutex;
static int g_registry_mutex_ready = 0;

/* Illustrative sample: this check is not safe against two threads racing on the very first
 * open() call (same simplification as the rest of this file). A real plugin would use a portable
 * static initializer or an explicit one-time init hook instead. */
static void ensure_registry_mutex(void) {
    if (!g_registry_mutex_ready) {
        sample_mutex_init(&g_registry_mutex);
        sample_mutex_init(&g_token_mutex);
        g_registry_mutex_ready = 1;
    }
}

/* Shows what CacheStorePluginConfig.properties looks like on the plugin side: only what the user configured arrives
 * there (the host's own settings are typed fields of OvKVCacheStoreOpenOptions). A real plugin would parse the keys it
 * knows and ignore the rest. */
static void log_user_properties(const OvKVCacheStoreOpenOptions* opts) {
    uint64_t i;
    if (opts == NULL || opts->log == NULL) {
        return;
    }
    for (i = 0; i < opts->property_count; ++i) {
        const OvKVCacheProperty* property = &opts->properties[i];
        char message[256];
        if (property->key == NULL || property->value == NULL) {
            continue;
        }
        snprintf(message, sizeof(message), "sample: user property %s=%s", property->key, property->value);
        opts->log(OV_KVCACHE_LOG_INFO, message);
    }
}

/* ABI 1.4: the host says how it split `capacity_bytes` over the groups; a plugin that evicts by group keeps each one to its
 * share. This sample only logs them. */
static void log_group_budgets(const OvKVCacheStoreOpenOptions* opts) {
    uint64_t i;
    if (opts == NULL || opts->log == NULL || opts->groups == NULL || opts->group_budgets == NULL) {
        return;
    }
    for (i = 0; i < opts->group_count; ++i) {
        char message[256];
        snprintf(message, sizeof(message), "sample: group %.*s block_bytes=%llu capacity_bytes=%llu",
                 (int)opts->groups[i].group_len, opts->groups[i].group, (unsigned long long)opts->groups[i].block_bytes,
                 (unsigned long long)opts->group_budgets[i].capacity_bytes);
        opts->log(OV_KVCACHE_LOG_INFO, message);
    }
}

/* Drops every block of the store. */
static void empty_sample_store(SampleStore* store) {
    sample_mutex_lock(&store->mutex);
    while (store->head != NULL) {
        SampleEntry* dead = store->head;
        store->head = dead->next;
        free(dead->group);
        free(dead->data);
        free(dead->witness);
        free(dead);
    }
    sample_mutex_unlock(&store->mutex);
}

static OvKVCacheStatus provider_open(void* self,
                                     const OvKVCacheNamespace* ns,
                                     const OvKVCacheStoreOpenOptions* opts,
                                     OvKVCacheStoreOpenResult* out) {
    const char* directory;
    SampleStore* store = NULL;
    DirectoryStore* it;
    uint64_t ns_len;
    const uint8_t* ns_bytes;
    (void)self; /* A real plugin would honor capacity_bytes/properties too; this sample ignores them. */
    if (out == NULL) {
        return OV_KVCACHE_ERR_INVALID_ARG;
    }
    memset(out, 0, sizeof(*out));

    directory = (opts != NULL && opts->directory != NULL) ? opts->directory : "";
    ns_len = (ns != NULL && ns->bytes != NULL) ? ns->len : 0;
    ns_bytes = ns_len > 0 ? ns->bytes : NULL;

    /* ABI 1.1: the host passes group sizes and a logger; a real plugin would pre-size its storage from opts->groups. */
    if (opts != NULL && opts->log != NULL) {
        opts->log(OV_KVCACHE_LOG_INFO, "sample-in-memory: opening store");
    }
    log_user_properties(opts);
    log_group_budgets(opts);

    ensure_registry_mutex();
    sample_mutex_lock(&g_registry_mutex);
    for (it = g_directories; it != NULL; it = it->next) {
        if (strcmp(it->directory, directory) == 0 && it->ns_len == ns_len &&
            (ns_len == 0 || memcmp(it->ns_bytes, ns_bytes, (size_t)ns_len) == 0)) {
            store = it->store;
            break;
        }
    }
    if (store == NULL) {
        DirectoryStore* created = (DirectoryStore*)malloc(sizeof(DirectoryStore));
        SampleStore* fresh = created != NULL ? (SampleStore*)malloc(sizeof(SampleStore)) : NULL;
        char* directory_copy = fresh != NULL ? (char*)malloc(strlen(directory) + 1) : NULL;
        uint8_t* ns_copy = (directory_copy != NULL && ns_len > 0) ? (uint8_t*)malloc((size_t)ns_len) : NULL;
        if (created == NULL || fresh == NULL || directory_copy == NULL || (ns_len > 0 && ns_copy == NULL)) {
            free(created);
            free(fresh);
            free(directory_copy);
            free(ns_copy);
            sample_mutex_unlock(&g_registry_mutex);
            out->status = OV_KVCACHE_ERR_CAPACITY;
            return out->status;
        }
        fresh->head = NULL;
        fresh->max_bytes = 0;
        sample_mutex_init(&fresh->mutex);
        strcpy(directory_copy, directory);
        if (ns_len > 0) {
            memcpy(ns_copy, ns_bytes, (size_t)ns_len);
        }
        created->directory = directory_copy;
        created->ns_bytes = ns_copy;
        created->ns_len = ns_len;
        created->store = fresh;
        created->next = g_directories;
        g_directories = created;
        store = fresh;
    }
    sample_mutex_unlock(&g_registry_mutex);

    /* Only the store of this (directory, namespace) pair is emptied; stores of other directories are not touched. */
    if (opts != NULL && (opts->open_flags & OV_KVCACHE_OPEN_PURGE_EXISTING) != 0) {
        empty_sample_store(store);
    }

    /* Every plugin evicts by itself: with a budget, write_blocks makes room by dropping the oldest blocks. */
    if (opts != NULL && opts->capacity_bytes > 0) {
        store->max_bytes = opts->capacity_bytes;
    }

    out->store = store;
    out->vtable = &g_store_vtable;
    /* Identifies how this provider keeps blocks; change it whenever blocks written before would no longer be read back. */
    out->store_semantics_fingerprint.lo = 1;
    out->store_semantics_fingerprint.hi = 0x73616d706c652d6dull; /* "sample-m" */
    out->has_semantics_fingerprint = 1;
    out->status = OV_KVCACHE_OK;
    return out->status;
}

static OvKVCacheStatus provider_purge(void* self, const OvKVCacheNamespace* ns) {
    DirectoryStore* it;
    const uint64_t ns_len = (ns != NULL && ns->bytes != NULL) ? ns->len : 0;
    (void)self;
    /* The blocks live in this process only, so a purge empties the stores opened for the namespace so far. */
    ensure_registry_mutex();
    sample_mutex_lock(&g_registry_mutex);
    for (it = g_directories; it != NULL; it = it->next) {
        if (it->ns_len == ns_len && (ns_len == 0 || memcmp(it->ns_bytes, ns->bytes, (size_t)ns_len) == 0)) {
            empty_sample_store(it->store);
        }
    }
    sample_mutex_unlock(&g_registry_mutex);
    return OV_KVCACHE_OK;
}

static OvKVCacheStatus provider_list(void* self,
                                     OvKVCacheStoredNamespaceInfo* out,
                                     size_t capacity,
                                     size_t* out_count) {
    (void)self;
    (void)out;
    (void)capacity;
    if (out_count != NULL) {
        *out_count = 0;
    }
    return OV_KVCACHE_OK;
}

static const OvKVCacheStoreProviderVTable g_provider_vtable = {
    sizeof(OvKVCacheStoreProviderVTable),
    0,
    &provider_destroy,
    &provider_name,
    &provider_open,
    &provider_purge,
    &provider_list,
    NULL, /* register_host_memory: OV_KVCACHE_CAP_REGISTER_HOST_MEMORY not advertised */
};

static const OvKVCacheStoreProviderDescriptor g_provider_descriptor = {
    &g_provider_vtable,
    NULL,
    OV_KVCACHE_CAP_KEY_IO | OV_KVCACHE_CAP_EXISTS | OV_KVCACHE_CAP_SEMANTICS_FINGERPRINT | OV_KVCACHE_CAP_ASYNC_IO |
        OV_KVCACHE_CAP_RESTORE_STATS | OV_KVCACHE_CAP_MULTI_GROUP,
    "sample-in-memory",
};

/* --------------------------------------------------------------------------
 * "sample-single-group-memory" provider: the in-memory store above without OV_KVCACHE_CAP_MULTI_GROUP. The host
 * rejects a provider like this, since it opens one instance for all cache groups; the provider exists for the test
 * of that rejection and shows what a plugin of ABI 1.2 looks like to the host.
 * ----------------------------------------------------------------------- */
static const char* single_group_provider_name(void* self) {
    (void)self;
    return "sample-single-group-memory";
}

static const OvKVCacheStoreProviderVTable g_single_group_provider_vtable = {
    sizeof(OvKVCacheStoreProviderVTable),
    0,
    &provider_destroy,
    &single_group_provider_name,
    &provider_open,
    &provider_purge,
    &provider_list,
    NULL,
};

static const OvKVCacheStoreProviderDescriptor g_single_group_provider_descriptor = {
    &g_single_group_provider_vtable,
    NULL,
    OV_KVCACHE_CAP_KEY_IO | OV_KVCACHE_CAP_EXISTS | OV_KVCACHE_CAP_SEMANTICS_FINGERPRINT | OV_KVCACHE_CAP_ASYNC_IO |
        OV_KVCACHE_CAP_RESTORE_STATS,
    "sample-single-group-memory",
};

/* --------------------------------------------------------------------------
 * "sample-self-evict-memory" provider: the in-memory store above, which like every provider is bounded by
 * `capacity_bytes` and evicts its own oldest blocks when full; the host neither tracks capacity nor drops blocks.
 * It also shows the ABI 1.3 capabilities: it is opened once for all cache groups (OV_KVCACHE_CAP_MULTI_GROUP), so
 * its budget covers KV blocks and linear-attention checkpoints of very different sizes, and it is told which tokens
 * each checkpoint covers (OV_KVCACHE_CAP_PREFIX_TOKENS).
 * ----------------------------------------------------------------------- */
static const char* self_evict_provider_name(void* self) {
    (void)self;
    return "sample-self-evict-memory";
}

static OvKVCacheStatus self_evict_provider_open(void* self,
                                                const OvKVCacheNamespace* ns,
                                                const OvKVCacheStoreOpenOptions* opts,
                                                OvKVCacheStoreOpenResult* out) {
    return provider_open(self, ns, opts, out);
}

static const OvKVCacheStoreProviderVTable g_self_evict_provider_vtable = {
    sizeof(OvKVCacheStoreProviderVTable),
    0,
    &provider_destroy,
    &self_evict_provider_name,
    &self_evict_provider_open,
    &provider_purge,
    &provider_list,
    NULL,
};

static const OvKVCacheStoreProviderDescriptor g_self_evict_provider_descriptor = {
    &g_self_evict_provider_vtable,
    NULL,
    OV_KVCACHE_CAP_KEY_IO | OV_KVCACHE_CAP_EXISTS | OV_KVCACHE_CAP_SEMANTICS_FINGERPRINT | OV_KVCACHE_CAP_ASYNC_IO |
        OV_KVCACHE_CAP_RESTORE_STATS | OV_KVCACHE_CAP_MULTI_GROUP | OV_KVCACHE_CAP_PREFIX_TOKENS,
    "sample-self-evict-memory",
};

/* --------------------------------------------------------------------------
 * "sample-persistent-file" provider: one file per block under `<directory>/ns_<hash of namespace>/`, so blocks
 * outlive the pipeline and the process. A block file is a fixed header, the key's group, the witness and the
 * payload; it is written to a temporary name and renamed, so a crash never leaves a half-written block that
 * looks valid. Opening an existing directory finds the blocks already there.
 * ----------------------------------------------------------------------- */
#define PERSISTENT_BLOCK_SUFFIX ".blk"

typedef struct PersistentHeader {
    char magic[8];
    uint64_t hash_lo;
    uint64_t hash_hi;
    uint64_t group_len;
    uint64_t witness_len;
    uint64_t bytes;
} PersistentHeader;

static const char PERSISTENT_MAGIC[8] = {'O', 'V', 'K', 'V', 'B', 'L', 'K', '1'};

typedef struct PersistentStore {
    char* dir;
    sample_mutex_t mutex;
    uint64_t blocks;
    uint64_t bytes;
    struct PersistentStore* next;
} PersistentStore;

static PersistentStore* g_persistent_stores = NULL;

static uint64_t fnv1a64(const uint8_t* data, size_t size) {
    uint64_t hash = 1469598103934665603ULL;
    size_t i;
    for (i = 0; i < size; ++i) {
        hash ^= data[i];
        hash *= 1099511628211ULL;
    }
    return hash;
}

static int make_one_dir(const char* path) {
#if defined(_WIN32)
    return _mkdir(path);
#else
    return mkdir(path, 0777);
#endif
}

/* Creates `path` and any missing parents, then checks that a file can be created in it. */
static int make_dirs(const char* path) {
    size_t length = strlen(path);
    char* copy = (char*)malloc(length + 1);
    char* probe;
    FILE* file;
    size_t i;
    int ok = 0;
    if (copy == NULL) {
        return 0;
    }
    memcpy(copy, path, length + 1);
    for (i = 1; i < length; ++i) {
        if (copy[i] == '/' || copy[i] == '\\') {
            char saved = copy[i];
            copy[i] = '\0';
            make_one_dir(copy);
            copy[i] = saved;
        }
    }
    make_one_dir(copy);
    free(copy);

    probe = (char*)malloc(length + 8);
    if (probe == NULL) {
        return 0;
    }
    memcpy(probe, path, length);
    strcpy(probe + length, "/.probe");
    file = fopen(probe, "wb");
    if (file != NULL) {
        ok = 1;
        fclose(file);
        remove(probe);
    }
    free(probe);
    return ok;
}

static char* block_path(const PersistentStore* store, const OvKVCacheBlockKey* key, const char* suffix) {
    /* The group is part of the name: a KV block and a linear-attention checkpoint can have the same hash. */
    size_t length = strlen(store->dir) + 1 + 32 + 1 + 16 + strlen(suffix) + 1;
    char* path = (char*)malloc(length);
    if (path != NULL) {
        snprintf(path, length, "%s/%016llx%016llx_%016llx%s", store->dir, (unsigned long long)key->hash.hi,
                 (unsigned long long)key->hash.lo,
                 (unsigned long long)fnv1a64((const uint8_t*)key->group, key->group_len), suffix);
    }
    return path;
}

static int header_matches_key(const PersistentHeader* header, const OvKVCacheBlockKey* key) {
    return memcmp(header->magic, PERSISTENT_MAGIC, sizeof(PERSISTENT_MAGIC)) == 0 && header->hash_lo == key->hash.lo &&
           header->hash_hi == key->hash.hi && header->group_len == key->group_len;
}

/* Opens the block of `key` and leaves the file positioned at the witness; NULL if absent or not this key's. */
static FILE* open_block(const PersistentStore* store, const OvKVCacheBlockKey* key, PersistentHeader* header) {
    char* path = block_path(store, key, PERSISTENT_BLOCK_SUFFIX);
    FILE* file = path != NULL ? fopen(path, "rb") : NULL;
    free(path);
    if (file == NULL) {
        return NULL;
    }
    if (fread(header, sizeof(*header), 1, file) == 1 && header_matches_key(header, key)) {
        char* group = key->group_len > 0 ? (char*)malloc(key->group_len) : NULL;
        int same = 1;
        if (key->group_len > 0) {
            same = group != NULL && fread(group, 1, key->group_len, file) == key->group_len &&
                   memcmp(group, key->group, key->group_len) == 0;
        }
        free(group);
        if (same) {
            return file;
        }
    }
    fclose(file);
    return NULL;
}

static void sync_file(FILE* file) {
    fflush(file);
#if defined(_WIN32)
    _commit(_fileno(file));
#else
    fsync(fileno(file));
#endif
}

static void count_block_file(PersistentStore* store, const char* path) {
    PersistentHeader header;
    FILE* file = fopen(path, "rb");
    if (file != NULL) {
        if (fread(&header, sizeof(header), 1, file) == 1) {
            ++store->blocks;
            store->bytes += header.bytes;
        }
        fclose(file);
    }
}

static void visit_block_file(PersistentStore* store, const char* path, int purge) {
    if (purge) {
        remove(path);
    } else {
        count_block_file(store, path);
    }
}

/* Counts the blocks already on disk, so a store opened in a new process reports them in stats(). With `purge`, the
 * block files are deleted instead and the store starts empty. */
static void scan_persistent_store(PersistentStore* store, int purge) {
    size_t buffer_length = strlen(store->dir) + 300;
    char* path = (char*)malloc(buffer_length);
    if (path == NULL) {
        return;
    }
#if defined(_WIN32)
    {
        WIN32_FIND_DATAA found;
        HANDLE handle;
        snprintf(path, buffer_length, "%s/*%s", store->dir, PERSISTENT_BLOCK_SUFFIX);
        handle = FindFirstFileA(path, &found);
        if (handle != INVALID_HANDLE_VALUE) {
            do {
                snprintf(path, buffer_length, "%s/%s", store->dir, found.cFileName);
                visit_block_file(store, path, purge);
            } while (FindNextFileA(handle, &found));
            FindClose(handle);
        }
    }
#else
    {
        DIR* directory = opendir(store->dir);
        struct dirent* entry;
        size_t suffix_length = strlen(PERSISTENT_BLOCK_SUFFIX);
        while (directory != NULL && (entry = readdir(directory)) != NULL) {
            size_t length = strlen(entry->d_name);
            if (length > suffix_length && strcmp(entry->d_name + length - suffix_length, PERSISTENT_BLOCK_SUFFIX) == 0) {
                snprintf(path, buffer_length, "%s/%s", store->dir, entry->d_name);
                visit_block_file(store, path, purge);
            }
        }
        if (directory != NULL) {
            closedir(directory);
        }
    }
#endif
    free(path);
}

static void persistent_destroy(void* self) {
    /* The instance is shared by every open() of the same namespace directory and lives for the process; the files
     * stay on disk either way. */
    (void)self;
}

static OvKVCacheStatus persistent_has_blocks(void* self,
                                             const OvKVCacheBlockKey* keys,
                                             uint8_t* out_present,
                                             size_t count) {
    PersistentStore* store = (PersistentStore*)self;
    size_t i;
    sample_mutex_lock(&store->mutex);
    for (i = 0; i < count; ++i) {
        PersistentHeader header;
        FILE* file = open_block(store, &keys[i], &header);
        out_present[i] = file != NULL ? 1 : 0;
        if (file != NULL) {
            fclose(file);
        }
    }
    sample_mutex_unlock(&store->mutex);
    return OV_KVCACHE_OK;
}

static OvKVCacheStatus persistent_read_blocks(void* self,
                                              const OvKVCacheStoreReadRequest* reqs,
                                              OvKVCacheStoreReadResult* out,
                                              size_t count) {
    PersistentStore* store = (PersistentStore*)self;
    int any_failed = 0;
    size_t i;
    sample_mutex_lock(&store->mutex);
    for (i = 0; i < count; ++i) {
        const OvKVCacheStoreReadRequest* req = &reqs[i];
        OvKVCacheStoreReadResult* result = &out[i];
        PersistentHeader header;
        FILE* file;
        memset(result, 0, sizeof(*result));

        if (req->target.kind != OV_KVCACHE_TARGET_HOST || req->target.base == NULL) {
            result->status = OV_KVCACHE_ERR_UNSUPPORTED;
            any_failed = 1;
            continue;
        }
        file = open_block(store, &req->key, &header);
        if (file == NULL) {
            result->status = OV_KVCACHE_ERR_NOT_FOUND;
            any_failed = 1;
            continue;
        }
        if (header.bytes != req->target.bytes) {
            fclose(file);
            result->status = OV_KVCACHE_ERR_INTERNAL;
            any_failed = 1;
            continue;
        }
        if (header.witness_len > 0) {
            if (req->witness_out.data != NULL) {
                if (header.witness_len > req->witness_out.capacity) {
                    fclose(file);
                    result->status = OV_KVCACHE_ERR_BUFFER_TOO_SMALL;
                    any_failed = 1;
                    continue;
                }
                if (fread(req->witness_out.data, 1, (size_t)header.witness_len, file) != header.witness_len) {
                    fclose(file);
                    result->status = OV_KVCACHE_ERR_IO;
                    any_failed = 1;
                    continue;
                }
                result->witness.data = req->witness_out.data;
                result->witness.len = header.witness_len;
            } else {
                fseek(file, (long)header.witness_len, SEEK_CUR);
            }
        }
        if (fread(req->target.base, 1, (size_t)header.bytes, file) != header.bytes) {
            fclose(file);
            result->status = OV_KVCACHE_ERR_IO;
            any_failed = 1;
            continue;
        }
        fclose(file);
        result->status = OV_KVCACHE_OK;
        result->bytes_read = header.bytes;
    }
    sample_mutex_unlock(&store->mutex);
    return any_failed ? OV_KVCACHE_PARTIAL : OV_KVCACHE_OK;
}

static OvKVCacheStatus persistent_write_blocks(void* self,
                                               const OvKVCacheStoreWriteRequest* reqs,
                                               OvKVCacheStoreWriteResult* out,
                                               size_t count) {
    PersistentStore* store = (PersistentStore*)self;
    int any_failed = 0;
    size_t i;
    sample_mutex_lock(&store->mutex);
    for (i = 0; i < count; ++i) {
        const OvKVCacheStoreWriteRequest* req = &reqs[i];
        OvKVCacheStoreWriteResult* result = &out[i];
        PersistentHeader previous;
        PersistentHeader header;
        FILE* existing;
        FILE* file;
        char* final_path = block_path(store, &req->key, PERSISTENT_BLOCK_SUFFIX);
        char* temp_path = block_path(store, &req->key, PERSISTENT_BLOCK_SUFFIX ".tmp");
        int written = 0;
        memset(result, 0, sizeof(*result));

        if (final_path == NULL || temp_path == NULL) {
            free(final_path);
            free(temp_path);
            result->status = OV_KVCACHE_ERR_CAPACITY;
            any_failed = 1;
            continue;
        }
        memcpy(header.magic, PERSISTENT_MAGIC, sizeof(PERSISTENT_MAGIC));
        header.hash_lo = req->key.hash.lo;
        header.hash_hi = req->key.hash.hi;
        header.group_len = req->key.group_len;
        header.witness_len = req->witness.len;
        header.bytes = req->bytes;

        file = fopen(temp_path, "wb");
        if (file != NULL) {
            written = fwrite(&header, sizeof(header), 1, file) == 1 &&
                      (req->key.group_len == 0 ||
                       fwrite(req->key.group, 1, req->key.group_len, file) == req->key.group_len) &&
                      (req->witness.len == 0 ||
                       fwrite(req->witness.data, 1, (size_t)req->witness.len, file) == req->witness.len) &&
                      fwrite(req->source, 1, (size_t)req->bytes, file) == req->bytes;
            if (written) {
                /* A reader in another process must find the bytes once this has returned, so they must be on disk. */
                sync_file(file);
            }
            fclose(file);
        }
        if (!written) {
            remove(temp_path);
            free(final_path);
            free(temp_path);
            result->status = OV_KVCACHE_ERR_IO;
            any_failed = 1;
            continue;
        }

        /* Idempotent overwrite: the old block (if any) is replaced, and the counters follow. */
        existing = open_block(store, &req->key, &previous);
        if (existing != NULL) {
            fclose(existing);
            store->bytes -= previous.bytes;
        }
        remove(final_path);
        if (rename(temp_path, final_path) != 0) {
            if (existing != NULL) {
                --store->blocks;  /* the old block is gone too */
            }
            remove(temp_path);
            free(final_path);
            free(temp_path);
            result->status = OV_KVCACHE_ERR_IO;
            any_failed = 1;
            continue;
        }
        if (existing == NULL) {
            ++store->blocks;
        }
        store->bytes += req->bytes;
        free(final_path);
        free(temp_path);
        result->status = OV_KVCACHE_OK;
        result->bytes_written = req->bytes;
    }
    sample_mutex_unlock(&store->mutex);
    return any_failed ? OV_KVCACHE_PARTIAL : OV_KVCACHE_OK;
}

static OvKVCacheStatus persistent_drop_blocks(void* self, const OvKVCacheBlockKey* keys, size_t count) {
    PersistentStore* store = (PersistentStore*)self;
    size_t i;
    sample_mutex_lock(&store->mutex);
    for (i = 0; i < count; ++i) {
        PersistentHeader header;
        FILE* file = open_block(store, &keys[i], &header);
        if (file != NULL) {
            char* path = block_path(store, &keys[i], PERSISTENT_BLOCK_SUFFIX);
            fclose(file);
            if (path != NULL && remove(path) == 0) {
                --store->blocks;
                store->bytes -= header.bytes;
            }
            free(path);
        }
    }
    sample_mutex_unlock(&store->mutex);
    return OV_KVCACHE_OK;
}

static OvKVCacheStatus persistent_flush(void* self) {
    (void)self; /* write_blocks syncs every block before it returns. */
    return OV_KVCACHE_OK;
}

static OvKVCacheStatus persistent_stats(void* self, OvKVCacheStoreStats* out) {
    PersistentStore* store = (PersistentStore*)self;
    sample_mutex_lock(&store->mutex);
    out->blocks = store->blocks;
    out->bytes = store->bytes;
    out->chunks = 0;
    sample_mutex_unlock(&store->mutex);
    return OV_KVCACHE_OK;
}

static OvKVCacheStatus persistent_read_blocks_async(void* self,
                                                    const OvKVCacheStoreReadRequest* reqs,
                                                    OvKVCacheStoreReadResult* out,
                                                    size_t count,
                                                    OvKVCacheAsyncToken* out_token) {
    const OvKVCacheStatus submitted = sample_reserve_token(self, out_token);
    if (submitted != OV_KVCACHE_OK) {
        return submitted;
    }
    sample_complete_token(*out_token, persistent_read_blocks(self, reqs, out, count));
    return OV_KVCACHE_OK;
}

static OvKVCacheStatus persistent_write_blocks_async(void* self,
                                                     const OvKVCacheStoreWriteRequest* reqs,
                                                     OvKVCacheStoreWriteResult* out,
                                                     size_t count,
                                                     OvKVCacheAsyncToken* out_token) {
    const OvKVCacheStatus submitted = sample_reserve_token(self, out_token);
    if (submitted != OV_KVCACHE_OK) {
        return submitted;
    }
    sample_complete_token(*out_token, persistent_write_blocks(self, reqs, out, count));
    return OV_KVCACHE_OK;
}

static const OvKVCacheStoreVTable g_persistent_store_vtable = {
    sizeof(OvKVCacheStoreVTable),
    0,
    &persistent_destroy,
    &persistent_has_blocks,
    &persistent_read_blocks,
    &persistent_write_blocks,
    &persistent_drop_blocks,
    &persistent_flush,
    &persistent_stats,
    &persistent_read_blocks_async,
    &persistent_write_blocks_async,
    &sample_wait,
    &sample_cancel,
    &sample_on_restore_finish,
};

static const char* persistent_provider_name(void* self) {
    (void)self;
    return "sample-persistent-file";
}

static OvKVCacheStatus persistent_provider_open(void* self,
                                                const OvKVCacheNamespace* ns,
                                                const OvKVCacheStoreOpenOptions* opts,
                                                OvKVCacheStoreOpenResult* out) {
    PersistentStore* store = NULL;
    PersistentStore* it;
    char* dir;
    size_t dir_length;
    uint64_t ns_hash;
    const uint8_t* ns_bytes;
    size_t ns_len;
    (void)self;
    if (out == NULL) {
        return OV_KVCACHE_ERR_INVALID_ARG;
    }
    memset(out, 0, sizeof(*out));
    if (opts == NULL || opts->directory == NULL || opts->directory[0] == '\0') {
        if (opts != NULL && opts->log != NULL) {
            opts->log(OV_KVCACHE_LOG_ERROR, "sample-persistent-file: set CacheOffloadConfig.kv_cache_dir to a directory");
        }
        out->status = OV_KVCACHE_ERR_INVALID_ARG;
        return out->status;
    }
    ns_bytes = (ns != NULL && ns->bytes != NULL) ? ns->bytes : (const uint8_t*)"";
    ns_len = (ns != NULL && ns->bytes != NULL) ? (size_t)ns->len : 0;
    ns_hash = fnv1a64(ns_bytes, ns_len);

    dir_length = strlen(opts->directory) + 1 + 3 + 16 + 1;
    dir = (char*)malloc(dir_length);
    if (dir == NULL) {
        out->status = OV_KVCACHE_ERR_CAPACITY;
        return out->status;
    }
    snprintf(dir, dir_length, "%s/ns_%016llx", opts->directory, (unsigned long long)ns_hash);

    ensure_registry_mutex();
    sample_mutex_lock(&g_registry_mutex);
    for (it = g_persistent_stores; it != NULL; it = it->next) {
        if (strcmp(it->dir, dir) == 0) {
            store = it;
            break;
        }
    }
    if (store == NULL) {
        if (!make_dirs(dir)) {
            sample_mutex_unlock(&g_registry_mutex);
            free(dir);
            if (opts->log != NULL) {
                opts->log(OV_KVCACHE_LOG_ERROR, "sample-persistent-file: cannot create or write the directory");
            }
            out->status = OV_KVCACHE_ERR_IO;
            return out->status;
        }
        store = (PersistentStore*)calloc(1, sizeof(PersistentStore));
        if (store == NULL) {
            sample_mutex_unlock(&g_registry_mutex);
            free(dir);
            out->status = OV_KVCACHE_ERR_CAPACITY;
            return out->status;
        }
        store->dir = dir;
        dir = NULL;
        sample_mutex_init(&store->mutex);
        scan_persistent_store(store, (opts->open_flags & OV_KVCACHE_OPEN_PURGE_EXISTING) != 0);
        store->next = g_persistent_stores;
        g_persistent_stores = store;
    } else if ((opts->open_flags & OV_KVCACHE_OPEN_PURGE_EXISTING) != 0) {
        /* The store of this directory is already open in this process; only it is emptied. */
        sample_mutex_lock(&store->mutex);
        scan_persistent_store(store, 1);
        store->blocks = 0;
        store->bytes = 0;
        sample_mutex_unlock(&store->mutex);
    }
    sample_mutex_unlock(&g_registry_mutex);
    free(dir);

    if (opts->log != NULL) {
        opts->log(OV_KVCACHE_LOG_INFO, "sample-persistent-file: opening store");
    }
    log_user_properties(opts);
    log_group_budgets(opts);
    out->store = store;
    out->vtable = &g_persistent_store_vtable;
    out->store_semantics_fingerprint.lo = 1;
    out->store_semantics_fingerprint.hi = 0x73616d706c652d70ull; /* "sample-p" */
    out->has_semantics_fingerprint = 1;
    out->status = OV_KVCACHE_OK;
    return out->status;
}

/* The host calls this when it is done with a namespace that only one run can use. */
static OvKVCacheStatus persistent_provider_purge(void* self, const OvKVCacheNamespace* ns) {
    PersistentStore* it;
    char suffix[24];
    const uint8_t* ns_bytes = (ns != NULL && ns->bytes != NULL) ? ns->bytes : (const uint8_t*)"";
    const size_t ns_len = (ns != NULL && ns->bytes != NULL) ? (size_t)ns->len : 0;
    size_t suffix_length;
    (void)self;
    snprintf(suffix, sizeof(suffix), "/ns_%016llx", (unsigned long long)fnv1a64(ns_bytes, ns_len));
    suffix_length = strlen(suffix);
    ensure_registry_mutex();
    sample_mutex_lock(&g_registry_mutex);
    for (it = g_persistent_stores; it != NULL; it = it->next) {
        const size_t dir_length = strlen(it->dir);
        if (dir_length >= suffix_length && strcmp(it->dir + dir_length - suffix_length, suffix) == 0) {
            sample_mutex_lock(&it->mutex);
            scan_persistent_store(it, 1);
            it->blocks = 0;
            it->bytes = 0;
            sample_mutex_unlock(&it->mutex);
        }
    }
    sample_mutex_unlock(&g_registry_mutex);
    return OV_KVCACHE_OK;
}

static const OvKVCacheStoreProviderVTable g_persistent_provider_vtable = {
    sizeof(OvKVCacheStoreProviderVTable),
    0,
    &provider_destroy,
    &persistent_provider_name,
    &persistent_provider_open,
    &persistent_provider_purge,
    &provider_list,
    NULL,
};

static const OvKVCacheStoreProviderDescriptor g_persistent_provider_descriptor = {
    &g_persistent_provider_vtable,
    NULL,
    OV_KVCACHE_CAP_KEY_IO | OV_KVCACHE_CAP_EXISTS | OV_KVCACHE_CAP_SEMANTICS_FINGERPRINT | OV_KVCACHE_CAP_ASYNC_IO |
        OV_KVCACHE_CAP_RESTORE_STATS | OV_KVCACHE_CAP_MULTI_GROUP,
    "sample-persistent-file",
};

static const OvKVCacheStoreProviderDescriptor* get_provider(uint32_t index) {
    if (index == 0) {
        return &g_provider_descriptor;
    }
    if (index == 1) {
        return &g_persistent_provider_descriptor;
    }
    return index == 2 ? &g_self_evict_provider_descriptor : (index == 3 ? &g_single_group_provider_descriptor : NULL);
}

/* --------------------------------------------------------------------------
 * Module descriptor and the single exported entry point
 * ----------------------------------------------------------------------- */

static const OvKVCacheStoreModuleInfo g_module_info = {
    OV_KVCACHE_STORE_ABI_MAJOR,
    OV_KVCACHE_STORE_ABI_MINOR,
    OV_KVCACHE_STORE_SDK_FINGERPRINT,
    "sample-kv-cache-store-plugin",
    "1.0",
    4,
    0,
    &get_provider,
};

OV_KVCACHE_STORE_PLUGIN_EXPORT const OvKVCacheStoreModuleInfo* ov_pipeline_query_kvcache_store_providers(void) {
    return &g_module_info;
}

// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "openvino/genai/c/kv_cache_store_provider_abi.h"

namespace ov::genai {

/// Returns the single provider descriptor of the test-only reference "file" store provider. It is not part of the
/// library and nothing in the pipeline uses it: the pipeline's default store is DefaultFileStore. The tests drive it
/// in-process as a working plugin of kv_cache_store_provider_abi.h, backed by a run-private DefaultFileGroupStore, to
/// check the host side of the ABI (AbiKVCacheStore).
///
/// The block size is the one group of OvKVCacheStoreOpenOptions::groups. A host that passes it as the property
/// "block_size_bytes" instead (decimal byte size of one opaque block) is served as well.
const OvKVCacheStoreModuleInfo* get_file_store_provider_module_info();

}  // namespace ov::genai

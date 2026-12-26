// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

/**
 * @file extension_sdk.hpp
 * @brief Handshake and root interfaces between the OpenVINO GenAI host (libopenvino_genai) and a GenAI extension.
 *
 * A GenAI extension library exports exactly one C symbol, `ov_genai_query_extension`. The host calls it right after
 * `dlopen(RTLD_NOW | RTLD_LOCAL)`, validates the returned manifest and then talks to the extension only through the
 * pure virtual interfaces of this SDK. The extension must not link against libopenvino_genai. It may link
 * libopenvino_runtime_extension (and only use its developer API headers) and declares that dependency in the manifest
 * so the host registers it with the process wide ov::Core.
 *
 * Rules inside one `spi_major`: virtual interfaces only grow at the end of the vtable; C structs only grow at the end
 * and are read up to `struct_size`.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "openvino/core/any.hpp"
#include "openvino/genai/extension_sdk/abi.hpp"
#include "openvino/runtime/core.hpp"

/** @brief Name of the entry point every GenAI extension library must export. */
#define OV_GENAI_EXTENSION_ENTRY_NAME "ov_genai_query_extension"

#if defined(_WIN32)
#    define OV_GENAI_EXTENSION_EXPORT __declspec(dllexport)
#elif defined(__GNUC__) || defined(__clang__)
#    define OV_GENAI_EXTENSION_EXPORT __attribute__((visibility("default")))
#else
#    define OV_GENAI_EXTENSION_EXPORT
#endif

namespace ov {
namespace genai {
namespace extension_sdk {

class IGenericPipelineProvider;
class IModelExporter;

/**
 * @brief Host -> extension sink of `IExtensionModule::register_capabilities()`. Every method takes a typed capability;
 * the host indexes it under the keys the capability declares, and a second registration of a key another loaded
 * extension already serves is a conflict that fails the load. An extension registers a capability once.
 *
 * A registrar is valid only for the duration of the call that hands it out: the host owns it and destroys it when the
 * hook returns. An extension must not store the reference, it must not return it to anyone.
 */
class IRegistrar {
public:
    virtual ~IRegistrar() = default;

    virtual void add_generic_pipeline_provider(IGenericPipelineProvider* provider) = 0;
    virtual void add_model_exporter(IModelExporter* exporter) = 0;
};

/** @brief Services the host injects into the extension (host -> extension, one way). */
class IHostServices {
public:
    virtual ~IHostServices() = default;

    /** @brief Process wide ov::Core of the host. Extensions must not call set_property on it. */
    virtual ov::Core& core() = 0;
};

/** @brief Root object of an extension library. */
class IExtensionModule {
public:
    virtual ~IExtensionModule() = default;

    virtual const char* name() const noexcept = 0;

    /**
     * @brief Submits the capabilities of the module to the host. Called once, right after the handshake. The capability
     * objects must stay valid for the lifetime of the module. A capability may not be submitted twice, and a key
     * another loaded extension already serves fails the load. `registrar` is borrowed: it must not be stored beyond
     * this call.
     */
    virtual void register_capabilities(IRegistrar& registrar) = 0;
};

}  // namespace extension_sdk
}  // namespace genai
}  // namespace ov

extern "C" {

typedef enum OvGenaiExtensionStatus {
    OV_GENAI_EXT_OK = 0,
    OV_GENAI_EXT_ERR_BAD_ARGS = -1,
    OV_GENAI_EXT_ERR_INTERNAL = -2,
    OV_GENAI_EXT_ERR_UNSUPPORTED = -3
} OvGenaiExtensionStatus;

/** @brief Host description passed to the extension entry point. */
typedef struct OvGenaiExtensionHostInfo {
    uint32_t struct_size;
    uint32_t spi_major;
    uint32_t spi_minor;
    const char* abi_tag;
    const char* genai_version;
    ov::genai::extension_sdk::IHostServices* services;
} OvGenaiExtensionHostInfo;

/**
 * @brief Manifest filled by the extension. Standard layout; fields may only be appended (the host reads only the
 * fields that fit into the `struct_size` the extension reports).
 */
typedef struct OvGenaiExtensionManifest {
    uint32_t struct_size;
    uint32_t spi_major;
    uint32_t spi_minor;
    const char* abi_tag;
    const char* name;     // unique among the loaded extensions: a second library declaring the same name is rejected
    const char* version;
    ov::genai::extension_sdk::IExtensionModule* module;                   // allocated by the extension
    void (*destroy)(ov::genai::extension_sdk::IExtensionModule* module);  // releases `module` inside the extension
    // Runtime extensions this library links against (DT_NEEDED). They must already be loaded; the host resolves
    // their path and registers them with the process wide ov::Core.
    const char* const* runtime_extension_sonames;
    uint32_t runtime_extension_count;
    // Runtime extension target version: the OpenVINO release the declared runtime extensions were built against, in the
    // `major.minor[.patch]` form of `ov::get_openvino_version().buildNumber` (e.g. "2026.5"). Optional: nullptr or an
    // empty string means "any version". When it is set the host rejects the extension if the OpenVINO runtime of the
    // process has a different major, or a minor lower than the target: the runtime extension ABI is only valid inside
    // one OpenVINO release series. The host reads this field only when `struct_size` reaches it, so an extension built
    // against the SPI 1.0 manifest (which does not have it) simply leaves it zeroed.
    const char* runtime_extension_target_version;
} OvGenaiExtensionManifest;

/**
 * @brief Offset of the first field that is not part of the SPI 1.0 manifest: an extension may leave everything from
 * here on zeroed, and the host reads it only when `struct_size` reaches that offset.
 */
#define OV_GENAI_EXTENSION_MANIFEST_TARGET_VERSION_OFFSET \
    (offsetof(OvGenaiExtensionManifest, runtime_extension_target_version))

#if defined(__cplusplus)
static_assert(std::is_standard_layout<OvGenaiExtensionManifest>::value, "Manifest must be standard layout");
// `runtime_extension_target_version` grows the manifest: it must stay the last field (SPI rule: append only).
static_assert(offsetof(OvGenaiExtensionManifest, runtime_extension_target_version) >=
                  offsetof(OvGenaiExtensionManifest, runtime_extension_count) + sizeof(uint32_t),
              "runtime_extension_target_version must be appended to the manifest");
#endif

/** @brief Signature of the single symbol exported by an extension. Must not throw. */
typedef int (*ov_genai_query_extension_fn)(const OvGenaiExtensionHostInfo* host,
                                           OvGenaiExtensionManifest* out) noexcept;

}  // extern "C"
